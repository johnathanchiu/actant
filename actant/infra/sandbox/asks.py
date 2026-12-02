"""Asks: code in a sandbox asking its caller to run what only the caller may.

Some work must not run where the sandbox's code can watch it: a call to an API with the
caller's keys, which any code in the sandbox could read from its environment. Code in the
sandbox asks for it by name, with JSON arguments; the caller runs the handler it registered
under that name, where its keys are, and returns JSON::

    # in the sandbox: a service method, a thread it started, a subprocess of either
    masks = await ask("segment", {"image_b64": ...})

    # the caller: serves asks for as long as it holds the sandbox
    async with AskServer(sandbox, {"segment": segment}):
        await runner.call("detect", {...}, key=key, sandbox=sandbox)

The host relays them. An :class:`AskServer` polls the host while it is open and answers
what it takes, whether or not a call is running. Each ask goes to one server serving its
name; one no server answers within its ``timeout_s`` fails. Known limit: an ask the host
hands to a poll just as its server closes may be lost (the host skips polls whose connection
it has seen close, which a proxy in between may hide) and then times out on the asker's side;
this happens only while a caller lets go of the sandbox.

The sandbox reaches the host at ``ACTANT_ASK_URL`` with ``ACTANT_ASK_TOKEN``, which the host
sets in its own environment once it listens: its services, their worker processes and their
subprocesses inherit them, and scripts never get them (:func:`actant.infra.sandbox.host.script_env`).
The token only asks: it calls no service and takes no ask. Code that reads it can make a
caller run its handlers, and never sees what the handlers hold.

Arguments and answers are JSON: the caller validates what it is given and never unpickles
what the sandbox sent.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Self
from weakref import WeakKeyDictionary

from actant.infra.sandbox.base import Endpoint, Sandbox
from actant.infra.sandbox.protocol import Ask, AskAnswer, Asks, AsksRequest, Header, Route

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)

ASK_URL_ENV = "ACTANT_ASK_URL"
ASK_TOKEN_ENV = "ACTANT_ASK_TOKEN"
#: What scripts the services start never inherit.
ASK_ENV = frozenset({ASK_URL_ENV, ASK_TOKEN_ENV})
#: How long an ask waits for its answer unless it says.
ASK_TIMEOUT_S = 900.0
#: Time for the transport on top of an ask's or a poll's own wait.
SLACK_S = 30.0
#: A poll's longest wait for an ask to arrive.
POLL_WAIT_S = 20.0
#: The longest pause between polls that failed.
POLL_BACKOFF_S = 30.0
#: How long a closing :class:`AskServer` lets the asks it took finish and be answered.
DRAIN_S = 30.0
#: How long the host may stay unreachable before an :class:`AskServer` stops serving.
UNREACHABLE_S = 180.0
#: How long a handler cancelled on close has to tell its asker so.
STOPPED_ANSWER_S = 5.0

#: Runs one ask: its ``args``, and the JSON value to answer with.
AskHandler = Callable[[dict[str, Any]], Awaitable[Any]]


class AskError(RuntimeError):
    """An ask that has no answer: its handler failed, or no caller answered in time."""


def asking() -> bool:
    """Whether this process runs under a host that relays asks to its caller."""
    return bool(os.environ.get(ASK_URL_ENV))


def _target() -> tuple[str, dict[str, str]]:
    url = os.environ.get(ASK_URL_ENV)
    if not url:
        raise AskError(f"{ASK_URL_ENV} is not set: this process runs under no service host")
    token = os.environ.get(ASK_TOKEN_ENV, "")
    headers = {
        str(Header.CONTENT_TYPE): "application/json",
        str(Header.AUTHORIZATION): f"Bearer {token}",
    }
    return url.rstrip("/") + Route.ASK, headers


def _answer(name: str, status: int, data: bytes) -> Any:
    if status != HTTPStatus.OK:
        raise AskError(f"ask {name!r}: the host answered HTTP {status}: {data[-1000:]!r}")
    answer = AskAnswer.model_validate_json(data)
    if answer.error is not None:
        raise AskError(answer.error)
    return answer.value


_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = WeakKeyDictionary()


def _client() -> httpx.AsyncClient:
    """This event loop's one client for asks and polls."""
    import httpx

    loop = asyncio.get_running_loop()
    client = _clients.get(loop)
    if client is None:
        limits = httpx.Limits(max_connections=None, keepalive_expiry=POLL_WAIT_S)
        client = _clients[loop] = httpx.AsyncClient(trust_env=False, limits=limits)
    return client


async def ask(
    name: str, args: Mapping[str, Any] | None = None, *, timeout_s: float = ASK_TIMEOUT_S
) -> Any:
    """The caller's answer to ``name`` with ``args``, from inside a sandbox. Raises
    :class:`AskError` when its handler failed or no caller answered within ``timeout_s``."""
    request = Ask(name=name, args=dict(args or {}), timeout_s=timeout_s)
    url, headers = _target()
    response = await _client().post(
        url, content=request.model_dump_json(), headers=headers, timeout=timeout_s + SLACK_S
    )
    return _answer(name, response.status_code, response.content)


def ask_sync(
    name: str, args: Mapping[str, Any] | None = None, *, timeout_s: float = ASK_TIMEOUT_S
) -> Any:
    """:func:`ask` for code with no event loop of its own (a thread, a pool's worker)."""
    import httpx

    request = Ask(name=name, args=dict(args or {}), timeout_s=timeout_s)
    url, headers = _target()
    with httpx.Client(trust_env=False) as client:
        response = client.post(
            url, content=request.model_dump_json(), headers=headers, timeout=timeout_s + SLACK_S
        )
    return _answer(name, response.status_code, response.content)


# --- the caller's side ---------------------------------------------------------------------


class AskServer:
    """Answers the asks of one sandbox named in ``handlers``, from :meth:`start` (or entering
    ``async with``) until :meth:`aclose`: one poll loop, and a task per ask it was handed.

    ``target`` is the sandbox (its endpoint refreshed when the host rejects the old one) or
    a host's :class:`Endpoint`. Hold one for as long as the sandbox is yours, so asks made
    between calls, or by work the sandbox runs in the background, are answered too. Several
    servers may serve one sandbox; each ask goes to one serving its name.

    It stops by itself, with one error log, once the sandbox has no endpoint or its host has
    been unreachable for ``UNREACHABLE_S``; :attr:`serving` says whether it still polls.

    Closing stops polling, gives the asks already taken ``drain_s`` to be answered, then
    cancels what is left, answering each with an error (within ``STOPPED_ANSWER_S``)."""

    def __init__(
        self,
        target: Sandbox | Endpoint,
        handlers: Mapping[str, AskHandler],
        *,
        drain_s: float = DRAIN_S,
    ) -> None:
        import httpx

        if not handlers:
            raise ValueError("AskServer needs at least one handler")
        self.target = target
        self.handlers = dict(handlers)
        self.drain_s = drain_s
        self._poll: asyncio.Task[None] | None = None
        self._answering: set[asyncio.Task[None]] = set()
        self._http = httpx.AsyncClient(trust_env=False)

    @property
    def serving(self) -> bool:
        """Whether it is polling: started, not closed, and not stopped by an unreachable host."""
        return self._poll is not None and not self._poll.done()

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def start(self) -> None:
        if self._poll is not None or self._http.is_closed:
            raise RuntimeError("an AskServer starts once")
        endpoint = await self._endpoint(refresh=False)
        if endpoint is None:
            raise ValueError("this sandbox serves no services, so takes no asks")
        self._poll = asyncio.create_task(self._polling(endpoint))

    async def aclose(self) -> None:
        poll, self._poll = self._poll, None
        if poll is not None:
            # the host hands nothing to a poll whose connection closed (Host.take)
            poll.cancel()
            await asyncio.gather(poll, return_exceptions=True)
        if self._answering:
            _, late = await asyncio.wait(self._answering, timeout=self.drain_s)
            for task in late:
                task.cancel()
            await asyncio.gather(*late, return_exceptions=True)
        await self._http.aclose()

    async def _endpoint(self, *, refresh: bool) -> Endpoint | None:
        if isinstance(self.target, Endpoint):
            return self.target
        return await self.target.endpoint(refresh=refresh)

    async def _polling(self, endpoint: Endpoint) -> None:
        body = AsksRequest(names=sorted(self.handlers), wait_s=POLL_WAIT_S).model_dump_json()
        loop = asyncio.get_running_loop()
        failures = 0
        down_since: float | None = None
        while True:
            url = endpoint.url.rstrip("/")
            headers = {Header.CONTENT_TYPE: "application/json", **endpoint.headers}
            try:
                response = await self._http.post(
                    url + Route.ASKS, content=body, headers=headers, timeout=POLL_WAIT_S + SLACK_S
                )
                if response.status_code == HTTPStatus.UNAUTHORIZED:
                    refreshed = await self._endpoint(refresh=True)
                    if refreshed is None:
                        logger.error("stopped serving asks at %s: the sandbox has no host", url)
                        return
                    endpoint = refreshed
                if response.status_code != HTTPStatus.OK:
                    raise ValueError(f"HTTP {response.status_code}: {response.content[-500:]!r}")
                taken = Asks.model_validate_json(response.content).asks
            except Exception as error:  # noqa: BLE001 -- a failed poll backs off and retries
                failures += 1
                if down_since is None:
                    down_since = loop.time()
                    logger.warning("polling %s for asks failed, retrying: %s", url, error)
                elif loop.time() - down_since >= UNREACHABLE_S:
                    logger.error(
                        "stopped serving asks at %s: unreachable for %g s: %s",
                        url,
                        UNREACHABLE_S,
                        error,
                    )
                    return
                await asyncio.sleep(min(POLL_BACKOFF_S, 2.0**failures))
                continue
            failures, down_since = 0, None
            for one in taken:
                task = asyncio.create_task(self._run(url, headers, one))
                self._answering.add(task)
                task.add_done_callback(self._answering.discard)

    async def _run(self, url: str, headers: Mapping[str, str], one: Ask) -> None:
        handler = self.handlers.get(one.name)
        try:
            if handler is None:
                raise LookupError(f"this caller serves no ask {one.name!r}")
            answer = AskAnswer(ask_id=one.ask_id, value=await handler(one.args))
        except (
            asyncio.CancelledError
        ):  # closed past drain_s: fail the asker now, not at its timeout
            stopped = AskAnswer(ask_id=one.ask_id, error="AskError: the caller stopped serving")
            await self._answer(url, headers, one, stopped, STOPPED_ANSWER_S)
            raise
        except Exception as error:  # noqa: BLE001 -- the asker gets the failure, serving goes on
            answer = AskAnswer(ask_id=one.ask_id, error=f"{type(error).__name__}: {error}")
        await self._answer(url, headers, one, answer, SLACK_S)

    async def _answer(
        self, url: str, headers: Mapping[str, str], one: Ask, answer: AskAnswer, timeout: float
    ) -> None:
        import httpx

        try:
            await self._http.post(
                url + Route.ANSWER,
                content=answer.model_dump_json(),
                headers=dict(headers),
                timeout=timeout,
            )
        except (httpx.HTTPError, OSError) as error:  # the asker times out instead
            logger.warning("answering ask %s (%s) failed: %s", one.ask_id, one.name, error)
