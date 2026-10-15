"""Services: a plain class whose public methods are callable remotely.

A product writes an ordinary class, with no actant import::

    class Notes:
        @classmethod
        async def open(cls, folder: str) -> "Notes": ...   # optional; else Notes(**init)

        async def add(self, title: str, body: str = "") -> str:
            \"\"\"Save a note.\"\"\"

Its methods are the public functions (``async def`` or plain ``def``) on the class
and its bases, minus ``open`` and ``close`` (:func:`actant.infra.sandbox.host.service_methods`).
A plain ``def`` runs in a worker thread; an ``async def`` runs on the host's event
loop, so blocking or CPU-heavy work in one stalls every concurrent call until it
awaits. Arguments are validated against the method's signature without ``self``
(:func:`actant.infra.sandbox.host.parameters_model`), so methods receive the annotated types.

A method returns ``str``, an object with ``.text`` and ``.images`` (file paths or
bytes, each optionally an ``(image, caption)`` pair; a true ``.terminal`` also ends
the agent's run), or any JSON-encodable value; every runner encodes it as the same
:class:`~actant.infra.sandbox.protocol.CallResponse`.

A :class:`Runner` says where the methods run: :class:`LocalRunner` in-process,
:class:`RemoteRunner` against a host endpoint, or :class:`SandboxRunner` against a
sandbox's host (a name in the spec's ``services``). Orchestration code calls a
runner directly; :func:`actant.tools.tools` exposes a service to a model through one.
A remote runner given ``asks`` answers the sandbox's asks while its calls run
(:mod:`actant.infra.sandbox.asks`).
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping
from http import HTTPStatus
from typing import TYPE_CHECKING, Protocol

from pydantic import ValidationError

if TYPE_CHECKING:
    import httpx

import actant.infra.sandbox.host as host
from actant.infra.temporal import heartbeating
from actant.infra.sandbox.asks import AskHandler, serving
from actant.infra.sandbox.base import Endpoint, Sandbox
from actant.infra.sandbox.protocol import CallRequest, CallResponse, CancelRequest, Route

DEFAULT_CALL_TIMEOUT_S = 600.0
#: Concurrent connections one runner holds to service hosts. A call past the cap waits
#: for a free connection inside its own deadline.
MAX_HOST_CONNECTIONS = 64
#: How long a caller that gave up on a call waits for the host to take its cancel.
CANCEL_SEND_S = 5.0


class Runner(Protocol):
    """Runs one service method. ``needs_sandbox`` says :meth:`call` needs ``sandbox``;
    ``key`` names the host-side instance where the runner does not fix one. ``call_id``
    (``CallRequest.call_id``) is stable across sends of the same call, so a host runs it
    once; ``None`` is a fresh id."""

    needs_sandbox: bool

    async def call(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str | None = None,
    ) -> CallResponse: ...


class LocalRunner:
    """Runs methods on an instance in this process."""

    needs_sandbox = False

    def __init__(self, instance: object) -> None:
        self.instance = instance

    async def call(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str | None = None,
    ) -> CallResponse:
        del key, sandbox, call_id
        return await host.call_method(self.instance, method, args)


class RemoteRunner:
    """Runs methods of the host's ``service``. ``key`` names the host-side instance,
    created from ``init`` on its first call; ``asks`` answers the host's asks while a call
    runs."""

    needs_sandbox = False

    def __init__(
        self,
        endpoint: Endpoint,
        service: str,
        key: str,
        init: Mapping[str, object] | None = None,
        *,
        timeout: float = DEFAULT_CALL_TIMEOUT_S,
        asks: Mapping[str, AskHandler] | None = None,
    ) -> None:
        import httpx

        self.endpoint = endpoint
        self.service = service
        self.key = key
        self.init = dict(init or {})
        self.timeout = timeout
        self.asks = asks
        self._client = httpx.AsyncClient(
            trust_env=False, limits=httpx.Limits(max_connections=MAX_HOST_CONNECTIONS)
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> RemoteRunner:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def call(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str | None = None,
    ) -> CallResponse:
        del key, sandbox
        request = _call(self.service, self.key, self.init, method, args, call_id)
        async with serving(self.endpoint, self.asks or {}):
            return (await _send(self.endpoint, request, self.timeout, self._client))[1]


class SandboxRunner:
    """Runs methods of ``service`` (a name in ``SandboxSpec.services``) on ``sandbox``'s
    host, one instance per ``key`` (a tool passes its thread id), created from ``init``.
    A connect credential the host rejects is refreshed once through
    :meth:`Sandbox.endpoint`.

    ``client`` shares one HTTP connection pool across runners: a process that makes
    many short-lived runners passes the same client to each, so a call reuses an open
    connection to the host instead of a new TLS handshake. The runner never closes a
    client it was given; without one it makes its own and :meth:`close` closes it.

    ``asks`` answers the sandbox's asks while a call runs (:mod:`actant.infra.sandbox.asks`)."""

    needs_sandbox = True

    def __init__(
        self,
        service: str,
        init: Mapping[str, object] | None = None,
        *,
        timeout: float = DEFAULT_CALL_TIMEOUT_S,
        client: httpx.AsyncClient | None = None,
        asks: Mapping[str, AskHandler] | None = None,
    ) -> None:
        import httpx

        self.service = service
        self.init = dict(init or {})
        self.timeout = timeout
        self.asks = asks
        self._owned = client is None
        self._client = client or httpx.AsyncClient(
            trust_env=False, limits=httpx.Limits(max_connections=MAX_HOST_CONNECTIONS)
        )

    async def close(self) -> None:
        if self._owned:
            await self._client.aclose()

    async def __aenter__(self) -> SandboxRunner:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def call(
        self,
        method: str,
        args: Mapping[str, object],
        *,
        key: str | None = None,
        sandbox: Sandbox | None = None,
        call_id: str | None = None,
    ) -> CallResponse:
        endpoint = await sandbox.endpoint() if sandbox is not None else None
        if sandbox is None or endpoint is None:
            return CallResponse(error="this sandbox serves no services (SandboxSpec.services)")
        if key is None:
            return CallResponse(error="SandboxRunner.call needs a key")
        request = _call(self.service, key, self.init, method, args, call_id)
        async with serving(endpoint, self.asks or {}):
            status, response = await _send(endpoint, request, self.timeout, self._client)
        if status == HTTPStatus.UNAUTHORIZED:  # rejected before running: safe to retry
            endpoint = await sandbox.endpoint(refresh=True)
            assert endpoint is not None
            async with serving(endpoint, self.asks or {}):
                _, response = await _send(endpoint, request, self.timeout, self._client)
        return response


async def call_host(
    endpoint: Endpoint,
    service: str,
    method: str,
    args: Mapping[str, object],
    *,
    key: str,
    init: Mapping[str, object] | None = None,
    timeout: float = DEFAULT_CALL_TIMEOUT_S,
    call_id: str | None = None,
    asks: Mapping[str, AskHandler] | None = None,
) -> CallResponse:
    """``POST /v1/call`` to a service host, answering its ``asks`` while the call runs.
    Transport failures become error responses."""
    request = _call(service, key, init or {}, method, args, call_id)
    async with serving(endpoint, asks or {}):
        return (await _send(endpoint, request, timeout))[1]


def _call(
    service: str,
    key: str,
    init: Mapping[str, object],
    method: str,
    args: Mapping[str, object],
    call_id: str | None,
) -> CallRequest:
    request = CallRequest(
        service=service, key=key, init=dict(init), method=method, args=dict(args)
    )
    return request if call_id is None else request.model_copy(update={"call_id": call_id})


async def _send(
    endpoint: Endpoint,
    request: CallRequest,
    timeout: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[int | None, CallResponse]:
    """One call to a service host; a long one beats the caller's activity while it runs."""
    async with heartbeating():
        return await _post(endpoint, request, timeout, client)


async def _post(
    endpoint: Endpoint,
    request: CallRequest,
    timeout: float,
    client: httpx.AsyncClient | None = None,
) -> tuple[int | None, CallResponse]:
    """The call's reply. A caller that gives up on the call (it is cancelled, times out, or
    loses the connection) tells the host to stop it first."""
    import httpx

    if client is None:
        async with httpx.AsyncClient(trust_env=False) as owned:
            return await _post(endpoint, request, timeout, owned)
    try:
        async with asyncio.timeout(timeout):
            response = await client.post(
                endpoint.url.rstrip("/") + Route.CALL,
                content=request.model_dump_json().encode(),
                headers={"Content-Type": "application/json", **endpoint.headers},
                timeout=timeout,
            )
        status, data = response.status_code, response.content
    except asyncio.CancelledError:
        await _abandon(endpoint, request.call_id, client)
        raise
    except (OSError, httpx.HTTPError) as error:
        await _abandon(endpoint, request.call_id, client)
        return None, CallResponse(
            error=f"service host call to {endpoint.url} failed and may have run: {error}"
        )
    try:
        return status, CallResponse.model_validate_json(data)
    except ValidationError:
        tail = data[-1000:].decode(errors="replace")
        return status, CallResponse(error=f"service host returned HTTP {status}: {tail}")


async def _abandon(endpoint: Endpoint, call_id: str, client: httpx.AsyncClient) -> None:
    """Tell the host to stop ``call_id``, waiting at most ``CANCEL_SEND_S``. Never raises:
    a host that cannot be reached has nothing to answer."""

    async def send() -> None:
        with contextlib.suppress(Exception):
            await client.post(
                endpoint.url.rstrip("/") + Route.CANCEL,
                content=CancelRequest(call_id=call_id).model_dump_json().encode(),
                headers={"Content-Type": "application/json", **endpoint.headers},
                timeout=CANCEL_SEND_S,
            )

    # Shielded: a caller cancelled again stops waiting, and the cancel is still sent.
    await asyncio.shield(asyncio.ensure_future(send()))
