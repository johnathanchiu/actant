"""The service host: serves named service classes over HTTP from inside a sandbox.

A service is a plain class whose public methods are callable remotely (see
:mod:`actant.infra.sandbox.service`). Running its methods next to the sandbox's files
keeps file-heavy work and in-memory state out of the worker; only text and
image bytes cross the boundary.

::

    python -m actant.infra.sandbox.entry \
        '{"host": {"services": {"tools": "pkg.mod:Tools", "stages": "pkg.mod:Stages"}}}'

(:mod:`actant.infra.sandbox.entry` is the command line; this module is imported, never
run as ``__main__``, so :func:`script_env` sees the configuration ``main`` set.)

Services are fixed at launch. Requests name a service and a method, never a module.
Several services let a product keep the model's tools on one class and the calls
its own code makes (setup, stages, checks) on another, without filtering.

Protocol (JSON bodies, typed in :mod:`actant.infra.sandbox.protocol`)::

    POST /v1/call CallRequest -> CallResponse
    POST /v1/cancel CancelRequest -> stop that call (its method sees CancelledError)
    POST /v1/shutdown         -> close instances, push, exit
    POST /v1/ask     Ask         -> AskAnswer (from code in the sandbox: ``ACTANT_ASK_TOKEN``)
    POST /v1/asks    AsksRequest -> Asks (a caller takes the asks it serves)
    POST /v1/answer  AskAnswer   -> the answer to one ask it took

Asks (:mod:`actant.infra.sandbox.asks`) are how code in the sandbox has its caller run what
only the caller may, an API call with the caller's keys: the host holds each ask until
a caller serving its name takes it, and answers the asker with what that caller sent.

Connections are kept alive (HTTP/1.1); :func:`post` is the pooled client.

One instance per ``(service, key)``, created on its first call with ``init``
(``await Class.open(**init)`` when the class defines ``open``, else
``Class(**init)``); later calls with that key reuse it and ignore ``init``.
Services do not share instances: two classes that work on the same state build it
from the same ``init`` (the sandbox's files, or an object their ``open`` looks up).
Arguments are validated against the method's signature before the call, so a
parameter annotated with a pydantic model or a ``Literal`` receives that type.
Calls run concurrently, each once per ``CallRequest.call_id``: a request under an id the
host is running or has finished (within ``KEEP_FINISHED_S``) waits for that run and gets
its result (a caller whose worker was lost sends its call again and gets the one result);
a request under a cancelled id answers cancelled without running; a different request
under a known id is refused with 409. When ``ACTANT_HOST_TOKEN`` is set at launch, every call
needs ``Authorization: Bearer <token>`` (checked before the body is read); the
variable is removed from the process environment once read.

Storage pushes (``HostConfig.push``) never fail or stall a call. A push runs after
calls and every ``interval_s`` while calls have completed since the last successful
one; never two at once. Each is killed (its process group) after ``timeout_s``. A
host that pushes adds a :class:`~actant.infra.sandbox.protocol.StorageStatus` to every
call response (``CallResponse.storage``).

Returned images go back as bytes (``InlineSource``); the worker stores them in its own
storage. The host never writes them to a bucket.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import functools
import hmac
import importlib
import inspect
import json
import mimetypes
import os
import secrets
import select
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from http import HTTPStatus
from http.client import HTTPConnection, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit


from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from actant.infra.logs import log_to_stderr
from actant.infra.sandbox.asks import ASK_ENV, ASK_TOKEN_ENV, ASK_URL_ENV
from actant.infra.sandbox.base import Endpoint
from actant.infra.sandbox.protocol import (
    Ask,
    AskAnswer,
    Asks,
    AsksRequest,
    CallRequest,
    CancelRequest,
    CallResponse,
    Header,
    HostConfig,
    Image,
    InlineSource,
    PushConfig,
    Route,
    ServiceConfig,
    StorageStatus,
)
from actant.infra.sandbox.processes import Workers

TOKEN_ENV = "ACTANT_HOST_TOKEN"
#: The line the host prints to stdout once it accepts connections: ``<prefix> <port>``.
READY_PREFIX = "actant-host-listening"
#: A pooled client connection idle longer than this is not reused: a proxy may have
#: dropped it, and a request lost on a half-closed connection cannot be told apart
#: from one that ran.
IDLE_REUSE_S = 20.0
MAX_IDLE_PER_HOST = 32
#: The instance lifecycle; never callable.
LIFECYCLE = frozenset({"open", "close"})
MAX_BODY = 256 * 1024 * 1024
#: A finished or cancelled call is kept this long, so the same call sent again (its worker
#: was lost, even after the result was written to it) gets that result and never runs
#: twice; at most this many are kept, the oldest dropped first.
KEEP_FINISHED_S = 600.0
MAX_FINISHED = 1024
#: How long a cancel waits for the cancelled method's cleanup before it answers.
CANCEL_GRACE_S = 2.0
_IMAGE_MAGIC = {
    b"\x89PNG": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF8": "image/gif",
}

_scrub: frozenset[str] = frozenset()


def scrub(names: Iterable[str]) -> None:
    """Set the names :func:`script_env` removes, for this process."""
    global _scrub
    _scrub = frozenset(names)


def script_env() -> dict[str, str]:
    """This process's environment minus the host's ``HostConfig.scrub`` names and the
    asks' address (``ACTANT_ASK_URL``, ``ACTANT_ASK_TOKEN``).

    Pass this as ``env=`` to any subprocess a tool starts for code it did not write. Best
    effort, not a security boundary.
    """
    hidden = _scrub | ASK_ENV
    return {name: value for name, value in os.environ.items() if name not in hidden}


def service_methods(cls: type) -> list[str]:
    """The service's callable methods: public functions (``async def`` or plain ``def``) on the class
    and its bases, in definition order, excluding :data:`LIFECYCLE`. Static and class
    methods and properties are not callable."""
    names: list[str] = []
    for klass in reversed(cls.__mro__):
        for name in vars(klass):
            if name not in names:
                names.append(name)
    return [
        name
        for name in names
        if not name.startswith("_")
        and name not in LIFECYCLE
        and inspect.isfunction(inspect.getattr_static(cls, name))
    ]


@functools.cache
def parameters_model(cls: type, method: str) -> type[BaseModel]:
    """The pydantic model of ``cls.method``'s parameters, without ``self``.

    Annotations are resolved one parameter at a time, so a return annotation that
    only exists for type checkers does not matter.
    """
    function = inspect.getattr_static(cls, method)
    parameters = list(inspect.signature(function).parameters.values())[1:]  # ``self``
    fields: dict[str, tuple[object, object]] = {}
    for parameter in parameters:
        if parameter.kind in {
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            raise TypeError(f"{cls.__name__}.{method} must use named parameters only")
        annotation = parameter.annotation
        if annotation is inspect.Parameter.empty:
            raise TypeError(f"{cls.__name__}.{method}: parameter {parameter.name!r} needs a type")
        if isinstance(annotation, str):
            # ``from __future__ import annotations``: resolve in the method's module.
            annotation = eval(annotation, function.__globals__, {cls.__name__: cls})  # noqa: S307
        default = ... if parameter.default is inspect.Parameter.empty else parameter.default
        fields[parameter.name] = (annotation, default)
    return create_model(  # pyright: ignore[reportCallIssue, reportArgumentType]
        f"{cls.__name__}{method.title().replace('_', '')}Params",
        __config__=ConfigDict(extra="forbid"),
        **fields,  # pyright: ignore[reportArgumentType]
    )


def image_type(data: bytes) -> str | None:
    """The media type of PNG, JPEG, GIF or WebP bytes; ``None`` for anything else."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((kind for magic, kind in _IMAGE_MAGIC.items() if data.startswith(magic)), None)


def load(path: str) -> type:
    """``"pkg.mod:Class"`` to the class."""
    module_name, _, qualname = path.partition(":")
    target: object = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    if not isinstance(target, type):
        raise TypeError(f"{path} is not a class")
    return target


def encode_output(output: object) -> CallResponse:
    """A service method's return value as a response.

    ``str`` is the text. An object with ``.text`` and ``.images`` carries images as
    file paths or bytes, each optionally an ``(image, caption)`` pair; a path must name
    an image file (by extension) and bytes must be one (by magic number), because a
    path can be model-steered and anything else would leave the sandbox or be rejected
    by the LLM. Such an object with a true ``.terminal`` ends the agent's run
    (``CallResponse.terminal``). Other values are JSON-encoded.
    """
    if isinstance(output, str):
        return CallResponse(text=output)
    if hasattr(output, "text") and hasattr(output, "images"):
        text = str(output.text)  # pyright: ignore[reportAttributeAccessIssue]
        images: list[Image] = []
        for index, entry in enumerate(output.images):  # pyright: ignore[reportAttributeAccessIssue]
            image, caption = entry if isinstance(entry, tuple) else (entry, None)
            if isinstance(image, bytes | bytearray):
                name, data = f"image-{index}", bytes(image)
                media_type = image_type(data) or ""
                if not media_type:
                    text += f"\n(dropped {name}: not PNG, JPEG, GIF or WebP bytes)"
                    continue
            else:
                name = str(image)
                media_type = mimetypes.guess_type(name)[0] or ""
                if not media_type.startswith("image/"):
                    text += f"\n(dropped {name}: not an image file)"
                    continue
                data = Path(name).read_bytes()
            source = InlineSource(data_b64=base64.b64encode(data).decode())
            images.append(Image(name=name, media_type=media_type, source=source, caption=caption))
        terminal = bool(getattr(output, "terminal", False))
        return CallResponse(text=text, images=images, terminal=terminal)
    try:
        return CallResponse(text=json.dumps(output, default=str))
    except (TypeError, ValueError):
        return CallResponse(text=str(output))


def failure(error: BaseException) -> CallResponse:
    """An exception as a response the model can correct from; the tail keeps it short."""
    tail = "".join(traceback.format_exception(error)[-3:])
    return CallResponse(error=f"{type(error).__name__}: {error}\n{tail}")


#: The service the host call running in this context serves (``"tools"``), set around each
#: call and inherited by what it starts (tasks, ``asyncio.to_thread``): what a service's shared
#: resources (a pool, a gate) can order their waiting work by. ``None`` outside a host call.
_CALL_SERVICE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "actant_call_service", default=None
)


def current_service() -> str | None:
    """The service the host call running here serves, or ``None`` outside one."""
    return _CALL_SERVICE.get()


async def call_method(instance: object, method: str, args: Mapping[str, object]) -> CallResponse:
    """Validate the arguments, run one service method, and encode its result or its exception.

    A plain ``def`` runs in a worker thread, so it never stalls other calls. An
    ``async def`` runs on the event loop: CPU-heavy or blocking work inside one
    stalls every concurrent call until it awaits, so such a method should be a
    plain ``def`` or hand the work to ``asyncio.to_thread`` itself.
    """
    try:
        params = parameters_model(type(instance), method).model_validate(args)
        kwargs = {name: getattr(params, name) for name in type(params).model_fields}
        function = getattr(instance, method)
        if inspect.iscoroutinefunction(function):
            output = await function(**kwargs)
        else:
            output = await asyncio.to_thread(function, **kwargs)
        return encode_output(output)
    except Exception as error:  # noqa: BLE001 -- a method failure is a result, not a crash
        return failure(error)


async def _maybe_await(value: object) -> object:
    return await value if inspect.isawaitable(value) else value


async def open_instance(cls: type, init: Mapping[str, object]) -> object:
    opener = getattr(cls, "open", None)
    return await _maybe_await(opener(**init)) if opener is not None else cls(**init)


async def run_bounded(
    argv: list[str], timeout: float, *, stdin: bytes | None = None, capture: bool = False
) -> tuple[str | None, bytes]:
    """Run ``argv`` (its process group killed after ``timeout``); its short failure reason
    (``None`` when it exited 0) and, with ``capture``, its stdout."""
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=asyncio.subprocess.DEVNULL if stdin is None else asyncio.subprocess.PIPE,
            # A push lists every file it uploads: not worth holding.
            stdout=asyncio.subprocess.PIPE if capture else asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # a timeout kills s5cmd and anything it started
        )
    except OSError as error:
        return f"could not start: {error}"[:500], b""
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(stdin), timeout)
    except (TimeoutError, asyncio.CancelledError) as stopped:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
        if isinstance(stopped, asyncio.CancelledError):
            raise
        return f"timed out after {timeout:g}s", b""
    if process.returncode:
        tail = stderr.decode(errors="replace").strip()[-500:]
        return f"exited {process.returncode}: {tail}", stdout or b""
    return None, stdout or b""


_idle: dict[tuple[str, str], list[tuple[HTTPConnection, float]]] = {}
_idle_lock = threading.Lock()


def _prune() -> None:
    """Close stale idle connections to every host, so closed sandboxes leave no sockets."""
    now = time.monotonic()
    for slot, pool in list(_idle.items()):
        for connection, since in pool:
            if now - since >= IDLE_REUSE_S:
                connection.close()
        pool[:] = [(c, since) for c, since in pool if now - since < IDLE_REUSE_S]
        if not pool:
            del _idle[slot]


def post(endpoint: Endpoint, path: str, body: bytes, timeout: float) -> tuple[int, bytes]:
    """``POST`` to a host over a pooled keep-alive connection. Blocking: run it in a thread.

    Never sends a call twice. An idle connection that is readable (the server closed
    it, or sent something unasked) is discarded before use. If writing the request
    fails on a reused connection, the server never received a complete request, so
    it is sent again on another connection. Any failure once the request is written
    raises ``OSError``: the call may have run, and repeating it could run it twice.
    """
    url = urlsplit(endpoint.url)
    slot = (url.scheme, url.netloc)
    headers = {Header.CONTENT_TYPE: "application/json", **endpoint.headers}
    target = url.path.rstrip("/") + path
    while True:
        connection = None
        with _idle_lock:
            _prune()
            pool = _idle.get(slot, [])
            while pool and connection is None:
                candidate, _ = pool.pop()
                sock = candidate.sock
                if sock is not None and not select.select([sock], [], [], 0)[0]:
                    connection = candidate
                else:
                    candidate.close()
        reused = connection is not None
        if connection is None:
            factory = HTTPSConnection if url.scheme == "https" else HTTPConnection
            connection = factory(url.netloc, timeout=timeout)
        else:
            assert connection.sock is not None
            connection.sock.settimeout(timeout)
        try:
            connection.request("POST", target, body, headers)
        except OSError:
            connection.close()
            if reused:  # the body is incomplete on the server's side: nothing ran
                continue
            raise
        except BaseException:
            connection.close()
            raise
        try:
            reply = connection.getresponse()
            data = reply.read()
        except BaseException:
            connection.close()
            raise
        if reply.will_close:
            connection.close()
        else:
            with _idle_lock:
                pool = _idle.setdefault(slot, [])
                if len(pool) < MAX_IDLE_PER_HOST:
                    pool.append((connection, time.monotonic()))
                    connection = None
            if connection is not None:
                connection.close()
        return reply.status, data


@dataclass
class _Asked:
    """One ask, from its arrival until it is answered or its asker stops waiting."""

    ask: Ask
    answer: asyncio.Future[AskAnswer]


@dataclass
class _Call:
    """One call id's run: the request that started it, and its task. A call cancelled
    before it arrived has no request and a cancelled task."""

    request: CallRequest | None
    task: asyncio.Future[CallResponse]
    #: ``time.monotonic()`` when the task finished.
    finished: float | None = None

    def finish(self, _: object) -> None:
        self.finished = time.monotonic()


class Host:
    def __init__(
        self,
        services: Mapping[str, type],
        *,
        placed: Mapping[str, ServiceConfig] | None = None,
        token: str | None = None,
        push: PushConfig | None = None,
    ) -> None:
        self.services = dict(services)
        self.methods = {name: frozenset(service_methods(cls)) for name, cls in services.items()}
        self.workers = {
            name: Workers(name, config, _scrub)
            for name, config in (placed or {}).items()
            if config.processes
        }
        self.token = token
        self.push = push
        # Futures, not instances: two parallel first calls share one ``open``.
        self.instances: dict[tuple[str, str], asyncio.Future[object]] = {}
        self._push_due = asyncio.Event()
        self._push_lock = asyncio.Lock()
        self._pending = False
        self._last_attempt: float | None = None
        self._last_success: float | None = None
        self._last_error: str | None = None
        self._failures = 0
        self._shutdown: asyncio.Future[None] | None = None
        self.stop = asyncio.Event()
        self.writers: set[asyncio.StreamWriter] = set()
        #: Running, finished and cancelled calls, by call id (``KEEP_FINISHED_S``).
        self.calls: dict[str, _Call] = {}
        #: What code in the sandbox asks with (``ACTANT_ASK_TOKEN``): asks, nothing else.
        self.ask_token = secrets.token_urlsafe(32)
        #: Asks unanswered, by id; ``untaken`` are those no caller has taken yet.
        self.asked: dict[str, _Asked] = {}
        self.untaken: dict[str, _Asked] = {}
        self._new_ask = asyncio.Condition()

    async def instance(self, service: str, key: str, init: Mapping[str, object]) -> object:
        slot = (service, key)
        future = self.instances.get(slot)
        if future is None:
            opening = open_instance(self.services[service], init)
            future = self.instances[slot] = asyncio.ensure_future(opening)
        try:
            return await future
        except BaseException:
            # A failed ``open``: the next call retries it, unless a retry already replaced
            # this one. A cancelled waiter leaves an ``open`` still running in place.
            if future.done() and self.instances.get(slot) is future:
                del self.instances[slot]
            raise

    async def call(self, request: CallRequest) -> tuple[HTTPStatus, CallResponse]:
        if request.service not in self.services:
            return HTTPStatus.NOT_FOUND, CallResponse(
                error=f"unknown service {request.service!r}; served: {sorted(self.services)}"
            )
        if request.method not in self.methods[request.service]:
            return HTTPStatus.NOT_FOUND, CallResponse(
                error=f"unknown service method {request.method!r}"
            )
        entry = self.calls.get(request.call_id)
        if entry is None:
            self._forget_finished()
            entry = _Call(request, asyncio.create_task(self._run(request)))
            entry.task.add_done_callback(entry.finish)
            self.calls[request.call_id] = entry
        elif entry.request is not None and entry.request != request:
            return HTTPStatus.CONFLICT, CallResponse(
                error=f"call id {request.call_id!r} already names a different call"
            )
        # Shielded: a caller that goes away leaves the call running for a retry to attach.
        await asyncio.wait([entry.task])  # never cancels it
        if entry.task.cancelled():
            return HTTPStatus.OK, CallResponse(error="cancelled: its caller gave up on it")
        return HTTPStatus.OK, entry.task.result()

    async def cancel(self, call_id: str) -> CallResponse:
        """Stop ``call_id``: cancel its task, so an ``async def`` method sees
        ``CancelledError`` at its next await and its cleanup runs (a subprocess it waits on is
        killed by that cleanup). A plain ``def`` in a thread cannot be interrupted and
        finishes on its own. Waits at most ``CANCEL_GRACE_S`` for the task to end."""
        entry = self.calls.get(call_id)
        if entry is None:
            # Cancelled before it arrived: a delayed request for it must not run.
            self._forget_finished()
            tombstone: asyncio.Future[CallResponse] = asyncio.get_running_loop().create_future()
            tombstone.cancel()
            self.calls[call_id] = _Call(None, tombstone, finished=time.monotonic())
            return CallResponse(text="not running")
        if entry.task.done():
            return CallResponse(text="not running")
        entry.task.cancel()
        done, _ = await asyncio.wait([entry.task], timeout=CANCEL_GRACE_S)
        return CallResponse(text="cancelled" if done else "cancelling")

    async def ask(self, ask: Ask) -> AskAnswer:
        """``ask``'s answer from the caller that takes it, or why there is none."""
        asked = _Asked(ask, asyncio.get_running_loop().create_future())
        self.asked[ask.ask_id] = self.untaken[ask.ask_id] = asked
        async with self._new_ask:
            self._new_ask.notify_all()
        try:
            return await asyncio.wait_for(asyncio.shield(asked.answer), ask.timeout_s)
        except TimeoutError:
            why = (
                "no caller took it" if ask.ask_id in self.untaken else "its caller never answered"
            )
            return AskAnswer(
                ask_id=ask.ask_id,
                error=f"AskError: ask {ask.name!r} unanswered after {ask.timeout_s:g} s: {why}",
            )
        finally:
            self.asked.pop(ask.ask_id, None)
            self.untaken.pop(ask.ask_id, None)

    async def take(self, request: AsksRequest, gone: Callable[[], bool] = lambda: False) -> Asks:
        """The untaken asks named in ``request``, or the first to come within its wait.
        Nothing once the poller is ``gone``: a caller that stopped serving closes its poll,
        and the asks stay for another."""
        names = frozenset(request.names)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.wait_s
        async with self._new_ask:
            while True:
                found = [a for a in self.untaken.values() if a.ask.name in names]
                left = deadline - loop.time()
                if gone():
                    return Asks()
                if found or left <= 0:
                    break
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._new_ask.wait(), left)
        for asked in found:
            del self.untaken[asked.ask.ask_id]
        return Asks(asks=[asked.ask for asked in found])

    def answer(self, answer: AskAnswer) -> CallResponse:
        asked = self.asked.get(answer.ask_id)
        if asked is None or asked.answer.done():
            return CallResponse(text="not waiting")
        asked.answer.set_result(answer)
        return CallResponse(text="answered")

    def _forget_finished(self) -> None:
        """Drop finished calls past ``KEEP_FINISHED_S``, then the oldest past
        ``MAX_FINISHED``. Running calls are never dropped."""
        finished = sorted(
            (entry.finished, call_id)
            for call_id, entry in self.calls.items()
            if entry.finished is not None
        )
        expired = time.monotonic() - KEEP_FINISHED_S
        excess = len(finished) - MAX_FINISHED
        for index, (at, call_id) in enumerate(finished):
            if at < expired or index < excess:
                del self.calls[call_id]

    async def _run(self, request: CallRequest) -> CallResponse:
        token = _CALL_SERVICE.set(request.service)
        try:
            workers = self.workers.get(request.service)
            payload = await workers.call(request) if workers is not None else None
            if payload is None:
                instance = await self.instance(request.service, request.key, request.init)
                payload = await call_method(instance, request.method, request.args)
        except Exception as error:  # noqa: BLE001 -- ``open`` failed; report, keep serving
            payload = failure(error)
        finally:
            _CALL_SERVICE.reset(token)
        if self.push:
            self._pending = True
            self._push_due.set()
            payload = payload.model_copy(update={"storage": self.storage_status()})
        return payload

    def storage_status(self) -> StorageStatus:
        """The push status added to call responses."""
        return StorageStatus(
            last_attempt_at=self._last_attempt,
            last_success_at=self._last_success,
            last_error=self._last_error,
            consecutive_failures=self._failures,
            pending=self._pending,
        )

    async def pusher(self) -> None:
        """Push after calls (one running, at most one pending) and every
        ``push.interval_s`` while a completed call is not yet pushed."""
        assert self.push
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._push_due.wait(), self.push.interval_s)
            if self._push_due.is_set() or self._pending:
                self._push_due.clear()
                await self.push_now()

    async def push_now(self) -> None:
        """Run the push command once, bounded by ``push.timeout_s``. Never raises."""
        if not self.push:
            return
        async with self._push_lock:
            self._pending = False
            self._last_attempt = started = time.time()
            error = await self._run_push(self.push)
            if error is None:
                self._last_success, self._last_error, self._failures = started, None, 0
            else:
                # A call during the push set ``_pending`` again; a failure keeps it set.
                self._pending = True
                self._last_error, self._failures = error, self._failures + 1
                print(f"storage push failed: {error}", file=sys.stderr, flush=True)

    @staticmethod
    async def _run_push(push: PushConfig) -> str | None:
        """The push's short failure reason, or ``None`` when it exited 0."""
        return (await run_bounded(push.argv, push.timeout_s))[0]

    def reject(
        self, verb: str, path: str, headers: Mapping[str, str]
    ) -> tuple[HTTPStatus, CallResponse] | None:
        """Why a request is refused before its body is read, or ``None``.
        ``headers`` are keyed by lower-cased name."""
        if path not in set(Route):
            return HTTPStatus.NOT_FOUND, CallResponse(error=f"no route {verb} {path}")
        if verb != "POST":
            return HTTPStatus.METHOD_NOT_ALLOWED, CallResponse(error="use POST")
        # code in the sandbox may ask with its own token, and do nothing else with it
        token = self.ask_token if path == Route.ASK else self.token
        if token is not None and not hmac.compare_digest(
            headers.get(Header.AUTHORIZATION.lower(), ""), f"Bearer {token}"
        ):
            return HTTPStatus.UNAUTHORIZED, CallResponse(error="bad or missing bearer token")
        if int(headers.get(Header.CONTENT_LENGTH.lower()) or 0) > MAX_BODY:
            return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, CallResponse(error="body too large")
        return None

    async def route(self, body: bytes) -> tuple[HTTPStatus, CallResponse]:
        try:
            request = CallRequest.model_validate_json(body)
        except ValidationError as error:
            return HTTPStatus.BAD_REQUEST, CallResponse(error=f"bad call request: {error}")
        return await self.call(request)

    async def connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """HTTP/1.1 with keep-alive: requests on one connection are answered in turn."""
        self.writers.add(writer)
        try:
            close = False
            while not close:
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                except asyncio.IncompleteReadError as error:
                    if error.partial:  # anything but a clean close between requests
                        await respond(
                            writer, HTTPStatus.BAD_REQUEST, CallResponse(error="truncated")
                        )
                    return
                except asyncio.LimitOverrunError:
                    await respond(
                        writer, HTTPStatus.BAD_REQUEST, CallResponse(error="head too large")
                    )
                    return
                status, payload, close = await self.handle(head, reader)
                await respond(writer, status, payload, close=close)
                if self._shutdown is not None and self._shutdown.done() and close:
                    self.stop.set()  # after the reply, so the caller sees shutdown finish
        except ConnectionError:
            pass
        finally:
            self.writers.discard(writer)
            writer.close()

    async def handle(
        self, head: bytes, reader: asyncio.StreamReader
    ) -> tuple[HTTPStatus, BaseModel, bool]:
        """One request: its status, payload, and whether the connection must close."""
        try:
            lines = head.decode("latin-1").split("\r\n")
            verb, target, version = lines[0].split(" ", 2)
            headers: dict[str, str] = {}
            for line in lines[1:]:
                name, sep, value = line.partition(":")
                if sep:
                    headers[name.strip().lower()] = value.strip()
            connection = headers.get(Header.CONNECTION.lower(), "")
            close = version != "HTTP/1.1" or connection.lower() == "close"
            path = target.split("?")[0]
            refused = self.reject(verb, path, headers)
            if refused is not None:
                return *refused, True  # the body is unread: the connection is spent
            body = await reader.readexactly(int(headers.get(Header.CONTENT_LENGTH.lower()) or 0))
        except (ValueError, asyncio.IncompleteReadError) as error:
            bad = CallResponse(error=f"malformed request: {error}")
            return HTTPStatus.BAD_REQUEST, bad, True
        if path == Route.CANCEL:
            try:
                call_id = CancelRequest.model_validate_json(body).call_id
            except ValidationError as error:
                bad = CallResponse(error=f"bad cancel request: {error}")
                return HTTPStatus.BAD_REQUEST, bad, close
            return HTTPStatus.OK, await self.cancel(call_id), close
        if path == Route.SHUTDOWN:
            await self.shutdown()
            return HTTPStatus.OK, CallResponse(text="stopped"), True
        if path in (Route.ASK, Route.ASKS, Route.ANSWER):
            return *(await self.relay(path, body, reader)), close
        return *(await self.route(body)), close

    async def relay(
        self, path: str, body: bytes, reader: asyncio.StreamReader
    ) -> tuple[HTTPStatus, BaseModel]:
        """An ask from the sandbox, a caller's poll for asks, or a caller's answer."""
        try:
            if path == Route.ASK:
                return HTTPStatus.OK, await self.ask(Ask.model_validate_json(body))
            if path == Route.ASKS:
                # a poller sends nothing until answered: EOF or a reset means it left
                def gone() -> bool:
                    return reader.at_eof() or reader.exception() is not None

                return HTTPStatus.OK, await self.take(AsksRequest.model_validate_json(body), gone)
            return HTTPStatus.OK, self.answer(AskAnswer.model_validate_json(body))
        except ValidationError as error:
            return HTTPStatus.BAD_REQUEST, CallResponse(error=f"bad {path} request: {error}")

    async def close_instances(self) -> None:
        await asyncio.gather(*(workers.close() for workers in self.workers.values()))
        for future in self.instances.values():
            if future.done() and not future.cancelled() and future.exception() is None:
                closer = getattr(future.result(), "close", None)
                if closer is not None:
                    with contextlib.suppress(Exception):
                        await _maybe_await(closer())

    def shutdown(self) -> asyncio.Future[None]:
        """Close instances and push storage once more. Runs once; :func:`serve` then exits.

        The push waits for one already running, so it ends within twice ``push.timeout_s``."""
        if self._shutdown is None:
            self._shutdown = asyncio.ensure_future(self._close_and_push())
        return self._shutdown

    async def _close_and_push(self) -> None:
        await self.close_instances()
        await self.push_now()


async def respond(
    writer: asyncio.StreamWriter,
    status: HTTPStatus,
    payload: BaseModel,
    *,
    close: bool = True,
) -> None:
    data = (
        payload.to_json()
        if isinstance(payload, CallResponse)
        else payload.model_dump_json().encode()
    )
    head = [
        f"HTTP/1.1 {status.value} {status.phrase}",
        f"{Header.CONTENT_TYPE}: application/json",
        f"{Header.CONTENT_LENGTH}: {len(data)}",
        *([f"{Header.CONNECTION}: close"] if close else []),
    ]
    writer.write(("\r\n".join(head) + "\r\n\r\n").encode() + data)
    await writer.drain()


async def settle_tasks() -> None:
    """Cancel the tasks a service left running and take their outcomes, before ``asyncio.run``
    would: one that fails as it is cancelled (a client closed under its request) then ends
    quietly instead of printing a traceback at exit. Bounded by :data:`CANCEL_GRACE_S`."""
    rest = asyncio.all_tasks() - {asyncio.current_task()}
    for task in rest:
        task.cancel()
    if rest:
        done, _ = await asyncio.wait(rest, timeout=CANCEL_GRACE_S)
        for task in done:
            if not task.cancelled():
                task.exception()


async def serve(host: Host, bind: str, port: int) -> None:
    """Serve until SIGTERM, SIGINT, SIGHUP or ``POST /v1/shutdown``; on any exit, close
    the instances and push storage once more. Modal's ``terminate`` and timeouts send
    SIGKILL, which nothing can handle: close the sandbox through its handle instead."""
    server = await asyncio.start_server(host.connection, bind, port)
    bound = server.sockets[0].getsockname()[1]
    # before any call: the services, their workers and subprocesses inherit the asks' address
    os.environ[ASK_URL_ENV] = f"http://127.0.0.1:{bound}"
    os.environ[ASK_TOKEN_ENV] = host.ask_token
    print(f"{READY_PREFIX} {bound}", flush=True)
    pusher = asyncio.create_task(host.pusher()) if host.push else None
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        loop.add_signal_handler(signum, host.stop.set)
    try:
        await host.stop.wait()
    finally:
        server.close()
        await host.shutdown()
        if pusher is not None:
            pusher.cancel()
        for writer in list(host.writers):
            writer.close()
        await settle_tasks()


def load_services(config: HostConfig) -> dict[str, type]:
    """``config``'s service classes, imported."""
    return {
        name: load(path if isinstance(path, str) else path.path)
        for name, path in config.services.items()
    }


def main(config: HostConfig, services: Mapping[str, type] | None = None) -> int:
    """Serve ``config`` (its ``services`` when already loaded) until stopped
    (:mod:`actant.infra.sandbox.entry` is the command line)."""
    log_to_stderr()
    scrub(config.scrub)
    services = load_services(config) if services is None else services
    token = os.environ.pop(TOKEN_ENV, None)
    placed = {n: s for n, s in config.services.items() if isinstance(s, ServiceConfig)}
    host = Host(services, placed=placed, token=token, push=config.push)
    asyncio.run(serve(host, config.bind, config.port))
    return 0
