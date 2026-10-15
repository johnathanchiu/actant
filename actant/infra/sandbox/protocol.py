"""The typed messages between a worker, a sandbox's entrypoint and its service host.

HTTP bodies (:class:`CallRequest`, :class:`CallResponse`) are JSON on the wire;
the launch configuration (:class:`EntryConfig`) is one JSON document on the
entrypoint's command line. Both sides parse into these models, so a malformed
message fails validation at the boundary instead of deep inside a handler.
"""

from __future__ import annotations

import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat


class Route(StrEnum):
    #: ``POST`` a :class:`CallRequest`; the reply is a :class:`CallResponse`.
    CALL = "/v1/call"
    #: ``POST`` a :class:`CancelRequest`: the caller gave up on that call; stop it.
    CANCEL = "/v1/cancel"
    #: Close every instance, push storage once more, answer, and exit.
    SHUTDOWN = "/v1/shutdown"
    #: Code in the sandbox ``POST``\ s an :class:`Ask`; the reply is its :class:`AskAnswer`.
    ASK = "/v1/ask"
    #: The caller ``POST``\ s an :class:`AsksRequest`; the reply is the :class:`Asks` waiting.
    ASKS = "/v1/asks"
    #: The caller ``POST``\ s an :class:`AskAnswer` to one ask it took.
    ANSWER = "/v1/answer"


class Header(StrEnum):
    AUTHORIZATION = "Authorization"
    CONNECTION = "Connection"
    CONTENT_LENGTH = "Content-Length"
    CONTENT_TYPE = "Content-Type"


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True)


class CallRequest(_Message):
    service: str
    key: str
    method: str
    init: dict[str, Any] = Field(default_factory=dict)
    args: dict[str, Any] = Field(default_factory=dict)
    #: Names this call. The host runs a call id once: the same request sent again while it
    #: runs, or before its result was delivered, waits for that run instead of starting
    #: another; a different request under a known id is refused (409). A caller that may
    #: send a call again (a retried tool call) gives it a stable id; the default is fresh.
    call_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1)


class CancelRequest(_Message):
    call_id: str = Field(min_length=1)


class Ask(_Message):
    """Something code in the sandbox asks the caller to run (:mod:`actant.infra.sandbox.asks`):
    a handler the caller registered under ``name``, given ``args``."""

    name: str = Field(min_length=1)
    #: JSON only: the caller validates it, and never unpickles what the sandbox sent.
    args: dict[str, Any] = Field(default_factory=dict)
    #: How long the asker waits for an answer, a caller's run of the handler included.
    timeout_s: PositiveFloat = 900.0
    ask_id: str = Field(default_factory=lambda: uuid.uuid4().hex, min_length=1)


class AskAnswer(_Message):
    """What a handler returned for ``ask_id`` (JSON), or why it failed."""

    ask_id: str = Field(min_length=1)
    value: Any = None
    error: str | None = None


class AsksRequest(_Message):
    """A caller's poll: the asks named in ``names`` waiting now, else the first that comes
    within ``wait_s``."""

    names: list[str] = Field(min_length=1)
    wait_s: float = Field(default=20.0, ge=0, le=60)


class Asks(_Message):
    """The asks a poll took: each is now the polling caller's to answer."""

    asks: list[Ask] = Field(default_factory=list)


class InlineSource(_Message):
    #: The bytes, base64-encoded in the response.
    data_b64: str


class Image(_Message):
    """One image a service method returned. ``name`` is its sandbox-relative path, or
    ``image-<n>`` for bytes. Images cross the sandbox boundary only as bytes: the sandbox
    and the worker keep separate storage, so the worker stores them in its own
    (:func:`actant.tools.service.to_tool_result`)."""

    name: str
    media_type: str
    source: InlineSource
    #: What the image shows; the model reads it right before the image, in place of
    #: ``Image <name>:``.
    caption: str | None = None


class StorageStatus(_Message):
    """A pushing host's storage status, on every call response and on
    ``ToolResult.metadata[MetadataKey.STORAGE]`` (as JSON: read it back with
    ``StorageStatus.model_validate``)."""

    #: Unix time the latest push started.
    last_attempt_at: float | None = None
    #: Unix time the latest successful push started.
    last_success_at: float | None = None
    #: Short reason the latest push failed; ``None`` once one succeeds.
    last_error: str | None = None
    #: Failed pushes since the last success.
    consecutive_failures: int = 0
    #: Calls completed that no successful push has covered.
    pending: bool = False


class CallResponse(_Message):
    text: str = ""
    images: list[Image] = Field(default_factory=list)
    error: str | None = None
    #: The method's result ends the agent's run, as a terminal tool result does
    #: (``MetadataKey.TERMINAL``). Never set on an error.
    terminal: bool = False
    #: Only from a host that pushes storage; absent on the wire otherwise.
    storage: StorageStatus | None = None

    def to_json(self) -> bytes:
        exclude = {"storage"} if self.storage is None else None
        return self.model_dump_json(exclude=exclude).encode()


class PushConfig(_Message):
    """The host's storage push: run ``argv`` after calls and every ``interval_s`` while
    calls are unpushed; kill it after ``timeout_s``."""

    argv: list[str] = Field(min_length=1)
    interval_s: PositiveFloat = 60.0
    timeout_s: PositiveFloat = 300.0


class ServiceConfig(_Message):
    """A service served from worker processes beside the host (:mod:`actant.infra.sandbox.processes`):
    its keys' calls leave the host's interpreter, so they never queue for its GIL."""

    #: ``"pkg.mod:Class"``.
    path: str
    #: Worker processes; each key is served by one, dealt in turn on its first call.
    #: ``0`` serves the service in the host.
    processes: int = Field(default=0, ge=0)
    #: Each worker's environment over the host's (its share of a pool, say).
    env: dict[str, str] = Field(default_factory=dict)


class WorkerConfig(_Message):
    """``python -m actant.infra.sandbox.worker '<WorkerConfig JSON>' <fd>``: one worker of a service."""

    service: str
    path: str
    scrub: list[str] = Field(default_factory=list)


class HostConfig(_Message):
    #: Service name to ``"pkg.mod:Class"``, or a :class:`ServiceConfig` placing it.
    services: dict[str, str | ServiceConfig] = Field(min_length=1)
    #: ``0`` picks a free port.
    port: int = Field(default=8080, ge=0, le=65535)
    bind: str = "0.0.0.0"
    #: Names :func:`actant.infra.sandbox.host.script_env` removes.
    scrub: list[str] = Field(default_factory=list)
    push: PushConfig | None = None


class StampConfig(_Message):
    """Alongside a pull, list ``prefix`` with ``argv`` (``s5cmd --json ls``) and give each
    restored file under ``root`` its object's mtime, except under the ``skip`` prefixes
    (read-only mounts)."""

    argv: list[str] = Field(min_length=1)
    prefix: str
    root: str
    skip: list[str] = Field(default_factory=list)


class SeedConfig(_Message):
    """A new run's files: when the run's prefix is empty, pull ``argv`` (the seed) onto the
    disk while ``copy_argv`` copies the seed into the run's prefix, then write the marker.
    Startup waits for all of it."""

    argv: list[str] = Field(min_length=1)
    copy_argv: list[str] = Field(min_length=1)
    #: Writes the marker (from empty stdin) once the copy finished.
    write_marker_argv: list[str] = Field(min_length=1)
    #: Lists the marker: a run's prefix with files and no marker is incompletely seeded.
    check_marker_argv: list[str] = Field(min_length=1)
    stamp: StampConfig | None = None


class PullConfig(_Message):
    """One more pull onto the disk: ``argv``, with ``stamp`` alongside it."""

    argv: list[str] = Field(min_length=1)
    stamp: StampConfig | None = None


class RestoreConfig(_Message):
    #: Pulls the run's prefix onto the disk; each command failing or exceeding
    #: ``timeout_s`` fails startup.
    argv: list[str] = Field(min_length=1)
    timeout_s: PositiveFloat = 1800.0
    stamp: StampConfig | None = None
    #: Used only when the run's prefix is empty.
    seed: SeedConfig | None = None
    #: Other inputs (read-only, never pushed), pulled alongside with the same retries;
    #: an empty one is not a failure.
    also: list[PullConfig] = []


class EntryConfig(_Message):
    """``python -m actant.infra.sandbox.entry '<EntryConfig JSON>'``: restore, then serve (or idle)."""

    restore: RestoreConfig | None = None
    host: HostConfig | None = None
