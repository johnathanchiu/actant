"""The Modal backend: a ``modal.Sandbox`` whose files are backed by a bucket prefix.

Files live in the product's object storage (S3, R2, or MinIO in development)
under a per-sandbox prefix, in one of two ways (``SandboxSpec.storage``):

``"mount"``
    The prefix is mounted with ``CloudBucketMount``. Whole-file writes only (no
    append, rename or seek). The bucket keys go to the mount, never the process.
``"disk_sync"``
    Files live on the container's own disk under :data:`DISK_PATH`, with normal
    POSIX semantics. ``open`` restores the prefix onto the disk with s5cmd (an empty
    prefix restores ``SandboxSpec.seed`` instead, copied into the prefix at the same
    time and then marked done) and :meth:`ModalSandbox.sync` pushes it back, deleting
    remote files removed locally; a service host also pushes after its calls and every
    ``sync_interval_s``, each push bounded by ``sync_timeout_s``, and ``close``
    pushes once more. Restored files get their objects' mtimes, so a push
    uploads only what changed. A read-only input too large to pull
    (a capture) can be mounted into the disk instead (`SandboxSpec.mounts`);
    no pull or push touches a mount's path. The tradeoff: s5cmd
    runs in the container, so the bucket keys are in the sandbox's environment;
    list them in ``scrub_env`` so agent-run code does not see them, and give each
    sandbox keys scoped to its own prefixes (``bucket_credentials``), since
    scrubbing does not keep them from code that reads the host's environment. The
    image needs s5cmd (:func:`with_s5cmd`).

Either way a dead sandbox reopens on the same prefix. ``secret_name`` names a
Modal secret holding ``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY`` (plus
``AWS_REGION``: ``auto`` for R2, ``us-east-1`` for MinIO), the same keys for every
sandbox; ``bucket_credentials`` instead mints them per sandbox at each open, for what
its storage touches (:meth:`ModalSandboxProvider.access`). The endpoint comes from ``endpoint_url`` (any https URL, a
cloudflared tunnel included); s5cmd uses path-style addressing for any custom
endpoint, which MinIO needs.

A spec's services are served by :mod:`actant.infra.sandbox.host`, launched as the
sandbox entrypoint through :mod:`actant.infra.sandbox.entry` (which restores
``disk_sync`` storage first). Readiness is a TCP probe on the host's port: the
host binds only after the restore and the service imports. The endpoint is a
Modal connect token for that port: Modal's proxy authenticates each request and
no port is exposed publicly. The token is minted with the worker's Modal client
on first use, cached on the handle, and re-minted only when the proxy rejects it,
so nothing secret is persisted. The provider keeps the handles it made, so the
per-call ``attach`` is one ``poll``. The image must have actant and
the services' package installed.

Requires the ``modal`` extra. Imported lazily so the package stays importable
without it.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import shlex
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from http import HTTPStatus
from itertools import takewhile
from typing import Any
from urllib.parse import urlsplit

import actant.infra.sandbox.entry as entry
import actant.infra.sandbox.host as host
from actant.infra.sandbox.access import SETUP_TIMEOUT_S, AccessSetup, SandboxAccess, run_argv
from actant.infra.temporal import heartbeating
from actant.infra.sandbox.base import (
    BucketAccess,
    Endpoint,
    Entry,
    ExecResult,
    Location,
    Mount,
    Restore,
    Sandbox,
    SandboxSpec,
    Storage,
    inside as _inside,
)
from actant.infra.sandbox.protocol import (
    EntryConfig,
    Header,
    HostConfig,
    PullConfig,
    PushConfig,
    RestoreConfig,
    Route,
    SeedConfig,
    StampConfig,
)

MOUNT_PATH = "/mnt/sandbox"
DISK_PATH = "/root/sandbox"
THREAD_TAG = "actant_thread"
_log = logging.getLogger(__name__)
#: A pull's s5cmd flags. A failed request (one part of an object: a ranged read) is
#: retried on its own, keeping the parts already fetched; 16 MiB parts bound what a
#: retry refetches, and 8 at a time keep one large object moving.
PULL_FLAGS = ("--retry-count", "20", "sync", "--concurrency", "8", "--part-size", "16")
#: Slack over a command's own timeout for Modal's API round trips.
API_SLACK_S = 60
S5CMD_VERSION = "2.3.0"
#: Appended to a pushed prefix (not inside it) for its seed marker object.
SEED_MARKER_SUFFIX = ".actant-seeded"
S5CMD_URL = (
    f"https://github.com/peak/s5cmd/releases/download/v{S5CMD_VERSION}/"
    f"s5cmd_{S5CMD_VERSION}_Linux-64bit.tar.gz"
)

_LS = (
    "import glob, json, os, sys\n"
    "root, pattern = sys.argv[1], sys.argv[2]\n"
    "out = []\n"
    "for p in sorted(glob.glob(os.path.join(root, pattern), recursive=True)):\n"
    "    if os.path.isfile(p):\n"
    "        s = os.stat(p)\n"
    "        out.append([os.path.relpath(p, root), s.st_size, s.st_mtime])\n"
    "print(json.dumps(out))\n"
)


@dataclass
class ModalSandboxProvider:
    """``app_name`` groups the sandboxes on Modal; the bucket settings describe storage.

    ``secret_name`` is a Modal secret holding the bucket's access keys. With
    ``storage="mount"`` the mount consumes it and the process never sees it;
    with ``"disk_sync"`` it is in the sandbox environment for s5cmd.
    ``bucket_credentials`` takes its place with keys minted for one sandbox.
    """

    app_name: str
    bucket: str
    key_prefix: str = "sandboxes/"
    endpoint_url: str | None = None
    secret_name: str | None = None
    #: The bucket keys for one sandbox (same names as ``secret_name``'s, plus
    #: ``AWS_SESSION_TOKEN`` for temporary ones), asked at every open with its id and what
    #: its storage touches, so a reopened sandbox gets fresh ones. Sent with
    #: ``modal.Secret.from_dict``, never recorded; ``AWS_REGION`` defaults to ``us-east-1``.
    #: Takes precedence over ``secret_name``.
    bucket_credentials: Callable[[str, BucketAccess], Awaitable[Mapping[str, str]]] | None = None
    #: The image for a spec without one: a spec reopened from its record
    #: (``actant.infra.sandbox.store``) has none, as an image is not data.
    image: Any = None
    #: Environment every sandbox of this provider gets, sent as a Modal secret and never
    #: recorded with a spec: the place for credentials the services need.
    env: Mapping[str, str] | None = None
    client: Any = None
    # ponytail: handles of closed sandboxes stay until their id is attached again
    _live: dict[str, tuple[Any, ModalSandbox]] = field(
        default_factory=dict, init=False, repr=False
    )

    async def open(self, spec: SandboxSpec, *, sandbox_id: str) -> Sandbox:
        # An open waits up to spec.restore_timeout_s on its restore: the caller's activity beats.
        async with heartbeating():
            return await self._open(spec, sandbox_id)

    async def _open(self, spec: SandboxSpec, sandbox_id: str) -> Sandbox:
        # Before any Modal call: a missing public endpoint fails here, not in a container.
        config = self.entry_config(spec, sandbox_id)
        modal = importlib.import_module("modal")
        app = await modal.App.lookup.aio(self.app_name, create_if_missing=True, client=self.client)
        if self.bucket_credentials is not None:
            keys = await self.bucket_credentials(sandbox_id, self.access(spec, sandbox_id))
            bucket_secret = modal.Secret.from_dict({"AWS_REGION": "us-east-1", **keys})
        elif self.secret_name:
            bucket_secret = modal.Secret.from_name(self.secret_name)
        else:
            bucket_secret = None
        secrets = [modal.Secret.from_name(name) for name in spec.secrets]
        if self.env:
            secrets.append(modal.Secret.from_dict(dict(self.env)))
        disk_sync = spec.storage == Storage.DISK_SYNC
        if disk_sync:
            root = DISK_PATH
            volumes = {
                _disk(m.path): modal.CloudBucketMount(
                    m.source.bucket,
                    key_prefix=m.source.prefix or None,
                    bucket_endpoint_url=self.endpoint_url,
                    secret=bucket_secret,
                    read_only=True,
                )
                for m in self._plan(spec, sandbox_id).mounts
            }
            if bucket_secret is not None:
                secrets.append(bucket_secret)
        else:  # Storage.MOUNT; SandboxSpec rejects anything else
            root = MOUNT_PATH
            volumes = {
                MOUNT_PATH: modal.CloudBucketMount(
                    self.bucket,
                    key_prefix=f"{self.key_prefix}{sandbox_id}/",
                    bucket_endpoint_url=self.endpoint_url,
                    secret=bucket_secret,
                )
            }
        command: list[str] = []
        probe = None
        if disk_sync or spec.services:
            command = ["python", "-m", entry.__name__, config.model_dump_json()]
            if disk_sync:
                probe = modal.Probe.with_exec("test", "-f", entry.READY_FILE)
            if spec.services:
                probe = modal.Probe.with_tcp(spec.service_port)
        sandbox = await modal.Sandbox.create.aio(
            *command,
            app=app,
            image=spec.image if spec.image is not None else self.image,
            cpu=spec.cpu,
            memory=spec.memory_mb,
            gpu=spec.gpu,
            region=list(spec.region) if isinstance(spec.region, tuple) else spec.region,
            timeout=spec.timeout_s,
            idle_timeout=spec.idle_timeout_s,
            **self._network(spec),
            # The host and s5cmd need these; ``exec`` removes ``scrub_env`` per command.
            secrets=secrets,
            env=dict(spec.env) or None,
            # ``attach`` gets no sandbox id; the tag carries it for ``sync``.
            tags={THREAD_TAG: sandbox_id},
            volumes=volumes,
            workdir=root,
            readiness_probe=probe,
            client=self.client,
        )
        if probe is not None:
            try:
                await sandbox.wait_until_ready.aio(timeout=spec.restore_timeout_s)
            except Exception as exc:
                detail = ""
                if await sandbox.poll.aio() is not None:  # exited: its stderr is complete
                    detail = (await sandbox.stderr.read.aio())[-4000:]
                with contextlib.suppress(Exception):
                    await sandbox.terminate.aio()
                raise RuntimeError(
                    f"sandbox {sandbox_id} never became ready: {exc}\n{detail}"
                ) from exc
            except asyncio.CancelledError:
                # Not an ``Exception``: without this a sandbox cancelled before it was
                # ready runs on, unowned, until its own timeout. Shielded, so a second
                # cancellation still leaves the terminate running.
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(asyncio.shield(sandbox.terminate.aio()), API_SLACK_S)
                raise
        return self._handle(sandbox, spec, sandbox_id)

    async def attach(self, spec: SandboxSpec, provider_id: str) -> Sandbox:
        live = self._live.get(provider_id)
        if live is None:
            modal = importlib.import_module("modal")
            try:
                sandbox = await modal.Sandbox.from_id.aio(provider_id, client=self.client)
            except Exception as exc:  # noqa: BLE001 -- any lookup failure means "gone"
                raise KeyError(provider_id) from exc
            if await sandbox.poll.aio() is not None:
                raise KeyError(provider_id)
            # A live sandbox still has its disk: nothing to restore.
            sandbox_id = (await sandbox.get_tags.aio())[THREAD_TAG]
            return self._handle(sandbox, spec, sandbox_id)
        sandbox, handle = live
        if await sandbox.poll.aio() is not None:
            del self._live[provider_id]
            raise KeyError(provider_id)
        return handle

    def _handle(self, sandbox: Any, spec: SandboxSpec, sandbox_id: str) -> ModalSandbox:
        disk_sync = spec.storage == Storage.DISK_SYNC
        handle = ModalSandbox(
            sandbox,
            spec.env,
            root=DISK_PATH if disk_sync else MOUNT_PATH,
            sync_argv=self.sync_argv(spec, sandbox_id) if disk_sync else None,
            push_argv=partial(self.push_argv, spec, sandbox_id) if disk_sync else None,
            sync_timeout_s=spec.sync_timeout_s,
            scrub_env=spec.scrub_env,
            service_port=spec.service_port if spec.services else None,
        )
        self._live[handle.id] = (sandbox, handle)
        return handle

    def _network(self, spec: SandboxSpec) -> dict[str, list[str]]:
        """Outbound allowlists for ``spec.network=False``.

        Not ``block_network``: that also cuts the inbound connect-token proxy and
        rejects a TCP probe. An empty allowlist denies all outbound traffic; a
        ``disk_sync`` sandbox may still reach its bucket endpoint.
        """
        if spec.network:
            return {}
        if spec.storage != Storage.DISK_SYNC:
            return {"outbound_cidr_allowlist": []}
        bucket_host = urlsplit(self.endpoint_url or "").hostname
        if bucket_host is None:
            raise ValueError(
                "disk_sync without network needs endpoint_url: s5cmd may reach only that host"
            )
        return {"outbound_domain_allowlist": [bucket_host]}

    def entry_config(
        self, spec: SandboxSpec, sandbox_id: str, *, size_only: bool = False
    ) -> EntryConfig:
        """The entrypoint's config: restore a ``disk_sync`` disk, then serve the services.

        ``size_only`` compares a file already on the disk with its object by size alone
        (s5cmd ``--size-only``): for pulling the restore again into a sandbox that is
        already up, where a file pulled early is newer than its object and is kept."""
        disk_sync = spec.storage == Storage.DISK_SYNC
        restore = push = None
        if disk_sync:
            plan = self._plan(spec, sandbox_id)
            pushed, others, mounts = plan.pushed, plan.others, plan.mounts
            restore = RestoreConfig(
                argv=self._pull_argv(pushed, mounts, size_only=size_only),
                timeout_s=spec.restore_timeout_s,
                stamp=self._stamp_config(pushed, mounts),
                seed=None if spec.seed is None else self._seed_config(pushed, spec.seed, mounts),
                also=[
                    PullConfig(
                        argv=self._pull_argv(r, mounts, size_only=size_only),
                        stamp=self._stamp_config(r, mounts),
                    )
                    for r in others
                ],
            )
            push = PushConfig(
                argv=self.sync_argv(spec, sandbox_id),
                interval_s=spec.sync_interval_s,
                timeout_s=spec.sync_timeout_s,
            )
        served = None
        if spec.services:
            served = HostConfig(
                services=dict(spec.services),
                port=spec.service_port,
                bind="0.0.0.0",
                scrub=list(spec.scrub_env),
                push=push,
            )
        return EntryConfig(restore=restore, host=served)

    def own_location(self, sandbox_id: str) -> Location:
        """A sandbox's own prefix: ``<key_prefix><sandbox_id>/`` in :attr:`bucket`."""
        return Location(self.bucket, f"{self.key_prefix}{sandbox_id}/")

    def access(self, spec: SandboxSpec, sandbox_id: str) -> BucketAccess:
        """What the sandbox's storage touches: its own prefix (``mount``), or its restore
        plan's pushed entry written, its other entries, mounts and seed read, and the seed's
        marker written (``disk_sync``)."""
        if spec.storage != Storage.DISK_SYNC:
            return BucketAccess((self.own_location(sandbox_id),), (), (), spec.timeout_s)
        plan = self._plan(spec, sandbox_id)
        read = [r.source for r in plan.others] + [m.source for m in plan.mounts]
        objects: tuple[str, ...] = ()
        if spec.seed is not None:
            read.append(Location(self.bucket, spec.seed))
            objects = (self._marker(plan.pushed.source),)
        return BucketAccess((plan.pushed.source,), tuple(read), objects, spec.timeout_s)

    def _plan(self, spec: SandboxSpec, sandbox_id: str) -> _Plan:
        """The spec's restore plan (by default the sandbox's own prefix at the root): its pushed
        entry, the other entries and the mounts, checked."""
        plan = list(spec.restore) or [Restore(self.own_location(sandbox_id), "", push=True)]
        mounts = list(spec.mounts)
        pushed = [r for r in plan if r.push]
        if len(pushed) != 1:
            raise ValueError(f"a restore plan pushes exactly one entry, not {len(pushed)}")
        if len({r.path for r in plan}) != len(plan):
            raise ValueError("a restore plan's paths are distinct")
        for i, mount in enumerate(mounts):
            if any(_inside(r.path, mount.path) for r in plan):
                raise ValueError(f"a restore entry is at or under mount {mount.path!r}")
            if any(_inside(mount.path, m.path) or _inside(m.path, mount.path) for m in mounts[:i]):
                raise ValueError(f"mount {mount.path!r} overlaps another mount")
        return _Plan(pushed[0], [r for r in plan if not r.push], mounts)

    def _s5cmd(self, *args: str) -> list[str]:
        endpoint = ["--endpoint-url", self.endpoint_url] if self.endpoint_url else []
        return ["s5cmd", *endpoint, *args]

    def sync_argv(self, spec: SandboxSpec, sandbox_id: str) -> list[str]:
        """Push the plan's pushed entry to its prefix, excluding the other entries inside it
        and the spec's ``push_exclude`` folders (relative to it); then each ``push_include``
        glob, under every other exclude, to the keys the full push would give its files.
        Links are never followed: a link only points at a file the disk already holds (a
        pushed one, which the push sends at its own path) or one that is not the pushed
        entry's to send (a restore entry pulled read-only, an excluded folder, a mount), and
        following one would upload that file again under the link's path.
        Files removed locally stay in the bucket: mirroring (``--delete``) needs S3's batch
        DeleteObjects, which Supabase's S3 gateway does not serve (``InvalidRequest: must
        have required property 'Body'``) and one such push failure loses a finished run's
        last files."""
        plan = self._plan(spec, sandbox_id)
        pushed = plan.pushed
        skipped = [path for path in _skipped(spec, plan) if _inside(path, pushed.path)]
        root, url = _disk(pushed.path), pushed.source.url
        sync = self._s5cmd("sync", "--no-follow-symlinks", *_excludes(skipped), f"{root}/", url)
        if not spec.push_include:
            return sync
        held = [r.path for r in plan.others] + [m.path for m in plan.mounts]
        syncs = [sync]
        for glob in spec.push_include:
            prefix = _literal_dir(glob)
            folder = f"{pushed.path}/{prefix}" if pushed.path else prefix
            folder = folder.rstrip("/")
            if any(_inside(folder, path) for path in held if _inside(path, pushed.path)):
                raise ValueError(f"push_include {glob!r} is inside a restore entry or a mount")
            # Every exclude but the folders the glob is carved out of still applies, and
            # s5cmd keys a wildcard's files by their path below its literal folders.
            kept = [path for path in skipped if not _inside(folder, path)]
            syncs.append(
                self._s5cmd(
                    "sync",
                    "--no-follow-symlinks",
                    *_excludes(kept),
                    f"{root}/{glob}",
                    url + prefix,
                )
            )
        return ["sh", "-c", " && ".join(shlex.join(argv) for argv in syncs)]

    def push_argv(self, spec: SandboxSpec, sandbox_id: str, paths: Sequence[str]) -> list[str]:
        """Push just ``paths``, files relative to the disk, one at a time in the given order.
        A failed copy stops the rest, so a path listed last reaches the bucket only after
        every one before it did. Each must be inside the pushed entry and outside what
        :meth:`sync_argv` skips."""
        plan = self._plan(spec, sandbox_id)
        pushed, skipped = plan.pushed, _skipped(spec, plan)
        copies: list[str] = []
        for path in paths:
            if (
                path == pushed.path
                or not _inside(path, pushed.path)
                or any(_inside(path, s) for s in skipped)
            ):
                raise ValueError(f"{path!r} is not a file the push sends")
            key = path[len(pushed.path) + 1 :] if pushed.path else path
            argv = self._s5cmd("cp", "--no-follow-symlinks", _disk(path), pushed.source.url + key)
            copies.append(shlex.join(argv))
        return ["sh", "-c", " && ".join(copies)]

    def _seed_config(self, pushed: Restore, seed: str, mounts: Sequence[Mount]) -> SeedConfig:
        """Pull ``seed`` onto a new disk while copying it into its pushed prefix."""
        source = Restore(Location(self.bucket, seed), pushed.path, push=False)
        marker = self._marker(pushed.source)
        return SeedConfig(
            argv=self._pull_argv(source, mounts),
            copy_argv=self._s5cmd("cp", f"{source.source.url}*", pushed.source.url),
            write_marker_argv=self._s5cmd("pipe", marker),
            check_marker_argv=self._s5cmd("ls", marker),
            stamp=self._stamp_config(source, mounts),
        )

    def seed_marker(self, spec: SandboxSpec, sandbox_id: str) -> str:
        """The object that says a sandbox's seed copy finished: a sibling of its pushed prefix
        (``sandboxes/t1`` + :data:`SEED_MARKER_SUFFIX`), so no pull or push touches it."""
        return self._marker(self._plan(spec, sandbox_id).pushed.source)

    @staticmethod
    def _marker(location: Location) -> str:
        return f"{location.url.rstrip('/')}{SEED_MARKER_SUFFIX}"

    def _pull_argv(
        self, restore: Restore, mounts: Sequence[Mount], *, size_only: bool = False
    ) -> list[str]:
        """Pull an entry onto the disk (never deletes), skipping the mounts inside it."""
        flags: list[str] = list(PULL_FLAGS)
        if size_only:
            flags.insert(flags.index("sync") + 1, "--size-only")
        # For a bucket source, s5cmd 2.3 matches an object's whole key.
        excludes = [
            arg
            for relative in _mounted(restore, mounts)
            for arg in ("--exclude", f"{restore.source.prefix}{relative}/*")
        ]
        return self._s5cmd(*flags, *excludes, f"{restore.source.url}*", f"{_disk(restore.path)}/")

    def _stamp_config(self, restore: Restore, mounts: Sequence[Mount]) -> StampConfig:
        """List an entry alongside its pull, so pulled files keep their objects' mtimes."""
        argv = ["s5cmd", "--json", *self._s5cmd("ls", f"{restore.source.url}*")[1:]]
        return StampConfig(
            argv=argv,
            prefix=restore.source.url,
            root=_disk(restore.path),
            skip=[f"{restore.source.url}{relative}/" for relative in _mounted(restore, mounts)],
        )


@dataclass(frozen=True)
class _Plan:
    pushed: Restore
    others: list[Restore]
    mounts: list[Mount]


def _skipped(spec: SandboxSpec, plan: _Plan) -> list[str]:
    """What a push leaves out: the other restore entries, the mounts and ``push_exclude``."""
    pushed = plan.pushed
    skipped = [r.path for r in plan.others] + [m.path for m in plan.mounts]
    return skipped + [
        f"{pushed.path}/{folder}" if pushed.path else folder for folder in spec.push_exclude
    ]


def _mounted(restore: Restore, mounts: Sequence[Mount]) -> list[str]:
    """The paths of the mounts inside ``restore``'s, relative to it."""
    start = len(restore.path) + 1 if restore.path else 0
    return [m.path[start:] for m in mounts if _inside(m.path, restore.path)]


def _excludes(paths: Sequence[str]) -> list[str]:
    # s5cmd 2.3 matches a local file's absolute path, less its leading "/".
    return [arg for path in paths for arg in ("--exclude", f"{_disk(path).lstrip('/')}/*")]


def _literal_dir(glob: str) -> str:
    """The folders of ``glob`` before its first wildcard, as a key prefix (``"scenes/"``)."""
    folders = glob.split("/")[:-1]
    literal = list(takewhile(lambda f: not any(c in f for c in "*?["), folders))
    return "".join(f"{f}/" for f in literal)


def _disk(path: str) -> str:
    return f"{DISK_PATH}/{path}" if path else DISK_PATH


def with_s5cmd(image: Any) -> Any:
    """``image`` with the pinned s5cmd binary in ``/usr/local/bin`` (``disk_sync`` needs it)."""
    return image.run_commands(
        f"curl -fsSL {S5CMD_URL} | tar -xz -C /usr/local/bin s5cmd", "s5cmd version"
    )


class ModalSandbox:
    def __init__(
        self,
        sandbox: Any,
        env: Mapping[str, str],
        *,
        root: str = MOUNT_PATH,
        sync_argv: Sequence[str] | None = None,
        push_argv: Callable[[Sequence[str]], list[str]] | None = None,
        scrub_env: Sequence[str] = (),
        service_port: int | None = None,
        sync_timeout_s: float = 300.0,
    ) -> None:
        self._sandbox = sandbox
        self._sync_timeout = sync_timeout_s
        self._env = dict(env)
        self._scrub = tuple(scrub_env)
        self._root = root
        self._sync_argv = list(sync_argv) if sync_argv else None
        self._push_argv = push_argv
        self.id = str(sandbox.object_id)
        self._service_port = service_port
        self._endpoint: Endpoint | None = None
        self._access = AccessSetup(root, self._as_root)

    async def endpoint(self, *, refresh: bool = False) -> Endpoint | None:
        """A connect token for the service port, minted once and again on ``refresh``.

        Modal documents no expiry; a token is re-minted only after the proxy answers 401.
        """
        if self._service_port is None:
            return None
        if self._endpoint is None or refresh:
            creds = await self._sandbox.create_connect_token.aio(port=self._service_port)
            self._endpoint = Endpoint(creds.url, {Header.AUTHORIZATION: f"Bearer {creds.token}"})
        return self._endpoint

    @staticmethod
    def _check(path: str) -> str:
        if path.startswith("/") or ".." in path.split("/"):
            raise ValueError(f"path escapes the sandbox: {path!r}")
        return path

    async def read(self, path: str) -> bytes:
        return await self._sandbox.filesystem.read_bytes.aio(f"{self._root}/{self._check(path)}")

    async def write(self, path: str, data: bytes) -> None:
        target = f"{self._root}/{self._check(path)}"
        await self._sandbox.filesystem.make_directory.aio(target.rpartition("/")[0])
        await self._sandbox.filesystem.write_bytes.aio(data, target)

    async def ls(self, pattern: str) -> list[Entry]:
        pattern = self._check(pattern)
        result = await self.exec(["python", "-c", _LS, self._root, pattern], timeout=60)
        if result.returncode != 0:
            raise RuntimeError(f"ls failed: {result.stderr}")
        return [Entry(p, s, m) for p, s, m in json.loads(result.stdout or "[]")]

    async def exec(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        timeout: float,
        env: Mapping[str, str] | None = None,
        access: SandboxAccess | None = None,
    ) -> ExecResult:
        # The SDK drops ``None`` values from ``env`` rather than unsetting them, and
        # secrets are container-wide, so ``env -u`` (argv, no shell) removes them here.
        unset = [f"-u{name}" for name in self._scrub if name not in (env or {})]
        prefix = ["env", *unset] if unset else []
        async with heartbeating():
            if access is not None:
                await self._access.ready(access)
                argv = run_argv(access, argv)
            return await self._run([*prefix, *argv], cwd=cwd, timeout=timeout, env=env)

    async def _as_root(self, argv: list[str]) -> ExecResult:
        return await self._run(argv, timeout=SETUP_TIMEOUT_S)

    async def _run(
        self,
        argv: Sequence[str],
        *,
        cwd: str | None = None,
        timeout: float,
        env: Mapping[str, str] | None = None,
    ) -> ExecResult:
        workdir = f"{self._root}/{self._check(cwd)}" if cwd else self._root
        # ``timeout`` runs inside the container, so the process group dies
        # there; 124 is its exit code, the same one the local backend uses.
        process = await self._sandbox.exec.aio(
            "timeout", str(int(timeout)), *argv, workdir=workdir, env={**self._env, **(env or {})}
        )
        stdout, stderr = await process.stdout.read.aio(), await process.stderr.read.aio()
        code = await process.wait.aio()
        return ExecResult(code, stdout, stderr, timed_out=code == 124)

    async def sync(self, paths: Sequence[str] | None = None) -> ExecResult:
        """Push the disk to the bucket prefix (``disk_sync``), or just ``paths`` in their
        order (:meth:`ModalSandboxProvider.push_argv`). A no-op for a mount."""
        if self._sync_argv is None or paths == []:
            return ExecResult(0, "", "")
        if paths is None:
            argv = self._sync_argv
        elif self._push_argv is not None:
            argv = self._push_argv(paths)
        else:
            raise ValueError("this sandbox was opened without a scoped push")
        # Unscrubbed: s5cmd needs the bucket keys that ``scrub_env`` usually lists.
        async with heartbeating():
            return await self._bounded_sync(argv)

    async def _bounded_sync(self, argv: Sequence[str]) -> ExecResult:
        """The push, killed in the container after ``sync_timeout_s``; a Modal API call that
        hangs past that plus :data:`API_SLACK_S` is reported as timed out, never awaited."""
        try:
            return await asyncio.wait_for(
                self._run(argv, timeout=self._sync_timeout),
                self._sync_timeout + API_SLACK_S,
            )
        except TimeoutError:
            return ExecResult(124, "", "sync did not return in time\n", timed_out=True)

    async def close(self) -> None:
        """Stop the service host gracefully (its instances close and it pushes a ``disk_sync``
        disk), or push the disk here when there is no host; then terminate.

        Best effort, bounded, and never raises. Modal's ``terminate``, ``timeout`` and ``idle_timeout``
        kill the container outright, so this is the only path on which ``close`` runs.
        """
        if not await self._stop_host() and self._sync_argv is not None:
            try:
                pushed = await self._bounded_sync(self._sync_argv)
                if pushed.returncode:
                    tail = pushed.stderr[-500:]
                    _log.warning("%r: final push exited %d: %s", self, pushed.returncode, tail)
            except Exception:  # noqa: BLE001 -- close never raises
                _log.warning("%r: final push failed", self, exc_info=True)
        # ``terminate`` only requests the stop; wait so ``attach`` sees it finished.
        # ``wait`` raises for a sandbox that ended by timeout; that is still closed.
        try:
            await asyncio.wait_for(self._sandbox.terminate.aio(), API_SLACK_S)
        except Exception:  # noqa: BLE001 -- close never raises
            _log.warning("%r: terminate failed", self, exc_info=True)
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._sandbox.wait.aio(raise_on_termination=False), API_SLACK_S)

    async def _stop_host(self) -> bool:
        """``POST /v1/shutdown``; whether the host confirmed it closed and pushed."""
        if self._service_port is None:
            return False
        with contextlib.suppress(Exception):
            for refresh in (False, True):
                endpoint = await asyncio.wait_for(self.endpoint(refresh=refresh), API_SLACK_S)
                assert endpoint is not None
                # The host's final push may wait for a running one: two timeouts.
                timeout = 2 * self._sync_timeout + API_SLACK_S
                status, _ = await asyncio.to_thread(
                    host.post, endpoint, Route.SHUTDOWN, b"{}", timeout
                )
                if status != HTTPStatus.UNAUTHORIZED:
                    return status == HTTPStatus.OK
        return False

    def __repr__(self) -> str:
        return f"ModalSandbox({self.id!r})"
