# Changelog

Notable user-facing changes to Actant are recorded here. Internal refactors,
tests, and documentation-only edits may be omitted unless they materially
affect users.

## Unreleased

- Asks: code in a sandbox has its caller run what only the caller may, such as an API call
  with keys the sandbox must never hold. `actant.infra.sandbox.ask(name, args)` (`ask_sync` from a
  thread or subprocess) posts JSON to the host (`POST /v1/ask`, with `ACTANT_ASK_TOKEN`, which
  authorizes nothing else); a caller serving `name` takes it (`POST /v1/asks`), runs its
  handler and answers (`POST /v1/answer`). `AskServer(sandbox, handlers)`
  serves asks for as long as it is open, between calls too; closing it stops polling and
  gives running handlers `drain_s` (default 30) to answer. An ask no caller answers within
  its `timeout_s` fails.
- The host sets `ACTANT_ASK_URL` and `ACTANT_ASK_TOKEN` in its environment once it listens;
  `script_env()` always drops both.

## 0.43.0

- Breaking: the infrastructure the agent runtime runs on moves under `actant.infra`, and nothing there imports the agent layer (`actant.llm`, `actant.tools`, `actant.runtime`). Imports change; behaviour, workflow and activity names, and the database schema do not.
  - `actant.sandbox` → `actant.infra.sandbox`, `actant.storage` → `actant.infra.storage`, `actant.assets` → `actant.infra.assets`, `actant.blocks` → `actant.infra.blocks`, `actant.logs` → `actant.infra.logs`.
  - `actant.heartbeat` → `actant.infra.temporal`, which also holds `WORKFLOW_RUNNER` (was `actant.runtime.runtime`).
  - `prepare_messages` and `RESOLVE_CONCURRENCY` → `actant.llm.assets`.
  - `SQLAlchemySandboxStore` and `ActantSandboxModel` → `actant.infra.sandbox.postgres`, on the sandbox layer's own `SANDBOX_METADATA`. `ACTANT_RUNTIME_METADATA` still holds every table actant's migrations own, `actant_sandboxes` included.

## 0.42.0

- Breaking: `OpenAIProvider` no longer takes `azure` and no longer reads a 50-image limit off an `AsyncAzureOpenAI` client. `max_images_per_request` defaults to 1,500; a gateway that takes fewer passes its own. `InlineImages` and image dropping are unchanged.

## 0.41.2

- `AnthropicProvider.complete` accepts `allowed_tools` that names exactly the tools sent (it limits nothing; the model may still answer without a tool call) instead of raising. Any other set still raises `NotImplementedError`, now naming the tools sent.

## 0.41.1

- `AnthropicProvider` sends each assistant turn back exactly as the API returned it (kept in `Message.reasoning_items`). It used to drop signed thinking with empty text, the default display on Opus 4.7+, Fable and Mythos, and merge several thinking blocks into one, which Claude Fable 5.2 rejects as an edited history.
- `OpenAIProvider` replays only its own `reasoning` items, so a thread that ran on another provider does not send that provider's blocks.

## 0.41.0

- `OpenAIProvider(cache_key=...)` sends the Responses API's `prompt_cache_key` on every request. Requests that share a prefix and a key reach the cache that holds it; without one, OpenAI may route them to caches that do not. Empty (the default): none sent.

## 0.40.2

- `S3AssetStore.put_image` percent-encodes the thread id into one key segment instead of validating it: thread ids are the caller's and carry `@` and other characters (`scene_x.object.fitted-4@ab12`), which 0.40.1 refused.

## 0.40.1

- `S3AssetStore.put_image` accepts thread ids with dots and colons (`scene_x.planner`); 0.40.0 refused them.

## 0.40.0

- Breaking: images cross the sandbox boundary only as bytes, and the worker stores them in its
  own storage. A sandbox and its worker may use different buckets, so a key written by one
  must never reach the other. The service host no longer uploads images: `AssetSource`,
  `ImageSourceKind`, `ImageUploadConfig`, `HostConfig.images`, `actant.sandbox.uploads`,
  `ImageBucket`, `LocalSandboxProvider(images=...)`, `ModalSandboxProvider.image_prefix`,
  `SandboxSpec.upload_images` and `image_upload_timeout_s`, `StorageStatus.image_error` and the
  `sandbox` extra are removed. `InlineSource` loses its `kind`.
- `AgentRuntime(asset_store=...)` takes an `actant.assets.AssetStore`
  (`put_image(thread_id, data, mime)` returning the storage key it derived), on tools as
  `CallContext.asset_store`. A service tool stores each returned image there inside its call,
  under `<thread_id>/images/<sha256><ext>` (the same bytes once), and returns an `AssetBlock`
  with that key; without a store the image stays inline.
  `actant.storage.s3.S3AssetStore(client, bucket=..., prefix=...)` writes with `put_object`;
  give `S3AssetResolver` the same bucket and prefix, and do not expire it.
- `to_tool_result(response, *, thread_id, store, max_image_bytes)` is async and exported from
  `actant.tools`, replacing `image_block`. A response whose images total more than
  `max_image_bytes` (default 16 MiB; `tools(cls, runner, max_image_bytes=...)`) fails the call.

## 0.39.0

- `SandboxSpec(push_include=("scenes/*/scene.glb",))`: files inside a `push_exclude` folder
  that every `disk_sync` push still sends, at the keys a push without that exclude would give
  them. Each glob runs as its own `s5cmd sync` (unchanged files are skipped) under every other
  exclude; one inside a restore entry or a mount is rejected. No includes: the push is as before.

## 0.38.1

- `LocalSandbox.close()` no longer hangs when a process the service host started outlives the
  host. The host runs in its own process group, and `close()` stops the whole group.

## 0.38.0

- Per-agent sandbox access: `AgentDefinition(sandbox_access=SandboxAccess(user, writable))`
  reaches tools as `CallContext.sandbox_access`, and `Sandbox.exec(..., access=...)` runs the
  command as that agent's own Unix user, which can write only its `writable` paths (writes
  elsewhere fail with `Permission denied`). Needs root in the sandbox (Modal, `disk_sync`);
  the `local` backend off root runs unenforced with a warning.
- Per-thread access: `AgentRuntime.spawn(..., sandbox_access=...)` and `send_message(...)` on
  first contact record a `SandboxAccess` on the thread (new `actant_threads.sandbox_user`,
  `sandbox_writable` and `sandbox_scratch` columns, migration `2c17f5c373e8`), so threads of one definition each own their own folder.
  Tools get the thread's access, else the definition's.

## 0.37.0

- `AgentRuntime.spawn(agent_id, thread_id, content, *, parent_thread_id)` starts a thread with its
  first message once; spawning it again does nothing.
- `Sandbox.sync(paths=[...])` pushes just those files, one after another in the given order,
  and stops at the first that fails, so a file listed last (a result marker) is durable only
  once the files before it are. `sync()` with no paths still pushes the whole disk.

## 0.36.4

- Providers: a tool call with no recorded output (e.g. its turn was cancelled) is sent with an
  explicit interrupted output saying it may or may not have taken effect, instead of the
  request failing with "No tool output found". A real result later in the history wins, and
  duplicate results are sent once.

## 0.36.3

- OpenAI/Azure: a request the provider's content filter refuses (`content_policy_violation`,
  sent by Azure as `response.failed` then an `error` event) raises `ContentBlocked` with the
  provider's message, not retried, instead of a bare "response ended with status failed".

## 0.36.2

- A service method can return an image as an `(image, caption)` pair (path or bytes, then
  text). The caption travels on `Image.caption` (optional; absent means `None`) and is the
  text block directly before its image in the tool result, in place of `Image <name>:`.

## 0.36.1

- OpenAI/Azure: a tool result's images stay in block order inside
  `function_call_output.output` (a list of `input_text`/`input_image` parts), so each
  caption sits beside its image. They were sent after all the text, in a follow-up user
  message. A result without images is still a string.

## 0.36.0

- Assistant messages record the part of `input_tokens` read from the provider's prompt
  cache (`cache_read_tokens`) and written to it (`cache_write_tokens`), from OpenAI/Azure's
  `input_tokens_details` and Anthropic's cache usage. Both are nullable columns on
  `actant_messages` (migration `a4f2c8e61b07`); NULL where the provider did not say.

## 0.35.1

- A sandbox host logs each worker process it starts and, when the worker is gone, how many
  calls it served (INFO, `actant.sandbox.processes`). `actant.logs.log_to_stderr()` gives
  actant's loggers one stderr handler, leaving the root logger alone; the sandbox host and
  its workers call it, since they configure no logging of their own.
- Sandbox shutdown is quiet: worker processes ignore SIGINT (the host ends them by closing
  their socket), and the host and each worker cancel and settle the tasks a service left
  running before `asyncio.run` would, so a request that fails as it is cancelled (Modal's
  `ClientClosed`) no longer prints a traceback at exit.

## 0.35.0

- A sandbox service can run in worker processes beside the host:
  `ServiceConfig(path, processes=K, env=...)` in `HostConfig.services` or
  `SandboxSpec.services`. A plain `"pkg.mod:Class"` string still works, and `processes=0`
  (the default) serves the service in the host as before. Each key goes to one worker on its
  first call and stays there. The host still does the checks, call ids, image uploads and
  pushes. When a worker exits, its calls in flight fail with `WorkerDied` and are not re-sent.
  Its slot starts one replacement, and if that one exits too, the host serves the slot's keys.
- `on_host(fn, *args)` lets a worker run a `@host_function` on the host's event loop, for
  state that only the host may hold or write.
- `ThreadInput.context` passes JSON from a thread's starter to each tool call, as
  `CallContext.context`. `actant.tools.current_call()` gives the running call to code that
  is not handed it, such as a service runner. A tool no longer has to query the workflow
  that started it, and a busy workflow refuses queries once its query buffer is full.

## 0.34.1

- `S3AssetResolver` checks that an image exists once per key per signing window (6 h by
  default) instead of on every resolve, so a turn sends no request for images it already
  found in the current window. A history of 122 images cost a turn about 2.4 s of
  `head_object` calls before every model call. URLs and messages are unchanged; a missing
  key is never remembered. Retention must not delete a referenced object inside a window.
- `start_run`, `finalize_tool_group` and `finalize_run` run as local activities on the worker
  running the thread workflow, with the same timeouts and retry policies, so a turn no
  longer waits on three task-queue round trips and their workflow tasks. Persisted rows are
  unchanged. `admit_tool` stays a regular activity: it runs application code
  (`build`, `can_execute`) for up to 10 minutes. **Not replay-compatible:** a thread
  workflow started on an earlier version fails nondeterministically on this one, so drain
  or terminate running thread workflows before deploying it.

## 0.33.9

- A service method can end the agent's run: return an object with `.text`, `.images` and a
  true `.terminal`, and its tool result is terminal (`MetadataKey.TERMINAL`), so the run
  completes after that tool group with no further model turn. A task agent whose last
  action is a tool call (a write that also reports) no longer spends a text-only turn to
  stop. `CallResponse.terminal` carries it; an error response is never terminal.

## 0.33.8

- A service host keeps a finished call's result for 10 minutes (at most 1,024 calls, the
  oldest dropped first) even after writing it to its caller, so a worker lost before it
  stored the result sends the call again and gets that result instead of running it twice.
- A cancelled call id is kept the same way: a request for it, including the original
  arriving after its cancel, answers cancelled without running.

## 0.33.7

- A service host runs each call once per `CallRequest.call_id`: the same request sent again
  while it runs, or before its result was delivered, attaches to that run; a different
  request under a known id gets 409. A `ServiceTool` call's id is its thread and tool call,
  so a remote `ServiceTool` is `retry_safe`: a call lost with its worker is sent again and
  gets the one result. Finished, undelivered results are kept 10 minutes, at most 128.
  `Runner.call` takes `call_id=` (a custom runner adds the parameter).

- A caller that gives up on a service call (cancelled, timed out, or its connection
  failed) sends `POST /v1/cancel` for its call id, waiting at most 5 s. The host cancels
  the call's task: an `async def` method sees `CancelledError` and its cleanup runs (a
  subprocess it waits on is killed there); a plain `def` in a thread finishes on its own.
  The host answers after at most 2 s. A call lost with its worker sends no cancel and is
  reattached by its retry.

## 0.33.6

- With `CompactionConfig.summary_tokens`, the summary is asked for about half the cap in
  words, not three quarters. On a recorded planner context the 3/4 target wrote up to
  3,910 of a 4,000-token cap; at half (2,000 words) it wrote 2,354-2,640 tokens, in 48 s
  rather than 56 s.

- `CompactionConfig(images=False)`: the summary call is sent no images, each as its
  `[image id=...]` label alone (`[image]` without an id). The model's own context keeps
  its images. On a picture-heavy context this cuts the call's input and time: a recorded
  planner context of 33 images went from 162k to 106k input tokens, 72 s to 56 s.

## 0.33.5

- A background summary (`CompactionConfig.background`) runs in a workflow of its own,
  `ContextSummaryWorkflow`, and no longer holds a thread open: a run that ends with an
  empty inbox closes at once. Before, its thread waited for the summary before closing,
  so a caller driving one run at a time waited the whole summary call (about 60 s on a
  large context) after the turn that started it. The summary is sent to the thread and
  stored at its next turn boundary, or stored by its own workflow when the thread has
  closed. A worker registering workflows itself adds `ContextSummaryWorkflow` (in
  `actant.runtime.temporal.workflow.WORKFLOWS`); `AgentRuntime.run_worker` does.

## 0.33.4

- `actant.sandbox.host.current_service()`: the service the running host call serves, inherited by the tasks and threads it starts, so a service's shared resources (a pool, a gate) can order waiting work by caller.

- A tool call whose worker was lost (it stopped heartbeating, or outlived its timeout) no
  longer fails the run. `execute_tool` is attempted again (3 attempts): a stored result is
  returned as is, a tool marked `retry_safe` (`@tool(retry_safe=True)`) runs again, and any
  other call is closed with an `interrupted` result (`TOOL_INTERRUPTED`) that the model
  sees and can act on.
- A model turn whose worker was lost is attempted again (3 attempts, noticed after
  `ActivityTimeouts.turn_heartbeat_s`, default 120 s, without a heartbeat) and picks up
  from what the lost attempt stored. A stored answer is not asked for again, and the turn's
  inbound messages are not stored twice. Every other `run_turn` failure is non-retryable,
  as before. `MessageStore` gains `list_for_turn`, and `append_user` takes `turn_id`, which
  the runtime now sets on a turn's inbound messages and on the finish reminder.

## 0.33.3

- A `CompactionConfig.summarizer` the worker never registered fails the thread once, before
  a run opens (`ApplicationError` of type `UNREGISTERED_SUMMARIZER`, non-retryable), instead
  of failing every run that compacts and leaving a caller to start the next into the same
  failure.
- A blocking compaction whose summary call fails backs off and tries again within the same
  run (3 attempts) rather than failing the run at once.
- A `disk_sync` push never follows a symbolic link (`s5cmd sync --no-follow-symlinks`): a
  link inside the pushed folder to a read-only restore entry, an excluded folder or a mount
  no longer uploads its target again under the link's path.

## 0.33.2

- `CompactionConfig(prompt=...)`: an app's own summary instruction in place of actant's
  generic `COMPACTION_PROMPT`, for an app that knows what its agents must carry across a
  compaction (and what they can fetch again). `None`, the default, keeps the generic one;
  `compaction_instructions` and the `summary_tokens` length line still follow it. Recorded
  in the thread's input with the rest of the config; an empty prompt is refused.

## 0.33.1

- `S3AssetResolver` and `presign_get` accept an S3 endpoint with a path prefix, such as
  Supabase Storage's `https://<project>.storage.supabase.co/storage/v1/s3`; the prefix
  leads the presigned URL's path and its signature. Endpoints with credentials, a query or
  a fragment are still rejected.

## 0.33.0

- `CompactionConfig(summarizer=..., summary_tokens=...)`: a compaction summary written on a
  model client the worker registers by name (`AgentRuntime(summarizers={"fast": client})`,
  configured with the model and reasoning effort the app wants), with its output capped.
  A request that client cannot take (its declared window or image limit) is summarized on
  the agent's model; a summary that reaches the cap, or a summarizer call that fails, is
  written again on the agent's model with the default cap, so a summary is never cut
  short. The capped prompt asks for a summary that fits. Each summary call logs its model,
  seconds and tokens (`actant.compaction.summary`).

- `CompactionConfig(background=...)`: compaction written ahead of need. Past that fraction
  of the window (or of the image limit) a turn still runs, and a summary of everything
  before the open turn is written beside the next turns (new activities
  `summarize_context` and `store_summary`). It is stored at the next turn boundary after
  it is ready, with every message since kept after it, or when the thread goes idle. A
  turn waits on a summary only at `threshold`, and then on the one already in flight.
  Off by default; `keep` and the threshold behave as before. `RunTurnInput` gains
  `summary` and `admitted`, `TurnResult` gains `summarize`, `CompactionTrigger` gains
  `through`.

## 0.32.0

- `SandboxRunner(client=...)` takes a shared `httpx.AsyncClient`. Runners made per call
  (one per stage or tool call) reuse its open connections to the sandbox host instead of
  a new TLS handshake each; the runner leaves a client it was given open.
- New `actant.sandbox.store`: a record per sandbox (`SandboxRecord`: the `sandbox_id` its
  owner picked, its backend's live `provider_id`, the spec it reopens with) behind a small `SandboxStore` protocol, with
  `InMemorySandboxStore` and the Postgres `SQLAlchemySandboxStore` (table
  `actant_sandboxes`, revision `5b0e2f7c9a41`). `RuntimeStores` gains `sandboxes`; a
  custom `RuntimeStores` must provide it. A recorded spec keeps every field but `image`,
  `env` included: put secrets in `secrets` or the provider's configuration.
- Breaking: a sandbox is owned by an opaque `sandbox_id` its owner picks, not by an agent
  thread. `SandboxRegistry(providers, stores.sandboxes)` takes the sandbox store (not
  `stores.threads`), and `open(sandbox_id, spec)` (the owner's, idempotent),
  `attach(sandbox_id)` (anyone else's: reopens a reclaimed sandbox from its recorded spec,
  `KeyError` for an id nobody opened) and `close(sandbox_id)` (the owner's: forgets it and
  stops the sandbox wherever it was opened) replace `for_thread` and
  `close(agent_id, thread_id, forget=, spec=)`. The backend's own id is `provider_id`:
  `SandboxProvider.open(spec, *, sandbox_id)` and `attach(spec, provider_id)`.
- `actant.sandbox` is a standalone layer: the agent runtime depends on it, never the
  reverse. It imports nothing from actant's runtime, threads, runs or models (a test
  enforces it); ids are plain strings and records go through `SandboxStore`.
- A thread names the sandbox it works in instead of owning one: `ThreadInput.sandbox_id`
  (and `AgentRuntime.send_message(sandbox_id=)`) is recorded as `AgentThread.sandbox_id`;
  its tools attach to that sandbox and its cancellation never closes it. A thread that
  names none opens its own under its thread id and closes it when cancelled, as before.
  Breaking: `AgentThread.sandbox_id` now holds that id, not a backend's;
  `ThreadStore.claim_sandbox` is removed. Revision `8c1d4e2b7f30` clears the old backend
  ids: a thread whose sandbox was open across the upgrade opens a new one over the same
  files.

- A `disk_sync` restore plan is part of the spec, so it is recorded with the sandbox and
  every worker reopens it the same way: `SandboxSpec.restore` (entries pulled at open, one
  pushed) and `SandboxSpec.mounts`. `Location`, `Restore` and `Mount` move to
  `actant.sandbox.base` (still importable from `actant.sandbox.modal`). Breaking: the
  `ModalSandboxProvider.restore_plan`/`bucket_mounts` hooks are removed (set the spec's
  fields), and `entry_config`, `sync_argv` and `seed_marker` take `(spec, sandbox_id)`;
  `thread_location` is `own_location`.
- `ModalSandboxProvider(image=..., env=...)`: the image for a spec without one (a spec
  reopened from its record has none), and environment every sandbox gets as a Modal
  secret, never recorded with a spec.

## 0.31.0

- `AgentRuntime.cancel_thread` records the cancel in the stores before it returns: open
  tool calls are closed with a paired tool result and the thread is `CANCELLED`, also
  for a thread whose workflow had already closed. A host no longer repairs these itself.
- Breaking: `SandboxSpec.restore_attempt_timeout_s` and `restore_attempts`, and
  `RestoreConfig.attempt_timeout_s` and `attempts`, are removed. They were deprecated
  and ignored since 0.27.0; drop them from any spec that still sets them.
- `OpenAIProvider` retries every 400 that says it could not download an `image_url`
  (`code="invalid_value"`, `param="url"`), not only one whose message says "timeout".
  A bad URL now fails each of the call's attempts before its error is raised.
- `SandboxSpec.restore_timeout_s` (default 1800, unchanged) sets how long a `disk_sync`
  restore on open may take; it was fixed in the Modal provider. Give a tool that opens
  the sandbox at least this much `ActivityTimeouts.tool_s`.
- `RunStore.create` is idempotent: a `run_id` that exists returns that run unchanged.
  `start_run` relies on it on a retry instead of catching any error from `create` and
  reading the run back. A custom `RunStore` must do the same.
- Breaking: `CompactionConfig.context_window_tokens` and `max_images_per_request` are
  removed. A model's limits have one source, its client: pass them to the provider
  (`OpenAIProvider(context_window_tokens=..., max_images_per_request=...)`; `azure=True`
  sets the 50-image limit). Recorded workflow inputs that still carry them replay
  unchanged; the fields are ignored.
- Breaking: removed dead code nothing in actant used: `actant.inbox` (`InboxMessage`),
  `Agent`, `ModelConfig` and `ContextPolicy` (also from `actant`), the
  `AgentDefinition.context_policy` and `persona_version` fields,
  `AgentStore` and `InMemoryAgentStore` (and `InMemoryRuntimeStores.agents`), which stored
  only `Agent`, `ToolCallStore.get_by_thread_and_turn`, the no-op
  `SQLAlchemyEventPublisher`, and `RuntimeStores.publisher` (no runtime path read it).

## 0.30.0

- `SandboxSpec.region` places a Modal sandbox (`"us"`, `"us-east"`, or several);
  `None`, the default, leaves it anywhere. Modal's default also places sandboxes in
  Europe and Asia, far from a North American bucket that `disk_sync` pulls from.

## 0.29.0

- Before each model call, the time spent preparing it is logged by phase, so a slow turn
  shows where its time went.

- `actant.assets.InlineImages` wraps a URL resolver for a provider that cannot fetch URLs
  (Azure OpenAI): each picture is read from its URL and sent inline, fitted to `image_side`
  and `image_bytes` (`fit_image`, deterministic so the prompt cache keeps matching), and
  kept in a byte-bounded LRU (`cache_bytes`, 256 MiB) so a thread's next turn does not read
  and re-encode its history's pictures again. Needs the new `actant[images]` extra (Pillow).

## 0.28.0

- A turn's `turn_s` now ends a stream whose events never pause. On Python 3.11 the
  stream's idle bounds (`asyncio.wait_for`) could swallow the budget's cancel when it
  landed as an event arrived; they are nested `asyncio.timeout`s now.
- `AnthropicProvider(turn_s=...)` bounds a whole call, the SDK's retries included.
- `TemporalRuntimeConfig.activity_timeouts` (`ActivityTimeouts`) sets the model turn,
  compaction and tool call activities' timeouts and the tool heartbeat timeout, which
  were fixed at 10 minutes and 2 minutes. Defaults are unchanged.
- `actant.heartbeat.heartbeating()` beats the current Temporal activity on a timer. A
  Modal sandbox's open, `exec` and `sync` and every service-host call now beat the
  activity they run in.
- An image upload is timed from when its thread starts it, not while it queues for one.
  `image_upload_timeout_s` is each attempt's connect and read timeout, and boto's 3
  attempts run inside the upload's budget.
- `OpenAIProvider(azure=True)` declares an Azure OpenAI deployment reached through a
  plain `AsyncOpenAI` client, for Azure's 50-image request limit.
- `ModalSandboxProvider.entry_config(..., size_only=True)` builds the restore's pulls
  with `--size-only`, for pulling again into a sandbox that is already up.
- `SandboxRegistry.close(..., spec=...)` also closes a thread's sandbox that another
  worker opened.

## 0.27.0

- A sandbox restore pull is no longer killed after a fixed time and restarted from
  zero. It runs once, bounded by the open's budget; s5cmd retries a failed part on its
  own (`--retry-count 20`, 16 MiB parts, 8 at a time), so a slow object finishes.
- Deprecated: `SandboxSpec.restore_attempt_timeout_s` / `restore_attempts` and
  `RestoreConfig.attempt_timeout_s` / `attempts` are accepted but ignored; they will
  be removed.
- A mid-stream error that names no code (for example Azure's bare `response.failed`) is
  retried as transient instead of failing the turn.
- Anthropic 429s are left to the SDK's own retries rather than retried again by actant.
- When a retry's wait would outlast the turn budget, the original failure is raised,
  not a `TimeoutError`.

## 0.26.1

- Cancelling a thread also cancels its persisted descendants across agents and workers.
  Cancellation cleanup retries the cascade; finished descendants keep their status.
  Custom thread stores must implement `list_children(thread_id)`. Parent thread IDs
  must uniquely identify lineage across agents. Concurrent creation of new children
  is not serialized with cancellation.

## 0.26.0

- `AgentRuntime.run_worker` passes `actant` through Temporal's workflow sandbox. The sandbox
  imported `actant.runtime` again for every thread workflow it started, about 5.5 s of CPU each.

## 0.25.0

- A `disk_sync` disk can mount read-only inputs instead of pulling them: override
  `ModalSandboxProvider.bucket_mounts(thread_id)` to return `Mount(source: Location, path)`
  entries, each a read-only `CloudBucketMount` at `DISK_PATH/<path>` with the provider's
  endpoint and bucket secret. Opening costs nothing however large the input is; files are
  fetched as they are read. The pushed entry's push, every pull (the seed's too) and the
  mtime stamp skip each mount's path, so a thread prefix holding an old copy of the input
  neither restores it nor has the mount's files pushed back into it. A restore entry at or
  under a mount, or two overlapping mounts, is rejected. `StampConfig` gains `skip`, so the
  sandbox image needs this release too.

## 0.24.0

- A sandbox service host uploads returned images with one long-lived boto3 S3 client on its
  own pool of 32 threads, instead of one `s5cmd pipe` process per image. Under load (about 100
  concurrent calls in one sandbox) process startup alone took over a second and uploads often
  hit their timeout; the key, content type, `image_upload_timeout_s` and the inline fallback
  with `StorageStatus.image_error` are unchanged. Credentials, region and endpoint come from
  the same `AWS_*` environment and `endpoint_url`. A host with image uploads now needs the new
  `sandbox` extra (`actant[sandbox]`, boto3) in the sandbox image: breaking for images that
  install plain `actant`. `host.upload_image` is replaced by `ImageUploader.upload` in
  `actant.sandbox.uploads`, and `host.upload_images` takes an `ImageUploader`.

- A `disk_sync` restore no longer stalls on one slow object: each pull (the thread's prefix,
  a seed, or another input) is killed after `SandboxSpec.restore_attempt_timeout_s` (default
  60) and run again, up to `restore_attempts` (default 3) runs, and a retry fetches only what
  is missing. Before, one `s5cmd sync` had 30 minutes. Progress (objects fetched of those
  listed) goes to the sandbox's stderr every 10 s. `RestoreConfig` gains `attempt_timeout_s`,
  `attempts` and `also`, so the sandbox image needs this release too.
- `ModalSandboxProvider.restore_plan(thread_id)` describes a `disk_sync` disk as data:
  `Restore(source: Location(bucket, prefix), path, push)` entries, pulled into
  `DISK_PATH/<path>`. Exactly one entry is pushed, and its push excludes the other entries'
  paths, so a read-only input (a capture from another prefix) is never written back. The
  default is the thread's own prefix at the root, pushed: unchanged behaviour. Breaking:
  `restore_argv`, `stamp_config` and `seed_config` are gone; override `restore_plan` instead.
- `SandboxRegistry.close` cancels an open still in flight, waits at most 60 s for it to clean
  up, and forgets it, instead of awaiting it without bound. A caller sharing that open gets a
  `RuntimeError`, not a cancellation of its own.
- `ModalSandboxProvider.open` terminates a sandbox whose open is cancelled before it is
  ready, then re-raises; before, it ran on until its own timeout.

## 0.23.0

- Model-context compaction, off by default: `TemporalRuntimeConfig(context_compaction=
  CompactionConfig(context_window_tokens, max_images_per_request, threshold=0.9, keep=[...]))`,
  copied into `ThreadInput.context_compaction`. Before each model call the turn measures its
  request (the last turn's reported usage plus an estimate of what was added since; images
  counted exactly). When it would pass the threshold or the image limit, nothing is sent: a
  new `compact_context` activity makes one call on the agent's model, with no tools and output
  capped to the window's margin, and appends a compaction row (`Message.kind="compaction"`,
  one `CompactionBlock`: summary, kept message ids, reason, tokens and images before and after)
  plus a `context_compacted` event. The model then sees system prompt, summary, kept messages
  (the latest of each tag in `keep`, and the open tool turn), and the rows after the
  compaction row. No stored message is truncated, rewritten or deleted; a failed summary call
  fails the run. Threads without the setting build their requests and replay as before.
- Messages carry `kind`, `tag`, and `id` (the stored message id, set on read). Tool results are tagged `tool:<name>`; `send_message`,
  `ThreadHandle.send` and `InboundMessage` take `tag`. `MessageStore` gains `append_compaction`
  and `list_for_model` (reads from the latest compaction row), and `append_user` takes
  `tag`: breaking for custom stores.
- `LLMClient.complete` takes `max_output_tokens`, which every provider honours; breaking for
  custom clients. `OpenAIProvider` takes `context_window_tokens` and `max_images_per_request`
  (50 for an `AsyncAzureOpenAI` client, else 1,500). `RecallImageTool` (`recall_image(id)`)
  attaches a stored image again after compaction.
- Migration `1326e6b76924` adds `actant_messages.kind` (default `message`), `.tag`, and an
  index for `list_for_model` (run `alembic upgrade actant@head`).

## 0.22.0

- `TemporalRuntimeConfig(interleave_inbox=True)` (and `ThreadInput.interleave_inbox`) hands a
  message sent to a running thread to the model on the run's next turn, after the previous
  turn's tool results, instead of holding it until the run ends. Off by default; threads
  without it behave and replay exactly as before.

## 0.21.0

- Actant's migrations are one autogenerated baseline, `9dc336a9af64`, replacing
  `0001_actant_runtime` to `0003_typed_blocks`; it builds the same schema. Breaking for a
  database already on the `actant` branch: point its row at the baseline instead of running it,
  `UPDATE alembic_version SET version_num = '9dc336a9af64' WHERE version_num =
  '0003_typed_blocks'` (upgrade to 0.20.x first if it is older). New databases are unaffected.

## 0.20.1

- `OpenAIProvider` retries OpenAI's 400 for an `image_url` it could not download before its
  timeout (`invalid_value` on `url`); any other bad URL still fails at once.

## 0.20.0

- Message content blocks are typed (`actant.blocks`): history stores `TextBlock`, `AssetBlock`
  (a storage key, a mime and an optional `asset_public_id`; never a URL) and `InlineImageBlock` (base64). The
  Postgres store validates `content_blocks` on every write and read; the column stays JSONB.
  `prepare_messages` turns each image `AssetBlock` into a `UrlImageBlock`
  or inline image for one model call (other files stay an "[Attached file]" note), resolving a request's references concurrently (16 at a
  time). `actant validate-blocks --database-url ...` lists stored rows that no longer validate.
  Breaking: `Message.content`, `MessagePart.content_blocks`, `ToolResult.content_blocks`,
  `append_user`, `send_message` and `ThreadHandle.send` take typed blocks; `image_block()`
  returns one. Removed: `UrlSource` and `ImageSourceKind.URL`; image URLs with `expires_at` in
  history and their replay (`live_image_urls`, `EXPIRY_MARGIN_S`, `EXPIRED_IMAGE`); unknown
  keys on blocks.

- Migration `0003_typed_blocks` (run `alembic upgrade actant@head`; irreversible, back up
  first) rewrites stored blocks into the typed shapes, so threads written before 0.20.0 load:
  a URL image with a storage `key` becomes an `AssetBlock` (mime from `media_type`, else
  `image/png`); a URL image without one, and an `input_image` with an https URL, become the
  text `[Image unavailable: stored before images were kept by key]`; an `input_image` with a
  `data:` URL becomes an `InlineImageBlock` (`detail` is dropped). Every row is validated
  after conversion and any that still fails aborts the upgrade. Running it again changes
  nothing.

- Depends on `sqlalchemy[asyncio]`: SQLAlchemy 2.1 installs greenlet only with that extra, and
  without it importing `actant.runtime.stores` failed.
- `TemporalRuntimeConfig.max_concurrent_activities` caps the activities one runtime worker
  runs at once; unset keeps Temporal's default of 100.
- `S3AssetResolver` signs URLs itself (`actant.storage.sigv4.presign_get`) at the start of a
  fixed window, so every process and restart sends the same URL for an image and prompt caching
  keeps hitting. Nothing is stored. Breaking: pass `endpoint_url`, `region` and `keys`;
  `url_ttl_s` becomes `window_s` and `buffer_s`; the client needs only `head_object`. The `s3`
  extra adds `awscrt`, AWS's signer (prebuilt wheels). The resolver keeps no per-process state:
  it checks an object exists on every resolve.

## 0.19.1

- Anthropic provider: Claude models from 3.7 on run with thinking, found from the model's
  version rather than a list of names, so Claude 5.x no longer runs with thinking off.
- Anthropic provider: prompt caching on the system prompt, tools and newest message.
- Anthropic provider: usage reported in the OpenAI shape (`input_tokens` includes cache reads
  and writes, broken out under `input_tokens_details`), so cost is computed one way.

## 0.19.0

- `LocalThreadRuntime` runs a thread in this process over the same activities the Temporal
  workflow drives: the same `start_run`, `run_turn` and `finalize_run`, branching on the same
  `TurnResult` fields. No server, worker or database; the in-memory stores are enough. It
  exists so a caller that wants one agent to finish one job stops writing its own agent loop,
  which then drifts from what its hosted runs do. It gives up what Temporal was providing:
  nothing survives the process, a tool awaiting a human has no one to wake it, and a crash is
  a traceback rather than a replayable history.

## 0.18.2

- A tool call whose arguments stall in whitespace is taken as that call when what the
  model wrote is already one complete JSON object. It used to raise a retryable
  `StreamInterrupted`, so the turn was asked again and its tokens paid for twice;
  gpt-6-astra does this several times per authoring round. Arguments cut inside a string
  still retry.

## 0.18.1

- `Sandbox.sync` stops mirroring deletions: S3 implementations without DeleteObjects
  (Supabase) refused the request and failed the push.

## 0.18.0

- **Breaking:** replace runtime hook/listener factories with one explicit `event_sink`;
  `event_source` is also explicit. Remove implicit store publisher discovery.
- Remove `AgentThreadHooks`, publishing adapters, observer wrappers and the core
  subthread coordinator registry. The demo routes events from persisted parent links.
- Scope lifecycle and stream events to their activity turn; include structured tool
  results for application image/artifact adapters. Keep generic execution gates and
  durable completion callbacks separate from live observation.
- No database schema or Temporal activity contract changes.

## 0.17.0

- Consolidate command submission and worker polling into `AgentRuntime`, with injected
  Temporal client and asynchronous agent resolution. Remove the separate client/worker classes.
- Compose internal activity groups and resolve per-agent run budgets on execution workers.
- Persist uploaded sandbox images as durable asset references and resolve media before model
  requests. Storage adapters own SDK signing and URL reuse; no DB schema changes.
- Scope default events to their activity identities and isolate observational callback failures.
- Repair failed tool-group transcripts after Temporal-level activity failures without retrying
  uncertain external side effects.
- Remove unused session-store abstractions while retaining DB serializers and public models.
- See `docs/migration-core.md` for breaking Python/image-protocol changes and downstream steps.

## 0.16.0

- **Breaking:** `LLMClient` implementations must declare `supports_allowed_tools: bool`.
  `AgentDefinition` validates `final_tools` when it is constructed: unregistered or
  disallowed names, or a client without support, raise `ValueError` instead of failing
  on the last turn. Only OpenAI declares support.
- **Breaking:** `StreamListener.on_stream_reset()` is called before a retried attempt,
  and `PublishingStreamListener` publishes it as `stream_reset`. Live consumers must
  discard the deltas they have shown for the call.
- OpenAI retries only transient failures. `incomplete` responses, failures with
  non-transient codes, and stream `error` events with non-transient codes raise at
  once. The SDK's own retries are disabled (a caller-supplied client is wrapped with
  `with_options(max_retries=0)`), each attempt re-reserves the rate limiter and records
  a failed attempt's reported usage, and silences outside an open output item get
  `reasoning_idle_s` (180 s) instead of `idle_s`. `StreamInterrupted` now carries
  `retryable` and `tokens`.
- `RemoteRunner` and `SandboxRunner` cap their pools at `MAX_HOST_CONNECTIONS` (64).

## 0.15.0

- **Breaking:** custom `LLMClient.complete` implementations must accept keyword-only
  `allowed_tools: tuple[str, ...] = ()`. `AgentDefinition.final_tools` constrains the
  last run turn while retaining the complete tool schema. OpenAI supports the
  restriction; other real providers explicitly reject a nonempty restriction.
- OpenAI calls have a 60-second stream idle deadline and a 240-second total budget,
  including retries and rate-limiter waits. Transient failures, incomplete streams,
  and tool-argument whitespace loops retry within that budget. Only completed
  attempts become canonical messages. OpenAI images default to high detail.
- Service host calls use pooled asynchronous HTTP with total deadlines rather than
  occupying worker threads. `RemoteRunner` and `SandboxRunner` support async context
  managers and `close()` for explicit connection-pool cleanup.
- `AgentRuntime.send_message(parent_thread_id=...)` now forwards child lineage to
  the Temporal client, matching its existing lower-level API.
- `SandboxRegistry.for_thread(spec, agent_id, thread_id)` takes ids instead of an
  `AgentThread` and re-reads the persisted sandbox id. Concurrent calls for one thread
  share one attach or open, calls for different threads no longer wait on a
  process-wide lock, and a handle verified within `VERIFIED_FOR_S` (5 s) is served
  without asking the backend.
- `ThreadStore.claim_sandbox(agent_id, thread_id, *, expected, sandbox_id)` is a
  compare-and-set on the thread's sandbox id, so two workers opening a sandbox for one
  thread keep one. `ThreadStore.update` no longer writes `sandbox_id`; custom stores
  must implement `claim_sandbox` and leave the id alone in `update`.

## 0.14.0

- `TemporalRuntimeWorker(turn_gate=...)`: a `TurnGate`, `async (TurnStart) -> str | None`,
  consulted before every model call. A returned reason ends the run without calling
  the model; the run finalizes `exhausted` with that `stop_reason`, which
  `RunCompletion` and `on_complete` receive. An exception fails the run. Both types
  import from `actant.runtime`.

## 0.13.0

- Images a service returns can reach the model as presigned URLs instead of bytes
  relayed through the worker. A host whose files reach a bucket (`disk_sync` on Modal,
  or `LocalSandboxProvider(images=ImageBucket(...))`) uploads each image at once under
  `actant-images/<thread>/` and presigns it for `SandboxSpec.image_url_ttl_s` (default 6 h;
  `None` sends bytes). `public_endpoint_url` (required on `ImageBucket`, and on
  `ModalSandboxProvider` for a `disk_sync` spec with services unless `image_url_ttl_s=None`)
  names the host URLs are signed for, which the model provider must reach (a tunnel for
  MinIO). `SandboxSpec.image_upload_timeout_s` (default 10 s) bounds upload plus presign
  per image. A failed upload keeps the bytes and sets
  `StorageStatus.image_error`. `actant.tools.image_block(image)` builds the content block.
  Gemini accepts URL image sources. On replay the adapters replace an expired URL image
  with a text note.
- **Breaking:** `Image.data_b64` is now `Image.source`, an `InlineSource(data_b64)` or
  `UrlSource(url, expires_at)` (`ImageSourceKind`). `HostConfig.images`
  (`ImageUploadConfig`). `CallResponse.storage` is also present from a host that uploads
  images.

## 0.12.0

- `SandboxSpec.seed` (`disk_sync`): a key prefix that starts a new thread. When the
  thread's prefix is empty, the sandbox pulls the seed while it is copied into the
  thread's prefix; startup waits for both, then writes a marker object beside the
  prefix. A thread with files ignores its seed; one without the marker (a copy cut off)
  fails startup.
- A `disk_sync` sandbox starts sooner: the services' modules import and the mtime
  listing runs while the restore pulls. Importing a service module must not read the
  restored files.
- **Breaking:** `RestoreConfig.seed` (`SeedConfig`) in the entry config;
  `host.main(config, services=None)` takes already loaded services
  (`host.load_services`).

## 0.11.0

**Breaking:** toolsets are now services. The sandbox host serves plain classes whose
public methods are callable remotely, by a model's tools or by orchestration code
alike. No compatibility aliases; host and client must run the same actant version.

- The generic machinery (runners, `call_host`) lives in `actant.sandbox.service` and
  is exported from `actant.sandbox`; it does not import `actant.llm`, `actant.runtime`
  or `actant.tools`. `actant.tools` keeps only the model adapter: `tools(cls, runner)`
  and `tool_schemas(cls)`.
- Runners return a `CallResponse` (`text`, `images`, `error`, `storage`) instead of a
  `ToolResult`: `Runner.call(method, args, *, key=None, sandbox=None)`, so code calls
  a service without a `CallContext`. `call_host` returns a `CallResponse` too. Tools
  still see a `ToolResult`, with storage status on `metadata["storage"]`.
- Wire and launch messages: `CallRequest.service` and `HostConfig.services`.

| 0.10 | 0.11 |
| --- | --- |
| `SandboxSpec.toolsets` | `SandboxSpec.services` |
| `SandboxSpec.toolset_port` | `SandboxSpec.service_port` |
| `HostConfig.toolsets` | `HostConfig.services` |
| `CallRequest.toolset` (JSON `"toolset"`) | `CallRequest.service` (JSON `"service"`) |
| `actant.tools.toolset` | `actant.sandbox.service` (runners) + `actant.tools.service` (adapter) |
| `actant.tools.LocalRunner`, `RemoteRunner`, `SandboxRunner`, `Runner`, `call_host` | `actant.sandbox.…` (same names) |
| `actant.tools.toolset_schema(cls)` | `actant.tools.tool_schemas(cls)` |
| `host.public_methods(cls)` | `host.service_methods(cls)` |
| `ToolsetTool`, `ToolsetInvocation` | `ServiceTool`, `ServiceInvocation` |
| `Runner.call(method, args, ctx) -> ToolResult` | `Runner.call(method, args, *, key, sandbox) -> CallResponse` |
| `call_host(...) -> ToolResult` | `call_host(...) -> CallResponse` |
| `RemoteRunner(endpoint, toolset, key)`, `SandboxRunner(toolset)` | `RemoteRunner(endpoint, service, key)`, `SandboxRunner(service)` |

## 0.10.0

**Breaking:** `python -m actant.sandbox.entry` takes one `EntryConfig` JSON document
(see below); a sandbox image must carry the same actant version as the worker.

- Storage sync never fails or stalls a run. The toolset host kills a push after
  `SandboxSpec.sync_timeout_s` (default 300) and keeps pushing; it also pushes every
  `sync_interval_s` (default 60) while completed calls are unpushed. The final push
  on shutdown is bounded the same way.
- Push status is visible: call responses carry `storage`, surfaced as
  `ToolResult.metadata["storage"]` (`last_attempt_at`, `last_success_at`,
  `last_error`, `consecutive_failures`, `pending`).
- `disk_sync` restore has a timeout (fails startup) and gives restored files their
  objects' mtimes, so pushes no longer re-upload the whole workspace after a restore.
- `ModalSandbox.sync` and `close` are bounded even when Modal's API hangs, and
  `close` never raises (failures are logged).
- `SandboxSpec` rejects a non-positive `sync_interval_s` or `sync_timeout_s`.
- Typed wire and launch messages in `actant.sandbox.protocol`: host bodies are
  `CallRequest`/`CallResponse` (JSON unchanged; a malformed call body is now HTTP
  400), `StorageStatus` is exported from `actant.sandbox`, routes and headers are
  `Route`/`Header`, and `actant.tools.MetadataKey` names the runtime's metadata keys.
- **Entrypoint command line:** `python -m actant.sandbox.entry` now takes one
  `EntryConfig` JSON document instead of `--restore`/`--` host flags, and
  `host.launch_args`, `host.CALL_PATH` and `host.SHUTDOWN_PATH` are gone. The
  image's actant must match the worker's.

## 0.9.0

**Breaking:** the `Sandbox` protocol gains `sync()` and `endpoint(refresh=)`; a
custom backend must implement both. The `modal` extra requires `modal>=1.5.5`.

- Toolsets (`actant.tools`): a plain class whose public methods are tools, with
  schemas from the signatures. `tools(cls, runner)` runs them through
  `LocalRunner` (in-process), `RemoteRunner`/`call_host` (a host endpoint) or
  `SandboxRunner` (the thread's sandbox). Results encode identically everywhere.
- The toolset host (`actant.sandbox.host`, launched by `python -m actant.sandbox.entry`)
  serves the named `SandboxSpec.toolsets` inside a sandbox over authenticated,
  kept-alive HTTP; `Sandbox.close` shuts it down gracefully (instances closed,
  storage pushed).
- `SandboxSpec` gains `gpu`, `network`, `secrets`, `scrub_env`, `storage`
  (`Storage.MOUNT` or `Storage.DISK_SYNC`), `toolsets` and `toolset_port`;
  `Backend`, `Storage` and `Endpoint` are exported from `actant.sandbox`.
- Modal backend honours the new spec fields; `disk_sync` restores the bucket prefix
  onto local disk with s5cmd (`with_s5cmd(image)`) and pushes it back. The toolset
  host is reached through a cached Modal connect token, so no port is public.

## 0.8.1

- Review fixes: a sandbox is reattached by its persisted id on every call, so one the
  backend reclaimed is reopened instead of served stale; closing a sandbox never raises
  and the id is forgotten first; `execute_tool` heartbeats from before the sandbox opens;
  `ls` cannot leave the sandbox root; a missing artifact sink is a non-terminal failure;
  approval-gated function tools get their `CallContext` on resolve.
- `send_message(..., parent_thread_id=)` / `ThreadInput.parent_thread_id` record a
  sub-thread's parent on the thread row.
- Delegation is one level deep: `CallContext.parent_thread_id` is set for a subagent's
  calls and `TaskTool` refuses to spawn from one.
- Modal backend on Modal 1.5: the legacy `Sandbox.open`/`mkdir` file API was removed by
  Modal, so reads and writes go through `Sandbox.filesystem`; the `modal` extra requires
  `modal>=1.5`. `close` waits for termination so `attach` on a closed sandbox raises.
- `RunStore.list_for_thread` lists a thread's runs, newest first.
- Local backend: the interpreter's directory is first on `PATH`.

## 0.8.0

**Breaking:** `Tool.build` now takes the call: `build(params, ctx: CallContext)`.
Every tool receives who is calling, from which thread and run, and, when it
asked for one, the thread's sandbox. `build_for_call` is gone; `TaskTool`
reads its parent thread from the context. A workflow started before the
deploy is unaffected: no history payload changed shape, and the new
`RunTurnInput`/`TurnResult`/`FinalizeRunInput` fields are defaulted.

### Sandboxes

A tool that runs code declares it (`needs_sandbox = True`, or a `Sandbox`
parameter on a function tool) and the runtime opens one sandbox per thread,
lazily, from the backend named by `AgentDefinition.sandbox`. `local` is a
directory and a subprocess; `modal` (extra `actant[modal]`) is a
network-blocked `modal.Sandbox` over a bucket prefix mounted from the
product's own object storage. The sandbox id is persisted on the thread, so
any worker reattaches. `SandboxRegistry`, `SandboxProvider`, `LocalSandbox`.

### The exit point

`FinishTool`: `finish(summary, paths=[])` ends the run and names the
deliverables. Any terminal tool result may list `metadata["deliverables"]`;
the runtime reads them from the sandbox, stores them through the worker's
`ArtifactSink`, and reports them as `metadata["artifacts"]` and
`RunCompletion.artifacts`.

`AgentDefinition.completion="terminal"`: a task agent's run completes only
on a terminal result; a text-only turn gets one persisted reminder, a second
ends the run as exhausted with `stop_reason="stopped without finishing"`
(`AgentRun.stop_reason`, `RunCompletion.stop_reason`). `"reply"` keeps chat behaviour.

### Runtime

- `execute_tool` heartbeats every 30 s and carries a 2-minute heartbeat
  timeout, so a worker that dies mid-tool is noticed in minutes.
- Migration `0002_sandbox_and_run_reason`: `actant_threads.sandbox_id`,
  `actant_runs.stop_reason`.
- `TemporalRuntimeWorker(sandbox_providers=..., artifact_sink=...)`.

## 0.7.0

**Breaking, and requires draining in-flight workflows before deploy.**

Two payloads that Temporal serializes into workflow history changed shape:
`AdmitDecision`'s string values, and `ThreadInput` (which lost
`exit_when_idle`). A workflow started before the deploy replays the old
values against the new code, and the admission mismatch **fails quietly** --
the call matches no branch, nothing runs, nothing waits, and the transcript
gets `{"error": "No result"}`. Drain first; do not rely on it erroring.

### Subagents are ordinary tools

Delegation no longer parks the parent. `TaskTool` starts the subagent and
returns its thread id, so a parent can start several and supervise them with
the new `check_subagent` / `message_subagent` / `stop_subagent`, over a
`SubagentSupervisor` the host implements.

- `SubagentSpawner.spawn` returns the sub-thread id and no longer takes
  `parent_tool_call_id`.
- `ToolDecision.spawn`, `ToolSpawnRequest` and the `SPAWN` admission kind are
  removed. `SubThreadLink.parent_tool_call_id` and
  `SubThreadRegistry.find_by_parent_tool_call` go with them.
- Tools may define `build_for_call`, discovered structurally like
  `can_execute` and `on_resolve`, for the few that are about the call rather
  than its arguments.

### Threads end when their work is done

`ThreadInput.exit_when_idle` is removed; it is simply what threads do. A
closed thread resumes on its next message with the same id and nothing lost.

- `get_state` reads the stores rather than querying the workflow, and raises
  for a thread that does not exist rather than creating one.
- `inbox_size` is now `int | None`, and is `None` when read from the stores.
- `cancel_thread` tolerates an already-finished thread but raises
  `ThreadNotFoundError` for one that never existed.

### The admission gate says what it decides

`ALLOW` -> `EXECUTE`, `BLOCK` -> `DENY`, `WAIT` -> `AWAIT_HUMAN`, with
`ToolDecision.allow`/`block`/`wait` renamed to match. `BLOCK` read as
"suspend" and was the only one that never suspended.

`ToolCallStatus.WAITING`/`BLOCKED` are a different enum, are persisted, and
are deliberately unchanged.

## 0.5.0 - 2026-08-31

### Added

- Actant now ships the Alembic migrations for the tables it owns, as a branch
  labelled `actant` under `actant/migrations/versions`, with
  `actant.migrations.versions_path()` returning their installed location.
  Previously the package defined the models and left every application to
  notice on its own that upgrading a dependency had changed its schema --
  `create_all` only creates, so an existing database silently kept the old
  shape until something failed on a missing column. Upgrading the package now
  brings its DDL with it.

### Upgrading

Applications embed the branch as a second `version_locations` entry. Alembic
resolves that while building its `ScriptDirectory`, before `env.py` is
imported, so the path has to be set on the config before invoking a command
rather than computed in `env.py`:

```python
import os

from alembic import command
from alembic.config import Config
from actant.migrations import versions_path

config = Config("alembic.ini")
config.set_main_option(
    "version_locations", os.pathsep.join([local_versions, str(versions_path())])
)
config.set_main_option("path_separator", "os")
command.upgrade(config, "heads")
```

`heads` rather than `head`: with two branches there is more than one, and
`head` raises rather than choosing. New application revisions likewise need
`--head <label>@head` to say which branch they extend, or Alembic aborts with
"Multiple heads are present".

**On a database that already has these tables** -- created by `create_all` or
by the application's own migrations -- stamp the branch instead of running it,
once:

```python
command.stamp(config, "actant@head")
```

That records it as applied without re-issuing the DDL. Later Actant revisions
then apply normally. An application that had been migrating these tables on
its own branch should also stop doing so: drop them from its `target_metadata`
and exclude them from autogenerate, or the two branches will both try.

## 0.4.0 - 2026-08-31

### Added

- Added provider-reported token usage to `Message` as `input_tokens` /
  `output_tokens`, with a `total_tokens` property. The OpenAI and Anthropic
  providers already read these off the response for rate limiting; they now
  survive to the caller and are persisted on the message header row, so the
  transcript is itself the usage record. `None` means the provider reported
  nothing, and is deliberately distinct from a reported `0` — a caller
  billing on these must treat unknown as unknown, not as free. The Gemini
  and Qwen providers do not report usage yet and leave both fields `None`.

### Upgrading

The `actant_messages` table gains two nullable columns. `create_all` handles
a fresh database; an existing one needs:

```sql
ALTER TABLE actant_messages ADD COLUMN input_tokens INTEGER;
ALTER TABLE actant_messages ADD COLUMN output_tokens INTEGER;
```

Rows written before the upgrade keep `NULL` usage, which reads back as "not
reported". Nothing else changes: the new fields are optional everywhere, and
a message without usage serializes exactly as it did in 0.3.2.

## 0.3.2 - 2026-07-21

### Changed

- Added validated approval prompt templates such as
  `@tool(approval="Publish {title}?")`, keeping callable approval policies as
  an advanced escape hatch.

## 0.3.1 - 2026-07-21

### Changed

- Updated the main quickstart to use thread-scoped typed events and automatic
  worker publishing instead of custom hook and stream-listener classes.
- Made detached local-server startup wait until Temporal's `default` namespace
  is ready, preventing immediate clients from racing container initialization.

## 0.3.0 - 2026-07-21

### Added

- Added a thread-scoped runtime handle with commands, projection reads, and
  typed live events.
- Added `@tool` and `FunctionTool` for annotated sync and async functions,
  including generated JSON schemas and validated arguments.
- Added concise approval, admission, and deferred-resolution callbacks on
  function tools while preserving class-based tools for advanced behavior.
- Added import-cycle regression coverage and automatic worker event
  publishing through explicit event sink/source protocols.

### Changed

- Replaced deferred async-activity completion with durable workflow signals
  and conditions. Human waits now require no application polling or waiting
  activity, and only the workflow may advance an agent run.
- Renamed the public resolution command to `AgentRuntime.resolve_tool_call`.
- Simplified tool-call projections by removing Temporal activity routing IDs.
- Clarified the workflow structure as thread lifecycle → agent run → agent
  turn → tool-group barrier, and preserved thread turn counts across
  `continue_as_new` history rotation.
- Added typed not-found and not-waiting errors for invalid tool resolutions.

## 0.2.0 - 2026-07-20

### Added

- Installed `actant server` CLI for starting, inspecting, logging, stopping,
  and resetting a Docker-backed local Temporal development server.
- Live demo flow for independently approved parallel tools, durable
  cancellation, and continuation on the same thread.

### Changed

- Consolidated repository Temporal recipes behind `just server <command>`;
  detached execution is now the `--detach` flag on `server start`.
- Simplified the README and expanded the architecture, runtime, tool,
  subagent, and release documentation.
- Deferred approval rendering now follows the tool's declared wait kind
  instead of requiring a special tool name.

### Security

- Added regression coverage requiring OpenAI Responses API requests to use
  `store: false`.

## 0.1.0 - 2026-07-20

### Added

- Temporal-native, long-lived agent threads with durable inboxes.
- Explicit `ALLOW`, `BLOCK`, and `WAIT` tool admission.
- Parallel tool execution with a deterministic group barrier.
- Durable external resolution for approvals and other deferred work.
- Nested subagent delegation with parent-facing completion propagation.
- In-memory and SQLAlchemy/Postgres projection stores.
- Optional OpenAI, Anthropic, Gemini, and Qwen provider adapters.
- Deterministic FastAPI and React demo with streaming and approval flows.

[0.3.2]: https://github.com/johnathanchiu/actant/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/johnathanchiu/actant/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/johnathanchiu/actant/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/johnathanchiu/actant/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/johnathanchiu/actant/releases/tag/v0.1.0
