# Execution telemetry

Detailed timing events extend the existing telemetry contract. No provider
payload, scheduling policy, retry policy, tool routing, or event delivery
semantics change. Existing `llm.start`, `llm.done`, `llm.error`, `tool.call`,
`tool.result`, `thread.spawn`, and `thread.done` events remain available.
Inline `tool.result.duration_ms` now measures elapsed time instead of always
reporting zero.

## Correlation

The original envelope still carries agent (`instance_id`), thread, event ID,
and wall-clock time. Additional IDs are inside `data`, so older servers retain
them without a schema migration:

- `worker_run_id`: one runtime incarnation; distinct from the reusable thread ID.
- `turn_id`: one inference turn, shared across its retries and fallbacks.
- `request_id`: one provider `Chat` attempt; `attempt` counts attempts within
  the turn and `role` identifies primary/fallback selection.
- `http_attempt_id`: one physical HTTP submission, including adapter-local
  authentication/options retries within a `Chat` attempt.
- `tool_span_id`: one tool invocation; the existing `id` remains the original
  provider tool-call ID. Reused `call_0` values therefore remain distinguishable.
- `execution_ids`: tracked incoming workflow executions, when present.
- Child runs carry `parent_worker_run_id`, `parent_request_id`, and, when
  created by a tool, `parent_tool_span_id`.

Async tools capture their origin at admission. Later model turns cannot
relabel their results. IDs that do not apply, such as a request ID before
the worker's first inference, are empty; an untracked event does not acquire
a fabricated workflow execution ID.

## Events and timing

Creating a child through `POST /threads/{id}` or lazy `POST /event` delivery
does not cancel main's inference or discard its response. Construction is
serialized by the owning loop while inference runs; the existing parent inbox
notification is consumed on the next turn. Concurrent duplicate creation
remains idempotent. Edits to the active thread's configuration, permissions,
or history still invalidate its request before the changed state is applied.

| Event | Meaning |
| --- | --- |
| `llm.request.queued` | Provider attempt entered preparation. |
| `llm.request.started` | Inference capacity acquired; entering provider Chat. |
| `llm.request.first_output` | First nonempty reasoning/text/tool callback, once per output kind. |
| `llm.request.finished` | Attempt returned, failed, timed out, or was cancelled, including pre-dispatch failures. |
| `llm.http.started` / `headers` / `finished` | Physical submission, response headers, and body closure or transport failure. |
| `llm.retry.scheduled` / `finished` | Planned backoff and actual wait, including interrupted waits. |
| `tool.execution.queued` / `started` / `finished` | Admission, execution after capacity wait, and terminal outcome. |
| `worker.created` | Creation accepted, before setup and launching the loop. |
| `worker.ready` | Runtime loop entered; deferred workers have not reached this milestone. |
| `worker.first_inference` | First provider Chat dispatch. |
| `worker.first_action` | First tool execution attempt, attributed to its originating request and tool span. |
| `worker.finished` | Completed, failed, or cancelled; emitted once per run. |

Model `preparation_ms`, `queue_ms`, and `duration_ms` separate request
preparation, inference-capacity wait, and provider Chat time. `total_ms`
covers the entire attempt. First-output offsets are relative to Chat dispatch,
not the first SSE frame: empty metadata frames are not model output.
Tool `queue_ms` includes admission and capacity wait. Worker `elapsed_ms`
starts at creation. All durations use monotonic elapsed time.

Request completion includes provider/model, input/output/cache usage, and
existing provider timing diagnostics. `usage_reported=false` means core did
not receive nonzero usage; zero counts on failed calls are not evidence of
zero provider billing. A transport `closed` outcome only means the HTTP body
closed; use `llm.request.finished` for the parsed model outcome. HTTP records
contain status and provider request IDs, never headers or bodies.

Streaming callbacks define observable output. Providers that return output
without streaming callbacks have no invented first-output timestamp.
Realtime sessions retain their existing `realtime.*` session/usage events;
the request events cover request/response inference, while shared worker and
tool instrumentation also applies to realtime workers.

## Tool activity labels

Registered tools expose a required nonempty `_reason` string to the model.
Core strips that operator-only field before dispatch and emits it as
`tool.call.data.reason`. Omitting it, or sending only whitespace, does not
block execution: Core uses the first sentence/line of the captured tool
description, capped at 160 characters. Without a usable description, Core
uses the tool name as a readable operation label. Fallbacks never include
argument values or claim that an operation succeeded.

`reason_source` identifies `model`, `tool_description`, or `tool_name`, so a
nonempty activity label does not conceal an upstream omission. The same
preparation applies to asynchronous tools, main-thread inline tools, and
worker inline or unavailable-tool calls. Consumers such as Conversations
can keep reading `reason` without changes. Existing persisted empty labels
are not backfilled.

`tool.arguments` at the `provider_raw` stage retains the original model JSON;
fallback labels are never injected into replay arguments. Use that event to
distinguish a model omission from an argument-conversion or telemetry bug.

## Compatibility and aggregation

Tool result preview truncation and model-context projection are separate.
`tool.result.result_preview_truncated` is the explicit preview flag;
`result_truncated` remains its compatibility alias. Neither means the model
received a shortened result. `tool.result.context` reports original and
projected tool-result bytes and `results_shortened` for the prepared request.
Provider request budgets still report the final serialized request estimate.

`llm.fallback.skipped` identifies candidates whose input cannot fit, including
the candidate's complete budget. `context_window_source` distinguishes live
model capabilities, the static table, and `unknown_model_default`; an unknown
default is not an advertised provider limit. Input-size rejection does not
trigger fallback compaction or rewrite the primary's durable history.

Continue calculating existing usage/cost/call totals from `llm.done` and
existing realtime usage events. Do not count detailed request or HTTP records
as additional billed calls. Legacy `llm.done.duration_ms` remains the turn
duration, including retries; its emission still follows tool handling.

Do not add nested durations (`total_ms` plus its component durations), HTTP
attempts plus their containing Chat duration, or parallel worker/tool times
to calculate wall-clock latency. Correlate intervals to determine the critical
path. Raw event counts and storage volume naturally increase; the existing
dashboard work timeline ignores the new diagnostic event types.

New timing events use the existing buffered telemetry forwarding path.
They have the same delivery guarantees as ordinary telemetry, not an fsync
per model chunk. A crash can leave an open interval. Existing durable terminal
tool receipts retain their previous durability behavior.

## Verification

- `go test -short ./...`
- `go test -race -short -run 'TestExecutionTelemetry|TestThreadProfile|TestCallLLMWithRetry|TestTelemetry' .`
- `RUN_CODEX_EXECUTION_TELEMETRY=1 go test -run '^TestCodexExecutionTelemetry$' -v .`
- Server: `go test -short -run 'TestExecutionTelemetryAdditiveCompatibility|TestTelemetry' .`
- Dashboard: `bun test src/components/AgentView.executionTelemetry.test.ts`

## Scoped execution control

Execution pauses are cooperative breakpoints, controlled independently of the
realtime transport. Existing configurations and unscoped `POST /control` actions
retain instance-wide behavior. To pause only the root before it does background
work, configure Core before startup:

```json
{
  "execution_control": {
    "mode": "auto",
    "scope": "instance",
    "threads": {
      "main": {"mode": "paused", "breakpoints": ["iteration.start"]}
    }
  }
}
```

Thread rules target exact IDs and are not inherited by children. A pause in the
configuration Core starts with holds after every restart until it is released.
A pause or step asked for over `POST /control` holds the running process only
and is not saved; a `run` is saved. Core logs a `BOOT` line when it starts
paused, and `/status` has a top-level `held` that is true while any thread waits
at a breakpoint (`paused` there is the agent's own pause). All threads still share the instance controller. An
instance breakpoint takes precedence: a thread-scoped run or step cannot release
it. Instance `run` resumes the instance gate while retaining explicit thread
pauses. An explicit instance `step` can release one selected gate, as before.
Step credits are temporary and are not restored after a restart.

The existing Core `POST /control` endpoint accepts:

```json
{"action":"pause","scope":"thread","thread_id":"main","breakpoints":["iteration.start"]}
{"action":"step","scope":"thread","thread_id":"main"}
{"action":"run","scope":"thread","thread_id":"main"}
```

Omitting breakpoints on a new rule uses the existing default execution
breakpoints; use `iteration.start` explicitly to stop before inference. Thread
`run` removes the exact rule. Unknown scopes, invalid IDs and unknown breakpoints
are rejected. Checkpoint restoration remains instance-scoped. Cancellation still
exits a blocked worker; permissions, approvals and tool checks remain in the
ordinary worker path.

For Server runtime spawning, the equivalent opt-in startup request is:

```json
{"start_paused":true,"start_paused_scope":"thread","start_paused_thread_id":"main"}
```

Omitted startup scope retains the existing instance-wide pause. Voice Evals and
simulated voice callers explicitly use the root-only scope. Text Evals retain
instance-wide pause and stepping. These fields require coordinated SDK, Server,
Environments and Evals releases; older servers do not implement their semantics.

Execution state is observable separately from provider latency:

- `realtime.execution_queued`: an assignment is ready for worker dispatch, with
  request, revision, delegation and worker IDs.
- `execution.waiting`: a worker is blocked, with `state: blocked`, its exact
  `phase` and the blocking `scope` (`instance` or `thread`). `/status` includes
  every waiter and its current blocking scope, even after controls change.
- `execution.running`: the worker passed its execution gates and entered request
  preparation/inference, with assignment correlation. Provider HTTP admission is
  still measured by `llm.request.started` and `llm.http.started`.
- Legacy `realtime.execution_started` remains a dispatch event, explicitly marked
  `state: queued` and `measurement_stage: assignment_dispatched`. It does not
  prove that the worker passed a pause gate.

This control does not alter audio buffering, provider turn-taking, playback or
forced response/commit behavior. It does not resolve the independent realtime
finalization timeout.
