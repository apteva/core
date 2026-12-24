# Context budgeting and overflow recovery

Core checks a request after selecting its native tools, then checks the exact
serialized body inside the Responses, OpenAI-compatible, Anthropic, and Gemini
adapters before HTTP submission. Requests include system instructions, history,
structured calls/results, provider response state, images, and tool schemas.

`llm.request_budget` records provider/model, preparation stage, SHA-256 request
fingerprint, serialized byte length, token estimates, output reservation,
context window, safe input budget, and whether submission was blocked. At the
`serialized` stage the fingerprint and bytes describe the actual HTTP body.
Prompts, media, and credentials are not included in these diagnostic events.

Token counts are estimates, not tokenizer measurements. Image bytes are not
counted as ordinary text; opaque provider state is conservatively accounted
for. The input budget subtracts a 10% margin and the adapter's output limit,
or a 16,384-token reservation when no explicit output limit is sent. Unknown
models use the existing 512 KiB text fallback expressed as 131,072 tokens.
Telemetry labels that fallback with `context_window_source=unknown_model_default`.
Anthropic ordinary turns default to 16,384 output tokens, bounded by the model
maximum. Its provider configuration can set `max_output_tokens` from 1 to
64,000 when the task needs a different output allowance; zero uses the default.
Prepared Anthropic estimates exclude Responses replay state and reasoning
that its adapter does not send.

## Recovery

A preflight overflow or recognized provider context-limit error triggers
recovery instead of an unchanged transient retry or immediate fallback:

1. Archive the complete rejected request before reducing it.
2. Project oversized machine payloads and older opaque response state while
   preserving ordinary messages, instructions, and in-flight native calls.
   Structured JSON keeps small fields and exact numeric identifiers when it
   fits. Wide objects/arrays also receive a whole-result cap, with an explicit
   incomplete excerpt and archive receipt instead of unmarked partial JSON.
   Structured state notes have an aggregate budget and survive subsequent
   tool-result aging and restart.
3. If necessary, summarize older history in bounded batches. An oversized
   single message is fed as ordered UTF-8-safe fragments, including every byte
   of its serialized content. Preserve current instructions and the latest
   external request verbatim while allowing completed tool exchanges after
   that request to be summarized. Previous continuation summaries may be
   merged again. Request-only context, pending calls, and their parallel
   call/result groups remain outside the summary. Empty/failed summaries
   never trigger blind deletion.
4. Use the rejecting request's complete input budget, including schema
   overhead. A smaller projection that fits is accepted even below a 5%
   reduction; one that remains over budget proceeds to summarization. For
   provider errors without a measured budget, require at least a 5% reduction
   and at least 128 estimated tokens. Every candidate is budget-checked again
   before submission. At
   most three recovery passes run within the existing five-minute request
   deadline.
5. Archive the complete previous session journal, including history outside
   the live tail, and atomically checkpoint the reduced durable context.
   Before any journal rewrite, archive each original tool result under its
   original call ID, including small results previously stored only inline.
   Archive/index failures abort the rewrite. `history_search` can resolve
   those IDs after compaction and restart; a full-journal snapshot alone is
   insufficient for call-ID lookup.
   Consumed event IDs survive the checkpoint. Session revisions invalidate
   obsolete background summaries without waiting for their model calls.
   Earlier summaries, and entries from before the live conversation, stay in
   the rewritten journal: this recovery did not summarize them. An empty
   `_compacted` entry marks where the live conversation begins, and a restart
   loads messages from after it.

Live Venice coverage (uses synthetic history and a deliberately smaller Core
budget to force both recovery paths against the real model):

```sh
RUN_LLM_INTEGRATION_TESTS=1 VENICE_API_KEY=... GOWORK=off go test -run '^TestIntegration_VeniceLongToolRunRecovery$' -count=1 -timeout 6m -v .
```

Archives use the existing private, content-addressed tool-result archive and
its size/quota limits. Request and journal references are recorded in recovery
diagnostics; payload receipts and state notes retain references in context.
The archive is limited to 1 GiB (`APTEVA_TOOL_ARCHIVE_MAX_BYTES`) and nothing in
it is deleted to make room. When it is full the agent keeps running: a large
tool result is saved as an excerpt with a "not archived" marker, and
`tool_archive` in `/status` shows the usage and the number of such results.
Recovery snapshots may use a quarter more.
Archive/checkpoint failure leaves the original live context intact.

If no safe reduction fits, the execution fails with `context_management_failed`
and the underlying cause. Core does not retry an identical rejected request
or clear the thread. Summaries remain model-generated: original archives are
retained for inspecting details omitted from the working context.

## Provider fallback

Core checks configured fallback candidates in order against the current input
budget before routing. An incompatible candidate is skipped without making
summary requests or modifying the primary's durable history. Another candidate
with sufficient capacity can be selected; otherwise bounded primary retries
continue. A suitable candidate can still trigger recovery if the provider's
actual serialized request or response rejects the context.

Primary and fallback errors retain separate identities and are separately
observable through `llm.provider_error`; combined errors preserve both causes.
A permanent fallback failure is attempted once per retry cycle and does not
prematurely stop recovery of a transient primary failure. A context-limit
failure is handled on the affected provider first. Core cannot repair an
invalid provider credential; configuration must be corrected separately.

## Regression checks

Tool-result history uses OpenClaw-style whole-result excerpts. Default per-result
text caps are 16,000 UTF-8 bytes for unknown/smaller windows, 32,000 for windows
of at least 100,000 tokens, and 64,000 for windows of at least 200,000 tokens.
The shared historical budget is at most 256 KiB; both limits are additionally
bounded by 30% of the model's safe input budget after output reservation. These
are byte budgets, not exact tokenizer counts. There is no 512-byte field limit
and no transformation of long JSON strings into `omitted_bytes` objects.
Main startup and worker respawn resolve the same model-aware cap before loading
archived history; restarting does not silently revert larger models to a 16 KiB
preview. Standalone history reads without a model budget use the 16,000-byte
fallback, and historical image bytes remain excluded from model reloads.

New pruning requires actual pressure: at least 256 KiB of tool-result text in
the current projected request or estimated request context reaching 30% of the
safe input budget. Three successful consumption calls only establish eligibility;
age and checkpoints alone do not initiate pruning. The most recent three
assistant turns, bootstrap reads before the first external user message, pending
calls, and the current computer screenshot/navigation metadata stay intact.
Compressed image bytes do not count as retained text. Existing projections replay
stably to avoid cache churn; full source bytes remain unchanged in the archive.

An oversized older result keeps an equal-share head/tail excerpt, with an explicit
incomplete-text marker and `history_search(call_id="...", offset=0)` recovery hint.
Results fitting their whole-result budget remain verbatim. The existing
`history_search` tool accepts a call ID and UTF-8 byte offset/limit (default 16,000,
maximum 64,000) to retrieve exact text from that caller's archive, or retained
journal for a small result. Follow `next_offset` until `complete=true`.
Archive retrieval survives compaction and restart, checks content hashes, respects
source withdrawal/exclusion, and never reintroduces historical image bytes or
allows another thread's call ledger to be read. Historical text retains its
original authority; recovery does not create new instructions or authorization.

`context_recovery_test.go` covers wire-level context rejection, blocked oversized
requests/tools/instructions, state and journal preservation, restart, structured
JSON and 64-bit IDs, in-flight work, background compaction coordination, and
fallback authentication failures.

```sh
go test -short ./...
go test -race -short ./...
RUN_CODEX_CONTEXT_RECOVERY=1 go test -run '^TestCodexContextRecoveryPreservesReleaseState$' -v -timeout 7m .
RUN_CODEX_CONTEXT_EFFICIENCY_LIVE=1 go test -run '^TestIntegration_CodexGPT61SolContextEfficiency$' -v -timeout 8m .
RUN_CODEX_COMPUTER_VISION_LIVE=1 go test -run '^TestIntegration_CodexGPT61SolComputerVisionRetention$' -v -timeout 3m .
```

The context-recovery opt-in test uses saved Codex authentication and `gpt-5.6-terra`. It injects
the first context rejection; subsequent summarization and continuation calls
are real Codex requests using synthetic local state, with no external actions.
It checks bulky tool output, semantic history reduction, and structured release
state beside large image/document fields.

The context-efficiency opt-in test uses `gpt-6.1-sol`. It compares provider-reported
input tokens before and after projection, checks exact state and model-provided
tool reasons, and exercises stable tool selection, configuration no-ops during
streaming, a compatible fallback after an injected 429, and oversized history
summarization. The tool observations are synthetic and no external actions run.

The computer-vision opt-in test uses `gpt-6.1-sol` to read the exact quadrant
colors from a synthetic screenshot after mature-result pressure compaction.
The colors are absent from the tool text, so success requires receiving pixels.

## September 8 Lily incident

Read-only production telemetry for agent 13 showed that September 7 compaction
reduced 144 messages to 23, but its own token estimate only fell from 487,155 to
399,102 against a configured 272,000-token window. Core submitted that oversized
result anyway. September 8 attempts at 07:40:01 and 07:40:09 UTC reused the
oversized retained history without another compaction event; both primary
requests failed with `context_length_exceeded` and Anthropic fallback failed
with invalid-key HTTP 401.

The previous preflight required enough removable old messages and enough
estimated benefit from a fixed 20-message tail. It did not enforce that the
result actually fit, omitted schemas and opaque Responses state from its
estimate, and did not classify context rejection as requiring a changed
request. Tool-result aging also advanced only after successful responses, so
rejection did not make the oversized retained results eligible for aging.
Historical logs did not contain exact serialized request sizes/fingerprints;
those are now recorded for future diagnoses.

No production agent state, credentials, or server source was changed by this
implementation. Deploying the updated core and repairing fallback credentials
are separate operational steps.
