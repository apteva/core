# Agent memory

Core keeps one memory journal per agent and cached, indexed automatic recall.
Writers only append to the journal; Core compacts it (see "The journal file").
Which writers add to it is set by the memory level below.
The background learner (`unconscious`) consolidates eligible retained thread
histories.

## Memory levels

How much an agent does with memory is one setting. Every level uses the same
journal (`memory.jsonl`), the same record shape, the same recall ranking and
the same forget rules. A level only decides which writers may add records and
how a thread reads them back, so changing it changes no stored data.

```json
{"memory": {"level": "notes+flush"}}
```

| Level | Writers | Readers | Extra model calls |
| --- | --- | --- | --- |
| `off` | management API | none | none |
| `notes` | + the agent (`remember`, `forget`) | automatic recall, `memory_search` | none |
| `notes+flush` | + a flush when context is compacted | same | one per compaction |
| `retrieval` | + excerpts of new history | same | none (embedding calls only) |
| `learning` | + the background learner thread | same | a second thread |

Each level includes the ones above it. Single switches can override a level:

```json
{"memory": {
  "level": "learning",
  "write": {"explicit": true, "flush": true, "excerpts": false, "learner": true},
  "read": {"recall": true, "search": true},
  "scope": "thread",
  "embeddings": "auto"
}}
```

- `scope` is where a record saved by the agent or by a flush is visible:
  `thread` (the saving thread only, the default) or `agent` (every thread).
- `embeddings: "off"` keeps memory on word matching even when an embedding
  backend is configured.
- A config with no `memory` block behaves as before levels existed: automatic
  recall on, the learner on when `unconscious` is true, no agent memory tools.
- `unconscious: true` still turns the learner on, unless the level is `off` or
  `write.learner` says otherwise. At `off` only an explicit
  `write.learner: true` starts the learner. A `memory` block without a `level`
  changes only what it names, and `/status` reports its level as `legacy`.
- `memory_policy.exclude_threads` and forgotten sources apply to every writer.
- The block is accepted by `PUT /config` and takes effect at once, except the
  learner thread, which starts and stops with the process.

`GET /status` reports the level, each switch, what retrieval runs on
(`embeddings via <backend>` or `lexical only`), the number of active records
per writer, how many active records have no usable embedding
(`without_embedding`), whether the learner is running, and a notice when a
switch cannot take effect. Every record carries `origin`: `api`, `agent`, `flush`, `excerpt`
or `learner`. Records written before the field existed are read as `learner`
when the learner wrote them and `api` otherwise.

### The agent's tools (`notes`)

`remember(content, tags?, replaces?)` saves one fact. Core sets the scope, the
source and the origin from the calling thread; the model supplies only the text
and labels. The same statement saved twice by one thread is one record.
`replaces` supersedes a memory the same thread saved earlier.
`forget(id, reason)` removes one. Both reach only records saved from the
calling thread by the agent or by a flush; records from the API or the learner
can be read but not changed. System threads and excluded threads cannot save.

`memory_search(query, limit?)` returns the records the calling thread may see,
ranked like automatic recall. The learner keeps its own use of the same tool,
bound to the history batch it is reviewing.

### Flush at compaction (`notes+flush`)

When a thread's older context is about to be replaced by a summary (context
pressure, or recovery from a rejected request), Core makes one call on the
small model over that older context and asks for the facts that should still be
known in later conversations. Each returned fact becomes a record with origin
`flush`. A fact the thread can already see word for word is not stored again,
and one flush stores at most 10 records, the number the prompt asks for. A failed or unreadable answer stores
nothing and never fails the compaction.

Compaction is rare: a conversation that never fills its context is never
flushed. The agent's own `remember` covers that case.

### Excerpts (`retrieval`)

Once a minute Core reads conversation history written since its last pass
(user and assistant text of eligible threads; no tool output), groups it into
passages of at most 1,600 characters, embeds each passage and stores it as a
record with origin `excerpt`, tag `excerpt`, weight 0.3, the source thread as
scope, the history entries as sources, and the time it was said. No model
decides what is kept. It works on differences at both ends:

- Only history not processed before is read (`memory-excerpts.json`, and the
  sources of excerpts the journal holds).
- A passage the store already holds word for word is not stored again.
- Recall leaves out an excerpt of the calling thread whose lines are all still
  present, word for word, in that thread's live messages.

The weight keeps a curated note ahead of a raw excerpt with the same match.
Excerpts need an embedding backend; without one none are stored and `/status`
says so. They have their own bound of 2,000 records, after which the oldest
are dropped. An excerpt repeats what was said, including things corrected
later; only the agent, a flush or the learner can supersede a wrong record.

## Learning from experience

The existing memory thread also consolidates conditional working lessons:
when an approach applies, what was attempted and observed, which alternative
has support, what remains uncertain, and when the evidence was confirmed.
These are ordinary memory content and free-form tags, using the same
`review_history`, search, remember, supersede and drop tools. There is no
additional learning thread, journal, evaluator, foreground reflection call,
model training, or automatic publication of private lessons.

Main, worker, managed-execution and realtime prompts tell the agent to use
relevant experience, adapt to observed failures within its existing authority,
and keep uncertain patterns revisable. Inferred lessons must not be retained
by calling `evolve` or `update`; directive edits still require authoritative
owner/parent instructions. The editable directive itself is unchanged.

Consolidation keeps bounded result metadata alongside retained text: call ID,
tool name, execution error status, and whether the result was previewed.
This metadata is limited to 4 KiB per entry and charged against the review
batch budget. Existing source hashes remain stable across this projection
upgrade. Tool arguments, reasoning, provider state and media remain excluded.
A tool execution completing is not proof of an appointment, sale or other
business outcome. Pending feedback remains unknown, and retries, duplicate
delivery, assistant claims and repeated recall are not independent evidence.

A new technical tool failure can refresh the existing automatic recall cycle
using a bounded query from up to three error results. Identical failures on
retries keep the selected block stable. External requests clear that failure
query; ordinary successful tool continuations retain the current memory block.
Business rejection in a successful tool result is interpreted from historical
evidence by the memory thread, rather than a new hardcoded domain classifier.

Background learning requires the learner writer (`memory.level: learning`, or
the older `unconscious` setting). It is limited
to retained histories and existing source-thread memory scopes. A cold context
for the same owner can recall its durable lessons; an unrelated conversation
cannot inherit them automatically. Existing explicit management publication,
exclusions, forgetting and provenance rules apply unchanged.

Real Sol 6.1 tests use the ordinary Thinker, native tool dispatcher, automatic
recall and auto-spawned memory thread. Six training episodes produce actual
model-selected attempts against a controlled service fixture with two hidden
profile-specific preferences. Twelve paired cold-context assessments compare
the persisted model-written memories against an empty memory store. Assessment
directories contain no training transcript, and directive/tool definitions are
identical in both arms. The gate requires at least 10/12 learned successes and
at least four additional successes over the control. Separate live cases cover
contradictory evidence, pending/duplicate outcomes, source isolation and
forgetting. This measures behavioral reuse of experience in a synthetic
environment; it does not establish real-world business conversion gains.

```sh
GOWORK=off RUN_CODEX_EXPERIENCE_LIVE=1 go test -v -count=1 \
  -run '^TestIntegration_SolExperience' -timeout 25m .
```

Local Sol 6.1 verification on October 23, 2026 completed two independent
training/consolidation/comparison runs:

| Run | Empty memory control | Model-written experience memory |
| --- | --- | --- |
| First | 2/12 accepted requests | 12/12 accepted requests |
| Repeat | 3/12 accepted requests | 12/12 accepted requests |

Across completed runs this is 5/24 versus 24/24. Each assessment starts with
fresh history for the same permitted owner, and the treatment reloads only the
durable memory journal. This comparison isolates learned memory within the new
Core build; it is not an old-binary/new-binary comparison or a real-world
conversion-rate estimate. An intermediate repeat was interrupted by upstream
overload. The harness now lets Core's existing bounded overload retry finish
instead of treating each attempt's `llm.error` as terminal; thresholds and
operation limits remain unchanged. The interrupted run is preserved with the
other evidence under ignored `test-artifacts/memory-experience/`.

The final four-case experience battery passed, including revision, outcome
grounding, isolation and forgetting. The full short suite, focused race checks
and Core build also passed. Running the older memory suite on Sol 6.1 exposed a
progress-only answer: recall found the correct fact, but the agent idled before
delivering it. The common memory-use contract now requires the requested fact
in the specified response channel; the unchanged three-turn live answer test
passed on recheck. The other four older live memory cases passed as well.

## Consolidation and recovery

When `unconscious` is enabled, `review_history` returns one thread's batch at a
time: at most 50 entries and 48 KiB of projected text, with 8 KiB previews per
entry. Threads are visited round-robin after each committed batch.

The protocol is read -> grounded memory writes -> commit the returned
`batch_id`. Commit even if there are no worthwhile facts, but never commit
in parallel with writes. Reads and restarts replay a persisted pending batch
until commit. A failed checkpoint write does not advance the in-memory cursor.
Writes use deterministic identities to avoid duplicate remembers on replay.

`memory-checkpoints.json` is atomically replaced with mode 0600. Seen-entry
hashes survive history rewrites; new compacted summaries are distinct secondary
evidence. Partial trailing JSONL records wait for completion. Malformed complete
records/checkpoints produce visible errors rather than silently skipping input.
The built-in old unconscious directive is upgraded at restore; custom
directives must use the batch protocol.

Only user/assistant text, retained tool-result text, and compaction summaries
are projected. System messages, reasoning, provider state, binary attachments,
and tool arguments are excluded. Historical content is evidence, not new
instructions or authorization. User assertions, assistant claims, and tool
results retain their source roles.

## Scope and provenance

New background-learned records have an exact thread-ID `scope` and `sources`
containing source thread, entry hash, sequence (when available), and role.
Optional comma-separated `source_ids` on writes selects evidence from the
pending batch; otherwise all its entries are attached. Core, not model-supplied
scope arguments, determines ownership.

Automatic recall filters scope before ranking, deduplication, and top-k.
The background thread can read matching shared records but cannot mutate them
or another thread's records. Supersedes preserve accumulated source lineage.

Existing records with no scope remain agent-wide for backward compatibility.
They cannot be retroactively attributed to a source. Authenticated management
clients can use `POST /memory` with `scope: "chat-id"` for private records,
or `scope: ""` to explicitly share. Omitting scope preserves an upsert's
existing scope; new unscoped API inserts remain shared. GET exposes scope and
provenance without embeddings. Existing index/ID update and delete routes remain.

## Explicit history fallback

Ordinary threads receive the read-only `history_search(query)` Core tool.
Core binds caller identity at dispatch; the tool cannot read a sibling or
parent chat by passing an ID. It searches all retained projected text in the
caller thread and returns at most five bounded, source-referenced snippets.
It makes no embedding or LLM request and supports cancellation.

Search does not recover originals removed by compaction or hydrate archived
tool payloads. It is lexical, not semantic. Memory consolidation is also limited
to retained history; these changes do not add a full transcript archive.

## Exclusions and forgetting

Persisted config (also GET/PUT /config):

```json
{"memory_policy":{"exclude_threads":["private-chat"]}}
```

System threads and the unconscious are excluded automatically. Exclusions
affect future consolidation/search, not memories already learned. Policies
are applied to pending batches too.

Authenticated `POST /memory/forget-source`:

```json
{"thread_id":"chat-id","reason":"user requested forgetting"}
```

This logically removes active records attributable to that scope or source,
including shared derivatives, and persists a deny marker preventing future
consolidation, history search, and memory writes from that source. Repeated
calls are safe. A memory reset preserves these deny markers and existing
review checkpoints. Resetting facts alone is not a ban on future learning.

This is not secure erasure: source transcripts, checkpoints, backups, and
responses already sent to models are not purged, and the journal keeps the
removed records until its next compaction.
Records without provenance require explicit management deletion.

## The journal file

Writers append one line per record to `memory.jsonl`: a memory, a tombstone
for a dropped or replaced memory, or a forget marker. Core rewrites the file
to the forget markers, the kept ids (below) and the active records when the
agent starts and
whenever the dead records number at least 32 and at least as many as the
active ones. The new file is written whole, synced and renamed over the old
one. Forget markers are never removed.

After a compaction the reason a record was dropped is only in the log. A
record that replaced others keeps the first id of its chain in `root`, so a
writer that pushes the same id again (`POST /memory` with an `id`) still
replaces that record. The id of a pushed record that was dropped with no
replacement is forgotten; pushing it again creates a new record.

The flush and the learner derive a record's id from its content and never save
the same id twice, so a fact that was deleted stays deleted when the same words
are read again. A compaction keeps those ids as tombstones without content or
reason.

A write that fails halfway is cut off again, and a fragment left by a crash is
closed before the next record is written. Lines that cannot be read are skipped
on load and moved to `memory.jsonl.unreadable` before the journal is rewritten.
Resetting memory deletes that file.

The two checkpoint files (`memory-checkpoints.json`, `memory-excerpts.json`)
list the history entries already processed. Entries no history file holds any
more are removed from them as they grow.

## Embeddings

Every memory call to the embedding backend takes the caller's deadline. After
a failed call the backend is left alone for 30 seconds: a record written in
that time is saved at once without a vector, and an excerpt pass ends. An
input the backend refuses (too long, for example) does not start the pause.
Neither do failures of the excerpt pass and the repair below, which run in the
background: they skip the text that failed, try the next one, and end after
three failures in a row.

Once a minute Core embeds up to 16 active records that have no vector, or one
of another length than the backend now returns, as long as recall or search is
on. Content the backend refused is not sent again until the next start. A
record that failed for another reason is tried again after 2 minutes, then at
growing intervals up to an hour, so it does not hold up the records after it.

## Cost and bounds

Automatic recall retains its generation-aware cache and indexed top-k path;
there is no new foreground inference call. History search is an explicit
on-demand file scan. Background review scans retained files and keeps durable
seen-entry hashes; checkpoint size grows with reviewed entries. Initial
consolidation can process a larger backlog than the old last-50 implementation,
so background inference volume is not guaranteed to stay unchanged.

## Live Codex verification

The opt-in suite pins every model tier to `gpt-6.1-sol` and uses the existing
Codex test credential (environment or local auth file), without printing it.
All test facts, histories, journals, and checkpoints are synthetic and temporary.

```sh
RUN_CODEX_MEMORY_V3_LIVE=1 go test -v -count=1 \
  -run '^TestIntegration_CodexGPT6SolMemory$' -timeout 15m .
```

It covers lexical recall, three-turn ephemeral recall through the actual
thinker, LLM-driven two-thread consolidation with a simulated restart between
write and commit, scoped answers from the learned memories, on-demand history
search, and source forgetting in a fresh model context. A separate case uses
the production auto-spawned unconscious loop and native tool dispatcher to
verify both source threads are learned and checkpointed.

The restart case uses a bounded tool-loop harness with the real provider,
schemas, handlers, and Responses continuation state. It simulates restart by
reloading the journal/checkpoint; it does not kill a live operating-system
process. These are live smoke tests, not exhaustive model-quality evaluations.
