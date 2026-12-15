# Tool discovery reliability

## What a model sees

Main, conversation and standard worker threads resolve the same policy within
their own permissions. The directory uses only authorized MCP entries. Exact
grants do not expose sibling tools. The existing `no_spawn` filter applies.
Realtime sessions keep their [separate visibility rules](realtime-tool-visibility.md).

| MCP loading policy | Direct mode (`eager`) | Discovery mode |
| --- | --- | --- |
| `always` | Native schema | Native schema |
| `auto` | Native schema | Directory |
| `deferred` | Directory | Directory |
| Outside the thread's grants | Hidden | Hidden |

By default, the combined estimated cost of authorized `always` and `auto`
schemas determines the mode. Up to `APTEVA_DIRECT_TOOL_TOKENS` (30,000 by
default), Core uses direct mode. `APTEVA_TOOL_SEARCH=on` forces discovery and
`off` forces direct mode. Explicit deferral applies in both modes.

The directory starts with canonical names, short summaries and up to four
input names. Required fields come first. A question mark marks optional
fields and an ellipsis indicates omitted fields. The full schema still
governs the call. Core normalizes display text, removes control characters
and prompt delimiters, and marks server metadata as untrusted. It never
rewrites a dispatch identity. Unsafe names fall back to a count.

The combined directory and server overview use at most 16,000 UTF-8 bytes.
Core takes one eighth of the effective context window in bytes, with a
768-byte floor. This approximates 1/32 of the window at four bytes per
token. The budget refreshes on model changes. When space runs out, Core
compresses the largest server listings first to names and then counts.
A large server can collapse while smaller integrations retain full rows.
If even counts overflow, an aggregate row represents the remaining servers.
A fully direct catalog needs no search guidance.

The model can use visible tools immediately. For a missing action it can
call `search_tools` by name or capability. Core adds authorized matches to
the next request's native schemas. Search activations, exact grants,
workflow pins and execution requirements can make listed tools directly
callable. Keeping the directory stable during activation preserves the
prompt prefix. Catalog and permission changes refresh the directory.

## Search ranking and matching

Discovery indexes the full tool description and bounded semantic input-schema metadata: property names, descriptions, titles and enum/const values, including nested objects, arrays and schema alternatives. Defaults and examples are excluded. Schema traversal stops at depth 16, 2048 schema nodes or 32 KiB of indexed schema text; it never modifies the schema sent to a provider.

Exact canonical names and configured aliases resolve before descriptive ranking. Unambiguous raw MCP names also resolve: `tickets_get` finds `tickets_tickets_get`, including in longer queries. To avoid interpreting ordinary prose as an exact request, bare local names such as `get` resolve as aliases only when they are the entire query. Canonical identities take precedence, then configured aliases, then local names. Local-name ambiguity is determined across the catalog, but only authorized candidates are disclosed. Reconnect/removal rebuilds the local-name map. Aliases never become executable identities or change permissions.

Known names return only their requested authorized identities. A denied name never falls back to another operation. Unknown names alone have no matches. For an unknown name accompanied by descriptive words, `search_tools` reports `unresolved_names` and may return a separate `suggestions` array, with `match: "descriptive_suggestion"`. Suggestions have their canonical schemas loaded in the same call, but the response explicitly says they are not equivalent replacements and must be checked against the requested operation. `hits` remains reserved for exact/alias matches or ordinary descriptive results. Ambiguous local names return `ambiguous_names` with authorized candidates instead of silently choosing one. All loading remains bounded by `k`.

The internal `Search` API consumes only ordinary matches. Unresolved-name suggestions are returned separately to the model. The live registry and existing capability checks remain authoritative for presentation and execution.

Descriptive ranking uses BM25 for descriptions, a moderate local operation-name boost and a separate schema-field boost. Server vocabulary has only a small namespace weight, even when repeated in the local name. A small discovery-only vocabulary normalization handles common plurals, assignment terms and read/get/fetch terms. Canonical names are never normalized or rewritten. Repeated schema terms cannot inflate their weight, and deterministic canonical-name ordering resolves score ties.

Unicode word matching and a small set of common French, Spanish, German
and Portuguese terms help with descriptive queries. Matches in required
input names and matches to a single requested action receive a ranking
bonus. These signals apply only to lexical matches. Exact names keep
precedence. User text alone never activates a tool.

## Recovery and optional modes

Use `prefer_read` for ordinary lookups. A strict `read_only` search requires
a read classification and can omit legitimate unclassified readers. A
filtered exact name returns `access_filter`. Core keeps the strict constraint
and distinguishes this from a scope denial, lexical miss or schema budget
limit. A repeated miss for the same query, scope and catalog revision gets a
stop hint. This is guidance to the model. It does not impose a retry limit.
`already_visible` covers matching active tools and exact visible Core
functions outside the MCP index.

All three experimental features default to off.

| Setting | Effect |
| --- | --- |
| `APTEVA_DISCOVERY_USAGE=1` | Successful MCP calls add one percent per success to lexical scores, up to four percent. Counts are in memory for the current thread and catalog revision. |
| `APTEVA_DISCOVERY_EMBED_MODEL=all-minilm` | On a single descriptive miss, send a batch of the query and up to 128 eligible names, summaries and signatures to the [local Ollama embed API](https://docs.ollama.com/api/embed) on 127.0.0.1. Set `APTEVA_DISCOVERY_EMBED_PORT` to override 11434. Ensure the model is installed locally. |
| `APTEVA_CODEX_TOOL_SEARCH=hosted` | On `openai-codex` with `gpt-6.2-sol`, submit eligible deferred definitions to [hosted tool search](https://developers.openai.com/api/docs/guides/tools-tool-search). This sends more schema data to the provider. Core skips this path above 128 directory tools or 64 KiB of serialized deferred tools. Ordinary `search_tools` stays available. |

Semantic results are labeled suggestions. Core takes at most three matches
with cosine similarity at least 0.5. The ordinary scope, access and schema
limits apply. If the batch is too large, the endpoint fails or it exceeds
750 ms, the caller gets the usual lexical miss. Core makes no embedding
request for a known, denied, ambiguous or unresolved identifier.

Hosted search uses a request snapshot. Core admits new names only from
completed server-side results, checks grants, definition identity and
catalog revision again, and removes hosted search records from replay.
The model receives no permission to call arbitrary deferred functions.
Malformed results fail the request.

## Configuring aliases

A server may configure discovery aliases with raw local tool names as targets:

```json
{
  "name": "tasks",
  "url": "http://localhost:5280/api/apps/tasks/mcp",
  "tool_aliases": {"occurrence_reader": "get"}
}
```

Aliases return the canonical `tasks_get` schema and dispatch identity. They do not create additional executable names or grant permissions. Conflicting aliases and conflicting registered MCP identities are rejected. Reconnects remove obsolete aliases.

## Execution requirements and retention

Tracked inbox events may supply an explicit first action:

```json
{
  "type": "task.ready",
  "required_first_action": {
    "tool": "tasks_get",
    "task_id": "the-occurrence-id"
  }
}
```

Core stores that requirement with the durable execution, outside the model's conversation history. Authorized required tools remain in the model surface across discovery eviction, compaction, context refresh, and restart while the execution is active. The requirement never grants access to a tool that the receiving worker lacks.

Until a matching first action succeeds and its success is persisted, dependent MCP operations are rejected. A missing prerequisite produces an explicit capability failure. Control and reporting tools remain available so the model can explain the blocker. Multiple execution prerequisites can be read in either order.

New search results are also retained through the promised next model request, including retries in the same iteration. Worker permissions are reapplied when merging retained schemas. Tools actually used refresh their LRU age; ties evict deterministically.

Three equal MCP failures for the same operation and stable target block further dispatch of that operation. Changing `_reason` or other explanatory prose cannot bypass a target-based failure guard. A successful operation on that target or a fresh external instruction clears it. This prevents repeated failed RPCs; it is not a guarantee about all future model choices.

## Diagnostics

For native requests, compare `llm.start` and `llm.done` with the thread's
`tool.manifest` and subsequent `tool.discovery` events.

| Field | Meaning |
| --- | --- |
| `tool_mode` | `eager` or `discovery` for the scoped catalog |
| `catalog_tool_count` | Authorized indexed MCP tools plus visible non-MCP native tools |
| `native_tool_count` | Native schemas Core handed to the provider |
| `deferred_mcp_count` | Scoped MCP tools outside the baseline for this mode, including automatic tools in discovery mode |
| `directory_tool_count` | Tools represented by directory entries or grouped counts |
| `directory_format` | `none`, `summaries`, `names`, `mixed` or `servers` |
| `directory_budget_bytes` | Shared byte limit including the optional server overview |
| `directory_named_count` | Individually listed searchable tools |
| `hosted_deferred_count` | Deferred definitions submitted separately on the opt-in Codex path, recorded at `llm.start` |
| `directory_chars` | Unicode code points in the directory including its heading and guidance, excluding the optional server overview |

Example — a conversation with 83 authorized tools and 21 native schemas
can have 62 directory entries. After activating one tool, the native count
can rise to 22 while the directory still covers 62. Check the manifest
for the exact schemas available on each request. The process-wide
`tool.catalog` alone cannot establish what an individual worker saw.

- `tool.catalog`: mounted identities, full descriptions, model schema parameters, loading policy, and aliases, once per catalog revision.
- `tool.discovery`: query, ordered hits, match mode, descriptive scores, activated names, and optional unresolved names, ambiguous names and suggestions.
- `tool.manifest`: exact model-visible names and schema/identity hashes for each request.
- `llm.start.tool_manifest_hash`: joins the model request to its manifest.
- `tool.arguments`: existing raw provider, parsed, and typed argument stages, joined by tool call ID.
- `tool.dispatch`: the immutable MCP server/local name actually resolved, model manifest hash, and typed arguments.
- `tool.blocked`: prerequisite and repeated-failure rejections.

The request schema list and registry definitions are captured atomically. A connection, identity, or schema replacement between the model request and admission returns `capability_changed` rather than silently retargeting the call. Admitted calls hold the resolved immutable definition.

## Tests

```sh
# Local regressions, including production catalog exact-name coverage.
go test -short ./...
go test -race -short ./...

# Real Codex, using existing saved authentication and only local mock MCPs.
RUN_CODEX_DISCOVERY=1 go test -run '^TestDiscoveryCodexProductionCatalog$' -v -count=1 -timeout 15m .

# Lookup overhead, excluding network/model inference.
go test -run '^$' -bench BenchmarkDiscoveryProductionCatalog -benchmem .
```

Live cases cover exact lookup, Lily's verbose query, configured aliases, scoped workers, missing readers, incoming prerequisites, missing prerequisites, and descriptive discovery of an opaque reader. Each successful case must read a unique receipt through the MCP HTTP boundary and report that receipt. Tests inspect raw model function names and resolved dispatch telemetry, and reject any task mutation.

`testdata/patreon_tool_catalog.json` contains 142 descriptions recovered from production startup logs. Those logs truncated long descriptions at 2000 bytes; the fixture is not a complete historical request/schema snapshot. The live MCPs use representative local argument schemas. A separate regression verifies discovery can find a unique term beyond 40 KB in a full description.

## Tickets / Kimi K3 regression

`tool_discovery_tickets_test.go` uses the original terse incident descriptions,
including an update tool whose assignment capability appears only in its schema.
It covers the reported queries, preload, alias collisions/reconnects, suggestion
labeling, capability filtering, and nested/bounded schema indexing.

```sh
# Paid Kimi K3 inference; OPENCODE_GO_API_KEY comes from env or the local .env.
# Tickets operations run only against a local HTTP fixture.
RUN_LLM_INTEGRATION_TESTS=1 go test -run '^(TestDiscoveryKimiK3Tickets|TestIntegration_OpenCodeGo_KimiK3SessionToolRoundTrip)$' -v -count=1 -timeout 8m .
```

The Kimi scenarios force discovery to avoid masking failures with preload. Both
short-name and descriptive/schema queries must use exactly one search, then read
and assign the ticket through the canonical Core-to-MCP mapping and report the
unique receipt returned by the assignment. Any extra business operation fails.
These are controlled regressions, not an estimate of production latency savings.

Validation on September 15, 2026: both real Kimi K3 cases passed with one
`search_tools` call and exactly `tickets_get` then `tickets_update` at the MCP
boundary. Short-name case: 11.342 s; descriptive/schema case: 27.815 s (whole
fixture workflow, not search execution time). The existing Kimi K3 native
session/tool-result continuation test also passed in 3.713 s. The 142-tool
catalog benchmark measured approximately 0.18 microseconds per exact lookup
and 82 microseconds per descriptive query on the local Apple M1 Pro.

The historical `automatic_context` scenario used the [earlier automatic selector](automatic-tool-loading.md). Current requests use the scoped policy above.

## Weak matches and send tools

Descriptive (BM25) hits that cover less than half of the query's distinct
terms are marked `weak_match`. When every result of a `search_tools` call is
weak and none is an exact name, the result sets `no_clear_match` and its note
tells the model that none of the results is known to do what was asked, and to
continue with the tools it has or report the missing capability rather than
rewording the same search. A lexical miss still does not claim the capability
is unavailable, and recommends a single refined search.

A query that reads or lists something (words such as get, list, find, latest)
and asks for no change (send, reply, create, update, delete and similar) is
searched with read preference, and tools whose names say they send a message
(send, reply, forward, notify, publish, broadcast, invite, sms) score half. This
keeps tools such as `crm_contacts_reply` from topping a search for the latest
inbound messages. A read-only annotation always exempts a tool.

The read-preference bonus now applies only to tools that match at least one
query term. Before, every read tool scored for any query, so a query that
matched nothing still returned the first read tools alphabetically, and
automatic loading could fill its budget with them.

## Comparison with other discovery systems

The production example illustrates two separate decisions. The schema budget
determines which automatic tools fit. The presence of deferred capabilities
determines whether the model needs a directory. Using the first decision for
both hid 62 tools in the 83-tool conversation fixture.

| System | How the model learns about deferred tools | How the model uses them |
| --- | --- | --- |
| Go Core | A scoped system-prompt directory covers deferred policies in either mode. The shared cap is 16,000 bytes. | `search_tools` activates authorized native schemas for the following request. |
| [Hermes Tool Search](https://hermesagent.com/docs/user-guide/features/tool-search) | When enabled, even one deferred tool triggers a listing in the search tool description. The default listing budget is 4,000 tokens. Large servers can collapse independently. | The model searches, inspects schemas and invokes tools through `tool_search`, `tool_describe` and `tool_call`. |
| [OpenClaw Tool Search](https://docs.openclaw.ai/tools/tool-search) | The embedded harness filters by policy, sanitizes server metadata and limits its MCP directory to 4,096 bytes. It summarizes the largest servers first. | The model can use a catalog ID with `tool_describe` and `dispatch_action`. |
| [Claude tool search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool) | The client submits definitions marked `defer_loading` and keeps search visible. | In server-side search, the API expands returned tool references inside the model conversation. |

The [live discovery evaluation](tool-discovery-eval.md) compares directory
formats with the same model routes, Core search engine and synthetic tools.
It also covers full-loop HTTP dispatch and optional hosted search.
