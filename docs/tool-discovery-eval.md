# Go Core discovery evaluation

December 15, 2026 · Local macOS arm64 · [Runtime behavior and settings](tool-discovery.md)

## What changed

The baseline is Go Core `7c4fa4e`, which already fixed the missing directory
in direct mode. The comparison measures improvements beyond that fix.
In the baseline, a model could ask for a strictly read-only search and miss
an authorized reader without a read classification. The new guidance
distinguishes ordinary lookups from strict filtering. The revised directory
also shows parameter hints and can retain detailed rows for smaller servers
when another server contains hundreds of tools.

## Controlled comparison

Passes out of 11 tasks per route, one round each. The two middle columns
replace only the directory rows in the revised Core harness.

| Live route | Core baseline | Hermes rows | OpenClaw rows | Core revised |
| --- | ---: | ---: | ---: | ---: |
| OpenCode Go · `kimi-k3.1-pro` | 7 | 11 | 10 | 11 |
| Codex · `gpt-6.2-sol` | 8 | 11 | 11 | 11 |
| Claude subscription · `sonnet` | 9 | 9 | 9 | 11 |
| **Total** | **24/33** | **31/33** | **30/33** | **33/33** |

The subscription gateway selected the concrete Sonnet version. Each trial
used a fresh worker and conversation. Provider calls were live and the
tools were synthetic. The prompts did not name the intended tool or tell
the model to search. Success required a single correct business operation,
the expected arguments and a fresh receipt in the answer. A wrong or
duplicate operation failed even if the answer later contained the receipt.

The harness exercises Core's prompt, scoped schema selection, search and
provider adapters. It simulates application results in memory and caps each
trial at six model requests. The working catalog has 83 authorized tools,
21 directly available and 62 deferred. The two large cases replace 55
warehouse entries with 950, bringing the authorized total to 978. The
visible case moves one tool to automatic mode. The follow-up case seeds
an earlier activation before the request. It tests retained visibility
without simulating a previous exchange.

Cases cover storage quota, publication, customer balances, a label change,
French and Spanish requests, direct and retained schemas, arithmetic,
a restricted payroll server and an absent travel integration. The last two
require an unavailable answer. The arithmetic case requires exactly 437.
No public content was created and no real customer data was used.

### First-round cost and elapsed time

| Variant | Local search calls | Model requests | Reported prompt tokens | Median task seconds, Kimi / Codex / Claude |
| --- | ---: | ---: | ---: | --- |
| Core baseline | 32 | 91 | 807,483 | 12.49 / 6.16 / 4.76 |
| Hermes rows | 24 | 83 | 736,922 | 11.22 / 6.40 / 4.82 |
| OpenClaw rows | 28 | 88 | 726,630 | 11.27 / 6.26 / 6.47 |
| Core revised | 25 | 82 | 745,013 | 9.66 / 6.03 / 4.65 |

Prompt totals include each continuation as reported by its provider.
Caching, routing and provider accounting differ. These counts do not
measure charges. Latencies include inference and network time. The
small, synthetic sample, repeated prompts and uncontrolled provider load
prevent a statistically reliable framework or latency ranking.

### What the controls isolate

The [Hermes catalog](https://github.com/NousResearch/hermes-agent/blob/48e11bbb61befc7fc5bdba5a11c6aaa40d6d15b9/tools/tool_search_catalog.py)
uses the upstream listing function with a stub mapping names to synthetic
MCP servers. The [OpenClaw directory](https://github.com/openclaw/openclaw/blob/4b93328f05b29c60c252f9fefd983f09086c6b6e/src/agents/tool-search-directory.ts)
uses the upstream formatting functions and [schema hints](https://github.com/openclaw/openclaw/blob/4b93328f05b29c60c252f9fefd983f09086c6b6e/src/agents/tool-schema-hints.ts)
with local record and ASCII slicing helpers. The adapter strips bridge
headings and prefixes, retaining each renderer's own compression choices.
All controls use Core's directory instructions, search implementation,
schema loading, prompts and scoring. Neither upstream agent loop ran.
The baseline also differs in search guidance and ranking, so its improvement
cannot be attributed solely to the directory layout.

## Repeatability

The [per-trial CSV](tool-discovery-trials.csv) contains 242 scored matrix
trials. It includes the three comparison groups, four rounds of revised
Core and one Codex hosted round. The fourth Core round followed the
visible-function recovery fix and ranking allocation changes. It repeated
the same 33 tasks. Provider diagnostics and the HTTP tests are separate.

| Standard Core, four rounds | Passes | Median task time | p95 task time | Local searches |
| --- | ---: | ---: | ---: | ---: |
| Kimi | 44/44 | 10.64 s | 13.96 s | 37 |
| Codex | 44/44 | 6.35 s | 8.88 s | 36 |
| Claude subscription | 44/44 | 4.90 s | 6.17 s | 28 |

All 72 deferred requests invoked discovery. None of the 36 direct, retained
or arithmetic requests searched. The remaining 24 controls covered absent
or restricted capabilities. The p95 is the nearest-rank observation among
44 tasks. CSV `Chars` measures the directory before any hosted instruction
substitution. `Actions` records tool names and hosted loads, without
credentials, provider response text or arguments.

## Local Go overhead

Median of five alternating runs of baseline and revised binaries with
Go 1.26.11, Apple M1 Pro, `GOMAXPROCS=1` and one second per benchmark.
The machine also ran tests, so timings are indicative. Bytes per operation
measure allocations, independent of provider latency.

| Lookup | Baseline | Revised | Baseline bytes/op | Revised bytes/op |
| --- | ---: | ---: | ---: | ---: |
| Exact name, 142 tools | 0.257 µs | 0.295 µs | 208 | 224 |
| Descriptive, 142 tools | 162.30 µs | 63.33 µs | 128,576 | 7,024 |
| Crowded compound query | 69.26 µs | 77.75 µs | 33,608 | 33,920 |

The descriptive path computes each term weight once and copies only the
winning entries. Allocations fell by 94.5% in bytes. Exact lookups and
compound queries took slightly longer in these samples.

```sh
GOMAXPROCS=1 go test -short -run '^$' -bench '^BenchmarkDiscovery(ProductionCatalog|EngineCrowdedCompoundQuery)$' -benchmem -count=5 .
```

## Full-loop verification

A separate test starts a real Core worker with an HTTP JSON-RPC fixture.
The task asks for a receipt and specifies where to report it. It gives no
search instructions. The test verifies the exact server, local tool name,
task ID, number of calls and receipt. The missing-reader case keeps three
mutation tools visible in the directory and requires zero MCP calls.

The first run passed 8/9. Kimi found the opaque reader and sent the
correct receipt to its parent, but missed the requested report function.
It searched for that visible Core function and received an MCP catalog
miss. Core now recognizes exact visible Core functions outside the index.
A deterministic regression covers this case and subsequent revocation.
All nine trials passed on a fresh run, with six correct reads and zero
mutations. The second successful Kimi opaque trial used one search, so
the live rerun alone cannot establish that the new recovery hint caused it.

## Optional features

Codex hosted search passed 11/11 using the same matrix. Four cases loaded
the target from hosted search. The two large catalogs used local discovery.
Local search calls dropped from nine to four and median elapsed time was
5.86 s versus 6.03 s. Reported prompt tokens rose from 180,198 to 189,959
(+5.4%). After tightening response validation, a separate check repeated
the four hosted lookups. All four passed with the expected hosted target
and zero local searches. The portable path remains the default.

A separate live Ollama `all-minilm` check matched “how hot is it outside”
to a current outdoor temperature tool with no lexical overlap. The local
mock verifies that the ungranted reader stays out of the embedding batch.
The usage bonus has deterministic tests for ranking, capping, exact matches
and revision changes. These features were disabled in the main comparison.

## Reproduction

The live tests use subscription allowances or API credits. Supply
`OPENCODE_GO_API_KEY` for Kimi, saved local Codex credentials for Sol, or
`CHAT_IMAGE_LIVE_CORE_KEY` and `CHAT_IMAGE_LIVE_SERVER_URL` for the
Claude subscription gateway. Credentials stay out of test fixtures.

```sh
go test -short ./...
go test -race -short ./...
go vet ./...

for route in kimi codex claude-subscription
do
  DISCOVERY_LIVE=$route DISCOVERY_ROUNDS=3 go test -count=1 -v -timeout=40m -run '^TestLiveDiscoveryMatrix$' .
  DISCOVERY_LIVE=$route DISCOVERY_LIVE_WIRE=1 go test -count=1 -v -timeout=8m -run '^TestLiveDiscoveryWire$' .
done

APTEVA_CODEX_TOOL_SEARCH=hosted DISCOVERY_LIVE=codex go test -count=1 -v -timeout=25m -run '^TestLiveDiscoveryMatrix$' .
DISCOVERY_LIVE_EMBED=1 APTEVA_DISCOVERY_EMBED_MODEL=all-minilm go test -count=1 -v -run '^TestLiveDiscoveryEmbedding$' .
```

For the directory controls, install Bun and Python's `snowballstemmer==3.2.1`.
Set `HERMES` and `CLAW` to local checkouts of the revisions linked above.
The [adapter](../scripts/discovery-peer-rows.py) checks the source hashes.
The generated files contain only synthetic catalog rows.

```sh
dir=$(mktemp -d)
DISCOVERY_EXPORT=$dir go test -count=1 -run '^TestExportDiscoveryCatalogs$' .
python3 scripts/discovery-peer-rows.py "$dir" "$dir" \
  "$HERMES/tools/tool_search_catalog.py" \
  "$CLAW/src/agents/tool-search-directory.ts" "$CLAW/src/agents/tool-schema-hints.ts"
for renderer in hermes openclaw
do
  for route in kimi codex claude-subscription
  do
    DISCOVERY_ROWS="$dir/$renderer" DISCOVERY_LIVE=$route go test -count=1 -v -timeout=25m -run '^TestLiveDiscoveryMatrix$' .
  done
done
```
