# Apteva Core

The continuous thinking engine. Runs autonomous AI agents that observe, reason, act, and evolve — around the clock.

Core is a standalone Go binary. It can run headless, with its own TUI, or managed by [apteva-server](https://github.com/apteva/server).

## Architecture

```
┌─────────────────────────────────────────────┐
│  Main Thread (coordinator)                  │
│  Observes events, spawns/kills threads      │
└──────────┬──────────────────────────────────┘
           │
     ┌─────┴─────┐
     │  EventBus  │ ← never blocks, pub/sub
     └─────┬─────┘
           │
    ┌──────┼──────┐
    ▼      ▼      ▼
 Thread  Thread  Thread   ← permanent or temporary workers
    │      │      │
    ▼      ▼      ▼
  MCP    MCP    MCP       ← external tools (stdio or HTTP)
```

## Quick Start

```bash
# Set your API key
echo "FIREWORKS_API_KEY=your-key" > .env

# Build and run with TUI
go build -o apteva-core ./cmd/apteva-core && ./apteva-core

# Or run headless (API only)
./apteva-core --headless
```

Or use the [apteva CLI](https://github.com/apteva/apteva) which manages everything:

```bash
cd ../apteva && ./apteva   # spawns server + core + TUI
```

## API

Default port: `3210` (set with `API_PORT` env var)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/status` | GET | Uptime, iteration, rate, model, threads, memory |
| `/threads` | GET | List all threads with state |
| `/threads/{id}` | DELETE | Kill a thread |
| `/events` | GET | SSE stream of telemetry events |
| `/event` | POST | Inject a message to a thread |
| `/config` | GET/PUT | Read/update config (directive, MCP servers, providers) |
| `/pause` | POST | Toggle pause/resume for main and every thread below it. A message to main resumes all of them; a tool result does not |

`/status` also reports `mcp_unavailable`, the configured MCP servers that are
down with their last error and next background retry (5 seconds after the first
failure, then at growing intervals up to 5 minutes), and `tool_archive`, the
size and limit of the tool-result archive.

`PUT /config` connects the MCP servers it names before it changes anything, for
at most a minute, while the agent goes on. Nothing is applied when a server the
change needs stays down (500 with `failed_mcp_servers`), when the caller
disconnects first, or when the servers changed meanwhile (409).

## Core Tools

Always available to all threads:

| Tool | Description |
|------|-------------|
| `pace` | Set thinking speed and model size |
| `send` | Send message to another thread |
| `done` | Terminate this thread |
| `evolve` | Rewrite own directive |
| `remember` | Store to persistent memory |

Coordinator-only:

| Tool | Description |
|------|-------------|
| `spawn` | Create new thread with directive and tools |
| `kill` | Stop a thread |
| `update` | Change a thread's directive/tools |
| `connect` | Attach an MCP server at runtime |
| `disconnect` | Detach an MCP server |

Discoverable (RAG-retrieved when relevant):

| Tool | Description |
|------|-------------|
| `web` | Fetch a URL |
| `exec` | Run a shell command |

All tools support `_reason` — an optional observability field for explaining why the tool is being called.

## Behavior Instructions

Core has no built-in behavior modes. Put instructions about when to act, ask for
approval, or wait in the agent directive, and include the relevant instructions
in worker directives when spawning them. Update the main directive through
`PUT /config {"directive": "..."}`. Worker directives are configured separately.

Legacy top-level `mode` fields are ignored on config load and API updates and
are omitted from core config/status responses and subsequent config saves.
Execution pause/step controls and tool access restrictions are unchanged.

## Session Persistence

Conversation history persists across restarts:

- JSONL files per thread: `history/main.jsonl`, `history/<thread>.jsonl`
- Last 50 messages loaded on startup
- Auto-compaction at 500 messages (keeps 100 recent + summaries). Only messages the summary covers are removed; a long history is summarized over several passes, and failed attempts back off from one minute to one hour
- After a restart, a thread whose last input or tool result was not answered continues at once. A tool call that was running gets a result saying it was interrupted and may or may not have taken effect
- After a model outage, a thread tries again by itself after 1, 2, 4… up to 30 minutes, and at once on an event or a configuration change. After an answer the provider refused or could not finish, which is billed, the wait starts at 30 minutes and grows to a day
- Thread history deleted on `[[done]]` or `[[kill]]`

## Providers

| Provider | Env Var | Native Tool Calling |
|----------|---------|-------------------|
| Fireworks (Kimi K2.5) | `FIREWORKS_API_KEY` | Yes |
| Anthropic (Claude) | `ANTHROPIC_API_KEY` | Yes |
| OpenAI (GPT-4) | `OPENAI_API_KEY` | Yes |
| Google (Gemini) | `GOOGLE_API_KEY` | Yes |

## Configuration

```json
{
  "directive": "Your mission here",
  "provider": {
    "name": "fireworks",
    "models": { "large": "accounts/fireworks/models/kimi-k2p5", "small": "accounts/fireworks/models/kimi-k2p5" }
  },
  "mcp_servers": [
    { "name": "myservice", "command": "./my-server", "main_access": true }
  ]
}
```

## Testing

```bash
go test ./... -short              # unit tests
go test -v -run TestScenario      # full agent scenarios
```

## License

MIT — see [LICENSE](LICENSE)
