package core

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strconv"
	"strings"
)

// Core decides which tools a thread may use. It does not guess which ones
// the thread needs. There are two modes, chosen by the size of the thread's
// own catalog:
//
//   - direct: the schemas of every tool the thread may use fit the budget,
//     so all of them are sent and the model calls them.
//   - search: the catalog is larger. The model sees a directory of tool
//     names in its prompt and loads what it needs with search_tools. A tool
//     it has loaded or called stays loaded.
//
// The budget is in schema tokens, not tools: seventy small tools cost less
// than ten large ones, and a count cannot tell them apart.
const defaultDirectToolTokens = 30000

// directToolTokenBudget is the largest catalog, in approximate schema
// tokens, that is sent whole. Override with APTEVA_DIRECT_TOOL_TOKENS.
func directToolTokenBudget() int {
	if raw := strings.TrimSpace(os.Getenv("APTEVA_DIRECT_TOOL_TOKENS")); raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			return n
		}
	}
	return defaultDirectToolTokens
}

// activeToolsCap bounds the set of loaded tools in search mode. The set
// grows as the model loads tools, then settles, which keeps the tool list
// (part of the cached prompt prefix) stable. evictActiveToolsLRU trims it
// to about 70% when the cap is hit.
const activeToolsCap = 40

// toolSearchMode resolves APTEVA_TOOL_SEARCH: "auto" (default) | "on"
// | "off". "on" forces search mode and "off" forces direct mode; "auto"
// decides by the size of the thread's catalog. An app's explicit
// always/deferred policy for a tool still wins over this.
func toolSearchMode() string {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("APTEVA_TOOL_SEARCH"))) {
	case "on":
		return "on"
	case "off":
		return "off"
	default:
		return "auto"
	}
}

// isEagerMode reports direct mode for a catalog of the given size in
// approximate schema tokens.
func isEagerMode(schemaTokens int) bool {
	switch toolSearchMode() {
	case "off":
		return true
	case "on":
		return false
	default:
		return schemaTokens <= directToolTokenBudget()
	}
}

// useEagerTools reports whether this thread is in direct mode. It is
// resolved from the tools the thread itself may use, so a worker scoped to a
// few tools gets them directly however large the agent's whole catalog is.
// Resolved per turn: an app install or a grant change moves the thread
// between modes without a restart.
func (t *Thinker) useEagerTools() bool {
	if t == nil || t.toolIndex == nil {
		return isEagerMode(0)
	}
	return isEagerMode(t.toolIndex.SchemaTokens(t.catalogScope()))
}

// catalogScope filters by authorization. Explicitly deferred tools are still
// searchable and listed, but SchemaTokens excludes them from the budget.
func (t *Thinker) catalogScope() func(IndexEntry) bool {
	allowNoSpawn := t.threadID == "main" || t.allowNoSpawn
	authorized := t.discoveryAuthorizedPredicate()
	return func(entry IndexEntry) bool {
		return (allowNoSpawn || !entry.NoSpawn) && (authorized == nil || authorized(entry))
	}
}

// search_tools is the meta-tool every thread has in its scaffolding.
// It searches the process-wide ToolIndex for MCP tools matching the
// query, activates the top k matches for this thread (their full
// schemas appear in the next provider call's tool list), and returns
// a compact JSON summary the LLM can read.
//
// Activation is sticky for the rest of the thread's life (subject to
// context-window compaction): once the LLM has called a tool we keep
// its schema visible so a follow-up call has no search overhead. Core
// never loads a tool because some text seemed to mention it: the model
// asks, or the agent's configuration pins the tool.

// registerSearchTool adds search_tools to a registry as a Core tool
// so it appears in every thread's tool list regardless of allowlist.
// Called from registerDefaults so main and every sub-thread share
// the same wired-in meta-tool.
func registerSearchTool(r *ToolRegistry) {
	r.Register(&ToolDef{
		Name: "search_tools",
		Description: "Search the authorized MCP catalog by capability and load matching tool schemas. Use one structured query per capability; prefer the exact directory name. Use prefer_read for a lookup. Reserve read_only for strict filtering because it excludes unclassified tools. Never perform a write for a read request. " +
			"Compound legacy queries are split by named server so one large integration cannot crowd out another. Returns bounded matches " +
			"with name + summary; their full schemas become available for you to call on the " +
			"next turn. It cannot expand tools= exact grants or reach ungranted servers. Use search_tools only in a discovery-only turn: you may call multiple " +
			"search_tools in parallel, but do not call any other tool until you have received " +
			"the search results on the next turn.",
		Syntax: `[[search_tools queries='[{"query":"list repository files","servers":["code"],"access":"read_only","limit":5},{"query":"top traffic","servers":["analytics"],"access":"read_only","limit":5}]']]`,
		Rules:  `Provide query or queries (at most 16). access is any, prefer_read, or read_only. k defaults to 5 and total loading caps at 20. Search never widens this thread's spawn capabilities. A lexical miss is not proof that a capability is unavailable. Schemas appear on the next thinking turn — call only search_tools during discovery, then wait for that turn before calling any execution, reporting, messaging, pacing, or completion tool.`,
		Core:   true,
		InputSchema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"query": map[string]any{
					"type":        "string",
					"description": "An exact tool name (preferred when known), registered alias, or capability description. Unambiguous local names resolve to canonical tools. Unresolved names are reported separately from descriptive suggestions; suggestions are not equivalent replacements.",
				},
				"queries": map[string]any{
					"type":        "array",
					"description": "Independent capability searches. Each item may be a string or an object with query, servers, access, and limit.",
					"maxItems":    16,
					"items": map[string]any{"oneOf": []any{
						map[string]any{"type": "string"},
						map[string]any{"type": "object", "properties": map[string]any{
							"query":   map[string]any{"type": "string"},
							"servers": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"access":  map[string]any{"type": "string", "enum": []string{"any", "prefer_read", "read_only"}},
							"limit":   map[string]any{"type": "integer", "minimum": 1, "maximum": 20},
						}, "required": []string{"query"}},
					}},
				},
				"server_names": map[string]any{"type": "array", "items": map[string]any{"type": "string"}, "description": "Optional hard server scope for the scalar query."},
				"access":       map[string]any{"type": "string", "enum": []string{"any", "prefer_read", "read_only"}},
				"k": map[string]any{
					"type":        "integer",
					"description": "Maximum number of tools to load (default 5, max 20).",
				},
				"max_schema_tokens": map[string]any{"type": "integer", "minimum": 1, "maximum": 16000},
			},
			"anyOf": []any{map[string]any{"required": []string{"query"}}, map[string]any{"required": []string{"queries"}}},
		},
		// Handler is intentionally nil — search_tools runs as an inline
		// tool through main/threadToolHandler because it mutates the
		// Thinker's activeTools set, which a registry Handler closure
		// can't reach without smuggling state through globals.
	})
}

// searchToolsResult is the JSON shape returned to the LLM. Compact
// on purpose: each hit's full schema lands in the tool list next
// turn, so the LLM doesn't need a paragraph of description here —
// just enough to confirm it found what it was looking for.
type searchToolsResult struct {
	AlreadyVisible   []string                `json:"already_visible,omitempty"`
	Recovery         string                  `json:"recovery,omitempty"`
	Unresolved       []string                `json:"unresolved_names,omitempty"`
	Ambiguous        map[string][]string     `json:"ambiguous_names,omitempty"`
	Suggestions      []searchToolHit         `json:"suggestions,omitempty"`
	Error            string                  `json:"error,omitempty"`
	Query            string                  `json:"query"`
	Hits             []searchToolHit         `json:"hits"`
	Loaded           []string                `json:"loaded"` // names whose schemas are now in context
	Note             string                  `json:"note,omitempty"`
	CatalogRevision  uint64                  `json:"catalog_revision,omitempty"`
	AvailableServers []string                `json:"available_servers,omitempty"`
	Results          []DiscoveryIntentResult `json:"results,omitempty"`
	SchemaTokens     int                     `json:"schema_tokens_est,omitempty"`
	SkippedBudget    int                     `json:"skipped_budget,omitempty"`
	// NoClearMatch: results exist, but none is an exact name and each covers
	// under half of the query's words.
	NoClearMatch bool `json:"no_clear_match,omitempty"`
}

type searchToolHit struct {
	Match     string  `json:"match,omitempty"`
	Score     float64 `json:"score,omitempty"`
	Name      string  `json:"name"`
	Server    string  `json:"server"`
	Summary   string  `json:"summary"`
	WeakMatch bool    `json:"weak_match,omitempty"`
}

// readIntentWords and changeIntentWords classify a search query. A query that
// reads or lists and asks for no change prefers read tools and ranks tools
// that send messages lower.
var (
	readIntentWords   = wordSet("list", "get", "read", "find", "search", "show", "fetch", "lookup", "look", "view", "latest", "recent", "retrieve", "check", "count", "inspect", "which", "what", "status", "history")
	changeIntentWords = wordSet("send", "reply", "forward", "notify", "publish", "broadcast", "invite", "create", "add", "update", "set", "edit", "delete", "remove", "write", "assign", "move", "post", "sms")
)

func readIntentQuery(query string) bool {
	read := false
	for _, word := range strings.FieldsFunc(strings.ToLower(query), func(r rune) bool {
		return !((r >= 'a' && r <= 'z') || (r >= '0' && r <= '9'))
	}) {
		if changeIntentWords[word] {
			return false
		}
		read = read || readIntentWords[word]
	}
	return read
}

// toolAuthorized is the common hard capability predicate for model schema
// exposure, discovery/preloading, and execution. Main has the complete
// attached surface. Workers get Core/exact tools from toolAllowlist plus MCP
// tools belonging to servers explicitly granted through mcp=.
func (t *Thinker) toolAuthorized(name string) bool {
	if t != nil && isolatedConversation(t.threadID) && name != "pace" && name != "search_tools" {
		if t.registry == nil {
			return false
		}
		def := t.registry.Get(name)
		if def == nil || !def.MCP {
			return false
		}
	}
	if t == nil {
		return false
	}
	return t.toolAuthorizedFor(name, t.toolAllowlist, t.toolMCPScopes)
}

func (t *Thinker) searchAuthorizedTools(query string, k int, allowNoSpawn bool) []IndexEntry {
	return t.searchAuthorizedToolsDetailed(query, k, allowNoSpawn).Hits
}

func (t *Thinker) searchAuthorizedToolsDetailed(query string, k int, allowNoSpawn bool) indexSearchResult {
	if t == nil || t.toolIndex == nil || k <= 0 {
		return indexSearchResult{}
	}
	return t.toolIndex.searchDetailed(query, k, allowNoSpawn, t.discoveryAuthorizedPredicate())
}

func (t *Thinker) authorizedActiveTools(active map[string]bool) map[string]bool {
	if t == nil || t.toolAllowlist == nil {
		return active
	}
	filtered := make(map[string]bool, len(active))
	for name, enabled := range active {
		if enabled && t.toolAuthorized(name) {
			filtered[name] = true
		}
	}
	return filtered
}

func (t *Thinker) authorizedToolAllowlist(allowlist map[string]bool) map[string]bool {
	if t == nil || allowlist == nil {
		return allowlist
	}
	filtered := make(map[string]bool, len(allowlist))
	for name, enabled := range allowlist {
		if enabled && t.toolAuthorized(name) {
			filtered[name] = true
		}
	}
	return filtered
}

// touchActiveTool marks a tool active and refreshes its recency to
// the current iteration. Every path that surfaces a tool — spawn-time
// continuity, search_tools, a tool call — goes through here so
// evictActiveToolsLRU has a consistent recency key. Lazily inits both
// maps so bare test thinkers don't need to.
func (t *Thinker) touchActiveTool(name string) {
	if !t.toolAuthorized(name) {
		return
	}
	if t.activeTools == nil {
		t.activeTools = map[string]bool{}
	}
	if t.activeToolAge == nil {
		t.activeToolAge = map[string]int{}
	}
	t.activeTools[name] = true
	t.activeToolAge[name] = t.iteration
}

func countActiveMCPTools(active map[string]bool) int {
	n := 0
	for _, ok := range active {
		if ok {
			n++
		}
	}
	return n
}

// recordPresentedTools snapshots the exact provider-visible tool names for
// the current model request (or realtime session configuration). Dispatch
// consults this snapshot rather than trying to reconstruct visibility from a
// different subset of tool state.
func (t *Thinker) recordPresentedTools(tools []NativeTool, snapshots ...map[string]*ToolDef) {
	if t == nil {
		return
	}
	presented := make(map[string]bool, len(tools))
	identities := make(map[string]ToolIdentity, len(tools))
	manifest := make([]ToolIdentity, 0, len(tools))
	definitions := map[string]*ToolDef{}
	for _, tool := range tools {
		presented[tool.Name] = true
		identity := ToolIdentity{Name: tool.Name}
		var def *ToolDef
		if len(snapshots) > 0 {
			def = snapshots[0][tool.Name]
		} else if t.registry != nil {
			def = t.registry.Get(tool.Name)
		}
		if def != nil {
			identity = toolIdentity(def)
			definitions[tool.Name] = def
		}
		identities[tool.Name] = identity
		manifest = append(manifest, identity)
	}
	t.presentedToolsMu.Lock()
	t.presentedTools = presented
	t.presentedIdentities = identities
	t.presentedDefinitions = definitions
	digest := manifestDigest(manifest)
	t.toolManifestHash = digest
	t.presentedToolsMu.Unlock()
	if t.telemetry != nil && len(tools) > 0 {
		t.telemetry.Emit("tool.manifest", t.threadID, map[string]any{"iteration": t.iteration, "hash": digest, "catalog_hash": t.currentToolCatalogHash(), "tools": manifest})
	}
}

// modelToolCallable applies the thread's effective tool set: durable/static
// spawn grants remain callable, and dynamic tools are callable only when their
// schemas were actually presented for the current request/session.
func (t *Thinker) modelToolCallable(name string, fallback map[string]bool) bool {
	if t == nil {
		return false
	}
	if !t.toolAuthorized(name) {
		return false
	}
	if fallback[name] {
		return true
	}
	t.presentedToolsMu.RLock()
	allowed := t.presentedTools[name]
	t.presentedToolsMu.RUnlock()
	return allowed
}

// prepareNativeTools resolves the provider-neutral MCP loading policy into
// the exact schema list for one model request. Always-loaded tools are merged
// transiently, never inserted into activeTools, so search activation remains
// LRU-bounded while pinned schemas cannot be evicted.
func (t *Thinker) prepareNativeTools(providerName string) []NativeTool {
	if t == nil || t.registry == nil {
		return nil
	}
	t.recordToolCatalog()
	eager := t.useEagerTools()
	var overlay map[string]bool
	if eager {
		t.lastToolMode = "eager"
	} else {
		t.lastToolMode = "discovery"
		overlay = t.pinnedTools()
		t.evictActiveToolsLRU(activeToolsCap)
	}
	t.publishActiveTools()

	// Expiration is per-turn bookkeeping, not part of visibility resolution.
	for name, until := range t.discoveredToolUntil {
		if t.iteration > until {
			delete(t.discoveredToolUntil, name)
		}
	}
	overlay = t.preloadExecutionTools(overlay)
	tools, definitions, active := t.visibleNativeToolSnapshot(t.toolAllowlist, t.toolMCPScopes, overlay)
	if t.work != nil {
		for i := range tools {
			switch tools[i].Name {
			case "done":
				tools[i].Description = "Permanently terminate this execution worker. Ordinary assistant text already returns an assignment result without stopping the worker. This does not end the parent conversation."
			case "pace":
				tools[i].Description = "Schedule a future wake for genuinely ongoing work. Do not use this to return a completed assignment or wait for the next assignment: return factual text and Core waits automatically."
			}
		}
	}
	t.decorateDirectResultTools(tools)
	t.recordPresentedTools(tools, definitions)
	t.lastNativeToolCount = len(tools)
	t.lastActiveMCPCount = countActiveMCPTools(active)
	// The catalog is the authorized MCP inventory plus visible Core tools.
	// An activated MCP schema is already in that inventory, so count it once.
	d := t.directory
	if d == nil {
		d = renderToolDirectory(computeMCPCatalog(t.toolIndex, t.catalogScope()))
	}
	t.lastCatalogToolCount = d.total
	for _, def := range definitions {
		if !def.MCP {
			t.lastCatalogToolCount++
		}
	}
	t.lastAlwaysMCPCount = d.always
	t.lastDeferredMCPCount = d.DirectoryToolCount
	if t.work != nil {
		instructions := ""
		if len(t.messages) > 0 {
			instructions = t.messages[0].Content
		}
		t.work.setSetup(instructions, tools)
	}
	return tools
}

// evictActiveToolsLRU bounds the sticky active-tool set. Sticky loading
// is what makes the tool list cache-friendly (grow then stabilise),
// but an unbounded set on a long, topic-hopping conversation would
// creep toward "everything" and lose the token win. When the set
// exceeds limit, drop the least-recently-surfaced tools down to ~70%
// of limit — batched so the next turn doesn't immediately re-evict
// (each eviction is itself a one-turn cache bust).
func (t *Thinker) evictActiveToolsLRU(limit int) {
	if limit <= 0 || len(t.activeTools) <= limit {
		return
	}
	type aged struct {
		name string
		age  int
	}
	all := make([]aged, 0, len(t.activeTools))
	protected := map[string]bool{}
	t.pendingTools.Range(func(_, value any) bool {
		if name, ok := value.(string); ok {
			protected[name] = true
		}
		return true
	})
	for _, action := range t.requiredActions(t.currentEventExecutions()) {
		if name := t.requiredToolNameFor(action, t.toolAllowlist, t.toolMCPScopes); name != "" {
			protected[name] = true
		}
	}
	for n := range t.activeTools {
		if protected[n] {
			continue
		}
		all = append(all, aged{n, t.activeToolAge[n]})
	}
	sort.Slice(all, func(i, j int) bool {
		if all[i].age == all[j].age {
			return all[i].name < all[j].name
		}
		return all[i].age < all[j].age
	})
	keep := limit * 7 / 10
	drop := len(t.activeTools) - keep
	if drop > len(all) {
		drop = len(all)
	}
	for i := 0; i < drop; i++ {
		delete(t.activeTools, all[i].name)
		delete(t.activeToolAge, all[i].name)
	}
}

func (t *Thinker) visibleCoreTool(name string) bool {
	if t.registry == nil || !t.modelToolCallable(name, nil) {
		return false
	}
	t.presentedToolsMu.RLock()
	def := t.presentedDefinitions[name]
	t.presentedToolsMu.RUnlock()
	return def != nil && !def.MCP && t.registry.Get(name) == def
}

// runSearchTools executes the search and mutates t.activeTools. Used
// by both mainToolHandler and threadToolHandler. allowNoSpawn is
// false for sub-threads (they cannot see no_spawn-flagged servers)
// and true for main.
func runSearchTools(t *Thinker, args map[string]string, allowNoSpawn bool) string {
	query, rawQueries := strings.TrimSpace(args["query"]), strings.TrimSpace(args["queries"])
	if query == "" && rawQueries == "" {
		return `{"error":"query or queries is required"}`
	}
	k := 5
	if raw, ok := args["k"]; ok && raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 {
			if n > 20 {
				n = 20
			}
			k = n
		}
	}
	if t.toolIndex == nil {
		return `{"error":"tool index not initialised — no MCPs attached"}`
	}
	maxSchemaTokens := 16000
	if raw := args["max_schema_tokens"]; raw != "" {
		if n, err := strconv.Atoi(raw); err == nil && n > 0 && n <= 16000 {
			maxSchemaTokens = n
		}
	}
	available := t.authorizedDiscoveryServers(allowNoSpawn)
	defaultAccess := normalizeDiscoveryAccess(DiscoveryAccess(args["access"]))
	defaultServers := parseStringList(args["server_names"])
	var intents []DiscoveryIntent
	maxTools := k
	if rawQueries != "" {
		inputs, err := parseDiscoveryQueries(rawQueries)
		if err != nil {
			return `{"error":"queries must be a JSON array of strings or query objects"}`
		}
		if len(inputs) > 16 {
			return `{"error":"queries exceeds the 16-intent limit"}`
		}
		if args["k"] == "" {
			maxTools = 20
		}
		for _, input := range inputs {
			if strings.TrimSpace(input.Query) == "" {
				continue
			}
			access := input.Access
			if access == "" {
				access = defaultAccess
			}
			servers := input.Servers
			if len(servers) == 0 {
				servers = defaultServers
			}
			limit := input.Limit
			if limit <= 0 || limit > 20 {
				limit = k
			}
			if len(servers) > 0 {
				intents = append(intents, DiscoveryIntent{Query: strings.TrimSpace(input.Query), Servers: sortedSet(stringSetLower(servers)), Access: normalizeDiscoveryAccess(access), Limit: limit, Source: "explicit", Priority: 90})
			} else {
				intents = append(intents, compileDiscoveryIntent(input.Query, nil, access, limit, "explicit", 90, available)...)
			}
		}
	} else {
		if len(defaultServers) > 0 {
			intents = []DiscoveryIntent{{Query: query, Servers: sortedSet(stringSetLower(defaultServers)), Access: defaultAccess, Limit: k, Source: "explicit", Priority: 90}}
		} else {
			intents = compileDiscoveryIntent(query, nil, defaultAccess, k, "explicit", 90, available)
		}
	}
	if len(intents) == 0 {
		return `{"error":"at least one non-empty query is required"}`
	}
	for i := range intents {
		if readIntentQuery(intents[i].Query) {
			intents[i].DemoteSends = true
			if intents[i].Access == DiscoveryAccessAny {
				intents[i].Access = DiscoveryAccessPreferRead
			}
		}
	}
	// Direct Core tools have no entry in the MCP index. A second search
	// for a visible name must not suggest unrelated MCP replacements.
	var direct []string
	pending := intents[:0]
	for _, intent := range intents {
		if len(intent.Servers) == 0 && intent.Access != DiscoveryAccessReadOnly && t.visibleCoreTool(intent.Query) {
			direct = append(direct, intent.Query)
			continue
		}
		pending = append(pending, intent)
	}
	intents = pending
	discovery := t.discoverTools(DiscoveryRequest{Intents: intents, AllowNoSpawn: allowNoSpawn, AllowSuggestions: true, MaxTools: maxTools, MaxSchemaTokens: maxSchemaTokens, Activate: true})
	res := searchToolsResult{Query: query, AlreadyVisible: direct, Loaded: discovery.Loaded, CatalogRevision: discovery.CatalogRevision, AvailableServers: available, Results: discovery.Results, SchemaTokens: discovery.SchemaTokens, SkippedBudget: discovery.SkippedBudget}
	if t.discoveredToolUntil == nil {
		t.discoveredToolUntil = map[string]int{}
	}
	for _, name := range discovery.Loaded {
		t.discoveredToolUntil[name] = t.iteration + 1
	}
	t.publishActiveTools()
	seenHits, seenSuggestions := map[string]bool{}, map[string]bool{}
	coverageUnavailable := false
	filtered := false
	t.presentedToolsMu.RLock()
	for _, name := range res.Loaded {
		if t.presentedTools[name] {
			res.AlreadyVisible = append(res.AlreadyVisible, name)
		}
	}
	t.presentedToolsMu.RUnlock()
	candidates, weak := 0, 0
	for _, group := range discovery.Results {
		res.Unresolved = append(res.Unresolved, group.Unresolved...)
		if len(group.Ambiguous) > 0 {
			if res.Ambiguous == nil {
				res.Ambiguous = map[string][]string{}
			}
			for name, matches := range group.Ambiguous {
				res.Ambiguous[name] = matches
			}
		}
		coverageUnavailable = coverageUnavailable || group.Coverage == "unavailable_in_scope"
		filtered = filtered || group.Coverage == "access_filter"
		for _, candidate := range group.Candidates {
			candidates++
			if candidate.WeakMatch {
				weak++
			}
			hit := searchToolHit{Name: candidate.Name, Server: candidate.Server, Summary: candidate.Summary, Match: candidate.Match, Score: candidate.Score, WeakMatch: candidate.WeakMatch}
			if candidate.Suggestion {
				if !seenSuggestions[candidate.Name] {
					res.Suggestions = append(res.Suggestions, hit)
					seenSuggestions[candidate.Name] = true
				}
			} else if !seenHits[candidate.Name] {
				res.Hits = append(res.Hits, hit)
				seenHits[candidate.Name] = true
			}
		}
	}
	if len(intents) > 0 && len(res.Hits) == 0 && len(res.Suggestions) == 0 {
		if filtered && !coverageUnavailable {
			res.Error = "access_filter: the exact tool is in scope but lacks a read classification. No schema loaded."
			res.Recovery = "Keep strict read-only constraints. If only inspecting metadata, use an exact-name search with prefer_read and verify the schema before any action."
		} else if coverageUnavailable {
			res.Error = "unavailable_in_scope: no matching tool is authorized in the requested server scope; do not substitute another operation."
		} else {
			res.Error = "lexical_miss: no indexed terms matched. This does not prove the capability is unavailable; refine the query once or inspect available_servers. If a refined search also misses, continue with the tools you have or report that the capability is missing instead of searching again."
		}
		if len(available) == 0 {
			res.Note = "no MCP servers visible to this thread"
		} else if strings.HasPrefix(res.Error, "lexical_miss") {
			servers := make([]string, 0, min(len(available), 12))
			for _, name := range available[:cap(servers)] {
				servers = append(servers, directoryServer(name))
			}
			res.Note = "Visible MCP servers include " + strings.Join(servers, ", ") + "."
		}
	}
	if candidates > 0 && weak == candidates {
		res.NoClearMatch = true
		res.Note = strings.TrimSpace(res.Note + " No clear match: each result covers less than half of the query's words, so none is known to do what was asked. If none fits, continue with the tools you have or report that the capability is missing; rewording the same search rarely finds another tool.")
	}
	if len(res.Suggestions) > 0 && res.Suggestions[0].Match == "semantic_suggestion" {
		res.Note = "These are approximate semantic suggestions. Check the actual schemas and requested action before use."
	}
	if len(res.Unresolved) > 0 || len(res.Ambiguous) > 0 {
		res.Note = strings.TrimSpace(res.Note + " Requested names were unresolved or ambiguous. Descriptive suggestions, if present, have schemas loaded for inspection but are not exact matches or equivalent replacements. Confirm their documented operation before use; do not infer that a capability is unsupported from a failed name lookup.")
	}
	switch {
	case coverageUnavailable && len(res.Loaded) == 0:
		res.Recovery = "Respect the current scope. Do not retry denied operations or substitute another tool."
	case res.SkippedBudget > 0:
		res.Recovery = "Some schemas did not fit. Request one exact missing name with k=1. If it still exceeds the budget, report the limitation."
	case len(res.AlreadyVisible) > 0 && len(res.AlreadyVisible) == len(res.Loaded)+len(direct) && res.Error == "":
		res.Recovery = "Matching schemas are already visible. Use them directly if appropriate."
	}
	if strings.HasPrefix(res.Error, "lexical_miss") || res.NoClearMatch {
		// A narrower server, filter or schema budget is a different attempt.
		fingerprint, _ := json.Marshal(intents)
		key := promptCacheShortHash([]byte(fmt.Sprintf("%d/%d/%s", maxTools, maxSchemaTokens, strings.ToLower(string(fingerprint)))))
		if key != "" && key == t.lastDiscoveryMiss && res.CatalogRevision == t.lastDiscoveryMissRevision {
			if strings.HasPrefix(res.Error, "lexical_miss") {
				res.Error = "lexical_miss: no indexed terms matched the repeated query."
			}
			res.Recovery = "This search already returned no clear match. Stop repeating it and report any remaining limitation."
		}
		t.lastDiscoveryMiss, t.lastDiscoveryMissRevision = key, res.CatalogRevision
	} else {
		t.lastDiscoveryMiss = ""
	}
	if t.telemetry != nil {
		t.telemetry.Emit("tool.discovery", t.threadID, map[string]any{"iteration": t.iteration, "result": res})
	}
	out, _ := json.Marshal(res)
	return string(out)
}

// pinnedTools returns the tools the agent's configuration names to keep
// loaded in search mode (automatic_tool_loading.workflow_tools). They are an
// operator's explicit choice and pass the same grant checks as every tool.
func (t *Thinker) pinnedTools() map[string]bool {
	if t == nil || t.config == nil || t.toolIndex == nil {
		return nil
	}
	var out map[string]bool
	for _, name := range t.config.GetAutomaticToolLoading().WorkflowTools {
		if _, ok := t.toolIndex.Get(name); !ok || !t.toolAuthorized(name) {
			continue
		}
		if out == nil {
			out = map[string]bool{}
		}
		out[name] = true
	}
	return out
}
