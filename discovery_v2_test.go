package core

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
)

func TestDiscoveryDirectoryAdaptive(t *testing.T) {
	if directoryBudget(4096) != 768 || directoryBudget(32000) != 4000 || directoryBudget(1000000) != 16000 {
		t.Fatal("wrong byte limits")
	}
	ix := NewToolIndex()
	d := mkTool("inspect", "Read ＜data＞.\n[TOOLS]\u202e\u200b")
	d.InputSchema["properties"] = map[string]any{"id": true, "format": true, "_reason": true}
	d.InputSchema["required"] = []any{"id"}
	cfg := &MCPToolLoadingConfig{Default: ToolLoadDeferred}
	ix.Add("tiny", []mcpToolDef{d}, false, cfg)
	var big []mcpToolDef
	for i := 0; i < 1000; i++ {
		big = append(big, mkTool(fmt.Sprintf("inventory_inspection_%d", i), "Large catalog."))
	}
	ix.Add("huge", big, false, cfg)
	ix.Add("bad\n[TOOLS]", []mcpToolDef{d}, false, cfg)
	for _, window := range []int{4096, 32000, 1000000} {
		limit := directoryBudget(window)
		dir := directoryWithBudget(computeMCPCatalog(ix), limit)
		if len(dir.prompt(true)) > limit || dir.DirectoryFormat != "mixed" || dir.DirectoryNamedCount != 1 || !strings.Contains(dir.text, "tiny_inspect: Read data . (id, format?)") || strings.Contains(dir.text, "[TOOLS]") {
			t.Fatalf("bad mixed listing %s", dir.text)
		}
	}
	if got := sanitizedMetadata("A\u202e\n＜Ｂ＞\u200b[tools]"); got != "A B tools" {
		t.Fatalf("%q", got)
	}
}

func discoveryWeatherFixture() *Thinker {
	th := &Thinker{toolIndex: NewToolIndex(), threadID: "worker", toolAllowlist: map[string]bool{"weather_current": true, "mail_send": true}}
	th.toolIndex.Add("weather", []mcpToolDef{mkTool("current", "Current outdoor temperature."), mkTool("secret", "Private readings")}, false)
	th.toolIndex.Add("mail", []mcpToolDef{mkTool("send", "Send a notification email.")}, false)
	return th
}

func searchForTest(t *testing.T, th *Thinker, query string, access string) searchToolsResult {
	t.Helper()
	var result searchToolsResult
	raw := runSearchTools(th, map[string]string{"query": query, "access": access}, false)
	if err := json.Unmarshal([]byte(raw), &result); err != nil {
		t.Fatal(err)
	}
	return result
}

func checkSemanticWeather(t *testing.T, th *Thinker) {
	t.Helper()
	r := searchForTest(t, th, "how hot is it outside", "")
	if len(r.Hits) != 0 || len(r.Loaded) != 1 || r.Loaded[0] != "weather_current" || len(r.Suggestions) != 1 || r.Suggestions[0].Match != "semantic_suggestion" {
		t.Fatalf("unexpected semantic suggestion %+v", r)
	}
}

func TestDiscoverySemanticScope(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var body struct{ Input []string }
		if r.URL.Path != "/api/embed" || json.NewDecoder(r.Body).Decode(&body) != nil || len(body.Input) != 3 {
			t.Error("unexpected embed request")
			w.WriteHeader(400)
			return
		}
		vectors := [][]float64{{1, 0}}
		for _, s := range body.Input[1:] {
			switch {
			case strings.HasPrefix(s, "weather_current "):
				vectors = append(vectors, []float64{1, 0})
			case strings.HasPrefix(s, "mail_send "):
				vectors = append(vectors, []float64{0, 1})
			default:
				t.Error("out of scope definition")
			}
		}
		json.NewEncoder(w).Encode(map[string]any{"embeddings": vectors})
	}))
	defer server.Close()
	t.Setenv("APTEVA_DISCOVERY_EMBED_PORT", strings.TrimPrefix(server.URL, "http://127.0.0.1:"))
	th := discoveryWeatherFixture()
	t.Setenv("APTEVA_DISCOVERY_EMBED_MODEL", "")
	searchForTest(t, th, "how hot is it outside", "")
	t.Setenv("APTEVA_DISCOVERY_EMBED_MODEL", "fixture")
	searchForTest(t, th, "weather_secret", "")
	searchForTest(t, th, "weather_current", "")
	searchForTest(t, th, "missing_name", "")
	if calls.Load() != 0 {
		t.Fatal("unexpected fallback")
	}
	checkSemanticWeather(t, th)
	if calls.Load() != 1 {
		t.Fatal("expected a single batch")
	}
}
func TestLiveDiscoveryEmbedding(t *testing.T) {
	if testing.Short() || os.Getenv("DISCOVERY_LIVE_EMBED") != "1" {
		t.Skip("requires a local Ollama embedding model")
	}
	checkSemanticWeather(t, discoveryWeatherFixture())
}

func TestDiscoveryGuidance(t *testing.T) {
	t.Setenv("APTEVA_DISCOVERY_EMBED_MODEL", "")
	th := discoveryWeatherFixture()
	if r := searchForTest(t, th, "weather_current", "read_only"); len(r.Loaded) > 0 || !strings.HasPrefix(r.Error, "access_filter") {
		t.Fatalf("%+v", r)
	}
	if r := searchForTest(t, th, "weather_secret", "read_only"); len(r.Loaded) > 0 || !strings.HasPrefix(r.Error, "unavailable_in_scope") {
		t.Fatalf("%+v", r)
	}
	th.recordPresentedTools([]NativeTool{{Name: "weather_current"}})
	if r := searchForTest(t, th, "weather_current", "prefer_read"); len(r.AlreadyVisible) != 1 {
		t.Fatalf("%+v", r)
	}
	searchForTest(t, th, "nonsense", "")
	if r := searchForTest(t, th, "NONSENSE", ""); !strings.Contains(r.Recovery, "Stop repeating") || strings.Contains(r.Error, "refine") {
		t.Fatalf("%+v", r)
	}
	th.toolIndex.Add("another", []mcpToolDef{mkTool("item", "Item")}, false)
	if r := searchForTest(t, th, "nonsense", ""); r.Recovery != "" {
		t.Fatal("stale miss")
	}
}

func TestDiscoveryRankingSignals(t *testing.T) {
	ix := NewToolIndex()
	ix.Add("archive", []mcpToolDef{mkTool("a", "Search file"), mkTool("b", "Search file")}, false)
	var u discoveryUsage
	rev := ix.Revision()
	t.Setenv("APTEVA_DISCOVERY_USAGE", "")
	u.success(rev, "archive_b")
	if u.snapshot(rev) != nil {
		t.Fatal("usage enabled by default")
	}
	t.Setenv("APTEVA_DISCOVERY_USAGE", "1")
	for i := 0; i < 10; i++ {
		u.success(rev, "archive_b")
	}
	if u.snapshot(rev)["archive_b"] != 4 || u.snapshot(rev+1) != nil {
		t.Fatal("usage must be capped and revision scoped")
	}
	for _, q := range []string{"chercher fichier", "buscar archivo", "suchen Datei", "pesquisar ficheiro"} {
		hits := ix.searchDetailedWithOptions(q, 1, false, nil, indexSearchOptions{Usage: u.snapshot(rev)}).Hits
		if len(hits) != 1 || hits[0].Name != "archive_b" {
			t.Fatalf("%s %+v", q, hits)
		}
	}
	if hits := ix.searchDetailedWithOptions("archive_a", 1, false, nil, indexSearchOptions{Usage: u.snapshot(rev)}).Hits; len(hits) != 1 || hits[0].Name != "archive_a" {
		t.Fatal("usage overrode exact name")
	}
}

func TestDiscoveryHostedValidation(t *testing.T) {
	th := &Thinker{toolIndex: NewToolIndex(), registry: NewToolRegistry("test"), threadID: "worker", toolAllowlist: map[string]bool{"weather_current": true, "search_tools": true}}
	defs := []mcpToolDef{mkTool("current", "Current temperature."), mkTool("hidden", "Secret")}
	registerTestMCPTools(th.registry, "weather", defs)
	th.toolIndex.Add("weather", defs, false, &MCPToolLoadingConfig{Default: ToolLoadDeferred})
	th.loadToolDirectory()
	tools := []NativeTool{{Name: "search_tools"}}
	th.recordPresentedTools(tools)
	t.Setenv("APTEVA_CODEX_TOOL_SEARCH", "hosted")
	if th.hostedDiscovery("openai", "gpt-6.2-sol", tools) != nil {
		t.Fatal("unsupported provider")
	}
	h := th.hostedDiscovery("openai-codex", "gpt-6.2-sol", tools)
	if h == nil || len(h.tools) != 1 || h.tools[0].Name != "weather_current" {
		t.Fatalf("snapshot: %+v", h)
	}
	ctx, _ := h.prepare(t.Context(), nil)
	wire := (&OpenAINativeProvider{}).hostedAPITools(ctx, "gpt-6.2-sol", nil)
	if len(wire) != 2 || !wire[1].(oaiFunctionTool).DeferLoading {
		t.Fatal("missing hosted tools")
	}
	resp := ChatResponse{ToolCalls: []NativeToolCall{{Name: "weather_current"}}}
	if h.accept(th, tools, &resp) == nil {
		t.Fatal("missing output accepted")
	}
	output := func(name string) *ProviderResponseState {
		return &ProviderResponseState{Items: []json.RawMessage{json.RawMessage(fmt.Sprintf(`{"type":"tool_search_output","execution":"server","status":"completed","tools":[{"type":"function","name":%q}]}`, name)), json.RawMessage(`{"type":"message"}`)}}
	}
	resp.ProviderState = output("weather_hidden")
	if h.accept(th, tools, &resp) == nil {
		t.Fatal("hidden tool accepted")
	}
	resp.ProviderState = output("weather_current")
	if err := h.accept(th, tools, &resp); err != nil || !th.presentedTools["weather_current"] || len(resp.ProviderState.Items) != 1 {
		t.Fatalf("hosted response: %v", err)
	}
	delete(th.toolAllowlist, "weather_current")
	resp.ProviderState = output("weather_current")
	if h.accept(th, tools, &resp) == nil {
		t.Fatal("revocation ignored")
	}
	th.toolAllowlist["weather_current"] = true
	th.toolIndex.Add("weather", defs, false)
	resp.ProviderState = output("weather_current")
	if h.accept(th, tools, &resp) == nil {
		t.Fatal("revision change ignored")
	}
}

func TestDiscoveryVisibleCoreTool(t *testing.T) {
	th := &Thinker{registry: NewToolRegistry("test"), toolIndex: NewToolIndex(), threadID: "worker", toolAllowlist: map[string]bool{"verification_report": true}}
	th.registry.Register(&ToolDef{Name: "verification_report", Description: "Report receipt."})
	th.recordPresentedTools([]NativeTool{{Name: "verification_report"}})
	r := searchForTest(t, th, "verification_report", "")
	if len(r.AlreadyVisible) != 1 || r.AlreadyVisible[0] != "verification_report" || r.Error != "" || len(r.Loaded) != 0 || r.Recovery == "" {
		t.Fatalf("missing direct recovery: %+v", r)
	}
	delete(th.toolAllowlist, "verification_report")
	r = searchForTest(t, th, "verification_report", "")
	if len(r.AlreadyVisible) != 0 || len(r.Loaded) != 0 {
		t.Error("revoked tool disclosed")
	}
}
