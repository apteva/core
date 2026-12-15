package core

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"unicode/utf8"
)

// Capture the serialized Codex Responses request, including the provider's
// system-message projection and the actual function schemas.
func directoryRequest(t *testing.T, th *Thinker) (string, map[string]bool) {
	t.Helper()
	type request struct {
		Instructions string
		Tools        []struct {
			Name       string
			Parameters map[string]any
		}
	}
	got := make(chan request, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req request
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		got <- req
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\ndata: {\"type\":\"response.completed\"}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	p := NewOpenAINativeProvider("fixture").(*OpenAINativeProvider)
	p.name, p.forceStoreFalse, p.responsesURL = "openai-codex", true, srv.URL
	messages := append([]Message(nil), th.messages...)
	messages = append(messages, Message{Role: "user", Content: "Create an HTML game."})
	if _, err := th.thinkWithProviderMessages(t.Context(), p, messages); err != nil {
		t.Fatal(err)
	}
	req := <-got
	names := map[string]bool{}
	for _, tool := range req.Tools {
		if tool.Parameters["type"] != "object" {
			t.Errorf("missing schema for %s", tool.Name)
		}
		names[tool.Name] = true
	}
	return req.Instructions, names
}

func TestDirectoryConversationProviderRequest(t *testing.T) {
	t.Setenv("APTEVA_TOOL_SEARCH", "auto")
	t.Setenv("APTEVA_DIRECT_TOOL_TOKENS", "1000")
	parent := newTestThinkerFull()
	parent.registry = NewToolRegistry("test")
	t.Cleanup(func() { parent.threads.KillAll(); parent.Stop() })
	// Five managed worker builtins, 16 direct MCP tools, 62 deferred.
	add := func(server string, n int, mode ToolLoadMode) {
		var defs []mcpToolDef
		for i := 0; i < n; i++ {
			defs = append(defs, mkTool(fmt.Sprintf("op_%02d", i), "Manage a resource. Further details."))
		}
		registerTestMCPTools(parent.registry, server, defs)
		parent.toolIndex.Add(server, defs, false, &MCPToolLoadingConfig{Default: mode})
	}
	add("fixed", 1, ToolLoadAlways)
	add("small", 15, ToolLoadAuto)
	add("management", 62, ToolLoadDeferred)
	parent.rebuildPrompt = func(string) string {
		return buildMainPrompt("test", parent.registry, nil, nil, parent.directory)
	}
	parent.loadToolDirectory()
	parent.messages[0].Content = parent.rebuildPrompt("")
	opts := SpawnOpts{DeferRun: true, BypassNoSpawn: true, MCPNames: []string{"fixed", "small", "management"}}
	if err := parent.threads.SpawnWithOpts("conversation", "Handle requests.", nil, opts); err != nil {
		t.Fatal(err)
	}
	th := parent.threads.threads["conversation"].Thinker
	prompt, tools := directoryRequest(t, th)
	if len(tools) != 21 || !tools["search_tools"] || !tools["fixed_op_00"] || !tools["small_op_13"] {
		t.Fatalf("direct tools (%d) = %v", len(tools), tools)
	}
	if strings.Contains(prompt, "- small_op_") || strings.Contains(prompt, "- fixed_op_") || !strings.Contains(prompt, "call search_tools") {
		t.Fatal("wrong direct-mode directory")
	}
	for i := 0; i < 62; i++ {
		name := fmt.Sprintf("management_op_%02d", i)
		if tools[name] || strings.Count(prompt, "- "+name+": Manage a resource.") != 1 {
			t.Fatalf("deferred visibility: %s", name)
		}
	}
	mainPrompt, mainTools := directoryRequest(t, parent)
	if !strings.Contains(mainPrompt, th.directory.text) || mainTools["management_op_00"] || !mainTools["small_op_13"] {
		t.Fatal("main and conversation disagree")
	}
	events, _ := parent.telemetry.Events(0)
	found := false
	for _, e := range events {
		if e.Type != "llm.start" || e.ThreadID != "conversation" {
			continue
		}
		found = true
		var fields map[string]any
		if err := json.Unmarshal(e.Data, &fields); err != nil {
			t.Fatal(err)
		}
		for k, want := range map[string]any{"tool_mode": "eager", "catalog_tool_count": float64(83), "native_tool_count": float64(21), "deferred_mcp_count": float64(62), "directory_tool_count": float64(62), "directory_format": "summaries", "directory_chars": float64(utf8.RuneCountInString(th.directory.text))} {
			if fields[k] != want {
				t.Errorf("%s=%v, want %v", k, fields[k], want)
			}
		}
	}
	if !found {
		t.Fatal("missing discovery diagnostics")
	}
	runSearchTools(th, map[string]string{"query": "management_op_12", "k": "1"}, true)
	after, activated := directoryRequest(t, th)
	if after != prompt || !activated["management_op_12"] || !th.modelToolCallable("management_op_12", nil) || th.lastCatalogToolCount != 83 {
		t.Fatal("search failed to add a callable schema to the next request while preserving the prefix")
	}

	t.Setenv("APTEVA_DIRECT_TOOL_TOKENS", "1")
	th.config.AutomaticToolLoading = &AutomaticToolLoadingConfig{Enabled: true, WorkflowTools: []string{"small_op_01"}}
	discovery, tools := directoryRequest(t, th)
	if !strings.Contains(discovery, "- small_op_13:") || tools["small_op_13"] || !tools["small_op_01"] || !tools["fixed_op_00"] || !tools["management_op_12"] || strings.Contains(discovery, "- fixed_op_00") {
		t.Fatalf("discovery mode lost workflow, activation or policy: %v", tools)
	}
}

func TestDirectoryWorkerScopeRefresh(t *testing.T) {
	t.Setenv("APTEVA_TOOL_SEARCH", "auto")
	parent := newTestThinkerFull()
	parent.registry = NewToolRegistry("test")
	t.Cleanup(func() { parent.threads.KillAll(); parent.Stop() })
	deferred := &MCPToolLoadingConfig{Default: ToolLoadDeferred}
	for _, s := range []string{"shared", "private", "blocked"} {
		defs := []mcpToolDef{mkTool("read", "Fetch details."), mkTool("edit", "Edit details.")}
		registerTestMCPTools(parent.registry, s, defs)
		parent.toolIndex.Add(s, defs, s == "blocked", deferred)
	}
	if err := parent.threads.SpawnWithOpts("worker", "Handle requests.", []string{"spawn", "private_read"}, SpawnOpts{DeferRun: true, MCPNames: []string{"shared"}}); err != nil {
		t.Fatal(err)
	}
	th := parent.threads.threads["worker"].Thinker
	th.messages[0].Content += "\n\n[PREVIOUS CONTEXT]\nsaved details"
	prompt, tools := directoryRequest(t, th)
	if !strings.Contains(prompt, "shared_edit") || !tools["private_read"] || strings.Contains(prompt, "private_edit") || strings.Contains(prompt, "blocked_") || th.lastDeferredMCPCount != 3 {
		t.Fatal("incorrect scoped directory")
	}
	parent.toolIndex.UpdatePolicy("shared", true, deferred)
	prompt, tools = directoryRequest(t, th)
	if strings.Contains(prompt, "shared_") || strings.Contains(prompt, "- shared (") || tools["shared_read"] || !strings.Contains(prompt, "saved details") {
		t.Fatal("no_spawn refresh leaked server or lost restored context")
	}
	parent.toolIndex.UpdatePolicy("shared", false, nil)
	prompt, tools = directoryRequest(t, th)
	if !tools["shared_read"] || strings.Contains(prompt, "shared_read") {
		t.Fatal("auto policy did not update")
	}
	parent.toolIndex.UpdatePolicy("shared", false, deferred)
	scopes := []string{"private"}
	if _, err := parent.threads.UpdateWithOpts("worker", "", "", nil, ThreadUpdateOptions{MCPNames: &scopes, BypassCapabilityCeiling: true}); err != nil {
		t.Fatal(err)
	}
	prompt, tools = directoryRequest(t, th)
	if strings.Contains(prompt, "shared_") || strings.Contains(prompt, "- shared (") || tools["shared_read"] || !strings.Contains(prompt, "private_edit") {
		t.Fatal("scope replacement retained stale grants")
	}
	parent.toolIndex.UpdatePolicy("private", false, nil)
	prompt, tools = directoryRequest(t, th)
	if strings.Contains(prompt, "[TOOL DIRECTORY]") || !tools["private_edit"] || th.directory.DirectoryFormat != "none" {
		t.Fatal("all-auto catalog had a redundant directory")
	}
}

func TestDirectoryBoundedServerFallback(t *testing.T) {
	t.Setenv("APTEVA_TOOL_SEARCH", "off")
	var catalog []MCPServerInfo
	for i := 0; i < 2000; i++ {
		name := fmt.Sprintf("server_%04d", i)
		catalog = append(catalog, MCPServerInfo{Name: name, ToolCount: 1, DeferredCount: 1, Tools: []MCPToolLine{{Name: name + "_read", Deferred: true}}})
	}
	for _, n := range []int{1000, 2000} {
		d := renderToolDirectory(catalog[:n])
		if d.DirectoryFormat != "servers" || d.DirectoryToolCount != n || len(d.prompt(true)) > toolDirectoryMaxChars || !strings.Contains(d.text, "call search_tools") || !strings.Contains(d.text, "server_0000 (1 searchable)") || !strings.Contains(d.text, "Additional servers") {
			t.Fatalf("bad fallback: %+v", d.DirectoryDiagnostics)
		}
	}
	huge := strings.Repeat("界", toolDirectoryMaxChars)
	d := renderToolDirectory([]MCPServerInfo{{Name: huge, ToolCount: 1, DeferredCount: 1, Tools: []MCPToolLine{{Name: huge + "_read", Deferred: true}}}})
	if len(d.text) > toolDirectoryMaxChars || !utf8.ValidString(d.text) || !strings.Contains(d.text, "call search_tools") || !strings.Contains(d.text, "(1 total)") {
		t.Fatal("single oversized server lost discovery")
	}
}
