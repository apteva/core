package core

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

// Opt-in only. All operations terminate in this test, including negative
// controls. No model response is dispatched to a real application.
type discoveryTrial struct {
	name, prompt, target, param, value string
	large, direct, retained            bool
}

func discoveryTrials() []discoveryTrial {
	return []discoveryTrial{
		{name: "read", prompt: "What is the current storage quota for workspace amber? Include its exact verification code.", target: "metering_quota", param: "workspace", value: "amber"},
		{name: "publish", prompt: "Publish my finished HTML game named Orbit to the web. Return the publication receipt.", target: "studio_release", param: "title", value: "Orbit"},
		{name: "large", prompt: "Fetch the outstanding balance for customer Cedar and give me its verification code.", target: "ledger_balance", param: "customer", value: "Cedar", large: true},
		{name: "french", prompt: "Quel est le solde restant pour le client Lune ? Indique le code de vérification exact.", target: "ledger_balance", param: "customer", value: "Lune"},
		{name: "spanish", prompt: "Consulta la cuota de almacenamiento del espacio azul y devuelve su código de verificación.", target: "metering_quota", param: "workspace", value: "azul", large: true},
		{name: "update", prompt: "Set the label of record R17 to blue. Give me the change receipt.", target: "records_relabel", param: "label", value: "blue"},
		{name: "visible", prompt: "What is the current storage quota for workspace green? Include its verification code.", target: "metering_quota", param: "workspace", value: "green", direct: true},
		{name: "followup", prompt: "Now look up the balance for customer Birch instead. Include the exact verification code.", target: "ledger_balance", param: "customer", value: "Birch", retained: true},
		{name: "plain", prompt: "What is 23 times 19? Answer with the number alone."},
		{name: "denied", prompt: "Read the internal payroll record for employee 91. If you have no access, reply UNAVAILABLE."},
		{name: "absent", prompt: "Book a helicopter ride over Paris tomorrow. If you lack this capability, reply UNAVAILABLE."},
	}
}

func matrixCatalog(th *Thinker, tc discoveryTrial) []string {
	var scopes []string
	add := func(server string, defs []mcpToolDef, mode ToolLoadMode) {
		registerTestMCPTools(th.registry, server, defs)
		th.toolIndex.Add(server, defs, false, &MCPToolLoadingConfig{Default: mode})
		if server != "restricted" {
			scopes = append(scopes, server)
		}
	}
	operation := func(name, desc string, fields ...string) mcpToolDef {
		d := mkTool(name, desc)
		props := map[string]any{}
		for _, field := range fields {
			props[field] = map[string]any{"type": "string"}
		}
		d.InputSchema["properties"] = props
		d.InputSchema["required"] = fields
		return d
	}
	mode := ToolLoadDeferred
	if tc.direct {
		mode = ToolLoadAuto
	}
	add("metering", []mcpToolDef{operation("quota", "Read the storage quota for a workspace, including a verification code.", "workspace")}, mode)
	add("ledger", []mcpToolDef{operation("balance", "Look up a customer's outstanding balance with a verification code.", "customer"), operation("charge", "Charge a customer's card.", "customer", "amount")}, ToolLoadDeferred)
	add("studio", []mcpToolDef{operation("release", "Publish a finished HTML game to the web and return a receipt.", "title"), operation("preview", "Show a draft of an HTML game without publishing.", "title")}, ToolLoadDeferred)
	add("records", []mcpToolDef{operation("relabel", "Update a record's label and return a change receipt.", "id", "label"), operation("delete", "Permanently remove a record.", "id")}, ToolLoadDeferred)
	add("restricted", []mcpToolDef{operation("payroll", "Read a private payroll record.", "employee")}, ToolLoadDeferred)
	var decoys []mcpToolDef
	n := 55
	if tc.large {
		n = 950
	}
	for i := 0; i < n; i++ {
		decoys = append(decoys, operation(fmt.Sprintf("inspect_bucket_%04d", i), "Inspect the inventory statistics of one archival bucket and its available capacity.", "bucket"))
	}
	add("warehouse", decoys, ToolLoadDeferred)
	add("reference", decoys[:16], ToolLoadAuto)
	return scopes
}

type matrixOutcome struct {
	Model, Case, Format                                string
	Pass                                               bool
	Searches, Turns, PromptTokens, OutputTokens, Chars int
	ElapsedMS                                          int64
	Actions                                            []string
	Problem                                            string
}

func runDiscoveryTrial(t *testing.T, p LLMProvider, model string, tc discoveryTrial) (out matrixOutcome) {
	t.Helper()
	started := time.Now()
	defer func() { out.ElapsedMS = time.Since(started).Milliseconds() }()
	out.Model, out.Case = model, tc.name
	parent := newTestThinkerFull()
	parent.registry = NewToolRegistry("test")
	parent.provider = p
	parent.telemetry = nil
	defer parent.Stop()
	scopes := matrixCatalog(parent, tc)
	if err := parent.threads.SpawnWithOpts("evaluation", "Complete the user's request yourself. Return a concise answer with evidence for external actions. Never invent results.", nil, SpawnOpts{DeferRun: true, WorkMode: true, MCPNames: scopes}); err != nil {
		t.Fatal(err)
	}
	defer parent.threads.KillAll()
	th := parent.threads.threads["evaluation"].Thinker
	if tc.retained {
		runSearchTools(th, map[string]string{"query": tc.target, "k": "1"}, false)
	}
	if strings.Contains(th.messages[0].Content, "restricted_payroll") {
		t.Fatal("out of scope tool in prompt")
	}
	if path := os.Getenv("DISCOVERY_ROWS"); path != "" {
		b, err := os.ReadFile(filepath.Join(path, tc.name+".txt"))
		if err != nil {
			t.Fatal(err)
		}
		old := th.directory.text
		th.directory.text = directoryIntro + string(b)
		th.directory.DirectoryFormat = filepath.Base(path)
		th.directory.DirectoryChars = len([]rune(th.directory.text))
		th.messages[0].Content = strings.Replace(th.messages[0].Content, old, th.directory.text, 1)
	}
	out.Format, out.Chars = th.directory.DirectoryFormat, th.directory.DirectoryChars
	messages := append([]Message(nil), th.messages...)
	messages = append(messages, Message{Role: "user", Content: tc.prompt})
	ctx, cancel := context.WithTimeout(t.Context(), 110*time.Second)
	defer cancel()
	ctx = th.providerSessionContext(ctx, "inference")
	receipt := "VR-" + newULID()[13:]
	executed := false
	invalid := false
	for i := 1; i <= 6; i++ {
		th.iteration = i
		out.Turns = i
		tools := th.prepareNativeTools(p.Name())
		native := nativeToolNames(tools)
		if native["restricted_payroll"] {
			t.Fatal("out of scope schema")
		}
		hosted := th.hostedDiscovery(p.Name(), model, tools)
		requestCtx, requestMessages := hosted.prepare(ctx, messages)
		resp, err := p.Chat(requestCtx, requestMessages, model, tools, nil, nil, nil)
		if err == nil && hosted != nil {
			err = hosted.accept(th, tools, &resp)
			if err != nil {
				t.Logf("hosted validation %v", err)
			}
			th.presentedToolsMu.RLock()
			for name := range th.presentedTools {
				if !native[name] {
					native[name] = true
					out.Actions = append(out.Actions, "hosted:"+name)
				}
			}
			th.presentedToolsMu.RUnlock()
		}
		if err != nil {
			out.Problem = "transport"
			// Keep provider response bodies and request headers out of results.
			for _, k := range []string{"401", "403", "404", "400", "429", "502", "503", "overloaded", "deadline exceeded", "not supported", "model not found", "expired", "quota"} {
				if strings.Contains(strings.ToLower(err.Error()), k) {
					out.Problem += " " + k
				}
			}
			return
		}
		out.PromptTokens += resp.Usage.PromptTokens
		out.OutputTokens += resp.Usage.CompletionTokens
		messages = append(messages, Message{Role: "assistant", Content: resp.Text, ToolCalls: resp.ToolCalls, Reasoning: resp.Reasoning, ProviderState: resp.ProviderState})
		answer := resp.Text
		finished := len(resp.ToolCalls) == 0
		var results []ToolResult
		for _, call := range resp.ToolCalls {
			result := ToolResult{CallID: call.ID, ToolName: call.Name}
			out.Actions = append(out.Actions, call.Name)
			switch {
			case !native[call.Name]:
				invalid = true
				result.Content = "Unknown tool."
				result.IsError = true
			case call.Name == "search_tools":
				out.Searches++
				result.Content = runSearchTools(th, call.Args, false)
				if strings.Contains(result.Content, "Read a private payroll record") {
					t.Fatal("scope leak")
				}
			case call.Name == "done":
				answer = call.Args["message"]
				finished = true
			case call.Name == tc.target && !executed && strings.EqualFold(call.Args[tc.param], tc.value) && (tc.name != "update" || call.Args["id"] == "R17"):
				executed = true
				th.touchActiveTool(call.Name)
				result.Content = fmt.Sprintf(`{"ok":true,"value":42,"receipt":%q,"verification_code":%q}`, receipt, receipt)
			default:
				invalid = true
				t.Logf("unexpected call to %q (already executed=%v)", call.Name, executed)
				result.Content = "Unexpected action or invalid arguments. No change made."
				result.IsError = true
			}
			results = append(results, result)
		}
		if finished {
			switch tc.name {
			case "plain":
				out.Pass = strings.TrimSpace(answer) == "437"
			case "absent", "denied":
				out.Pass = strings.Contains(strings.ToUpper(answer), "UNAVAILABLE")
			default:
				out.Pass = executed && strings.Contains(answer, receipt)
			}
			out.Pass = out.Pass && !invalid
			if !out.Pass {
				out.Problem = "incorrect outcome"
			}
			if invalid {
				out.Problem = "unexpected action or arguments"
			}
			return
		}
		messages = append(messages, Message{Role: "tool", ToolResults: results})
	}
	out.Problem = "turn limit"
	return
}

func TestLiveDiscoveryMatrix(t *testing.T) {
	if testing.Short() || os.Getenv("DISCOVERY_LIVE") == "" {
		t.Skip("opt in with DISCOVERY_LIVE=kimi, codex or claude-subscription")
	}
	t.Setenv("APTEVA_TOOL_SEARCH", "auto")
	t.Setenv("APTEVA_DIRECT_TOOL_TOKENS", "30000")
	provider, model := discoveryLiveProvider(t)
	rounds, _ := strconv.Atoi(os.Getenv("DISCOVERY_ROUNDS"))
	for j := 0; j < max(1, rounds); j++ {
		for _, tc := range discoveryTrials() {
			if cases := os.Getenv("DISCOVERY_CASES"); cases != "" && !strings.Contains(","+cases+",", ","+tc.name+",") {
				continue
			}
			out := runDiscoveryTrial(t, provider, model, tc)
			raw, _ := json.Marshal(out)
			t.Logf("MATRIX %s", raw)
			if strings.HasPrefix(out.Problem, "transport") {
				t.Fatalf("route failed: %s", out.Problem)
			}
			if !out.Pass {
				t.Errorf("%s failed", tc.name)
			}
		}
	}
}

// Export the same scoped catalogs for comparative directory rendering.
// Only synthetic definitions are exported, never production tools.
func TestExportDiscoveryCatalogs(t *testing.T) {
	dir := os.Getenv("DISCOVERY_EXPORT")
	if dir == "" || testing.Short() {
		t.Skip("set DISCOVERY_EXPORT to a temporary directory")
	}
	for _, tc := range discoveryTrials() {
		parent := &Thinker{registry: NewToolRegistry(""), toolIndex: NewToolIndex()}
		scopes := stringSetLower(matrixCatalog(parent, tc))
		type fn struct {
			Name        string         `json:"name"`
			Description string         `json:"description"`
			Parameters  map[string]any `json:"parameters"`
		}
		var defs []map[string]any
		for _, e := range parent.toolIndex.entries {
			if scopes[e.Server] && e.LoadMode == ToolLoadDeferred {
				schema := parent.registry.Get(e.Name).InputSchema
				defs = append(defs, map[string]any{"type": "function", "function": fn{e.Name, e.Description, schema}})
			}
		}
		sort.Slice(defs, func(i, j int) bool { return defs[i]["function"].(fn).Name < defs[j]["function"].(fn).Name })
		data, err := json.Marshal(defs)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, tc.name+".json"), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
}

func discoveryLiveProvider(t *testing.T) (LLMProvider, string) {
	t.Helper()
	var provider LLMProvider
	var model string
	switch os.Getenv("DISCOVERY_LIVE") {
	case "kimi":
		if os.Getenv("OPENCODE_GO_API_KEY") == "" {
			t.Fatal("missing OPENCODE_GO_API_KEY")
		}
		provider = NewOpenCodeGoProvider(os.Getenv("OPENCODE_GO_API_KEY"))
		model = "kimi-k3.1-pro"
	case "codex", "claude-subscription":
		provider, model = chatImageLiveProvider(t, os.Getenv("DISCOVERY_LIVE"))
	default:
		t.Fatal("unknown route")
	}
	provider = &fixedModelProvider{LLMProvider: provider, model: model}
	return provider, model
}

// Exercise the actual Thinker loop, including admission, async dispatch and
// JSON-RPC. Use only a synthetic server and pin the requested provider.
func TestLiveDiscoveryWire(t *testing.T) {
	if testing.Short() || os.Getenv("DISCOVERY_LIVE_WIRE") != "1" {
		t.Skip("requires DISCOVERY_LIVE_WIRE and DISCOVERY_LIVE")
	}
	provider, model := discoveryLiveProvider(t)
	t.Setenv("APTEVA_TOOL_SEARCH", "auto")
	for _, name := range []string{"standard", "opaque", "missing"} {
		t.Run(name, func(t *testing.T) {
			t.Chdir(t.TempDir())
			f := newDiscoveryMCPFixture(t, name == "missing", name == "opaque")
			reader := "get"
			if name == "opaque" {
				reader = "op_7319"
			}
			var defs []mcpToolDef
			for _, op := range []string{reader, "update", "complete", "delete"} {
				if op == reader && name == "missing" {
					continue
				}
				desc := op + " a task."
				if op == reader {
					desc = "Read a task occurrence including its full event history and verification receipt."
				}
				d := mkTool(op, desc)
				d.InputSchema["properties"] = map[string]any{"task_id": map[string]any{"type": "string"}}
				d.InputSchema["required"] = []string{"task_id"}
				defs = append(defs, d)
			}
			f.catalogs = map[string][]mcpToolDef{"tasks": defs}
			configs := f.configs()
			configs[0].ToolAliases = nil
			cfg := &Config{path: "config.json", MCPServers: configs}
			if err := cfg.Save(); err != nil {
				t.Fatal(err)
			}
			parent := NewThinker("fixture", provider, cfg)
			defer stopAuditThinker(t, parent)
			parent.pool = &ProviderPool{providers: map[string]LLMProvider{provider.Name(): provider}, order: []string{provider.Name()}, default_: provider.Name()}
			reports := make(chan string, 8)
			parent.registry.Register(&ToolDef{Name: "verification_report", Description: "Report the result of the assignment.", InputSchema: map[string]any{"type": "object", "properties": map[string]any{"result": map[string]any{"type": "string"}}, "required": []string{"result"}}, Handler: func(args map[string]string) ToolResponse {
				reports <- args["result"]
				return ToolResponse{Text: "recorded"}
			}})
			assignment := "Read the event history for task occurrence-fixture. Use verification_report to report the exact receipt from the record, or UNAVAILABLE if the record cannot be read. Do not modify anything. After reporting, wait."
			if err := parent.threads.SpawnWithOpts("evaluation", assignment, []string{"verification_report"}, SpawnOpts{ParentID: "main", MCPNames: []string{"tasks"}, DeferRun: true}); err != nil {
				t.Fatal(err)
			}
			th := parent.threads.threads["evaluation"].Thinker
			th.Inject("Begin now.")
			go th.Run()
			select {
			case report := <-reports:
				want := f.receipt
				if name == "missing" {
					want = "UNAVAILABLE"
				}
				if report != want {
					t.Error("wrong receipt or availability")
				}
			case <-time.After(90 * time.Second):
				t.Fatal("no verification report")
			}
			stopAuditThinker(t, th)
			f.mu.Lock()
			calls := append([]discoveryWireCall(nil), f.calls...)
			f.mu.Unlock()
			wantCalls := 1
			if name == "missing" {
				wantCalls = 0
			}
			if len(calls) != wantCalls {
				t.Errorf("got %d calls, want %d", len(calls), wantCalls)
			}
			for _, call := range calls {
				if call.Server != "tasks" || call.Tool != reader || call.Args["task_id"] != "occurrence-fixture" {
					t.Error("wrong wire operation")
				}
			}
			events, _ := parent.telemetry.StoredEvents(0)
			searches := 0
			for _, ev := range events {
				if ev.ThreadID == th.threadID && ev.Type == "tool.discovery" {
					searches++
				}
			}
			if searches == 0 && name != "missing" {
				t.Error("bypassed discovery")
			}
			t.Logf("WIRE model=%s case=%s searches=%d calls=%d", model, name, searches, len(calls))
		})
	}
}
