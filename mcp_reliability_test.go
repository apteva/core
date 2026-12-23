package core

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// TestMCPStdioHelperProcess is not a test: the stdio tests run it as a child, a stdio MCP server that exits on "crash".
func TestMCPStdioHelperProcess(t *testing.T) {
	if os.Getenv("CORE_TEST_MCP_HELPER") != "1" {
		t.Skip("only runs as a child of the stdio tests")
	}
	if log := os.Getenv("CORE_TEST_MCP_STARTS"); log != "" {
		appendRaw(t, log, "start\n")
	}
	in := bufio.NewScanner(os.Stdin)
	for in.Scan() {
		var req struct {
			ID     int64  `json:"id"`
			Method string `json:"method"`
			Params struct {
				Name string `json:"name"`
			} `json:"params"`
		}
		_ = json.Unmarshal(in.Bytes(), &req)
		if req.Params.Name == "crash" {
			os.Exit(3)
		}
		if req.ID == 0 {
			continue
		}
		fmt.Printf(`{"jsonrpc":"2.0","id":%d,"result":{"tools":[{"name":"echo","inputSchema":{"type":"object"}}],"content":[{"type":"text","text":"ok"}]}}`+"\n", req.ID)
	}
	os.Exit(0)
}

func stdioHelper(t *testing.T) (MCPServerConfig, func() int) {
	t.Helper()
	log := filepath.Join(t.TempDir(), "starts")
	cfg := MCPServerConfig{Name: "helper", Command: os.Args[0], Args: []string{"-test.run=^TestMCPStdioHelperProcess$"}, Env: map[string]string{"CORE_TEST_MCP_HELPER": "1", "CORE_TEST_MCP_STARTS": log}}
	return cfg, func() int {
		data, _ := os.ReadFile(log)
		return strings.Count(string(data), "start")
	}
}

func TestStdioMCPIsRestartedAfterACrash(t *testing.T) {
	cfg, starts := stdioHelper(t)
	srv, err := connectAnyMCP(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	if _, err := srv.CallTool("crash", nil); err == nil {
		t.Fatal("the call that crashed the server succeeded")
	}
	var wg sync.WaitGroup
	for range 5 {
		wg.Go(func() {
			if resp, err := srv.CallTool("echo", nil); err != nil || resp.Text != "ok" {
				t.Errorf("call after the crash = %q, %v", resp.Text, err)
			}
		})
	}
	wg.Wait()
	if n := starts(); n != 2 {
		t.Fatalf("process started %d times, want 2 for five concurrent calls", n)
	}
	srv.Close()
	if _, err := srv.CallTool("echo", nil); err == nil || starts() != 2 {
		t.Fatalf("a closed server was started again: %v", err)
	}
}

// blockedPipe accepts writes only once released.
type blockedPipe struct{ release chan struct{} }

func (b blockedPipe) Write(p []byte) (int, error) { <-b.release; return len(p), nil }
func (b blockedPipe) Close() error                { return nil }

func TestMCPCallGivingUpBeforeItsWriteKeepsTheConnection(t *testing.T) {
	reader, writer := io.Pipe()
	defer writer.Close()
	pipe := blockedPipe{release: make(chan struct{})}
	srv := &MCPServer{Name: "busy", stdin: pipe, scanner: bufio.NewScanner(reader), pending: map[int64]chan jsonRPCResponse{}}
	go srv.readLoop()
	srv.mu.Lock() // another thread's large request is being written
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := srv.callContext(ctx, "tools/call", nil); err == nil {
		t.Fatal("call succeeded without being sent")
	}
	if err := srv.dead(); err != nil {
		t.Fatalf("a call that sent nothing closed the shared connection: %v", err)
	}
	srv.mu.Unlock()
	// A request that was already being written cannot be taken back.
	ctx, cancel = context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := srv.callContext(ctx, "tools/call", nil); err == nil || srv.dead() == nil {
		t.Fatalf("err=%v dead=%v, want the cut-off connection closed", err, srv.dead())
	}
	close(pipe.release)
}

func TestMCPHTTPSessionIsRenewedOnce(t *testing.T) {
	var mu sync.Mutex
	valid, generation := "", 0
	var initializes, calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			ID     int64  `json:"id"`
			Method string `json:"method"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		mu.Lock()
		defer mu.Unlock()
		if req.Method == "initialize" {
			if r.Header.Get("Mcp-Session-Id") != "" {
				t.Error("initialize carried the expired session")
			}
			generation++
			valid = fmt.Sprint("session-", generation)
			initializes.Add(1)
			w.Header().Set("Mcp-Session-Id", valid)
		} else if r.Header.Get("Mcp-Session-Id") != valid {
			http.Error(w, "session not found", http.StatusNotFound)
			return
		}
		if req.ID == 0 {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		if req.Method == "tools/call" {
			calls.Add(1)
		}
		fmt.Fprintf(w, `{"jsonrpc":"2.0","id":%d,"result":{"content":[{"type":"text","text":"ok"}]}}`, req.ID)
	}))
	defer server.Close()
	srv, err := connectMCPHTTP("app", server.URL)
	if err != nil {
		t.Fatal(err)
	}
	defer srv.Close()
	mu.Lock()
	valid = "none" // the server restarted
	mu.Unlock()
	var wg sync.WaitGroup
	for range 5 {
		wg.Go(func() {
			if resp, err := srv.CallTool("x", nil); err != nil || resp.Text != "ok" {
				t.Errorf("call after the session expired = %q, %v", resp.Text, err)
			}
		})
	}
	wg.Wait()
	if initializes.Load() != 2 || calls.Load() != 5 {
		t.Fatalf("initializes=%d calls=%d, want 2 and 5", initializes.Load(), calls.Load())
	}
}

func TestMCPHTTPErrorsDoNotShowTheAddress(t *testing.T) {
	_, err := connectMCPHTTP("app", "http://127.0.0.1:1/mcp?api_key=secret")
	if err == nil || strings.Contains(err.Error(), "secret") {
		t.Fatalf("error = %v", err)
	}
}

func TestMCPArgumentsFollowBranchesAndStayEncodable(t *testing.T) {
	anyOf := func(types ...string) map[string]any {
		var branches []any
		for _, typ := range types {
			branches = append(branches, map[string]any{"type": typ})
		}
		return map[string]any{"anyOf": branches}
	}
	for _, tc := range []struct {
		schema any
		in     string
		want   any
	}{
		{anyOf("integer", "null"), "5", int64(5)},
		{anyOf("integer", "null"), "null", nil},
		{anyOf("string", "null"), "null", "null"},
		{anyOf("array", "string"), "5", "5"},
		{anyOf("array", "string"), `["a"]`, []any{"a"}},
		{map[string]any{"oneOf": []any{anyOf("boolean"), map[string]any{"type": "number"}}}, "2.5", 2.5},
		{map[string]any{"type": []any{"boolean", "string"}}, "hello", "hello"},
		{map[string]any{"type": "number"}, "NaN", "NaN"},
		{map[string]any{"type": "number"}, "Infinity", "Infinity"},
	} {
		got := mcpArgumentsFromStrings(map[string]string{"a": tc.in}, map[string]any{"properties": map[string]any{"a": tc.schema}})
		if !reflect.DeepEqual(got["a"], tc.want) {
			t.Errorf("%v with %q = %#v, want %#v", tc.schema, tc.in, got["a"], tc.want)
		}
		if _, err := json.Marshal(got); err != nil {
			t.Errorf("%q cannot be sent: %v", tc.in, err)
		}
	}
}

// runLoop applies queued mutations like a waiting thread does.
func runLoop(t *testing.T, thinker *Thinker) {
	t.Helper()
	thinker.beginRuntime()
	stop, done := make(chan struct{}), make(chan struct{})
	go func() {
		defer close(done)
		for {
			select {
			case <-stop:
				return
			case <-thinker.mutationWake:
				thinker.applyRuntimeMutations()
			}
		}
	}()
	t.Cleanup(func() {
		close(stop)
		<-done
		close(thinker.quit)
		thinker.endRuntime()
	})
}

func mcpTestThinker(servers ...MCPServerConfig) (*APIServer, *Thinker) {
	api, thinker := newTestAPI()
	thinker.registry = NewToolRegistry("")
	thinker.toolIndex = NewToolIndex()
	thinker.config = &Config{MCPServers: servers}
	return api, thinker
}

// hangingMCP accepts requests and never answers them.
func hangingMCP(t *testing.T) string {
	t.Helper()
	release := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		select {
		case <-release:
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(func() { close(release); server.Close() })
	return server.URL + "/mcp"
}

func putMCP(ctx context.Context, api *APIServer, servers ...MCPServerConfig) *httptest.ResponseRecorder {
	payload, _ := json.Marshal(map[string]any{"mcp_servers": append([]MCPServerConfig{}, servers...)})
	w := httptest.NewRecorder()
	api.config(w, httptest.NewRequest(http.MethodPut, "/config", strings.NewReader(string(payload))).WithContext(ctx))
	return w
}

func TestConfigUpdateWithASlowMCPDoesNotBlockTheLoop(t *testing.T) {
	api, thinker := mcpTestThinker()
	runLoop(t, thinker)
	slow := MCPServerConfig{Name: "slow", URL: hangingMCP(t), Transport: "http"}
	ctx, cancel := context.WithCancel(context.Background())
	answered := make(chan *httptest.ResponseRecorder, 1)
	go func() { answered <- putMCP(ctx, api, slow) }()
	time.Sleep(100 * time.Millisecond)

	free := make(chan error, 1)
	go func() { free <- thinker.mutateRuntime(func() error { return nil }) }()
	select {
	case err := <-free:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the loop waits for a server that does not answer")
	}
	cancel()
	select {
	case w := <-answered:
		if w.Code == http.StatusOK {
			t.Fatalf("abandoned update answered %d", w.Code)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("the update goes on after its caller left")
	}
	if got := thinker.config.GetMCPServers(); len(got) != 0 {
		t.Fatalf("abandoned update was saved: %+v", got)
	}
}

func TestConfigUpdateConnectsServersTogetherAndAppliesOnTheLoop(t *testing.T) {
	api, thinker := mcpTestThinker()
	runLoop(t, thinker)
	var servers []MCPServerConfig
	var arrived sync.WaitGroup
	arrived.Add(3)
	for i := range 3 {
		var once sync.Once
		upstream, _ := mockToolMCP(t, "send", "Send")
		defer upstream.Close()
		gate := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			// Nobody is answered before all three were asked.
			once.Do(arrived.Done)
			arrived.Wait()
			upstream.Config.Handler.ServeHTTP(w, r)
		}))
		defer gate.Close()
		servers = append(servers, MCPServerConfig{Name: fmt.Sprint("app", i), URL: gate.URL + "/mcp", Transport: "http"})
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if w := putMCP(ctx, api, servers...); w.Code != http.StatusOK {
		t.Fatalf("update: %d %s", w.Code, w.Body)
	}
	for i := range 3 {
		if thinker.registry.Get(fmt.Sprintf("app%d_send", i)) == nil {
			t.Fatalf("tool of app%d missing", i)
		}
	}
	if len(thinker.mcpServers) != 3 || len(thinker.config.GetMCPServers()) != 3 {
		t.Fatalf("live=%d saved=%d", len(thinker.mcpServers), len(thinker.config.GetMCPServers()))
	}
}

func TestCommitMCPRefusesAStalePlan(t *testing.T) {
	_, thinker := mcpTestThinker()
	first, second := &fakeLiveMCP{name: "app"}, &fakeLiveMCP{name: "app"}
	cfg := MCPServerConfig{Name: "app", URL: "http://127.0.0.1:1/new", Transport: "http"}
	stale := cfg
	stale.URL = "http://127.0.0.1:1/old"
	commit := func([]MCPServerConfig) error { t.Fatal("stale plan committed"); return nil }
	staged := &stagedMCPSet{servers: map[string]*stagedMCP{"app": {cfg: stale, conn: first}}}
	if err := thinker.commitMCP([]MCPServerConfig{cfg}, staged, commit); err != errMCPPlanChanged {
		t.Fatalf("err = %v", err)
	}
	staged.closeAll()
	if !first.closed || len(thinker.mcpServers) != 0 {
		t.Fatal("stale connection leaked or in use")
	}
	// A failed commit leaves the staged connection for the caller to close.
	staged = &stagedMCPSet{servers: map[string]*stagedMCP{"app": {cfg: cfg, conn: second}}}
	if err := thinker.commitMCP([]MCPServerConfig{cfg}, staged, func([]MCPServerConfig) error { return io.ErrShortWrite }); err != io.ErrShortWrite {
		t.Fatalf("err = %v", err)
	}
	staged.closeAll()
	if !second.closed || thinker.registry.Get("app_send") != nil {
		t.Fatal("a failed commit left the replacement behind")
	}
}

func shortRecovery(t *testing.T) {
	t.Helper()
	before := mcpRecoveryFirstDelay
	mcpRecoveryFirstDelay = 20 * time.Millisecond
	t.Cleanup(func() { mcpRecoveryFirstDelay = before })
}

func TestMCPDownAtStartIsConnectedLater(t *testing.T) {
	shortRecovery(t)
	var up atomic.Bool
	upstream, _ := mockToolMCP(t, "send", "Send")
	defer upstream.Close()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !up.Load() {
			http.Error(w, "starting", http.StatusServiceUnavailable)
			return
		}
		upstream.Config.Handler.ServeHTTP(w, r)
	}))
	defer server.Close()
	api, thinker := mcpTestThinker(MCPServerConfig{Name: "app", URL: server.URL + "/mcp", Transport: "http"})
	runLoop(t, thinker)

	missing := func() []missingMCPStatus {
		w := httptest.NewRecorder()
		api.status(w, httptest.NewRequest("GET", "/status", nil))
		var body struct {
			Missing []missingMCPStatus `json:"mcp_unavailable"`
		}
		_ = json.Unmarshal(w.Body.Bytes(), &body)
		return body.Missing
	}
	eventually(t, "a failed attempt in /status", func() bool {
		m := missing()
		return len(m) == 1 && m[0].Name == "app" && m[0].Attempts > 0 && strings.Contains(m[0].LastError, "503")
	})
	up.Store(true)
	eventually(t, "the tools to arrive", func() bool { return thinker.registry.Get("app_send") != nil && len(missing()) == 0 })
	if err := thinker.mutateRuntime(func() error {
		if len(thinker.mcpServers) != 1 {
			return fmt.Errorf("live connections = %d", len(thinker.mcpServers))
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
}

func TestMCPRecoveryStopsWithTheConfigurationAndTheAgent(t *testing.T) {
	shortRecovery(t)
	var requests atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		http.Error(w, "down", http.StatusServiceUnavailable)
	}))
	defer server.Close()
	quiet := func(what string) {
		t.Helper()
		time.Sleep(50 * time.Millisecond) // an attempt under way ends
		before := requests.Load()
		time.Sleep(400 * time.Millisecond)
		if after := requests.Load(); after != before {
			t.Fatalf("%d more attempts after %s", after-before, what)
		}
	}
	cfg := MCPServerConfig{Name: "app", URL: server.URL + "/mcp", Transport: "http"}
	api, removed := mcpTestThinker(cfg)
	runLoop(t, removed)
	eventually(t, "a first attempt", func() bool { return requests.Load() > 0 })
	if w := putMCP(context.Background(), api); w.Code != http.StatusOK {
		t.Fatalf("remove: %d %s", w.Code, w.Body)
	}
	quiet("the server was removed")

	_, stopped := mcpTestThinker(cfg)
	stopped.trackMissingMCP(nil)
	before := requests.Load()
	eventually(t, "a first attempt", func() bool { return requests.Load() > before })
	close(stopped.quit)
	quiet("shutdown")
}

func eventually(t *testing.T, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(10 * time.Second); !ok(); time.Sleep(10 * time.Millisecond) {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
	}
}
