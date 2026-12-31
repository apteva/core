package core

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestTurnRetainedUntilQueuedToolReturns(t *testing.T) {
	t.Setenv("APTEVA_TURN_DIR", t.TempDir())
	t.Setenv("APTEVA_TURN_LIMIT", "1")
	first, err := acquireProjectTurn(t.Context(), nil)
	if err != nil {
		t.Fatal(err)
	}
	queued := first.retain()
	first.release()
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	if _, err := acquireProjectTurn(ctx, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
	queued.release()
	retry, stop := context.WithTimeout(t.Context(), time.Second)
	defer stop()
	next, err := acquireProjectTurn(retry, nil)
	if err != nil {
		t.Fatal(err)
	}
	next.release()
}

func TestInterruptedHTTPWriteIsUncertain(t *testing.T) {
	endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, _, err := w.(http.Hijacker).Hijack()
		if err != nil {
			t.Error(err)
			return
		}
		conn.Close()
	}))
	defer endpoint.Close()
	client := &MCPHTTPServer{client: endpoint.Client(), url: endpoint.URL}
	_, err := client.CallTool("print", map[string]string{"label": "A"})
	if err == nil || !strings.Contains(err.Error(), "unknown") {
		t.Fatalf("missing warning: %v", err)
	}
}

func TestRestartBlocksIdenticalSideEffect(t *testing.T) {
	dir := t.TempDir()
	s := NewSession(dir, "main")
	call := NativeToolCall{ID: "first", Name: "print", Args: map[string]string{"label": "A", "_reason": "first"}}
	if err := s.Append(SessionEntry{Role: "assistant", ToolCalls: []NativeToolCall{call}}); err != nil {
		t.Fatal(err)
	}
	if err := s.answerInterruptedCalls(nil); err != nil {
		t.Fatal(err)
	}
	restarted := NewSession(dir, "main")
	if !restarted.uncertain("print", map[string]string{"label": "A", "_reason": "again"}) {
		t.Fatal("repeat allowed")
	}
	if restarted.uncertain("print", map[string]string{"label": "B"}) || NewSession(dir, "other").uncertain("print", call.Args) {
		t.Fatal("hold escaped its scope")
	}
}

func TestConversationNativeBoundaries(t *testing.T) {
	for _, id := range []string{"talk-customer", "system-work-job"} {
		t.Run(id, func(t *testing.T) {
			registry := NewToolRegistry("")
			registry.Register(&ToolDef{Name: "service_reply", MCP: true, MCPServer: "service", MCPLocalName: "reply"})
			tools := map[string]bool{"send": true, "history_search": true, "spawn": true, "evolve": true, "service_reply": true}
			th := &Thinker{threadID: id, registry: registry, toolAllowlist: tools}
			for name := range tools {
				if name != "service_reply" && th.toolAuthorized(name) {
					t.Errorf("permitted %s", name)
				}
			}
			if (&ThreadManager{}).ValidateAgentTarget(id) == nil {
				t.Fatal("native send entered a managed thread")
			}
			isolateThreadTools(tools, registry)
			if len(tools) != 3 || !tools["pace"] || !tools["search_tools"] || !th.modelToolCallable("service_reply", tools) {
				t.Fatalf("unexpected prompt-only grants: %v", tools)
			}
		})
	}
}

func TestOpenMCPInputsKeepTypesAndIdentity(t *testing.T) {
	ctx := context.WithValue(t.Context(), canonicalInput{}, []byte(`{"count":500,"id":"005","_apteva_caller_thread":false}`))
	v := mcpArguments(ctx, map[string]string{"count": "500", "id": "005", "_apteva_caller_thread": "main"}, nil)
	if v["count"] != float64(500) || v["id"] != "005" || v["_apteva_caller_thread"] != "main" {
		t.Fatal(v)
	}
}
