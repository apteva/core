package core

import (
	"context"
	"testing"
	"time"
)

func TestAsyncResultDurableBeforeNextInput(t *testing.T) {
	for _, tc := range []struct {
		policy WakeOnResultPolicy
		failed bool
		resume bool
	}{{WakeOnResultOnError, false, false}, {WakeOnResultOnError, true, true}, {WakeOnResultAlways, false, true}} {
		dir := t.TempDir()
		s := NewSession(dir, "main")
		reg := NewToolRegistry("")
		reg.Register(&ToolDef{Name: "notify", WakeOnResult: tc.policy, Handler: func(map[string]string) ToolResponse {
			return ToolResponse{Text: "test outcome", IsError: tc.failed}
		}})
		bus := NewEventBus()
		th := &Thinker{session: s, threadID: "main", bus: bus, sub: bus.Subscribe("main", 10), registry: reg, quit: make(chan struct{})}
		th.initializeToolSlots()
		if err := s.Append(SessionEntry{Role: "assistant", ToolCalls: []NativeToolCall{{ID: "a", Name: "notify"}}}); err != nil {
			t.Fatal(err)
		}
		executeTool(th, toolCall{Name: "notify", NativeID: "a"})
		select {
		case <-th.toolCompleted:
		case <-time.After(3 * time.Second):
			t.Fatal("completion not signaled")
		}
		check := func() {
			t.Helper()
			restarted := NewSession(dir, "main")
			if err := restarted.answerInterruptedCalls(reg); err != nil {
				t.Fatal(err)
			}
			saved, _ := restarted.LoadTail(10)
			if len(saved) != 2 || len(saved[1].ToolResults) != 1 || saved[1].ToolResults[0].IsError != tc.failed || restarted.uncertain("notify", nil) {
				t.Fatalf("bad recovery %+v: %+v", tc, saved)
			}
			if (&Thinker{messages: saved, registry: reg}).turnUnfinished() != tc.resume {
				t.Fatalf("wrong wake for %+v", tc)
			}
		}
		check()
		events := th.gatherTurnInput(time.Second)
		if len(events) != 1 || events[0].ToolResult == nil {
			t.Fatalf("expected one queued result: %+v", events)
		}
		if err := s.appendPendingResults(Message{Role: "user", ToolResults: []ToolResult{*events[0].ToolResult}}, 1); err != nil {
			t.Fatal(err)
		}
		check()
	}
}

func TestInterruptedBatchConfirmsOnlyExactReceipt(t *testing.T) {
	dir := t.TempDir()
	s := NewSession(dir, "worker")
	reg := NewToolRegistry("")
	args := map[string]string{"value": "one", "_reason": "reason"}
	okID := toolReceiptID("worker", "a", "notify", map[string]string{"value": "one"})
	var probes int
	reg.Register(&ToolDef{Name: "notify", MCP: true, WakeOnResult: WakeOnResultOnError, Handler: func(map[string]string) ToolResponse { t.Fatal("replayed"); return ToolResponse{} },
		lookupReceipt: func(ctx context.Context, thread, id string) bool { probes++; return thread == "worker" && id == okID }})
	other := map[string]string{"value": "two"}
	if err := s.Append(SessionEntry{Role: "assistant", ToolCalls: []NativeToolCall{{ID: "a", Name: "notify", Args: args}, {ID: "b", Name: "notify", Args: other}}}); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		s = NewSession(dir, "worker")
		if err := s.answerInterruptedCalls(reg); err != nil {
			t.Fatal(err)
		}
	}
	saved, _ := s.LoadTail(10)
	if probes != 2 || len(saved) != 2 || len(saved[1].ToolResults) != 2 || !saved[1].ToolResults[0].Silent || !saved[1].ToolResults[1].IsError || !s.uncertain("notify", other) || s.uncertain("notify", args) {
		t.Fatalf("misclassified batch: %d probes, %+v", probes, saved)
	}
	if !(&Thinker{messages: saved, registry: reg}).turnUnfinished() {
		t.Fatal("silent result hid interrupted sibling")
	}
}

func TestLostAcknowledgmentWithoutRestart(t *testing.T) {
	for _, confirmed := range []bool{false, true} {
		s := NewSession(t.TempDir(), "main")
		reg := NewToolRegistry("")
		var probes, dispatches int
		reg.Register(&ToolDef{Name: "notify", MCP: true, WakeOnResult: WakeOnResultOnError,
			HandlerContext: func(ctx context.Context, args map[string]string) ToolResponse {
				dispatches++
				if ctx.Value(receiptKey{}) == nil {
					t.Error("receipt missing on dispatch")
				}
				return ToolResponse{Text: interruptedToolResult, IsError: true}
			},
			lookupReceipt: func(ctx context.Context, thread, id string) bool {
				probes++
				return confirmed && id == toolReceiptID("main", "a", "notify", nil)
			},
		})
		bus := NewEventBus()
		th := &Thinker{session: s, threadID: "main", bus: bus, sub: bus.Subscribe("main", 10), registry: reg, quit: make(chan struct{})}
		th.initializeToolSlots()
		for _, id := range []string{"a", "b"} {
			executeTool(th, toolCall{Name: "notify", NativeID: id})
			select {
			case <-th.toolCompleted:
			case <-time.After(3 * time.Second):
				t.Fatal("completion not signaled")
			}
			if confirmed {
				break
			}
		}
		if probes != 1 || dispatches != 1 || s.uncertain("notify", nil) == confirmed || (len(th.drainSilentToolResults()) == 1) != confirmed {
			t.Fatalf("confirmed=%v probes=%d dispatches=%d", confirmed, probes, dispatches)
		}
	}
}
