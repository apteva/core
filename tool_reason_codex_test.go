package core

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"
	"time"
)

// TestIntegration_CodexBatchReasons measures how a live model writes _reason
// on a batch of calls to one tool: whether it comes first in each call, and
// whether each reason names the item that call handles.
//
//	RUN_CODEX_REASON_SMOKE=1 go test -v -run TestIntegration_CodexBatchReasons -timeout 10m .
//
// CODEX_REASON_MODEL picks the model (default gpt-6.2-sol) and
// CODEX_REASON_TRIALS the number of runs (default 3). Each call is logged on
// a REASON line and each run on a REASON_RUN line, so two builds of Core can
// be compared.
func TestIntegration_CodexBatchReasons(t *testing.T) {
	if os.Getenv("RUN_CODEX_REASON_SMOKE") != "1" {
		t.Skip("set RUN_CODEX_REASON_SMOKE=1 to run the Codex batch-reason smoke")
	}
	if testing.Short() {
		t.Skip("skipping Codex batch-reason smoke in short mode")
	}
	token := codexAccessTokenForMemorySmoke(t)
	if token == "" {
		t.Skip("OPENAI_CODEX_ACCESS_TOKEN not set and no valid local Codex token")
	}
	model := strings.TrimSpace(os.Getenv("CODEX_REASON_MODEL"))
	if model == "" {
		model = "gpt-6.2-sol"
	}
	trials := 3
	if raw := os.Getenv("CODEX_REASON_TRIALS"); raw != "" {
		fmt.Sscanf(raw, "%d", &trials)
	}

	// Each todo has one word no other todo has, so a reason that names its
	// item can be told from one that only names the kind of item. None of
	// them appears in the rule's own examples, which a model could copy.
	todos := []struct{ id, title, word, date string }{
		{"td_101", "Email landlord about lease", "landlord", "2026-12-01"},
		{"td_102", "Renew domain invoice", "domain", "2026-12-02"},
		{"td_103", "Book dentist appointment", "dentist", "2026-12-03"},
		{"td_104", "Draft quarterly report", "quarterly", "2026-12-04"},
		{"td_105", "Order printer paper", "printer", "2026-12-05"},
		{"td_106", "Review hiring shortlist", "hiring", "2026-12-08"},
		{"td_107", "Send birthday card", "birthday", "2026-12-09"},
		{"td_108", "Update backup script", "backup", "2026-12-10"},
	}
	var request strings.Builder
	request.WriteString("Move each of these todos to its new date. Do them all now, in one go, with the todo tool:\n")
	for _, todo := range todos {
		fmt.Fprintf(&request, "- %s \"%s\" -> %s\n", todo.id, todo.title, todo.date)
	}
	tool := NativeTool{
		Name:        "todos_update",
		Description: "Update one todo: change its due date, title or status.",
		Parameters: copyAndInjectReason(map[string]any{
			"type": "object",
			"properties": map[string]any{
				"id":       map[string]any{"type": "string", "description": "Todo id"},
				"due_date": map[string]any{"type": "string", "description": "New due date, YYYY-MM-DD"},
				"title":    map[string]any{"type": "string"},
				"status":   map[string]any{"type": "string", "enum": []any{"open", "done"}},
			},
			"required":             []any{"id"},
			"additionalProperties": false,
		}),
	}
	provider := NewOpenAICodexProvider(token)
	messages := []Message{
		{Role: "system", Content: buildSystemPrompt("# Role\nKeep the operator's todo list up to date.", NewToolRegistry("test"), "", nil, nil, nil, nil)},
		{Role: "user", Content: request.String()},
	}

	totalCalls, totalFirst, totalNamed, distinctRuns := 0, 0, 0, 0
	for trial := 1; trial <= trials; trial++ {
		ctx, cancel := context.WithTimeout(context.Background(), 150*time.Second)
		response, err := provider.Chat(ctx, messages, model, []NativeTool{tool}, nil, nil, nil)
		cancel()
		if err != nil {
			t.Fatalf("trial %d: %v", trial, err)
		}
		calls, first, named, words := 0, 0, 0, 0
		reasons := map[string]bool{}
		for _, call := range response.ToolCalls {
			if call.Name != tool.Name {
				continue
			}
			calls++
			reason := strings.TrimSpace(call.Args["_reason"])
			reasons[reason] = true
			words += len(strings.Fields(reason))
			isFirst := strings.HasPrefix(strings.TrimLeft(strings.TrimSpace(call.RawArgs), "{ \n\t"), `"_reason"`)
			if isFirst {
				first++
			}
			namesItem := false
			for _, todo := range todos {
				if todo.id == call.Args["id"] && strings.Contains(strings.ToLower(reason), todo.word) {
					namesItem = true
				}
			}
			if namesItem {
				named++
			}
			t.Logf("REASON trial=%d id=%s first=%v names_item=%v reason=%q", trial, call.Args["id"], isFirst, namesItem, reason)
		}
		if calls == 0 {
			// The main prompt sometimes leads a model to decline or delegate.
			// That run says nothing about reasons; record it and go on.
			t.Logf("REASON_RUN model=%s trial=%d calls=0 text=%q", model, trial, truncateStr(response.Text, 120))
			continue
		}
		distinct := len(reasons) == calls
		if distinct {
			distinctRuns++
		}
		t.Logf("REASON_RUN model=%s trial=%d calls=%d first=%d names_item=%d distinct_reasons=%d all_distinct=%v avg_words=%.1f",
			model, trial, calls, first, named, len(reasons), distinct, float64(words)/float64(calls))
		totalCalls, totalFirst, totalNamed = totalCalls+calls, totalFirst+first, totalNamed+named
	}
	t.Logf("REASON_TOTAL model=%s trials=%d calls=%d first=%d names_item=%d runs_all_distinct=%d", model, trials, totalCalls, totalFirst, totalNamed, distinctRuns)
	if totalCalls == 0 {
		t.Fatalf("no %s calls in %d trials", tool.Name, trials)
	}
	// A live model is not exact; fail only when the rule plainly had no effect.
	if totalFirst*2 < totalCalls {
		t.Errorf("_reason was written first on %d of %d calls", totalFirst, totalCalls)
	}
	if totalNamed*2 < totalCalls {
		t.Errorf("the reason named its item on %d of %d calls", totalNamed, totalCalls)
	}
}
