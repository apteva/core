package core

import (
	"context"
	"os"
	"strings"
	"testing"
	"time"
)

// TestIntegration_AptevaModelsLive runs the provider against a real Apteva
// Models service: a plain answer, then a tool call, which is what an agent
// needs from it.
//
//	RUN_APTEVA_MODELS_LIVE=1 APTEVA_MODELS_API_KEY=… APTEVA_MODELS_BASE_URL=… go test -run TestIntegration_AptevaModelsLive
func TestIntegration_AptevaModelsLive(t *testing.T) {
	if testing.Short() || os.Getenv("RUN_APTEVA_MODELS_LIVE") != "1" {
		t.Skip("set RUN_APTEVA_MODELS_LIVE=1 with APTEVA_MODELS_API_KEY (and APTEVA_MODELS_BASE_URL) to run")
	}
	provider := createProviderByName("apteva-models")
	if provider == nil {
		t.Fatal("APTEVA_MODELS_API_KEY is not set")
	}
	model := provider.Models()[ModelLarge]
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	answer, err := provider.Chat(ctx, []Message{
		{Role: "system", Content: "Follow the instruction exactly."},
		{Role: "user", Content: "Reply with exactly: APTEVA_MODELS_OK"},
	}, model, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	t.Logf("model=%s answer=%q prompt_tokens=%d", model, answer.Text, answer.Usage.PromptTokens)
	if !strings.Contains(answer.Text, "APTEVA_MODELS_OK") {
		t.Fatalf("answer = %q", answer.Text)
	}

	tool := NativeTool{Name: "get_order_status", Description: "Look up the status of an order by its number.",
		Parameters: map[string]any{"type": "object", "properties": map[string]any{"order": map[string]any{"type": "string"}}, "required": []string{"order"}}}
	called, err := provider.Chat(ctx, []Message{
		{Role: "system", Content: "Use the tools you are given to answer."},
		{Role: "user", Content: "What is the status of order A-1042?"},
	}, model, []NativeTool{tool}, nil, nil, nil)
	if err != nil {
		t.Fatalf("chat with a tool: %v", err)
	}
	t.Logf("tool calls=%d text=%q", len(called.ToolCalls), called.Text)
	if len(called.ToolCalls) != 1 || called.ToolCalls[0].Name != "get_order_status" || called.ToolCalls[0].Args["order"] != "A-1042" {
		t.Fatalf("want one get_order_status call for A-1042, got %+v", called.ToolCalls)
	}
}
