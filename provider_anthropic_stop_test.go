package core

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func anthropicEvents(stopReason string, blocks ...string) []string {
	out := []string{`{"type":"message_start","message":{"usage":{"input_tokens":1000,"output_tokens":1}}}`}
	out = append(out, blocks...)
	return append(out,
		`{"type":"message_delta","delta":{"stop_reason":"`+stopReason+`"},"usage":{"output_tokens":20}}`,
		`{"type":"message_stop"}`)
}

func anthropicTextBlock(text string) string {
	return `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}` + "\n\ndata: " +
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"` + text + `"}}` + "\n\ndata: " +
		`{"type":"content_block_stop","index":0}`
}

func anthropicToolBlock(partialJSON string) string {
	delta := ""
	if partialJSON != "" {
		quoted, _ := json.Marshal(partialJSON)
		delta = "\n\ndata: " + `{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":` + string(quoted) + `}}`
	}
	return `{"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"delete_all","input":{}}}` + delta +
		"\n\ndata: " + `{"type":"content_block_stop","index":1}`
}

func TestAnthropicMaxTokensNeverRunsTheToolCall(t *testing.T) {
	for name, input := range map[string]string{"no input yet": "", "half the input": `{"scope":"a`, "all the input": `{"scope":"all"}`} {
		t.Run(name, func(t *testing.T) {
			var script streamScript
			p := &AnthropicProvider{apiKey: "test", url: script.serve(t, anthropicEvents("max_tokens", anthropicTextBlock("Deleting."), anthropicToolBlock(input)))}
			resp, err := p.Chat(context.Background(), stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
			var cut *outputTruncatedError
			if !errors.As(err, &cut) || len(resp.ToolCalls) != 0 || len(cut.Partial.ToolCalls) != 0 {
				t.Fatalf("resp=%+v err=%v", resp, err)
			}
			if cut.Partial.Text != "Deleting." || len(cut.Tools) != 1 || cut.Tools[0] != "delete_all" || cut.RaisedLimit != 64000 {
				t.Fatalf("cut=%+v", cut)
			}
		})
	}
}

// A tool that takes no input still runs when the model stopped to call it.
func TestAnthropicToolWithoutInputStillRuns(t *testing.T) {
	var script streamScript
	p := &AnthropicProvider{apiKey: "test", url: script.serve(t, anthropicEvents("tool_use", anthropicToolBlock("")))}
	resp, err := p.Chat(context.Background(), stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
	if err != nil || len(resp.ToolCalls) != 1 || string(resp.ToolCalls[0].CanonicalArgs) != "{}" {
		t.Fatalf("resp=%+v err=%v", resp, err)
	}
}

func TestTruncatedAnswerIsContinued(t *testing.T) {
	var script streamScript
	provider := &AnthropicProvider{apiKey: "test", models: map[ModelTier]string{ModelLarge: "claude-opus-5-5"}}
	provider.url = script.serve(t,
		anthropicEvents("max_tokens", anthropicTextBlock("one two ")),
		anthropicEvents("end_turn", anthropicTextBlock("three")))
	thinker := retryTestThinker(provider)
	resp, err := thinker.callLLMWithRetry(context.Background())
	if err != nil || resp.Text != "one two three" || resp.Truncated != "" {
		t.Fatalf("resp=%+v err=%v", resp, err)
	}
	if len(script.bodies) != 2 || script.bodies[0]["max_tokens"] != 16384.0 || script.bodies[1]["max_tokens"] != 64000.0 {
		t.Fatalf("requests=%d max_tokens=%v", len(script.bodies), script.bodies)
	}
	messages := script.bodies[1]["messages"].([]any)
	last := messages[len(messages)-1].(map[string]any)
	if last["role"] != "user" || !strings.Contains(script.lastMessages(t, 1), "one two ") || !strings.Contains(script.lastMessages(t, 1), "cut off at the output token limit") {
		t.Fatalf("continuation request=%s", script.lastMessages(t, 1))
	}
	// Both requests are billed, but only the last prompt fills the window.
	if resp.Usage.PromptTokens != 2000 || resp.Usage.CompletionTokens != 40 || resp.Usage.contextTokens() != 1000 {
		t.Fatalf("usage=%+v", resp.Usage)
	}
	if len(thinker.messages) != 2 {
		t.Fatalf("continuation changed the conversation: %+v", thinker.messages)
	}
}

func TestTruncatedToolCallIsMadeAgain(t *testing.T) {
	var script streamScript
	provider := &AnthropicProvider{apiKey: "test"}
	provider.url = script.serve(t,
		anthropicEvents("max_tokens", anthropicToolBlock(`{"scope":"a`)),
		anthropicEvents("tool_use", anthropicToolBlock(`{"scope":"all"}`)))
	resp, err := chatUntilComplete(context.Background(), provider, stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
	if err != nil || len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Args["scope"] != "all" {
		t.Fatalf("resp=%+v err=%v", resp, err)
	}
	if got := script.lastMessages(t, 1); !strings.Contains(got, "delete_all") || !strings.Contains(got, "None of them ran") {
		t.Fatalf("the model was not told: %s", got)
	}
}

func TestTruncationIsBoundedAndSurfaced(t *testing.T) {
	t.Run("text comes back marked", func(t *testing.T) {
		var script streamScript
		p := &AnthropicProvider{apiKey: "test", url: script.serve(t, anthropicEvents("max_tokens", anthropicTextBlock("more ")))}
		resp, err := chatUntilComplete(context.Background(), p, stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
		if err != nil || resp.Truncated != "max_tokens" || resp.Text != strings.Repeat("more ", 4) || len(script.bodies) != 4 {
			t.Fatalf("resp=%+v err=%v requests=%d", resp, err, len(script.bodies))
		}
	})
	t.Run("an unfinished tool call is an error, not retried", func(t *testing.T) {
		var script streamScript
		p := &AnthropicProvider{apiKey: "test", models: map[ModelTier]string{ModelLarge: "claude-opus-5-5"}}
		p.url = script.serve(t, anthropicEvents("max_tokens", anthropicToolBlock(`{"scope":"a`)))
		resp, err := retryTestThinker(p).callLLMWithRetry(context.Background())
		if err == nil || !strings.Contains(err.Error(), "delete_all") || len(resp.ToolCalls) != 0 || len(script.bodies) != 4 {
			t.Fatalf("resp=%+v err=%v requests=%d", resp, err, len(script.bodies))
		}
	})
	t.Run("only thinking gets one larger try", func(t *testing.T) {
		var script streamScript
		thinking := `{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}`
		p := &AnthropicProvider{apiKey: "test", models: map[ModelTier]string{ModelLarge: "claude-opus-5-5"}}
		p.url = script.serve(t, anthropicEvents("max_tokens", thinking))
		_, err := retryTestThinker(p).callLLMWithRetry(context.Background())
		if err == nil || len(script.bodies) != 2 || script.bodies[1]["max_tokens"] != 64000.0 {
			t.Fatalf("err=%v requests=%d", err, len(script.bodies))
		}
		if len(script.bodies[1]["messages"].([]any)) != 1 {
			t.Fatalf("nothing to continue, but the request changed: %s", script.lastMessages(t, 1))
		}
	})
}

func TestAnthropicRefusalIsNotRetried(t *testing.T) {
	var script streamScript
	events := anthropicEvents("refusal", anthropicTextBlock("Sure, first"))
	events[len(events)-2] = `{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber","explanation":"Declined."}},"usage":{"output_tokens":5}}`
	p := &AnthropicProvider{apiKey: "test", models: map[ModelTier]string{ModelLarge: "claude-opus-5-5"}}
	p.url = script.serve(t, events)
	resp, err := retryTestThinker(p).callLLMWithRetry(context.Background())
	var blocked *responseBlockedError
	if !errors.As(err, &blocked) || !strings.Contains(err.Error(), "cyber") || !strings.Contains(err.Error(), "Declined.") {
		t.Fatalf("err=%v", err)
	}
	if resp.Text != "" || len(script.bodies) != 1 {
		t.Fatalf("resp=%+v requests=%d", resp, len(script.bodies))
	}
}

func TestAnthropicContextWindowStopTriggersRecovery(t *testing.T) {
	var script streamScript
	p := &AnthropicProvider{apiKey: "test", url: script.serve(t, anthropicEvents("model_context_window_exceeded", anthropicTextBlock("Half")))}
	resp, err := p.Chat(context.Background(), stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
	if !isContextLengthError(err) || resp.Text != "" {
		t.Fatalf("resp=%+v err=%v", resp, err)
	}
}

func TestAnthropicPauseTurnIsResumed(t *testing.T) {
	var script streamScript
	paused := anthropicEvents("pause_turn",
		anthropicTextBlock("Searching. "),
		`{"type":"content_block_start","index":1,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"web_search","input":{}}}`,
		`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"query\":"}}`,
		`{"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"\"weather\"}"}}`,
		`{"type":"content_block_stop","index":1}`,
		`{"type":"content_block_start","index":2,"content_block":{"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[{"type":"web_search_result","url":"https://example.com","encrypted_content":"enc"}]}}`,
		`{"type":"content_block_stop","index":2}`)
	paused[len(paused)-2] = `{"type":"message_delta","delta":{"stop_reason":"pause_turn","container":{"id":"container_1","expires_at":"2026-12-23T10:00:00Z"}},"usage":{"output_tokens":20}}`
	p := &AnthropicProvider{apiKey: "test", url: script.serve(t, paused, anthropicEvents("end_turn", anthropicTextBlock("Sunny.")))}
	resp, err := p.Chat(context.Background(), stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
	if err != nil || resp.Text != "Searching. Sunny." || resp.ProviderState != nil {
		t.Fatalf("resp=%+v err=%v", resp, err)
	}
	if resp.Usage.CompletionTokens != 40 || resp.Usage.contextTokens() != 1000 {
		t.Fatalf("usage=%+v", resp.Usage)
	}
	if len(script.bodies) != 2 || script.bodies[1]["container"] != "container_1" {
		t.Fatalf("requests=%d container=%v", len(script.bodies), script.bodies[len(script.bodies)-1]["container"])
	}
	messages := script.bodies[1]["messages"].([]any)
	raw, _ := json.Marshal(messages[len(messages)-1])
	want := `{"content":[{"text":"Searching. ","type":"text"},{"id":"srvtoolu_1","input":{"query":"weather"},"name":"web_search","type":"server_tool_use"},{"content":[{"encrypted_content":"enc","type":"web_search_result","url":"https://example.com"}],"tool_use_id":"srvtoolu_1","type":"web_search_tool_result"}],"role":"assistant"}`
	if string(raw) != want {
		t.Fatalf("paused content changed:\n%s\nwant\n%s", raw, want)
	}
}

func TestAnthropicPauseTurnIsBounded(t *testing.T) {
	var script streamScript
	p := &AnthropicProvider{apiKey: "test", url: script.serve(t, anthropicEvents("pause_turn", anthropicTextBlock("Still. ")))}
	_, err := p.Chat(context.Background(), stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "pause_turn") || len(script.bodies) != anthropicMaxPauses+1 {
		t.Fatalf("err=%v requests=%d", err, len(script.bodies))
	}
}

func TestAnthropicReadsCodeExecutionResults(t *testing.T) {
	var script streamScript
	p := &AnthropicProvider{apiKey: "test", url: script.serve(t, anthropicEvents("end_turn",
		`{"type":"content_block_start","index":0,"content_block":{"type":"server_tool_use","id":"srvtoolu_1","name":"bash_code_execution","input":{}}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"content_block_start","index":1,"content_block":{"type":"bash_code_execution_tool_result","tool_use_id":"srvtoolu_1","content":{"type":"bash_code_execution_result","stdout":"42\n","stderr":"warn","return_code":0}}}`,
		`{"type":"content_block_stop","index":1}`,
		anthropicTextBlock("It is 42.")))}
	resp, err := p.Chat(context.Background(), stopTestMessages, "claude-opus-5-5", nil, nil, nil, nil)
	if err != nil || len(resp.ServerResults) != 1 || resp.ServerResults[0].Output != "42\n" || resp.ServerResults[0].Error != "warn" {
		t.Fatalf("results=%+v err=%v", resp.ServerResults, err)
	}
}

func countCacheMarkers(value any) int {
	n := 0
	switch v := value.(type) {
	case map[string]any:
		if _, ok := v["cache_control"]; ok {
			n++
		}
		for _, child := range v {
			n += countCacheMarkers(child)
		}
	case []any:
		for _, child := range v {
			n += countCacheMarkers(child)
		}
	}
	return n
}

func TestAnthropicCachesUpToTheLastToolResult(t *testing.T) {
	call := func(id string) NativeToolCall {
		return NativeToolCall{ID: id, Name: "lookup", Args: map[string]string{}, CanonicalArgs: json.RawMessage(`{}`)}
	}
	messages := []Message{
		{Role: "system", Content: "sys"}, {Role: "user", Content: "go"},
		{Role: "assistant", ToolCalls: []NativeToolCall{call("a"), call("b")}},
		{Role: "user", ToolResults: []ToolResult{{CallID: "a", Content: "1"}, {CallID: "b", Content: "2"}}},
	}
	var script streamScript
	p := &AnthropicProvider{apiKey: "test", url: script.serve(t, anthropicEvents("end_turn", anthropicTextBlock("ok")))}
	tools := []NativeTool{{Name: "lookup", Parameters: map[string]any{"type": "object"}}}
	if _, err := p.Chat(context.Background(), messages, "claude-opus-5-5", tools, nil, nil, nil); err != nil {
		t.Fatal(err)
	}
	sent := script.bodies[0]["messages"].([]any)
	results := sent[len(sent)-1].(map[string]any)["content"].([]any)
	if results[0].(map[string]any)["cache_control"] != nil || results[1].(map[string]any)["cache_control"] == nil {
		t.Fatalf("breakpoint is not on the last tool result: %v", results)
	}
	if got := countCacheMarkers(script.bodies[0]); got != 3 {
		t.Fatalf("cache breakpoints = %d, want 3 (at most 4)", got)
	}
}
