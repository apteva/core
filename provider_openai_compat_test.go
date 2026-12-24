package core

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func TestCompatToolCallsWithoutArgumentsAndOddIndexes(t *testing.T) {
	var script streamScript
	p := &OpenAICompatProvider{name: "test", apiKey: "test", authHeader: "Bearer"}
	p.url = script.serve(t,
		[]string{`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"list","arguments":""}}]}}]}`, `{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`, `[DONE]`},
		[]string{`{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"c2","function":{"name":"read","arguments":"{\"p\":\"x\"}"}}]}}]}`, `{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`, `[DONE]`},
		[]string{`{"choices":[{"delta":{"tool_calls":[{"index":3,"id":"late","function":{"name":"b","arguments":"{}"}},{"index":1,"id":"early","function":{"name":"a","arguments":"{}"}}]}}]}`, `{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`, `[DONE]`})
	var ready []string
	ctx := withToolReadyObserver(context.Background(), func(name, _ string, _ int) { ready = append(ready, name) })
	call := func() []NativeToolCall {
		t.Helper()
		resp, err := p.Chat(ctx, stopTestMessages, "m", nil, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		return resp.ToolCalls
	}
	if calls := call(); len(calls) != 1 || calls[0].Name != "list" || string(calls[0].CanonicalArgs) != "{}" {
		t.Fatalf("no-argument call = %+v", calls)
	}
	if calls := call(); len(calls) != 1 || calls[0].Name != "read" || calls[0].Args["p"] != "x" {
		t.Fatalf("call numbered 1 = %+v", calls)
	}
	if calls := call(); len(calls) != 2 || calls[0].ID != "early" || calls[1].ID != "late" {
		t.Fatalf("sparse calls = %+v", calls)
	}
	if got := strings.Join(ready, ","); got != "list,read,b,a" {
		t.Fatalf("ready = %s", got)
	}
}

func TestCompatLengthAndContentFilter(t *testing.T) {
	length := []string{
		`{"choices":[{"delta":{"content":"one ","tool_calls":[{"index":0,"id":"c1","function":{"name":"write","arguments":"{\"a\":1"}}]}}]}`,
		`{"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}`, `[DONE]`}
	finished := []string{`{"choices":[{"delta":{"content":"two"},"finish_reason":"stop"}]}`, `[DONE]`}

	var script streamScript
	fireworks := NewFireworksProvider("test").(*OpenAICompatProvider)
	fireworks.url = script.serve(t, length, finished)
	resp, err := retryTestThinker(fireworks).callLLMWithRetry(context.Background())
	if err != nil || resp.Text != "one two" || len(resp.ToolCalls) != 0 || len(script.bodies) != 2 {
		t.Fatalf("resp=%+v err=%v requests=%d", resp, err, len(script.bodies))
	}
	if script.bodies[0]["max_tokens"] != 16384.0 || script.bodies[1]["max_tokens"] != 65536.0 {
		t.Fatalf("max_tokens=%v then %v", script.bodies[0]["max_tokens"], script.bodies[1]["max_tokens"])
	}

	var filtered streamScript
	other := &OpenAICompatProvider{name: "venice", apiKey: "test", authHeader: "Bearer", models: map[ModelTier]string{ModelLarge: "m"}}
	other.url = filtered.serve(t, []string{`{"choices":[{"delta":{"content":"no"},"finish_reason":"content_filter"}]}`, `[DONE]`})
	_, err = retryTestThinker(other).callLLMWithRetry(context.Background())
	var blocked *responseBlockedError
	if !errors.As(err, &blocked) || len(filtered.bodies) != 1 {
		t.Fatalf("err=%v requests=%d", err, len(filtered.bodies))
	}
	if _, sent := filtered.bodies[0]["max_tokens"]; sent {
		t.Fatal("max_tokens sent to a provider without a documented low default")
	}
}
