package core

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
)

func TestOpenAIEffortFollowsTheModel(t *testing.T) {
	for _, tc := range []struct {
		provider, model string
		level           ReasoningLevel
		want            string // "" = no reasoning control
	}{
		{"openai", "gpt-5.4-mini", ReasoningMinimal, "low"},
		{"openai", "gpt-5.4-mini", ReasoningNone, "none"},
		{"openai", "gpt-5.4", ReasoningXHigh, "xhigh"},
		{"openai", "gpt-5.4", ReasoningMax, "xhigh"},
		{"openai", "gpt-5", ReasoningMinimal, "minimal"},
		{"openai", "gpt-5-mini", ReasoningNone, "minimal"},
		{"openai", "gpt-5.1", ReasoningXHigh, "high"},
		{"openai", "gpt-5.6", ReasoningMax, "max"},
		{"openai", "gpt-6-astra", ReasoningNone, "low"},
		{"openai", "gpt-6.1-sol", ReasoningMax, "max"},
		{"openai", "o4-mini", ReasoningXHigh, "high"},
		{"openai", "gpt-4.1", ReasoningHigh, ""},
		{"openai-codex", "gpt-5.5", ReasoningMinimal, "low"},
		{"openai-codex", "gpt-6.1-sol", ReasoningNone, "low"},
		{"openai-codex", "gpt-6.1-sol", ReasoningMax, "xhigh"},
	} {
		p := &OpenAINativeProvider{name: tc.provider, reasoning: ReasoningSettings{Level: tc.level}}
		got := ""
		if reasoning := p.requestReasoning(tc.model); reasoning != nil {
			got = reasoning.Effort
			if got == "" {
				t.Errorf("%s: empty effort sent", tc.model)
			}
		}
		if got != tc.want {
			t.Errorf("%s %s %s = %q, want %q", tc.provider, tc.model, tc.level, got, tc.want)
		}
	}
}

func TestOpenAIRejectedReasoningIsDroppedAndRemembered(t *testing.T) {
	var sent []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		reasoning := string(mustJSON(t, body["reasoning"]))
		sent = append(sent, reasoning)
		if strings.Contains(reasoning, "summary") {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"message":"Your organization must be verified to generate reasoning summaries.","param":"reasoning.summary","code":"unsupported_value"}}`)
			return
		}
		if reasoning != "null" {
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `{"error":{"message":"Unsupported value: 'high' is not supported with this model.","param":"reasoning.effort","code":"unsupported_value"}}`)
			return
		}
		writeResponsesStream(w, `{"type":"response.completed","response":{"usage":{}}}`)
	}))
	defer srv.Close()
	p := &OpenAINativeProvider{name: "openai", apiKey: "test", responsesURL: srv.URL}
	for range 2 {
		resp, err := providerWithReasoning(p, ReasoningHigh).Chat(context.Background(), stopTestMessages, "gpt-9", nil, nil, nil, nil)
		if err != nil || resp.EffectiveReasoningEffort != "provider-default" {
			t.Fatalf("resp=%+v err=%v", resp, err)
		}
	}
	want := `{"effort":"high","summary":"auto"} {"effort":"high"} null null`
	if got := strings.Join(sent, " "); got != want {
		t.Fatalf("reasoning sent = %s, want %s", got, want)
	}
}

// Every request runs on a clone, so the refreshed token has to reach the
// provider the next request is cloned from.
func TestCodexRefreshedTokenReachesOtherClones(t *testing.T) {
	var refreshes, rejected atomic.Int32
	mux := http.NewServeMux()
	mux.HandleFunc("/token", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("force") != "1" {
			w.WriteHeader(http.StatusServiceUnavailable) // only a forced refresh works
			return
		}
		refreshes.Add(1)
		_, _ = io.WriteString(w, `{"access_token":"fresh","account_id":"acct-2","base_url":"https://elsewhere.invalid"}`)
	})
	mux.HandleFunc("/responses", func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer fresh" {
			rejected.Add(1)
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		if got := r.Header.Get("ChatGPT-Account-ID"); got != "acct-2" {
			t.Errorf("account = %q", got)
		}
		writeResponsesStream(w, `{"type":"response.completed","response":{"usage":{}}}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	p := NewOpenAICodexProvider("stale").(*OpenAINativeProvider)
	p.responsesURL, p.runtimeTokenURL, p.serverAPIKey = srv.URL+"/responses", srv.URL+"/token", "core-key"
	for i, level := range []ReasoningLevel{ReasoningAuto, ReasoningHigh, ReasoningLow} {
		if _, err := providerWithReasoning(p, level).Chat(context.Background(), stopTestMessages, "gpt-6.1-sol", nil, nil, nil, nil); err != nil {
			t.Fatalf("request %d: %v", i+1, err)
		}
	}
	if refreshes.Load() != 1 || rejected.Load() != 1 {
		t.Fatalf("forced refreshes=%d rejected=%d, want one of each", refreshes.Load(), rejected.Load())
	}
}

func TestCodexRefreshFailureIsReported(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/token" {
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		w.WriteHeader(http.StatusUnauthorized)
		_, _ = io.WriteString(w, "token expired")
	}))
	defer srv.Close()
	p := NewOpenAICodexProvider("stale-secret").(*OpenAINativeProvider)
	p.responsesURL, p.runtimeTokenURL, p.serverAPIKey = srv.URL+"/responses", srv.URL+"/token", "core-secret"
	_, err := p.Chat(context.Background(), stopTestMessages, "gpt-6.1-sol", nil, nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "API error 401: token expired") || !strings.Contains(err.Error(), "refresh failed: HTTP 502") {
		t.Fatalf("err=%v", err)
	}
	if strings.Contains(err.Error(), "secret") {
		t.Fatalf("credentials in error: %v", err)
	}
}

func TestResponsesStateIsKeptPerAccount(t *testing.T) {
	apiKey := &OpenAINativeProvider{name: "openai"}
	codex := &OpenAINativeProvider{name: "openai-codex", forceStoreFalse: true}
	constructed := NewOpenAICodexProvider("t").(*OpenAINativeProvider)
	if codex.responseStateProvider() != constructed.responseStateProvider() {
		t.Fatal("Codex state name depends on how the provider was built")
	}
	stored := func(name string) []Message {
		return []Message{{Role: "assistant", Content: "Reading.", ToolCalls: []NativeToolCall{{ID: "c1", Name: "read", CanonicalArgs: json.RawMessage(`{"p":"x"}`)}},
			ProviderState: &ProviderResponseState{Provider: name, Items: []json.RawMessage{
				json.RawMessage(`{"type":"reasoning","id":"rs_1","encrypted_content":"sealed"}`),
				json.RawMessage(`{"type":"function_call","id":"fc_1","call_id":"c1","name":"read","arguments":"{\"p\":\"x\"}"}`),
			}}}}
	}
	for _, reader := range []*OpenAINativeProvider{apiKey, codex} {
		for _, writer := range []string{apiKey.responseStateProvider(), codex.responseStateProvider(), "openai-responses"} {
			wire := string(mustJSON(t, reader.buildInput(stored(writer))))
			own := writer == reader.responseStateProvider()
			if strings.Contains(wire, "sealed") != own {
				t.Errorf("%s reading %s: %s", reader.name, writer, wire)
			}
			// Whatever is not replayed is rebuilt, never lost.
			if strings.Count(wire, `"call_id":"c1"`) != 1 {
				t.Errorf("%s reading %s lost the call: %s", reader.name, writer, wire)
			}
		}
	}
	legacy := estimatePreparedRequest("openai-codex", "gpt-6.1-sol", stored("openai-responses"), nil)
	own := estimatePreparedRequest("openai-codex", "gpt-6.1-sol", stored(codex.responseStateProvider()), nil)
	if legacy.InputTokens+legacy.OpaqueTokens >= own.InputTokens+own.OpaqueTokens {
		t.Errorf("state that is not sent is still counted: %+v", legacy)
	}
}

func TestAssistantPartsUseOutputText(t *testing.T) {
	image := ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "data:image/png;base64,AA=="}}
	items := (&OpenAINativeProvider{}).buildInput([]Message{
		{Role: "user", Parts: []ContentPart{{Type: "text", Text: "draw"}, image}},
		{Role: "assistant", Parts: []ContentPart{{Type: "text", Text: "Here is the file."}, image}},
	})
	got := ""
	for _, item := range items {
		got += item.Role + ":"
		for _, block := range item.Content.([]oaiContentBlock) {
			got += fmt.Sprintf(" %s", block.Type)
		}
		got += "; "
	}
	if want := "user: input_text input_image; assistant: output_text; user: input_text input_image; "; got != want {
		t.Fatalf("items = %q, want %q", got, want)
	}
}

// A request whose token was rejected may wait behind a routine refresh that
// returns the same token. It still has to force a new one, and a request that
// is cancelled while it waits has to leave.
func TestCodexForcedRefreshAfterRoutineOne(t *testing.T) {
	entered, release := make(chan struct{}), make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("force") == "1" {
			_, _ = io.WriteString(w, `{"access_token":"fresh"}`)
			return
		}
		close(entered)
		<-release
		_, _ = io.WriteString(w, `{"access_token":"stale"}`)
	}))
	defer srv.Close()
	p := NewOpenAICodexProvider("stale").(*OpenAINativeProvider)
	p.runtimeTokenURL, p.serverAPIKey = srv.URL, "core-key"
	done := make(chan error, 2)
	go func() { done <- p.clone().refreshRuntimeToken(context.Background(), false) }()
	<-entered

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if err := p.clone().refreshRuntimeToken(cancelled, true); err != context.Canceled {
		t.Fatalf("cancelled waiter: %v", err)
	}
	go func() { done <- p.clone().refreshRuntimeToken(context.Background(), true) }()
	close(release)
	for range 2 {
		if err := <-done; err != nil {
			t.Fatal(err)
		}
	}
	if p.token() != "fresh" {
		t.Fatalf("token = %q", p.token())
	}
}

func TestResponsesIncompleteIsTypedByReason(t *testing.T) {
	var script streamScript
	p := &OpenAINativeProvider{name: "openai", apiKey: "test"}
	p.responsesURL = script.serve(t, []string{
		`{"type":"response.output_text.delta","delta":"Half"}`,
		`{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"c1","name":"write"}}`,
		`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"a\":"}`,
		`{"type":"response.output_item.done","item":{"type":"function_call","id":"fc_1","call_id":"c1","name":"write","status":"incomplete","arguments":"{\"a\":"}}`,
		`{"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"},"usage":{"input_tokens":7,"output_tokens":3}}}`,
	}, []string{`{"type":"response.incomplete","response":{"incomplete_details":{"reason":"content_filter"}}}`})
	_, err := p.Chat(context.Background(), stopTestMessages, "gpt-5.4-mini", nil, nil, nil, nil)
	var cut *outputTruncatedError
	if !errors.As(err, &cut) || cut.Partial.Text != "Half" || len(cut.Tools) != 1 || cut.Tools[0] != "write" || cut.Partial.Usage.PromptTokens != 7 {
		t.Fatalf("cut=%+v err=%v", cut, err)
	}
	_, err = p.Chat(context.Background(), stopTestMessages, "gpt-5.4-mini", nil, nil, nil, nil)
	var blocked *responseBlockedError
	if !errors.As(err, &blocked) || !permanentProviderError(err) {
		t.Fatalf("err=%v", err)
	}
}
