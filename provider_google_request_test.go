package core

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
)

// googleTransport answers every Gemini call with one stream, or with an error,
// and keeps the last request.
func googleTransport(t *testing.T, events string, fail error) (header func() http.Header, body func() map[string]any) {
	t.Helper()
	original := llmHTTPClient
	t.Cleanup(func() { llmHTTPClient = original })
	var last http.Header
	var sent map[string]any
	llmHTTPClient = &http.Client{Transport: auditRoundTripper(func(r *http.Request) (*http.Response, error) {
		last = r.Header.Clone()
		sent = nil
		if err := json.NewDecoder(r.Body).Decode(&sent); err != nil {
			t.Error(err)
		}
		if fail != nil {
			return nil, fail
		}
		return &http.Response{StatusCode: http.StatusOK, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(events)), Request: r}, nil
	})}
	return func() http.Header { return last }, func() map[string]any { return sent }
}

const googleOKStream = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"OK\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":10,\"candidatesTokenCount\":3,\"thoughtsTokenCount\":40,\"cachedContentTokenCount\":4}}\n\n"

func TestGoogleKeyStaysOutOfErrors(t *testing.T) {
	header, _ := googleTransport(t, "", errors.New("connection reset"))
	_, err := NewGoogleProvider("google-secret").Chat(context.Background(), stopTestMessages, "gemini-3.6-flash", nil, nil, nil, nil)
	if err == nil || strings.Contains(err.Error(), "google-secret") {
		t.Fatalf("err=%v", err)
	}
	if header().Get("x-goog-api-key") != "google-secret" {
		t.Fatal("key not sent in the x-goog-api-key header")
	}
}

func TestGoogleCountsThoughtsAndReportsToolErrors(t *testing.T) {
	_, body := googleTransport(t, googleOKStream, nil)
	messages := []Message{
		{Role: "user", Content: "go"},
		{Role: "assistant", ToolCalls: []NativeToolCall{{ID: "a", Name: "read"}, {ID: "b", Name: "read"}}},
		{Role: "user", ToolResults: []ToolResult{{CallID: "a", ToolName: "read", Content: "fine"}, {CallID: "b", ToolName: "read", Content: "no such file", IsError: true}}},
	}
	resp, err := NewGoogleProvider("k").Chat(context.Background(), messages, "gemini-3.6-flash", nil, nil, nil, nil)
	if err != nil || resp.Usage != (TokenUsage{PromptTokens: 10, CachedTokens: 4, CompletionTokens: 43}) {
		t.Fatalf("usage=%+v err=%v", resp.Usage, err)
	}
	wire := string(mustJSON(t, body()))
	if !strings.Contains(wire, `"response":{"result":"fine"}`) || !strings.Contains(wire, `"response":{"error":"no such file"}`) {
		t.Fatalf("tool results=%s", wire)
	}
}

func TestGoogleReasoningReachesTheRequest(t *testing.T) {
	_, body := googleTransport(t, googleOKStream, nil)
	for _, tc := range []struct {
		model string
		level ReasoningLevel
		want  string // thinkingConfig
	}{
		{"gemini-3.6-flash", ReasoningAuto, `null`},
		{"gemini-3.6-flash", ReasoningNone, `{"thinkingLevel":"MINIMAL"}`},
		{"gemini-3.6-flash", ReasoningXHigh, `{"thinkingLevel":"HIGH"}`},
		{"gemini-3.1-pro-preview", ReasoningMinimal, `{"thinkingLevel":"LOW"}`},
		{"gemini-3.8-flash", ReasoningMinimal, `{"thinkingLevel":"LOW"}`},
		{"gemini-4-neon", ReasoningMax, `{"thinkingLevel":"XHIGH"}`},
		{"gemini-2.5-flash", ReasoningNone, `{"thinkingBudget":0}`},
		{"gemini-2.5-pro", ReasoningNone, `{"thinkingBudget":128}`},
		{"gemini-2.5-pro", ReasoningHigh, `{"thinkingBudget":32768}`},
	} {
		provider := providerWithReasoning(NewGoogleProvider("k"), tc.level).WithBuiltins([]string{})
		resp, err := provider.Chat(context.Background(), stopTestMessages, tc.model, nil, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		got := string(mustJSON(t, body()["generationConfig"].(map[string]any)["thinkingConfig"]))
		if got != tc.want {
			t.Errorf("%s %s: thinkingConfig=%s, want %s", tc.model, tc.level, got, tc.want)
		}
		if resp.RequestedReasoningEffort != tc.level.String() || (tc.want == "null") != (resp.EffectiveReasoningEffort == "provider-default") {
			t.Errorf("%s %s: requested=%s effective=%s", tc.model, tc.level, resp.RequestedReasoningEffort, resp.EffectiveReasoningEffort)
		}
	}
}

func TestGoogleModelOverridesKeepTheirTiers(t *testing.T) {
	p := NewGoogleProvider("k").(*GoogleProvider)
	applyModelOverrides(p, map[string]string{"large": "gemini-3.1-pro-preview"})
	models := p.Models()
	if models[ModelLarge] != "gemini-3.1-pro-preview" || models[ModelMedium] != "gemini-3.6-flash" || models[ModelSmall] != "gemini-3.6-flash" {
		t.Fatalf("known large model changed other tiers: %v", models)
	}
	applyModelOverrides(p, map[string]string{"large": "gemini-9-ultra", "small": "gemini-9-nano"})
	models = p.Models()
	if models[ModelLarge] != "gemini-9-ultra" || models[ModelMedium] != "gemini-3.6-flash" || models[ModelSmall] != "gemini-9-nano" || p.ActiveModel() != "gemini-9-ultra" {
		t.Fatalf("unlisted models ignored: %v active=%s", models, p.ActiveModel())
	}
}

func TestGeminiStopReasons(t *testing.T) {
	stream := func(reason string) string {
		return `data: {"candidates":[{"content":{"parts":[{"text":"Half"},{"functionCall":{"name":"write","args":{}}}]},"finishReason":"` + reason + `"}],"usageMetadata":{"promptTokenCount":5}}` + "\n\n"
	}
	_, err := parseGeminiStream(strings.NewReader(stream("MAX_TOKENS")), nil, nil)
	var cut *outputTruncatedError
	if !errors.As(err, &cut) || cut.Partial.Text != "Half" || len(cut.Partial.ToolCalls) != 0 || len(cut.Tools) != 1 || cut.Partial.Usage.PromptTokens != 5 {
		t.Fatalf("cut=%+v err=%v", cut, err)
	}
	var blocked *responseBlockedError
	if _, err = parseGeminiStream(strings.NewReader(stream("SAFETY")), nil, nil); !errors.As(err, &blocked) {
		t.Fatalf("err=%v", err)
	}
	if _, err = parseGeminiStream(strings.NewReader(`data: {"promptFeedback":{"blockReason":"PROHIBITED_CONTENT"}}`+"\n\n"), nil, nil); !errors.As(err, &blocked) || blocked.Reason != "PROHIBITED_CONTENT" {
		t.Fatalf("err=%v", err)
	}
	if _, err = parseGeminiStream(strings.NewReader(stream("MALFORMED_FUNCTION_CALL")), nil, nil); err == nil || permanentProviderError(err) {
		t.Fatalf("a malformed call can be tried again: %v", err)
	}
}
