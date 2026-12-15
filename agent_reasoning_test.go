package core

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
)

func TestAgentReasoningLiveInheritanceAndPersistence(t *testing.T) {
	api, main := newTestAPI()
	main.config.path = filepath.Join(t.TempDir(), "config.json")
	worker := &Thinker{config: main.config, agentReasoning: ReasoningHigh}
	explicit := &Thinker{config: main.config, baselineReasoning: ReasoningLow, agentReasoning: ReasoningLow}
	put := func(body string, code int) {
		t.Helper()
		rec := httptest.NewRecorder()
		api.config(rec, httptest.NewRequest(http.MethodPut, "/config", strings.NewReader(body)))
		if rec.Code != code {
			t.Fatalf("update %s: %d %s", body, rec.Code, rec.Body.String())
		}
	}
	if main.effectiveReasoningLevel() != ReasoningAuto || worker.effectiveReasoningLevel() != ReasoningHigh {
		t.Fatal("auto must preserve agent choice")
	}
	put(`{"reasoning":"medium"}`, 200)
	put(`{"reasoning":"unknown"}`, 400)
	put(`{"directive":"new directive"}`, 200)
	if main.effectiveReasoningLevel() != ReasoningMedium || worker.effectiveReasoningLevel() != ReasoningMedium || explicit.effectiveReasoningLevel() != ReasoningLow {
		t.Fatal("reasoning inheritance")
	}
	reloaded := &Config{path: main.config.path}
	if err := reloaded.load(); err != nil || reloaded.GetReasoning() != ReasoningMedium {
		t.Fatalf("reload: %v %v", reloaded.GetReasoning(), err)
	}
	rec := httptest.NewRecorder()
	api.config(rec, httptest.NewRequest("GET", "/config", nil))
	var result map[string]any
	if json.Unmarshal(rec.Body.Bytes(), &result) != nil || result["reasoning"] != "medium" {
		t.Fatal("saved setting missing")
	}
	put(`{"reasoning":"auto"}`, 200)
	if worker.effectiveReasoningLevel() != ReasoningHigh || main.effectiveReasoningLevel() != ReasoningAuto {
		t.Fatal("reset must restore agent choice")
	}
}

func TestAgentReasoningCodexRequest(t *testing.T) {
	const model = "gpt-6.3-astra"
	sent := make(chan string, 1)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Reasoning struct {
				Effort string `json:"effort"`
			} `json:"reasoning"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		sent <- body.Reasoning.Effort
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"ok\"}\n\ndata: {\"type\":\"response.completed\"}\n\ndata: [DONE]\n\n")
	}))
	defer srv.Close()
	caps := ModelCapabilities{DefaultReasoningLevel: "medium"}
	for _, effort := range []string{"low", "medium", "high", "xhigh", "max", "ultra", "persistent"} {
		caps.SupportedReasoningLevels = append(caps.SupportedReasoningLevels, ModelReasoningCapability{Effort: effort})
	}
	p := &OpenAINativeProvider{name: "openai-codex", apiKey: "test", responsesURL: srv.URL, forceStoreFalse: true, modelCapabilities: map[string]ModelCapabilities{model: caps}}
	for _, effort := range []string{"auto", "medium", "max", "ultra", "persistent"} {
		level, ok := parseReasoningLevel(effort)
		if !ok {
			t.Fatal(effort)
		}
		thinker := &Thinker{config: &Config{Reasoning: level}}
		provider := providerWithReasoning(p, thinker.effectiveReasoningLevel())
		res, err := provider.Chat(context.Background(), []Message{{Role: "user", Content: "hello"}}, model, nil, nil, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		want, effective := effort, effort
		if effort == "auto" {
			want, effective = "", "provider-default"
		}
		if got := <-sent; got != want || res.RequestedReasoningEffort != effort || res.EffectiveReasoningEffort != effective {
			t.Fatalf("requested %s sent %q reported %s / %s", effort, got, res.RequestedReasoningEffort, res.EffectiveReasoningEffort)
		}
	}
}
