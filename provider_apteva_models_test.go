package core

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestAptevaModelsChatURL(t *testing.T) {
	for in, want := range map[string]string{
		"":                                AptevaModelsDefaultBaseURL + "/chat/completions",
		"  ":                              AptevaModelsDefaultBaseURL + "/chat/completions",
		"https://models.example.test/v1":  "https://models.example.test/v1/chat/completions",
		"https://models.example.test/v1/": "https://models.example.test/v1/chat/completions",
		"http://127.0.0.1:9000/v1/chat/completions": "http://127.0.0.1:9000/v1/chat/completions",
	} {
		if got := aptevaModelsChatURL(in); got != want {
			t.Errorf("aptevaModelsChatURL(%q) = %q, want %q", in, got, want)
		}
	}
}

// With only the key set, an agent's request goes to <base>/chat/completions
// with the key as a bearer token and the public model name.
func TestAptevaModelsProviderCallsTheServiceWithTheAccountKey(t *testing.T) {
	var gotPath, gotAuth, gotModel string
	var gotUsage bool
	service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotPath, gotAuth = r.URL.Path, r.Header.Get("Authorization")
		raw, _ := io.ReadAll(r.Body)
		var body struct {
			Model         string `json:"model"`
			StreamOptions struct {
				IncludeUsage bool `json:"include_usage"`
			} `json:"stream_options"`
		}
		_ = json.Unmarshal(raw, &body)
		gotModel = body.Model
		gotUsage = body.StreamOptions.IncludeUsage
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n")
		_, _ = io.WriteString(w, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer service.Close()

	clearProviderEnv(t)
	t.Setenv("APTEVA_MODELS_API_KEY", "apm_test_key")
	t.Setenv("APTEVA_MODELS_BASE_URL", service.URL+"/models/v1/")
	provider := createProviderByName("apteva-models")
	if provider == nil {
		t.Fatal("the provider was not created with its key set")
	}
	if provider.Name() != "apteva-models" {
		t.Fatalf("name = %q", provider.Name())
	}
	models := provider.Models()
	if models[ModelLarge] != "apteva-fast" || models[ModelMedium] != "apteva-fast" || models[ModelSmall] != "apteva-fast" {
		t.Fatalf("default models = %v", models)
	}
	if in, cached, out := provider.CostPer1M(); in != 0 || cached != 0 || out != 0 {
		t.Fatalf("token costs = %v %v %v, want zero: the service bills per call", in, cached, out)
	}

	resp, err := provider.Chat(context.Background(), []Message{{Role: "user", Content: "say hello"}}, models[ModelLarge], nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("chat: %v", err)
	}
	if resp.Text != "hello" {
		t.Fatalf("answer = %q", resp.Text)
	}
	if gotPath != "/models/v1/chat/completions" || gotAuth != "Bearer apm_test_key" || gotModel != "apteva-fast" {
		t.Fatalf("request: path=%q auth=%q model=%q", gotPath, gotAuth, gotModel)
	}
	if !gotUsage {
		t.Fatal("a streamed request must ask for usage (stream_options.include_usage)")
	}
}

// Without the base URL the provider points at Apteva's hosted service.
func TestAptevaModelsProviderDefaultsToTheHostedService(t *testing.T) {
	provider := NewAptevaModelsProvider("apm_test_key", "").(*OpenAICompatProvider)
	if provider.url != AptevaModelsDefaultBaseURL+"/chat/completions" {
		t.Fatalf("url = %q", provider.url)
	}
}

// With no key, choosing the provider names the variable that is missing.
func TestAptevaModelsWithoutAKeyNamesTheMissingVariable(t *testing.T) {
	clearProviderEnv(t)
	if createProviderByName("apteva-models") != nil {
		t.Fatal("the provider was created without a key")
	}
	if missing := missingProviderEnv("apteva-models"); len(missing) != 1 || missing[0] != "APTEVA_MODELS_API_KEY" {
		t.Fatalf("missing = %v", missing)
	}
}

// An account that is out of calls, or a refused key, is an account problem:
// Core stops asking the provider for a while instead of retrying each time.
func TestAptevaModelsRefusalIsAnAccountFailure(t *testing.T) {
	for _, status := range []int{http.StatusPaymentRequired, http.StatusForbidden} {
		service := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = io.WriteString(w, `{"error":{"type":"admission_denied","message":"plan allowance used up"}}`)
		}))
		provider := NewAptevaModelsProvider("apm_test_key", service.URL)
		_, err := provider.Chat(context.Background(), []Message{{Role: "user", Content: "hi"}}, "apteva-fast", nil, nil, nil, nil)
		service.Close()
		if err == nil {
			t.Fatalf("HTTP %d: want an error", status)
		}
		if !strings.Contains(err.Error(), "plan allowance used up") {
			t.Fatalf("HTTP %d: the service's reason is lost: %v", status, err)
		}
		if _, account := providerCredentialFailure(err); !account {
			t.Fatalf("HTTP %d is not treated as an account failure: %v", status, err)
		}
	}
}
