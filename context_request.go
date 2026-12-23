package core

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"sync"
)

// Estimates are deliberately labelled: serialized bytes are exact, tokens are
// conservative approximations (including opaque state), not tokenizer counts.
type requestBudget struct {
	Provider            string `json:"provider"`
	Model               string `json:"model"`
	Stage               string `json:"stage"`
	Fingerprint         string `json:"request_fingerprint"`
	SerializedBytes     int    `json:"serialized_bytes"`
	SystemTokens        int    `json:"system_tokens_est"`
	ConversationTokens  int    `json:"conversation_tokens_est"`
	ToolTokens          int    `json:"tool_tokens_est"`
	ImageTokens         int    `json:"image_tokens_est"`
	OpaqueTokens        int    `json:"opaque_tokens_est"`
	InputTokens         int    `json:"input_tokens_est"`
	ReservedOutput      int    `json:"reserved_output_tokens"`
	ContextWindow       int    `json:"context_window"`
	ContextWindowSource string `json:"context_window_source"`
	InputBudget         int    `json:"input_budget"`
	OverBudget          bool   `json:"over_budget"`
	CacheKeyHash        string `json:"cache_key_hash,omitempty"`
}

type contextBudgetError struct{ Budget requestBudget }

func (e *contextBudgetError) Error() string {
	return fmt.Sprintf("context_length_exceeded: estimated input %d exceeds safe input budget %d (window %d, reserved output %d, stage %s)", e.Budget.InputTokens, e.Budget.InputBudget, e.Budget.ContextWindow, e.Budget.ReservedOutput, e.Budget.Stage)
}

type contextManagementError struct{ Cause error }

func (e *contextManagementError) Error() string {
	return "context_management_failed: " + e.Cause.Error()
}
func (e *contextManagementError) Unwrap() error { return e.Cause }
func isContextLengthError(err error) bool {
	if err == nil {
		return false
	}
	var budget *contextBudgetError
	if errors.As(err, &budget) {
		return true
	}
	s := strings.ToLower(err.Error())
	for _, needle := range contextLengthNeedles {
		if strings.Contains(s, needle) {
			return true
		}
	}
	return geminiInputTooLong.MatchString(s)
}

// contextLengthNeedles are the providers' own words for a request that does
// not fit the model, in lower case.
var contextLengthNeedles = []string{
	"context_length_exceeded", "maximum context length", "exceeds the context window", "prompt is too long",
	"input is too long", "input token count exceeds", "request too large for model",
	"model_context_window_exceeded", // Anthropic stop reason
	"input token length too long",   // Kimi
	"exceeded model token limit",    // Kimi and Kimi Code
	"prompt too long", "prompt 超长",  // GLM, error code 1261
}

// Gemini puts the count inside the sentence: "The input token count (1234567)
// exceeds the maximum number of tokens allowed (1048576)."
var geminiInputTooLong = regexp.MustCompile(`input token count\s*\(?[\d,]*\)?\s*exceeds the maximum`)

func providerExecutionFailureReason(err error) string {
	var invalid *toolNameError
	if errors.As(err, &invalid) {
		return err.Error()
	}
	var management *contextManagementError
	if errors.As(err, &management) || isContextLengthError(err) {
		return "context_management_failed: " + err.Error()
	}
	if errors.Is(err, ErrProviderUnavailable) {
		return "provider_unavailable: " + err.Error()
	}
	return "provider_retry_budget_exhausted: " + err.Error()
}

func (b *requestBudget) finish(output int) {
	b.ContextWindow = ModelEffectiveContextWindow(b.Model)
	b.ContextWindowSource = "model_capabilities"
	if caps, ok := capabilitiesForModel(b.Model); !ok || caps.ContextWindow <= 0 {
		b.ContextWindowSource = "static_model_table"
	}
	if b.ContextWindow <= 0 {
		b.ContextWindow = contextPressureCharFallback / 4
		b.ContextWindowSource = "unknown_model_default"
		warnUnknownContextWindow(b.Provider, b.Model)
	}
	if output <= 0 {
		output = 16384
	}
	b.ReservedOutput = output
	b.InputBudget = b.ContextWindow - output - b.ContextWindow/10
	if b.InputBudget < 0 {
		b.InputBudget = 0
	}
	b.InputTokens = b.SystemTokens + b.ConversationTokens + b.ToolTokens + b.ImageTokens + b.OpaqueTokens
	b.OverBudget = b.InputTokens > b.InputBudget
}

// unknownWindowModels holds the models already reported as having no known
// context window, so each is logged once rather than on every request.
var unknownWindowModels sync.Map

func warnUnknownContextWindow(provider, model string) {
	if _, seen := unknownWindowModels.LoadOrStore(model, true); seen {
		return
	}
	logMsg("CONTEXT", fmt.Sprintf("no context window known for model %q (provider %s); budgeting with the %d-token default", model, provider, contextPressureCharFallback/4))
}

func requestFingerprint(body []byte) string {
	sum := sha256.Sum256(body)
	return hex.EncodeToString(sum[:])
}
func estimatePreparedRequest(provider, model string, messages []Message, tools []NativeTool) requestBudget {
	if provider == "anthropic" {
		// Other providers' state and reasoning replay are not part of
		// Anthropic's wire representation. Do not reject fallback for bytes it
		// never sends; its own thinking-block state is sent and counted.
		messages = cloneMessages(messages)
		for i := range messages {
			if messages[i].ProviderState != nil && messages[i].ProviderState.Provider != "anthropic" {
				messages[i].ProviderState = nil
			}
			messages[i].Reasoning = ""
		}
	}
	// No provider sends state stored under the old shared OpenAI name.
	for i := range messages {
		if state := messages[i].ProviderState; state != nil && state.Provider == legacyOpenAIResponsesStateProvider {
			messages = append([]Message(nil), messages...)
			for j := i; j < len(messages); j++ {
				if state := messages[j].ProviderState; state != nil && state.Provider == legacyOpenAIResponsesStateProvider {
					messages[j].ProviderState = nil
				}
			}
			break
		}
	}
	b := requestBudget{Provider: provider, Model: model, Stage: "prepared"}
	for _, msg := range messages {
		n := estimatedContextTokens([]Message{msg}) + 8
		if msg.Role == "system" {
			b.SystemTokens += n
		} else {
			b.ConversationTokens += n
		}
	}
	rawTools, _ := json.Marshal(tools)
	b.ToolTokens = (len(rawTools) + 3) / 4
	raw, _ := json.Marshal(struct {
		Messages []Message
		Tools    []NativeTool
	}{messages, tools})
	b.SerializedBytes = len(raw)
	b.Fingerprint = requestFingerprint(raw)
	reserve := 16384
	if provider == "anthropic" {
		reserve = (&AnthropicProvider{}).outputTokenLimit(model)
	}
	b.finish(reserve)
	return b
}

type requestObserverKey struct{}
type requestObserver func(requestBudget)

// The adapter calls this on the exact bytes immediately before HTTP submission,
// after schemas, provider state, images and provider-specific options are added.
func observeProviderRequest(ctx context.Context, provider, model string, body []byte) error {
	var root map[string]any
	if err := json.Unmarshal(body, &root); err != nil {
		return err
	}
	if err := validateWireToolNames(root, "history"); err != nil {
		return err
	}
	observer, ok := ctx.Value(requestObserverKey{}).(requestObserver)
	if !ok {
		return nil
	}

	b := requestBudget{Provider: provider, Model: model, Stage: "serialized", SerializedBytes: len(body), Fingerprint: requestFingerprint(body)}
	if key, ok := root["prompt_cache_key"].(string); ok && key != "" {
		b.CacheKeyHash = promptCacheShortHash([]byte(key))
	}
	// Walk provider structures rather than dividing base64 media bytes by four.
	// A base64 string inside ordinary tool arguments IS text and is counted.
	var walk func(any) int
	walk = func(v any) int {
		switch x := v.(type) {
		case string:
			return (len(x) + 3) / 4
		case []any:
			n := 0
			for _, item := range x {
				n += walk(item)
			}
			return n
		case map[string]any:
			role, _ := x["role"].(string)
			if role == "system" || role == "developer" {
				b.SystemTokens += walk(x["content"]) + 4
				return 0
			}
			typ, _ := x["type"].(string)
			if typ == "input_image" || typ == "image_url" || typ == "image" {
				imageTokens := defaultImageTokenEstimate
				url, _ := x["image_url"].(string)
				if im, ok := x["image_url"].(map[string]any); ok {
					url, _ = im["url"].(string)
				}
				if data, ok := decodeImageDataURL(url); ok {
					imageTokens = estimateImageTokens(data)
				}
				b.ImageTokens += imageTokens
				return 0
			}
			if inline, ok := x["inlineData"].(map[string]any); ok {
				mime, _ := inline["mimeType"].(string)
				if strings.HasPrefix(mime, "image/") {
					b.ImageTokens += defaultImageTokenEstimate
					return 0
				}
			}
			n := 4
			for k, val := range x {
				if k == "encrypted_content" {
					b.OpaqueTokens += walk(val)
					continue
				}
				n += walk(val) + 1
			}
			return n
		default:
			return 1
		}
	}
	b.SystemTokens = walk(root["instructions"]) + walk(root["system"]) + walk(root["systemInstruction"])
	b.ToolTokens = walk(root["tools"])
	for _, key := range []string{"input", "messages", "contents"} {
		b.ConversationTokens += walk(root[key])
	}
	reserve := 0
	for _, key := range []string{"max_tokens", "max_output_tokens", "max_completion_tokens"} {
		if n, ok := root[key].(float64); ok && int(n) > reserve {
			reserve = int(n)
		}
	}
	if cfg, ok := root["generationConfig"].(map[string]any); ok {
		if n, ok := cfg["maxOutputTokens"].(float64); ok {
			reserve = int(n)
		}
	}
	b.finish(reserve)
	observer(b)
	if b.OverBudget {
		return &contextBudgetError{Budget: b}
	}
	return nil
}

// Preserve both causal identities; errors.As/Is must see primary AND fallback.
// providerAttempt is one provider's part in a request that no provider
// answered: the error it returned, or why it was not called.
type providerAttempt struct {
	Provider string
	Role     string // "primary" or "fallback"
	Err      error
}

// providerChainError names every provider a request went through, in order,
// so one error says why each of them did not answer.
type providerChainError struct{ Attempts []providerAttempt }

func (e *providerChainError) Error() string {
	parts := make([]string, 0, len(e.Attempts))
	for _, attempt := range e.Attempts {
		parts = append(parts, fmt.Sprintf("%s %s: %v", attempt.Role, attempt.Provider, attempt.Err))
	}
	return fmt.Sprintf("no provider answered (%d tried or skipped): %s", len(e.Attempts), strings.Join(parts, "; "))
}
func (e *providerChainError) Unwrap() []error {
	out := make([]error, 0, len(e.Attempts))
	for _, attempt := range e.Attempts {
		out = append(out, attempt.Err)
	}
	return out
}
