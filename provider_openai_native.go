package core

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// OpenAINativeProvider uses the OpenAI Responses API for web_search,
// code_interpreter, and other OpenAI-specific features.
// For OpenAI-compatible endpoints (Fireworks, Ollama, etc.), use OpenAICompatProvider.
type OpenAINativeProvider struct {
	name                   string
	apiKey                 string
	responsesURL           string
	forceStoreFalse        bool
	sessionProfile         *responsesSessionProviderProfile
	sessionState           *responsesSessionState
	runtimeTokenURL        string
	serverAPIKey           string
	accountID              string
	serviceTier            string
	serviceTierUnsupported *atomic.Bool
	models                 map[ModelTier]string
	modelCapabilities      map[string]ModelCapabilities
	builtinTools           []string
	builtinConfigs         map[string]BuiltinToolConfig
	imageGeneration        *ImageGenerationConfig
	reasoning              ReasoningSettings
	sessionStateMu         sync.Mutex
	cacheStateMu           sync.Mutex
	cacheState             *openAIPromptCacheState
}

func NewOpenAINativeProvider(apiKey string) LLMProvider {
	return &OpenAINativeProvider{
		name:         "openai",
		apiKey:       apiKey,
		responsesURL: "https://api.openai.com/v1/responses",
		models: map[ModelTier]string{
			ModelLarge:  "gpt-5.4-mini",
			ModelMedium: "gpt-5.4-mini",
			ModelSmall:  "gpt-5.4-mini",
		},
	}
}

func NewOpenAICodexProvider(accessToken string) LLMProvider {
	responsesURL := "https://chatgpt.com/backend-api/codex/responses"
	accountID := strings.TrimSpace(os.Getenv("OPENAI_CODEX_ACCOUNT_ID"))
	return &OpenAINativeProvider{
		name:                   "openai-codex",
		apiKey:                 accessToken,
		responsesURL:           responsesURL,
		forceStoreFalse:        true,
		sessionProfile:         &openAICodexSessionProviderProfile,
		runtimeTokenURL:        sessionRuntimeTokenURL("OPENAI_CODEX_PROVIDER_ID"),
		serverAPIKey:           os.Getenv("APTEVA_API_KEY"),
		accountID:              accountID,
		serviceTierUnsupported: &atomic.Bool{},
		models: map[ModelTier]string{
			ModelLarge:  "gpt-6.1-sol",
			ModelMedium: "gpt-6.1-sol",
			ModelSmall:  "gpt-6.1-sol",
		},
	}
}

func (p *OpenAINativeProvider) Name() string {
	if p.name != "" {
		return p.name
	}
	return "openai"
}
func (p *OpenAINativeProvider) Models() map[ModelTier]string { return p.models }
func (p *OpenAINativeProvider) SupportsNativeTools() bool    { return true }
func (p *OpenAINativeProvider) CostPer1M() (float64, float64, float64) {
	if p.sessionProfile != nil && p.sessionProfile.subscriptionBacked || p.Name() == "openai-codex" {
		return 0, 0, 0
	}
	// Default to gpt-5.4-mini pricing
	return 0.75, 0.375, 4.50
}

func (p *OpenAINativeProvider) AvailableBuiltinTools() []BuiltinTool {
	var imageTools []BuiltinTool
	if p.imageGenerationEnabled() {
		imageTools = []BuiltinTool{{Type: "image_generation", Name: "image_generation"}}
	}
	if p.sessionProfile != nil && !p.sessionProfile.advertiseBuiltinTools || p.Name() == "openai-codex" {
		return imageTools
	}
	return append([]BuiltinTool{
		{Type: "code_interpreter", Name: "code_interpreter"},
		{Type: "web_search_preview", Name: "web_search"},
	}, imageTools...)
}

func (p *OpenAINativeProvider) SetBuiltinTools(tools []string) {
	if p.sessionProfile != nil && !p.sessionProfile.allowConfiguredBuiltinTools {
		return
	}
	p.builtinTools = tools
}

func (p *OpenAINativeProvider) WithBuiltins(builtins []string) LLMProvider {
	if builtins == nil {
		return p
	}
	clone := p.clone()
	clone.SetBuiltinTools(builtins)
	clone.builtinConfigs = narrowBuiltinConfigs(clone.builtinConfigs, builtins)
	includeImages := false
	for _, name := range builtins {
		if name == "image_generation" {
			includeImages = true
		}
	}
	if !includeImages && clone.imageGeneration != nil {
		clone.imageGeneration.Enabled = false
	}
	return clone
}

// WithServiceTier returns a provider clone configured with a provider-specific
// request tier. At present only the subscription-backed Codex endpoint accepts
// the priority tier; other providers intentionally keep the field unset.
func (p *OpenAINativeProvider) WithServiceTier(tier string) *OpenAINativeProvider {
	clone := p.clone()
	clone.serviceTier = strings.TrimSpace(strings.ToLower(tier))
	if clone.serviceTierUnsupported == nil {
		clone.serviceTierUnsupported = &atomic.Bool{}
	}
	return clone
}

func normalizeCodexServiceTier(raw string) (string, error) {
	tier := strings.TrimSpace(strings.ToLower(raw))
	switch tier {
	case "":
		return "", nil
	case "priority":
		return tier, nil
	default:
		return "", fmt.Errorf("unsupported service_tier %q for openai-codex (supported: priority)", raw)
	}
}

func (p *OpenAINativeProvider) WithReasoning(settings ReasoningSettings) LLMProvider {
	clone := p.clone()
	clone.reasoning = settings
	return clone
}

func (p *OpenAINativeProvider) clone() *OpenAINativeProvider {
	cacheState := p.promptCacheState()
	return &OpenAINativeProvider{
		name: p.name, apiKey: p.apiKey, responsesURL: p.responsesURL,
		forceStoreFalse: p.forceStoreFalse, sessionProfile: p.sessionProfile,
		sessionState: p.session(), runtimeTokenURL: p.runtimeTokenURL,
		serverAPIKey: p.serverAPIKey, accountID: p.accountID, serviceTier: p.serviceTier,
		serviceTierUnsupported: p.serviceTierUnsupported, models: p.models,
		modelCapabilities: cloneModelCapabilitiesMap(p.modelCapabilities),
		builtinTools:      append([]string(nil), p.builtinTools...), reasoning: p.reasoning,
		imageGeneration: cloneImageGenerationConfig(p.imageGeneration),
		builtinConfigs:  cloneBuiltinConfigs(p.builtinConfigs),
		cacheState:      cacheState,
	}
}

func (p *OpenAINativeProvider) promptCacheState() *openAIPromptCacheState {
	p.cacheStateMu.Lock()
	defer p.cacheStateMu.Unlock()
	if p.cacheState == nil {
		p.cacheState = &openAIPromptCacheState{}
	}
	return p.cacheState
}

func (p *OpenAINativeProvider) token() string {
	return p.currentSessionSnapshot().AccessToken
}

func (p *OpenAINativeProvider) account() string {
	return p.currentSessionSnapshot().AccountID
}

func (p *OpenAINativeProvider) requestReasoning(model string) *oaiReasoning {
	level := normalizeReasoningLevel(p.reasoning.Level)
	summariesSupported := true
	if caps, ok := p.modelCapabilities[model]; ok && caps.SupportsReasoningSummaries != nil {
		summariesSupported = *caps.SupportsReasoningSummaries
	}
	if p.Name() == "openai-codex" && level == ReasoningAuto {
		if summariesSupported {
			return &oaiReasoning{Summary: "auto"}
		}
		return nil
	}
	if p.sessionProfile != nil && level == ReasoningAuto && p.sessionProfile.defaultReasoningEffort != "" {
		effort := p.sessionProfile.defaultReasoningEffort
		if caps, ok := p.modelCapabilities[model]; ok {
			if strings.TrimSpace(caps.DefaultReasoningLevel) != "" {
				effort = caps.DefaultReasoningLevel
			}
			effort = reasoningEffortForCapabilities(caps, effort)
		}
		out := &oaiReasoning{Effort: effort}
		if summariesSupported {
			out.Summary = p.reasoningSummaryMode()
		}
		return out
	}
	if level == ReasoningAuto {
		return nil
	}
	effort := p.requestedReasoningEffort(level, model)
	if caps, ok := p.modelCapabilities[model]; ok {
		effort = reasoningEffortForCapabilities(caps, effort)
	} else {
		effort = modelReasoningEffort(model, effort)
	}
	if effort == "" {
		return nil
	}
	out := &oaiReasoning{Effort: effort}
	if level != ReasoningNone && summariesSupported {
		out.Summary = p.reasoningSummaryMode()
	}
	return out
}

func (p *OpenAINativeProvider) reasoningSummaryMode() string {
	if p.sessionProfile != nil && p.sessionProfile.defaultReasoningSummary != "" {
		return p.sessionProfile.defaultReasoningSummary
	}
	return "auto"
}

func (p *OpenAINativeProvider) requestedReasoningEffort(level ReasoningLevel, model string) string {
	// Session catalogs can advertise newer efforts than the generic
	// Responses API. Never forward an unadvertised extended value.
	if caps, ok := p.modelCapabilities[model]; ok && len(caps.SupportedReasoningLevels) > 0 {
		switch level {
		case ReasoningXHigh, ReasoningMax, ReasoningUltra, ReasoningPersistent:
			return level.String()
		}
	}
	if normalizeReasoningLevel(level) == ReasoningXHigh && p.sessionProfile != nil && p.sessionProfile.allowXHighReasoning {
		return "xhigh"
	}
	return openAIReasoningEffort(level, p.Name(), model)
}

// openAIReasoningEffort maps an agent reasoning level to an effort the model
// accepts, or "" to send no reasoning control: OpenAI rejects a request whose
// effort the model does not know.
func openAIReasoningEffort(level ReasoningLevel, providerName, model string) string {
	level = normalizeReasoningLevel(level)
	if level == ReasoningAuto {
		return ""
	}
	efforts := openAIModelEfforts(model)
	if providerName == "openai-codex" {
		// Codex model catalogs carry their own effort list; this covers a
		// model the catalog did not describe.
		efforts = []string{"none", "low", "medium", "high", "xhigh"}
		if openAIModelVersion(model) >= 6 {
			efforts = efforts[1:]
		}
	}
	if len(efforts) == 0 {
		return ""
	}
	if level == ReasoningMinimal && !slices.Contains(efforts, "minimal") {
		level = ReasoningLow // not "none", the next one down
	}
	caps := ModelCapabilities{}
	for _, effort := range efforts {
		caps.SupportedReasoningLevels = append(caps.SupportedReasoningLevels, ModelReasoningCapability{Effort: effort})
	}
	return reasoningEffortForCapabilities(caps, level.String())
}

// openAIModelVersion reads the version out of a GPT model ID: 5.4 for
// gpt-5.4-mini. It returns 0 for other names.
func openAIModelVersion(model string) float64 {
	rest, ok := strings.CutPrefix(strings.ToLower(strings.TrimSpace(model)), "gpt-")
	if !ok {
		return 0
	}
	number, _, _ := strings.Cut(rest, "-")
	version, err := strconv.ParseFloat(number, 64)
	if err != nil {
		return 0
	}
	return version
}

// openAIModelEfforts lists the reasoning efforts a model accepts on the public
// API, from its model page. It is empty for a model that does not reason.
// https://developers.openai.com/api/docs/guides/reasoning
func openAIModelEfforts(model string) []string {
	model = strings.ToLower(strings.TrimSpace(model))
	switch version := openAIModelVersion(model); {
	case strings.HasPrefix(model, "gpt-3"), strings.HasPrefix(model, "gpt-4"), strings.Contains(model, "chat-latest"):
		return nil
	case version >= 6:
		return []string{"low", "medium", "high", "xhigh", "max"}
	case version >= 5.6:
		return []string{"none", "low", "medium", "high", "xhigh", "max"}
	case version >= 5.2:
		return []string{"none", "low", "medium", "high", "xhigh"}
	case version >= 5.1:
		return []string{"none", "low", "medium", "high"}
	case version >= 5:
		return []string{"minimal", "low", "medium", "high"}
	}
	// o-series and names Core does not know.
	return []string{"low", "medium", "high"}
}

// --- Responses API types ---

type oaiResponsesRequest struct {
	Model                string         `json:"model"`
	ServiceTier          string         `json:"service_tier,omitempty"`
	Instructions         string         `json:"instructions,omitempty"`
	Input                []oaiInputItem `json:"input"`
	Tools                []any          `json:"tools,omitempty"`
	Stream               bool           `json:"stream"`
	Store                *bool          `json:"store,omitempty"`
	Reasoning            *oaiReasoning  `json:"reasoning,omitempty"`
	PromptCacheKey       string         `json:"prompt_cache_key,omitempty"`
	PromptCacheRetention string         `json:"prompt_cache_retention,omitempty"`
	ParallelToolCalls    *bool          `json:"parallel_tool_calls,omitempty"`
	Include              []string       `json:"include,omitempty"`
}

type oaiReasoning struct {
	Summary string `json:"summary,omitempty"`
	Effort  string `json:"effort,omitempty"`
}

// oaiInputItem is a polymorphic input item for the Responses API.
type oaiInputItem struct {
	Raw     json.RawMessage `json:"-"`                 // exact Responses output item replay
	Type    string          `json:"type"`              // "message", "function_call", "function_call_output"
	ID      string          `json:"id,omitempty"`      // for replaying Responses output items
	Status  string          `json:"status,omitempty"`  // for replaying Responses output items
	Role    string          `json:"role,omitempty"`    // for type=message
	Content any             `json:"content,omitempty"` // string or []oaiContentBlock
	Name    string          `json:"name,omitempty"`    // for type=function_call

	// function_call fields
	CallID    string `json:"call_id,omitempty"`
	Output    any    `json:"output,omitempty"`
	Arguments string `json:"arguments,omitempty"` // for type=function_call (JSON string)
}

func (i oaiInputItem) MarshalJSON() ([]byte, error) {
	if len(i.Raw) > 0 {
		if !json.Valid(i.Raw) {
			return nil, fmt.Errorf("invalid raw Responses input item")
		}
		return i.Raw, nil
	}
	type wireItem oaiInputItem
	return json.Marshal(wireItem(i))
}

type oaiContentBlock struct {
	Type     string `json:"type"` // "input_text", "input_image", "input_file"
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"` // data:image/png;base64,...
	Detail   string `json:"detail,omitempty"`    // "high", "low", "auto" — never "original" (not in the schema)
	FileURL  string `json:"file_url,omitempty"`  // URL or data URI for audio/files
}

type oaiFunctionTool struct {
	DeferLoading bool           `json:"defer_loading,omitempty"`
	Type         string         `json:"type"` // "function"
	Name         string         `json:"name"`
	Description  string         `json:"description,omitempty"`
	Parameters   map[string]any `json:"parameters,omitempty"`
	Strict       bool           `json:"strict"`
}

// --- Streaming response types ---

type oaiStreamEvent struct {
	Type     string          `json:"type"`
	Sequence int             `json:"sequence,omitempty"`
	Item     json.RawMessage `json:"item,omitempty"`
	Delta    json.RawMessage `json:"delta,omitempty"`
}

type oaiOutputItem struct {
	Type    string   `json:"type"` // "message", "function_call"
	ID      string   `json:"id,omitempty"`
	Status  string   `json:"status,omitempty"`
	FileRef *FileRef `json:"file_ref,omitempty"` // gateway replaces hosted image bytes with this handle
	Role    string   `json:"role,omitempty"`
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text,omitempty"`
	} `json:"content,omitempty"`

	// function_call fields
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`

	// reasoning fields
	Summary []struct {
		Type string `json:"type"`
		Text string `json:"text,omitempty"`
	} `json:"summary,omitempty"`
	EncryptedContent string `json:"encrypted_content,omitempty"`
}

type oaiUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
	InputDetails struct {
		CachedTokens     int `json:"cached_tokens"`
		CacheWriteTokens int `json:"cache_write_tokens"`
	} `json:"input_tokens_details"`
}

func (u oaiUsage) tokens() TokenUsage {
	return TokenUsage{
		PromptTokens: u.InputTokens, CompletionTokens: u.OutputTokens,
		CachedTokens: u.InputDetails.CachedTokens, CacheWriteTokens: u.InputDetails.CacheWriteTokens,
	}
}

const (
	openAIResponsesStateProvider = "openai-api-responses"
	openAICodexStateProvider     = "openai-codex-responses"
	// Core used to store both under this one name. Reasoning encrypted for one
	// account cannot be read by the other, and nothing says which one wrote an
	// old entry, so those turns are rebuilt from the structured history.
	legacyOpenAIResponsesStateProvider = "openai-responses"
)

func (p *OpenAINativeProvider) Chat(ctx context.Context, messages []Message, model string, tools []NativeTool, onChunk func(string), onThinking func(string), onToolChunk func(string, string, string)) (ChatResponse, error) {
	if p.refreshesBeforeRequest() {
		if err := p.refreshRuntimeToken(ctx, false); err != nil {
			// The token at hand may still work; if not, the 401 below names
			// the refresh problem.
			logMsg("OPENAI-NATIVE", fmt.Sprintf("%s token refresh before request failed: %v", p.Name(), err))
		}
	}
	// Convert messages to Responses API input items
	input := p.buildInput(messages)

	// Convert tools
	apiTools := p.hostedAPITools(ctx, model, p.buildAPITools(model, tools))

	apiTools = append(apiTools, p.configuredOpenAIBuiltins()...)

	reqBody := oaiResponsesRequest{
		Model:  model,
		Input:  input,
		Tools:  apiTools,
		Stream: true,
	}
	reqBody.ServiceTier = p.requestServiceTier()
	reqBody.Reasoning = p.requestReasoning(model)
	if caps, ok := p.modelCapabilities[model]; ok && caps.SupportsParallelToolCalls != nil {
		value := *caps.SupportsParallelToolCalls
		reqBody.ParallelToolCalls = &value
	}
	if p.forceStoreFalse {
		store := false
		reqBody.Store = &store
		reqBody.Instructions = p.instructionsFromMessages(messages)
		// Stateless Responses calls must carry opaque reasoning forward
		// themselves. Request it so completed output items can be replayed
		// exactly with later function outputs.
		reqBody.Include = []string{"reasoning.encrypted_content"}
	}
	stablePrefix := reqBody.Instructions
	if stablePrefix == "" {
		stablePrefix = p.instructionsFromMessages(messages)
	}
	cacheHints := openAIPromptCacheHints{}
	if p.sessionProfile == nil || p.sessionProfile.sendPromptCacheHints {
		scope := openAIPromptCacheScopeFromContext(ctx)
		if scope.Account == "" {
			scope.Account = p.account()
		}
		cacheHints = openAIPromptCacheHintsForScope(p.Name(), model, stablePrefix, apiTools, scope)
	}
	cacheState := p.promptCacheState()
	if !cacheState.enabled() {
		cacheHints = openAIPromptCacheHints{}
	}
	reqBody.PromptCacheKey = cacheHints.Key
	reqBody.PromptCacheRetention = cacheHints.Retention

	cacheState.dropRejectedReasoning(model, &reqBody)

	// Log first tool for debugging
	if len(apiTools) > 0 {
		toolJSON, _ := json.Marshal(apiTools[0])
		logMsg("OPENAI-NATIVE", fmt.Sprintf("model=%s input_items=%d tools=%d first_tool=%s", model, len(input), len(apiTools), string(toolJSON)))
	} else {
		logMsg("OPENAI-NATIVE", fmt.Sprintf("model=%s input_items=%d tools=0", model, len(input)))
	}

	doRequest := func(payload []byte) (*http.Response, error) {
		if err := observeProviderRequest(ctx, p.Name(), model, payload); err != nil {
			return nil, err
		}
		endpoint, err := p.imageResponsesEndpoint(ctx)
		if err != nil {
			return nil, err
		}
		req, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewReader(payload))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer "+p.token())
		if p.imageGenerationEnabled() {
			req.Header.Set("X-Agent-Secret", imageGatewayAgentSecret())
			req.Header.Set("X-Apteva-Caller-Agent", os.Getenv("AGENT_ID"))
			thread, _ := ctx.Value(blobCallerThreadKey{}).(string)
			req.Header.Set("X-Apteva-File-Thread", thread)
			req.Header.Set("X-Apteva-Image-Provider", p.Name())
		}
		if p.sessionProfile != nil && p.sessionProfile.applyRequestHeaders != nil {
			p.sessionProfile.applyRequestHeaders(req.Header, p.currentSessionSnapshot(), model)
		} else if accountID := p.account(); p.Name() == "openai-codex" && accountID != "" {
			req.Header.Set("ChatGPT-Account-ID", accountID)
		}
		if p.sessionProfile != nil && p.sessionProfile.sessionHeader != "" && requestStabilityEnabled("APTEVA_PROVIDER_SESSION_ROUTING") {
			id := providerSessionFromContext(ctx)
			if id == "" {
				id = reqBody.PromptCacheKey
			}
			if id != "" {
				req.Header.Set(p.sessionProfile.sessionHeader, id)
			}
		}
		return tracedProviderHTTP(req)
	}

	stream := func(reader io.Reader) (ChatResponse, error) {
		result, err := p.streamResponseReady(reader, onChunk, onThinking, onToolChunk, toolReadyObserverFromContext(ctx))
		result.RequestedReasoningEffort = p.reasoning.Level.String()
		result.EffectiveReasoningEffort = "provider-default"
		if reqBody.Reasoning != nil && reqBody.Reasoning.Effort != "" {
			result.EffectiveReasoningEffort = reqBody.Reasoning.Effort
		}
		return result, err
	}
	refreshed := false
	var refreshErr error
	for {
		body, err := json.Marshal(reqBody)
		if err != nil {
			return ChatResponse{}, err
		}
		resp, err := doRequest(body)
		if err != nil {
			return ChatResponse{}, err
		}
		if resp.StatusCode == http.StatusOK {
			idleBody := newIdleReader(resp.Body, streamIdleTimeout(), func() {
				logMsg("OPENAI-NATIVE", fmt.Sprintf("stream idle for %s on model=%s", streamIdleTimeout(), model))
			})
			defer idleBody.Close()
			return stream(idleBody)
		}
		raw, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		respBody := string(raw)
		if !refreshed && p.retriesAfterAuthError() && (resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden) {
			refreshed = true
			if refreshErr = p.refreshRuntimeToken(ctx, true); refreshErr == nil {
				continue
			}
		}
		// Each option the endpoint does not take is dropped once.
		dropped := ""
		switch {
		case reqBody.ServiceTier != "" && unsupportedResponsesServiceTier(resp.StatusCode, respBody):
			dropped = "service tier " + reqBody.ServiceTier
			p.disableServiceTier()
			reqBody.ServiceTier = ""
		case reqBody.PromptCacheKey != "" && openAICacheHintsUnsupported(resp.StatusCode, respBody):
			dropped = "cache hints"
			cacheState.disable()
			reqBody.PromptCacheKey = ""
			reqBody.PromptCacheRetention = ""
		case reqBody.Reasoning != nil && reqBody.Reasoning.Summary != "" && openAIReasoningOptionRejected(resp.StatusCode, respBody, "summar"):
			dropped = "reasoning summary"
			cacheState.rejectReasoning(model, *reqBody.Reasoning, &oaiReasoning{Effort: reqBody.Reasoning.Effort})
			cacheState.dropRejectedReasoning(model, &reqBody)
		case reqBody.Reasoning != nil && openAIReasoningOptionRejected(resp.StatusCode, respBody, "effort"):
			dropped = "reasoning effort " + reqBody.Reasoning.Effort
			cacheState.rejectReasoning(model, *reqBody.Reasoning, nil)
			reqBody.Reasoning = nil
		}
		if dropped != "" {
			logMsg("OPENAI-NATIVE", fmt.Sprintf("%s unsupported, retrying without it: %d %s", dropped, resp.StatusCode, respBody))
			refreshed = false
			continue
		}
		logMsg("OPENAI-NATIVE", fmt.Sprintf("ERROR %d: %s", resp.StatusCode, respBody))
		apiErr := fmt.Errorf("OpenAI Responses API error %d: %s", resp.StatusCode, respBody)
		if refreshErr != nil {
			apiErr = fmt.Errorf("%w (token refresh failed: %v)", apiErr, refreshErr)
		}
		return ChatResponse{}, apiErr
	}
}

// openAIReasoningOptionRejected reports a client error about one reasoning
// option. OpenAI names it as reasoning.effort or reasoning.summary.
func openAIReasoningOptionRejected(status int, body, option string) bool {
	if status != http.StatusBadRequest && status != http.StatusUnprocessableEntity {
		return false
	}
	body = strings.ToLower(body)
	for _, name := range []string{"reasoning." + option, "reasoning_" + option, "reasoning " + option} {
		if strings.Contains(body, name) {
			return true
		}
	}
	return option == "effort" && strings.Contains(body, "'reasoning'")
}

func (p *OpenAINativeProvider) buildAPITools(_ string, tools []NativeTool) []any {
	var apiTools []any
	for _, t := range tools {
		parameters := t.Parameters
		if p.sessionProfile != nil && p.sessionProfile.normalizeToolParameters != nil {
			parameters = p.sessionProfile.normalizeToolParameters(parameters)
		}
		apiTools = append(apiTools, oaiFunctionTool{
			Type:        "function",
			Name:        t.Name,
			Description: t.Description,
			Parameters:  parameters,
			Strict:      false,
		})
	}
	return apiTools
}

// runtimeTokenRefreshTimeout bounds one refresh through the local server, as
// other requests wait for it.
const runtimeTokenRefreshTimeout = 30 * time.Second

func (p *OpenAINativeProvider) refreshRuntimeToken(ctx context.Context, force bool) error {
	if p.runtimeTokenURL == "" || p.serverAPIKey == "" {
		return nil
	}
	session := p.session()
	before := session.snapshot()
	select {
	case session.refreshing <- struct{}{}:
		defer func() { <-session.refreshing }()
	case <-ctx.Done():
		return ctx.Err()
	}
	// Another request may have refreshed it while this one waited. After a
	// rejected token, only a different one or a forced refresh counts.
	current := session.snapshot()
	if current.AccessToken != before.AccessToken || current.ForcedGeneration != before.ForcedGeneration ||
		!force && current.RefreshGeneration != before.RefreshGeneration {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, runtimeTokenRefreshTimeout)
	defer cancel()
	url := p.runtimeTokenURL
	if force {
		url += "?force=1"
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+p.serverAPIKey)
	resp, err := llmHTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("runtime token refresh failed: HTTP %d", resp.StatusCode)
	}
	var payload struct {
		Provider      string `json:"provider"`
		AccessToken   string `json:"access_token"`
		AccountID     string `json:"account_id"`
		AccountEmail  string `json:"account_email"`
		UserID        string `json:"user_id"`
		PrincipalType string `json:"principal_type"`
		PrincipalID   string `json:"principal_id"`
		BaseURL       string `json:"base_url"`
	}
	if err := json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&payload); err != nil {
		return err
	}
	if strings.TrimSpace(payload.AccessToken) == "" {
		return fmt.Errorf("runtime token refresh returned empty access_token")
	}
	if p.sessionProfile != nil && p.sessionProfile.validateRuntimeProvider && payload.Provider != "" && payload.Provider != p.Name() {
		return fmt.Errorf("runtime token refresh returned provider %q, want %q", payload.Provider, p.Name())
	}
	if p.sessionProfile == nil || !p.sessionProfile.endpointFromRuntimeToken {
		payload.BaseURL = ""
	}
	session.updateFromRuntimeToken(responsesRuntimeToken{
		AccessToken: payload.AccessToken, AccountID: payload.AccountID,
		AccountEmail: payload.AccountEmail, UserID: payload.UserID,
		PrincipalType: payload.PrincipalType, PrincipalID: payload.PrincipalID,
		BaseURL: payload.BaseURL,
	}, p.sessionProfile != nil && p.sessionProfile.replaceIdentityOnRefresh, force)
	return nil
}

func (p *OpenAINativeProvider) instructionsFromMessages(messages []Message) string {
	var parts []string
	for _, m := range messages {
		if m.Role == "system" && strings.TrimSpace(m.TextContent()) != "" {
			parts = append(parts, m.TextContent())
		}
	}
	if len(parts) == 0 {
		return "You are an Apteva agent. Follow the provided tools and user instructions."
	}
	return strings.Join(parts, "\n\n")
}

// buildInput converts our Message slice to Responses API input items.
func (p *OpenAINativeProvider) buildInput(messages []Message) []oaiInputItem {
	messages = fileRefMessagesForModel(messages)
	var items []oaiInputItem

	for _, m := range messages {
		// System message
		if m.Role == "system" {
			if p.forceStoreFalse {
				// Codex receives system/developer text through the
				// top-level instructions field. Repeating it in input[]
				// bloats the uncached prefix and weakens cache locality.
				continue
			}
			items = append(items, oaiInputItem{
				Type:    "message",
				Role:    "developer",
				Content: m.TextContent(),
			})
			continue
		}

		// Responses output items are valid subsequent input items. Prefer
		// the exact provider payload (reasoning, message, function calls,
		// IDs and status) over the lossy legacy reconstruction below.
		if m.ProviderState != nil &&
			m.ProviderState.Provider == p.responseStateProvider() &&
			len(m.ProviderState.Items) > 0 {
			valid := true
			for _, raw := range m.ProviderState.Items {
				if len(raw) == 0 || !json.Valid(raw) {
					valid = false
					break
				}
			}
			if valid {
				for _, raw := range m.ProviderState.Items {
					items = append(items, oaiInputItem{Raw: append(json.RawMessage(nil), raw...)})
				}
				// Hosted images have no byte-bearing replay item. Keep their
				// shared handles visible even when other provider state exists.
				for _, part := range m.Parts {
					if part.Type == "text" && strings.HasPrefix(part.Text, "[FILE HANDLE]") {
						items = append(items, oaiInputItem{Type: "message", Role: "assistant", Content: part.Text})
					}
				}
				continue
			}
		}

		// Tool results
		if len(m.ToolResults) > 0 {
			for _, tr := range m.ToolResults {
				if len(tr.Images) > 0 {
					var blocks []oaiContentBlock
					if tr.Content != "" {
						blocks = append(blocks, oaiContentBlock{Type: "input_text", Text: tr.Content})
					}
					for _, img := range tr.Images {
						if caption := toolImageCaption(img); caption != "" {
							blocks = append(blocks, oaiContentBlock{Type: "input_text", Text: caption})
						}
						blocks = append(blocks, oaiContentBlock{Type: "input_image", ImageURL: toolImageDataURL(img), Detail: "high"})
					}
					items = append(items, oaiInputItem{
						Type:   "function_call_output",
						CallID: tr.CallID,
						Output: blocks,
					})
				} else {
					// Function call output
					items = append(items, oaiInputItem{
						Type:   "function_call_output",
						CallID: tr.CallID,
						Output: tr.Content,
					})
				}
			}
			continue
		}

		// Assistant message with tool calls — re-emit as output items
		if len(m.ToolCalls) > 0 {
			// First add any text content
			if m.Content != "" {
				items = append(items, oaiInputItem{
					Type:    "message",
					Role:    "assistant",
					Content: m.Content,
				})
			}
			// Then add each tool call as its original output item
			for _, tc := range m.ToolCalls {
				argsJSON := toolCallArguments(tc)
				items = append(items, oaiInputItem{
					Type:      "function_call",
					CallID:    tc.ID,
					Name:      tc.Name,
					Arguments: string(argsJSON),
				})
			}
			continue
		}

		// Regular user/assistant message
		role := m.Role

		if m.HasParts() {
			logMsg("OPENAI-NATIVE", fmt.Sprintf("message with %d parts (role=%s)", len(m.Parts), m.Role))
			// Assistant messages take output_text only. An image that belongs
			// to one goes into a user message right after it.
			textType := "input_text"
			if role == "assistant" {
				textType = "output_text"
			}
			var blocks, images []oaiContentBlock
			if m.Content != "" {
				blocks = append(blocks, oaiContentBlock{Type: textType, Text: m.Content})
			}
			for _, part := range m.Parts {
				logMsg("OPENAI-NATIVE", fmt.Sprintf("  part type=%s", part.Type))
				switch part.Type {
				case "text":
					// Empty text uses omitempty on the wire, leaving an invalid
					// input_text block without its required text property.
					if part.Text != "" {
						blocks = append(blocks, oaiContentBlock{Type: textType, Text: part.Text})
					}
				case "image_url":
					if part.ImageURL != nil {
						image := oaiContentBlock{Type: "input_image", ImageURL: part.ImageURL.URL, Detail: "high"}
						if role == "assistant" {
							images = append(images, image)
						} else {
							blocks = append(blocks, image)
						}
					}
				case "audio_url", "input_audio":
					// OpenAI Responses API does not support audio input — skip silently
				}
			}
			if len(blocks) > 0 {
				items = append(items, oaiInputItem{Type: "message", Role: role, Content: blocks})
			}
			if len(images) > 0 {
				images = append([]oaiContentBlock{{Type: "input_text", Text: "[images from the assistant message above]"}}, images...)
				items = append(items, oaiInputItem{Type: "message", Role: "user", Content: images})
			}
		} else if m.Content != "" {
			items = append(items, oaiInputItem{Type: "message", Role: role, Content: m.Content})
		}
	}

	return items
}

// streamResponse parses the Responses API SSE stream.
func (p *OpenAINativeProvider) streamResponse(body io.Reader, onChunk func(string), onThinking func(string), onToolChunk func(string, string, string)) (ChatResponse, error) {
	return p.streamResponseReady(body, onChunk, onThinking, onToolChunk, nil)
}

func (p *OpenAINativeProvider) streamResponseReady(body io.Reader, onChunk func(string), onThinking func(string), onToolChunk func(string, string, string), onToolReady toolReadyObserver) (ChatResponse, error) {
	var full strings.Builder
	var fullReasoning strings.Builder
	var usage TokenUsage
	var toolCalls []NativeToolCall
	var generatedFiles []FileRef
	seenImages := map[string]bool{}
	collectImage := func(item oaiOutputItem) error {
		if item.Type != "image_generation_call" {
			return nil
		}
		if !p.imageGenerationEnabled() {
			return fmt.Errorf("unexpected image generation while feature is disabled")
		}
		if item.FileRef == nil {
			return fmt.Errorf("image generation did not return a gateway file handle")
		}
		if item.Status != "" && item.Status != "completed" {
			return fmt.Errorf("image generation ended with status %q", item.Status)
		}
		if err := validateFileRef(item.FileRef); err != nil {
			return err
		}
		if !strings.HasPrefix(item.FileRef.MimeType, "image/") {
			return fmt.Errorf("image generation returned a non-image file")
		}
		if !seenImages[item.FileRef.Ref] {
			generatedFiles = append(generatedFiles, *item.FileRef)
			seenImages[item.FileRef.Ref] = true
		}
		return nil
	}
	var providerItems []json.RawMessage
	var cutTools []string // calls the output limit cut off
	completedStream := false

	// Track pending items
	type pendingFunc struct {
		id         string
		name       string
		args       strings.Builder
		pendingBuf strings.Builder
	}
	pendingFuncs := map[string]*pendingFunc{} // by item ID

	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)

streamLoop:
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")
		if data == "[DONE]" {
			break
		}

		var event oaiStreamEvent
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			continue
		}
		if os.Getenv("APTEVA_DUMP_STREAM_EVENTS") == "1" {
			logMsg("OPENAI-NATIVE-STREAM", event.Type)
			logOpenAINativeStreamItemMeta(event.Type, event.Item)
		}

		switch event.Type {
		// Text content delta
		case "response.output_text.delta":
			var delta struct {
				Delta string `json:"delta"`
			}
			json.Unmarshal([]byte(data), &delta)
			if delta.Delta != "" {
				full.WriteString(delta.Delta)
				if onChunk != nil {
					onChunk(delta.Delta)
				}
			}

		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			var delta struct {
				Delta string `json:"delta"`
			}
			json.Unmarshal([]byte(data), &delta)
			if delta.Delta != "" {
				fullReasoning.WriteString(delta.Delta)
				if onThinking != nil {
					onThinking(delta.Delta)
				}
			}

		case "response.reasoning_summary_text.done", "response.reasoning_text.done":
			var done struct {
				Text string `json:"text"`
			}
			json.Unmarshal([]byte(data), &done)
			if done.Text != "" && fullReasoning.Len() == 0 {
				fullReasoning.WriteString(done.Text)
				if onThinking != nil {
					onThinking(done.Text)
				}
			}

		case "response.reasoning_summary_part.done":
			var done struct {
				Part struct {
					Text string `json:"text"`
				} `json:"part"`
			}
			json.Unmarshal([]byte(data), &done)
			if done.Part.Text != "" && fullReasoning.Len() == 0 {
				fullReasoning.WriteString(done.Part.Text)
				if onThinking != nil {
					onThinking(done.Part.Text)
				}
			}

		// Function call started
		case "response.function_call_arguments.delta":
			var delta struct {
				ItemID string `json:"item_id"`
				Delta  string `json:"delta"`
			}
			json.Unmarshal([]byte(data), &delta)
			pf, ok := pendingFuncs[delta.ItemID]
			if !ok && delta.ItemID != "" {
				pf = &pendingFunc{}
				pendingFuncs[delta.ItemID] = pf
				ok = true
			}
			if ok {
				pf.args.WriteString(delta.Delta)
				if pf.id == "" {
					pf.pendingBuf.WriteString(delta.Delta)
				} else if onToolChunk != nil && pf.name != "" {
					if pf.pendingBuf.Len() > 0 {
						onToolChunk(pf.name, pf.id, pf.pendingBuf.String())
						pf.pendingBuf.Reset()
					}
					onToolChunk(pf.name, pf.id, delta.Delta)
				}
			}

		// Output item added (function_call, message)
		case "response.output_item.added":
			var item oaiOutputItem
			json.Unmarshal(event.Item, &item)

			switch item.Type {
			case "function_call":
				pendingFuncs[item.ID] = &pendingFunc{id: item.CallID, name: item.Name}
			}

		// Output item done — finalize
		case "response.output_item.done":
			var item oaiOutputItem
			json.Unmarshal(event.Item, &item)
			if err := collectImage(item); err != nil {
				return ChatResponse{}, err
			}
			if item.Type != "image_generation_call" && len(event.Item) > 0 && json.Valid(event.Item) {
				providerItems = append(providerItems, append(json.RawMessage(nil), event.Item...))
			}

			switch item.Type {
			case "function_call":
				pf, ok := pendingFuncs[item.ID]
				if ok {
					if item.Name != "" {
						pf.name = item.Name
					}
					if item.CallID != "" {
						pf.id = item.CallID
					}
					if pf.id == "" {
						pf.id = item.ID
					}
					if onToolChunk != nil && pf.name != "" && pf.pendingBuf.Len() > 0 {
						onToolChunk(pf.name, pf.id, pf.pendingBuf.String())
						pf.pendingBuf.Reset()
					}
					args := make(map[string]string)
					var rawArgs map[string]any
					argsJSON := pf.args.String()
					if argsJSON == "" {
						argsJSON = item.Arguments
						if argsJSON != "" && onToolChunk != nil && pf.name != "" {
							onToolChunk(pf.name, pf.id, argsJSON)
						}
					}
					if item.Status == "incomplete" {
						cutTools = append(cutTools, pf.name)
						delete(pendingFuncs, item.ID)
						break
					}
					if strings.TrimSpace(argsJSON) == "" {
						argsJSON = "{}"
					}
					if err := json.Unmarshal([]byte(argsJSON), &rawArgs); err != nil || rawArgs == nil || pf.id == "" || pf.name == "" {
						return ChatResponse{}, fmt.Errorf("invalid OpenAI tool call %q arguments or identity", pf.id)
					}
					if json.Unmarshal([]byte(argsJSON), &rawArgs) == nil {
						for k, v := range rawArgs {
							switch val := v.(type) {
							case string:
								args[k] = val
							default:
								b, _ := json.Marshal(v)
								args[k] = string(b)
							}
						}
					}
					toolCalls = append(toolCalls, NativeToolCall{
						ID:            pf.id,
						OutputItemID:  item.ID,
						Status:        item.Status,
						Name:          pf.name,
						Args:          args,
						RawArgs:       argsJSON,
						CanonicalArgs: json.RawMessage(argsJSON),
					})
					notifyToolReady(onToolReady, pf.name, pf.id, argsJSON)
					delete(pendingFuncs, item.ID)
				}

			case "reasoning":
				if fullReasoning.Len() == 0 {
					for _, summary := range item.Summary {
						if summary.Text == "" {
							continue
						}
						fullReasoning.WriteString(summary.Text)
						if onThinking != nil {
							onThinking(summary.Text)
						}
					}
				}

			}

		// Usage
		case "response.completed":
			completedStream = true
			// Log raw usage for debugging
			var rawCompleted map[string]any
			json.Unmarshal([]byte(data), &rawCompleted)
			if resp, ok := rawCompleted["response"].(map[string]any); ok {
				if u, ok := resp["usage"].(map[string]any); ok {
					logMsg("OPENAI-NATIVE", fmt.Sprintf("raw usage: %v", u))
				}
			}

			var completed struct {
				Response struct {
					Output []oaiOutputItem `json:"output"`
					Usage  oaiUsage        `json:"usage"`
				} `json:"response"`
			}
			json.Unmarshal([]byte(data), &completed)
			for _, item := range completed.Response.Output {
				if err := collectImage(item); err != nil {
					return ChatResponse{}, err
				}
			}
			usage = completed.Response.Usage.tokens()
			break streamLoop

		case "response.failed", "response.incomplete", "error":
			var failed struct {
				Error *struct {
					Code    string `json:"code"`
					Message string `json:"message"`
				} `json:"error,omitempty"`
				Response struct {
					Error *struct {
						Code    string `json:"code"`
						Message string `json:"message"`
					} `json:"error,omitempty"`
					IncompleteDetails json.RawMessage `json:"incomplete_details,omitempty"`
					Usage             oaiUsage        `json:"usage"`
				} `json:"response,omitempty"`
			}
			_ = json.Unmarshal([]byte(data), &failed)
			if failed.Error != nil {
				return ChatResponse{}, fmt.Errorf("OpenAI stream %s (%s): %s", event.Type, failed.Error.Code, failed.Error.Message)
			}
			if failed.Response.Error != nil {
				return ChatResponse{}, fmt.Errorf("OpenAI stream %s (%s): %s", event.Type, failed.Response.Error.Code, failed.Response.Error.Message)
			}
			if event.Type == "response.incomplete" {
				var details struct {
					Reason string `json:"reason"`
				}
				_ = json.Unmarshal(failed.Response.IncompleteDetails, &details)
				switch details.Reason {
				case "max_output_tokens":
					for _, call := range toolCalls {
						cutTools = append(cutTools, call.Name)
					}
					for _, call := range pendingFuncs {
						cutTools = append(cutTools, call.name)
					}
					return ChatResponse{}, &outputTruncatedError{Provider: p.Name(), Reason: details.Reason, Tools: cutTools, Partial: ChatResponse{
						Text: full.String(), Reasoning: fullReasoning.String(), GeneratedFiles: generatedFiles, Usage: failed.Response.Usage.tokens(),
					}}
				case "content_filter":
					return ChatResponse{}, &responseBlockedError{Provider: p.Name(), Reason: details.Reason}
				}
			}
			return ChatResponse{}, fmt.Errorf("OpenAI stream %s: %s", event.Type, strings.TrimSpace(string(failed.Response.IncompleteDetails)))
		}
	}
	if err := scanner.Err(); err != nil {
		return ChatResponse{}, fmt.Errorf("OpenAI stream read error: %w", err)
	}

	if !completedStream || len(pendingFuncs) != 0 {
		return ChatResponse{}, fmt.Errorf("OpenAI stream ended before response.completed or with unfinished calls")
	}
	response := full.String()
	logMsg("OPENAI-NATIVE", fmt.Sprintf("done tokens_in=%d tokens_out=%d tools=%d len=%d", usage.PromptTokens, usage.CompletionTokens, len(toolCalls), len(response)))
	var providerState *ProviderResponseState
	if len(providerItems) > 0 {
		providerState = &ProviderResponseState{
			Provider: p.responseStateProvider(),
			Items:    providerItems,
		}
	}
	return validateProviderToolOutput(ChatResponse{
		Text:           response,
		ToolCalls:      toolCalls,
		GeneratedFiles: generatedFiles,
		Reasoning:      fullReasoning.String(),
		ProviderState:  providerState,
		Usage:          usage,
	})
}

func logOpenAINativeStreamItemMeta(eventType string, raw json.RawMessage) {
	if len(raw) == 0 {
		return
	}
	var item oaiOutputItem
	if err := json.Unmarshal(raw, &item); err != nil {
		logMsg("OPENAI-NATIVE-STREAM", fmt.Sprintf("%s item_meta_unparseable bytes=%d", eventType, len(raw)))
		return
	}
	contentTypes := make(map[string]int)
	contentTextChars := 0
	for _, c := range item.Content {
		contentTypes[c.Type]++
		contentTextChars += len(c.Text)
	}
	summaryTypes := make(map[string]int)
	summaryTextChars := 0
	for _, s := range item.Summary {
		summaryTypes[s.Type]++
		summaryTextChars += len(s.Text)
	}
	logMsg("OPENAI-NATIVE-STREAM", fmt.Sprintf(
		"%s item_meta type=%q status=%q id_present=%t call_id_present=%t name=%q content_count=%d content_types=%v content_text_chars=%d summary_count=%d summary_types=%v summary_text_chars=%d arguments_chars=%d",
		eventType,
		item.Type,
		item.Status,
		item.ID != "",
		item.CallID != "",
		item.Name,
		len(item.Content),
		contentTypes,
		contentTextChars,
		len(item.Summary),
		summaryTypes,
		summaryTextChars,
		len(item.Arguments),
	))
}

// WithExecutionModel isolates the voice worker's exact model from other threads.
func (p *OpenAINativeProvider) WithExecutionModel(model string) LLMProvider {
	clone := p.clone()
	clone.models = map[ModelTier]string{ModelLarge: model, ModelMedium: model, ModelSmall: model}
	return clone
}
