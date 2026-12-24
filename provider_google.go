package core

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

func base64Encode(data []byte) string {
	return base64.StdEncoding.EncodeToString(data)
}

// GoogleModel holds metadata for a Gemini model.
type GoogleModel struct {
	ID              string
	InputPer1M      float64
	CachedPer1M     float64
	OutputPer1M     float64
	MaxOutputTokens int
}

// Available Gemini models (July 2026).
var geminiModels = map[string]GoogleModel{
	// Gemini 3.6 series
	"gemini-3.6-flash": {
		ID: "gemini-3.6-flash", InputPer1M: 1.50, CachedPer1M: 0.15, OutputPer1M: 7.50, MaxOutputTokens: 65536,
	},
	// Gemini 3.1 series
	"gemini-3.1-pro-preview": {
		ID: "gemini-3.1-pro-preview", InputPer1M: 2.00, CachedPer1M: 0.20, OutputPer1M: 12.00, MaxOutputTokens: 65536,
	},
	"gemini-3.1-flash-lite-preview": {
		ID: "gemini-3.1-flash-lite-preview", InputPer1M: 0.25, CachedPer1M: 0.025, OutputPer1M: 1.50, MaxOutputTokens: 65536,
	},
	// Gemini 3 series
	"gemini-3-flash-preview": {
		ID: "gemini-3-flash-preview", InputPer1M: 0.50, CachedPer1M: 0.05, OutputPer1M: 3.00, MaxOutputTokens: 65536,
	},
	// Gemini 2.5 series
	"gemini-2.5-pro": {
		ID: "gemini-2.5-pro", InputPer1M: 1.00, CachedPer1M: 0.10, OutputPer1M: 10.00, MaxOutputTokens: 65536,
	},
	"gemini-2.5-flash": {
		ID: "gemini-2.5-flash", InputPer1M: 0.30, CachedPer1M: 0.03, OutputPer1M: 2.50, MaxOutputTokens: 65536,
	},
}

// GeminiModelOrder defines the cycle order for model switching in the TUI.
var GeminiModelOrder = []string{
	"gemini-3.6-flash",
	"gemini-3.1-pro-preview",
	"gemini-3-flash-preview",
	"gemini-3.1-flash-lite-preview",
	"gemini-2.5-pro",
	"gemini-2.5-flash",
}

type GoogleProvider struct {
	mu             sync.RWMutex
	apiKey         string
	models         map[ModelTier]string
	activeModel    string // current model ID for cost tracking
	builtinTools   []string
	builtinConfigs map[string]BuiltinToolConfig
	reasoning      ReasoningSettings
}

func NewGoogleProvider(apiKey string) LLMProvider {
	return &GoogleProvider{
		apiKey: apiKey,
		models: map[ModelTier]string{
			ModelLarge:  "gemini-3.6-flash",
			ModelMedium: "gemini-3.6-flash",
			ModelSmall:  "gemini-3.6-flash",
		},
		activeModel: "gemini-3.6-flash",
	}
}

func (p *GoogleProvider) Name() string { return "google" }
func (p *GoogleProvider) Models() map[ModelTier]string {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := map[ModelTier]string{}
	for k, v := range p.models {
		out[k] = v
	}
	return out
}
func (p *GoogleProvider) SupportsNativeTools() bool { return true }

func (p *GoogleProvider) AvailableBuiltinTools() []BuiltinTool {
	return []BuiltinTool{
		{Type: "code_execution", Name: "code_execution"},
		{Type: "googleSearch", Name: "web_search"},
	}
}

func (p *GoogleProvider) SetBuiltinTools(tools []string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.builtinTools = append([]string(nil), tools...)
}

func (p *GoogleProvider) clone() *GoogleProvider {
	p.mu.RLock()
	defer p.mu.RUnlock()
	models := map[ModelTier]string{}
	for tier, model := range p.models {
		models[tier] = model
	}
	return &GoogleProvider{apiKey: p.apiKey, models: models, activeModel: p.activeModel, builtinTools: append([]string(nil), p.builtinTools...), builtinConfigs: cloneBuiltinConfigs(p.builtinConfigs), reasoning: p.reasoning}
}

func (p *GoogleProvider) WithReasoning(settings ReasoningSettings) LLMProvider {
	clone := p.clone()
	clone.reasoning = settings
	return clone
}

// geminiThinkingLevels lists the thinking levels a Gemini 3 or later text
// model accepts. Models that are not listed get the three all of them share.
// https://ai.google.dev/gemini-api/docs/thinking
func geminiThinkingLevels(model string) []string {
	switch {
	case strings.HasPrefix(model, "gemini-3-pro"):
		return []string{"low", "high"}
	case strings.HasPrefix(model, "gemini-helium"):
		return []string{"minimal", "low", "medium", "high", "xhigh"}
	case strings.HasPrefix(model, "gemini-4-neon"), strings.HasPrefix(model, "gemini-4-hydrogen"):
		return []string{"low", "medium", "high", "xhigh"}
	case strings.HasPrefix(model, "gemini-3-flash"), strings.HasPrefix(model, "gemini-3.6-flash"),
		strings.HasPrefix(model, "gemini-3.5-flash-lite"), strings.HasPrefix(model, "gemini-3.1-flash-lite"):
		return []string{"minimal", "low", "medium", "high"}
	}
	return []string{"low", "medium", "high"}
}

// geminiThinkingConfig maps an agent reasoning level to the model's thinking
// control, and names the effort that was sent. Auto keeps the model default.
// Gemini 3 and later take a level and cannot turn thinking off; Gemini 2.5
// takes a token budget and rejects a level.
func geminiThinkingConfig(level ReasoningLevel, model string) (map[string]any, string) {
	level = normalizeReasoningLevel(level)
	model = strings.ToLower(strings.TrimSpace(model))
	if level == ReasoningAuto || !strings.HasPrefix(model, "gemini-") || strings.Contains(model, "image") {
		return nil, ""
	}
	if strings.HasPrefix(model, "gemini-2.5") {
		lowest, highest := 0, 24576
		if strings.HasPrefix(model, "gemini-2.5-pro") {
			lowest, highest = 128, 32768
		}
		switch level {
		case ReasoningNone:
			return map[string]any{"thinkingBudget": lowest}, "none"
		case ReasoningMinimal:
			return map[string]any{"thinkingBudget": 512}, "minimal"
		case ReasoningLow:
			return map[string]any{"thinkingBudget": 2048}, "low"
		case ReasoningMedium:
			return map[string]any{"thinkingBudget": 8192}, "medium"
		}
		return map[string]any{"thinkingBudget": highest}, "high"
	}
	if strings.HasPrefix(model, "gemini-2") || strings.HasPrefix(model, "gemini-1") {
		return nil, ""
	}
	levels := geminiThinkingLevels(model)
	caps := ModelCapabilities{}
	for _, effort := range levels {
		caps.SupportedReasoningLevels = append(caps.SupportedReasoningLevels, ModelReasoningCapability{Effort: effort})
	}
	effort := reasoningEffortForCapabilities(caps, level.String())
	return map[string]any{"thinkingLevel": strings.ToUpper(effort)}, effort
}

func (p *GoogleProvider) WithBuiltins(builtins []string) LLMProvider {
	clone := p.clone()
	if builtins != nil {
		clone.builtinTools = append([]string(nil), builtins...)
		clone.builtinConfigs = narrowBuiltinConfigs(clone.builtinConfigs, builtins)
	}
	return clone
}

func (p *GoogleProvider) CostPer1M() (float64, float64, float64) {
	if m, ok := geminiModels[p.ActiveModel()]; ok {
		return m.InputPer1M, m.CachedPer1M, m.OutputPer1M
	}
	// Fallback to the default Gemini 3.6 Flash pricing.
	return 1.50, 0.15, 7.50
}

// setTierModels applies configured model IDs to their own tiers. A model Core
// has no metadata for is used as given: the catalog moves faster than the
// table above.
func (p *GoogleProvider) setTierModels(large, medium, small string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for tier, model := range map[ModelTier]string{ModelLarge: large, ModelMedium: medium, ModelSmall: small} {
		if model != "" {
			p.models[tier] = model
		}
	}
	p.activeModel = p.models[ModelLarge]
}

// SetModel switches every tier to one known model. Called from TUI model
// cycling.
func (p *GoogleProvider) SetModel(modelID string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if _, ok := geminiModels[modelID]; ok {
		p.activeModel = modelID
		p.models[ModelLarge] = modelID
		p.models[ModelMedium] = modelID
		p.models[ModelSmall] = modelID
	}
}

// ActiveModel returns the current model ID.
func (p *GoogleProvider) ActiveModel() string {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.activeModel
}

// AvailableModels returns all supported Gemini model IDs in cycle order.
func (p *GoogleProvider) AvailableModels() []string { return GeminiModelOrder }

// Gemini API request format
type geminiRequest struct {
	Contents          []geminiContent  `json:"contents"`
	SystemInstruction *geminiContent   `json:"systemInstruction,omitempty"`
	GenerationConfig  map[string]any   `json:"generationConfig,omitempty"`
	Tools             []geminiToolDecl `json:"tools,omitempty"`
}

type geminiToolDecl struct {
	FunctionDeclarations []geminiFunctionDecl `json:"functionDeclarations,omitempty"`
	GoogleSearch         map[string]any       `json:"googleSearch,omitempty"`
	CodeExecution        map[string]any       `json:"codeExecution,omitempty"`
}

// Empty option objects are meaningful for Gemini builtins; omitempty on a map
// would otherwise erase the enabled tool from the request.
func (t geminiToolDecl) MarshalJSON() ([]byte, error) {
	out := map[string]any{}
	if len(t.FunctionDeclarations) > 0 {
		out["functionDeclarations"] = t.FunctionDeclarations
	}
	if t.GoogleSearch != nil {
		out["googleSearch"] = t.GoogleSearch
	}
	if t.CodeExecution != nil {
		out["codeExecution"] = t.CodeExecution
	}
	return json.Marshal(out)
}

type geminiFunctionDecl struct {
	Name                 string         `json:"name"`
	Description          string         `json:"description"`
	ParametersJSONSchema map[string]any `json:"parametersJsonSchema"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiPart struct {
	Text             string                  `json:"text,omitempty"`
	InlineData       *geminiInline           `json:"inlineData,omitempty"`
	FunctionCall     *geminiFunctionCall     `json:"functionCall,omitempty"`
	FunctionResponse *geminiFunctionResponse `json:"functionResponse,omitempty"`
	ThoughtSignature string                  `json:"thoughtSignature,omitempty"`
	ExecutableCode   *struct {
		Language string `json:"language"`
		Code     string `json:"code"`
	} `json:"executableCode,omitempty"`
	CodeExecutionResult *struct {
		Outcome string `json:"outcome"`
		Output  string `json:"output"`
	} `json:"codeExecutionResult,omitempty"`
}

type geminiFunctionCall struct {
	ID   string         `json:"id,omitempty"`
	Name string         `json:"name"`
	Args map[string]any `json:"args"`
}

type geminiFunctionResponse struct {
	ID       string         `json:"id,omitempty"`
	Name     string         `json:"name"`
	Response map[string]any `json:"response"`
}

type geminiInline struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

func geminiToolParameters(schema map[string]any) map[string]any {
	// FunctionDeclaration.parameters is Google's restricted OpenAPI Schema
	// proto, not JSON Schema. In particular, it rejects required-only anyOf
	// branches whose properties are declared at the parent. Both GenerateContent
	// and Live support parametersJsonSchema instead. Keep compositions, refs,
	// nullable unions and additionalProperties intact through that field rather
	// than weakening constraints or inventing types while lowering to the proto.
	// https://ai.google.dev/api/caching#FunctionDeclaration
	out := cloneJSONValue(schema).(map[string]any)
	if _, ok := out["type"]; !ok {
		out["type"] = "object"
	}
	return out
}

// Gemini streaming response
type geminiStreamResponse struct {
	Candidates []struct {
		FinishReason string `json:"finishReason"`
		Content      struct {
			Parts []geminiPart `json:"parts"`
		} `json:"content"`
	} `json:"candidates"`
	PromptFeedback *struct {
		BlockReason string `json:"blockReason"`
	} `json:"promptFeedback"`
	UsageMetadata *struct {
		PromptTokenCount        int `json:"promptTokenCount"`
		CandidatesTokenCount    int `json:"candidatesTokenCount"`
		ThoughtsTokenCount      int `json:"thoughtsTokenCount"` // billed as output, reported apart from candidates
		CachedContentTokenCount int `json:"cachedContentTokenCount"`
	} `json:"usageMetadata"`
}

func (p *GoogleProvider) Chat(ctx context.Context, messages []Message, model string, tools []NativeTool, onChunk func(string), onThinking func(string), onToolChunk func(string, string, string)) (ChatResponse, error) {
	// Per-request providers use independent cost metadata.
	p.mu.Lock()
	p.activeModel = model
	p.mu.Unlock()

	// Convert messages to Gemini format
	// Gemini requires: one optional systemInstruction, then strictly alternating user/model turns.
	// We merge consecutive same-role messages and fold extra system messages into user context.
	var systemParts []geminiPart
	var contents []geminiContent

	for _, m := range messages {
		if m.Role == "system" {
			// First system message becomes systemInstruction; subsequent ones merge into next user turn
			if len(contents) == 0 && len(systemParts) == 0 {
				systemParts = append(systemParts, geminiPart{Text: m.TextContent()})
			} else {
				// Fold into a user message as context
				text := "[system context] " + m.TextContent()
				if len(contents) > 0 && contents[len(contents)-1].Role == "user" {
					// Merge into existing user turn
					contents[len(contents)-1].Parts = append(contents[len(contents)-1].Parts, geminiPart{Text: text})
				} else {
					contents = append(contents, geminiContent{
						Role:  "user",
						Parts: []geminiPart{{Text: text}},
					})
				}
			}
			continue
		}
		// Handle tool result messages (user → functionResponse)
		if len(m.ToolResults) > 0 {
			var parts []geminiPart
			for _, tr := range m.ToolResults {
				response := map[string]any{"result": tr.Content}
				if tr.IsError {
					response = map[string]any{"error": tr.Content}
				}
				parts = append(parts, geminiPart{
					FunctionResponse: &geminiFunctionResponse{
						Name:     tr.ToolName,
						ID:       tr.CallID,
						Response: response,
					},
				})
				// Gemini takes tool images as inlineData parts next to the
				// function response; each one is labelled first.
				for _, img := range tr.Images {
					if caption := toolImageCaption(img); caption != "" {
						parts = append(parts, geminiPart{Text: caption})
					}
					parts = append(parts, geminiPart{InlineData: &geminiInline{
						MimeType: toolImageMIME(img),
						Data:     base64Encode(img.Data),
					}})
				}
			}
			if len(contents) > 0 && contents[len(contents)-1].Role == "user" {
				contents[len(contents)-1].Parts = append(contents[len(contents)-1].Parts, parts...)
			} else {
				contents = append(contents, geminiContent{Role: "user", Parts: parts})
			}
			continue
		}

		// Handle assistant messages with tool calls (model → functionCall)
		if len(m.ToolCalls) > 0 {
			var parts []geminiPart
			if m.Content != "" {
				parts = append(parts, geminiPart{Text: m.Content})
			}
			for _, tc := range m.ToolCalls {
				args := make(map[string]any)
				if len(tc.CanonicalArgs) > 0 {
					if err := json.Unmarshal(tc.CanonicalArgs, &args); err != nil {
						return ChatResponse{}, fmt.Errorf("invalid replay arguments: %w", err)
					}
				} else {
					for k, v := range tc.Args {
						args[k] = v
					}
				}
				sig := tc.ThoughtSignature
				if sig == "" {
					sig = "skip_thought_signature_validator"
				}
				part := geminiPart{
					FunctionCall:     &geminiFunctionCall{ID: tc.ID, Name: tc.Name, Args: args},
					ThoughtSignature: sig,
				}
				parts = append(parts, part)
			}
			if len(contents) > 0 && contents[len(contents)-1].Role == "model" {
				contents[len(contents)-1].Parts = append(contents[len(contents)-1].Parts, parts...)
			} else {
				contents = append(contents, geminiContent{Role: "model", Parts: parts})
			}
			continue
		}

		role := "user"
		if m.Role == "assistant" {
			role = "model"
		}

		var parts []geminiPart
		if m.HasParts() {
			parts = toGeminiParts(m.Parts)
		} else if m.Content != "" {
			parts = []geminiPart{{Text: m.Content}}
		} else {
			// Skip empty messages
			continue
		}

		// Merge consecutive same-role messages (Gemini requirement)
		if len(contents) > 0 && contents[len(contents)-1].Role == role {
			contents[len(contents)-1].Parts = append(contents[len(contents)-1].Parts, parts...)
		} else {
			contents = append(contents, geminiContent{Role: role, Parts: parts})
		}
	}

	if len(contents) == 0 {
		contents = append(contents, geminiContent{
			Role:  "user",
			Parts: []geminiPart{{Text: "Begin."}},
		})
	}

	// Ensure conversation starts with user (Gemini requirement)
	if contents[0].Role == "model" {
		contents = append([]geminiContent{{Role: "user", Parts: []geminiPart{{Text: "Begin."}}}}, contents...)
	}
	// Ensure conversation ends with user (Gemini requirement)
	if contents[len(contents)-1].Role == "model" {
		contents = append(contents, geminiContent{Role: "user", Parts: []geminiPart{{Text: "Continue."}}})
	}

	var systemContent *geminiContent
	if len(systemParts) > 0 {
		systemContent = &geminiContent{Parts: systemParts}
	}

	// Log turn structure for debugging
	var turnLog strings.Builder
	for i, c := range contents {
		partLen := 0
		for _, p := range c.Parts {
			partLen += len(p.Text)
		}
		if i > 0 {
			turnLog.WriteString(", ")
		}
		turnLog.WriteString(fmt.Sprintf("%s(%d)", c.Role, partLen))
	}
	logMsg("GEMINI", fmt.Sprintf("model=%s msgs=%d contents=%d sys=%d turns=[%s]", model, len(messages), len(contents), len(systemParts), turnLog.String()))

	// Use model-specific max output tokens
	maxTokens := 65536
	if m, ok := geminiModels[model]; ok {
		maxTokens = m.MaxOutputTokens
	}

	// Convert native tools to Gemini function declarations.
	var geminiTools []geminiToolDecl
	if len(tools) > 0 {
		var funcs []geminiFunctionDecl
		for _, t := range tools {
			funcs = append(funcs, geminiFunctionDecl{
				Name:                 t.Name,
				Description:          t.Description,
				ParametersJSONSchema: geminiToolParameters(t.Parameters),
			})
		}
		if len(funcs) > 0 {
			geminiTools = append(geminiTools, geminiToolDecl{FunctionDeclarations: funcs})
		}
	}

	geminiTools = append(geminiTools, p.configuredGoogleBuiltins()...)
	reqBody := geminiRequest{
		Contents:          contents,
		SystemInstruction: systemContent,
		GenerationConfig: map[string]any{
			"maxOutputTokens": maxTokens,
		},
		Tools: geminiTools,
	}
	effectiveEffort := "provider-default"
	if thinking, effort := geminiThinkingConfig(p.reasoning.Level, model); thinking != nil {
		reqBody.GenerationConfig["thinkingConfig"] = thinking
		effectiveEffort = effort
	}

	body, err := json.Marshal(reqBody)
	if err != nil {
		return ChatResponse{}, err
	}
	if err := observeProviderRequest(ctx, p.Name(), model, body); err != nil {
		return ChatResponse{}, err
	}

	url := fmt.Sprintf("https://generativelanguage.googleapis.com/v1beta/models/%s:streamGenerateContent?alt=sse", model)

	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		return ChatResponse{}, err
	}
	req.Header.Set("Content-Type", "application/json")
	// Never in the URL: transport errors quote the URL.
	req.Header.Set("x-goog-api-key", p.apiKey)

	resp, err := tracedProviderHTTP(req)
	if err != nil {
		return ChatResponse{}, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		logMsg("GEMINI", fmt.Sprintf("ERROR %d: %s", resp.StatusCode, string(respBody)))
		return ChatResponse{}, fmt.Errorf("Gemini API error %d: %s", resp.StatusCode, string(respBody))
	}
	logMsg("GEMINI", "streaming response started")
	idleBody := newIdleReader(resp.Body, streamIdleTimeout(), func() {
		logMsg("GEMINI", fmt.Sprintf("stream idle for %s on model=%s", streamIdleTimeout(), model))
	})
	defer idleBody.Close()
	response, err := parseGeminiStreamReady(idleBody, onChunk, onToolChunk, toolReadyObserverFromContext(ctx))
	response.RequestedReasoningEffort = normalizeReasoningLevel(p.reasoning.Level).String()
	response.EffectiveReasoningEffort = effectiveEffort
	return response, err
}

// geminiStopError turns a finish reason other than STOP into an error, or
// nil. Only the token limit leaves a usable part of an answer.
func geminiStopError(reason string, partial ChatResponse) error {
	switch reason {
	case "", "STOP":
		return nil
	case "MAX_TOKENS":
		cut := &outputTruncatedError{Provider: "Gemini", Reason: reason}
		for _, call := range partial.ToolCalls {
			cut.Tools = append(cut.Tools, call.Name)
		}
		partial.ToolCalls = nil
		cut.Partial = partial
		return cut
	case "SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "ESCALATION",
		"IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION":
		return &responseBlockedError{Provider: "Gemini", Reason: reason}
	}
	return fmt.Errorf("Gemini incomplete response: %s", reason)
}

func parseGeminiStream(stream io.Reader, onChunk func(string), onToolChunk func(string, string, string)) (ChatResponse, error) {
	return parseGeminiStreamReady(stream, onChunk, onToolChunk, nil)
}

func parseGeminiStreamReady(stream io.Reader, onChunk func(string), onToolChunk func(string, string, string), onToolReady toolReadyObserver) (ChatResponse, error) {
	var full strings.Builder
	var usage TokenUsage
	var toolCalls []NativeToolCall
	var serverResults []ServerToolResult
	callPrefix := "gemini_" + newULID()
	toolCallSeq := 0
	finishReason := ""

	scanner := bufio.NewScanner(stream)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)

	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimPrefix(line, "data: ")

		var event geminiStreamResponse
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			continue
		}

		if event.PromptFeedback != nil && event.PromptFeedback.BlockReason != "" {
			return ChatResponse{}, &responseBlockedError{Provider: "Gemini", Reason: event.PromptFeedback.BlockReason, Detail: "the prompt was blocked"}
		}
		for _, candidate := range event.Candidates {
			if candidate.FinishReason != "" {
				finishReason = candidate.FinishReason
			}
			for _, part := range candidate.Content.Parts {
				if part.ExecutableCode != nil {
					serverResults = append(serverResults, ServerToolResult{ToolName: "code_execution", Code: part.ExecutableCode.Code})
				}
				if part.CodeExecutionResult != nil {
					if len(serverResults) == 0 || serverResults[len(serverResults)-1].Output != "" {
						serverResults = append(serverResults, ServerToolResult{ToolName: "code_execution"})
					}
					result := &serverResults[len(serverResults)-1]
					result.Output = part.CodeExecutionResult.Output
					if part.CodeExecutionResult.Outcome != "OUTCOME_OK" {
						result.Error = part.CodeExecutionResult.Outcome
					}
				}
				if part.Text != "" {
					full.WriteString(part.Text)
					if onChunk != nil {
						onChunk(part.Text)
					}
				}
				if part.FunctionCall != nil {
					if part.FunctionCall.Name == "" || part.FunctionCall.Args == nil {
						return ChatResponse{}, fmt.Errorf("invalid Gemini function call")
					}
					toolCallSeq++
					callID := part.FunctionCall.ID
					if callID == "" {
						callID = fmt.Sprintf("%s_%d", callPrefix, toolCallSeq)
					}
					argsJSON, _ := json.Marshal(part.FunctionCall.Args)
					args := make(map[string]string)
					for k, v := range part.FunctionCall.Args {
						switch v.(type) {
						case string:
							args[k] = v.(string)
						default:
							b, _ := json.Marshal(v)
							args[k] = string(b)
						}
					}
					toolCalls = append(toolCalls, NativeToolCall{
						ID:               callID,
						Name:             part.FunctionCall.Name,
						Args:             args,
						RawArgs:          string(argsJSON),
						CanonicalArgs:    append(json.RawMessage(nil), argsJSON...),
						ThoughtSignature: part.ThoughtSignature,
					})
					// Gemini delivers complete tool calls, emit the full args as one chunk
					if onToolChunk != nil {
						onToolChunk(part.FunctionCall.Name, callID, string(argsJSON))
					}
					notifyToolReady(onToolReady, part.FunctionCall.Name, callID, string(argsJSON))
				}
			}
		}

		if event.UsageMetadata != nil {
			usage.PromptTokens = event.UsageMetadata.PromptTokenCount
			usage.CompletionTokens = event.UsageMetadata.CandidatesTokenCount + event.UsageMetadata.ThoughtsTokenCount
			usage.CachedTokens = event.UsageMetadata.CachedContentTokenCount
		}
	}
	if err := scanner.Err(); err != nil {
		return ChatResponse{}, fmt.Errorf("Gemini stream read error: %w", err)
	}

	if finishReason == "" {
		return ChatResponse{}, fmt.Errorf("Gemini stream ended before finishReason")
	}
	if err := geminiStopError(finishReason, ChatResponse{Text: full.String(), ToolCalls: toolCalls, ServerResults: serverResults, Usage: usage}); err != nil {
		return ChatResponse{Usage: usage}, err
	}
	response := full.String()
	preview := response
	if len(preview) > 200 {
		preview = preview[:200] + "..."
	}
	logMsg("GEMINI", fmt.Sprintf("done tokens_in=%d tokens_out=%d len=%d tools=%d response=%q", usage.PromptTokens, usage.CompletionTokens, len(response), len(toolCalls), preview))
	return validateProviderToolOutput(ChatResponse{Text: response, ToolCalls: toolCalls, ServerResults: serverResults, Usage: usage})
}

// audioMimeTypes maps file extensions to MIME types for audio.
var audioMimeTypes = map[string]string{
	"mp3": "audio/mp3", "wav": "audio/wav", "aac": "audio/aac",
	"ogg": "audio/ogg", "flac": "audio/flac", "aiff": "audio/aiff",
	"m4a": "audio/mp4",
}

// imageMimeTypes maps file extensions to MIME types for images.
var imageMimeTypes = map[string]string{
	"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
	"gif": "image/gif", "webp": "image/webp",
}

// fetchMediaAsBase64 downloads a URL and returns (base64data, mimeType, error).
func fetchMediaAsBase64(url string) (string, string, error) {
	parsed, err := validatePublicHTTPURL(url)
	if err != nil {
		return "", "", fmt.Errorf("fetch refused: %w", err)
	}
	logMsg("GEMINI", fmt.Sprintf("fetching media: %s://%s%s", parsed.Scheme, parsed.Host, parsed.EscapedPath()))
	req, err := http.NewRequest("GET", parsed.String(), nil)
	if err != nil {
		return "", "", fmt.Errorf("fetch failed: %w", err)
	}
	req.Header.Set("User-Agent", "Mozilla/5.0 (compatible; AptevaCore/1.0)")
	resp, err := newPublicHTTPClient(30*time.Second, 4).Do(req)
	if err != nil {
		return "", "", fmt.Errorf("fetch failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", "", fmt.Errorf("fetch failed: HTTP %d", resp.StatusCode)
	}

	const maxMediaBytes = 20 * 1024 * 1024
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxMediaBytes+1))
	if err != nil {
		return "", "", fmt.Errorf("read failed: %w", err)
	}
	if len(data) > maxMediaBytes {
		return "", "", fmt.Errorf("media exceeds %d-byte limit", maxMediaBytes)
	}

	// Detect MIME from Content-Type header or URL extension
	mime := resp.Header.Get("Content-Type")
	if mime == "" || mime == "application/octet-stream" {
		ext := ""
		if idx := strings.LastIndex(url, "."); idx >= 0 {
			ext = strings.ToLower(url[idx+1:])
			if qIdx := strings.Index(ext, "?"); qIdx >= 0 {
				ext = ext[:qIdx]
			}
		}
		if m, ok := audioMimeTypes[ext]; ok {
			mime = m
		} else if m, ok := imageMimeTypes[ext]; ok {
			mime = m
		}
	}

	encoded := base64Encode(data)
	logMsg("GEMINI", fmt.Sprintf("fetched media: %d bytes, mime=%s", len(data), mime))
	return encoded, mime, nil
}

// parseDataURI parses "data:mime;base64,DATA" and returns (data, mimeType).
func parseDataURI(uri string) (string, string) {
	segments := strings.SplitN(uri, ",", 2)
	mimeType := strings.TrimPrefix(strings.TrimSuffix(segments[0], ";base64"), "data:")
	data := ""
	if len(segments) > 1 {
		data = segments[1]
	}
	return data, mimeType
}

// toGeminiParts converts our ContentParts to Gemini parts.
func toGeminiParts(parts []ContentPart) []geminiPart {
	parts = fileRefsForModel(parts)
	var out []geminiPart
	for _, p := range parts {
		switch p.Type {
		case "text":
			out = append(out, geminiPart{Text: p.Text})
		case "image_url":
			if p.ImageURL == nil {
				continue
			}
			if strings.HasPrefix(p.ImageURL.URL, "data:") {
				data, mime := parseDataURI(p.ImageURL.URL)
				out = append(out, geminiPart{InlineData: &geminiInline{MimeType: mime, Data: data}})
			} else {
				// Fetch URL and encode
				data, mime, err := fetchMediaAsBase64(p.ImageURL.URL)
				if err != nil {
					logMsg("GEMINI", fmt.Sprintf("image fetch error: %v", err))
					out = append(out, geminiPart{Text: fmt.Sprintf("[image fetch failed: %s]", p.ImageURL.URL)})
				} else {
					out = append(out, geminiPart{InlineData: &geminiInline{MimeType: mime, Data: data}})
				}
			}
		case "audio_url":
			if p.AudioURL == nil {
				continue
			}
			if strings.HasPrefix(p.AudioURL.URL, "data:") {
				data, mime := parseDataURI(p.AudioURL.URL)
				out = append(out, geminiPart{InlineData: &geminiInline{MimeType: mime, Data: data}})
			} else {
				data, mime, err := fetchMediaAsBase64(p.AudioURL.URL)
				if err != nil {
					logMsg("GEMINI", fmt.Sprintf("audio fetch error: %v", err))
					out = append(out, geminiPart{Text: fmt.Sprintf("[audio fetch failed: %s]", p.AudioURL.URL)})
				} else {
					if p.AudioURL.MimeType != "" {
						mime = p.AudioURL.MimeType
					}
					out = append(out, geminiPart{InlineData: &geminiInline{MimeType: mime, Data: data}})
				}
			}
		case "input_audio":
			if p.InputAudio != nil {
				mimeType := "audio/wav"
				if m, ok := audioMimeTypes[p.InputAudio.Format]; ok {
					mimeType = m
				}
				out = append(out, geminiPart{InlineData: &geminiInline{MimeType: mimeType, Data: p.InputAudio.Data}})
			}
		}
	}
	if len(out) == 0 {
		out = append(out, geminiPart{Text: ""})
	}
	return out
}
