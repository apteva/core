package core

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ProviderResponseState carries opaque, provider-specific response items that
// must be replayed on a later request. The generic thinking loop deliberately
// does not inspect Items. For example, stateless OpenAI Responses calls need
// the original reasoning/function-call output items (including encrypted
// reasoning) returned before a function_call_output.
type ProviderResponseState struct {
	Provider string            `json:"provider"`
	Items    []json.RawMessage `json:"items,omitempty"`
}

// Connection-pool sizing for LLM provider calls. Every thread in the instance
// shares llmHTTPClient, so these bound the socket cost of the whole fleet
// against a single provider host.
const (
	// defaultLLMMaxIdleConnsPerHost is the pooled keep-alive count per host.
	// Go's own default for a hand-built Transport is
	// http.DefaultMaxIdleConnsPerHost (2) — far below the concurrency a
	// multi-thread instance generates, which means nearly every request pays
	// a fresh TCP + TLS handshake.
	defaultLLMMaxIdleConnsPerHost = 64
	// defaultLLMMaxIdleConns is the pool total across all hosts. It must be
	// at least the per-host value or it silently becomes the real limit.
	defaultLLMMaxIdleConns = 256
	// defaultLLMMaxConnsPerHost caps connections per host including those in
	// use. Unlike the idle limits this one BLOCKS: once reached, further
	// requests wait for a free connection instead of opening another socket.
	// That makes it the instance's real concurrency knob against a provider,
	// and the backstop against file-descriptor exhaustion. 0 = unlimited.
	defaultLLMMaxConnsPerHost = 256
	// defaultLLMIdleConnTimeout matches http.DefaultTransport. A hand-built
	// Transport leaves this zero, meaning idle connections are retained
	// forever.
	defaultLLMIdleConnTimeout = 90 * time.Second
)

// newLLMTransport builds the shared provider transport.
//
// ForceAttemptHTTP2 is required, not optional: net/http disables automatic
// HTTP/2 negotiation whenever a custom DialContext, Dial, DialTLS, or
// TLSClientConfig is set, and this transport sets DialContext for the dial
// timeout. Without the flag every provider call falls back to HTTP/1.1, where
// concurrent requests cannot share a connection at all — N in-flight requests
// require N sockets no matter how the pool is sized. With HTTP/2 they
// multiplex over a handful.
func newLLMTransport() *http.Transport {
	return &http.Transport{
		ResponseHeaderTimeout: llmResponseHeaderTimeout(),
		DialContext: (&net.Dialer{
			Timeout:   10 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          llmMaxIdleConns(),
		MaxIdleConnsPerHost:   llmMaxIdleConnsPerHost(),
		MaxConnsPerHost:       llmMaxConnsPerHost(),
		IdleConnTimeout:       defaultLLMIdleConnTimeout,
	}
}

// llmHTTPClient is a shared HTTP client for all LLM provider calls.
// It uses a response header timeout to catch dead provider requests but no
// overall timeout since streaming responses can legitimately take minutes.
var llmHTTPClient = &http.Client{
	Transport: newLLMTransport(),
}

func llmResponseHeaderTimeout() time.Duration {
	if v := os.Getenv("APTEVA_LLM_RESPONSE_HEADER_TIMEOUT"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return time.Duration(n) * time.Second
		}
	}
	return 180 * time.Second
}

// envPositiveInt reads a strictly-positive integer override, falling back to
// def for unset, unparseable, or non-positive values.
func envPositiveInt(name string, def int) int {
	if v := os.Getenv(name); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return def
}

func llmMaxIdleConnsPerHost() int {
	return envPositiveInt("APTEVA_LLM_MAX_IDLE_CONNS_PER_HOST", defaultLLMMaxIdleConnsPerHost)
}

func llmMaxIdleConns() int {
	return envPositiveInt("APTEVA_LLM_MAX_IDLE_CONNS", defaultLLMMaxIdleConns)
}

// llmMaxConnsPerHost accepts 0 explicitly, unlike the idle limits, because 0
// is a meaningful value here: it restores unlimited connections per host.
func llmMaxConnsPerHost() int {
	if v := os.Getenv("APTEVA_LLM_MAX_CONNS_PER_HOST"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return defaultLLMMaxConnsPerHost
}

// streamIdleTimeout is how long we wait between bytes on a streaming
// provider response before declaring the stream stalled. Not every provider
// sends keepalives, so a model that reasons silently at a high effort looks
// the same as a dead connection for minutes. The limit matches the one for
// the first byte. Override with APTEVA_STREAM_IDLE_TIMEOUT=<seconds>.
func streamIdleTimeout() time.Duration {
	if v := os.Getenv("APTEVA_STREAM_IDLE_TIMEOUT"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return time.Duration(n) * time.Second
		}
	}
	return 180 * time.Second
}

// extractProviderRequestIDs pulls known request-id headers from an
// HTTP response so we can tag telemetry with values the provider's own
// support can grep. Different vendors ship different headers:
//
//	Fireworks:  x-request-id
//	Anthropic:  request-id, x-request-id
//	OpenAI:     openai-request-id, x-request-id
//	Google:     x-request-id, x-goog-request-id
//
// Return as a name=value map preserving order of known headers we
// checked; keeps the logs readable.
func extractProviderRequestIDs(h http.Header) map[string]string {
	candidates := []string{
		"x-request-id",
		"x-fw-request-id",
		"fireworks-request-id",
		"openai-request-id",
		"request-id",
		"x-goog-request-id",
	}
	out := map[string]string{}
	for _, name := range candidates {
		if v := h.Get(name); v != "" {
			out[name] = v
		}
	}
	return out
}

// ErrStreamIdleTimeout is returned by a stream reader that went silent
// for longer than the idle window. Callers can branch on it to tag
// telemetry as a stall instead of a generic I/O error.
var ErrStreamIdleTimeout = errors.New("stream idle timeout (provider went silent mid-response)")

// idleReader wraps an io.ReadCloser with a per-read idle timer. Every
// Read resets the timer; if the timer fires (no bytes for idleTimeout),
// the underlying body is closed, the next Read returns
// ErrStreamIdleTimeout, and the connection goroutine unblocks cleanly.
//
// We rely on the HTTP server eventually flushing SOMETHING on a healthy
// stream (even an SSE comment `: keepalive\n\n` counts). A fully silent
// stall that lasts past idleTimeout is by definition unrecoverable
// from the client side — the right move is to abort and let the think
// loop retry on the next iteration.
type idleReader struct {
	body        io.ReadCloser
	timer       *time.Timer
	idleTimeout time.Duration
	onStall     func() // called when the timer fires; receiver can log
	mu          sync.Mutex
	closed      bool
	stalled     bool
}

func newIdleReader(body io.ReadCloser, idleTimeout time.Duration, onStall func()) *idleReader {
	ir := &idleReader{body: body, idleTimeout: idleTimeout, onStall: onStall}
	ir.timer = time.AfterFunc(idleTimeout, ir.fireStall)
	return ir
}

func (ir *idleReader) fireStall() {
	ir.mu.Lock()
	ir.stalled = true
	ir.mu.Unlock()
	if ir.onStall != nil {
		ir.onStall()
	}
	// Closing the body causes the in-flight Read to unblock with an
	// error immediately, which is what we want.
	_ = ir.body.Close()
}

func (ir *idleReader) Read(p []byte) (int, error) {
	n, err := ir.body.Read(p)
	if n > 0 {
		// Every byte resets the idle window — healthy activity keeps
		// the connection alive indefinitely.
		ir.timer.Reset(ir.idleTimeout)
	}
	if err != nil {
		ir.mu.Lock()
		stalled := ir.stalled
		ir.mu.Unlock()
		if stalled {
			return n, ErrStreamIdleTimeout
		}
	}
	return n, err
}

func (ir *idleReader) Close() error {
	ir.mu.Lock()
	if ir.closed {
		ir.mu.Unlock()
		return nil
	}
	ir.closed = true
	ir.mu.Unlock()
	ir.timer.Stop()
	return ir.body.Close()
}

// NativeTool defines a tool sent to the provider API.
type NativeTool struct {
	serializedBytes int
	Name            string         `json:"name"`
	Description     string         `json:"description"`
	Parameters      map[string]any `json:"parameters"` // JSON Schema
}

// NativeToolCall is a structured tool call returned by the provider.
type NativeToolCall struct {
	ID               string            `json:"id"`                       // provider call ID for matching results
	OutputItemID     string            `json:"output_item_id,omitempty"` // Responses output item ID (fc_...), distinct from call ID
	Status           string            `json:"status,omitempty"`         // Responses output item status for exact replay/debugging
	Name             string            `json:"name"`
	Args             map[string]string `json:"args"`
	CanonicalArgs    json.RawMessage   `json:"canonical_args,omitempty"`    // typed arguments retained for exact replay
	RawArgs          string            `json:"-"`                           // exact transient provider JSON; emitted to bounded telemetry, never persisted
	ThoughtSignature string            `json:"thought_signature,omitempty"` // Gemini: encrypted reasoning state
}

// ToolResult is sent back to the provider after executing a tool.
type ToolResult struct {
	Silent             bool               `json:"silent,omitempty"` // successful completion that does not request another model turn
	journaled          bool               // async result already saved before delivery to the loop
	DirectReceipt      *ThreadWorkReceipt `json:"direct_receipt,omitempty"` // Core-authored, not tool-controlled
	CallID             string             `json:"call_id"`
	ToolName           string             `json:"tool_name,omitempty"`
	Content            string             `json:"content"`          // full text for first consumption; bounded archive preview thereafter
	Images             []ToolImage        `json:"images,omitempty"` // images the tool returned, in order, each labelled
	IsError            bool               `json:"is_error,omitempty"`
	OriginalChars      int                `json:"original_chars,omitempty"`
	OriginalBytes      int                `json:"original_bytes,omitempty"`
	OriginalImageBytes int                `json:"original_image_bytes,omitempty"`
	SHA256             string             `json:"sha256,omitempty"`
	ArchiveRef         string             `json:"archive_ref,omitempty"`
	ContentIsPreview   bool               `json:"content_is_preview,omitempty"`
	NotArchived        bool               `json:"not_archived,omitempty"` // the archive was full; Content is all that was kept
}

// BuiltinTool defines a provider-side tool (executed by the LLM provider, not by us).
type BuiltinTool struct {
	Type string `json:"type"` // e.g. "code_execution_20250825", "code_interpreter"
	Name string `json:"name"` // e.g. "code_execution", "code_interpreter"
}

// ServerToolResult is the result of a built-in tool executed server-side.
type ServerToolResult struct {
	ToolName string `json:"tool_name"`
	Code     string `json:"code,omitempty"`   // code that was executed
	Output   string `json:"output,omitempty"` // stdout/result
	Error    string `json:"error,omitempty"`  // stderr if any
}

// ChatResponse is the structured return from Chat().
type ChatResponse struct {
	Text                     string                 // streamed text content
	Reasoning                string                 // accumulated chain-of-thought (Fireworks reasoning_content / OpenRouter reasoning); empty when the provider didn't emit any
	RequestedReasoningEffort string                 // agent-level effort requested for this call (auto when no explicit choice was made)
	EffectiveReasoningEffort string                 // effort sent/accepted by the provider, or provider-default when an optional control was rejected
	Provider                 string                 // provider that served this attempt
	Model                    string                 // concrete provider model used for this attempt
	ProviderTiming           ProviderTiming         // transport phase timings, when reported by the provider
	ToolCalls                []NativeToolCall       // structured tool calls WE need to execute
	ServerResults            []ServerToolResult     // tools the PROVIDER already executed
	GeneratedFiles           []FileRef              // hosted artifacts; metadata only, bytes remain in the gateway
	ProviderState            *ProviderResponseState // opaque provider output items needed for stateless continuation
	Truncated                string                 // provider stop reason when the answer is still cut off at the output limit after Core asked for the rest; empty for a complete answer
	Usage                    TokenUsage
}

// ProviderTiming separates provider/gateway latency from model output time.
// Durations are measured from the start of one Chat call. Pointer fields
// distinguish an immediate 0ms phase from a phase that was never reached.
type ProviderTiming struct {
	RequestAttempts    int               `json:"request_attempts,omitempty"`
	ResponseHeadersMs  *int64            `json:"response_headers_ms,omitempty"`
	FirstChunkMs       *int64            `json:"first_chunk_ms,omitempty"`
	FirstToolCallMs    *int64            `json:"first_tool_call_ms,omitempty"`
	CompletionMs       int64             `json:"completion_ms"`
	StreamChunks       int               `json:"stream_chunks,omitempty"`
	TerminalPhase      string            `json:"terminal_phase,omitempty"`
	ProviderRequestIDs map[string]string `json:"provider_request_ids,omitempty"`
}

// LLMProvider abstracts the LLM API call.
// All thinking, threading, tool handling stays in the Thinker.
// The provider only handles: send messages → get streaming response.
type LLMProvider interface {
	// Chat sends messages and streams the response.
	// ctx is propagated to the underlying HTTP request so cancellation
	// (user abort, shutdown) unblocks an in-flight stream cleanly.
	// tools: native tool definitions to include in the request (nil = no tools).
	// onChunk is called for each text token chunk as it arrives.
	// onThinking is called for each reasoning/thinking token (separate from output).
	// onToolChunk is called for each tool argument chunk as it streams
	// (toolName, callID, argChunk). callID disambiguates two parallel
	// calls of the same tool in one response — providers pass their own
	// stable per-call id (tc.Index for OpenAI, content_block id for
	// Anthropic). Empty string is acceptable.
	// Returns ChatResponse with text, tool calls, and usage.
	Chat(ctx context.Context, messages []Message, model string, tools []NativeTool, onChunk func(string), onThinking func(string), onToolChunk func(toolName, callID, chunk string)) (ChatResponse, error)

	// Models returns model IDs for each tier.
	Models() map[ModelTier]string

	// Name returns the provider name for display/telemetry.
	Name() string

	// CostPer1M returns pricing per 1M tokens: (input, cached, output).
	CostPer1M() (float64, float64, float64)

	// SupportsNativeTools returns true if this provider handles structured tool calling.
	SupportsNativeTools() bool

	// AvailableBuiltinTools returns built-in tools this provider supports.
	AvailableBuiltinTools() []BuiltinTool

	// SetBuiltinTools enables specific built-in tools.
	SetBuiltinTools(tools []string)

	// WithBuiltins returns a shallow clone of this provider with only the specified builtins enabled.
	// If builtins is nil, returns the provider unchanged (inherit all).
	WithBuiltins(builtins []string) LLMProvider
}

// ReasoningProvider is an optional LLMProvider extension for APIs that
// support request-level reasoning or thinking effort controls.
type ReasoningProvider interface {
	WithReasoning(settings ReasoningSettings) LLMProvider
}

// createRealtimeProviderByName creates a RealtimeProvider by name,
// returning nil if the required API key is missing or the name is
// unknown. Mirrors createProviderByName but for the realtime
// interface. Realtime providers are NEVER auto-detected — callers
// must opt in explicitly via config (cfg.Providers[] + RealtimeEnabled).
func createRealtimeProviderByName(name string) RealtimeProvider {
	if spec, ok := voiceAdapters[name]; ok {
		return spec.fromEnv(name)
	}
	switch name {
	case "openai-realtime":
		if key := os.Getenv("OPENAI_API_KEY"); key != "" {
			return NewOpenAIRealtimeProvider(key)
		}
	case "xai-realtime":
		if key := os.Getenv("XAI_API_KEY"); key != "" {
			return NewXAIRealtimeProvider(key)
		}
	case "google-realtime":
		if key := os.Getenv("GOOGLE_API_KEY"); key != "" {
			return NewGoogleRealtimeProvider(key)
		}
	}
	return nil
}

// isRealtimeProviderName returns true if the given name belongs to a
// known realtime provider. Used to route registration in
// buildProviderPool without trying both factories blindly.
func isRealtimeProviderName(name string) bool {
	if _, ok := voiceAdapters[name]; ok {
		return true
	}
	switch name {
	case "openai-realtime", "xai-realtime", "google-realtime":
		return true
	}
	return false
}

// createProviderByName creates a provider by name, returning nil if the required API key is missing.
func createProviderByName(name string) LLMProvider {
	switch name {
	case "managed":
		if endpoint, token := os.Getenv("APTEVA_MANAGED_LLM_URL"), os.Getenv("APTEVA_API_KEY"); endpoint != "" && token != "" {
			return NewManagedProvider(endpoint, token)
		}
	case "fireworks":
		if key := os.Getenv("FIREWORKS_API_KEY"); key != "" {
			return NewFireworksProvider(key)
		}
	case "opencode-go":
		if key := os.Getenv("OPENCODE_GO_API_KEY"); key != "" {
			return NewOpenCodeGoProvider(key)
		}
	case "openai":
		if key := os.Getenv("OPENAI_API_KEY"); key != "" {
			return NewOpenAINativeProvider(key)
		}
	case "openai-codex":
		if token := os.Getenv("OPENAI_CODEX_ACCESS_TOKEN"); token != "" {
			return NewOpenAICodexProvider(token)
		}
	case "grok-build":
		if token := os.Getenv("GROK_BUILD_ACCESS_TOKEN"); token != "" {
			return NewGrokBuildProvider(token)
		}
	case "claude-subscription":
		// Served by the local Apteva Server, which runs the model through
		// the owner's signed-in Claude CLI. Core only sees an
		// OpenAI-compatible endpoint authenticated with its own core key.
		serverURL := strings.TrimRight(strings.TrimSpace(os.Getenv("SERVER_URL")), "/")
		token := os.Getenv("APTEVA_API_KEY")
		if os.Getenv("CLAUDE_SUBSCRIPTION_CONNECTION_ID") != "" && serverURL != "" && token != "" {
			return NewClaudeSubscriptionProvider(serverURL+"/api/llm/claude-subscription/chat/completions", token)
		}
	case "anthropic":
		if key := os.Getenv("ANTHROPIC_API_KEY"); key != "" {
			return NewAnthropicProvider(key)
		}
	case "google":
		if key := os.Getenv("GOOGLE_API_KEY"); key != "" {
			return NewGoogleProvider(key)
		}
	case "xai":
		if key := os.Getenv("XAI_API_KEY"); key != "" {
			return NewXAIProvider(key)
		}
	case "ollama":
		// Require explicit OLLAMA_HOST. Previously we silently defaulted
		// to http://localhost:11434, which meant every install with no
		// LLM credentials at all got a "phantom" Ollama provider that
		// ALWAYS failed at request time (no Ollama running). When Ollama
		// was first in the auto-detect list, the result was an llama3.1
		// 404 every iteration before falling back to whichever real
		// provider was actually configured. Opt-in only.
		host := os.Getenv("OLLAMA_HOST")
		if host == "" {
			return nil
		}
		return NewOllamaProvider(host)
	case "nvidia":
		// NIM (NVIDIA Inference Microservices) — OpenAI-compatible REST
		// endpoint hosted at integrate.api.nvidia.com. See
		// provider_openai.go:NewNvidiaProvider for the default model
		// slugs.
		if key := os.Getenv("NVIDIA_API_KEY"); key != "" {
			return NewNvidiaProvider(key)
		}
	case "apteva-models":
		// Apteva's own model service. The base URL is optional: set it to
		// point at another deployment of the service.
		if key := os.Getenv("APTEVA_MODELS_API_KEY"); key != "" {
			return NewAptevaModelsProvider(key, os.Getenv("APTEVA_MODELS_BASE_URL"))
		}
	case "venice":
		// Venice AI — privacy-focused OpenAI-compatible gateway with a
		// large rotating model catalog (Llama, Qwen, GLM, Mistral,
		// plus Claude/Grok/Gemini reseller variants). See
		// provider_openai.go:NewVeniceProvider.
		if key := os.Getenv("VENICE_API_KEY"); key != "" {
			return NewVeniceProvider(key)
		}
	}
	return nil
}

// applyModelOverrides sets model overrides on a provider from a config map.
func applyModelOverrides(provider LLMProvider, models map[string]string) {
	if models == nil {
		return
	}
	large := models["large"]
	medium := models["medium"]
	small := models["small"]

	switch p := provider.(type) {
	case *GoogleProvider:
		p.setTierModels(large, medium, small)
	case *OpenAICompatProvider:
		if large != "" {
			p.models[ModelLarge] = large
		}
		if medium != "" {
			p.models[ModelMedium] = medium
		}
		if small != "" {
			p.models[ModelSmall] = small
		}
	case *OpenCodeGoProvider:
		if large != "" {
			p.compat.models[ModelLarge] = large
		}
		if medium != "" {
			p.compat.models[ModelMedium] = medium
		}
		if small != "" {
			p.compat.models[ModelSmall] = small
		}
	case *XAIProvider:
		if large != "" {
			p.compat.models[ModelLarge] = large
		}
		if medium != "" {
			p.compat.models[ModelMedium] = medium
		}
		if small != "" {
			p.compat.models[ModelSmall] = small
		}
	case *OpenAINativeProvider:
		if large != "" {
			p.models[ModelLarge] = large
		}
		if medium != "" {
			p.models[ModelMedium] = medium
		}
		if small != "" {
			p.models[ModelSmall] = small
		}
	case *AnthropicProvider:
		if large != "" {
			p.models[ModelLarge] = large
		}
		if medium != "" {
			p.models[ModelMedium] = medium
		}
		if small != "" {
			p.models[ModelSmall] = small
		}
	}
}

// ProviderPool holds multiple LLM providers keyed by name.
// Supports default selection and fallback on error.
//
// Realtime providers (RealtimeProvider) live in a separate map so the
// existing LLM-provider plumbing (Default, Fallback, ProviderSummary,
// etc.) stays untouched. A name can in principle appear in both maps
// if a vendor offers both APIs, though in practice they're distinct
// (e.g. "openai" text vs "openai-realtime").
type ProviderPool struct {
	providers         map[string]LLMProvider      // "fireworks" → instance
	order             []string                    // provider names in config order (fallback order)
	default_          string                      // default provider name
	realtimeProviders map[string]RealtimeProvider // "openai-realtime" → instance
	realtimeOrder     []string                    // realtime names in registration order
	realtimeDefault   string                      // default realtime provider name
	unavailable       *unavailableProvider        // chosen default this core cannot run; never replaced by another provider
	health            *providerHealth             // providers skipped after credential failures; shared with the pool this one replaced when providers are unchanged
}

// Get returns a provider by name, or nil if not found.
func (pp *ProviderPool) Get(name string) LLMProvider {
	if pp == nil {
		return nil
	}
	return pp.providers[name]
}

// Default returns the default provider.
func (pp *ProviderPool) Default() LLMProvider {
	if pp == nil {
		return nil
	}
	if p, ok := pp.providers[pp.default_]; ok {
		return p
	}
	if pp.unavailable != nil {
		return pp.unavailable
	}
	// Fallback: first available
	if len(pp.order) > 0 {
		return pp.providers[pp.order[0]]
	}
	return nil
}

// DefaultName returns the name of the default provider.
func (pp *ProviderPool) DefaultName() string {
	if pp == nil {
		return ""
	}
	return pp.default_
}

// Names returns all provider names in config order.
func (pp *ProviderPool) Names() []string {
	if pp == nil {
		return nil
	}
	return pp.order
}

// Fallback returns the next provider in the fallback chain after the excluded one.
func (pp *ProviderPool) Fallback(exclude string) LLMProvider {
	if pp == nil {
		return nil
	}
	for _, name := range pp.order {
		if name != exclude {
			if p, ok := pp.providers[name]; ok {
				return p
			}
		}
	}
	return nil
}

// Count returns the number of providers in the pool.
func (pp *ProviderPool) Count() int {
	if pp == nil {
		return 0
	}
	return len(pp.providers)
}

// HasRealtimeProvider reports whether any RealtimeProvider is
// registered. Used as one half of the realtime feature gate (the
// other being Config.RealtimeEnabled): if no provider is registered,
// the main thread is never told realtime exists and spawn rejects
// realtime=true.
func (pp *ProviderPool) HasRealtimeProvider() bool {
	return pp != nil && len(pp.realtimeProviders) > 0
}

// RealtimeDefault returns the default RealtimeProvider, or nil if
// none registered.
func (pp *ProviderPool) RealtimeDefault() RealtimeProvider {
	if pp == nil {
		return nil
	}
	if p, ok := pp.realtimeProviders[pp.realtimeDefault]; ok {
		return p
	}
	if len(pp.realtimeOrder) > 0 {
		return pp.realtimeProviders[pp.realtimeOrder[0]]
	}
	return nil
}

// RealtimeByName returns a RealtimeProvider by name, or nil.
func (pp *ProviderPool) RealtimeByName(name string) RealtimeProvider {
	if pp == nil {
		return nil
	}
	if p := pp.realtimeProviders[name]; p != nil {
		return p
	}
	// API integrations expose one vendor; transport companions are internal.
	return pp.realtimeProviders[name+"-realtime"]
}

// RealtimeNames returns all registered realtime provider names.
func (pp *ProviderPool) RealtimeNames() []string {
	if pp == nil {
		return nil
	}
	return pp.realtimeOrder
}

// ProviderSummary returns a description of a provider for system prompt injection.
func (pp *ProviderPool) ProviderSummary(name string) string {
	p, ok := pp.providers[name]
	if !ok {
		return ""
	}
	models := p.Models()
	summary := name
	if name == pp.default_ {
		summary += " (default)"
	}
	summary += " — models:"
	for _, tier := range []ModelTier{ModelLarge, ModelMedium, ModelSmall} {
		if m, ok := models[tier]; ok && m != "" {
			summary += " " + tier.String() + "=" + m
		}
	}
	builtins := p.AvailableBuiltinTools()
	if len(builtins) > 0 {
		summary += "\n    built-in:"
		for _, bt := range builtins {
			summary += " " + bt.Name
		}
	}
	if _, ok := p.(ReasoningProvider); ok {
		summary += "\n    reasoning: auto none minimal low medium high xhigh max ultra persistent"
	}
	return summary
}

func validateProviderOutputLimit(pc ProviderConfig) error {
	if pc.MaxOutputTokens < 0 || pc.MaxOutputTokens > 64000 || (pc.MaxOutputTokens > 0 && pc.Name != "anthropic") {
		return fmt.Errorf("provider %q: max_output_tokens is supported for anthropic only and must be between 0 and 64000 (got %d)", pc.Name, pc.MaxOutputTokens)
	}
	return nil
}

// buildProviderPool creates a ProviderPool from config + env vars.
// Priority: CORE_PROVIDER env → config.json providers → auto-detect from API keys.
func buildProviderPool(cfg *Config) (*ProviderPool, error) {
	return buildProviderPoolWithCapabilities(cfg, true)
}

// Configuration validation must not replace the live capability table.
func buildProviderPoolWithCapabilities(cfg *Config, activate bool) (*ProviderPool, error) {
	pool := &ProviderPool{
		providers:         map[string]LLMProvider{},
		realtimeProviders: map[string]RealtimeProvider{},
	}
	capabilities := map[string]ModelCapabilities{}

	// 1. Config providers array
	configs := cfg.GetProviders()
	for _, pc := range configs {
		if err := validateProviderOutputLimit(pc); err != nil {
			return nil, err
		}
		// Route realtime providers to their own map. Gated on
		// Config.RealtimeEnabled: when off, realtime entries are
		// silently skipped so HasRealtimeProvider() returns false and
		// the feature is completely invisible to main.
		if isRealtimeProviderName(pc.Name) {
			if len(pc.Builtins) > 0 {
				return nil, fmt.Errorf("provider %q does not support configurable hosted builtins", pc.Name)
			}
			if !cfg.RealtimeEnabledFlag() {
				continue
			}
			rp := createRealtimeProviderByName(pc.Name)
			if rp == nil {
				continue
			}
			if configurable, ok := rp.(configurableRealtimeProvider); ok {
				configurable.applyRealtimeConfig(pc)
			}
			pool.realtimeProviders[pc.Name] = rp
			pool.realtimeOrder = append(pool.realtimeOrder, pc.Name)
			if pc.Default {
				pool.realtimeDefault = pc.Name
			}
			continue
		}
		p := createProviderByName(pc.Name)
		if p == nil {
			// Keep an explicit default even when it can't run here, so the
			// agent reports it rather than running on another provider.
			if pc.Default {
				pool.markDefaultUnavailable(pc.Name)
			}
			continue
		}
		if pc.ServiceTier != "" {
			native, ok := p.(*OpenAINativeProvider)
			if !ok || native.Name() != "openai-codex" {
				return nil, fmt.Errorf("provider %q does not support service_tier", pc.Name)
			}
			tier, err := normalizeCodexServiceTier(pc.ServiceTier)
			if err != nil {
				return nil, err
			}
			p = native.WithServiceTier(tier)
		}
		applyModelOverrides(p, pc.Models)
		for id, caps := range pc.ModelCapabilities {
			capabilities[id] = caps
		}
		if anthropic, ok := p.(*AnthropicProvider); ok {
			anthropic.maxOutputTokens = pc.MaxOutputTokens
		}
		if native, ok := p.(*OpenAINativeProvider); ok {
			native.modelCapabilities = cloneModelCapabilitiesMap(pc.ModelCapabilities)
		}
		if err := configureProviderBuiltins(p, pc); err != nil {
			return nil, err
		}
		pool.providers[pc.Name] = p
		pool.order = append(pool.order, pc.Name)
		if pc.Default {
			pool.default_ = pc.Name
			pool.unavailable = nil
		}
	}

	// 2. CORE_PROVIDER env override (force default)
	if explicit := os.Getenv("CORE_PROVIDER"); explicit != "" {
		if _, ok := pool.providers[explicit]; !ok {
			p := createProviderByName(explicit)
			if p == nil {
				return nil, fmt.Errorf("provider %q requested via CORE_PROVIDER but required API key not set", explicit)
			}
			pool.providers[explicit] = p
			pool.order = append([]string{explicit}, pool.order...)
		}
		pool.default_ = explicit
		pool.unavailable = nil
	}

	// 3. Auto-detect from API keys if nothing configured.
	//
	// Order matters: the first provider whose key is set becomes the
	// default. opencode-go is preferred over token-billed providers
	// because it's a flat-rate subscription — if the user configured
	// it, they want it used (otherwise the per-token providers below
	// will silently win and burn budget). Ollama is last because it
	// requires OLLAMA_HOST set explicitly and only returns non-nil
	// when the user has it running.
	if len(pool.providers) == 0 && pool.unavailable == nil {
		for _, name := range []string{"opencode-go", "fireworks", "anthropic", "google", "openai", "xai", "venice", "nvidia", "apteva-models", "ollama"} {
			if p := createProviderByName(name); p != nil {
				pool.providers[name] = p
				pool.order = append(pool.order, name)
			}
		}
	}

	if len(pool.providers) == 0 && pool.unavailable == nil {
		return nil, fmt.Errorf("no LLM provider configured — set FIREWORKS_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY, XAI_API_KEY, or OLLAMA_HOST")
	}
	// One configured API integration supplies text and voice credentials.
	// Explicit legacy companion entries retain priority and defaults.
	if cfg.RealtimeEnabledFlag() {
		for _, pc := range configs {
			name := pc.Name + "-realtime"
			if pool.Get(pc.Name) == nil || !isRealtimeProviderName(name) {
				continue
			}
			if existing := pool.realtimeProviders[name]; existing != nil {
				// New voice fields on the primary integration are explicit user
				// overrides, including when an older server injects a companion.
				if c, ok := existing.(configurableRealtimeProvider); ok {
					c.applyRealtimeConfig(ProviderConfig{Models: pc.RealtimeModels, RealtimeVoice: pc.RealtimeVoice})
				}
				continue
			}
			rp := createRealtimeProviderByName(name)
			if rp == nil {
				continue
			}
			if c, ok := rp.(configurableRealtimeProvider); ok {
				c.applyRealtimeConfig(ProviderConfig{Models: pc.RealtimeModels, RealtimeVoice: pc.RealtimeVoice})
			}
			pool.realtimeProviders[name] = rp
			pool.realtimeOrder = append(pool.realtimeOrder, name)
		}
	}

	// Default = first with Default flag, or first in order
	if pool.default_ == "" && len(pool.order) > 0 {
		pool.default_ = pool.order[0]
	}

	// 4. Env model overrides (highest priority for models, applied to default)
	envModels := map[string]string{}
	if v := os.Getenv("CORE_MODEL_LARGE"); v != "" {
		envModels["large"] = v
	}
	if v := os.Getenv("CORE_MODEL_MEDIUM"); v != "" {
		envModels["medium"] = v
	}
	if v := os.Getenv("CORE_MODEL_SMALL"); v != "" {
		envModels["small"] = v
	}
	if len(envModels) > 0 {
		if def := pool.Default(); def != nil {
			applyModelOverrides(def, envModels)
		}
	}

	if activate {
		resetRuntimeModelCapabilities()
		registerModelCapabilities(capabilities)
	}
	return pool, nil
}

// selectProvider picks the default provider from a pool. Backward-compatible wrapper.
func selectProvider(cfg *Config) (LLMProvider, error) {
	pool, err := buildProviderPool(cfg)
	if err != nil {
		return nil, err
	}
	return pool.Default(), nil
}

// availableProviders returns all providers that have credentials configured.
func availableProviders() []LLMProvider {
	var providers []LLMProvider
	if key := os.Getenv("FIREWORKS_API_KEY"); key != "" {
		providers = append(providers, NewFireworksProvider(key))
	}
	if key := os.Getenv("OPENCODE_GO_API_KEY"); key != "" {
		providers = append(providers, NewOpenCodeGoProvider(key))
	}
	if key := os.Getenv("OPENAI_API_KEY"); key != "" {
		providers = append(providers, NewOpenAIProvider(key))
	}
	if key := os.Getenv("ANTHROPIC_API_KEY"); key != "" {
		providers = append(providers, NewAnthropicProvider(key))
	}
	if key := os.Getenv("GOOGLE_API_KEY"); key != "" {
		providers = append(providers, NewGoogleProvider(key))
	}
	if key := os.Getenv("XAI_API_KEY"); key != "" {
		providers = append(providers, NewXAIProvider(key))
	}
	if host := os.Getenv("OLLAMA_HOST"); host != "" {
		providers = append(providers, NewOllamaProvider(host))
	}
	if key := os.Getenv("NVIDIA_API_KEY"); key != "" {
		providers = append(providers, NewNvidiaProvider(key))
	}
	return providers
}

// calculateCostForProvider computes cost using the provider's pricing.
func calculateCostForProvider(provider LLMProvider, usage TokenUsage) float64 {
	inputPer1M, cachedPer1M, outputPer1M := provider.CostPer1M()
	uncached := usage.PromptTokens - usage.CachedTokens
	if uncached < 0 {
		uncached = 0
	}
	return (float64(uncached)*inputPer1M +
		float64(usage.CachedTokens)*cachedPer1M +
		float64(usage.CompletionTokens)*outputPer1M) / 1_000_000
}

func calculateCostForRealtimeProvider(provider RealtimeProvider, model string, usage RealtimeUsage) float64 {
	pricing := provider.Pricing(model)
	uncachedText := max(0, usage.TextInputTokens-usage.TextCachedTokens)
	uncachedAudio := max(0, usage.AudioInputTokens-usage.AudioCachedTokens)
	return (float64(uncachedText)*pricing.TextInput+
		float64(usage.TextCachedTokens)*pricing.TextCachedInput+
		float64(usage.TextOutputTokens)*pricing.TextOutput+
		float64(uncachedAudio)*pricing.AudioInput+
		float64(usage.AudioCachedTokens)*pricing.AudioCachedInput+
		float64(usage.AudioOutputTokens)*pricing.AudioOutput)/1_000_000 +
		usage.AudioInputSeconds/60*pricing.AudioInputPerMinute +
		usage.AudioOutputSeconds/60*pricing.AudioOutputPerMinute +
		float64(usage.TextInputMessages)*pricing.TextInputPerMessage +
		usage.SessionSeconds/60*pricing.SessionPerMinute
}
