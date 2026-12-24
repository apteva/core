package core

import (
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gobwas/ws"
	"github.com/gobwas/ws/wsutil"
)

const googleRealtimeEndpoint = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"

// GoogleRealtimeProvider implements the Gemini Live bidirectional WebSocket
// API. Gemini uses its own BidiGenerateContent protocol, so only the generic
// RealtimeProvider boundary is shared with OpenAI/xAI sessions.
type GoogleRealtimeProvider struct {
	apiKey       string
	models       map[ModelTier]string
	endpoint     string
	defaultVoice string
}

func NewGoogleRealtimeProvider(apiKey string) *GoogleRealtimeProvider {
	return &GoogleRealtimeProvider{
		apiKey:       apiKey,
		endpoint:     googleRealtimeEndpoint,
		defaultVoice: "Kore",
		models: map[ModelTier]string{
			ModelLarge:  "gemini-3.8-live",
			ModelMedium: "gemini-3.8-live",
			ModelSmall:  "gemini-3.8-live",
		},
	}
}

func (p *GoogleRealtimeProvider) Name() string { return "google-realtime" }

func (p *GoogleRealtimeProvider) RealtimeCapabilities(string) RealtimeCapabilities {
	return RealtimeCapabilities{AudioTruncation: true, InputSpeechEvents: true}
}

func (p *GoogleRealtimeProvider) Models() map[ModelTier]string {
	out := make(map[ModelTier]string, len(p.models))
	for tier, model := range p.models {
		out[tier] = model
	}
	return out
}

func (p *GoogleRealtimeProvider) Pricing(model string) RealtimePricing {
	if pricing, ok := googleLiveModelPricing[strings.TrimPrefix(strings.TrimSpace(model), "models/")]; ok {
		return pricing
	}
	// Preserve the historical fallback for configured/pinned model aliases.
	return googleLiveModelPricing["gemini-3.1-flash-live-preview"]
}

func (p *GoogleRealtimeProvider) DefaultVoice() string {
	if strings.TrimSpace(p.defaultVoice) == "" {
		return "Kore"
	}
	return p.defaultVoice
}

// Gemini Live provides transcription as part of the session setup rather
// than through a separately named transcription model.
func (p *GoogleRealtimeProvider) DefaultTranscriptionModel() string { return "" }

func (p *GoogleRealtimeProvider) applyRealtimeConfig(config ProviderConfig) {
	applyRealtimeModelAndVoiceConfig(p.models, &p.defaultVoice, config)
}

func (p *GoogleRealtimeProvider) Open(ctx context.Context, opts RealtimeSessionOpts) (RealtimeSession, error) {
	return openGoogleRealtimeSession(ctx, p, opts)
}

func googleLiveThinkingLevel(reasoning string) string {
	switch strings.ToLower(strings.TrimSpace(reasoning)) {
	case "minimal", "none":
		return "minimal"
	case "low":
		return "low"
	case "medium":
		return "medium"
	case "high", "xhigh":
		return "high"
	default:
		return ""
	}
}

func googleLiveTools(tools []NativeTool) []map[string]any {
	if len(tools) == 0 {
		return nil
	}
	declarations := make([]map[string]any, 0, len(tools))
	for _, tool := range tools {
		declaration := map[string]any{
			"name":                 tool.Name,
			"parametersJsonSchema": geminiToolParameters(tool.Parameters),
		}
		if strings.TrimSpace(tool.Description) != "" {
			declaration["description"] = tool.Description
		}
		declarations = append(declarations, declaration)
	}
	return []map[string]any{{"functionDeclarations": declarations}}
}

func buildGoogleLiveSetup(opts RealtimeSessionOpts, defaultVoice string) ([]byte, error) {
	model := strings.TrimSpace(opts.Model)
	if model == "" {
		return nil, fmt.Errorf("google-realtime: realtime model is required")
	}
	if opts.AudioInFmt != "" && opts.AudioInFmt != AudioPCM16 {
		return nil, fmt.Errorf("google-realtime: input format %q is unsupported; use pcm16", opts.AudioInFmt)
	}
	if opts.AudioOutFmt != "" && opts.AudioOutFmt != AudioPCM16 {
		return nil, fmt.Errorf("google-realtime: output format %q is unsupported; use pcm16", opts.AudioOutFmt)
	}
	if opts.AudioOutRate != 0 && opts.AudioOutRate != 24000 {
		return nil, fmt.Errorf("google-realtime: output rate must be 24000 Hz")
	}
	voice := strings.TrimSpace(opts.Voice)
	if voice == "" {
		voice = defaultVoice
	}
	generation := map[string]any{
		"responseModalities": []string{"AUDIO"},
		"speechConfig": map[string]any{
			"voiceConfig": map[string]any{
				"prebuiltVoiceConfig": map[string]any{"voiceName": voice},
			},
		},
	}
	profile, err := googleLiveProfileWithOptions(opts)
	if err != nil {
		return nil, err
	}
	thinking, err := profile.thinkingConfig(opts.Reasoning)
	if err != nil {
		return nil, err
	}
	if thinking != nil {
		generation["thinkingConfig"] = thinking
	}
	normalizedTurnDetection, err := opts.TurnDetection.normalized()
	if err != nil {
		return nil, fmt.Errorf("google-realtime turn detection: %w", err)
	}
	turnDetection := normalizedTurnDetection.resolved()
	automaticActivityDetection := map[string]any{"disabled": false}
	switch turnDetection.StartSensitivity {
	case RealtimeSensitivityHigh:
		automaticActivityDetection["startOfSpeechSensitivity"] = "START_SENSITIVITY_HIGH"
	case RealtimeSensitivityLow:
		automaticActivityDetection["startOfSpeechSensitivity"] = "START_SENSITIVITY_LOW"
	}
	if turnDetection.PrefixPaddingMS > 0 {
		automaticActivityDetection["prefixPaddingMs"] = turnDetection.PrefixPaddingMS
	}
	switch turnDetection.EndSensitivity {
	case RealtimeSensitivityHigh:
		automaticActivityDetection["endOfSpeechSensitivity"] = "END_SENSITIVITY_HIGH"
	case RealtimeSensitivityLow:
		automaticActivityDetection["endOfSpeechSensitivity"] = "END_SENSITIVITY_LOW"
	}
	if turnDetection.SilenceDurationMS > 0 {
		automaticActivityDetection["silenceDurationMs"] = turnDetection.SilenceDurationMS
	}
	activityHandling := "START_OF_ACTIVITY_INTERRUPTS"
	if turnDetection.Interruption == RealtimeInterruptionDisable {
		activityHandling = "NO_INTERRUPTION"
	}
	setup := map[string]any{
		"model":             "models/" + strings.TrimPrefix(model, "models/"),
		"generationConfig":  generation,
		"systemInstruction": map[string]any{"parts": []map[string]any{{"text": realtimeToolInstructions(opts.Instructions, profile.asyncTools)}}},
		"realtimeInputConfig": map[string]any{
			"automaticActivityDetection": automaticActivityDetection,
			"activityHandling":           activityHandling,
			"turnCoverage":               "TURN_INCLUDES_ONLY_ACTIVITY",
		},
		"contextWindowCompression": map[string]any{"slidingWindow": map[string]any{}},
	}
	if opts.RestoreHistory && !profile.alpha {
		setup["historyConfig"] = map[string]any{"initialHistoryInClientContent": true}
	}
	if tools := googleLiveTools(opts.Tools); len(tools) > 0 {
		if profile.toolBehavior != "" {
			for _, declaration := range tools[0]["functionDeclarations"].([]map[string]any) {
				declaration["behavior"] = profile.toolBehavior
			}
		}
		setup["tools"] = tools
	}
	if opts.TranscribeInput {
		setup["inputAudioTranscription"] = map[string]any{}
	}
	setup["outputAudioTranscription"] = map[string]any{}
	return json.Marshal(map[string]any{"setup": setup})
}

type googleLiveInlineData struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

type googleLivePart struct {
	Text       string                `json:"text,omitempty"`
	Thought    bool                  `json:"thought,omitempty"`
	InlineData *googleLiveInlineData `json:"inlineData,omitempty"`
}

type googleLiveTranscription struct {
	Text string `json:"text"`
}

type googleLiveServerContent struct {
	InteractionStatus string `json:"interactionStatus,omitempty"`
	ModelTurn         *struct {
		Parts []googleLivePart `json:"parts"`
	} `json:"modelTurn,omitempty"`
	GenerationComplete  bool                     `json:"generationComplete,omitempty"`
	TurnComplete        bool                     `json:"turnComplete,omitempty"`
	Interrupted         bool                     `json:"interrupted,omitempty"`
	InputTranscription  *googleLiveTranscription `json:"inputTranscription,omitempty"`
	OutputTranscription *googleLiveTranscription `json:"outputTranscription,omitempty"`
}

type googleLiveFunctionCall struct {
	ID   string         `json:"id"`
	Name string         `json:"name"`
	Args map[string]any `json:"args"`
}

type googleLiveTokenDetail struct {
	Modality   string `json:"modality"`
	TokenCount int    `json:"tokenCount"`
}

type googleLiveUsage struct {
	PromptTokenCount        int                     `json:"promptTokenCount"`
	CachedContentTokenCount int                     `json:"cachedContentTokenCount"`
	ResponseTokenCount      int                     `json:"responseTokenCount"`
	ThoughtsTokenCount      int                     `json:"thoughtsTokenCount"`
	TotalTokenCount         int                     `json:"totalTokenCount"`
	PromptTokensDetails     []googleLiveTokenDetail `json:"promptTokensDetails"`
	CacheTokensDetails      []googleLiveTokenDetail `json:"cacheTokensDetails"`
	ResponseTokensDetails   []googleLiveTokenDetail `json:"responseTokensDetails"`
}

type googleLiveServerMessage struct {
	InteractionStatus string                   `json:"interactionStatus,omitempty"`
	SetupComplete     json.RawMessage          `json:"setupComplete,omitempty"`
	ServerContent     *googleLiveServerContent `json:"serverContent,omitempty"`
	ToolCall          *struct {
		FunctionCalls []googleLiveFunctionCall `json:"functionCalls"`
	} `json:"toolCall,omitempty"`
	ToolCallCancellation *struct {
		IDs []string `json:"ids"`
	} `json:"toolCallCancellation,omitempty"`
	GoAway *struct {
		TimeLeft string `json:"timeLeft"`
	} `json:"goAway,omitempty"`
	SessionResumptionUpdate *struct {
		NewHandle string `json:"newHandle"`
		Resumable bool   `json:"resumable"`
	} `json:"sessionResumptionUpdate,omitempty"`
	UsageMetadata *googleLiveUsage `json:"usageMetadata,omitempty"`
	Error         *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
		Status  string `json:"status"`
	} `json:"error,omitempty"`
}

type googleLiveFunctionResponse struct {
	ID         string         `json:"id"`
	Name       string         `json:"name"`
	Response   map[string]any `json:"response"`
	Scheduling string         `json:"scheduling,omitempty"`
}

type googleRealtimeSession struct {
	inputReservations realtimeInputReservations
	conn              net.Conn
	events            chan RealtimeEvent
	outbox            chan realtimeOutboundFrame
	done              chan struct{}
	ready             chan error

	closeOnce sync.Once
	readyOnce sync.Once
	lifecycle realtimeSessionLifecycle
	seq       atomic.Uint64
	dropped   atomic.Uint64

	inputRate   int
	profile     googleLiveProfile
	timing      *realtimeTiming
	guardConfig RealtimeSpeechGuardConfig
	settings    map[string]any
	receivedAt  time.Time        // readLoop owned
	readyAt     time.Time        // published before the setup acknowledgement channel
	speech      googleSpeechGate // owned by translate/readLoop

	mu                  sync.Mutex
	currentResponseID   string
	currentItemID       string
	inputTranscript     string
	outputTranscript    string
	lastUsage           RealtimeUsage
	interactionUsage    RealtimeUsage
	callNames           map[string]string
	cancelledCalls      map[string]bool
	cancelledCallOrder  []string
	pendingResponses    []googleLiveFunctionResponse
	configFingerprint   string
	restartAfterTurn    bool
	turnOutputSinceTool bool
	historySeeding      bool
	sessionID           uint64
}

var googleRealtimeSessionSequence atomic.Uint64

func openGoogleRealtimeSession(ctx context.Context, provider *GoogleRealtimeProvider, opts RealtimeSessionOpts) (*googleRealtimeSession, error) {
	setup, err := buildGoogleLiveSetup(opts, provider.DefaultVoice())
	if err != nil {
		return nil, err
	}
	endpoint, err := url.Parse(googleLiveEndpoint(provider.endpoint, opts.Model))
	if err != nil {
		return nil, fmt.Errorf("google-realtime endpoint: %w", err)
	}
	query := endpoint.Query()
	query.Set("key", provider.apiKey)
	endpoint.RawQuery = query.Encode()

	dialer := ws.Dialer{Timeout: 10 * time.Second}
	conn, _, _, err := dialer.Dial(ctx, endpoint.String())
	if err != nil {
		// net/url errors can contain the credential-bearing websocket URL.
		return nil, fmt.Errorf("google-realtime dial: %s", strings.ReplaceAll(err.Error(), endpoint.String(), "[endpoint]"))
	}
	opts.openTrace.mark("transport_connected")
	inputRate := opts.AudioInRate
	if inputRate == 0 {
		inputRate = 16000
	}
	profile, _ := googleLiveProfileWithOptions(opts)
	s := &googleRealtimeSession{
		conn: conn, events: make(chan RealtimeEvent, realtimeEventBuffer),
		outbox: make(chan realtimeOutboundFrame, realtimeOutboxBuffer), done: make(chan struct{}), ready: make(chan error, 1),
		inputRate: inputRate, callNames: map[string]string{},
		profile: profile, timing: opts.timing, guardConfig: opts.OutputConfig.SpeechGuard.resolved(),
		settings:          googleRealtimeSettings(opts, setup),
		configFingerprint: googleRealtimeConfigFingerprint(opts.Instructions, opts.Tools),
		historySeeding:    opts.RestoreHistory,
		sessionID:         googleRealtimeSessionSequence.Add(1),
	}
	s.outbox <- realtimeOutboundFrame{op: ws.OpText, data: setup}
	opts.openTrace.mark("setup_queued")
	s.lifecycle.start(s.events, s.readLoop, s.writeLoop, s.pingLoop)
	go func() {
		select {
		case <-ctx.Done():
			_ = s.Close()
		case <-s.done:
		}
	}()

	select {
	case err := <-s.ready:
		if err != nil {
			_ = s.Close()
			return nil, err
		}
		return s, nil
	case <-ctx.Done():
		_ = s.Close()
		return nil, fmt.Errorf("google-realtime setup: %w", ctx.Err())
	case <-time.After(10 * time.Second):
		_ = s.Close()
		return nil, fmt.Errorf("google-realtime setup timed out")
	}
}

func googleRealtimeConfigFingerprint(instructions string, tools []NativeTool) string {
	encoded, _ := json.Marshal(struct {
		Instructions string       `json:"instructions"`
		Tools        []NativeTool `json:"tools"`
	}{instructions, tools})
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}

func (s *googleRealtimeSession) signalReady(err error) {
	s.readyOnce.Do(func() { s.ready <- err })
}

func (s *googleRealtimeSession) nextResponseID() string {
	return fmt.Sprintf("gemini_live_%d_%d", s.sessionID, s.seq.Add(1))
}

func (s *googleRealtimeSession) currentOrNextResponseID() string {
	s.mu.Lock()
	started := s.currentResponseID == ""
	if s.currentResponseID == "" {
		s.currentResponseID = s.nextResponseID()
	}
	id := s.currentResponseID
	s.mu.Unlock()
	if started && s.profile.interactionStatus {
		s.emitControl(RealtimeEvent{Type: RealtimeEventResponseStarted, ResponseID: id})
	}
	return id
}

func (s *googleRealtimeSession) activeResponse() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.currentResponseID != ""
}

func (s *googleRealtimeSession) utteranceID(responseID string) string {
	if !s.profile.interactionStatus {
		return responseID
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.currentItemID == "" {
		s.currentItemID = s.nextResponseID() + "_utterance"
	}
	return s.currentItemID
}

func (s *googleRealtimeSession) finishResponseID() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	id := s.currentResponseID
	if id == "" {
		id = s.nextResponseID()
	}
	s.currentResponseID = ""
	return id
}

func googleTokenCount(details []googleLiveTokenDetail, modality string) int {
	total := 0
	for _, detail := range details {
		if strings.EqualFold(detail.Modality, modality) {
			total += detail.TokenCount
		}
	}
	return total
}

func googleRealtimeUsage(usage *googleLiveUsage) RealtimeUsage {
	if usage == nil {
		return RealtimeUsage{}
	}
	result := RealtimeUsage{
		TotalTokens:       usage.TotalTokenCount,
		InputTokens:       usage.PromptTokenCount,
		OutputTokens:      usage.ResponseTokenCount,
		TextInputTokens:   googleTokenCount(usage.PromptTokensDetails, "TEXT"),
		TextCachedTokens:  googleTokenCount(usage.CacheTokensDetails, "TEXT"),
		TextOutputTokens:  googleTokenCount(usage.ResponseTokensDetails, "TEXT") + usage.ThoughtsTokenCount,
		AudioInputTokens:  googleTokenCount(usage.PromptTokensDetails, "AUDIO"),
		AudioCachedTokens: googleTokenCount(usage.CacheTokensDetails, "AUDIO"),
		AudioOutputTokens: googleTokenCount(usage.ResponseTokensDetails, "AUDIO"),
	}
	if result.TextInputTokens+result.AudioInputTokens == 0 {
		result.TextInputTokens = usage.PromptTokenCount
	}
	if result.TextOutputTokens+result.AudioOutputTokens == usage.ThoughtsTokenCount {
		result.TextOutputTokens += usage.ResponseTokenCount
	}
	if result.TextCachedTokens+result.AudioCachedTokens == 0 && usage.CachedContentTokenCount > 0 {
		result.TextCachedTokens = usage.CachedContentTokenCount
	}
	return result
}

// appendGoogleTranscript accepts both cumulative and incremental provider
// updates while avoiding duplicated text when the provider revises a partial.
func appendGoogleTranscript(current, update string) string {
	if update == "" {
		return current
	}
	if current == "" || strings.HasPrefix(update, current) {
		return update
	}
	if strings.HasSuffix(current, update) {
		return current
	}
	maxOverlap := min(len(current), len(update))
	for overlap := maxOverlap; overlap > 0; overlap-- {
		if current[len(current)-overlap:] == update[:overlap] {
			return current + update[overlap:]
		}
	}
	return current + update
}

func (s *googleRealtimeSession) readLoop() {
	for {
		data, op, err := readRealtimeServerData(s.conn, s.enqueueFrame)
		if err != nil {
			select {
			case <-s.done:
				return
			default:
			}
			signalErr := realtimeAdapterError(RealtimeErrorTransport, fmt.Errorf("google-realtime read: %w", err))
			s.signalReady(signalErr)
			s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: signalErr})
			ended := RealtimeEvent{Type: RealtimeEventSessionEnded, DroppedAudio: s.dropped.Load()}
			var closed wsutil.ClosedError
			if errors.As(err, &closed) {
				ended.CloseCode, ended.CloseReason = int(closed.Code), closed.Reason
			}
			s.emitControl(ended)
			_ = s.Close()
			return
		}
		// Gemini currently returns its JSON protocol messages in binary
		// WebSocket frames, while local/test servers may use text frames.
		if op != ws.OpText && op != ws.OpBinary {
			continue
		}
		var message googleLiveServerMessage
		s.receivedAt = time.Now()
		if err := json.Unmarshal(data, &message); err != nil {
			s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: realtimeAdapterError(RealtimeErrorProtocol, fmt.Errorf("google-realtime decode: %w", err))})
			continue
		}
		s.translate(&message)
	}
}

func (s *googleRealtimeSession) translate(message *googleLiveServerMessage) {
	if s.receivedAt.IsZero() {
		s.receivedAt = time.Now()
	}
	receivedAt := s.receivedAt
	s.receivedAt = time.Time{}
	status := message.InteractionStatus
	if status == "" && message.ServerContent != nil {
		status = message.ServerContent.InteractionStatus
	}
	if s.profile.interactionStatus && status == "IN_PROGRESS" {
		s.currentOrNextResponseID()
	}
	if message.GoAway != nil {
		left, err := time.ParseDuration(message.GoAway.TimeLeft)
		if err == nil && left >= 0 {
			s.emitControl(RealtimeEvent{Type: RealtimeEventSessionExpiring, TimeLeft: left})
		} else {
			s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: fmt.Errorf("google-realtime: invalid GoAway duration")})
		}
	}
	if message.Error != nil {
		err := fmt.Errorf("google-realtime: %s/%d: %s", message.Error.Status, message.Error.Code, message.Error.Message)
		s.signalReady(err)
		s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: err})
		return
	}
	if message.SetupComplete != nil {
		s.mu.Lock()
		if s.readyAt.IsZero() {
			s.readyAt = receivedAt
		}
		s.mu.Unlock()
		s.signalReady(nil)
	}
	if message.UsageMetadata != nil {
		s.mu.Lock()
		s.lastUsage = googleRealtimeUsage(message.UsageMetadata)
		s.mu.Unlock()
	}
	if message.ToolCallCancellation != nil {
		s.mu.Lock()
		responseID := s.currentResponseID
		for _, id := range message.ToolCallCancellation.IDs {
			delete(s.callNames, id)
			if s.cancelledCalls == nil {
				s.cancelledCalls = make(map[string]bool)
			}
			if !s.cancelledCalls[id] {
				s.cancelledCalls[id] = true
				s.cancelledCallOrder = append(s.cancelledCallOrder, id)
				if len(s.cancelledCallOrder) > realtimeTerminalToolLimit {
					delete(s.cancelledCalls, s.cancelledCallOrder[0])
					copy(s.cancelledCallOrder, s.cancelledCallOrder[1:])
					s.cancelledCallOrder = s.cancelledCallOrder[:realtimeTerminalToolLimit]
				}
			}
		}
		kept := s.pendingResponses[:0]
		for _, response := range s.pendingResponses {
			cancelled := false
			for _, id := range message.ToolCallCancellation.IDs {
				cancelled = cancelled || response.ID == id
			}
			if !cancelled {
				kept = append(kept, response)
			}
		}
		s.pendingResponses = kept
		s.mu.Unlock()
		for _, id := range message.ToolCallCancellation.IDs {
			s.emitControl(RealtimeEvent{Type: RealtimeEventToolCallCancelled, ToolCallID: id, ResponseID: responseID})
		}
	}
	// A status-only IDLE update must not create a phantom interaction, but
	// other fields in the same envelope (e.g. tool calls) still need handling.
	if content := message.ServerContent; content != nil && (!s.profile.interactionStatus || s.activeResponse() || content.ModelTurn != nil || content.InputTranscription != nil || content.OutputTranscription != nil) {
		if content.Interrupted {
			s.mu.Lock()
			interruptedResponse, interruptedItem := s.currentResponseID, s.currentItemID
			s.mu.Unlock()
			if !s.profile.interactionStatus {
				interruptedItem = interruptedResponse
			}
			for _, event := range s.speech.pending {
				s.timing.dropped(event.ResponseID, event.ItemID, len(event.Audio))
			}
			s.speech = googleSpeechGate{}
			if s.profile.interactionStatus {
				s.mu.Lock()
				s.outputTranscript, s.currentItemID = "", ""
				s.mu.Unlock()
			}
			s.emitControl(RealtimeEvent{Type: RealtimeEventSpeechStarted, ResponseID: interruptedResponse, ItemID: interruptedItem})
		}
		responseID := s.currentOrNextResponseID()
		itemID := responseID
		if s.profile.interactionStatus {
			s.mu.Lock()
			itemID = s.currentItemID
			s.mu.Unlock()
			// Status-only and generation-complete frames are not utterances.
			if content.ModelTurn != nil || content.InputTranscription != nil || content.OutputTranscription != nil {
				itemID = s.utteranceID(responseID)
			}
		}

		var audioEvents []RealtimeEvent
		if content.ModelTurn != nil {
			for _, part := range content.ModelTurn.Parts {
				if part.Thought {
					continue
				}
				if part.InlineData != nil && strings.HasPrefix(strings.ToLower(part.InlineData.MimeType), "audio/") {
					pcm, err := base64.StdEncoding.DecodeString(part.InlineData.Data)
					if err != nil {
						s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: fmt.Errorf("google-realtime audio: %w", err)})
						continue
					}
					s.mu.Lock()
					s.turnOutputSinceTool = true
					s.mu.Unlock()
					s.timing.providerAudio(responseID, itemID, receivedAt, pcm, AudioPCM16, 24000)
					audioEvents = append(audioEvents, RealtimeEvent{
						Type: RealtimeEventAudioOut, Audio: pcm,
						ResponseID: responseID, ItemID: itemID,
					})
				}
			}
		}
		if content.InputTranscription != nil && content.InputTranscription.Text != "" {
			s.mu.Lock()
			s.inputTranscript = appendGoogleTranscript(s.inputTranscript, content.InputTranscription.Text)
			partial := s.inputTranscript
			s.mu.Unlock()
			s.emitAudio(RealtimeEvent{
				Type: RealtimeEventTranscriptInput, Transcript: partial,
				ResponseID: responseID, ItemID: itemID,
			})
		}
		if content.OutputTranscription != nil && content.OutputTranscription.Text != "" {
			s.mu.Lock()
			s.outputTranscript = appendGoogleTranscript(s.outputTranscript, content.OutputTranscription.Text)
			partial := s.outputTranscript
			s.turnOutputSinceTool = true
			s.mu.Unlock()
			if pattern := detectRealtimeInternalNarration(partial); pattern != "" {
				for _, event := range audioEvents {
					s.timing.dropped(event.ResponseID, event.ItemID, len(event.Audio))
				}
				audioEvents = nil
				s.rejectSpeech(responseID, pattern)
			} else if !s.speech.rejected {
				// Guard-bearing transcripts cannot be dropped under audio backpressure.
				s.emitControl(RealtimeEvent{Type: RealtimeEventTranscriptOutput, Transcript: partial, ResponseID: responseID, ItemID: itemID})
				if len(strings.TrimSpace(partial)) >= s.guardConfig.resolved().PrefixBytes || strings.ContainsAny(partial, ".?!") {
					s.releaseSpeechAudio()
				}
			}
		}
		for _, event := range audioEvents {
			s.queueSpeechAudio(event)
		}
		if content.TurnComplete {
			if s.profile.interactionStatus {
				s.finishUtterance(responseID)
			} else {
				s.finishTurn()
			}
		}
	}
	if message.ToolCall != nil && len(message.ToolCall.FunctionCalls) > 0 {
		responseID := s.currentOrNextResponseID()
		s.mu.Lock()
		for _, call := range message.ToolCall.FunctionCalls {
			s.callNames[call.ID] = call.Name
		}
		s.mu.Unlock()
		for _, call := range message.ToolCall.FunctionCalls {
			args, _ := json.Marshal(call.Args)
			s.emitControl(RealtimeEvent{
				Type: RealtimeEventToolCall, ResponseID: responseID,
				ToolCallID: call.ID, ToolName: call.Name, ToolArgs: string(args),
			})
		}
		// Gemini's dedicated toolCall message ends the function-selection
		// response. The queued tool responses themselves trigger continuation;
		// RequestResponse only flushes them as one atomic batch.
		if !s.profile.interactionStatus {
			s.finishTurn()
		} else {
			s.commitInteractionUsage()
		}
	}
	if s.profile.interactionStatus && status == "IDLE" && s.activeResponse() {
		s.finishTurn()
	}
}

func (s *googleRealtimeSession) finishUtterance(responseID string) {
	if s.profile.interactionStatus {
		s.commitInteractionUsage()
	}
	s.mu.Lock()
	input, output := strings.TrimSpace(s.inputTranscript), strings.TrimSpace(s.outputTranscript)
	s.inputTranscript, s.outputTranscript = "", ""
	s.turnOutputSinceTool = false
	itemID := s.currentItemID
	s.mu.Unlock()
	if !s.profile.interactionStatus {
		itemID = responseID
	}
	if s.profile.interactionStatus && itemID == "" && input == "" && output == "" && s.speech.bytes == 0 {
		return
	}
	if input != "" {
		s.emitControl(RealtimeEvent{
			Type: RealtimeEventTranscriptInput, Transcript: input, Final: true,
			ResponseID: responseID, ItemID: itemID,
		})
	}
	if !s.speech.rejected {
		if output == "" && s.speech.bytes > 0 {
			s.rejectSpeech(responseID, "missing_output_transcript")
		} else {
			s.releaseSpeechAudio()
		}
	}
	if output != "" && !s.speech.rejected {
		s.emitControl(RealtimeEvent{
			Type: RealtimeEventTranscriptOutput, Transcript: output, Final: true,
			ResponseID: responseID, ItemID: itemID,
		})
	}
	s.speech = googleSpeechGate{}
	s.mu.Lock()
	s.currentItemID = ""
	s.mu.Unlock()
	if s.profile.interactionStatus {
		s.emitControl(RealtimeEvent{Type: RealtimeEventUtteranceDone, ResponseID: responseID, ItemID: itemID})
	}
}

func (s *googleRealtimeSession) finishTurn() {
	responseID := s.currentOrNextResponseID()
	s.finishUtterance(responseID)
	s.finishResponseID()
	s.mu.Lock()
	usage := s.lastUsage
	s.lastUsage = RealtimeUsage{}
	if s.profile.interactionStatus {
		usage = s.interactionUsage
		s.interactionUsage = RealtimeUsage{}
	}
	restart := s.restartAfterTurn
	s.restartAfterTurn = false
	s.mu.Unlock()
	s.emitControl(RealtimeEvent{Type: RealtimeEventResponseDone, ResponseID: responseID, Usage: usage})
	if restart {
		_ = s.Close()
	}
}

// Usage snapshots describe a generation, not the whole extended interaction.
// Commit the latest snapshot at utterance/tool boundaries, so progress speech
// and tool-selection reasoning are billed once alongside the final answer.
// Intermediate updates within a generation continue to replace lastUsage.
func (s *googleRealtimeSession) commitInteractionUsage() {
	s.mu.Lock()
	defer s.mu.Unlock()
	u, total := s.lastUsage, &s.interactionUsage
	total.TotalTokens += u.TotalTokens
	total.InputTokens += u.InputTokens
	total.OutputTokens += u.OutputTokens
	total.TextInputTokens += u.TextInputTokens
	total.TextCachedTokens += u.TextCachedTokens
	total.TextOutputTokens += u.TextOutputTokens
	total.AudioInputTokens += u.AudioInputTokens
	total.AudioCachedTokens += u.AudioCachedTokens
	total.AudioOutputTokens += u.AudioOutputTokens
	s.lastUsage = RealtimeUsage{}
}

func (s *googleRealtimeSession) writeLoop() {
	for {
		select {
		case <-s.done:
			return
		case frame := <-s.outbox:
			started := time.Now()
			if frame.input.stale() {
				frame.input.settle(false, 0)
				s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: realtimeAdapterError(RealtimeErrorTransport, fmt.Errorf("input audio expired before transport write"))})
				_ = s.Close()
				return
			}
			budget := 5 * time.Second
			if frame.input != nil && frame.input.frame.MaxAge > 0 {
				remaining := frame.input.frame.MaxAge - time.Since(frame.input.frame.ReceivedAt)
				if remaining < budget {
					budget = remaining
				}
			}
			_ = s.conn.SetWriteDeadline(time.Now().Add(budget))
			if err := wsutil.WriteClientMessage(s.conn, frame.op, frame.data); err != nil {
				frame.input.settle(false, time.Since(started))
				s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: realtimeAdapterError(RealtimeErrorTransport, fmt.Errorf("google-realtime write: %w", err))})
				_ = s.Close()
				return
			}
			frame.input.settle(true, time.Since(started))
		}
	}
}

func (s *googleRealtimeSession) pingLoop() {
	ticker := time.NewTicker(realtimePingInterval)
	defer ticker.Stop()
	for {
		select {
		case <-s.done:
			return
		case <-ticker.C:
			_ = s.enqueueFrame(realtimeOutboundFrame{op: ws.OpPing})
		}
	}
}

func (s *googleRealtimeSession) enqueueFrame(frame realtimeOutboundFrame) error {
	select {
	case <-s.done:
		return realtimeAdapterError(RealtimeErrorClosed, fmt.Errorf("google-realtime session closed"))
	default:
	}
	select {
	case s.outbox <- frame:
		return nil
	case <-s.done:
		return realtimeAdapterError(RealtimeErrorClosed, fmt.Errorf("google-realtime session closed"))
	default:
		return realtimeAdapterError(RealtimeErrorPressure, fmt.Errorf("google-realtime outbox full"))
	}
}

func (s *googleRealtimeSession) enqueue(payload map[string]any) error {
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	return s.enqueueFrame(realtimeOutboundFrame{op: ws.OpText, data: data})
}

func (s *googleRealtimeSession) emitAudio(event RealtimeEvent) {
	select {
	case s.events <- event:
	default:
		if event.Type == RealtimeEventAudioOut {
			s.timing.dropped(event.ResponseID, event.ItemID, len(event.Audio))
		}
		s.dropped.Add(1)
	}
}

func (s *googleRealtimeSession) emitControl(event RealtimeEvent) {
	select {
	case s.events <- event:
	case <-s.done:
	}
}

func (s *googleRealtimeSession) SendAudio(pcm []byte) error {
	if len(pcm) == 0 {
		return nil
	}
	return s.enqueue(map[string]any{
		"realtimeInput": map[string]any{
			"audio": map[string]any{
				"mimeType": fmt.Sprintf("audio/pcm;rate=%d", s.inputRate),
				"data":     base64.StdEncoding.EncodeToString(pcm),
			},
		},
	})
}

func (s *googleRealtimeSession) SendText(role, text string) error {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	if role != "" && role != "user" {
		text = "[" + role + "] " + text
	}
	return s.enqueue(map[string]any{"realtimeInput": map[string]any{"text": text}})
}

func googleLiveResultValue(result string) any {
	var parsed any
	if json.Unmarshal([]byte(result), &parsed) == nil {
		return parsed
	}
	return result
}

func (s *googleRealtimeSession) SendToolResult(callID, result string, isError bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.cancelledCalls[callID] {
		return ErrRealtimeToolCallCancelled
	}
	name := s.callNames[callID]
	if name == "" {
		return fmt.Errorf("google-realtime: unknown tool call %q", callID)
	}
	response := map[string]any{"result": googleLiveResultValue(result)}
	if isError {
		response = map[string]any{"error": result}
	}
	if s.profile.asyncTools {
		// An async session accepts each result as it becomes ready. Do
		// not queue it behind RequestResponse/IDLE or other parallel calls.
		functionResponse := googleLiveFunctionResponse{ID: callID, Name: name, Response: response}
		if !s.profile.interactionStatus {
			// Match the Google SDK's FunctionResponse wire shape. Scheduling is
			// a protocol field, separate from the tool's response data. Extended
			// Thinking retains its existing model-managed result delivery.
			functionResponse.Scheduling = "WHEN_IDLE"
		}
		err := s.enqueue(map[string]any{"toolResponse": map[string]any{
			"functionResponses": []googleLiveFunctionResponse{functionResponse},
		}})
		if err == nil {
			delete(s.callNames, callID)
		}
		return err
	}
	s.pendingResponses = append(s.pendingResponses, googleLiveFunctionResponse{
		ID: callID, Name: name, Response: response,
	})
	return nil
}

func (s *googleRealtimeSession) SendsToolResultsImmediately() bool { return s.profile.asyncTools }

func (s *googleRealtimeSession) RequestResponse() error {
	s.mu.Lock()
	responses := append([]googleLiveFunctionResponse(nil), s.pendingResponses...)
	s.pendingResponses = nil
	for _, response := range responses {
		delete(s.callNames, response.ID)
	}
	s.mu.Unlock()
	if len(responses) == 0 {
		return nil
	}
	return s.enqueue(map[string]any{
		"toolResponse": map[string]any{"functionResponses": responses},
	})
}

func (s *googleRealtimeSession) UpdateConfiguration(instructions string, tools []NativeTool) error {
	next := googleRealtimeConfigFingerprint(instructions, tools)
	s.mu.Lock()
	defer s.mu.Unlock()
	if next == s.configFingerprint {
		return nil
	}
	// Gemini setup is immutable. Finish the current tool continuation, then
	// close cleanly; RealtimeThinker reopens with its latest prompt and tools
	// and restores bounded conversation history.
	s.configFingerprint = next
	s.restartAfterTurn = true
	return nil
}

func (s *googleRealtimeSession) PreviewConfigurationUpdate(instructions string, tools []NativeTool) RealtimeConfigurationDisposition {
	next := googleRealtimeConfigFingerprint(instructions, tools)
	s.mu.Lock()
	defer s.mu.Unlock()
	if next == s.configFingerprint {
		return RealtimeConfigurationUnchanged
	}
	return RealtimeConfigurationRestartRequired
}

func (s *googleRealtimeSession) RestoreConversation(messages []Message) error {
	s.mu.Lock()
	seeding := s.historySeeding
	s.historySeeding = false
	s.mu.Unlock()
	if !seeding {
		if len(messages) == 0 {
			return nil
		}
		return fmt.Errorf("google-realtime: history seeding was not requested at setup")
	}
	turns := make([]map[string]any, 0, len(messages))
	for _, message := range messages {
		text := strings.TrimSpace(message.Content)
		if text == "" {
			continue
		}
		role := "user"
		if message.Role == "assistant" {
			role = "model"
		} else if message.Role != "user" {
			continue
		}
		turns = append(turns, map[string]any{
			"role": role, "parts": []map[string]any{{"text": text}},
		})
	}
	content := map[string]any{"turnComplete": true}
	if len(turns) > 0 {
		content["turns"] = turns
	}
	return s.enqueue(map[string]any{"clientContent": content})
}

// Google native resumption is intentionally not exposed as a capability.
// Live validation repeated prior replies/lookups after an accepted checkpoint.
// Core restores verified conversation and tool receipts on a fresh connection.
func (s *googleRealtimeSession) EndAudioInput() error {
	return s.enqueue(map[string]any{"realtimeInput": map[string]any{"audioStreamEnd": true}})
}

// Gemini interrupts output automatically when new realtime activity begins.
// There is no separate cancel or conversation-truncation client event.
func (s *googleRealtimeSession) Interrupt() error             { return nil }
func (s *googleRealtimeSession) Truncate(string, int) error   { return nil }
func (s *googleRealtimeSession) Events() <-chan RealtimeEvent { return s.events }
func (s *googleRealtimeSession) Close() error {
	var err error
	s.closeOnce.Do(func() {
		close(s.done)
		s.inputReservations.close()
		if s.conn != nil {
			err = s.conn.Close()
		}
	})
	return err
}

var _ RealtimeProvider = (*GoogleRealtimeProvider)(nil)
var _ configurableRealtimeProvider = (*GoogleRealtimeProvider)(nil)
var _ RealtimeSession = (*googleRealtimeSession)(nil)

func (s *googleRealtimeSession) RealtimeSettings() map[string]any { return s.settings }

func (s *googleRealtimeSession) RealtimeReadyAt() time.Time {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.readyAt
}

func (s *googleRealtimeSession) SendAudioFrame(f RealtimeInputAudio) error {
	data, err := json.Marshal(map[string]any{"realtimeInput": map[string]any{"audio": map[string]any{"mimeType": fmt.Sprintf("audio/pcm;rate=%d", s.inputRate), "data": base64.StdEncoding.EncodeToString(f.Audio)}}})
	if err != nil {
		return err
	}
	return s.inputReservations.admit(f, func(p *realtimeInputReservation) error {
		return s.enqueueFrame(realtimeOutboundFrame{op: ws.OpText, data: data, input: p})
	})
}
