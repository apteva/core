package core

import (
	"context"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"io"
	"maps"
	"net"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/gobwas/ws"
)

type voiceAdapter struct {
	model, voice string
	required     []string
	open         func(context.Context, *voiceProvider, RealtimeSessionOpts) (RealtimeSession, error)
}
type voiceBufferedConn struct {
	net.Conn
	reader io.Reader
}

func (c *voiceBufferedConn) Read(b []byte) (int, error) { return c.reader.Read(b) }

var voiceAdapters = map[string]voiceAdapter{
	"livekit-realtime":              {"openai/gpt-realtime-2.1", "marin", []string{"LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"}, openLiveKit},
	"phonic-realtime":               {"phonic-1.1", "sabrina", []string{"PHONIC_API_KEY"}, openPhonic},
	"alibaba-model-studio-realtime": {"qwen-audio-3.1-live", "zhixia", []string{"MODEL_STUDIO_API_KEY", "MODEL_STUDIO_WORKSPACE_ID", "MODEL_STUDIO_REGION"}, openQwenLive},
	"aws-bedrock-realtime":          {"amazon.nova-2-5-sonic", "tiffany", []string{"BEDROCK_ACCESS_KEY_ID", "BEDROCK_SECRET_ACCESS_KEY", "BEDROCK_REGION"}, openNova},
	"rime-realtime":                 {"prism", "aurora", []string{"RIME_API_KEY"}, openPrism},
}

type voiceProvider struct {
	voiceAdapter
	name        string
	models      map[ModelTier]string
	credentials map[string]string
	endpoint    string // override in transport tests
}

func (a voiceAdapter) fromEnv(name string) RealtimeProvider {
	creds := map[string]string{}
	for _, k := range a.required {
		creds[k] = strings.TrimSpace(os.Getenv(k))
		if creds[k] == "" {
			return nil
		}
	}
	if name == "aws-bedrock-realtime" {
		creds["BEDROCK_SESSION_TOKEN"] = os.Getenv("BEDROCK_SESSION_TOKEN")
	}
	return &voiceProvider{voiceAdapter: a, name: name, credentials: creds, models: map[ModelTier]string{ModelLarge: a.model, ModelMedium: a.model, ModelSmall: a.model}}
}
func (p *voiceProvider) Name() string                      { return p.name }
func (p *voiceProvider) Models() map[ModelTier]string      { return maps.Clone(p.models) }
func (p *voiceProvider) DefaultVoice() string              { return p.voice }
func (p *voiceProvider) DefaultTranscriptionModel() string { return "" }
func (p *voiceProvider) applyRealtimeConfig(c ProviderConfig) {
	applyRealtimeModelAndVoiceConfig(p.models, &p.voice, c)
}
func (p *voiceProvider) Pricing(model string) RealtimePricing {
	switch p.name {
	case "alibaba-model-studio-realtime":
		switch p.credentials["MODEL_STUDIO_REGION"] {
		case "ap-southeast-1":
			return RealtimePricing{SessionPerMinute: 0.0426}
		case "cn-beijing":
			return RealtimePricing{SessionPerMinute: 0.02826}
		}
	case "phonic-realtime":
		return RealtimePricing{SessionPerMinute: 0.07}
	}
	// No inferred prices for gateway, region or contract-specific tariffs.
	return RealtimePricing{}
}
func (p *voiceProvider) RealtimeCapabilities(model string) RealtimeCapabilities {
	if p.name == "alibaba-model-studio-realtime" || (p.name == "livekit-realtime" && isOpenAILiveModel(strings.TrimPrefix(model, "openai/"))) {
		return RealtimeCapabilities{ContinuousConversation: true, CoreExecution: true, TranscriptFragments: true, ProviderInterruption: true}
	}
	return RealtimeCapabilities{InputSpeechEvents: p.name != "aws-bedrock-realtime", AudioTruncation: p.name == "livekit-realtime" || p.name == "rime-realtime", ProviderInterruption: p.name == "phonic-realtime" || p.name == "aws-bedrock-realtime"}
}
func (p *voiceProvider) Open(ctx context.Context, o RealtimeSessionOpts) (RealtimeSession, error) {
	if o.Model == "" {
		o.Model = p.models[ModelLarge]
	}
	if o.Voice == "" {
		o.Voice = p.voice
	}
	if (o.AudioInFmt != "" && o.AudioInFmt != AudioPCM16) || (o.AudioOutFmt != "" && o.AudioOutFmt != AudioPCM16) || (o.AudioOutRate != 0 && o.AudioOutRate != 24000) || (o.AudioInRate != 0 && o.AudioInRate != 24000) || o.OutputConfig.Media.Transport == "webrtc" {
		return nil, fmt.Errorf("%s requires 24 kHz mono PCM16 over a server connection", p.name)
	}
	if p.name != "livekit-realtime" && o.Model != p.model {
		return nil, fmt.Errorf("unsupported %s model %q", p.name, o.Model)
	}
	return p.open(ctx, p, o)
}
func (p *voiceProvider) url(endpoint string) string {
	if p.endpoint != "" {
		return p.endpoint
	}
	return endpoint
}

// Reuse the bounded writer and audio admission contract for other streaming
// transports. Only the protocol adapter owns the reader and event translation.
func newVoiceTransport(p *voiceProvider, o RealtimeSessionOpts) *openaiRealtimeSession {
	return &openaiRealtimeSession{providerName: p.name, events: make(chan RealtimeEvent, realtimeEventBuffer), outbox: make(chan realtimeOutboundFrame, realtimeOutboxBuffer), done: make(chan struct{}), timing: o.timing, settings: map[string]any{"model": o.Model, "voice": o.Voice}, audioOutRate: 24000, audioOutFormat: AudioPCM16}
}
func startVoiceTransport(ctx context.Context, s *openaiRealtimeSession, read func()) {
	runs := []func(){func() { defer s.Close(); read() }, s.writeLoop}
	if s.conn != nil {
		runs = append(runs, s.pingLoop)
	}
	s.lifecycle.start(s.events, runs...)
	go func() {
		select {
		case <-ctx.Done():
			_ = s.Close()
		case <-s.done:
		}
	}()
}
func sendVoiceAudio(s *openaiRealtimeSession, f RealtimeInputAudio, payload map[string]any) error {
	if f.ReceivedAt.IsZero() {
		f.ReceivedAt = time.Now()
	}
	return s.sendAudioFrame(f, payload)
}

// 24 kHz to 16 kHz PCM16. Keep incomplete groups across calls, and
// commit state only after admission so retries cannot duplicate samples.
type voiceDownsampler struct {
	mu   sync.Mutex
	tail []byte
}

func (d *voiceDownsampler) send(f RealtimeInputAudio, enqueue func(string) error) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if len(f.Audio)%2 != 0 {
		return realtimeAdapterError(RealtimeErrorProtocol, fmt.Errorf("incomplete PCM16 sample"))
	}
	input := f.Audio
	if len(d.tail) > 0 {
		input = append(append([]byte{}, d.tail...), input...)
	}
	data := make([]byte, len(input)/6*4)
	read := func(b []byte) int32 { return int32(int16(binary.LittleEndian.Uint16(b))) }
	for i := 0; len(input) >= 6; i += 4 {
		a, b, c := read(input), read(input[2:]), read(input[4:])
		binary.LittleEndian.PutUint16(data[i:], uint16((2*a+b)/3))
		binary.LittleEndian.PutUint16(data[i+2:], uint16((b+2*c)/3))
		input = input[6:]
	}
	if len(data) > 0 {
		if err := enqueue(base64.StdEncoding.EncodeToString(data)); err != nil {
			return err
		}
	} else if f.Complete != nil {
		f.Complete(0, 0, true)
	}
	d.tail = append(d.tail[:0], input...)
	return nil
}

func enqueueVoiceJSON(s *openaiRealtimeSession, data []byte) error {
	return s.enqueueFrame(realtimeOutboundFrame{op: ws.OpText, data: data})
}
