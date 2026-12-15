package core

import (
	"context"
	"crypto/hmac"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/url"
	"regexp"
	"time"
)

// LiveKit Inference uses the project API secret only for local signing.
// Room and participant grants belong to the separate RoomService integration.
func livekitInferenceToken(key, secret string) string {
	now := time.Now().Unix()
	claims, _ := json.Marshal(map[string]any{"iss": key, "sub": "agent", "nbf": now - 5, "exp": now + 600, "inference": map[string]bool{"perform": true}})
	enc := base64.RawURLEncoding.EncodeToString
	msg := enc([]byte(`{"alg":"HS256","typ":"JWT"}`)) + "." + enc(claims)
	mac := hmac.New(sha256.New, []byte(secret))
	mac.Write([]byte(msg))
	return msg + "." + enc(mac.Sum(nil))
}
func openLiveKit(ctx context.Context, p *voiceProvider, o RealtimeSessionOpts) (RealtimeSession, error) {
	key := livekitInferenceToken(p.credentials["LIVEKIT_API_KEY"], p.credentials["LIVEKIT_API_SECRET"])
	base := p.url("wss://agent-gateway.livekit.cloud/v1")
	switch o.Model {
	case "openai/gpt-live-1.1":
		if o.ExecutionMode == "provider" {
			return nil, fmt.Errorf("LiveKit voice uses Core delegation")
		}
		if o.Voice == "marin" {
			o.Voice = "brise"
		}
		payload, err := buildOpenAILiveStart(o, o.Voice)
		if err != nil {
			return nil, err
		}
		return dialDuplexSession(ctx, o, p.name, base+"/live/sessions?model="+url.QueryEscape(o.Model), key, payload)
	case "openai/gpt-realtime-2.1", "openai/gpt-realtime-2.1-mini":
		adapter := NewOpenAIRealtimeProvider(key)
		adapter.endpoint = base + "/realtime"
		return adapter.openSession(ctx, o)
	default:
		return nil, fmt.Errorf("unsupported LiveKit Inference voice model %q", o.Model)
	}
}

var voiceDNSLabel = regexp.MustCompile(`^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$`)

type qwenLiveSession struct {
	*openaiLiveSession
	down voiceDownsampler
}

func openQwenLive(ctx context.Context, p *voiceProvider, o RealtimeSessionOpts) (RealtimeSession, error) {
	id, region := p.credentials["MODEL_STUDIO_WORKSPACE_ID"], p.credentials["MODEL_STUDIO_REGION"]
	if !voiceDNSLabel.MatchString(id) || !voiceDNSLabel.MatchString(region) {
		return nil, fmt.Errorf("invalid Model Studio workspace or region")
	}
	if o.ExecutionMode == "provider" {
		return nil, fmt.Errorf("Qwen Live uses Core delegation")
	}
	endpoint := p.url("wss://" + id + "." + region + ".maas.aliyuncs.com/api-ws/v1/live?model=" + url.QueryEscape(o.Model))
	// Model Studio uses distinct service and foreground model IDs.
	instructions := o.ConversationInstructions
	if instructions == "" {
		instructions = o.Instructions
	}
	instructions += "\nDelegate requests needing tools or verified results to the backend. Wait for the result before confirming actions."
	for _, t := range o.Tools {
		instructions += "\n" + t.Name + ": " + truncateStr(t.Description, 150)
	}
	payload, err := json.Marshal(map[string]any{"type": "session.update", "event_id": generateAudioToken(), "session": map[string]any{
		"model": "qwen-audio-4.0-realtime-preview", "voice": o.Voice, "instructions": instructions,
		"turn_detection": map[string]string{"type": "duplex"}, "delegation": map[string]string{"type": "client"},
	}})
	if err != nil {
		return nil, err
	}
	session, err := dialDuplexSession(ctx, o, p.name, endpoint, p.credentials["MODEL_STUDIO_API_KEY"], payload)
	if err != nil {
		return nil, err
	}
	s := &qwenLiveSession{openaiLiveSession: session}
	for _, m := range o.History {
		if (m.Role == "user" || m.Role == "assistant") && m.Content != "" {
			if err = s.SendText(m.Role, m.Content); err != nil {
				_ = s.Close()
				return nil, err
			}
		}
	}
	if o.InitialMessage != "" {
		if err = s.SendText("system", o.InitialMessage); err != nil {
			_ = s.Close()
			return nil, err
		}
	}
	return s, nil
}

func normalizeQwenEvent(e *openaiLiveEvent, data []byte) {
	switch e.Type {
	case "session.updated":
		e.Type = "session.started"
	case "session.delegation.created":
		var task struct {
			ID string `json:"delegation_id"`
		}
		if json.Unmarshal(data, &task) == nil {
			e.Delegation.ID, e.Delegation.Target = task.ID, "client"
		}
	}
}
func (s *qwenLiveSession) SendAudio(b []byte) error {
	return s.SendAudioFrame(RealtimeInputAudio{Audio: b})
}
func (s *qwenLiveSession) SendAudioFrame(f RealtimeInputAudio) error {
	return s.down.send(f, func(audio string) error {
		return sendVoiceAudio(s.openaiRealtimeSession, f, map[string]any{"type": "session.input_audio.append", "event_id": generateAudioToken(), "audio": audio})
	})
}
func (s *qwenLiveSession) AppendContext(u RealtimeContextUpdate) error {
	kind := "commentary"
	// Only commentary accepts standalone input. Instructions and progress
	// must be correlated to an active task on this connection.
	if u.DelegationID != "" {
		switch u.Kind {
		case "instructions":
			kind = "instruction"
		case "context":
			kind = "thinking"
		}
	}
	id := u.ClientEventID
	if id == "" {
		id = generateAudioToken()
	}
	e := map[string]any{"type": "session." + kind + ".append", "event_id": id, "content": u.Content}
	if u.DelegationID != "" {
		e["delegation_id"] = u.DelegationID
	}
	return s.enqueue(e)
}
func (s *qwenLiveSession) SendText(role, text string) error {
	if role == "system" {
		return s.AppendContext(RealtimeContextUpdate{Kind: "instructions", Content: text})
	}
	return s.enqueue(map[string]any{"type": "session.item.create", "event_id": generateAudioToken(), "item": map[string]any{"type": "message", "role": role, "content": []map[string]string{{"type": "input_text", "text": text}}}})
}
func (s *qwenLiveSession) Interrupt() error {
	return s.AppendContext(RealtimeContextUpdate{Kind: "instructions", Content: "Stop speaking and listen."})
}
func (s *qwenLiveSession) RealtimeInterruptCommand() string { return "session.commentary.append" }
func (s *qwenLiveSession) BeginClose() error {
	s.closeRequested.Do(func() {
		s.closeError = s.enqueue(map[string]any{"type": "session.close", "event_id": generateAudioToken()})
	})
	return s.closeError
}
