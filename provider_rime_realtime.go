package core

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
)

// Prism speaks the Realtime beta event protocol with fixed-rate PCM,
// provider-managed VAD and explicit response causes.
type prismSession struct {
	*openaiRealtimeSession
	down   voiceDownsampler
	mu     sync.Mutex
	calls  map[string]string
	parent string
	text   string
}

func openPrism(ctx context.Context, p *voiceProvider, o RealtimeSessionOpts) (RealtimeSession, error) {
	s := &prismSession{calls: map[string]string{}}
	update := func(instructions string, tools []NativeTool) map[string]any {
		return map[string]any{"type": "session.update", "event_id": generateAudioToken(), "session": map[string]any{"instructions": instructions, "tools": sessionTools(tools)}}
	}
	config := openAICompatibleRealtimeConfig{
		providerName: p.name, apiKey: p.credentials["RIME_API_KEY"], endpoint: p.url("wss://prism.api.rime.ai/v1/realtime"), omitModelQuery: true,
		defaultVoice: p.voice, buildConfigurationUpdate: update,
		buildSessionUpdate: func(opts RealtimeSessionOpts, voice string) ([]byte, error) {
			msg := update(opts.Instructions, opts.Tools)
			session := msg["session"].(map[string]any)
			session["voice"] = opts.Voice
			session["turn_detection"] = map[string]any{"interrupt_response": opts.TurnDetection.Interruption != RealtimeInterruptionDisable, "eagerness": "auto"}
			return json.Marshal(msg)
		},
		onEvent: func(e *openaiRealtimeEvent) {
			// Prism may revise earlier words and send an empty delta.
			if e.Type == "conversation.item.input_audio_transcription.delta" && e.Transcript != "" {
				e.Type = "conversation.item.input_audio_transcription.updated"
			}
			if e.Type == "response.text.done" {
				e.Type = "response.output_text.done"
			}
			if e.Type == "response.function_call_arguments.done" {
				s.mu.Lock()
				s.calls[e.CallID] = e.ResponseID
				s.mu.Unlock()
			}
		},
	}
	transport, err := openAICompatibleRealtimeSession(ctx, o, config)
	if err != nil {
		return nil, err
	}
	s.openaiRealtimeSession = transport
	return s, nil
}
func (s *prismSession) SendAudio(b []byte) error {
	return s.SendAudioFrame(RealtimeInputAudio{Audio: b})
}
func (s *prismSession) SendAudioFrame(f RealtimeInputAudio) error {
	return s.down.send(f, func(audio string) error {
		return sendVoiceAudio(s.openaiRealtimeSession, f, map[string]any{"type": "input_audio_buffer.append", "audio": audio})
	})
}
func (s *prismSession) SendToolResult(id, result string, failed bool) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.openaiRealtimeSession.SendToolResult(id, result, failed); err != nil {
		return err
	}
	s.parent = s.calls[id]
	delete(s.calls, id)
	return nil
}
func (s *prismSession) addHistory(role, text string) error {
	return s.enqueue(map[string]any{"type": "conversation.item.create", "event_id": generateAudioToken(), "item": map[string]any{"type": "message", "role": role, "text": text}})
}
func (s *prismSession) RestoreConversation(history []Message) error {
	for _, m := range history {
		if m.Content != "" && (m.Role == "user" || m.Role == "assistant" || m.Role == "system") {
			if err := s.addHistory(m.Role, m.Content); err != nil {
				return err
			}
		}
	}
	return nil
}
func (s *prismSession) SendText(role, text string) error {
	if role != "user" {
		return s.addHistory(role, text)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.text = strings.TrimSpace(s.text + "\n" + text)
	return nil
}
func (s *prismSession) RequestResponse() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	meta := map[string]string{"prism_cause": "proactive"}
	response := map[string]any{"metadata": meta}
	if s.parent != "" {
		meta["prism_cause"] = "tool_continuation"
		meta["prism_parent_response_id"] = s.parent
		// One request has one cause. Text the caller sent while the tool ran
		// joins the conversation so this continuation already answers it.
		if s.text != "" {
			if err := s.addHistory("user", s.text); err != nil {
				return err
			}
			s.text = ""
		}
	} else if s.text != "" {
		meta["prism_cause"] = "user_text"
		response["prism_input_text"] = s.text
	}
	if err := s.enqueue(map[string]any{"type": "response.create", "event_id": generateAudioToken(), "response": response}); err != nil {
		return err
	}
	if s.parent != "" {
		s.parent = ""
	} else {
		s.text = ""
	}
	return nil
}
