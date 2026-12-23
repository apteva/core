package core

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/gobwas/ws"
)

type phonicSession struct {
	*openaiRealtimeSession
	// Phonic sends no item identity. Core needs one per reply to clear, credit
	// and truncate playback, and one per caller turn to tell turns apart.
	responseID  string
	userItem    string
	interrupted bool // reply cut short; its remaining chunks are stale
	mu          sync.Mutex
	userText    string
}

func phonicTools(tools []NativeTool) []map[string]any {
	result := make([]map[string]any, 0, len(tools))
	for _, tool := range tools {
		function := map[string]any{"name": tool.Name, "description": tool.Description, "parameters": tool.Parameters, "strict": true}
		result = append(result, map[string]any{"type": "custom_websocket", "execution_mode": "sync", "tool_call_output_timeout_ms": 60000, "tool_schema": map[string]any{"type": "function", "function": function}})
	}
	return result
}
func openPhonic(ctx context.Context, p *voiceProvider, o RealtimeSessionOpts) (RealtimeSession, error) {
	payload, err := json.Marshal(map[string]any{"type": "config", "model": o.Model, "voice_id": o.Voice, "system_prompt": o.Instructions, "input_format": "pcm_24000", "output_format": "pcm_24000", "tools": phonicTools(o.Tools)})
	if err != nil {
		return nil, err
	}
	dialer := ws.Dialer{Timeout: 10 * time.Second, Header: ws.HandshakeHeaderHTTP(http.Header{"Authorization": {"Bearer " + p.credentials["PHONIC_API_KEY"]}})}
	conn, br, _, err := dialer.Dial(ctx, p.url("wss://api.phonic.ai/v1/sts/ws"))
	if err != nil {
		return nil, fmt.Errorf("phonic dial: %w", err)
	}
	s := &phonicSession{openaiRealtimeSession: newVoiceTransport(p, o)}
	s.lastMeteredAt = time.Now()
	s.conn = conn
	if br != nil {
		s.conn = &voiceBufferedConn{conn, br}
	}
	if err = enqueueVoiceJSON(s.openaiRealtimeSession, payload); err != nil {
		_ = s.Close()
		return nil, err
	}
	startVoiceTransport(ctx, s.openaiRealtimeSession, s.readPhonic)
	return s, nil
}

type phonicEvent struct {
	Type, Audio, Text string
	ToolID            string `json:"tool_call_id"`
	ToolName          string `json:"tool_name"`
	Parameters        json.RawMessage
	Error             json.RawMessage
}

func (s *phonicSession) readPhonic() {
	for {
		data, op, err := readRealtimeServerData(s.conn, s.enqueueFrame)
		if err != nil {
			select {
			case <-s.done:
				return
			default:
			}
			s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: realtimeAdapterError(RealtimeErrorTransport, fmt.Errorf("phonic read: %w", err))})
			return
		}
		if op != ws.OpText {
			continue
		}
		var v phonicEvent
		if err = json.Unmarshal(data, &v); err != nil {
			s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: realtimeAdapterError(RealtimeErrorProtocol, err)})
			return
		}
		s.translatePhonic(v)
		if v.Type == "assistant_ended_conversation" || v.Type == "error" {
			return
		}
	}
}
func (s *phonicSession) translatePhonic(v phonicEvent) {
	ev := RealtimeEvent{ObservedAt: time.Now(), ResponseID: s.responseID}
	switch v.Type {
	case "ready_to_start_conversation":
		ev.Type = RealtimeEventSessionReady
		ev.Settings = s.settings
	case "input_text":
		ev.Type = RealtimeEventTranscriptInput
		ev.Transcript = v.Text
		ev.Final = true
		if s.userItem == "" {
			s.userItem = "caller-" + generateAudioToken()
		}
		ev.ResponseID, ev.ItemID = "", s.userItem
		s.userItem = ""
	case "user_started_speaking":
		s.userItem = "caller-" + generateAudioToken()
		ev.Type = RealtimeEventSpeechStarted
		ev.ResponseID, ev.ItemID = "", s.userItem
	case "user_finished_speaking":
		s.interrupted = false // whatever follows answers this turn
		ev.Type = RealtimeEventSpeechStopped
	case "assistant_started_speaking":
		s.interrupted = false
		if s.responseID == "" { // audio may have opened this reply already
			s.responseID = generateAudioToken()
		}
		ev.Type = RealtimeEventResponseStarted
		ev.ResponseID = s.responseID
	case "audio_chunk", "audio_chunk_response":
		if s.interrupted {
			return
		}
		if s.responseID == "" {
			s.responseID = generateAudioToken()
		}
		item := "reply-" + s.responseID
		if v.Text != "" {
			s.emitControl(RealtimeEvent{Type: RealtimeEventTranscriptOutput, Transcript: v.Text, TranscriptDelta: true, ResponseID: s.responseID, ItemID: item})
		}
		if v.Audio != "" {
			s.translate(&openaiRealtimeEvent{Type: "response.audio.delta", Delta: v.Audio, ResponseID: s.responseID, ItemID: item})
		}
		return
	case "assistant_finished_speaking", "interrupted_response", "assistant_chose_not_to_respond":
		ev.Type = RealtimeEventResponseDone
		ev.Usage.SessionSeconds = s.takeSessionSeconds(time.Now())
		s.responseID, s.interrupted = "", v.Type == "interrupted_response"
	case "tool_call":
		ev.Type = RealtimeEventToolCall
		ev.ToolCallID = v.ToolID
		ev.ToolName = v.ToolName
		ev.ToolArgs = string(v.Parameters)
	case "tool_call_interrupted":
		ev.Type = RealtimeEventToolCallCancelled
		ev.ToolCallID = v.ToolID
	case "assistant_ended_conversation":
		ev.Type = RealtimeEventSessionEnded
		ev.Terminal = true
	case "error":
		ev.Type = RealtimeEventError
		ev.Err = fmt.Errorf("phonic: %s", v.Error)
	default:
		return
	}
	s.emitControl(ev)
}
func (s *phonicSession) SendAudio(b []byte) error {
	return s.SendAudioFrame(RealtimeInputAudio{Audio: b})
}
func (s *phonicSession) SendAudioFrame(f RealtimeInputAudio) error {
	return sendVoiceAudio(s.openaiRealtimeSession, f, map[string]any{"type": "audio_chunk", "audio": base64.StdEncoding.EncodeToString(f.Audio)})
}
func (s *phonicSession) SendText(role, text string) error {
	if role == "user" {
		s.mu.Lock()
		defer s.mu.Unlock()
		s.userText += text
		return nil
	}
	return s.enqueue(map[string]any{"type": "add_system_message", "system_message": role + ": " + text})
}
func (s *phonicSession) RestoreConversation(history []Message) error {
	for _, m := range history {
		if m.Role == "user" || m.Role == "assistant" {
			if err := s.enqueue(map[string]any{"type": "add_system_message", "system_message": "Prior transcript (" + m.Role + "): " + m.Content}); err != nil {
				return err
			}
		}
	}
	return nil
}
func (s *phonicSession) RequestResponse() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	msg := map[string]any{"type": "generate_reply"}
	if s.userText != "" {
		msg["user_message"] = s.userText
	}
	if err := s.enqueue(msg); err != nil {
		return err
	}
	s.userText = ""
	return nil
}
func (s *phonicSession) UpdateConfiguration(instructions string, tools []NativeTool) error {
	if err := s.enqueue(map[string]any{"type": "update_system_prompt", "system_prompt": instructions}); err != nil {
		return err
	}
	return s.enqueue(map[string]any{"type": "update_tools_subset", "tools": phonicTools(tools)})
}
func (s *phonicSession) SendsToolResultsImmediately() bool { return true }
func (s *phonicSession) SendToolResult(id, result string, failed bool) error {
	if failed {
		result = "ERROR: " + result
	}
	return s.enqueue(map[string]any{"type": "tool_call_output", "tool_call_id": id, "output": result})
}

// Phonic handles interruptions in its audio stream. It has no item truncation API.
func (s *phonicSession) Interrupt() error { return s.SendText("system", "Stop speaking and listen.") }
func (s *phonicSession) Truncate(string, int) error {
	return fmt.Errorf("Phonic manages playback interruptions")
}
