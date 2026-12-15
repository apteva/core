package core

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/gobwas/ws"
	"github.com/gobwas/ws/wsutil"
)

func testVoiceProvider(t *testing.T, name string) *voiceProvider {
	t.Helper()
	for _, k := range voiceAdapters[name].required {
		t.Setenv(k, "mock")
	}
	p := createRealtimeProviderByName(name)
	if p == nil || !isRealtimeProviderName(name) {
		t.Fatalf("missing adapter %s", name)
	}
	return p.(*voiceProvider)
}
func awaitVoiceEvent(t *testing.T, s RealtimeSession, want RealtimeEventType) RealtimeEvent {
	t.Helper()
	timeout := time.After(3 * time.Second)
	for {
		select {
		case ev, ok := <-s.Events():
			if !ok || ev.Err != nil {
				t.Fatalf("unexpected close/error waiting for %s: %v", want, ev.Err)
			}
			if ev.Type == want {
				return ev
			}
		case <-timeout:
			t.Fatalf("timed out waiting for %s", want)
		}
	}
}

func TestLiveVoiceSockets(t *testing.T) {
	for _, tc := range []struct {
		name, model, setup, ack, audio string
		samples                        int
	}{
		{"livekit-realtime", "openai/gpt-realtime-2.1", "session.update", "session.updated", "input_audio_buffer.append", 3},
		{"livekit-realtime", "openai/gpt-live-1.1", "session.start", "session.started", "session.input_audio.append", 3},
		{"alibaba-model-studio-realtime", "qwen-audio-3.1-live", "session.update", "session.updated", "session.input_audio.append", 2},
		{"phonic-realtime", "phonic-1.1", "config", "ready_to_start_conversation", "audio_chunk", 3},
		{"rime-realtime", "prism", "session.update", "session.updated", "input_audio_buffer.append", 2},
	} {
		t.Run(tc.model, func(t *testing.T) {
			p := testVoiceProvider(t, tc.name)
			release := make(chan struct{})
			result := make(chan error, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				conn, _, _, err := ws.UpgradeHTTP(r, w)
				if err != nil {
					result <- err
					return
				}
				defer conn.Close()
				conn.SetDeadline(time.Now().Add(4 * time.Second))
				read := func() (map[string]any, error) {
					data, _, err := wsutil.ReadClientData(conn)
					if err != nil {
						return nil, err
					}
					var obj map[string]any
					err = json.Unmarshal(data, &obj)
					return obj, err
				}
				send := func(data string) error { return wsutil.WriteServerMessage(conn, ws.OpText, []byte(data)) }
				auth := r.Header.Get("Authorization")
				if tc.name == "livekit-realtime" {
					parts := strings.Split(auth, ".")
					if len(parts) != 3 || r.URL.Query().Get("model") != tc.model {
						result <- fmt.Errorf("missing gateway JWT/model")
						return
					}
					claims, _ := base64.RawURLEncoding.DecodeString(parts[1])
					if !strings.Contains(string(claims), `"inference":{"perform":true}`) {
						result <- fmt.Errorf("bad inference grant")
						return
					}
				} else if auth != "Bearer mock" {
					result <- fmt.Errorf("missing API key")
					return
				}
				setup, err := read()
				if err != nil || setup["type"] != tc.setup {
					result <- fmt.Errorf("setup %v: %v", setup, err)
					return
				}
				if err = send(`{"type":"` + tc.ack + `","session":{}}`); err != nil {
					result <- err
					return
				}
				msg, err := read()
				if err != nil || msg["type"] != tc.audio {
					result <- fmt.Errorf("audio %v: %v", msg, err)
					return
				}
				raw, _ := base64.StdEncoding.DecodeString(fmt.Sprint(msg["audio"]))
				if len(raw) != tc.samples*2 {
					result <- fmt.Errorf("sample count %d", len(raw)/2)
					return
				}
				switch tc.name {
				case "alibaba-model-studio-realtime":
					err = send(`{"type":"session.delegation.created","delegation_id":"job","offset_ms":120}`)
				case "phonic-realtime":
					err = send(`{"type":"tool_call","tool_call_id":"job","tool_name":"lookup","parameters":{"id":7}}`)
				case "rime-realtime":
					err = send(`{"type":"response.function_call_arguments.done","response_id":"parent","call_id":"job","name":"lookup","arguments":"{}"}`)
				default:
					kind := "response.output_audio.delta"
					if tc.ack == "session.started" {
						kind = "session.input_transcript.delta"
					}
					err = send(`{"type":"` + kind + `","delta":"AAAAAA=="}`)
				}
				if err == nil && tc.name != "livekit-realtime" {
					var reply map[string]any
					reply, err = read()
					if err == nil {
						switch tc.name {
						case "phonic-realtime":
							if reply["type"] != "tool_call_output" || reply["tool_call_id"] != "job" {
								err = fmt.Errorf("tool result %v", reply)
							}
						case "alibaba-model-studio-realtime":
							if reply["type"] != "session.commentary.append" || reply["delegation_id"] != "job" {
								err = fmt.Errorf("delegation %v", reply)
							}
						case "rime-realtime":
							if reply["type"] != "conversation.item.create" {
								err = fmt.Errorf("bad result %v", reply)
								break
							}
							reply, err = read()
							if !strings.Contains(fmt.Sprint(reply), "prism_parent_response_id:parent") {
								err = fmt.Errorf("continuation %v", reply)
							}
						}
					}
				}
				result <- err
				<-release
			}))
			defer server.Close()
			defer close(release)
			p.endpoint = "ws" + strings.TrimPrefix(server.URL, "http")
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			s, err := p.Open(ctx, RealtimeSessionOpts{Model: tc.model, AudioInRate: 24000, AudioOutRate: 24000, Tools: []NativeTool{{Name: "lookup", Parameters: map[string]any{"type": "object"}}}})
			if err != nil {
				t.Fatal(err)
			}
			defer s.Close()
			awaitVoiceEvent(t, s, RealtimeEventSessionReady)
			if err = s.SendAudio([]byte{1, 0, 2, 0, 3, 0}); err != nil {
				t.Fatal(err)
			}
			switch tc.name {
			case "livekit-realtime":
				if tc.ack == "session.started" {
					awaitVoiceEvent(t, s, RealtimeEventTranscriptInput)
				} else {
					awaitVoiceEvent(t, s, RealtimeEventAudioOut)
				}
			case "alibaba-model-studio-realtime":
				ev := awaitVoiceEvent(t, s, RealtimeEventDelegation)
				err = s.(RealtimeContextSession).AppendContext(RealtimeContextUpdate{Kind: "commentary", DelegationID: ev.DelegationID, Content: "done"})
			default:
				ev := awaitVoiceEvent(t, s, RealtimeEventToolCall)
				err = s.SendToolResult(ev.ToolCallID, "done", false)
				if err == nil && !realtimeToolsAreAsync(s) {
					err = s.RequestResponse()
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			select {
			case err := <-result:
				if err != nil {
					t.Fatal(err)
				}
			case <-ctx.Done():
				t.Fatal(ctx.Err())
			}
		})
	}
}

type mockNovaStream struct {
	in  chan []byte
	out chan types.InvokeModelWithBidirectionalStreamOutput
}

func (m *mockNovaStream) Close() error                                                  { return nil }
func (m *mockNovaStream) Err() error                                                    { return nil }
func (m *mockNovaStream) Events() <-chan types.InvokeModelWithBidirectionalStreamOutput { return m.out }
func (m *mockNovaStream) Send(ctx context.Context, e types.InvokeModelWithBidirectionalStreamInput) error {
	select {
	case m.in <- e.(*types.InvokeModelWithBidirectionalStreamInputMemberChunk).Value.Bytes:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}
func TestLiveVoiceBedrockStream(t *testing.T) {
	p := testVoiceProvider(t, "aws-bedrock-realtime")
	mock := &mockNovaStream{make(chan []byte, 20), make(chan types.InvokeModelWithBidirectionalStreamOutput, 5)}
	s, err := startNova(t.Context(), p, RealtimeSessionOpts{Model: p.model, Voice: p.voice, Instructions: "Help", Tools: []NativeTool{{Name: "lookup", Parameters: map[string]any{"type": "object"}}}}, mock)
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	if err = s.SendAudio([]byte{1, 0}); err != nil {
		t.Fatal(err)
	}
	for _, raw := range []string{`{"event":{"audioOutput":{"content":"AQI="}}}`, `{"event":{"toolUse":{"toolName":"lookup","toolUseId":"job","content":"{}"}}}`} {
		mock.out <- &types.InvokeModelWithBidirectionalStreamOutputMemberChunk{Value: types.BidirectionalOutputPayloadPart{Bytes: []byte(raw)}}
	}
	if got := awaitVoiceEvent(t, s, RealtimeEventAudioOut); len(got.Audio) != 2 {
		t.Fatal("missing audio")
	}
	tool := awaitVoiceEvent(t, s, RealtimeEventToolCall)
	if tool.ToolName != "lookup" || tool.ToolCallID != "job" {
		t.Fatal(tool)
	}
	if err = s.SendToolResult(tool.ToolCallID, "ok", false); err != nil {
		t.Fatal(err)
	}
	if err = s.BeginClose(); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"sessionStart", "promptStart", "contentStart", "textInput", "contentEnd", "contentStart", "audioInput", "contentStart", "toolResult", "contentEnd", "contentEnd", "promptEnd", "sessionEnd"} {
		select {
		case data := <-mock.in:
			var e struct{ Event map[string]any }
			if json.Unmarshal(data, &e) != nil || e.Event[want] == nil {
				t.Fatalf("want %s, got %s", want, data)
			}
		case <-time.After(time.Second):
			t.Fatal(want)
		}
	}
}
func TestLiveVoiceGemini4Profiles(t *testing.T) {
	for _, effort := range []string{"", "minimal", "high"} {
		p, err := googleLiveProfileWithOptions(RealtimeSessionOpts{Model: "gemini-4-live", Reasoning: effort})
		if err != nil || !p.alpha || p.asyncTools != (effort == "high") || p.omitThinking == (effort == "high") {
			t.Fatalf("profile %q: %#v %v", effort, p, err)
		}
	}
}
