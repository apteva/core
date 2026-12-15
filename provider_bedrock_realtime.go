package core

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

// The SDK owns SigV4 and HTTP/2 event-stream framing. The session owns
// Nova's prompt and content lifetimes, including interleaved tool results.
type novaStream interface {
	Send(context.Context, types.InvokeModelWithBidirectionalStreamInput) error
	Events() <-chan types.InvokeModelWithBidirectionalStreamOutput
	Err() error
	Close() error
}
type novaSession struct {
	*openaiRealtimeSession
	stream        novaStream
	prompt, audio string
	instructions  string
	tools         []NativeTool
	blocks        map[string]novaBlock
	endOnce       sync.Once
	endErr        error
}
type novaBlock struct{ role, stage string }

func openNova(ctx context.Context, p *voiceProvider, o RealtimeSessionOpts) (RealtimeSession, error) {
	c := p.credentials
	if !voiceDNSLabel.MatchString(c["BEDROCK_REGION"]) {
		return nil, fmt.Errorf("invalid Bedrock region")
	}
	cfg := aws.Config{Region: c["BEDROCK_REGION"], Credentials: aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		return aws.Credentials{AccessKeyID: c["BEDROCK_ACCESS_KEY_ID"], SecretAccessKey: c["BEDROCK_SECRET_ACCESS_KEY"], SessionToken: c["BEDROCK_SESSION_TOKEN"]}, nil
	})}
	client := bedrockruntime.NewFromConfig(cfg)
	out, err := client.InvokeModelWithBidirectionalStream(ctx, &bedrockruntime.InvokeModelWithBidirectionalStreamInput{ModelId: aws.String(o.Model)})
	if err != nil {
		return nil, fmt.Errorf("Bedrock voice: %w", err)
	}
	return startNova(ctx, p, o, out.GetStream())
}

func startNova(ctx context.Context, p *voiceProvider, o RealtimeSessionOpts, stream novaStream) (*novaSession, error) {
	s := &novaSession{openaiRealtimeSession: newVoiceTransport(p, o), stream: stream, prompt: generateAudioToken(), audio: generateAudioToken(), blocks: map[string]novaBlock{}, instructions: o.Instructions, tools: o.Tools}
	s.closeTransport = stream.Close
	s.writeTransport = func(f realtimeOutboundFrame, budget time.Duration) error {
		sendCtx, cancel := context.WithTimeout(ctx, budget)
		defer cancel()
		// Enqueue a content block as one command to prevent partial admission.
		batch := []json.RawMessage{f.data}
		if len(f.data) > 0 && f.data[0] == '[' {
			if err := json.Unmarshal(f.data, &batch); err != nil {
				return err
			}
		}
		for _, data := range batch {
			if err := stream.Send(sendCtx, &types.InvokeModelWithBidirectionalStreamInputMemberChunk{Value: types.BidirectionalInputPayloadPart{Bytes: data}}); err != nil {
				return err
			}
		}
		return nil
	}
	setup, err := s.setup(o)
	if err == nil {
		err = s.batch(setup)
	}
	if err != nil {
		_ = s.Close()
		return nil, err
	}
	startVoiceTransport(ctx, s.openaiRealtimeSession, s.readNova)
	return s, nil
}

type novaEvent map[string]any

func nova(kind string, body map[string]any) novaEvent {
	return novaEvent{"event": map[string]any{kind: body}}
}
func (s *novaSession) batch(events []novaEvent) error {
	data, err := json.Marshal(events)
	if err != nil {
		return err
	}
	return enqueueVoiceJSON(s.openaiRealtimeSession, data)
}
func (s *novaSession) content(role, text, toolID string, interactive bool) []novaEvent {
	id := generateAudioToken()
	start := map[string]any{"role": role, "type": "TEXT", "interactive": interactive, "promptName": s.prompt, "contentName": id}
	format := map[string]string{"mediaType": "text/plain"}
	kind := "textInput"
	if toolID != "" {
		kind = "toolResult"
		start["type"] = "TOOL"
		start["toolResultInputConfiguration"] = map[string]any{"toolUseId": toolID, "type": "TEXT", "textInputConfiguration": format}
	} else {
		start["textInputConfiguration"] = format
	}
	return []novaEvent{nova("contentStart", start), nova(kind, map[string]any{"promptName": s.prompt, "contentName": id, "content": text}), nova("contentEnd", map[string]any{"promptName": s.prompt, "contentName": id})}
}
func (s *novaSession) setup(o RealtimeSessionOpts) ([]novaEvent, error) {
	audio := func() map[string]any {
		return map[string]any{"mediaType": "audio/lpcm", "sampleRateHertz": 24000, "sampleSizeBits": 16, "channelCount": 1, "encoding": "base64", "audioType": "SPEECH"}
	}
	output := audio()
	output["voiceId"] = o.Voice
	prompt := map[string]any{"promptName": s.prompt, "audioOutputConfiguration": output, "textOutputConfiguration": map[string]string{"mediaType": "text/plain"}}
	if len(o.Tools) > 0 {
		var tools []map[string]any
		for _, t := range o.Tools {
			schema, err := json.Marshal(t.Parameters)
			if err != nil {
				return nil, err
			}
			tools = append(tools, map[string]any{"toolSpec": map[string]any{"name": t.Name, "description": t.Description, "inputSchema": map[string]string{"json": string(schema)}}})
		}
		prompt["toolConfiguration"] = map[string]any{"tools": tools}
		prompt["toolUseOutputConfiguration"] = map[string]string{"mediaType": "application/json"}
	}
	events := []novaEvent{nova("sessionStart", map[string]any{"inferenceConfiguration": map[string]any{"maxTokens": 2048, "topP": 0.9, "temperature": 0.7}}), nova("promptStart", prompt)}
	if o.Instructions != "" {
		events = append(events, s.content("SYSTEM", o.Instructions, "", false)...)
	}
	for _, m := range o.History {
		if (m.Role == "user" || m.Role == "assistant") && m.Content != "" {
			events = append(events, s.content(strings.ToUpper(m.Role), m.Content, "", false)...)
		}
	}
	return append(events, nova("contentStart", map[string]any{"promptName": s.prompt, "contentName": s.audio, "type": "AUDIO", "role": "USER", "interactive": true, "audioInputConfiguration": audio()})), nil
}

func (s *novaSession) SendAudio(b []byte) error {
	return s.SendAudioFrame(RealtimeInputAudio{Audio: b})
}
func (s *novaSession) SendAudioFrame(f RealtimeInputAudio) error {
	return sendVoiceAudio(s.openaiRealtimeSession, f, nova("audioInput", map[string]any{"promptName": s.prompt, "contentName": s.audio, "content": base64.StdEncoding.EncodeToString(f.Audio)}))
}
func (s *novaSession) SendToolResult(id, result string, failed bool) error {
	if failed {
		result = "ERROR: " + result
	}
	return s.batch(s.content("TOOL", result, id, false))
}
func (s *novaSession) SendsToolResultsImmediately() bool { return true }
func (s *novaSession) SendText(role, text string) error {
	if role != "user" {
		text = "[" + role + "] " + text
	}
	return s.batch(s.content("USER", text, "", true))
}
func (s *novaSession) RequestResponse() error              { return nil } // interactive input triggers generation
func (s *novaSession) RestoreConversation([]Message) error { return nil } // history precedes the audio container
func (s *novaSession) PreviewConfigurationUpdate(instructions string, tools []NativeTool) RealtimeConfigurationDisposition {
	if instructions == s.instructions && reflect.DeepEqual(tools, s.tools) {
		return RealtimeConfigurationUnchanged
	}
	return RealtimeConfigurationRestartRequired
}
func (s *novaSession) UpdateConfiguration(instructions string, tools []NativeTool) error {
	if s.PreviewConfigurationUpdate(instructions, tools) == RealtimeConfigurationRestartRequired {
		return ErrRealtimeConfigurationRestartRequired
	}
	return nil
}
func (s *novaSession) Interrupt() error { return s.SendText("system", "Stop speaking and listen.") }
func (s *novaSession) Truncate(string, int) error {
	return fmt.Errorf("Nova manages playback interruptions")
}
func (s *novaSession) BeginClose() error {
	s.endOnce.Do(func() {
		s.endErr = s.batch([]novaEvent{nova("contentEnd", map[string]any{"promptName": s.prompt, "contentName": s.audio}), nova("promptEnd", map[string]any{"promptName": s.prompt}), nova("sessionEnd", map[string]any{})})
	})
	return s.endErr
}

func (s *novaSession) readNova() {
	ready := false
	for {
		select {
		case <-s.done:
			return
		case msg, ok := <-s.stream.Events():
			if !ok {
				if err := s.stream.Err(); err != nil {
					s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: realtimeAdapterError(RealtimeErrorTransport, err)})
				}
				s.emitControl(RealtimeEvent{Type: RealtimeEventSessionEnded})
				return
			}
			chunk, ok := msg.(*types.InvokeModelWithBidirectionalStreamOutputMemberChunk)
			if !ok {
				continue
			}
			if !ready {
				ready = true
				s.emitControl(RealtimeEvent{Type: RealtimeEventSessionReady, Settings: s.settings})
			}
			if err := s.translateNova(chunk.Value.Bytes); err != nil {
				s.emitControl(RealtimeEvent{Type: RealtimeEventError, Err: realtimeAdapterError(RealtimeErrorProtocol, err)})
				return
			}
		}
	}
}

type novaOutput struct {
	CompletionID, ContentID, Role, Content, AdditionalModelFields, ToolUseID, ToolName, StopReason string
	Details                                                                                        struct {
		Delta struct {
			Input, Output struct{ SpeechTokens, TextTokens int }
		}
	}
}

func (s *novaSession) translateNova(data []byte) error {
	var envelope struct{ Event map[string]novaOutput }
	if err := json.Unmarshal(data, &envelope); err != nil {
		return err
	}
	for kind, v := range envelope.Event {
		ev := RealtimeEvent{ResponseID: v.CompletionID, ItemID: v.ContentID, ObservedAt: time.Now()}
		switch kind {
		case "completionStart":
			ev.Type = RealtimeEventResponseStarted
		case "contentStart":
			var fields struct{ GenerationStage string }
			if v.AdditionalModelFields != "" {
				_ = json.Unmarshal([]byte(v.AdditionalModelFields), &fields)
			}
			s.blocks[v.ContentID] = novaBlock{v.Role, fields.GenerationStage}
			continue
		case "contentEnd":
			delete(s.blocks, v.ContentID)
			if v.StopReason != "INTERRUPTED" {
				continue
			}
			ev.Type = RealtimeEventSpeechStarted
		case "audioOutput":
			s.translate(&openaiRealtimeEvent{Type: "response.audio.delta", Delta: v.Content, ResponseID: v.CompletionID, ItemID: v.ContentID})
			continue
		case "textOutput":
			block := s.blocks[v.ContentID]
			if block.stage == "SPECULATIVE" {
				continue
			}
			if block.role == "USER" {
				ev.Type = RealtimeEventTranscriptInput
			} else {
				ev.Type = RealtimeEventTranscriptOutput
			}
			ev.Transcript = v.Content
			ev.Final = true
		case "toolUse":
			ev.Type = RealtimeEventToolCall
			ev.ToolCallID = v.ToolUseID
			ev.ToolName = v.ToolName
			ev.ToolArgs = v.Content
		case "completionEnd":
			ev.Type = RealtimeEventResponseDone
		case "usageEvent":
			in, out := v.Details.Delta.Input, v.Details.Delta.Output
			ev.Type = RealtimeEventSessionUsage
			ev.Usage = RealtimeUsage{TextInputTokens: in.TextTokens, AudioInputTokens: in.SpeechTokens, TextOutputTokens: out.TextTokens, AudioOutputTokens: out.SpeechTokens, InputTokens: in.TextTokens + in.SpeechTokens, OutputTokens: out.TextTokens + out.SpeechTokens}
			ev.Usage.TotalTokens = ev.Usage.InputTokens + ev.Usage.OutputTokens
		default:
			continue
		}
		s.emitControl(ev)
	}
	return nil
}
