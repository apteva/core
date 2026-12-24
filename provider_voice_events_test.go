package core

import (
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
)

func drainRealtimeEvents(events <-chan RealtimeEvent) (all []RealtimeEvent) {
	for {
		select {
		case e := <-events:
			all = append(all, e)
		default:
			return all
		}
	}
}

func TestOpenAIRealtimeCarriesFailedResponseAndLostTranscript(t *testing.T) {
	s := newTranslationSession()
	for _, raw := range []string{
		`{"type":"response.done","response":{"id":"r1","status":"failed","status_details":{"type":"failed","error":{"type":"server_error","code":"overloaded","message":"try again"}}}}`,
		`{"type":"response.done","response":{"id":"r2","status":"incomplete","status_details":{"type":"incomplete","reason":"content_filter"}}}`,
		`{"type":"response.done","response":{"id":"r3","status":"completed"}}`,
		`{"type":"conversation.item.input_audio_transcription.failed","item_id":"caller-1","error":{"type":"transcription_error","message":"inaudible"}}`,
	} {
		var e openaiRealtimeEvent
		if err := json.Unmarshal([]byte(raw), &e); err != nil {
			t.Fatal(err)
		}
		s.translate(&e)
	}
	got := drainRealtimeEvents(s.events)
	if len(got) != 4 {
		t.Fatalf("events=%d, want 4: %+v", len(got), got)
	}
	if got[0].ResponseStatus != "failed" || got[0].ResponseError != "server_error: overloaded: try again" {
		t.Fatalf("failed response lost its reason: %+v", got[0])
	}
	if got[1].ResponseStatus != "incomplete" || got[1].ResponseError != "content_filter" {
		t.Fatalf("incomplete response lost its reason: %+v", got[1])
	}
	if got[2].ResponseStatus != "" {
		t.Fatalf("completed response marked: %+v", got[2])
	}
	if got[3].Type != RealtimeEventInputTranscriptLost || got[3].ItemID != "caller-1" || got[3].Err == nil || got[3].Terminal {
		t.Fatalf("lost transcript = %+v", got[3])
	}
}

func TestPhonicRepliesAndCallerTurnsHaveIdentity(t *testing.T) {
	s := &phonicSession{openaiRealtimeSession: newTranslationSession()}
	audio := base64.StdEncoding.EncodeToString([]byte{1, 0})
	say := func(kind, text, sound string) []RealtimeEvent {
		s.translatePhonic(phonicEvent{Type: kind, Text: text, Audio: sound})
		return drainRealtimeEvents(s.events)
	}
	speech := say("user_started_speaking", "", "")[0]
	words := say("input_text", "Hello", "")[0]
	if speech.ItemID == "" || words.ItemID != speech.ItemID || words.ResponseID != "" {
		t.Fatalf("caller turn split: %+v / %+v", speech, words)
	}
	second := say("input_text", "Hello again", "")[0]
	if second.ItemID == "" || second.ItemID == words.ItemID {
		t.Fatalf("second caller turn reused %q", words.ItemID)
	}
	// Audio may arrive before the start notice; both belong to one reply.
	first := say("audio_chunk", "Hi", audio)
	started := say("assistant_started_speaking", "", "")[0]
	if len(first) != 2 || first[0].ItemID == "" || first[1].ItemID != first[0].ItemID || first[1].ResponseID != started.ResponseID {
		t.Fatalf("reply identity: %+v, started %+v", first, started)
	}
	if done := say("interrupted_response", "", "")[0]; done.Type != RealtimeEventResponseDone || done.ResponseID != started.ResponseID {
		t.Fatalf("interrupted reply = %+v", done)
	}
	if late := say("audio_chunk", "stale", audio); len(late) != 0 {
		t.Fatalf("stale audio of the interrupted reply passed: %+v", late)
	}
	say("user_finished_speaking", "", "")
	next := say("audio_chunk", "", audio)
	if len(next) != 1 || next[0].ItemID == "" || next[0].ItemID == first[0].ItemID {
		t.Fatalf("next reply = %+v", next)
	}
}

func startTestNova(t *testing.T) (RealtimeSession, func(...string)) {
	t.Helper()
	p := testVoiceProvider(t, "aws-bedrock-realtime")
	mock := &mockNovaStream{make(chan []byte, 20), make(chan types.InvokeModelWithBidirectionalStreamOutput, 32)}
	s, err := startNova(t.Context(), p, RealtimeSessionOpts{Model: p.model, Voice: p.voice}, mock)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.Close() })
	return s, func(raws ...string) {
		for _, raw := range raws {
			mock.out <- &types.InvokeModelWithBidirectionalStreamOutputMemberChunk{Value: types.BidirectionalOutputPayloadPart{Bytes: []byte(`{"event":` + raw + `}`)}}
		}
	}
}

func collectRealtimeEvents(t *testing.T, s RealtimeSession, last func(RealtimeEvent) bool) (all []RealtimeEvent) {
	t.Helper()
	timeout := time.After(3 * time.Second)
	for {
		select {
		case e := <-s.Events():
			all = append(all, e)
			if last(e) {
				return all
			}
		case <-timeout:
			t.Fatalf("event missing after %+v", all)
		}
	}
}

func TestNovaEndsEachReplyWithinOneCompletion(t *testing.T) {
	s, send := startTestNova(t)
	reply := func(id string) []string {
		return []string{
			`{"contentStart":{"completionId":"c","contentId":"` + id + `","type":"AUDIO","role":"ASSISTANT"}}`,
			`{"audioOutput":{"completionId":"c","contentId":"` + id + `","content":"AQI="}}`,
			`{"contentEnd":{"completionId":"c","contentId":"` + id + `","type":"AUDIO","stopReason":"END_TURN"}}`,
		}
	}
	send(`{"completionStart":{"completionId":"c"}}`)
	send(reply("a1")...)
	send(reply("a2")...)
	send(`{"completionEnd":{"completionId":"c"}}`, `{"usageEvent":{"completionId":"c"}}`)
	var done, audio []string
	for _, e := range collectRealtimeEvents(t, s, func(e RealtimeEvent) bool { return e.Type == RealtimeEventSessionUsage }) {
		switch e.Type {
		case RealtimeEventResponseDone:
			done = append(done, e.ResponseID)
		case RealtimeEventAudioOut:
			audio = append(audio, e.ResponseID)
		}
	}
	if len(done) != 2 || len(audio) != 2 || done[0] != audio[0] || done[1] != audio[1] || done[0] == done[1] {
		t.Fatalf("replies done=%v audio=%v, want two distinct finished replies", done, audio)
	}
}

func TestNovaInterruptionMarkerIsNotSpeech(t *testing.T) {
	s, send := startTestNova(t)
	send(
		`{"completionStart":{"completionId":"c"}}`,
		`{"contentStart":{"completionId":"c","contentId":"a","type":"AUDIO","role":"ASSISTANT"}}`,
		`{"audioOutput":{"completionId":"c","contentId":"a","content":"AQI="}}`,
		`{"contentStart":{"completionId":"c","contentId":"m","type":"TEXT","role":"ASSISTANT"}}`,
		`{"textOutput":{"completionId":"c","contentId":"m","role":"ASSISTANT","content":"{ \"interrupted\" : true }"}}`,
		`{"usageEvent":{"completionId":"c"}}`,
	)
	speech, done := 0, ""
	for _, e := range collectRealtimeEvents(t, s, func(e RealtimeEvent) bool { return e.Type == RealtimeEventSessionUsage }) {
		if strings.Contains(e.Transcript, "interrupted") {
			t.Fatalf("control marker entered the transcript: %+v", e)
		}
		if e.Type == RealtimeEventSpeechStarted {
			speech++
		}
		if e.Type == RealtimeEventResponseDone {
			done = e.ResponseStatus
		}
	}
	if speech != 1 || done != "cancelled" {
		t.Fatalf("speech starts=%d reply status=%q, want one interruption of a cancelled reply", speech, done)
	}
}

func TestRimeToolContinuationKeepsCallerText(t *testing.T) {
	s := &prismSession{openaiRealtimeSession: newTranslationSession(), calls: map[string]string{"job": "parent"}}
	if err := s.SendText("user", "And make it Tuesday."); err != nil {
		t.Fatal(err)
	}
	if err := s.SendToolResult("job", "ok", false); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := s.RequestResponse(); err != nil {
			t.Fatal(err)
		}
	}
	var wire []string
	for len(s.outbox) > 0 {
		wire = append(wire, string((<-s.outbox).data))
	}
	all := strings.Join(wire, "\n")
	if strings.Count(all, "And make it Tuesday.") != 1 {
		t.Fatalf("caller text not sent exactly once:\n%s", all)
	}
	if text, create := strings.Index(all, "And make it Tuesday."), strings.Index(all, "tool_continuation"); text < 0 || create < text {
		t.Fatalf("caller text must precede the continuation:\n%s", all)
	}
}
