package core

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

func (s *fakeRealtimeSession) counts() (responses, interrupts, truncations, texts int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.responses, s.interrupts, len(s.truncations), len(s.texts)
}

func failedResponse(id, status string) RealtimeEvent {
	return RealtimeEvent{Type: RealtimeEventResponseDone, ResponseID: id, ResponseStatus: status, ResponseError: "server_error: overloaded"}
}

func TestRealtimeFailedReplyIsReportedAndRetriedOnce(t *testing.T) {
	rt, session := completionFixture(t)
	rt.responseRetry.delay = 20 * time.Millisecond
	runRecoveryThinker(t, rt)
	session.events <- RealtimeEvent{Type: RealtimeEventResponseStarted, ResponseID: "r1"}
	session.events <- failedResponse("r1", "failed")
	waitRecovery(t, func() bool { n, _, _, _ := session.counts(); return n == 1 })
	session.events <- RealtimeEvent{Type: RealtimeEventResponseStarted, ResponseID: "r2"}
	session.events <- failedResponse("r2", "failed")
	waitRecovery(t, func() bool { return len(recoveryEvents(rt, "realtime.response_failed")) == 2 })
	time.Sleep(80 * time.Millisecond)
	if n, _, _, _ := session.counts(); n != 1 {
		t.Fatalf("responses requested=%d, want a single retry", n)
	}
	events := recoveryEvents(rt, "realtime.response_failed")
	if events[0]["error"] != "server_error: overloaded" || events[0]["retry"] != true || events[1]["retry"] != false {
		t.Fatalf("telemetry = %v", events)
	}
	// A reply that works allows the next failure its own retry.
	session.events <- RealtimeEvent{Type: RealtimeEventResponseStarted, ResponseID: "r3"}
	session.events <- RealtimeEvent{Type: RealtimeEventResponseDone, ResponseID: "r3"}
	session.events <- RealtimeEvent{Type: RealtimeEventResponseStarted, ResponseID: "r4"}
	session.events <- failedResponse("r4", "incomplete")
	waitRecovery(t, func() bool { n, _, _, _ := session.counts(); return n == 2 })
}

func TestRealtimeFailedReplyIsNotRetriedWhenUnsafe(t *testing.T) {
	for name, tc := range map[string]struct {
		status string
		before func(*RealtimeThinker)
		after  func(*RealtimeThinker)
	}{
		"cancelled": {status: "cancelled"},
		"audible": {status: "failed", before: func(rt *RealtimeThinker) {
			rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventAudioOut, ResponseID: "r1", ItemID: "a", Audio: make([]byte, 960)})
		}},
		"caller spoke before the failure": {status: "failed", before: func(rt *RealtimeThinker) {
			rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventSpeechStarted})
		}},
		"caller spoke while waiting": {status: "failed", after: func(rt *RealtimeThinker) { rt.rendererSpeechStarted() }},
	} {
		t.Run(name, func(t *testing.T) {
			rt, session := completionFixture(t)
			rt.responseRetry.delay = time.Millisecond
			rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventResponseStarted, ResponseID: "r1"})
			if tc.before != nil {
				tc.before(rt)
			}
			rt.handleSessionEvent(failedResponse("r1", tc.status))
			if tc.after != nil {
				tc.after(rt)
			}
			rt.retryFailedResponse(session, time.Now().Add(time.Second))
			if n, _, _, _ := session.counts(); n != 0 || rt.responseInProgress() {
				t.Fatalf("responses=%d in progress=%v, want no retry", n, rt.responseInProgress())
			}
		})
	}
}

func TestRealtimeLateFinalTranscriptUnblocksToolsAfterReconnect(t *testing.T) {
	rt, _ := completionFixture(t)
	rt.recovery.blockedTools = map[string]bool{"book": true}
	rt.recovery.toolNames = map[string]bool{"lookup": true}
	rt.responseStarted() // server-side turn detection already answers
	rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventTranscriptInput, ItemID: "new-turn", Transcript: "Book it again.", Final: true})
	if len(rt.recovery.blockedTools) != 0 {
		t.Fatalf("tools still blocked after a new caller turn: %v", rt.recovery.blockedTools)
	}
	if !rt.recovery.toolNames["lookup"] {
		t.Fatal("tools already run in this turn were forgotten; a reconnect could repeat them")
	}
}

func TestRealtimeLostTranscriptCountsAsCallerTurn(t *testing.T) {
	rt, _ := completionFixture(t)
	rt.recovery.blockedTools = map[string]bool{"book": true}
	rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventInputTranscriptLost, ItemID: "unheard", Err: errors.New("inaudible")})
	if len(rt.recovery.blockedTools) != 0 {
		t.Fatal("tools stay blocked when the caller's words were lost")
	}
	events := recoveryEvents(rt, "realtime.transcript_incomplete")
	if len(events) != 1 || events[0]["direction"] != "input" || events[0]["error"] != "inaudible" {
		t.Fatalf("telemetry = %v", events)
	}
}

func TestRealtimeLongGoodbyeIsNotCut(t *testing.T) {
	rt, session := completionFixture(t)
	rt.completion.timeout = 120 * time.Millisecond
	for range 8 {
		rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventAudioOut, ResponseID: "bye", ItemID: "bye", Audio: make([]byte, 960)})
	}
	rt.requestCompletion("done")
	session.events <- RealtimeEvent{Type: RealtimeEventResponseDone, ResponseID: "bye"}
	done := runCompletionFixture(rt)
	for range 8 { // steady playback, longer in total than the timeout
		time.Sleep(50 * time.Millisecond)
		select {
		case frame := <-rt.audioOut:
			frame.written(true)
		case <-done:
			t.Fatalf("closing cut: %v", shutdownReceipt(t, rt))
		}
	}
	waitCompletionFixture(t, done)
	if got := shutdownReceipt(t, rt)["graceful_completion_outcome"]; got != "completed" {
		t.Fatalf("outcome=%v", got)
	}
}

func TestPauseAllStopsLiveAudio(t *testing.T) {
	rt, session := completionFixture(t)
	manager := NewThreadManager(newTestThinker())
	manager.threads["voice"] = &Thread{ID: "voice", IsRealtime: true, Thinker: rt.Thinker, Realtime: rt}
	runRecoveryThinker(t, rt)
	session.events <- RealtimeEvent{Type: RealtimeEventAudioOut, ResponseID: "r", ItemID: "a", Audio: make([]byte, 960)}
	waitRecovery(t, func() bool { return len(rt.audioOut) == 1 })
	manager.PauseAll(true)
	if !rt.inputPaused.Load() || !rt.outputPaused.Load() {
		t.Fatal("a paused call keeps listening or speaking")
	}
	if _, interrupts, _, _ := session.counts(); interrupts != 1 || len(rt.audioOut) != 0 {
		t.Fatalf("interrupts=%d queued frames=%d, want the running reply stopped", interrupts, len(rt.audioOut))
	}
	rt.admitRealtimeAudio(make([]byte, 960), time.Now())
	if rt.input.pending() {
		t.Fatal("caller audio admitted while paused")
	}
	manager.PauseAll(false)
	if rt.inputPaused.Load() || rt.outputPaused.Load() {
		t.Fatal("call stays silent after resuming")
	}
}

func TestRealtimeBackendResultSurvivesClosedSession(t *testing.T) {
	rt, voice, _, w := streamLatencyFixture(t)
	w.Kind, w.Worker, w.Status = "result", "worker", "completed"
	var acked []string
	rt.Thinker.ackInboxEvents = func(ids []string) error { acked = append(acked, ids...); return nil }
	rt.replaceSession(nil)
	rt.bridgeConnected = false
	rt.consumeThreadWork(Event{ID: "e1", Work: &w, Text: "The table is booked."})
	if len(acked) != 0 || !rt.needsSession() {
		t.Fatalf("acked=%v needs session=%v, want the result held for a new session", acked, rt.needsSession())
	}
	rt.replaceSession(voice)
	rt.flushRecoveryInput()
	if _, _, _, texts := voice.counts(); texts != 1 || voice.texts[0].Content != "The table is booked." || rt.backend.active {
		t.Fatalf("result not delivered after reconnect: %+v", voice.texts)
	}
	if len(acked) != 1 {
		t.Fatalf("acked=%v", acked)
	}
	rt.flushRecoveryInput()
	if _, _, _, texts := voice.counts(); texts != 1 {
		t.Fatal("result delivered twice")
	}
}

func TestRealtimeSupersededHeldResultIsDropped(t *testing.T) {
	rt, voice, _, w := streamLatencyFixture(t)
	w.Kind, w.Worker, w.Status = "result", "worker", "completed"
	rt.replaceSession(nil)
	rt.consumeThreadWork(Event{Work: &w, Text: "Tuesday is free."})
	rt.backend.revision++
	rt.replaceSession(voice)
	rt.flushRecoveryInput()
	if _, _, _, texts := voice.counts(); texts != 0 {
		t.Fatal("an answer to an older request was spoken")
	}
}

func TestRealtimeSpeechAfterFinishedReplyInterruptsNothing(t *testing.T) {
	for _, finished := range []bool{true, false} {
		rt, session := completionFixture(t)
		control := make(chan string, 4)
		rt.audioControl = control
		rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventAudioOut, ResponseID: "r", ItemID: "a", Audio: make([]byte, realtimePCMBytesPerSecond)})
		(<-rt.audioOut).written(true)
		if finished {
			rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventResponseDone, ResponseID: "r"})
		}
		rt.acknowledgePlayback("a", 1000)
		rt.rendererSpeechStarted()
		rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventSpeechStarted})
		_, interrupts, truncations, _ := session.counts()
		events := len(recoveryEvents(rt, "realtime.playback_interrupted"))
		if finished && (interrupts+truncations+events+len(control) != 0) {
			t.Fatalf("heard reply interrupted: interrupts=%d truncations=%d events=%d controls=%d", interrupts, truncations, events, len(control))
		}
		if !finished && (interrupts == 0 || truncations == 0) {
			t.Fatal("a reply still being generated was not interrupted")
		}
	}
}

func TestRealtimeUsageKeepsAllTokenFields(t *testing.T) {
	rt, _ := completionFixture(t)
	rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventSessionUsage, Usage: RealtimeUsage{TotalTokens: 9, AudioInputTokens: 4, AudioOutputTokens: 5}})
	events := recoveryEvents(rt, "realtime.usage")
	if len(events) != 1 || events[0]["audio_input_tokens"] != float64(4) || events[0]["audio_output_tokens"] != float64(5) || events[0]["total_tokens"] != float64(9) || events[0]["accounting"] != "delta" {
		t.Fatalf("usage = %v", events)
	}
}

func TestRealtimeUsageIncludesTimeAfterLastReply(t *testing.T) {
	rt, _ := completionFixture(t)
	metered := newTranslationSession()
	metered.lastMeteredAt = time.Now().Add(-90 * time.Second)
	rt.replaceSession(metered)
	metered.takeSessionSeconds(time.Now().Add(-60 * time.Second)) // last reply
	rt.replaceSession(newFakeRealtimeSession())
	events := recoveryEvents(rt, "realtime.usage")
	if len(events) != 1 {
		t.Fatalf("usage events=%v", events)
	}
	if seconds, _ := events[0]["session_seconds"].(float64); seconds < 59 || seconds > 65 {
		t.Fatalf("tail seconds=%v, want about 60", seconds)
	}
}

func TestRealtimeNoiseWithoutWordsStopsHoldingResults(t *testing.T) {
	rt, _ := completionFixture(t)
	rt.handleSessionEvent(RealtimeEvent{Type: RealtimeEventSpeechStarted})
	rt.callerSpeechPending.Store(true)
	if rt.executionChunkKind() != "context" {
		t.Fatal("fresh speech must hold spoken results back")
	}
	rt.callerSpeechAt.Store(time.Now().Add(-2 * realtimeCaptionWait).UnixNano())
	if rt.executionChunkKind() != "commentary" {
		t.Fatal("noise without words holds results back for good")
	}
	rt.lastCallerVoice.Store(time.Now().UnixNano())
	if rt.executionChunkKind() != "context" {
		t.Fatal("the caller is still speaking")
	}
}

func TestRealtimeLongAnswerSurvivesSteadyPlayback(t *testing.T) {
	rt, session := completionFixture(t)
	rt.audioLane.active.Store(true)
	defer rt.audioLane.active.Store(false)
	for range 4500 { // 90 s, generated at once
		if !rt.forwardRealtimeAudio(RealtimeEvent{Type: RealtimeEventAudioOut, ItemID: "long", Audio: make([]byte, 960)}, 1) {
			t.Fatal("answer refused")
		}
	}
	rt.outputMu.Lock()
	for i := range rt.outputPending {
		rt.outputPending[i].queuedAt = time.Now().Add(-time.Minute)
	}
	rt.outputProgressAt = time.Now().Add(-14 * time.Second)
	rt.outputMu.Unlock()
	(<-rt.audioOut).written(true)
	rt.pumpRealtimeOutput()
	select {
	case failure := <-rt.audioLane.failures:
		t.Fatalf("advancing playback failed: %s", failure.reason)
	default:
	}
	rt.outputMu.Lock()
	rt.outputProgressAt = time.Now().Add(-realtimeOutputStallLimit - time.Second)
	rt.outputMu.Unlock()
	rt.pumpRealtimeOutput()
	select {
	case failure := <-rt.audioLane.failures:
		if failure.reason != "output_age_limit" || failure.session != session {
			t.Fatalf("failure = %+v", failure)
		}
	default:
		t.Fatal("a stalled renderer was not reported")
	}
}

type failingRealtimeProvider struct{ fakeRealtimeProvider }

func (*failingRealtimeProvider) Open(context.Context, RealtimeSessionOpts) (RealtimeSession, error) {
	return nil, errors.New("no credentials")
}
func (*failingRealtimeProvider) RealtimeCapabilities(string) RealtimeCapabilities {
	return RealtimeCapabilities{ContinuousConversation: true, CoreExecution: true}
}

func realtimeSpawnFixture(t *testing.T, provider RealtimeProvider) *Thinker {
	t.Helper()
	t.Chdir(t.TempDir())
	parent := newTestThinkerFull()
	t.Cleanup(parent.Stop)
	parent.config.RealtimeEnabled = true
	parent.pool = &ProviderPool{
		providers: map[string]LLMProvider{"fireworks": parent.provider}, order: []string{"fireworks"}, default_: "fireworks",
		realtimeProviders: map[string]RealtimeProvider{provider.Name(): provider}, realtimeOrder: []string{provider.Name()}, realtimeDefault: provider.Name(),
	}
	return parent
}

func TestRealtimeFailedOpenLeavesNoExecutionThread(t *testing.T) {
	provider := &failingRealtimeProvider{}
	parent := realtimeSpawnFixture(t, provider)
	voice := newTestThinkerFull()
	voice.config, voice.pool, voice.threadID = parent.config, parent.pool, "voice"
	voice.quit = make(chan struct{})
	_, err := startRealtimeThinkerWithOutput(context.Background(), voice, provider, "", nil, nil, nil, RealtimeTurnDetectionConfig{}, RealtimeOutputConfig{})
	if err == nil || !strings.Contains(err.Error(), "no credentials") {
		t.Fatalf("open error = %v", err)
	}
	waitRecovery(t, func() bool { return len(parent.config.GetThreads()) == 0 && voice.threads.Count() == 0 })
}
