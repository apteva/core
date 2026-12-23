package core

import "time"

const realtimeResponseRetryDelay = 500 * time.Millisecond

// realtimeResponseRetry repeats one silent, failed reply. Without it the caller
// hears nothing and the turn is lost until they speak again. Guarded by
// responseMu.
type realtimeResponseRetry struct {
	delay   time.Duration // test override; zero uses realtimeResponseRetryDelay
	at      time.Time     // zero when no retry is waiting
	used    bool          // one repeat per failure run, not one per failure
	started uint64        // caller activity seen when the running reply began
	audible map[string]bool
}

// noteCallerActivity marks speech or a renderer onset. A reply that failed
// before it belongs to a turn the caller has moved past.
func (rt *RealtimeThinker) noteCallerActivity() {
	rt.callerActivity.Add(1)
	rt.callerSpeechAt.Store(time.Now().UnixNano())
}

func (rt *RealtimeThinker) noteResponseBegan() {
	rt.responseMu.Lock()
	rt.responseRetry.started = rt.callerActivity.Load()
	rt.responseMu.Unlock()
}

func (rt *RealtimeThinker) noteResponseAudio(responseID string) {
	if rt.capabilities.ContinuousConversation {
		return
	}
	rt.responseMu.Lock()
	r := &rt.responseRetry
	if r.audible == nil || len(r.audible) >= 64 {
		r.audible = map[string]bool{}
	}
	r.audible[responseID] = true
	rt.responseMu.Unlock()
}

// finishResponseOutcome reports a reply that did not complete and says whether
// it will be asked for again. Cancelled replies are intentional.
func (rt *RealtimeThinker) finishResponseOutcome(event RealtimeEvent, hadToolBatch bool) bool {
	failed := event.ResponseStatus == "failed" || event.ResponseStatus == "incomplete"
	blocked := hadToolBatch || rt.pendingToolWork() || rt.paused || rt.completionRequested() || rt.capabilities.ContinuousConversation
	rt.responseMu.Lock()
	r := &rt.responseRetry
	audible := r.audible[event.ResponseID]
	delete(r.audible, event.ResponseID)
	if !failed {
		if event.ResponseStatus == "" {
			r.used = false
		}
		rt.responseMu.Unlock()
		return false
	}
	delay := r.delay
	if delay <= 0 {
		delay = realtimeResponseRetryDelay
	}
	retry := !blocked && !audible && !r.used && !rt.responseActive && !rt.responsePending && r.started == rt.callerActivity.Load()
	if retry {
		r.used = true
		r.at = time.Now().Add(delay)
	}
	rt.responseMu.Unlock()
	data := map[string]any{
		"provider": rt.provider.Name(), "response_id": event.ResponseID, "status": event.ResponseStatus,
		"error": event.ResponseError, "audio_produced": audible, "retry": retry,
	}
	if retry {
		data["retry_delay_ms"] = delay.Milliseconds()
	}
	logMsg("REALTIME", "["+rt.threadID+"] response "+event.ResponseStatus+": "+event.ResponseError)
	rt.emit("realtime.response_failed", data)
	return retry
}

func (rt *RealtimeThinker) responseRetryAt() time.Time {
	rt.responseMu.Lock()
	defer rt.responseMu.Unlock()
	return rt.responseRetry.at
}

func (rt *RealtimeThinker) retryFailedResponse(session RealtimeSession, now time.Time) {
	rt.responseMu.Lock()
	r := &rt.responseRetry
	if r.at.IsZero() {
		rt.responseMu.Unlock()
		return
	}
	abandoned := rt.paused || r.started != rt.callerActivity.Load()
	if !abandoned && now.Before(r.at) {
		rt.responseMu.Unlock()
		return
	}
	r.at = time.Time{}
	rt.responseMu.Unlock()
	if abandoned || session == nil {
		if !rt.responseInProgress() && !rt.pendingToolWork() {
			rt.Thinker.settleEventExecutions("realtime_response_done")
		}
		return
	}
	if err := rt.requestProviderResponse(session); err != nil {
		rt.closeForRecovery(session, false, "response_request_failed", err)
	}
}
