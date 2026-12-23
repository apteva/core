package core

import (
	"fmt"
	"time"
)

const (
	inferenceRetryFirst = time.Minute
	inferenceRetryMax   = 30 * time.Minute
)

func inferenceRetryDelay(failures int) time.Duration {
	delay := inferenceRetryFirst
	for i := 1; i < failures && delay < inferenceRetryMax; i++ {
		delay *= 2
	}
	return min(delay, inferenceRetryMax)
}

// waitToRetryInference waits after a turn whose model call failed for good.
// The turn's input is saved but unanswered, so the thread tries again by
// itself, further and further apart, and at once on an event or a change of
// configuration. An agent timer that comes due earlier is kept. It reports
// false when the thread must stop.
func (t *Thinker) waitToRetryInference(now time.Time) bool {
	t.inferenceFailures++
	// An assignment has already reported its failure to the parent, which
	// decides what happens next.
	if t.work == nil {
		t.inferenceRetryAt = now.Add(inferenceRetryDelay(t.inferenceFailures))
		if t.nextWakeAt.After(now) && t.nextWakeAt.Before(t.inferenceRetryAt) {
			t.inferenceRetryAt = t.nextWakeAt
		}
	}
	t.publishRuntimeStatus()
	var timerC <-chan time.Time
	if !t.inferenceRetryAt.IsZero() {
		timer := time.NewTimer(t.inferenceRetryAt.Sub(now))
		defer timer.Stop()
		timerC = timer.C
		logMsg("RUN", fmt.Sprintf("[%s] model call failed %d turns in a row; trying again at %s", t.threadID, t.inferenceFailures, pendingWakeDescription(t.inferenceRetryAt)))
	}
	defer func() {
		t.inferenceRetryAt = time.Time{}
		t.publishRuntimeStatus()
	}()
	for {
		select {
		case <-t.quit:
			return false
		case <-timerC:
			t.wakeReason = "retry"
			return true
		case <-t.sub.Wake:
			t.wakeReason = "event"
			return true
		case paused := <-t.pause:
			t.paused = paused
			return true
		case <-t.mutationWake:
			if t.applyRuntimeMutationsWhileWaiting() {
				return true
			}
		}
	}
}

func (t *Thinker) inferenceRecovered() {
	t.inferenceFailures = 0
}

// nextActivityAt is when the thread will next act by itself: the retry of a
// failed turn if one is due, otherwise the agent's own timer.
func (s thinkerRuntimeStatus) nextActivityAt() time.Time {
	if !s.RetryAt.IsZero() {
		return s.RetryAt
	}
	return s.NextWakeAt
}
