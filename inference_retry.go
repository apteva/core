package core

import (
	"errors"
	"fmt"
	"time"
)

const (
	inferenceRetryFirst = time.Minute
	inferenceRetryMax   = 30 * time.Minute
	// A refused or unfinished answer is billed, and the same request will
	// probably end the same way.
	unusableAnswerRetryFirst = 30 * time.Minute
	unusableAnswerRetryMax   = 24 * time.Hour
)

// inferenceRetryDelay is the wait after the given number of failed turns in a
// row, the last of which failed with err.
func inferenceRetryDelay(err error, failures int) time.Duration {
	delay, longest := inferenceRetryFirst, inferenceRetryMax
	var blocked *responseBlockedError
	var cut *outputTruncatedError
	if errors.As(err, &blocked) || errors.As(err, &cut) {
		delay, longest = unusableAnswerRetryFirst, unusableAnswerRetryMax
	}
	for i := 1; i < failures && delay < longest; i++ {
		delay *= 2
	}
	return min(delay, longest)
}

// waitToRetryInference waits after a turn whose model call failed for good.
// The turn's input is saved but unanswered, so the thread tries again by
// itself, further and further apart, and at once on an event or a change of
// configuration. An agent timer that comes due earlier is kept. It reports
// false when the thread must stop.
func (t *Thinker) waitToRetryInference(err error, now time.Time) bool {
	t.inferenceFailures++
	// An assignment has already reported its failure to the parent, which
	// decides what happens next.
	if t.work == nil {
		t.inferenceRetryAt = now.Add(inferenceRetryDelay(err, t.inferenceFailures))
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
