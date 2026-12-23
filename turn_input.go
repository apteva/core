package core

import (
	"fmt"
	"strings"
	"time"
)

// pendingToolWaitLimit bounds how long a turn waits for its tool calls. Every
// call already ends at its own timeout (toolCallTimeout, at most
// maxConnectorCallTimeout); this is the backstop for a call that never
// reports. A variable so tests can shorten it.
var pendingToolWaitLimit = maxConnectorCallTimeout + 30*time.Second

// operatorInterruptGrace is how long an operator message waits for calls that
// are about to finish. Without it, a message that arrives as quick calls start
// would answer all of them with placeholders and cost a second model call.
const operatorInterruptGrace = 250 * time.Millisecond

// gatherTurnInput collects everything the next model request must contain: the
// events on the bus and one result for every tool call of the last response.
//
// It waits for running calls until they finish, an operator message has waited
// operatorInterruptGrace, or limit passes. Calls still running then get a
// placeholder result, and their real result arrives later as a message.
//
// Runtime changes (a new child, an edited directive, a pause) are applied
// while waiting. They do not end the wait.
func (t *Thinker) gatherTurnInput(limit time.Duration) []drainedEvent {
	events := t.drainTurnEvents()
	if t.unansweredToolCount() > 0 {
		events = t.waitForToolResults(events, limit)
	}
	return t.closeToolBatch(events)
}

func (t *Thinker) waitForToolResults(events []drainedEvent, limit time.Duration) []drainedEvent {
	start := time.Now()
	backstop := time.NewTimer(limit)
	defer backstop.Stop()
	var grace <-chan time.Time
	seen := 0
	for {
		for ; seen < len(events); seen++ {
			if events[seen].Interrupts && grace == nil {
				timer := time.NewTimer(operatorInterruptGrace)
				defer timer.Stop()
				grace = timer.C
			}
		}
		if t.unansweredToolCount() == 0 {
			logMsg("RUN", fmt.Sprintf("[%s] pending tools drained in %s", t.threadID, time.Since(start)))
			return events
		}
		select {
		case <-backstop.C:
			logMsg("RUN", fmt.Sprintf("[%s] pending tool wait deadline (%s) — %d still in-flight", t.threadID, limit, t.unansweredToolCount()))
			return events
		case <-grace:
			logMsg("RUN", fmt.Sprintf("[%s] operator message ends the wait for %d running tools", t.threadID, t.unansweredToolCount()))
			return events
		case <-t.mutationWake:
			generation := t.toolGeneration.Load()
			t.applyRuntimeMutations()
			if t.toolGeneration.Load() != generation {
				// The change reset the conversation: these results answer calls
				// that no longer exist.
				events = withoutToolResults(events)
				seen = min(seen, len(events))
			}
		case <-t.sub.Wake:
		case <-t.toolCompleted:
		case <-t.quit:
			return events
		}
		events = append(events, t.drainTurnEvents()...)
	}
}

// closeToolBatch takes the last results and answers every call still running,
// as one step. A finishing call removes itself and publishes its result under
// toolLifecycleMu, so holding it here leaves no moment in which a call is
// neither running, answered, nor in events.
func (t *Thinker) closeToolBatch(events []drainedEvent) []drainedEvent {
	t.toolLifecycleMu.Lock()
	defer t.toolLifecycleMu.Unlock()
	events = append(events, t.drainTurnEvents()...)
	placeholders := t.placeholdersForPendingLocked()
	for i := range placeholders {
		events = append(events, drainedEvent{ToolResult: &placeholders[i]})
	}
	if len(placeholders) > 0 {
		logMsg("RUN", fmt.Sprintf("[%s] injected %d in-progress placeholders for tools still running", t.threadID, len(placeholders)))
	}
	return events
}

// drainTurnEvents takes the bus events and the results of calls that finished
// without waking the thread.
func (t *Thinker) drainTurnEvents() []drainedEvent {
	events := t.drainEvents()
	silent := t.drainSilentToolResults()
	for i := range silent {
		events = append(events, drainedEvent{ToolResult: &silent[i]})
	}
	return events
}

func withoutToolResults(events []drainedEvent) []drainedEvent {
	var kept []drainedEvent
	for _, event := range events {
		if event.ToolResult == nil {
			kept = append(kept, event)
		}
	}
	return kept
}

// unansweredToolCount is the number of running calls that have no result in
// the conversation yet. A call answered with a placeholder belongs to an
// earlier turn; later turns do not wait for it.
func (t *Thinker) unansweredToolCount() int {
	n := 0
	t.pendingTools.Range(func(id, _ any) bool {
		if _, answered := t.placeholdersSent.Load(id); !answered {
			n++
		}
		return true
	})
	return n
}

func isUrgentPendingToolInterruption(ev Event) bool {
	if strings.TrimSpace(ev.Text) == "" || ev.Notice || ev.ToolResult != nil {
		return false
	}
	// Empty From is retained for API/backwards-compatible events and tests.
	// Named integration/app sources are advisory unless they explicitly use
	// one of the operator-facing sources below.
	switch strings.ToLower(strings.TrimSpace(ev.From)) {
	case "", "api", "user", "operator", "tui", "console", "conversation":
		return true
	default:
		return false
	}
}

// placeholdersForPendingLocked answers every running call that has no result
// yet with an "in progress" result. This keeps each tool_use paired with a
// tool_result, as providers require, and tells the model not to repeat the
// call. The real result later arrives as a [late-result] message, because the
// call already has its one result. toolLifecycleMu must be held.
func (t *Thinker) placeholdersForPendingLocked() []ToolResult {
	var results []ToolResult
	t.pendingTools.Range(func(k, v any) bool {
		id, ok := k.(string)
		if !ok || id == "" {
			return true
		}
		if _, existed := t.placeholdersSent.Load(id); existed {
			return true
		}
		toolName, _ := v.(string)
		results = append(results, ToolResult{
			CallID:   id,
			ToolName: toolName,
			Content:  "⏳ In progress — this tool is still running from an earlier iteration. A [late-result] message will be delivered as soon as it completes. DO NOT call this tool again with the same arguments.",
		})
		t.placeholdersSent.Store(id, placeholderInfo{
			iteration:    t.iteration,
			toolName:     toolName,
			dispatchedAt: time.Now(),
		})
		return true
	})
	return results
}
