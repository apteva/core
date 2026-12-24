package core

import (
	"strings"
	"time"
)

// waitForPendingTools and injectPlaceholdersForPending split gatherTurnInput
// into its two halves, so tests can look at the state in between.
func (t *Thinker) waitForPendingTools(results *[]ToolResult, texts *[]string, parts *[]ContentPart, limit time.Duration, extra ...*[]string) {
	events := t.drainTurnEvents()
	if t.unansweredToolCount() > 0 {
		events = t.waitForToolResults(events, limit)
	}
	t.toolLifecycleMu.Lock()
	events = append(events, t.drainTurnEvents()...)
	t.toolLifecycleMu.Unlock()
	for _, event := range events {
		if event.ToolResult != nil {
			*results = append(*results, *event.ToolResult)
		}
		if event.Text != "" {
			*texts = append(*texts, event.Text)
		}
		*parts = append(*parts, event.Parts...)
		if len(extra) > 0 && event.ID != "" {
			*extra[0] = append(*extra[0], event.ID)
		}
		if len(extra) > 1 {
			*extra[1] = append(*extra[1], event.ExecutionIDs...)
		}
		if text := event.instruction(); len(extra) > 2 && strings.TrimSpace(text) != "" {
			*extra[2] = append(*extra[2], text)
		}
	}
}

func (t *Thinker) injectPlaceholdersForPending(results *[]ToolResult) {
	t.toolLifecycleMu.Lock()
	defer t.toolLifecycleMu.Unlock()
	*results = append(*results, t.placeholdersForPendingLocked()...)
}
