package core

import (
	"fmt"
	"os"
	"time"
)

const interruptedToolResult = "error: this call was interrupted when the agent stopped, and its result is unknown. It may or may not have taken effect. Check before running it again."

// turnUnfinished reports whether the conversation ends with something the
// model has not answered: an input, or a tool result it did not choose to
// stop at. A turn that finished ends with the model's reply, or with the
// result of a call that ends turns, such as pace.
func (t *Thinker) turnUnfinished() bool {
	if len(t.messages) < 2 {
		return false
	}
	last := t.messages[len(t.messages)-1]
	if last.Role != "user" {
		return false
	}
	if len(last.ToolResults) == 0 {
		return true
	}
	for _, result := range last.ToolResults {
		if result.IsError || t.toolTurnDisposition(t.resultToolName(result)) == ToolTurnContinue {
			return true
		}
	}
	return false
}

// resultToolName finds the tool a result answers. Archived and older results
// may not name it themselves.
func (t *Thinker) resultToolName(result ToolResult) string {
	if result.ToolName != "" {
		return result.ToolName
	}
	for i := len(t.messages) - 1; i >= 0; i-- {
		for _, call := range t.messages[i].ToolCalls {
			if call.ID == result.CallID {
				return call.Name
			}
		}
	}
	return ""
}

func (t *Thinker) toolTurnDisposition(tool string) ToolTurnDisposition {
	if t.registry != nil {
		if def := t.registry.Get(tool); def != nil && def.TurnDisposition != "" {
			return def.TurnDisposition
		}
		return ToolTurnContinue
	}
	switch tool {
	case "pace":
		return ToolTurnYield
	case "done":
		return ToolTurnTerminate
	}
	return ToolTurnContinue
}

// answerInterruptedCalls gives a result to the calls of the last response that
// were running when the process stopped. Without one they would be removed as
// unpaired, and the model could repeat an action with no sign that it had
// already started it.
func (s *Session) answerInterruptedCalls() error {
	s.mu.Lock()
	entries, err := s.readEntriesLocked()
	s.mu.Unlock()
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	last := len(entries) - 1
	answered := map[string]bool{}
	for ; last >= 0 && entries[last].Role != "assistant"; last-- {
		for _, result := range entries[last].ToolResults {
			answered[result.CallID] = true
		}
	}
	if last < 0 {
		return nil
	}
	var results []ToolResult
	for _, call := range entries[last].ToolCalls {
		if call.ID != "" && !answered[call.ID] {
			if err := s.flagUncertain(call.Name, call.Args, call.ID); err != nil {
				return err
			}
			results = append(results, ToolResult{CallID: call.ID, ToolName: call.Name, Content: interruptedToolResult, IsError: true})
		}
	}
	if len(results) == 0 {
		return nil
	}
	logMsg("SESSION", fmt.Sprintf("[%s] %d tool calls were interrupted by the last stop", s.threadID, len(results)))
	return s.Append(SessionEntry{Timestamp: time.Now(), Role: "user", ToolResults: results, Iteration: entries[last].Iteration})
}
