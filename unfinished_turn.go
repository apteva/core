package core

import (
	"context"
	"crypto/sha256"
	"encoding/json"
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
		if result.IsError || (!result.Silent && t.toolTurnDisposition(t.resultToolName(result)) == ToolTurnContinue) {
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

// An opt-in MCP can confirm a commit lost between execution and the
// local journal write. This is a read-only probe, never another tools/call.
const receiptMethod = "io.apteva/toolReceipt"

type receiptKey struct{}

func toolReceiptID(thread, id, name string, args map[string]string) string {
	raw, _ := json.Marshal([]any{thread, id, name, operationArgs(args)})
	return fmt.Sprintf("%x", sha256.Sum256(raw))
}

func mcpReceiptLookup(conn MCPConn, url string, tool mcpToolDef) func(context.Context, string, string) bool {
	srv, ok := conn.(*MCPHTTPServer)
	if !ok || !isAptevaAppMCPURL(url) || tool.Meta[receiptMethod] != true {
		return nil
	}
	return func(ctx context.Context, thread, id string) bool {
		raw, _, err := srv.callWithHeadersContext(ctx, receiptMethod, map[string]string{"name": tool.Name, "thread": thread, "receipt": id})
		var reply struct {
			Confirmed bool `json:"confirmed"`
		}
		return err == nil && json.Unmarshal(raw, &reply) == nil && reply.Confirmed
	}
}

const confirmedToolResult = "The tool server confirmed that this operation completed successfully. Do not repeat it."

// answerInterruptedCalls gives a result to the calls of the last response that
// were running when the process stopped. Without one they would be removed as
// unpaired, and the model could repeat an action with no sign that it had
// already started it.
func (s *Session) answerInterruptedCalls(registry *ToolRegistry) error {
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
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	var results []ToolResult
	for _, call := range entries[last].ToolCalls {
		if call.ID != "" && !answered[call.ID] {
			if registry != nil {
				if def := registry.Get(call.Name); def != nil && def.lookupReceipt != nil && def.lookupReceipt(ctx, s.threadID, toolReceiptID(s.threadID, call.ID, call.Name, call.Args)) {
					results = append(results, ToolResult{CallID: call.ID, ToolName: call.Name, Content: confirmedToolResult, Silent: def.WakeOnResult == WakeOnResultOnError})
					continue
				}
			}
			if err := s.flagUncertain(call.Name, call.Args, call.ID); err != nil {
				return err
			}
			results = append(results, ToolResult{CallID: call.ID, ToolName: call.Name, Content: interruptedToolResult, IsError: true})
		}
	}
	if len(results) == 0 {
		return nil
	}
	logMsg("SESSION", fmt.Sprintf("[%s] reconciled %d pending tool calls after restart", s.threadID, len(results)))
	return s.Append(SessionEntry{Timestamp: time.Now(), Role: "user", ToolResults: results, Iteration: entries[last].Iteration})
}
