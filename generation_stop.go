package core

import (
	"encoding/json"
	"errors"
	"net/http"
)

var errGenerationStopped = errors.New("generation stopped by caller")

// A thread can process several inputs in a turn. Never interrupt a batch,
// a tool, a different execution or a follow-up that has already started.
func (t *Thinker) stopGeneration(id string) bool {
	t.mutationMu.Lock()
	defer t.mutationMu.Unlock()
	if id == "" || t.stopExecution != id || t.stopInference == nil {
		return false
	}
	stopped := t.stopInference()
	t.stopInference = nil
	return stopped
}

func (a *APIServer) stopGeneration(w http.ResponseWriter, r *http.Request) {
	var in struct {
		Thread    string `json:"thread_id"`
		Execution string `json:"execution_id"`
	}
	if r.Method != "POST" || json.NewDecoder(http.MaxBytesReader(w, r.Body, 4096)).Decode(&in) != nil || in.Thread == "" || in.Execution == "" {
		http.Error(w, "expected thread_id and execution_id", 400)
		return
	}
	t := findThinkerByID(a.thinker, in.Thread)
	if t == nil || !t.stopGeneration(in.Execution) {
		http.Error(w, "no matching isolated inference", 409)
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// End the transcript at an assistant boundary, including on restart. Keep
// previous tool receipts and scheduled wakes. The next input may already be queued.
func (t *Thinker) finishStoppedGeneration() bool {
	msg := Message{Role: "assistant", Content: "[The user stopped the previous response. That request is closed. Handle new messages independently and reply to each new request using its own ID.]"}
	if t.session != nil {
		if err := t.session.AppendMessage(msg, t.iteration, TokenUsage{}); err != nil {
			t.recordPersistenceFailure(err)
			return false
		}
	}
	t.messages = append(t.messages, msg)
	t.settleEventExecutions("generation_stopped")
	t.activeWork = false
	t.kickNextTurn = false
	t.publishRuntimeStatus()
	if t.nextWakeAt.IsZero() {
		if _, err := applyPaceArgs(t, map[string]string{"clear_wake": "true"}); err != nil {
			t.recordPersistenceFailure(err)
			return false
		}
	}
	return t.waitForRestoredWake()
}
