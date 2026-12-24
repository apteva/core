package core

import "fmt"

// wakePausedByEvent runs when something arrives for a paused thread. A message
// ends the pause. The result of a tool that was already running does not: it
// is kept for the turn that follows the pause.
func (t *Thinker) wakePausedByEvent() {
	message := false
	events := t.sub.DrainTargeted()
	for _, ev := range events {
		if ev.Type == EventInbox && ev.ToolGeneration == nil && ev.ToolResult == nil {
			message = true
		}
	}
	t.heldEvents = append(t.heldEvents, events...)
	if !message {
		return
	}
	t.paused = false
	t.publishRuntimeStatus()
	logMsg("RUN", fmt.Sprintf("[%s] unpaused by inbox event", t.threadID))
	// A pause that also covered the workers ends for them too: a coordinator
	// running with silently frozen workers would wait for reports that cannot
	// come. Each worker applies the change on its own loop, and may be waiting
	// for this one, so do not wait for them here.
	if t.treePaused.Swap(false) && t.threads != nil {
		go t.threads.PauseAll(false)
	}
}
