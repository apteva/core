package core

import "strings"

// The summaries of a thread's older history are shown at the end of its system
// prompt. They are kept apart from the prompt text because the prompt is rebuilt
// whenever the directive, tools or providers change, and none of those changes
// may drop what the thread knows about its past.

// setPreviousContext records the summaries restored from the session.
func (t *Thinker) setPreviousContext(summaries []string) {
	t.previousContext = ""
	if len(summaries) == 0 {
		return
	}
	t.previousContext = "\n\n[PREVIOUS CONTEXT]\n" + strings.Join(summaries, "\n") + "\n"
}

// setSystemPrompt replaces the system message. Every rebuild goes through here.
func (t *Thinker) setSystemPrompt(prompt string) {
	system := Message{Role: "system", Content: prompt + t.previousContext}
	if len(t.messages) == 0 {
		t.messages = []Message{system}
		return
	}
	t.messages[0] = system
}

// clearPreviousContext forgets the summaries when the history is reset.
func (t *Thinker) clearPreviousContext() {
	if t.previousContext == "" {
		return
	}
	if len(t.messages) > 0 {
		t.messages[0].Content = strings.TrimSuffix(t.messages[0].Content, t.previousContext)
	}
	t.previousContext = ""
}
