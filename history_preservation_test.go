package core

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

func appendFacts(t *testing.T, s *Session, from, to, padding int) {
	t.Helper()
	for i := from; i < to; i++ {
		if err := s.AppendMessage(Message{Role: "user", Content: fmt.Sprintf("FACT-%03d %s", i, strings.Repeat("x", padding))}, i, TokenUsage{}); err != nil {
			t.Fatal(err)
		}
	}
}

func journalText(t *testing.T, s *Session) string {
	t.Helper()
	raw, err := os.ReadFile(s.path)
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

// Every entry a compaction removes must have been given to the summarizer.
func TestCompactionRemovesOnlyWhatItSummarized(t *testing.T) {
	s := NewSession(t.TempDir(), "main")
	appendFacts(t, s, 0, 501, 1000)
	seen, passes := "", 0
	for s.Count() > compactKeepRecent+1 && passes < 20 {
		passes++
		s.compact(compactKeepRecent, true, func(text string) string {
			if len(text) > maxCompactionInputBytes {
				t.Fatalf("summarizer input is %d bytes", len(text))
			}
			if passes > 1 && !strings.Contains(text, fmt.Sprintf("SUMMARY-%d", passes-1)) {
				t.Fatalf("pass %d does not build on the previous summary", passes)
			}
			seen += text
			return fmt.Sprintf("SUMMARY-%d", passes)
		})
		journal := journalText(t, s)
		for i := 0; i < 501; i++ {
			if fact := fmt.Sprintf("FACT-%03d", i); !strings.Contains(seen, fact) && !strings.Contains(journal, fact) {
				t.Fatalf("pass %d removed %s without summarizing it", passes, fact)
			}
		}
	}
	if passes < 2 || s.Count() != compactKeepRecent+1 {
		t.Fatalf("passes=%d count=%d", passes, s.Count())
	}
}

func TestCompactionKeepsACallWithItsResult(t *testing.T) {
	entries := []SessionEntry{{Role: "user", Content: "a"}, {Role: "assistant", ToolCalls: []NativeToolCall{{ID: "c", Name: "act"}}}, {Role: "user", ToolResults: []ToolResult{{CallID: "c", Content: "r"}}}, {Role: "assistant", Content: "b"}}
	if _, _, covered := buildCompactionInput(entries, 2); covered != 1 {
		t.Fatalf("covered=%d splits the call from its result", covered)
	}
	if _, _, covered := buildCompactionInput(entries, 1); covered != 3 {
		t.Fatalf("covered=%d, want 3", covered)
	}
}

func compactedThinker(t *testing.T, provider LLMProvider) (*Thinker, *Config) {
	t.Helper()
	t.Chdir(t.TempDir())
	s := NewSession(".", "main")
	appendFacts(t, s, 0, 501, 0)
	s.Compact(func(string) string { return "CLIENT-42 SIGNED ON MONDAY" })
	cfg := &Config{path: "config.json", Directive: "old"}
	th := NewThinker("", provider, cfg)
	t.Cleanup(func() { th.blobs.Close() })
	return th, cfg
}

func TestPromptRebuildKeepsThePreviousContext(t *testing.T) {
	th, cfg := compactedThinker(t, &scriptedProvider{})
	check := func(step string, want bool) {
		t.Helper()
		if got := strings.Count(th.messages[0].Content, "CLIENT-42"); (got == 1) != want || got > 1 {
			t.Fatalf("%s: summary appears %d times", step, got)
		}
	}
	check("after restart", true)
	epoch := th.promptCacheEpoch
	th.ReloadDirectiveQuiet()
	check("reload without a change", true)
	if th.promptCacheEpoch != epoch {
		t.Fatal("a reload without a change reset the prompt cache")
	}
	if err := cfg.SetDirective("new"); err != nil {
		t.Fatal(err)
	}
	th.ReloadDirectiveQuiet()
	check("after a directive edit", true)
	if !strings.Contains(th.messages[0].Content, "new") {
		t.Fatal("the new directive is missing")
	}
	if _, err := resetThinkerContextNow(th); err != nil {
		t.Fatal(err)
	}
	check("after a history reset", false)
	th.ReloadDirectiveQuiet()
	check("rebuild after the reset", false)
}

func TestShorteningTheLiveContextKeepsOlderHistory(t *testing.T) {
	restart := func(t *testing.T) (string, string) {
		messages, summaries := NewSession(".", "main").LoadTail(50)
		return messagesText(messages), strings.Join(summaries, "\n")
	}
	t.Run("overflow recovery", func(t *testing.T) {
		th, _ := compactedThinker(t, &scriptedProvider{})
		live := liveMessageCount(th.messages)
		if live != defaultLoadTail {
			t.Fatalf("live=%d", live)
		}
		short := append([]Message{th.messages[0], {Role: "user", Content: "[COMPACTED CONTEXT]\nLIVE SUMMARY"}}, th.messages[len(th.messages)-5:]...)
		if _, err := th.session.checkpointRecoveredContext(short, live); err != nil {
			t.Fatal(err)
		}
		messages, summaries := restart(t)
		if !strings.Contains(summaries, "CLIENT-42") || !strings.Contains(messages, "LIVE SUMMARY") || strings.Contains(messages, "FACT-450 ") {
			t.Fatalf("after restart summaries=%q messages=%q", summaries, messages)
		}
		// FACT-401..450 were in the journal but outside the live window.
		for i := 401; i <= 450; i++ {
			if !strings.Contains(journalText(t, th.session), fmt.Sprintf("FACT-%03d ", i)) {
				t.Fatalf("FACT-%03d was removed without a summary", i)
			}
		}
	})
	t.Run("context pressure", func(t *testing.T) {
		p := &scriptedProvider{fn: func(int, []Message) (ChatResponse, error) { return ChatResponse{Text: "NEW SUMMARY"}, nil }}
		th, _ := compactedThinker(t, p)
		if !th.compactForContextPressure("empty_response", TokenUsage{}, 2) {
			t.Fatal("nothing was compacted")
		}
		messages, summaries := restart(t)
		if !strings.Contains(summaries, "CLIENT-42") || !strings.Contains(summaries, "NEW SUMMARY") {
			t.Fatalf("summaries after restart: %q", summaries)
		}
		if strings.Contains(messages, "FACT-480 ") || !strings.Contains(messages, "FACT-481 ") {
			t.Fatalf("messages after restart: %q", messages)
		}
		if journal := journalText(t, th.session); !strings.Contains(journal, "FACT-450 ") || strings.Contains(journal, "FACT-451 ") {
			t.Fatal("the summary did not replace exactly the messages it covers")
		}
	})
	t.Run("failed summary", func(t *testing.T) {
		p := &scriptedProvider{fn: func(int, []Message) (ChatResponse, error) { return ChatResponse{}, errors.New("down") }}
		th, _ := compactedThinker(t, p)
		before := journalText(t, th.session)
		th.compactForContextPressure("empty_response", TokenUsage{}, 2)
		if journalText(t, th.session) != before {
			t.Fatal("the journal changed although no summary was written")
		}
	})
}

func TestFailedBackgroundCompactionBacksOff(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		p := &scriptedProvider{fn: func(int, []Message) (ChatResponse, error) { return ChatResponse{}, nil }}
		th := NewThinker("", p, &Config{path: "config.json", Directive: "x"})
		defer th.blobs.Close()
		appendFacts(t, th.session, 0, 501, 0)
		for range 120 {
			th.startBackgroundCompaction()
			time.Sleep(time.Minute)
			synctest.Wait()
		}
		if n := len(p.times()); n < 2 || n > 8 {
			t.Fatalf("%d attempts in two hours", n)
		}
		if th.session.Count() != 501 {
			t.Fatal("history was removed without a summary")
		}
		p.fn = func(int, []Message) (ChatResponse, error) { return ChatResponse{Text: "SUMMARY"}, nil }
		time.Sleep(compactionRetryMax)
		th.startBackgroundCompaction()
		synctest.Wait()
		if th.session.Count() != compactKeepRecent+1 || !th.compactionBackoff.ready(time.Now()) {
			t.Fatalf("after the model recovered: count=%d", th.session.Count())
		}
	})
}

func TestSessionRepairsATornLastLine(t *testing.T) {
	complete := `{"seq":2,"ts":"2026-01-01T00:00:00Z","role":"user","content":"two"}`
	for name, tail := range map[string]string{"partial": complete[:30], "only the newline missing": complete, "long partial": `{"content":"` + strings.Repeat("y", 200<<10)} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			s := NewSession(dir, "main")
			if err := s.AppendMessage(Message{Role: "user", Content: "one"}, 1, TokenUsage{}); err != nil {
				t.Fatal(err)
			}
			f, err := os.OpenFile(s.path, os.O_APPEND|os.O_WRONLY, 0600)
			if err != nil {
				t.Fatal(err)
			}
			f.WriteString(tail)
			f.Close()
			s = NewSession(dir, "main")
			if err := s.AppendMessage(Message{Role: "user", Content: "after restart"}, 2, TokenUsage{}); err != nil {
				t.Fatal(err)
			}
			want := []string{"one", "after restart"}
			if tail == complete {
				want = []string{"one", "two", "after restart"}
			}
			messages, _ := NewSession(dir, "main").LoadTail(50)
			var got []string
			for _, m := range messages {
				got = append(got, m.Content)
			}
			if strings.Join(got, "|") != strings.Join(want, "|") {
				t.Fatalf("got %q, want %q", got, want)
			}
		})
	}
}
