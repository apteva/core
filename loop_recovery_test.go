package core

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"
)

// scriptedProvider answers each model call with fn and records when it came.
type scriptedProvider struct {
	pacingTestProvider
	mu sync.Mutex
	fn func(n int, messages []Message) (ChatResponse, error)
	at []time.Time
}

func (p *scriptedProvider) Chat(_ context.Context, m []Message, _ string, _ []NativeTool, _ func(string), _ func(string), _ func(string, string, string)) (ChatResponse, error) {
	p.mu.Lock()
	p.at = append(p.at, time.Now())
	n := len(p.at)
	p.mu.Unlock()
	return p.fn(n, m)
}
func (p *scriptedProvider) WithBuiltins([]string) LLMProvider { return p }
func (p *scriptedProvider) times() []time.Time {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]time.Time(nil), p.at...)
}

func runForTest(th *Thinker) (stop func()) {
	done := make(chan struct{})
	go func() { defer close(done); th.Run() }()
	return func() { th.Stop(); <-done }
}

func paceCall(id, sleep string) ChatResponse {
	return ChatResponse{ToolCalls: []NativeToolCall{{ID: id, Name: "pace", Args: map[string]string{"sleep": sleep}}}}
}

func registerSleepTool(th *Thinker, name string, d time.Duration) {
	th.registry.Register(&ToolDef{Name: name, HandlerContext: func(ctx context.Context, _ map[string]string) ToolResponse {
		select {
		case <-time.After(d):
			return ToolResponse{Text: name + " done"}
		case <-ctx.Done():
			return ToolResponse{Text: ctx.Err().Error(), IsError: true}
		}
	}})
}

// An outage longer than the retries inside one turn must not end the thread's
// timer: it tries again by itself and answers what was waiting.
func TestThreadRecoversByItselfAfterProviderOutage(t *testing.T) {
	t.Setenv("APTEVA_TURN_DIR", t.TempDir())
	t.Setenv("APTEVA_TURN_LIMIT", "1")
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		start := time.Now()
		p := &scriptedProvider{}
		answered := time.Time{}
		p.fn = func(n int, m []Message) (ChatResponse, error) {
			if n == 1 {
				return paceCall("p1", "12h"), nil
			}
			if time.Since(start) < 90*time.Minute {
				return ChatResponse{}, errors.New("503 service unavailable")
			}
			if answered.IsZero() && strings.Contains(messagesText(m), "refund order 42") {
				answered = time.Now()
			}
			return paceCall(fmt.Sprintf("p%d", n), "12h"), nil
		}
		th := NewThinker("", p, &Config{path: "config.json", Directive: "x"})
		defer th.blobs.Close()
		defer runForTest(th)()
		time.Sleep(time.Minute)
		th.InjectConsole("refund order 42")
		time.Sleep(20 * time.Minute)
		synctest.Wait()
		if wake := th.status().nextActivityAt(); !wake.After(time.Now()) || wake.After(time.Now().Add(inferenceRetryMax)) {
			t.Fatalf("status shows the next activity at %s, now %s", wake, time.Now())
		}
		// Probe the same limit as a peer, without reading the live thinker's state.
		ctx, cancel := context.WithTimeout(t.Context(), time.Second)
		peer, err := acquireProjectTurn(ctx, nil)
		cancel()
		if err != nil {
			t.Fatalf("provider retry wait retained a project slot: %v", err)
		}
		peer.release()
		time.Sleep(100 * time.Minute)
		synctest.Wait()
		if answered.IsZero() || answered.Sub(start) > 90*time.Minute+inferenceRetryMax {
			t.Fatalf("the waiting message was answered at +%s", answered.Sub(start))
		}
		turns, last := 0, time.Time{}
		for _, at := range p.times() {
			if at.Sub(last) >= 45*time.Second { // retries inside a turn are closer
				turns++
			}
			last = at
		}
		if turns > 12 {
			t.Fatalf("%d turns in two hours: the retries do not back off", turns)
		}
		if got := th.status(); !got.RetryAt.IsZero() || got.NextWakeAt.Before(time.Now()) {
			t.Fatalf("after recovery retry=%s next=%s", got.RetryAt, got.NextWakeAt)
		}
	})
}

func TestInferenceRetryDelayGrowsToItsLimit(t *testing.T) {
	want := []time.Duration{time.Minute, 2 * time.Minute, 4 * time.Minute, 8 * time.Minute, 16 * time.Minute, 30 * time.Minute, 30 * time.Minute}
	for i, delay := range want {
		if got := inferenceRetryDelay(nil, i+1); got != delay {
			t.Fatalf("delay after %d failures = %s, want %s", i+1, got, delay)
		}
	}
}

func TestRestartResumesAnUnansweredMessage(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		cfg := &Config{path: "config.json", Directive: "x"}
		block := make(chan struct{})
		p := &scriptedProvider{fn: func(n int, _ []Message) (ChatResponse, error) {
			if n == 1 {
				return paceCall("p1", "12h"), nil
			}
			<-block
			return ChatResponse{}, context.Canceled
		}}
		th := NewThinker("", p, cfg)
		stop := runForTest(th)
		time.Sleep(time.Minute)
		th.InjectConsole("please refund order 42")
		time.Sleep(time.Second)
		synctest.Wait()
		go close(block)
		stop()
		th.blobs.Close()

		restart := time.Now()
		seen := ""
		next := &scriptedProvider{fn: func(n int, m []Message) (ChatResponse, error) {
			if n == 1 {
				seen = messagesText(m)
			}
			return ChatResponse{Text: "done"}, nil
		}}
		th = NewThinker("", next, cfg)
		stop = runForTest(th)
		time.Sleep(time.Minute)
		synctest.Wait()
		calls := next.times()
		if len(calls) != 1 || calls[0].Sub(restart) > time.Second || !strings.Contains(seen, "refund order 42") {
			t.Fatalf("calls after restart: %v (restart %s), sees the message: %v", calls, restart, strings.Contains(seen, "refund order 42"))
		}
		stop()
		th.blobs.Close()

		// The turn is finished now: another restart keeps the agent's timer.
		idle := &scriptedProvider{fn: func(int, []Message) (ChatResponse, error) { return ChatResponse{Text: "again"}, nil }}
		th = NewThinker("", idle, cfg)
		defer th.blobs.Close()
		defer runForTest(th)()
		time.Sleep(time.Minute)
		synctest.Wait()
		if n := len(idle.times()); n != 0 {
			t.Fatalf("a finished thread made %d model calls on restart", n)
		}
	})
}

// A thread that chose its wait with pace ends on a tool result, not on text.
func TestRestartKeepsTheWaitChosenWithPace(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		cfg := &Config{path: "config.json", Directive: "x"}
		run := func(d time.Duration) int {
			p := &scriptedProvider{fn: func(n int, _ []Message) (ChatResponse, error) {
				return paceCall(fmt.Sprintf("p%d-%d", d, n), "12h"), nil
			}}
			th := NewThinker("", p, cfg)
			defer th.blobs.Close()
			defer runForTest(th)()
			time.Sleep(d)
			synctest.Wait()
			return len(p.times())
		}
		if n := run(time.Minute); n != 1 {
			t.Fatalf("first run made %d calls", n)
		}
		if n := run(2 * time.Minute); n != 0 {
			t.Fatalf("restart made %d calls before the 12 hour wait ended", n)
		}
	})
}

func TestRestartReportsAnInterruptedToolCall(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		cfg := &Config{path: "config.json", Directive: "x"}
		p := &scriptedProvider{fn: func(int, []Message) (ChatResponse, error) {
			return ChatResponse{ToolCalls: []NativeToolCall{{ID: "mail-1", Name: "send_mail", Args: map[string]string{"to": "client"}}}}, nil
		}}
		th := NewThinker("", p, cfg)
		registerSleepTool(th, "send_mail", time.Minute)
		stop := runForTest(th)
		time.Sleep(10 * time.Second)
		synctest.Wait()
		stop()
		th.blobs.Close()

		var first []Message
		next := &scriptedProvider{fn: func(n int, m []Message) (ChatResponse, error) {
			if n == 1 {
				first = cloneMessages(m)
			}
			return ChatResponse{Text: "checked"}, nil
		}}
		th = NewThinker("", next, cfg)
		defer th.blobs.Close()
		defer runForTest(th)()
		time.Sleep(10 * time.Second)
		synctest.Wait()
		called, told := false, false
		for _, m := range first {
			for _, call := range m.ToolCalls {
				called = called || call.ID == "mail-1"
			}
			for _, result := range m.ToolResults {
				told = told || result.CallID == "mail-1" && result.IsError && strings.Contains(result.Content, "may or may not have taken effect")
			}
		}
		if !called || !told {
			t.Fatalf("after the restart the model sees the call: %v, its interruption: %v", called, told)
		}
	})
}

func TestOperatorMessageDuringASlowToolIsAnsweredAtOnce(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		start := time.Now()
		p := &scriptedProvider{}
		late := time.Time{}
		p.fn = func(n int, m []Message) (ChatResponse, error) {
			if n == 1 {
				return ChatResponse{ToolCalls: []NativeToolCall{{ID: "q", Name: "quick", Args: map[string]string{}}, {ID: "s", Name: "slow", Args: map[string]string{}}}}, nil
			}
			if late.IsZero() && strings.Contains(messagesText(m), "slow done") {
				late = time.Now()
			}
			return ChatResponse{Text: "ok"}, nil
		}
		th := NewThinker("", p, &Config{path: "config.json", Directive: "x"})
		defer th.blobs.Close()
		registerSleepTool(th, "quick", time.Second)
		registerSleepTool(th, "slow", 150*time.Second)
		defer runForTest(th)()
		time.Sleep(10 * time.Second)
		th.InjectConsole("stop, do this first")
		time.Sleep(20 * time.Second)
		synctest.Wait()
		if calls := p.times(); len(calls) != 2 || calls[1].Sub(start) > 10*time.Second+operatorInterruptGrace {
			t.Fatalf("model calls at %v, started %s", calls, start)
		}
		time.Sleep(150 * time.Second)
		synctest.Wait()
		if late.IsZero() || late.Sub(start) > 151*time.Second {
			t.Fatalf("the late result was read at +%s", late.Sub(start))
		}
	})
}

// A message that arrives while quick calls run waits for them, so one request
// carries both.
func TestOperatorMessageWaitsForCallsAboutToFinish(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		th := retryTestThinker(nil)
		defer synctest.Wait()
		defer th.Stop()
		th.registry = NewToolRegistry("")
		registerSleepTool(th, "quick", operatorInterruptGrace/2)
		queueTool(th, toolCall{Name: "quick", NativeID: "q", Args: map[string]string{}})
		th.InjectConsole("hello")
		var results []ToolResult
		for _, event := range th.gatherTurnInput(time.Minute) {
			if event.ToolResult != nil {
				results = append(results, *event.ToolResult)
			}
		}
		if len(results) != 1 || results[0].Content != "quick done" {
			t.Fatalf("results=%+v", results)
		}
	})
}

func TestRuntimeChangeDoesNotEndTheWaitForTools(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		start := time.Now()
		p := &scriptedProvider{}
		placeholder := false
		p.fn = func(n int, m []Message) (ChatResponse, error) {
			if n == 1 {
				return ChatResponse{ToolCalls: []NativeToolCall{{ID: "q", Name: "quick", Args: map[string]string{}}, {ID: "s", Name: "slow", Args: map[string]string{}}}}, nil
			}
			for _, message := range m {
				for _, result := range message.ToolResults {
					placeholder = placeholder || strings.Contains(result.Content, "In progress")
				}
			}
			return ChatResponse{Text: "ok"}, nil
		}
		th := NewThinker("", p, &Config{path: "config.json", Directive: "x"})
		defer th.blobs.Close()
		registerSleepTool(th, "quick", time.Second)
		registerSleepTool(th, "slow", 170*time.Second)
		defer runForTest(th)()
		time.Sleep(10 * time.Second)
		synctest.Wait()
		asked := time.Now()
		if err := th.createRuntimeChild(func() error { return nil }); err != nil {
			t.Fatal(err)
		}
		if waited := time.Since(asked); waited > time.Second {
			t.Fatalf("creating a child waited %s", waited)
		}
		time.Sleep(200 * time.Second)
		synctest.Wait()
		calls := p.times()
		if len(calls) != 2 || calls[1].Sub(start) < 170*time.Second || placeholder {
			t.Fatalf("model calls at %v (start %s), placeholder sent: %v", calls, start, placeholder)
		}
	})
}

// Resetting the context while tools run removes the calls; their results must
// not return to the empty conversation.
func TestContextResetWhileToolsRunLeavesNoResults(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		p := &scriptedProvider{}
		p.fn = func(n int, _ []Message) (ChatResponse, error) {
			if n == 1 {
				return ChatResponse{ToolCalls: []NativeToolCall{{ID: "q", Name: "quick", Args: map[string]string{}}, {ID: "s", Name: "slow", Args: map[string]string{}}}}, nil
			}
			return ChatResponse{Text: "fresh"}, nil
		}
		th := NewThinker("", p, &Config{path: "config.json", Directive: "x"})
		defer th.blobs.Close()
		registerSleepTool(th, "quick", time.Second)
		registerSleepTool(th, "slow", time.Minute)
		defer runForTest(th)()
		time.Sleep(10 * time.Second)
		synctest.Wait()
		if err := th.mutateRuntime(func() error { _, err := resetThinkerContextNow(th); return err }); err != nil {
			t.Fatal(err)
		}
		time.Sleep(2 * time.Minute)
		synctest.Wait()
		saved, _ := NewSession(".", "main").LoadTail(50)
		raw, _ := os.ReadFile(th.session.path)
		if strings.Contains(string(raw), "quick done") || strings.Contains(messagesText(saved), "[tool:") {
			t.Fatalf("results of the removed calls came back: %s", raw)
		}
	})
}

// Two calls finishing together used to slip between the drain and the pending
// count, and disappeared from history.
func TestParallelToolResultsAreNeverLost(t *testing.T) {
	th := retryTestThinker(nil)
	th.registry = NewToolRegistry("")
	th.registry.Register(&ToolDef{Name: "act", HandlerContext: func(context.Context, map[string]string) ToolResponse { return ToolResponse{Text: "done"} }})
	end := time.Now().Add(2 * time.Second)
	for round := 0; time.Now().Before(end); round++ {
		want := map[string]bool{}
		for _, prefix := range []string{"a", "b", "c"} {
			id := fmt.Sprintf("%s%d", prefix, round)
			want[id] = true
			queueTool(th, toolCall{Name: "act", NativeID: id, Args: map[string]string{}})
		}
		for _, event := range th.gatherTurnInput(time.Minute) {
			if event.ToolResult != nil {
				delete(want, event.ToolResult.CallID)
			}
		}
		if len(want) > 0 {
			t.Fatalf("round %d went on without the results of %v", round, want)
		}
	}
}

// The same holds when the wait is cut short while calls are finishing.
func TestInterruptedBatchAnswersEveryCall(t *testing.T) {
	th := retryTestThinker(nil)
	th.registry = NewToolRegistry("")
	th.registry.Register(&ToolDef{Name: "act", HandlerContext: func(context.Context, map[string]string) ToolResponse { return ToolResponse{Text: "done"} }})
	end := time.Now().Add(2 * time.Second)
	for round := 0; time.Now().Before(end); round++ {
		answered := map[string]int{}
		ids := []string{fmt.Sprintf("a%d", round), fmt.Sprintf("b%d", round)}
		for _, id := range ids {
			queueTool(th, toolCall{Name: "act", NativeID: id, Args: map[string]string{}})
		}
		for _, event := range th.gatherTurnInput(time.Microsecond) {
			if event.ToolResult != nil {
				answered[event.ToolResult.CallID]++
			}
		}
		for _, id := range ids {
			if answered[id] != 1 {
				t.Fatalf("round %d: call %s has %d results", round, id, answered[id])
			}
		}
		for th.pendingToolCount() > 0 {
			time.Sleep(time.Microsecond)
		}
		th.drainEvents()
	}
}

func TestPauseCoversNestedThreadsAndEndsTogether(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		p := &scriptedProvider{fn: func(int, []Message) (ChatResponse, error) { return ChatResponse{Text: "ok"}, nil }}
		th := NewThinker("", p, &Config{path: "config.json", Directive: "x"})
		defer th.blobs.Close()
		defer th.Shutdown(context.Background())
		th.startRunLoop(th.Run)
		time.Sleep(time.Second)
		if err := th.threads.SpawnWithOpts("lead", "lead", nil, SpawnOpts{}); err != nil {
			t.Fatal(err)
		}
		_, lead := th.threads.findManagedThread("lead")
		time.Sleep(time.Second)
		if err := lead.Children.SpawnWithOpts("worker", "worker", nil, SpawnOpts{}); err != nil {
			t.Fatal(err)
		}
		_, worker := lead.Children.findManagedThread("worker")
		time.Sleep(time.Second)
		paused := func() [3]bool {
			synctest.Wait()
			return [3]bool{th.status().Paused, lead.Thinker.status().Paused, worker.Thinker.status().Paused}
		}
		th.TogglePause()
		if got := paused(); got != [3]bool{true, true, true} {
			t.Fatalf("paused main, lead, worker = %v", got)
		}
		before := len(p.times())
		time.Sleep(3 * time.Hour)
		if got := paused(); got != [3]bool{true, true, true} || len(p.times()) != before {
			t.Fatalf("while paused: %v, %d model calls", got, len(p.times())-before)
		}
		th.InjectConsole("hello")
		time.Sleep(time.Second)
		if got := paused(); got != [3]bool{} {
			t.Fatalf("after a message to main, paused = %v", got)
		}
	})
}

func TestPauseWhileToolsRunStopsBeforeTheNextModelCall(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		t.Chdir(t.TempDir())
		p := &scriptedProvider{}
		seen := false
		p.fn = func(n int, m []Message) (ChatResponse, error) {
			if n == 1 {
				return ChatResponse{ToolCalls: []NativeToolCall{{ID: "s", Name: "slow", Args: map[string]string{}}}}, nil
			}
			for _, message := range m {
				for _, result := range message.ToolResults {
					seen = seen || result.Content == "slow done"
				}
			}
			return ChatResponse{Text: "ok"}, nil
		}
		th := NewThinker("", p, &Config{path: "config.json", Directive: "x"})
		defer th.blobs.Close()
		registerSleepTool(th, "slow", time.Minute)
		defer runForTest(th)()
		time.Sleep(10 * time.Second)
		th.TogglePause()
		time.Sleep(time.Hour)
		synctest.Wait()
		if n := len(p.times()); n != 1 || !th.status().Paused {
			t.Fatalf("paused=%v, model calls=%d", th.status().Paused, n)
		}
		th.TogglePause()
		time.Sleep(time.Second)
		synctest.Wait()
		if len(p.times()) != 2 || !seen {
			t.Fatalf("after resume: %d calls, result seen: %v", len(p.times()), seen)
		}
	})
}

func TestAPIEventCursorSurvivesTheLogTrim(t *testing.T) {
	th := newTestThinkerFull()
	log := func(from, to int) {
		for i := from; i < to; i++ {
			th.logAPI(APIEvent{Type: "thought", Message: fmt.Sprint(i)})
		}
	}
	log(0, 990)
	_, cursor := th.APIEvents(0)
	log(990, 1100)
	events, next := th.APIEvents(cursor)
	if len(events) != 110 || events[0].Message != "990" || next != 1100 {
		t.Fatalf("events=%d first=%+v next=%d", len(events), events[0], next)
	}
}

func TestUnusableAnswersAreRetriedRarely(t *testing.T) {
	outage := errors.New("provider error 503")
	refused := fmt.Errorf("primary: %w", &responseBlockedError{Provider: "p", Reason: "refusal"})
	for _, c := range []struct {
		err      error
		failures int
		want     time.Duration
	}{
		{outage, 1, time.Minute}, {outage, 3, 4 * time.Minute}, {outage, 50, 30 * time.Minute},
		{refused, 1, 30 * time.Minute}, {refused, 2, time.Hour}, {refused, 50, 24 * time.Hour},
		{&outputTruncatedError{Provider: "p"}, 1, 30 * time.Minute},
	} {
		if got := inferenceRetryDelay(c.err, c.failures); got != c.want {
			t.Errorf("%v after %d failures: %s, want %s", c.err, c.failures, got, c.want)
		}
	}
}
