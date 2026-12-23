package core

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"
)

// steadyProvider streams a chunk every interval and then answers.
type steadyProvider struct {
	scriptedRetryProvider
	chunks   int
	interval time.Duration
}

func (p *steadyProvider) Chat(ctx context.Context, _ []Message, _ string, _ []NativeTool, onChunk func(string), _ func(string), _ func(string, string, string)) (ChatResponse, error) {
	for i := 0; i < p.chunks; i++ {
		select {
		case <-time.After(p.interval):
			onChunk("x")
		case <-ctx.Done():
			return ChatResponse{}, ctx.Err()
		}
	}
	if p.chunks == 0 {
		<-ctx.Done()
		return ChatResponse{}, ctx.Err()
	}
	return ChatResponse{Text: "done"}, nil
}

func TestOutputWatchFollowsActivityNotTotalTime(t *testing.T) {
	watch := func(p LLMProvider, limit time.Duration) (ChatResponse, error) {
		return chatWithOutputWatch(context.Background(), p, nil, "m", nil, nil, nil, nil, limit)
	}
	// Ten times 50 ms is longer than the limit, but it never goes quiet.
	if resp, err := watch(&steadyProvider{chunks: 10, interval: 50 * time.Millisecond}, 400*time.Millisecond); err != nil || resp.Text != "done" {
		t.Fatalf("busy stream was ended: %+v %v", resp, err)
	}
	_, err := watch(&steadyProvider{}, 30*time.Millisecond)
	if !errors.Is(err, errProviderNoOutput) || errors.Is(err, context.Canceled) || permanentProviderError(err) {
		t.Fatalf("quiet stream: %v", err)
	}
}

func TestLLMCallBudget(t *testing.T) {
	if got := llmCallBudget(); got != time.Hour {
		t.Fatalf("default budget = %s", got)
	}
	if got := streamIdleTimeout(); got != 180*time.Second {
		t.Fatalf("default idle timeout = %s", got)
	}
	t.Setenv("APTEVA_LLM_CALL_BUDGET", "1")
	provider := &scriptedRetryProvider{name: "p", failures: 100, failureErr: errors.New("API error 500: upstream broke")}
	thinker := retryTestThinker(provider)
	thinker.telemetry = &Telemetry{notify: make(chan struct{}, 1), quit: make(chan struct{})}
	thinker.retryDelay = func(error, int) time.Duration { return time.Minute }
	started := time.Now()
	_, err := thinker.callLLMWithRetry(context.Background())
	if !errors.Is(err, context.DeadlineExceeded) || !strings.Contains(err.Error(), "upstream broke") {
		t.Fatalf("err=%v", err)
	}
	if elapsed := time.Since(started); elapsed > 20*time.Second {
		t.Fatalf("took %s", elapsed)
	}
	if got := traceEvents(t, thinker.telemetry, "llm.cancelled"); len(got) != 0 {
		t.Fatalf("running out of budget reported as a cancel: %v", got)
	}

	blocking := &scriptedRetryProvider{name: "p", block: true}
	thinker = retryTestThinker(blocking)
	thinker.telemetry = &Telemetry{notify: make(chan struct{}, 1), quit: make(chan struct{})}
	if _, err := thinker.callLLMWithRetry(context.Background()); !errors.Is(err, context.DeadlineExceeded) || blocking.calls != 1 {
		t.Fatalf("err=%v calls=%d", err, blocking.calls)
	}
	if got := traceEvents(t, thinker.telemetry, "llm.error"); len(got) != 1 {
		t.Fatalf("llm.error=%v", got)
	}
}
