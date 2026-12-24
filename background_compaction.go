package core

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"time"
)

var compactionSlots = make(chan struct{}, 2)

const (
	compactionRetryFirst = time.Minute
	compactionRetryMax   = time.Hour
)

// compactionBackoff spaces out attempts after a failed summary. Without it a
// small model that keeps failing would be sent the same history every turn.
type compactionBackoff struct {
	mu       sync.Mutex
	failures int
	until    time.Time
}

func (b *compactionBackoff) ready(now time.Time) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return !now.Before(b.until)
}

func (b *compactionBackoff) succeeded() {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.failures, b.until = 0, time.Time{}
}

// failed returns how many attempts failed in a row and when to try next.
func (b *compactionBackoff) failed(now time.Time) (int, time.Time) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.failures++
	delay := compactionRetryFirst
	for i := 1; i < b.failures && delay < compactionRetryMax; i++ {
		delay *= 2
	}
	b.until = now.Add(min(delay, compactionRetryMax))
	return b.failures, b.until
}

// Called only by the owner. Capture immutable request inputs before starting
// background work; Session rejects commits after a reset or another rewrite.
func (t *Thinker) startBackgroundCompaction() {
	if t.session == nil || t.provider == nil || !t.session.NeedsCompaction() || !t.compactionBackoff.ready(time.Now()) || !t.compactionActive.CompareAndSwap(false, true) {
		return
	}
	select {
	case compactionSlots <- struct{}{}:
	default:
		t.compactionActive.Store(false)
		return
	}
	session, provider, model := t.session, t.provider, t.provider.Models()[ModelSmall]
	if model == "" {
		model = t.modelID()
	}
	threadID := t.threadID
	parent := t.providerSessionContext(t.toolContext(), "background-compaction")
	go func() {
		defer t.compactionActive.Store(false)
		defer func() { <-compactionSlots }()
		session.Compact(func(text string) string {
			ctx, cancel := context.WithTimeout(parent, semanticCompactionTimeout)
			defer cancel()
			response, err := provider.Chat(ctx, []Message{
				{Role: "system", Content: "Summarize agent history without inventing facts. Preserve exact identifiers, dates, constraints, decisions, completed and open work, failures, and important tool results."},
				{Role: "user", Content: text},
			}, model, nil, nil, nil, nil)
			summary := strings.TrimSpace(response.Text)
			if err == nil {
				err = ctx.Err()
			}
			if err == nil && summary == "" {
				err = errors.New("compaction summary was empty")
			}
			if err != nil {
				if parent.Err() != nil {
					return "" // the thread stopped
				}
				failures, next := t.compactionBackoff.failed(time.Now())
				logMsg("SESSION", fmt.Sprintf("[%s] history compaction failed %d times in a row, next attempt after %s: %v", threadID, failures, next.UTC().Format(time.RFC3339), err))
				if t.telemetry != nil {
					t.telemetry.Emit("session.compaction_failed", threadID, map[string]any{
						"error": err.Error(), "model": model, "failures": failures, "retry_at": next.UTC().Format(time.RFC3339),
					})
				}
				return ""
			}
			t.compactionBackoff.succeeded()
			return summary
		})
	}()
}
