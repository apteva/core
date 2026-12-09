package core

import (
	"fmt"
	"strings"
	"sync"
	"time"
)

// stepTrace records how long each named step of one operation took, so a slow
// or abandoned operation can be attributed to the step it stopped in. It is
// safe to share between the goroutine doing the work and a provider adapter
// marking its own progress. A nil trace accepts marks and reports nothing.
type stepTrace struct {
	mu      sync.Mutex
	started time.Time
	last    time.Time
	steps   []stepTraceEntry
}

type stepTraceEntry struct {
	name    string
	elapsed time.Duration
}

func newStepTrace() *stepTrace {
	now := time.Now()
	return &stepTrace{started: now, last: now}
}

// mark closes the step that has been running since the previous mark.
func (t *stepTrace) mark(name string) {
	if t == nil {
		return
	}
	now := time.Now()
	t.mu.Lock()
	t.steps = append(t.steps, stepTraceEntry{name: name, elapsed: now.Sub(t.last)})
	t.last = now
	t.mu.Unlock()
}

// total is the time since the trace started.
func (t *stepTrace) total() time.Duration {
	if t == nil {
		return 0
	}
	return time.Since(t.started)
}

// pending is the time spent in the step that has not been marked yet. After a
// failure it is the time lost in the step that never finished.
func (t *stepTrace) pending() time.Duration {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return time.Since(t.last)
}

// lastStep names the most recent step that finished, or "" when none did.
func (t *stepTrace) lastStep() string {
	if t == nil {
		return ""
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(t.steps) == 0 {
		return ""
	}
	return t.steps[len(t.steps)-1].name
}

// stepsMS returns each finished step in order with its duration in
// milliseconds, for telemetry.
func (t *stepTrace) stepsMS() []map[string]any {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]map[string]any, 0, len(t.steps))
	for _, step := range t.steps {
		out = append(out, map[string]any{"step": step.name, "ms": durationMS(step.elapsed)})
	}
	return out
}

// String renders "create=4ms persist=0ms start=1090ms" for a log line.
func (t *stepTrace) String() string {
	if t == nil {
		return ""
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	parts := make([]string, 0, len(t.steps))
	for _, step := range t.steps {
		parts = append(parts, fmt.Sprintf("%s=%dms", step.name, step.elapsed.Milliseconds()))
	}
	return strings.Join(parts, " ")
}

func durationMS(d time.Duration) float64 {
	return float64(d) / float64(time.Millisecond)
}
