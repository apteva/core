package core

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestStepTraceRecordsStepsInOrder(t *testing.T) {
	trace := newStepTrace()
	trace.mark("first")
	time.Sleep(5 * time.Millisecond)
	trace.mark("second")
	if got := trace.lastStep(); got != "second" {
		t.Fatalf("last step = %q, want second", got)
	}
	steps := trace.stepsMS()
	if len(steps) != 2 || steps[0]["step"] != "first" || steps[1]["step"] != "second" {
		t.Fatalf("steps = %#v", steps)
	}
	if ms := steps[1]["ms"].(float64); ms < 4 {
		t.Fatalf("second step = %vms, want the time since the first mark", ms)
	}
	if text := trace.String(); !strings.HasPrefix(text, "first=") || !strings.Contains(text, " second=") {
		t.Fatalf("rendered trace = %q", text)
	}
}

func TestStepTraceNilIsSafe(t *testing.T) {
	var trace *stepTrace
	trace.mark("ignored")
	if trace.lastStep() != "" || trace.String() != "" || trace.stepsMS() != nil || trace.total() != 0 || trace.pending() != 0 {
		t.Fatal("a nil trace must accept marks and report nothing")
	}
}

// stallingRealtimeProvider connects its transport, then never gets the
// provider's ready signal: it fails once the open is abandoned or times out.
type stallingRealtimeProvider struct {
	fakeRealtimeProvider
	wait time.Duration
}

func (p *stallingRealtimeProvider) Open(ctx context.Context, opts RealtimeSessionOpts) (RealtimeSession, error) {
	opts.openTrace.mark("transport_connected")
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-time.After(p.wait):
		return nil, errors.New("provider never became ready")
	}
}

// markingRealtimeProvider reports the same progress marks a real adapter does.
type markingRealtimeProvider struct{ fakeRealtimeProvider }

func (p *markingRealtimeProvider) Open(ctx context.Context, opts RealtimeSessionOpts) (RealtimeSession, error) {
	opts.openTrace.mark("transport_connected")
	opts.openTrace.mark("setup_queued")
	return p.fakeRealtimeProvider.Open(ctx, opts)
}

func useRealtimeProviderForTest(thinker *Thinker, provider RealtimeProvider) {
	thinker.config.RealtimeEnabled = true
	thinker.pool.realtimeProviders = map[string]RealtimeProvider{provider.Name(): provider}
	thinker.pool.realtimeOrder = []string{provider.Name()}
	thinker.pool.realtimeDefault = provider.Name()
}

type decodedTelemetryEvent struct{ Data map[string]any }

func telemetryEventOfType(thinker *Thinker, eventType string) (decodedTelemetryEvent, bool) {
	events, _ := thinker.telemetry.Events(0)
	for _, event := range events {
		if event.Type == eventType {
			var data map[string]any
			_ = json.Unmarshal(event.Data, &data)
			return decodedTelemetryEvent{Data: data}, true
		}
	}
	return decodedTelemetryEvent{}, false
}

func openStepNames(t *testing.T, value any) []string {
	t.Helper()
	steps, ok := value.([]any)
	if !ok {
		t.Fatalf("open_steps = %#v, want a list of steps", value)
	}
	names := make([]string, 0, len(steps))
	for _, step := range steps {
		names = append(names, step.(map[string]any)["step"].(string))
	}
	return names
}

func TestRealtimeOpenFailureReportsTheStepItStoppedIn(t *testing.T) {
	api, thinker, _ := newPersistentThreadTestAPI(t)
	provider := &stallingRealtimeProvider{wait: 30 * time.Millisecond}
	useRealtimeProviderForTest(thinker, provider)

	w := postThreadForTest(t, api, "voice-stalled", map[string]any{
		"directive": "Answer the phone.", "realtime": true, "ephemeral": true, "provider": provider.Name(),
	})
	if w.Code != http.StatusInternalServerError {
		t.Fatalf("spawn status = %d, want 500: %s", w.Code, w.Body.String())
	}
	event, ok := telemetryEventOfType(thinker, "realtime.session_open_failed")
	if !ok {
		t.Fatal("a failed session open emitted no realtime.session_open_failed event")
	}
	if got := event.Data["stopped_after"]; got != "transport_connected" {
		t.Fatalf("stopped_after = %v, want transport_connected", got)
	}
	if waited := event.Data["waited_ms"].(float64); waited < 25 {
		t.Fatalf("waited_ms = %v, want the time spent waiting on the provider", waited)
	}
	names := openStepNames(t, event.Data["open_steps"])
	if len(names) == 0 || names[0] != "configuration" || names[len(names)-1] != "transport_connected" {
		t.Fatalf("open steps = %v, want configuration ... transport_connected", names)
	}
	if got := event.Data["error"]; got != "provider never became ready" {
		t.Fatalf("error = %v", got)
	}
}

func TestRealtimeOpenSuccessReportsEveryStep(t *testing.T) {
	api, thinker, _ := newPersistentThreadTestAPI(t)
	provider := &markingRealtimeProvider{}
	useRealtimeProviderForTest(thinker, provider)

	w := postThreadForTest(t, api, "voice-open", map[string]any{
		"directive": "Answer the phone.", "realtime": true, "ephemeral": true, "provider": provider.Name(),
	})
	if w.Code != http.StatusOK {
		t.Fatalf("spawn status = %d, want 200: %s", w.Code, w.Body.String())
	}
	event, ok := telemetryEventOfType(thinker, "realtime.session_opened")
	if !ok {
		t.Fatal("no realtime.session_opened event")
	}
	names := strings.Join(openStepNames(t, event.Data["open_steps"]), ",")
	if names != "configuration,transport_connected,setup_queued,session_ready" {
		t.Fatalf("open steps = %s", names)
	}
	if _, ok := event.Data["open_total_ms"].(float64); !ok {
		t.Fatalf("open_total_ms = %#v", event.Data["open_total_ms"])
	}
	if _, failed := telemetryEventOfType(thinker, "realtime.session_open_failed"); failed {
		t.Fatal("a successful open reported a failure")
	}
}
