package core

import (
	"context"
	"fmt"
	"os"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/joho/godotenv"
)

// Paid, opt-in measurement of how long a phone-style voice session takes to
// open against the real provider, and whether earlier sessions change that.
// It only opens and closes sessions; no audio is sent.
//
//	RUN_REALTIME_OPEN_REPRO=1 go test -run '^TestRealtimeOpenReproLive$' -v -timeout 20m .
//
// Optional: REALTIME_OPEN_MODEL (default gpt-live-1), REALTIME_OPEN_ROUNDS
// (default 8), REALTIME_OPEN_HOLD (default 12 sessions held open at once),
// REALTIME_OPEN_INSTRUCTION_BYTES (default 4000).
func TestRealtimeOpenReproLive(t *testing.T) {
	if testing.Short() || os.Getenv("RUN_REALTIME_OPEN_REPRO") != "1" {
		t.Skip("set RUN_REALTIME_OPEN_REPRO=1 without -short for paid voice-session open measurements")
	}
	loadIntegrationEnv()
	if os.Getenv("OPENAI_API_KEY") == "" {
		_ = godotenv.Load("../.env")
	}
	key := os.Getenv("OPENAI_API_KEY")
	if key == "" {
		t.Skip("OPENAI_API_KEY not configured")
	}
	model := envOr("REALTIME_OPEN_MODEL", "gpt-live-1")
	rounds := envInt("REALTIME_OPEN_ROUNDS", 8)
	hold := envInt("REALTIME_OPEN_HOLD", 12)
	instructionBytes := envInt("REALTIME_OPEN_INSTRUCTION_BYTES", 4000)
	provider := NewOpenAIRealtimeProvider(key)
	instructions := "Vous répondez au téléphone pour un service client. Soyez bref et poli. " +
		strings.Repeat("Règle interne: vérifier l'identité avant toute action. ", instructionBytes/56)

	open := func(ctx context.Context) (RealtimeSession, *stepTrace, error) {
		trace := newStepTrace()
		session, err := provider.Open(ctx, RealtimeSessionOpts{
			Model: model, Instructions: instructions, InitialMessage: "Bonjour, que puis-je faire pour vous ?",
			TurnDetection: RealtimeTurnDetectionConfig{Profile: RealtimeTurnProfileTelephony},
			openTrace:     trace,
		})
		if err == nil {
			trace.mark("session_ready")
		}
		return session, trace, err
	}
	report := func(phase string, index int, trace *stepTrace, err error) time.Duration {
		total := trace.total()
		line := fmt.Sprintf("%-22s #%02d total=%5dms steps: %s goroutines=%d", phase, index, total.Milliseconds(), trace, runtime.NumGoroutine())
		if err != nil {
			line += fmt.Sprintf(" stopped_after=%s waited=%dms err=%v", trace.lastStep(), trace.pending().Milliseconds(), err)
		}
		t.Log(line)
		return total
	}
	summarize := func(phase string, totals []time.Duration, failures int) {
		if len(totals) == 0 {
			t.Logf("== %s: no successful opens, %d failed", phase, failures)
			return
		}
		sort.Slice(totals, func(i, j int) bool { return totals[i] < totals[j] })
		t.Logf("== %s: ok=%d failed=%d min=%dms median=%dms max=%dms", phase, len(totals), failures,
			totals[0].Milliseconds(), totals[len(totals)/2].Milliseconds(), totals[len(totals)-1].Milliseconds())
	}
	sequential := func(phase string) {
		var totals []time.Duration
		failures := 0
		for i := 1; i <= rounds; i++ {
			ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
			session, trace, err := open(ctx)
			total := report(phase, i, trace, err)
			if err != nil {
				failures++
			} else {
				totals = append(totals, total)
				_ = session.Close()
			}
			cancel()
			time.Sleep(300 * time.Millisecond)
		}
		summarize(phase, totals, failures)
	}

	// 1. Baseline: one call at a time, each closed before the next.
	sequential("baseline")

	// 2. A caller that gives up early, the way a telephony deadline does.
	for _, deadline := range []time.Duration{500 * time.Millisecond, 2 * time.Second} {
		phase := fmt.Sprintf("abandon@%dms", deadline.Milliseconds())
		abandoned := 0
		for i := 1; i <= rounds; i++ {
			ctx, cancel := context.WithTimeout(context.Background(), deadline)
			session, trace, err := open(ctx)
			report(phase, i, trace, err)
			if err != nil {
				abandoned++
			} else {
				_ = session.Close()
			}
			cancel()
		}
		t.Logf("== %s: %d of %d opens did not finish in time", phase, abandoned, rounds)
		sequential("after " + phase)
	}

	// 3. Many calls in progress at once: do open sessions slow or block new ones?
	var held []RealtimeSession
	var totals []time.Duration
	failures := 0
	for i := 1; i <= hold; i++ {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		opCtx, opCancel := context.WithTimeout(ctx, 20*time.Second)
		_ = opCancel // the session keeps ctx; cancelling here would close it
		session, trace, err := open(opCtx)
		total := report(fmt.Sprintf("held-open(%d live)", len(held)), i, trace, err)
		if err != nil {
			failures++
			continue
		}
		totals = append(totals, total)
		held = append(held, session)
	}
	summarize("held-open", totals, failures)
	for _, session := range held {
		_ = session.Close()
	}
	time.Sleep(2 * time.Second)
	sequential("after held-open")
}

func envOr(name, fallback string) string {
	if value := strings.TrimSpace(os.Getenv(name)); value != "" {
		return value
	}
	return fallback
}

func envInt(name string, fallback int) int {
	if value, err := strconv.Atoi(strings.TrimSpace(os.Getenv(name))); err == nil && value > 0 {
		return value
	}
	return fallback
}
