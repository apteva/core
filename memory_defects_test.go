package core

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func endEmbeddingPause(store *MemoryStore) {
	store.embeddingMu.Lock()
	store.embeddingRetryAt = time.Time{}
	store.embeddingMu.Unlock()
}

func newJournalStore(t *testing.T) *MemoryStore {
	t.Helper()
	return &MemoryStore{path: filepath.Join(t.TempDir(), "memory.jsonl"), byID: map[string]int{}}
}

func reopenJournal(t *testing.T, path string) *MemoryStore {
	t.Helper()
	store := &MemoryStore{path: path, byID: map[string]int{}}
	store.load()
	store.compactAfterLoad()
	return store
}

func journalLines(t *testing.T, path string) []MemoryRecord {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var out []MemoryRecord
	for _, line := range bytes.Split(data, []byte("\n")) {
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var rec MemoryRecord
		if err := json.Unmarshal(line, &rec); err != nil {
			t.Fatalf("journal line is not JSON: %v", err)
		}
		out = append(out, rec)
	}
	return out
}

// ---- 1. compaction ---------------------------------------------------------

func TestJournalCompactsOnLoadToActiveRecordsAndForgetMarkers(t *testing.T) {
	store := newJournalStore(t)
	ctx := context.Background()
	api := MemoryMetadata{Origin: MemoryOriginAPI}

	// A skill pushed three times under one deterministic id.
	for i := 1; i <= 3; i++ {
		if _, _, err := store.Upsert(ctx, "skill-1", fmt.Sprintf("skill body v%d", i), []string{"skill"}, 0.9, "push", nil, api); err != nil {
			t.Fatal(err)
		}
	}
	kept, err := store.Remember("the office closes at six", nil, 0.7)
	if err != nil {
		t.Fatal(err)
	}
	dropped, _ := store.Remember("a passing detail", nil, 0.7)
	if err := store.Drop(dropped, "not needed"); err != nil {
		t.Fatal(err)
	}
	if _, err := store.Remember("said in the private chat", nil, 0.7, MemoryMetadata{Scope: "private"}); err != nil {
		t.Fatal(err)
	}
	if n, err := store.ForgetSource("private", "privacy request"); err != nil || n != 1 {
		t.Fatalf("forget source: n=%d err=%v", n, err)
	}
	if before := len(journalLines(t, store.path)); before != 11 {
		t.Fatalf("journal lines before compaction = %d, want 11", before)
	}

	reopened := reopenJournal(t, store.path)
	lines := journalLines(t, store.path)
	if len(lines) != 3 {
		t.Fatalf("compacted journal has %d lines, want 2 active + 1 forget marker: %+v", len(lines), lines)
	}
	if lines[0].ForgottenThread != "private" {
		t.Fatalf("forget marker not kept first: %+v", lines[0])
	}
	for _, rec := range lines {
		if rec.Tombstone {
			t.Fatalf("tombstone survived compaction: %+v", rec)
		}
	}
	active := reopened.Active()
	if len(active) != 2 {
		t.Fatalf("active after compaction = %d", len(active))
	}
	if _, ok := reopened.ActiveByID(kept); !ok {
		t.Fatal("an untouched record was lost")
	}

	// The deterministic id still leads to the latest version, so the next
	// push replaces it instead of adding a second copy.
	target, ok := reopened.UpsertTargetID("skill-1")
	if !ok || target == "skill-1" {
		t.Fatalf("deterministic id lost its replacement: target=%q ok=%v", target, ok)
	}
	if rec, _ := reopened.ActiveByID(target); rec.Content != "skill body v3" || rec.Root != "skill-1" {
		t.Fatalf("latest version = %+v", rec)
	}
	newID, replaced, err := reopened.Upsert(ctx, "skill-1", "skill body v4", []string{"skill"}, 0.9, "push", nil, api)
	if err != nil || replaced != target {
		t.Fatalf("push after compaction: id=%q replaced=%q err=%v", newID, replaced, err)
	}
	if got := reopened.Count(); got != 2 {
		t.Fatalf("push after compaction left %d active records, want 2", got)
	}
	if _, err := reopened.RememberWithID("skill-1", "duplicate", nil, 0.5); err == nil {
		t.Fatal("a known deterministic id was written a second time")
	}

	// The forget marker still refuses new records from that thread.
	if _, err := reopened.Remember("more from the private chat", nil, 0.7, MemoryMetadata{Scope: "private"}); err == nil {
		t.Fatal("forgotten source accepted a record after compaction")
	}
	if !reopened.SourceForgotten("private") {
		t.Fatal("forget marker lost")
	}

	// The push added a replacement and a tombstone; the next load removes
	// them again, and loading a compact journal changes nothing.
	again := reopenJournal(t, store.path)
	if again.Count() != 2 || len(journalLines(t, store.path)) != 3 {
		t.Fatalf("second load: active=%d lines=%d", again.Count(), len(journalLines(t, store.path)))
	}
	compact, _ := os.ReadFile(store.path)
	reopenJournal(t, store.path)
	if unchanged, _ := os.ReadFile(store.path); !bytes.Equal(compact, unchanged) {
		t.Fatal("loading a compact journal rewrote it")
	}
}

func TestJournalCompactsWhileRunningAndStaysBounded(t *testing.T) {
	store := newJournalStore(t)
	ctx := context.Background()
	body := strings.Repeat("skill text ", 400)
	for i := 0; i < 200; i++ {
		if _, _, err := store.Upsert(ctx, "skill-1", fmt.Sprintf("%s v%d", body, i), nil, 0.9, "push", nil, MemoryMetadata{Origin: MemoryOriginAPI}); err != nil {
			t.Fatal(err)
		}
	}
	if store.Count() != 1 {
		t.Fatalf("active = %d", store.Count())
	}
	store.mu.RLock()
	held := len(store.records)
	store.mu.RUnlock()
	if held > 1+memoryCompactMinDead+2 {
		t.Fatalf("store holds %d records for one live record", held)
	}
	info, err := os.Stat(store.path)
	if err != nil {
		t.Fatal(err)
	}
	if limit := int64((memoryCompactMinDead/2 + 3) * (len(body) + 400)); info.Size() > limit {
		t.Fatalf("journal is %d bytes for one %d-byte record", info.Size(), len(body))
	}
	reopened := reopenJournal(t, store.path)
	rec := reopened.Active()[0]
	if !strings.HasSuffix(rec.Content, " v199") || rec.Root != "skill-1" {
		t.Fatalf("latest version after reload: root=%q tail=%q", rec.Root, rec.Content[len(rec.Content)-6:])
	}
}

func TestCompactionKeepsEmbeddingsScopesAndGeneration(t *testing.T) {
	store := newJournalStore(t)
	id, err := store.Remember("kept as written", []string{"a", "b"}, 0.4, MemoryMetadata{Scope: "chat-a", Origin: MemoryOriginAgent, Sources: []MemorySource{{ThreadID: "chat-a", EntryID: "e1", Role: "agent"}}})
	if err != nil {
		t.Fatal(err)
	}
	store.mu.Lock()
	rec := store.active[id]
	rec.Embedding = []float64{0.25, 0.5}
	store.active[id] = rec
	store.records[store.byID[id]] = rec
	store.mu.Unlock()
	gone, _ := store.Remember("to be dropped", nil, 0.7)
	_ = store.Drop(gone, "x")
	before := store.GenerationFor("chat-a")

	store.mu.Lock()
	err = store.compactLocked()
	store.mu.Unlock()
	if err != nil {
		t.Fatal(err)
	}
	if store.GenerationFor("chat-a") != before {
		t.Fatal("compaction changed what a thread can recall")
	}
	got := reopenJournal(t, store.path).Active()
	if len(got) != 1 || got[0].ID != id || got[0].Scope != "chat-a" || got[0].Weight != 0.4 || len(got[0].Embedding) != 2 || len(got[0].Sources) != 1 || got[0].Origin != MemoryOriginAgent {
		t.Fatalf("record changed by compaction: %+v", got)
	}
}

func TestCompactionRefusesAPathThatIsNotAFile(t *testing.T) {
	store := &MemoryStore{path: os.DevNull, byID: map[string]int{}}
	store.mu.Lock()
	defer store.mu.Unlock()
	if err := store.compactLocked(); err == nil {
		t.Fatal("compaction renamed over a device")
	}
}

func TestSeenCheckpointIsPrunedToRetainedHistory(t *testing.T) {
	_, history, _ := newLevelTestStore(t, &Config{})
	writeMemoryHistory(t, history, "main", SessionEntry{Sequence: 1, Role: "user", Content: "still in history"})
	var retained string
	if err := history.scan(context.Background(), "main", func(e historyMemoryEntry) bool { retained = e.Source.EntryID; return true }); err != nil {
		t.Fatal(err)
	}
	seen := map[string]bool{retained: true}
	for i := 0; i < memorySeenPruneMin; i++ {
		seen[fmt.Sprintf("gone-%d", i)] = true
	}
	kept := history.pruneSeen(context.Background(), seen, 0)
	if kept != 1 || len(seen) != 1 || !seen[retained] {
		t.Fatalf("pruned set: kept=%d len=%d", kept, len(seen))
	}
	// Below the threshold, or not yet doubled, nothing is read or removed.
	small := map[string]bool{"gone": true}
	if history.pruneSeen(context.Background(), small, 0) != 0 || len(small) != 1 {
		t.Fatal("a small set was pruned")
	}
}

// ---- 2. level off ----------------------------------------------------------

func TestLevelOffStopsTheLearnerDespiteTheOldFlag(t *testing.T) {
	off := resolveMemorySettings(&MemoryConfig{Level: MemoryLevelOff}, true)
	if off.Learner || off.Recall || off.Explicit || off.Flush || off.Excerpts || off.Search {
		t.Fatalf("level off with unconscious=true: %+v", off)
	}
	explicit := resolveMemorySettings(&MemoryConfig{Level: MemoryLevelOff, Write: &MemoryWriteConfig{Learner: boolPtr(true)}}, false)
	if !explicit.Learner {
		t.Fatal("write.learner=true was ignored at level off")
	}
}

// ---- 3 and 4. embeddings ---------------------------------------------------

type scriptedEmbeddings struct {
	mu      sync.Mutex
	calls   int
	status  int           // answer with this status when not 0
	dim     int           // vector length returned
	release chan struct{} // when set, each call waits for it
}

func (s *scriptedEmbeddings) backend(t *testing.T) *embeddingBackend {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		s.mu.Lock()
		s.calls++
		status, dim, release := s.status, s.dim, s.release
		s.mu.Unlock()
		if release != nil {
			select {
			case <-release:
			case <-r.Context().Done():
				return
			}
		}
		if status != 0 {
			http.Error(w, "refused", status)
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embedding": make([]float64, dim)})
	}))
	t.Cleanup(server.Close)
	return &embeddingBackend{URL: server.URL, Model: "fake", Source: "ollama", Dim: s.dim}
}

func (s *scriptedEmbeddings) set(status int) {
	s.mu.Lock()
	s.status = status
	s.mu.Unlock()
}

func (s *scriptedEmbeddings) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.calls
}

func TestWritesDuringABackendFailureDoNotWaitAndAreRepairedLater(t *testing.T) {
	script := &scriptedEmbeddings{dim: 4, status: http.StatusServiceUnavailable}
	store := newJournalStore(t)
	store.backend = script.backend(t)

	first, err := store.Remember("the backend is down for this one", nil, 0.7)
	if err != nil {
		t.Fatal(err)
	}
	if script.count() != 1 {
		t.Fatalf("calls after the first write = %d", script.count())
	}
	// The failure paused the backend: the next writes do not call it at all.
	for i := 0; i < 20; i++ {
		if _, err := store.Remember(fmt.Sprintf("fact %d saved during the pause", i), nil, 0.7); err != nil {
			t.Fatal(err)
		}
	}
	if script.count() != 1 {
		t.Fatalf("writes during the pause called the backend %d times", script.count()-1)
	}
	if got := store.MissingEmbeddings(); got != 21 {
		t.Fatalf("records without embedding = %d, want 21", got)
	}
	if n, err := store.backfillEmbeddings(context.Background(), 100); n != 0 || !errors.Is(err, errEmbeddingPaused) {
		t.Fatalf("backfill during the pause: n=%d err=%v", n, err)
	}

	script.set(0)
	endEmbeddingPause(store)
	generation := store.Generation()
	n, err := store.backfillEmbeddings(context.Background(), memoryBackfillPerPass)
	if err != nil || n != memoryBackfillPerPass {
		t.Fatalf("first backfill pass: n=%d err=%v", n, err)
	}
	if n, err = store.backfillEmbeddings(context.Background(), memoryBackfillPerPass); err != nil || n != 5 {
		t.Fatalf("second backfill pass: n=%d err=%v", n, err)
	}
	if store.MissingEmbeddings() != 0 || store.Count() != 21 {
		t.Fatalf("after backfill: missing=%d active=%d", store.MissingEmbeddings(), store.Count())
	}
	if store.Generation() != generation {
		t.Fatal("adding a vector made threads refresh their recall")
	}
	if n, _ := store.backfillEmbeddings(context.Background(), 100); n != 0 {
		t.Fatal("backfill embedded a record twice")
	}

	// The vectors are in the journal, once per record after a reload.
	reopened := reopenJournal(t, store.path)
	if rec, ok := reopened.ActiveByID(first); !ok || len(rec.Embedding) != 4 {
		t.Fatalf("repaired vector not kept across a reload: %+v", rec)
	}
	if lines := journalLines(t, store.path); len(lines) != 21 {
		t.Fatalf("journal lines after reload = %d", len(lines))
	}
}

func TestBackfillReplacesVectorsOfAnotherLengthAndSkipsRefusedContent(t *testing.T) {
	script := &scriptedEmbeddings{dim: 4}
	store := newJournalStore(t)
	store.backend = script.backend(t)
	id, _ := store.Remember("embedded by the old provider", nil, 0.7)
	store.mu.Lock()
	rec := store.active[id]
	rec.Embedding = make([]float64, 9)
	store.active[id] = rec
	store.mu.Unlock()
	if store.MissingEmbeddings() != 1 {
		t.Fatal("a vector of another length was counted as usable")
	}
	if n, err := store.backfillEmbeddings(context.Background(), 10); n != 1 || err != nil {
		t.Fatalf("backfill: n=%d err=%v", n, err)
	}
	if rec, _ := store.ActiveByID(id); len(rec.Embedding) != 4 {
		t.Fatalf("vector length after backfill = %d", len(rec.Embedding))
	}

	// Content the backend refuses is not a backend failure: no pause, and the
	// record is left alone for the rest of the process.
	script.set(http.StatusBadRequest)
	refused, err := store.Remember(strings.Repeat("too long ", 50), nil, 0.7)
	if err != nil {
		t.Fatal(err)
	}
	calls := script.count()
	script.set(0)
	if n, err := store.backfillEmbeddings(context.Background(), 10); n != 0 || err != nil {
		t.Fatalf("backfill of refused content: n=%d err=%v", n, err)
	}
	if script.count() != calls {
		t.Fatal("refused content was sent again")
	}
	if rec, _ := store.ActiveByID(refused); len(rec.Embedding) != 0 || store.MissingEmbeddings() != 1 {
		t.Fatalf("refused record: %d dims, missing=%d", len(rec.Embedding), store.MissingEmbeddings())
	}
	if _, err := store.embedGuarded(context.Background(), "the backend still answers"); err != nil {
		t.Fatalf("a refusal paused the backend: %v", err)
	}
}

func TestEmbeddingCallStopsWithItsContext(t *testing.T) {
	script := &scriptedEmbeddings{dim: 4, release: make(chan struct{})}
	store := newJournalStore(t)
	store.backend = script.backend(t)
	defer close(script.release)

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	started := time.Now()
	id, err := store.RememberContext(ctx, "saved while the backend hangs", nil, 0.7)
	if err != nil {
		t.Fatal(err)
	}
	if waited := time.Since(started); waited > 3*time.Second {
		t.Fatalf("write waited %v for a hung backend", waited)
	}
	if rec, ok := store.ActiveByID(id); !ok || len(rec.Embedding) != 0 {
		t.Fatalf("record not saved without a vector: %+v", rec)
	}
	// The caller gave up; that says nothing about the backend.
	store.embeddingMu.Lock()
	paused := time.Now().Before(store.embeddingRetryAt)
	store.embeddingMu.Unlock()
	if paused {
		t.Fatal("a cancelled call paused the backend")
	}
}

// ---- 5. races ---------------------------------------------------------------

// barrierEmbeddings answers only once `want` calls are waiting, so every
// writer has passed its first check before any of them writes.
func barrierEmbeddings(t *testing.T, want int) *embeddingBackend {
	t.Helper()
	var waiting atomic.Int32
	release := make(chan struct{})
	var once sync.Once
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if int(waiting.Add(1)) >= want {
			once.Do(func() { close(release) })
		}
		select {
		case <-release:
		case <-time.After(5 * time.Second):
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embedding": []float64{1, 0}})
	}))
	t.Cleanup(server.Close)
	return &embeddingBackend{URL: server.URL, Model: "fake", Source: "ollama", Dim: 2}
}

func TestConcurrentSupersedesLeaveOneActiveReplacement(t *testing.T) {
	store := newJournalStore(t)
	old, err := store.Remember("the first version", nil, 0.7)
	if err != nil {
		t.Fatal(err)
	}
	const writers = 4
	store.backend = barrierEmbeddings(t, writers)
	var wg sync.WaitGroup
	errs := make([]error, writers)
	for i := 0; i < writers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			_, errs[i] = store.Supersede(old, fmt.Sprintf("replacement %d", i), nil, 0.7, "race")
		}(i)
	}
	wg.Wait()
	won := 0
	for _, err := range errs {
		switch {
		case err == nil:
			won++
		case !errors.Is(err, errMemoryNotActive):
			t.Fatalf("unexpected error: %v", err)
		}
	}
	if won != 1 || store.Count() != 1 {
		t.Fatalf("%d supersedes succeeded, %d active records; want 1 and 1", won, store.Count())
	}
	if reopenJournal(t, store.path).Count() != 1 {
		t.Fatal("the journal replays to more than one active record")
	}
	// Later, with nothing concurrent, the dead id is still refused.
	if _, err := store.Supersede(old, "late", nil, 0.7, "stale id"); !errors.Is(err, errMemoryNotActive) {
		t.Fatalf("supersede of a replaced record: %v", err)
	}
	if _, err := store.Supersede("never-written", "x", nil, 0.7, "y"); err == nil || errors.Is(err, errMemoryNotActive) {
		t.Fatalf("supersede of an unknown id: %v", err)
	}
}

func TestConcurrentWritesOfOneIDLeaveOneRecord(t *testing.T) {
	const writers = 4
	t.Run("remember with id", func(t *testing.T) {
		store := newJournalStore(t)
		store.backend = barrierEmbeddings(t, writers)
		var wg sync.WaitGroup
		var won atomic.Int32
		for i := 0; i < writers; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				if _, err := store.RememberWithID("flush-abc", fmt.Sprintf("fact %d", i), nil, 0.7); err == nil {
					won.Add(1)
				}
			}(i)
		}
		wg.Wait()
		if won.Load() != 1 || store.Count() != 1 || len(journalLines(t, store.path)) != 1 {
			t.Fatalf("won=%d active=%d lines=%d", won.Load(), store.Count(), len(journalLines(t, store.path)))
		}
	})
	t.Run("upsert", func(t *testing.T) {
		store := newJournalStore(t)
		store.backend = barrierEmbeddings(t, writers)
		var wg sync.WaitGroup
		for i := 0; i < writers; i++ {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				if _, _, err := store.Upsert(context.Background(), "skill-1", fmt.Sprintf("body %d", i), nil, 0.9, "push", nil, MemoryMetadata{Origin: MemoryOriginAPI}); err != nil {
					t.Error(err)
				}
			}(i)
		}
		wg.Wait()
		if store.Count() != 1 || reopenJournal(t, store.path).Count() != 1 {
			t.Fatalf("active after concurrent pushes = %d", store.Count())
		}
	})
}

func TestUpsertRevivesADroppedIDUnderALinkedRecord(t *testing.T) {
	store := newJournalStore(t)
	ctx := context.Background()
	api := MemoryMetadata{Origin: MemoryOriginAPI}
	if _, _, err := store.Upsert(ctx, "skill-1", "v1", nil, 0.9, "push", nil, api); err != nil {
		t.Fatal(err)
	}
	if err := store.Drop("skill-1", "detached"); err != nil {
		t.Fatal(err)
	}
	// Dropping it again is not an error and writes nothing.
	lines := len(journalLines(t, store.path))
	if err := store.Drop("skill-1", "detached twice"); err != nil || len(journalLines(t, store.path)) != lines {
		t.Fatalf("second drop: err=%v", err)
	}
	revived, replaced, err := store.Upsert(ctx, "skill-1", "v2", nil, 0.9, "push", nil, api)
	if err != nil || replaced != "" || revived == "skill-1" {
		t.Fatalf("revive: id=%q replaced=%q err=%v", revived, replaced, err)
	}
	if target, _ := store.UpsertTargetID("skill-1"); target != revived || store.Count() != 1 {
		t.Fatalf("revived record not linked to its id: target=%q", target)
	}
	// After compaction a dropped id with nothing active is simply unknown.
	other, _, _ := store.Upsert(ctx, "skill-2", "v1", nil, 0.9, "push", nil, api)
	_ = store.Drop(other, "detached")
	reopened := reopenJournal(t, store.path)
	if reopened.HasID("skill-2") {
		t.Fatal("a dropped id with no replacement was kept by compaction")
	}
	if id, _, err := reopened.Upsert(ctx, "skill-2", "v2", nil, 0.9, "push", nil, api); err != nil || id != "skill-2" {
		t.Fatalf("push of a forgotten id: id=%q err=%v", id, err)
	}
}

// ---- 6. smaller items --------------------------------------------------------

func TestRememberAfterReplacesSavesTheOriginalWordsAgain(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotes}}
	store, _, registry := newLevelTestStore(t, cfg)
	noteID := func(resp ToolResponse) string {
		t.Helper()
		if resp.IsError {
			t.Fatal(resp.Text)
		}
		fields := strings.Fields(strings.SplitN(resp.Text, "id=", 2)[1])
		return fields[0]
	}
	a := noteID(callMemoryTool(registry, "main", "remember", map[string]string{"content": "The user lives in Lyon."}))
	b := noteID(callMemoryTool(registry, "main", "remember", map[string]string{"content": "The user lives in Paris.", "replaces": a}))
	if b == a || store.Count() != 1 {
		t.Fatalf("replace: a=%s b=%s count=%d", a, b, store.Count())
	}

	// The replacement's own words are already remembered, under its id.
	if resp := callMemoryTool(registry, "main", "remember", map[string]string{"content": "the user lives in  paris."}); resp.Text != "already remembered: id="+b {
		t.Fatalf("replacement's words: %s", resp.Text)
	}
	// The original words say something the store no longer holds.
	resp := callMemoryTool(registry, "main", "remember", map[string]string{"content": "The user lives in Lyon."})
	if resp.IsError || !strings.HasPrefix(resp.Text, "remembered: id=") {
		t.Fatalf("original words after a replace: %s", resp.Text)
	}
	if store.Count() != 2 {
		t.Fatalf("active notes = %d, want 2", store.Count())
	}
	// And now they are remembered again.
	again := callMemoryTool(registry, "main", "remember", map[string]string{"content": "The user lives in Lyon."})
	if again.Text != "already remembered: id="+noteID(resp) {
		t.Fatalf("second save of the original words: %s", again.Text)
	}
}

func TestDeleteByIndexReportsAFailedDrop(t *testing.T) {
	api, _ := newTestAPI()
	dir := filepath.Join(t.TempDir(), "agent")
	if err := os.Mkdir(dir, 0700); err != nil {
		t.Fatal(err)
	}
	store := &MemoryStore{path: filepath.Join(dir, "memory.jsonl"), byID: map[string]int{}}
	api.thinker.memory = store
	if _, err := store.Remember("to be deleted", nil, 0.7); err != nil {
		t.Fatal(err)
	}
	// The journal can no longer be written.
	if err := os.RemoveAll(dir); err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	api.memoryItem(w, httptest.NewRequest("DELETE", "/memory/0", nil))
	if w.Code == http.StatusOK {
		t.Fatalf("delete answered ok although nothing was written: %s", w.Body.String())
	}
	if store.Count() != 1 {
		t.Fatal("the record was removed from memory without a journal write")
	}
}

func TestLegacyMigrationSkipsABadLineAndNeverLosesTheFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "memory.jsonl")
	legacy := `{"text":"first","time":"2025-01-02T03:04:05Z"}
{"text":"broken",
{"text":"third","time":"2025-01-03T03:04:05Z"}
`
	if err := os.WriteFile(path, []byte(legacy), 0600); err != nil {
		t.Fatal(err)
	}
	store := &MemoryStore{path: path, byID: map[string]int{}}
	store.migrateLegacyIfNeeded()
	store.load()
	var contents []string
	for _, rec := range store.Active() {
		contents = append(contents, rec.Content)
	}
	if strings.Join(contents, ",") != "first,third" {
		t.Fatalf("migrated records = %v", contents)
	}
	backup, err := os.ReadFile(filepath.Join(dir, legacyMemoryBak))
	if err != nil || string(backup) != legacy {
		t.Fatalf("backup does not hold the original file: err=%v", err)
	}

	// If the new journal cannot be written, the original stays in place.
	blocked := filepath.Join(t.TempDir(), "memory.jsonl")
	if err := os.WriteFile(blocked, []byte(legacy), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(filepath.Dir(blocked), legacyMemoryBak), 0700); err != nil {
		t.Fatal(err)
	}
	(&MemoryStore{path: blocked, byID: map[string]int{}}).migrateLegacyIfNeeded()
	if after, _ := os.ReadFile(blocked); string(after) != legacy {
		t.Fatal("a failed migration changed the original file")
	}
}

func TestRecallGenerationMovesOnlyForThreadsThatCanSeeTheChange(t *testing.T) {
	store := newJournalStore(t)
	a, b := store.GenerationFor("chat-a"), store.GenerationFor("chat-b")

	private, err := store.Remember("only chat-a sees this", nil, 0.7, MemoryMetadata{Scope: "chat-a"})
	if err != nil {
		t.Fatal(err)
	}
	if store.GenerationFor("chat-a") == a || store.GenerationFor("chat-b") != b {
		t.Fatal("a record private to one thread moved another thread's generation")
	}
	a = store.GenerationFor("chat-a")

	// A new excerpt repeats what its own thread just said.
	if err := store.append(MemoryRecord{ID: "excerpt-1", TS: time.Now().UTC(), Content: "user: hello", Scope: "chat-a", Origin: MemoryOriginExcerpt}); err != nil {
		t.Fatal(err)
	}
	if store.GenerationFor("chat-a") != a || store.GenerationFor("chat-b") != b {
		t.Fatal("a new excerpt made threads refresh their recall")
	}

	if err := store.Drop(private, "x"); err != nil {
		t.Fatal(err)
	}
	if store.GenerationFor("chat-a") == a || store.GenerationFor("chat-b") != b {
		t.Fatal("dropping a private record moved the wrong generation")
	}
	a = store.GenerationFor("chat-a")

	if _, err := store.Remember("every thread sees this", nil, 0.7); err != nil {
		t.Fatal(err)
	}
	if store.GenerationFor("chat-a") == a || store.GenerationFor("chat-b") == b {
		t.Fatal("a shared record did not reach every thread")
	}
}

func TestStatusNamesTheLegacyLevelForABlockWithoutOne(t *testing.T) {
	thinker := &Thinker{config: &Config{Memory: &MemoryConfig{Read: &MemoryReadConfig{Search: boolPtr(true)}}}}
	if got := thinker.memoryStatus()["level"]; got != "legacy" {
		t.Fatalf("level = %q", got)
	}
	thinker.config = &Config{Memory: &MemoryConfig{Level: MemoryLevelNotes}}
	if got := thinker.memoryStatus()["level"]; got != MemoryLevelNotes {
		t.Fatalf("level = %q", got)
	}
}

func TestFlushPromptAsksForAsManyFactsAsAreKept(t *testing.T) {
	if !strings.Contains(memoryFlushPrompt, fmt.Sprintf("at most %d items", memoryFlushMaxFacts)) {
		t.Fatalf("prompt and limit disagree (limit %d)", memoryFlushMaxFacts)
	}
}

func TestSearchRanksAnOlderRecordBelowAnEqualNewerOne(t *testing.T) {
	store := newJournalStore(t)
	now := time.Now().UTC()
	for id, at := range map[string]time.Time{"a-old": now.Add(-360 * 24 * time.Hour), "b-new": now} {
		if err := store.append(MemoryRecord{ID: id, TS: at, Content: "the invoice currency is EUR", Weight: 0.7}); err != nil {
			t.Fatal(err)
		}
	}
	got := store.Search("invoice currency", 10)
	if len(got) != 2 || got[0].ID != "b-new" {
		t.Fatalf("search order: %+v", got)
	}
}
