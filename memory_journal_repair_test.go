package core

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func appendRaw(t *testing.T, path, raw string) {
	t.Helper()
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.WriteString(raw); err != nil {
		t.Fatal(err)
	}
}

func TestMemoryWrittenAfterATornLineSurvivesRestart(t *testing.T) {
	store := newJournalStore(t)
	if _, err := store.Remember("first fact", nil, 0.7); err != nil {
		t.Fatal(err)
	}
	appendRaw(t, store.path, `{"id":"torn","content":"half a fa`)
	reopened := reopenJournal(t, store.path)
	if _, err := reopened.Remember("second fact", nil, 0.7); err != nil {
		t.Fatal(err)
	}
	if got := reopenJournal(t, store.path).Count(); got != 2 {
		t.Fatalf("active after restart = %d, want both facts", got)
	}
}

func TestAppendJournalBytesClosesATornLine(t *testing.T) {
	path := filepath.Join(t.TempDir(), "j.jsonl")
	appendRaw(t, path, "torn")
	for range 2 {
		if err := appendJournalBytes(path, []byte("{}\n")); err != nil {
			t.Fatal(err)
		}
	}
	if data, _ := os.ReadFile(path); string(data) != "torn\n{}\n{}\n" {
		t.Fatalf("journal = %q", data)
	}
}

func TestCompactionKeepsWhatItCouldNotRead(t *testing.T) {
	store := newJournalStore(t)
	dropped, _ := store.Remember("dropped", nil, 0.7)
	if err := store.Drop(dropped, "test"); err != nil {
		t.Fatal(err)
	}
	const bad = `{"id":"b","content":"tw`
	appendRaw(t, store.path, bad+"\n")
	// Longer than the line limit the loader used to have.
	big, _ := json.Marshal(MemoryRecord{ID: "big", Content: strings.Repeat("x", 33<<20)})
	appendRaw(t, store.path, string(big)+"\n")
	appendRaw(t, store.path, `{"id":"last","content":"after the bad line"}`+"\n")

	reopened := reopenJournal(t, store.path)
	for _, id := range []string{"big", "last"} {
		if _, ok := reopened.ActiveByID(id); !ok {
			t.Fatalf("record %q was lost", id)
		}
	}
	aside, err := os.ReadFile(store.path + ".unreadable")
	if err != nil || string(aside) != bad+"\n" {
		t.Fatalf("unreadable line not kept: %q %v", aside, err)
	}
	if data, _ := os.ReadFile(store.path); bytes.Contains(data, []byte(dropped)) {
		t.Fatal("journal was not compacted")
	}
	// Nothing is set aside twice, and a reset removes it.
	reopenJournal(t, store.path)
	if again, _ := os.ReadFile(store.path + ".unreadable"); !bytes.Equal(aside, again) {
		t.Fatal("unreadable line was saved twice")
	}
	if err := reopened.Reset(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(store.path + ".unreadable"); !os.IsNotExist(err) {
		t.Fatal("reset left memory content behind")
	}
}

func TestCompactionDoesNotRewriteWhenUnreadableLinesCannotBeSaved(t *testing.T) {
	store := newJournalStore(t)
	dropped, _ := store.Remember("dropped", nil, 0.7)
	_ = store.Drop(dropped, "test")
	appendRaw(t, store.path, "not json\n")
	if err := os.Mkdir(store.path+".unreadable", 0700); err != nil {
		t.Fatal(err)
	}
	before, _ := os.ReadFile(store.path)
	reopenJournal(t, store.path)
	if after, _ := os.ReadFile(store.path); !bytes.Equal(before, after) {
		t.Fatal("journal rewritten although its unreadable line could not be saved")
	}
}

func TestDeletedFlushedFactStaysDeletedAfterCompaction(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotesFlush}}
	store, history, _ := newLevelTestStore(t, cfg)
	fact := flushedFact{Content: "The user lives in Lyon."}
	save := func() bool { return history.saveFlushed(context.Background(), "main", cfg.MemorySettings(), fact) }
	if !save() {
		t.Fatal("fact not saved")
	}
	if err := store.Drop(store.Active()[0].ID, "deleted by the user"); err != nil {
		t.Fatal(err)
	}
	for restart := range 3 {
		store = reopenJournal(t, store.path)
		history.store = store
		if save() || store.Count() != 0 {
			t.Fatalf("restart %d: a deleted fact came back", restart)
		}
	}
	lines := journalLines(t, store.path)
	if len(lines) != 1 || !lines[0].Tombstone || lines[0].Content != "" || lines[0].Reason != "" {
		t.Fatalf("kept more than the id: %+v", lines)
	}
	if data, _ := os.ReadFile(store.path); bytes.Contains(data, []byte("Lyon")) {
		t.Fatal("deleted content still in the journal")
	}
}

func TestDeletedCorrectionOfAFlushedFactKeepsItsID(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotesFlush}}
	store, history, _ := newLevelTestStore(t, cfg)
	fact := flushedFact{Content: "The user lives in Lyon."}
	history.saveFlushed(context.Background(), "main", cfg.MemorySettings(), fact)
	corrected, err := store.Supersede(store.Active()[0].ID, "The user lives in Nice.", nil, 0.7, "moved", MemoryMetadata{Origin: MemoryOriginAgent})
	if err != nil {
		t.Fatal(err)
	}
	store = reopenJournal(t, store.path)
	if err := store.Drop(corrected, "deleted by the user"); err != nil {
		t.Fatal(err)
	}
	store = reopenJournal(t, store.path)
	history.store = store
	if history.saveFlushed(context.Background(), "main", cfg.MemorySettings(), fact) {
		t.Fatal("the original of a deleted correction came back")
	}
}

// failingFor answers 500 for any text that contains a marker, as some
// embedding servers do for input that is too long.
func failingFor(t *testing.T, marker string) *embeddingBackend {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body ollamaEmbeddingRequest
		_ = json.NewDecoder(r.Body).Decode(&body)
		if strings.Contains(body.Prompt, marker) {
			http.Error(w, "input length exceeds context length", http.StatusInternalServerError)
			return
		}
		_ = json.NewEncoder(w).Encode(ollamaEmbeddingResponse{Embedding: []float64{1, 0}})
	}))
	t.Cleanup(server.Close)
	return &embeddingBackend{URL: server.URL, Model: "fake", Source: "ollama", Dim: 2}
}

func TestBackfillPassesARecordTheBackendFailsOn(t *testing.T) {
	store := newJournalStore(t)
	for _, content := range []string{"poison", "second", "third"} {
		if _, err := store.Remember(content, nil, 0.7); err != nil {
			t.Fatal(err)
		}
	}
	store.backend = failingFor(t, "poison")
	repaired, err := store.backfillEmbeddings(context.Background(), 16)
	if repaired != 2 || err == nil {
		t.Fatalf("repaired=%d err=%v, want the two other records repaired", repaired, err)
	}
	if _, err := store.cachedQueryEmbedding("a question"); err != nil {
		t.Fatalf("a backfill failure stopped recall embeddings: %v", err)
	}
	// The failed record waits its turn instead of being tried every pass.
	if repaired, err := store.backfillEmbeddings(context.Background(), 16); repaired != 0 || err != nil {
		t.Fatalf("second pass: repaired=%d err=%v", repaired, err)
	}
	store.embeddingRetry = nil
	store.backend = failingFor(t, "nothing")
	if repaired, err := store.backfillEmbeddings(context.Background(), 16); repaired != 1 || err != nil {
		t.Fatalf("after the backend accepts it: repaired=%d err=%v", repaired, err)
	}
}

func TestExcerptPassFinishesOtherThreadsWhenOnePassageFails(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelRetrieval}}
	store, history, _ := newLevelTestStore(t, cfg)
	store.backend = failingFor(t, "poison")
	writeMemoryHistory(t, history, "a", SessionEntry{Sequence: 1, Role: "user", Content: "poison"})
	writeMemoryHistory(t, history, "b", SessionEntry{Sequence: 1, Role: "user", Content: "The invoice number is 4471."})
	stored, err := history.excerptPass(context.Background())
	if stored != 1 || err == nil {
		t.Fatalf("stored=%d err=%v", stored, err)
	}
	if got := activeByOrigin(store, MemoryOriginExcerpt); len(got) != 1 || got[0].Scope != "b" {
		t.Fatalf("excerpts = %+v", got)
	}
}

func TestReviewContinuesPastAThreadItCannotRead(t *testing.T) {
	_, history := newHistoryTestStore(t)
	writeMemoryHistory(t, history, "a", SessionEntry{Role: "user", Content: "unreachable"})
	writeMemoryHistory(t, history, "b", SessionEntry{Role: "user", Content: "readable"})
	if err := os.Chmod(filepath.Join(history.dir, "a.jsonl"), 0); err != nil {
		t.Fatal(err)
	}
	if os.Getuid() == 0 {
		t.Skip("root reads every file")
	}
	batch := readMemoryBatch(t, history, "50")
	if batch == nil || batch.ThreadID != "b" {
		t.Fatalf("batch = %+v, want thread b", batch)
	}
}
