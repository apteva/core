package core

import (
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
	"testing"
	"time"
)

func boolPtr(v bool) *bool { return &v }

// newLevelTestStore is a memory store with its history reader, driven by cfg.
func newLevelTestStore(t *testing.T, cfg *Config) (*MemoryStore, *memoryHistory, *ToolRegistry) {
	t.Helper()
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "history"), 0700); err != nil {
		t.Fatal(err)
	}
	store := &MemoryStore{path: filepath.Join(dir, "memory.jsonl"), byID: map[string]int{}}
	registry := NewToolRegistry("test")
	registerSystemTools(registry, store, cfg)
	return store, store.history, registry
}

func callMemoryTool(registry *ToolRegistry, thread, name string, args map[string]string) ToolResponse {
	resp, _ := registry.DispatchContext(withMemoryCaller(context.Background(), thread), name, args)
	return resp
}

func activeByOrigin(store *MemoryStore, origin string) []MemoryRecord {
	var out []MemoryRecord
	for _, r := range store.Active() {
		if memoryRecordOrigin(r) == origin {
			out = append(out, r)
		}
	}
	return out
}

func memoryToolNames(registry *ToolRegistry, system bool) map[string]bool {
	names := map[string]bool{}
	var allow map[string]bool
	if system {
		allow = map[string]bool{"memory_search": true, "review_history": true}
	}
	for _, tool := range registry.NativeTools(allow, nil, system) {
		names[tool.Name] = true
	}
	return names
}

func TestMemoryLevelsExpandToTheirSwitches(t *testing.T) {
	type want struct{ explicit, flush, excerpts, learner, recall, search bool }
	cases := []struct {
		name        string
		cfg         *MemoryConfig
		unconscious bool
		want        want
	}{
		{"no block keeps the old behaviour", nil, false, want{recall: true}},
		{"no block with the old learner flag", nil, true, want{recall: true, learner: true}},
		{"off", &MemoryConfig{Level: MemoryLevelOff}, false, want{}},
		{"notes", &MemoryConfig{Level: MemoryLevelNotes}, false, want{explicit: true, recall: true, search: true}},
		{"notes+flush", &MemoryConfig{Level: MemoryLevelNotesFlush}, false, want{explicit: true, flush: true, recall: true, search: true}},
		{"retrieval", &MemoryConfig{Level: MemoryLevelRetrieval}, false, want{explicit: true, flush: true, excerpts: true, recall: true, search: true}},
		{"learning", &MemoryConfig{Level: MemoryLevelLearning}, false, want{explicit: true, flush: true, excerpts: true, learner: true, recall: true, search: true}},
		{"the old flag still turns the learner on", &MemoryConfig{Level: MemoryLevelNotes}, true, want{explicit: true, learner: true, recall: true, search: true}},
		{"a switch overrides its level", &MemoryConfig{Level: MemoryLevelLearning, Write: &MemoryWriteConfig{Excerpts: boolPtr(false)}}, false, want{explicit: true, flush: true, learner: true, recall: true, search: true}},
		{"write.learner wins over the old flag", &MemoryConfig{Level: MemoryLevelNotes, Write: &MemoryWriteConfig{Learner: boolPtr(false)}}, true, want{explicit: true, recall: true, search: true}},
		{"a block with no level changes only what it names", &MemoryConfig{Read: &MemoryReadConfig{Search: boolPtr(true)}}, true, want{learner: true, recall: true, search: true}},
	}
	for _, c := range cases {
		got := resolveMemorySettings(c.cfg, c.unconscious)
		have := want{got.Explicit, got.Flush, got.Excerpts, got.Learner, got.Recall, got.Search}
		if have != c.want {
			t.Errorf("%s: got %+v, want %+v", c.name, have, c.want)
		}
		if got.Configured != (c.cfg != nil) {
			t.Errorf("%s: configured = %v", c.name, got.Configured)
		}
	}
	if s := resolveMemorySettings(&MemoryConfig{Level: MemoryLevelNotes}, false); s.Scope != MemoryScopeThread || s.Embeddings != MemoryEmbeddingsAuto {
		t.Fatalf("defaults: %+v", s)
	}
	for _, bad := range []*MemoryConfig{{Level: "smart"}, {Scope: "world"}, {Embeddings: "sometimes"}} {
		if validateMemoryConfig(bad) == nil {
			t.Errorf("accepted %+v", bad)
		}
	}
}

func TestMemoryConfigIsSavedAndReadBack(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	cfg := &Config{path: path, Directive: "d", Memory: &MemoryConfig{Level: MemoryLevelNotesFlush, Scope: MemoryScopeAgent, Write: &MemoryWriteConfig{Flush: boolPtr(false)}}}
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	loaded := &Config{path: path}
	if err := loaded.load(); err != nil {
		t.Fatal(err)
	}
	s := loaded.MemorySettings()
	if !s.Configured || !s.Explicit || s.Flush || s.Scope != MemoryScopeAgent {
		t.Fatalf("settings after reload: %+v", s)
	}
	if err := os.WriteFile(path, []byte(`{"directive":"d","memory":{"level":"genius"}}`), 0600); err != nil {
		t.Fatal(err)
	}
	if err := (&Config{path: path}).load(); err == nil {
		t.Fatal("an unknown level was loaded")
	}
}

func TestAgentMemoryToolsFollowTheLevel(t *testing.T) {
	cfg := &Config{}
	_, _, registry := newLevelTestStore(t, cfg)
	visible := func() (remember, forget, search bool) {
		names := memoryToolNames(registry, false)
		return names["remember"], names["forget"], names["memory_search"]
	}
	if r, f, s := visible(); r || f || s {
		t.Fatalf("with no memory block the agent got memory tools: %v %v %v", r, f, s)
	}
	if !memoryToolNames(registry, true)["memory_search"] {
		t.Fatal("the learner lost memory_search")
	}
	if names := memoryToolNames(registry, true); names["remember"] || names["forget"] {
		t.Fatal("the learner got the agent's write tools")
	}
	cfg.Memory = &MemoryConfig{Level: MemoryLevelNotes}
	if r, f, s := visible(); !r || !f || !s {
		t.Fatalf("notes level: %v %v %v", r, f, s)
	}
	if docs := registry.CoreDocs(true); !strings.Contains(docs, "remember —") || !strings.Contains(docs, "memory_search —") {
		t.Fatal("prompt docs do not list the memory tools at notes level")
	}
	cfg.Memory = &MemoryConfig{Level: MemoryLevelNotes, Read: &MemoryReadConfig{Search: boolPtr(false)}}
	if r, _, s := visible(); !r || s {
		t.Fatalf("search switched off alone: remember=%v search=%v", r, s)
	}
	cfg.Memory = &MemoryConfig{Level: MemoryLevelOff}
	if r, f, s := visible(); r || f || s {
		t.Fatalf("off level still shows tools: %v %v %v", r, f, s)
	}
	if docs := registry.CoreDocs(true); strings.Contains(docs, "remember —") {
		t.Fatal("prompt docs list remember at off level")
	}
	// A call that arrives anyway is refused, not executed.
	if resp := callMemoryTool(registry, "main", "remember", map[string]string{"content": "x"}); !resp.IsError {
		t.Fatal("remember ran while switched off")
	}
	if resp := callMemoryTool(registry, "main", "memory_search", map[string]string{"query": "x"}); !resp.IsError {
		t.Fatal("memory_search ran while switched off")
	}
}

func TestAgentRemembersSearchesAndForgetsItsOwnMemories(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotes}}
	store, _, registry := newLevelTestStore(t, cfg)

	resp := callMemoryTool(registry, "chat-a", "remember", map[string]string{"content": "The customer's warehouse is in Rotterdam.", "tags": "customer, logistics"})
	if resp.IsError || !strings.HasPrefix(resp.Text, "remembered: id=note-") {
		t.Fatalf("remember: %+v", resp)
	}
	id := strings.TrimPrefix(resp.Text, "remembered: id=")
	notes := activeByOrigin(store, MemoryOriginAgent)
	if len(notes) != 1 || notes[0].ID != id || notes[0].Scope != "chat-a" || len(notes[0].Tags) != 2 || notes[0].Weight != 0.7 {
		t.Fatalf("stored record: %+v", notes)
	}
	if !memoryFromSource(notes[0], "chat-a") {
		t.Fatal("the record does not name its source thread")
	}

	// Saying the same thing again is one record.
	if again := callMemoryTool(registry, "chat-a", "remember", map[string]string{"content": "the customer's   warehouse is in rotterdam."}); again.Text != "already remembered: id="+id {
		t.Fatalf("duplicate: %+v", again)
	}
	if store.Count() != 1 {
		t.Fatalf("count = %d", store.Count())
	}

	search := func(thread string) []map[string]any {
		t.Helper()
		resp := callMemoryTool(registry, thread, "memory_search", map[string]string{"query": "customer warehouse"})
		if resp.IsError {
			t.Fatal(resp.Text)
		}
		var body struct {
			Matches []map[string]any `json:"matches"`
		}
		if err := json.Unmarshal([]byte(resp.Text), &body); err != nil {
			t.Fatal(err)
		}
		return body.Matches
	}
	if got := search("chat-a"); len(got) != 1 || got[0]["id"] != id || got[0]["origin"] != MemoryOriginAgent {
		t.Fatalf("own search: %+v", got)
	}
	if got := search("chat-a"); got[0]["sources"] != nil || got[0]["scope"] != nil {
		t.Fatal("search shows provenance to the agent")
	}
	if got := search("chat-b"); len(got) != 0 {
		t.Fatalf("another thread sees a private note: %+v", got)
	}

	// Another thread can neither remove nor replace it.
	if resp := callMemoryTool(registry, "chat-b", "forget", map[string]string{"id": id, "reason": "not mine"}); !resp.IsError {
		t.Fatal("another thread forgot the note")
	}
	if resp := callMemoryTool(registry, "chat-b", "remember", map[string]string{"content": "Overwritten.", "replaces": id}); !resp.IsError {
		t.Fatal("another thread replaced the note")
	}

	// A correction supersedes the note and keeps its scope and origin.
	resp = callMemoryTool(registry, "chat-a", "remember", map[string]string{"content": "The customer's warehouse moved to Antwerp.", "replaces": id})
	if resp.IsError {
		t.Fatal(resp.Text)
	}
	notes = activeByOrigin(store, MemoryOriginAgent)
	if len(notes) != 1 || !strings.Contains(notes[0].Content, "Antwerp") || notes[0].Supersedes != id || notes[0].Scope != "chat-a" {
		t.Fatalf("after correction: %+v", notes)
	}

	if resp := callMemoryTool(registry, "chat-a", "forget", map[string]string{"id": notes[0].ID}); !resp.IsError {
		t.Fatal("forget without a reason")
	}
	if resp := callMemoryTool(registry, "chat-a", "forget", map[string]string{"id": notes[0].ID, "reason": "the customer left"}); resp.IsError {
		t.Fatal(resp.Text)
	}
	if store.Count() != 0 {
		t.Fatalf("count after forget = %d", store.Count())
	}
	// The fact can be saved again after it was forgotten.
	if resp := callMemoryTool(registry, "chat-a", "remember", map[string]string{"content": "The customer's warehouse moved to Antwerp."}); resp.IsError || store.Count() != 1 {
		t.Fatalf("re-remember: %+v count=%d", resp, store.Count())
	}
}

func TestAgentCannotChangeRecordsItDidNotWrite(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotes}, MemoryPolicy: MemoryPolicy{ExcludeThreads: []string{"private"}}, Threads: []PersistentThread{{ID: "unconscious", System: true}}}
	store, _, registry := newLevelTestStore(t, cfg)
	apiID, err := store.Remember("Operator note: invoices go out on the 1st.", nil, 0.9, MemoryMetadata{Origin: MemoryOriginAPI})
	if err != nil {
		t.Fatal(err)
	}
	learnedID, err := store.RememberWithID("learned-abc", "Lesson: retry the export once.", nil, 0.6, MemoryMetadata{Scope: "main", Origin: MemoryOriginLearner, Sources: []MemorySource{{ThreadID: "main", EntryID: "e1", Role: "user"}}})
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{apiID, learnedID} {
		if resp := callMemoryTool(registry, "main", "forget", map[string]string{"id": id, "reason": "cleanup"}); !resp.IsError {
			t.Fatalf("the agent forgot %s", id)
		}
		if resp := callMemoryTool(registry, "main", "remember", map[string]string{"content": "Replaced.", "replaces": id}); !resp.IsError {
			t.Fatalf("the agent replaced %s", id)
		}
	}
	if store.Count() != 2 {
		t.Fatalf("count = %d", store.Count())
	}
	// It can still read both.
	if resp := callMemoryTool(registry, "main", "memory_search", map[string]string{"query": "invoices export"}); !strings.Contains(resp.Text, apiID) || !strings.Contains(resp.Text, learnedID) {
		t.Fatalf("search: %s", resp.Text)
	}
	// Threads kept out of memory, and system threads, cannot save.
	for _, thread := range []string{"private", "unconscious"} {
		if resp := callMemoryTool(registry, thread, "remember", map[string]string{"content": "Should not be kept."}); !resp.IsError {
			t.Fatalf("%s saved a memory", thread)
		}
	}
	if resp, _ := registry.DispatchContext(context.Background(), "remember", map[string]string{"content": "No caller."}); !resp.IsError {
		t.Fatal("remember ran without a caller identity")
	}
	if store.Count() != 2 {
		t.Fatalf("count = %d", store.Count())
	}
}

func TestAgentScopeSharesNotesAcrossThreads(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotes, Scope: MemoryScopeAgent}}
	store, _, registry := newLevelTestStore(t, cfg)
	resp := callMemoryTool(registry, "chat-a", "remember", map[string]string{"content": "The office closes at 18:00."})
	if resp.IsError {
		t.Fatal(resp.Text)
	}
	id := strings.TrimPrefix(resp.Text, "remembered: id=")
	record := store.Active()[0]
	if record.Scope != "" {
		t.Fatalf("scope = %q", record.Scope)
	}
	if got := callMemoryTool(registry, "chat-b", "memory_search", map[string]string{"query": "office closes"}); !strings.Contains(got.Text, id) {
		t.Fatalf("shared note not found by another thread: %s", got.Text)
	}
	// Shared for reading; still only its author removes it.
	if resp := callMemoryTool(registry, "chat-b", "forget", map[string]string{"id": id, "reason": "x"}); !resp.IsError {
		t.Fatal("another thread forgot a shared note")
	}
	// Forgetting the source thread still removes it.
	if n, err := store.ForgetSource("chat-a", "privacy request"); err != nil || n != 1 || store.Count() != 0 {
		t.Fatalf("forget source: n=%d err=%v count=%d", n, err, store.Count())
	}
}

func TestRecordOriginIsKeptAndInferredForOldRecords(t *testing.T) {
	for id, want := range map[string]string{"learned-1": MemoryOriginLearner, "0193abc": MemoryOriginAPI} {
		if got := memoryRecordOrigin(MemoryRecord{ID: id}); got != want {
			t.Errorf("%s: %s", id, got)
		}
	}
	cfg := &Config{}
	store, history, _ := newLevelTestStore(t, cfg)
	writeMemoryHistory(t, history, "main", SessionEntry{Sequence: 1, Role: "user", Content: "I prefer short answers."})
	batch := readMemoryBatch(t, history, "50")
	if resp := history.remember(context.Background(), map[string]string{"content": "The user prefers short answers.", "source_ids": batch.Entries[0].Source.EntryID}); resp.IsError {
		t.Fatal(resp.Text)
	}
	learned := store.Active()[0]
	if learned.Origin != MemoryOriginLearner {
		t.Fatalf("learner origin = %q", learned.Origin)
	}
	replaced, err := store.Supersede(learned.ID, "The user prefers very short answers.", nil, 0.8, "sharper")
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range store.Active() {
		if r.ID == replaced && r.Origin != MemoryOriginLearner {
			t.Fatalf("supersede lost the origin: %q", r.Origin)
		}
	}
	// The origin survives a reload from disk.
	reloaded := &MemoryStore{path: store.path, byID: map[string]int{}}
	reloaded.load()
	if got := reloaded.Active(); len(got) != 1 || got[0].Origin != MemoryOriginLearner {
		t.Fatalf("after reload: %+v", got)
	}
}

func TestAPIMemoryLevelConfigStatusAndOrigin(t *testing.T) {
	t.Setenv("FIREWORKS_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OLLAMA_HOST", "")
	api, thinker := newTestAPI()
	dir := t.TempDir()
	thinker.config.path = filepath.Join(dir, "config.json")
	thinker.memory = &MemoryStore{path: filepath.Join(dir, "memory.jsonl"), byID: map[string]int{}}
	thinker.registry = NewToolRegistry("test")
	registerSystemTools(thinker.registry, thinker.memory, thinker.config)
	put := func(body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		api.config(w, httptest.NewRequest(http.MethodPut, "/config", strings.NewReader(body)))
		return w
	}
	status := func() map[string]any {
		w := httptest.NewRecorder()
		api.status(w, httptest.NewRequest(http.MethodGet, "/status", nil))
		var body struct {
			Memory map[string]any `json:"memory"`
		}
		if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
			t.Fatal(err)
		}
		return body.Memory
	}
	if got := status(); got["level"] != "legacy" || got["retrieval"] != "lexical only" {
		t.Fatalf("status before any level: %+v", got)
	}
	if w := put(`{"memory":{"level":"brilliant"}}`); w.Code != 400 {
		t.Fatalf("unknown level accepted: %d", w.Code)
	}
	if w := put(`{"memory":{"level":"retrieval","scope":"agent"}}`); w.Code != 200 {
		t.Fatal(w.Body.String())
	}
	if s := thinker.config.MemorySettings(); !s.Explicit || !s.Excerpts || s.Scope != MemoryScopeAgent {
		t.Fatalf("settings: %+v", s)
	}
	if !memoryToolNames(thinker.registry, false)["remember"] {
		t.Fatal("remember did not appear after the level change")
	}
	reloaded := &Config{path: thinker.config.path}
	if err := reloaded.load(); err != nil || reloaded.MemorySettings().Level != MemoryLevelRetrieval {
		t.Fatalf("level not saved: %v %+v", err, reloaded.MemorySettings())
	}
	if w := put(`{}`); w.Code != 200 || thinker.config.MemorySettings().Level != MemoryLevelRetrieval {
		t.Fatal("an update without a memory block changed the level")
	}

	// One record per writer that can be made here.
	w := httptest.NewRecorder()
	api.memoryUpsert(w, httptest.NewRequest(http.MethodPost, "/memory", strings.NewReader(`{"content":"Operator fact."}`)))
	if w.Code != 200 {
		t.Fatal(w.Body.String())
	}
	if resp := callMemoryTool(thinker.registry, "main", "remember", map[string]string{"content": "Agent fact."}); resp.IsError {
		t.Fatal(resp.Text)
	}
	got := status()
	records, _ := got["records"].(map[string]any)
	if got["level"] != MemoryLevelRetrieval || records[MemoryOriginAPI] != float64(1) || records[MemoryOriginAgent] != float64(1) {
		t.Fatalf("status: %+v", got)
	}
	notices, _ := json.Marshal(got["notices"])
	if !strings.Contains(string(notices), "no embedding backend") {
		t.Fatalf("status does not say excerpts cannot run without embeddings: %s", notices)
	}
	w = httptest.NewRecorder()
	api.memoryList(w, httptest.NewRequest(http.MethodGet, "/memory", nil))
	if body := w.Body.String(); !strings.Contains(body, `"origin":"api"`) || !strings.Contains(body, `"origin":"agent"`) {
		t.Fatalf("GET /memory lacks origins: %s", body)
	}
	w = httptest.NewRecorder()
	api.config(w, httptest.NewRequest(http.MethodGet, "/config", nil))
	if body := w.Body.String(); !strings.Contains(body, `"level":"retrieval"`) || !strings.Contains(body, `"memory_settings"`) {
		t.Fatalf("GET /config lacks the memory block: %s", body)
	}
}

// ---- flush -----------------------------------------------------------------

func newFlushTestThinker(t *testing.T, cfg *Config, provider LLMProvider) *Thinker {
	t.Helper()
	thinker := newTestThinker()
	t.Cleanup(thinker.Stop)
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "history"), 0700); err != nil {
		t.Fatal(err)
	}
	thinker.config = cfg
	thinker.provider = provider
	thinker.memory = &MemoryStore{path: filepath.Join(dir, "memory.jsonl"), byID: map[string]int{}}
	thinker.registry = NewToolRegistry("test")
	registerSystemTools(thinker.registry, thinker.memory, cfg)
	return thinker
}

func TestParseFlushedFacts(t *testing.T) {
	cases := map[string]int{
		`[]`: 0,
		`[{"content":"A."},{"content":"  "},{"content":"B.","tags":["x"]}]`: 2,
		"```json\n[{\"content\":\"A.\"}]\n```":                              1,
		`Here you go: [{"content":"A."}] done`:                              1,
		`nothing to keep`:                                                   0,
		`[{"content": broken`:                                               0,
	}
	for text, want := range cases {
		if got := len(parseFlushedFacts(text)); got != want {
			t.Errorf("%q: %d facts, want %d", text, got, want)
		}
	}
	var many []string
	for i := 0; i < memoryFlushMaxFacts+15; i++ {
		many = append(many, fmt.Sprintf(`{"content":"fact %d"}`, i))
	}
	if got := len(parseFlushedFacts("[" + strings.Join(many, ",") + "]")); got != memoryFlushMaxFacts {
		t.Fatalf("a flush is not bounded: %d", got)
	}
}

func TestFlushSavesFactsOnceAndOnlyWhenSwitchedOn(t *testing.T) {
	provider := &testCompactionProvider{response: `[{"content":"The user's company is called Northwind.","tags":["user","company"]},{"content":"Reports are due every Friday."}]`}
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotes}}
	thinker := newFlushTestThinker(t, cfg, provider)
	older := "## Message 1 (user)\nWe are Northwind. Reports are due every Friday."

	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	if provider.calls != 0 || thinker.memory.Count() != 0 {
		t.Fatalf("flush ran at notes level: calls=%d", provider.calls)
	}

	cfg.Memory = &MemoryConfig{Level: MemoryLevelNotesFlush}
	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	flushed := activeByOrigin(thinker.memory, MemoryOriginFlush)
	if provider.calls != 1 || len(flushed) != 2 {
		t.Fatalf("calls=%d flushed=%+v", provider.calls, flushed)
	}
	if flushed[0].Scope != "main" || !memoryFromSource(flushed[0], "main") || len(flushed[0].Tags) != 2 {
		t.Fatalf("flushed record: %+v", flushed[0])
	}
	if prompt := provider.prompts[0]; !strings.Contains(prompt[1].Content, "Northwind") || !strings.Contains(prompt[0].Content, "JSON array") {
		t.Fatal("the flush call did not get the older context and its instructions")
	}

	// The same older context compacted again adds nothing.
	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	if thinker.memory.Count() != 2 {
		t.Fatalf("a repeated flush duplicated records: %d", thinker.memory.Count())
	}

	// A fact the agent already saved itself is not saved again.
	if resp := callMemoryTool(thinker.registry, "main", "remember", map[string]string{"content": "The budget is 40k."}); resp.IsError {
		t.Fatal(resp.Text)
	}
	provider.response = `[{"content":"the budget is 40K."}]`
	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	if got := len(activeByOrigin(thinker.memory, MemoryOriginFlush)); got != 2 {
		t.Fatalf("flush repeated the agent's own note: %d", got)
	}

	// A model failure or nonsense leaves memory alone and does not panic.
	provider.err = fmt.Errorf("provider down")
	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	provider.err, provider.response = nil, "I could not find anything."
	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	if thinker.memory.Count() != 3 {
		t.Fatalf("count = %d", thinker.memory.Count())
	}

	// System threads and excluded threads are never flushed.
	calls := provider.calls
	thinker.systemThread = true
	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	thinker.systemThread = false
	cfg.MemoryPolicy = MemoryPolicy{ExcludeThreads: []string{"main"}}
	thinker.flushMemoryBeforeCompaction(context.Background(), provider, older)
	if provider.calls != calls {
		t.Fatal("flush ran for a system or excluded thread")
	}
}

func TestContextCompactionFlushesBeforeSummarising(t *testing.T) {
	provider := &testCompactionProvider{response: `[{"content":"The deploy window is Tuesday 22:00 UTC."}]`}
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotesFlush}}
	thinker := newFlushTestThinker(t, cfg, provider)
	for i := 0; i < contextPressureKeepRecent+6; i++ {
		thinker.messages = append(thinker.messages, Message{Role: "user", Content: fmt.Sprintf("message %d: the deploy window is Tuesday 22:00 UTC", i)})
	}
	result, err := thinker.semanticCompactContext("test")
	if err != nil {
		t.Fatal(err)
	}
	if provider.calls != 2 {
		t.Fatalf("calls = %d, want the flush then the summary", provider.calls)
	}
	if !strings.Contains(provider.prompts[0][0].Content, "JSON array") || strings.Contains(provider.prompts[1][0].Content, "JSON array") {
		t.Fatal("the flush did not run before the summary")
	}
	if got := activeByOrigin(thinker.memory, MemoryOriginFlush); len(got) != 1 || !strings.Contains(got[0].Content, "Tuesday 22:00") {
		t.Fatalf("flushed: %+v", got)
	}
	if result.summary == "" || result.summarizedCount == 0 {
		t.Fatalf("compaction result: %+v", result)
	}

	// With the flush off the compaction makes its one call as before.
	cfg.Memory = nil
	provider.calls = 0
	if _, err := thinker.semanticCompactContext("test"); err != nil || provider.calls != 1 {
		t.Fatalf("calls without flush = %d err=%v", provider.calls, err)
	}
}

// ---- excerpts --------------------------------------------------------------

// fakeEmbeddingServer answers like an Ollama embeddings endpoint. Texts that
// share a topic word get the same direction, so cosine similarity is 1 for
// them and 0 across topics.
func fakeEmbeddingServer(t *testing.T) (*embeddingBackend, *int) {
	t.Helper()
	var mu sync.Mutex
	calls := 0
	topics := []string{"lighthouse", "invoice", "kayak", "telescope"}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Prompt string `json:"prompt"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		mu.Lock()
		calls++
		mu.Unlock()
		vector := make([]float64, len(topics)+1)
		lower := strings.ToLower(body.Prompt)
		for i, topic := range topics {
			if strings.Contains(lower, topic) {
				vector[i] = 1
			}
		}
		vector[len(topics)] = 0.01
		_ = json.NewEncoder(w).Encode(map[string]any{"embedding": vector})
	}))
	t.Cleanup(server.Close)
	return &embeddingBackend{URL: server.URL, Model: "fake", Source: "ollama", Dim: len(topics) + 1}, &calls
}

func TestExcerptsStoreOnlyNewHistory(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelRetrieval}, Threads: []PersistentThread{{ID: "unconscious", System: true}}}
	store, history, _ := newLevelTestStore(t, cfg)
	backend, embedCalls := fakeEmbeddingServer(t)
	at := time.Date(2026, 11, 3, 10, 0, 0, 0, time.UTC)
	chat := []SessionEntry{
		{Sequence: 1, Timestamp: at, Role: "user", Content: "The lighthouse keeper's name is Odile."},
		{Sequence: 2, Timestamp: at, Role: "assistant", Content: "Noted, Odile keeps the lighthouse."},
		{Sequence: 3, Timestamp: at, Role: "tool_result", Content: "", ToolResults: []ToolResult{{CallID: "c1", ToolName: "lookup", Content: "lighthouse registry dump"}}},
	}
	writeMemoryHistory(t, history, "chat-a", chat...)
	writeMemoryHistory(t, history, "unconscious", SessionEntry{Sequence: 1, Role: "assistant", Content: "lighthouse internal review"})

	// No embedding backend: the writer does nothing and marks nothing seen.
	if n, err := history.excerptPass(context.Background()); n != 0 || err != nil || store.Count() != 0 {
		t.Fatalf("without embeddings: n=%d err=%v", n, err)
	}
	store.backend = backend

	n, err := history.excerptPass(context.Background())
	if err != nil || n != 1 {
		t.Fatalf("first pass: n=%d err=%v", n, err)
	}
	excerpts := activeByOrigin(store, MemoryOriginExcerpt)
	if len(excerpts) != 1 {
		t.Fatalf("excerpts: %+v", excerpts)
	}
	first := excerpts[0]
	if first.Scope != "chat-a" || first.Weight != memoryExcerptWeight || len(first.Embedding) == 0 || len(first.Sources) != 2 || !first.TS.Equal(at) {
		t.Fatalf("excerpt record: %+v", first)
	}
	if first.Content != "user: The lighthouse keeper's name is Odile.\n\nassistant: Noted, Odile keeps the lighthouse." {
		t.Fatalf("excerpt content: %q", first.Content)
	}
	if strings.Contains(first.Content, "registry dump") {
		t.Fatal("tool output was stored as conversation")
	}

	// Nothing new: no record, no embedding call, no rescan cost.
	before := *embedCalls
	if n, err := history.excerptPass(context.Background()); n != 0 || err != nil || *embedCalls != before {
		t.Fatalf("idle pass: n=%d err=%v embeds=%d", n, err, *embedCalls-before)
	}

	// Only what was added since is stored.
	chat = append(chat, SessionEntry{Sequence: 4, Timestamp: at.Add(time.Hour), Role: "user", Content: "My kayak is stored at the north dock."})
	writeMemoryHistory(t, history, "chat-a", chat...)
	if n, err := history.excerptPass(context.Background()); n != 1 || err != nil {
		t.Fatalf("second pass: n=%d err=%v", n, err)
	}
	excerpts = activeByOrigin(store, MemoryOriginExcerpt)
	if len(excerpts) != 2 || excerpts[1].Content != "user: My kayak is stored at the north dock." {
		t.Fatalf("after new history: %+v", excerpts)
	}

	// A restart keeps the checkpoint: a fresh reader stores nothing again.
	restarted := newMemoryHistory(store, cfg)
	if n, err := restarted.excerptPass(context.Background()); n != 0 || err != nil {
		t.Fatalf("after restart: n=%d err=%v", n, err)
	}
	// Even with the checkpoint lost, the same passages are recognised.
	if err := os.Remove(history.excerptStatePath()); err != nil {
		t.Fatal(err)
	}
	if _, err := newMemoryHistory(store, cfg).excerptPass(context.Background()); err != nil || len(activeByOrigin(store, MemoryOriginExcerpt)) != 2 {
		t.Fatalf("after losing the checkpoint: err=%v count=%d", err, len(activeByOrigin(store, MemoryOriginExcerpt)))
	}

	// Found by meaning, by the thread it came from only.
	if got := store.recallIndexed([]string{"where is the kayak"}, 5, "chat-a"); len(got) != 1 || !strings.Contains(got[0].Record.Content, "north dock") {
		t.Fatalf("recall for the source thread: %+v", got)
	}
	if got := store.recallIndexed([]string{"where is the kayak"}, 5, "chat-b"); len(got) != 0 {
		t.Fatal("an excerpt leaked to another thread")
	}
	// Forgetting the thread removes its excerpts and stops new ones.
	if _, err := store.ForgetSource("chat-a", "privacy request"); err != nil {
		t.Fatal(err)
	}
	chat = append(chat, SessionEntry{Sequence: 5, Role: "user", Content: "The telescope is in the attic."})
	writeMemoryHistory(t, history, "chat-a", chat...)
	if n, err := history.excerptPass(context.Background()); n != 0 || err != nil || len(activeByOrigin(store, MemoryOriginExcerpt)) != 0 {
		t.Fatalf("after forgetting the source: n=%d err=%v", n, err)
	}
}

func TestExcerptsRespectSwitchExclusionsAndEmbeddingFailures(t *testing.T) {
	cfg := &Config{Memory: &MemoryConfig{Level: MemoryLevelNotesFlush}, MemoryPolicy: MemoryPolicy{ExcludeThreads: []string{"private"}}}
	store, history, _ := newLevelTestStore(t, cfg)
	backend, _ := fakeEmbeddingServer(t)
	store.backend = backend
	writeMemoryHistory(t, history, "chat-a", SessionEntry{Sequence: 1, Role: "user", Content: "The invoice number is 4471."})
	writeMemoryHistory(t, history, "private", SessionEntry{Sequence: 1, Role: "user", Content: "The invoice is confidential."})

	if n, _ := history.excerptPass(context.Background()); n != 0 {
		t.Fatal("excerpts were stored below the retrieval level")
	}
	cfg.Memory = &MemoryConfig{Level: MemoryLevelRetrieval, Embeddings: MemoryEmbeddingsOff}
	store.embeddingsOff.Store(true)
	if n, _ := history.excerptPass(context.Background()); n != 0 {
		t.Fatal("excerpts were stored with embeddings switched off")
	}
	store.embeddingsOff.Store(false)

	// A failing backend stores nothing and leaves the history to be read again.
	store.backend = &embeddingBackend{URL: "http://127.0.0.1:1/none", Model: "fake", Source: "ollama"}
	if n, err := history.excerptPass(context.Background()); n != 0 || err == nil {
		t.Fatalf("failing backend: n=%d err=%v", n, err)
	}
	store.backend = backend
	// The failure does not pause the calls recall makes, but a pause another
	// caller started is respected.
	if store.embeddingPaused() {
		t.Fatal("a background writer paused recall's embedding calls")
	}
	store.embeddingRetryAt = time.Now().Add(time.Minute)
	if n, err := history.excerptPass(context.Background()); n != 0 || !errors.Is(err, errEmbeddingPaused) {
		t.Fatalf("during the pause: n=%d err=%v", n, err)
	}
	endEmbeddingPause(store)
	n, err := history.excerptPass(context.Background())
	if n != 1 || err != nil {
		t.Fatalf("after the backend came back: n=%d err=%v", n, err)
	}
	if got := activeByOrigin(store, MemoryOriginExcerpt); len(got) != 1 || got[0].Scope != "chat-a" {
		t.Fatalf("excluded thread was stored: %+v", got)
	}
}

func TestExcerptPassagesAndLimit(t *testing.T) {
	long := strings.Repeat("kayak ", memoryExcerptChars/3)
	entries := []historyMemoryEntry{
		{Source: MemorySource{ThreadID: "t", EntryID: "1", Role: "user"}, Content: strings.Repeat("a", 900)},
		{Source: MemorySource{ThreadID: "t", EntryID: "2", Role: "assistant"}, Content: strings.Repeat("b", 900)},
		{Source: MemorySource{ThreadID: "t", EntryID: "3", Role: "user"}, Content: long},
		{Source: MemorySource{ThreadID: "t", EntryID: "4", Role: "assistant"}, Content: "short"},
	}
	passages := buildExcerptPassages(entries)
	var rebuilt strings.Builder
	for _, p := range passages {
		if len(p.text) > memoryExcerptChars {
			t.Fatalf("passage of %d chars", len(p.text))
		}
		if len(p.sources) == 0 {
			t.Fatal("passage without a source")
		}
		rebuilt.WriteString(p.text)
	}
	if len(passages) < 4 || !strings.Contains(rebuilt.String(), "assistant: short") || strings.Count(rebuilt.String(), "kayak") != memoryExcerptChars/3 {
		t.Fatalf("passages lost or merged text: %d passages", len(passages))
	}

	store := &MemoryStore{path: filepath.Join(t.TempDir(), "memory.jsonl"), byID: map[string]int{}}
	note, err := store.Remember("A curated note.", nil, 0.7, MemoryMetadata{Origin: MemoryOriginAgent})
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 6; i++ {
		if err := store.append(MemoryRecord{ID: fmt.Sprintf("excerpt-%d", i), TS: time.Now().UTC(), Content: fmt.Sprintf("user: passage %d", i), Origin: MemoryOriginExcerpt, Scope: "t"}); err != nil {
			t.Fatal(err)
		}
	}
	if err := store.trimExcerpts(4); err != nil {
		t.Fatal(err)
	}
	left := activeByOrigin(store, MemoryOriginExcerpt)
	if len(left) != 4 || left[0].ID != "excerpt-2" {
		t.Fatalf("the oldest excerpts were not the ones dropped: %+v", left)
	}
	if got := activeByOrigin(store, MemoryOriginAgent); len(got) != 1 || got[0].ID != note {
		t.Fatal("trimming excerpts removed a note")
	}
}

func TestRecallLeavesOutExcerptsStillInContext(t *testing.T) {
	record := MemoryRecord{Origin: MemoryOriginExcerpt, Content: "user: Where is the kayak?\n\nassistant: At the north dock."}
	live := []Message{
		{Role: "system", Content: "sys"},
		{Role: "user", Content: "Where is the kayak?"},
		{Role: "assistant", Content: "At the north dock."},
	}
	if !excerptShownIn(record, live) {
		t.Fatal("an excerpt fully in context was not recognised")
	}
	if excerptShownIn(record, live[:2]) {
		t.Fatal("an excerpt only half in context was treated as shown")
	}
	if excerptShownIn(MemoryRecord{Origin: MemoryOriginAgent, Content: record.Content}, live) {
		t.Fatal("a note was treated as an excerpt")
	}
	if excerptShownIn(record, []Message{{Role: "user", Content: "Where is the kayak?", RequestContext: true}, live[2]}) {
		t.Fatal("request context counted as conversation")
	}

	store := &MemoryStore{path: filepath.Join(t.TempDir(), "memory.jsonl"), byID: map[string]int{}}
	for i, content := range []string{record.Content, "user: The kayak paddle is in the shed."} {
		if err := store.append(MemoryRecord{ID: fmt.Sprintf("excerpt-%d", i), TS: time.Now().UTC(), Content: content, Weight: memoryExcerptWeight, Origin: MemoryOriginExcerpt, Scope: "main"}); err != nil {
			t.Fatal(err)
		}
	}
	shown := func(r MemoryRecord) bool { return excerptShownIn(r, live) }
	got := store.recallIndexedExcept([]string{"kayak"}, 1, shown, "main")
	if len(got) != 1 || got[0].Record.ID != "excerpt-1" {
		t.Fatalf("the shown excerpt took the place of the next one: %+v", got)
	}
	if all := store.recallIndexed([]string{"kayak"}, 5, "main"); len(all) != 2 {
		t.Fatalf("plain recall: %d", len(all))
	}
}

func TestNotesRankAboveExcerptsWithTheSameMatch(t *testing.T) {
	store := &MemoryStore{path: filepath.Join(t.TempDir(), "memory.jsonl"), byID: map[string]int{}}
	now := time.Now().UTC()
	if err := store.append(MemoryRecord{ID: "excerpt-1", TS: now, Content: "user: the telescope lens is 80mm", Weight: memoryExcerptWeight, Origin: MemoryOriginExcerpt, Scope: "main"}); err != nil {
		t.Fatal(err)
	}
	if _, err := store.RememberWithID("note-1", "The telescope lens is 80mm.", nil, 0, MemoryMetadata{Scope: "main", Origin: MemoryOriginAgent}); err != nil {
		t.Fatal(err)
	}
	got := store.recallIndexed([]string{"telescope lens"}, 5, "main")
	if len(got) != 2 || got[0].Record.ID != "note-1" {
		t.Fatalf("ranking: %+v", got)
	}
}
