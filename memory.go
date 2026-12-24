package core

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Memory v2 — append-only journal, unconscious-only writer, automatic
// relevance injection into main's per-turn context.
//
// Each line in memory.jsonl is a MemoryRecord. There are two kinds of
// records:
//
//   1. Memory records — a typed memory the unconscious decided to keep.
//      Carry Content / Tags / Weight / Embedding. Optional Supersedes
//      pointing at the id of an older memory this one replaces.
//
//   2. Tombstone records — sparse marker that a memory was dropped or
//      explicitly superseded. Carry Tombstone=true + IDTarget + Reason.
//      Tombstone records never carry content; the only data they store
//      is "id X is no longer active, here is why".
//
// At read time the store reconstructs the "active" set: every memory
// record whose id is NOT the IDTarget of a tombstone AND is NOT pointed
// at by another record's Supersedes.
//
// Writes only ever append. Records that are no longer active are removed
// by compaction (memory_compact.go), which rewrites the file to the active
// records plus the forget markers when the store opens and whenever the
// dead records outnumber the live ones.
//
// The runtime owns id, ts, embedding, supersede linkage, and tombstone
// shape. The LLM (unconscious thread) owns content, tags, and weight —
// no fixed `subject` or `type` schema. Tags are free-form; the LLM
// decides what dimensions matter.

const (
	memoryFile      = "memory.jsonl"
	legacyMemoryBak = "memory.jsonl.legacy.bak"

	// Automatic recall is request context, not a bulk memory export. Keep the
	// selected records useful and bounded; full records remain in the journal
	// and explicit memory search remains unchanged.
	automaticMemoryRecallMaxRecords = 5
	automaticMemoryRecallMaxChars   = 48 * 1024
	automaticMemoryRecallMinSignal  = 0.20
	memoryRecallSkipSizeLimit       = "size_limit"
	memoryRecallSkipBelowThreshold  = "below_relevance_threshold"

	// Default decay half-life: a memory's effective weight halves
	// every this many days unless reinforced. 90 days = a memory
	// from 6 months ago contributes 1/4 of its original weight.
	memoryHalfLifeDays = 90.0

	// Below this cosine score, embedding similarity is usually background
	// correlation rather than useful recall evidence.
	minEmbeddingRecallSimilarity = 0.20

	// The journal is rewritten without its dead records once there are at
	// least this many of them and at least as many as live records, so the
	// file stays within about twice the size of what it holds.
	memoryCompactMinDead = 32
)

// errMemoryDisabled — no embedding backend configured. Callers that
// produce per-iteration noise (RAG indexing, recall) short-circuit on
// this rather than logging.
var errMemoryDisabled = errors.New("memory disabled — no embedding backend configured")

// embeddingBackend captures everything embed() needs to call out to a
// concrete embeddings provider. Picked once at MemoryStore creation
// based on which env vars are set; never changes for the lifetime of
// the store. nil means "memory is disabled" — embed() short-circuits.
type embeddingBackend struct {
	URL    string
	Model  string
	APIKey string
	Header string
	Dim    int
	Source string
}

// detectEmbeddingBackend picks the embedding provider based on env.
// Order: Fireworks → OpenAI → Ollama. Returns nil when nothing is
// available — memory then runs in lexical-only mode (FTS-style scoring
// over content + tags), no embedding API calls made.
func detectEmbeddingBackend() *embeddingBackend {
	if k := os.Getenv("FIREWORKS_API_KEY"); k != "" {
		return &embeddingBackend{
			URL:    "https://api.fireworks.ai/inference/v1/embeddings",
			Model:  "nomic-ai/nomic-embed-text-v1.5",
			APIKey: k, Header: "Bearer", Dim: 768, Source: "fireworks",
		}
	}
	if k := os.Getenv("OPENAI_API_KEY"); k != "" {
		return &embeddingBackend{
			URL:    "https://api.openai.com/v1/embeddings",
			Model:  "text-embedding-3-small",
			APIKey: k, Header: "Bearer", Dim: 1536, Source: "openai",
		}
	}
	if h := os.Getenv("OLLAMA_HOST"); h != "" {
		model := strings.TrimSpace(os.Getenv("OLLAMA_EMBED_MODEL"))
		if model == "" {
			model = "nomic-embed-text"
		}
		dim := 768
		if raw := strings.TrimSpace(os.Getenv("OLLAMA_EMBED_DIM")); raw != "" {
			if parsed, err := strconv.Atoi(raw); err == nil && parsed > 0 {
				dim = parsed
			}
		}
		return &embeddingBackend{
			URL:    strings.TrimRight(h, "/") + "/api/embeddings",
			Model:  model,
			APIKey: "", Header: "", Dim: dim, Source: "ollama",
		}
	}
	return nil
}

// MemoryRecord is one line in memory.jsonl. Either a memory or a
// tombstone — never both.
type MemoryRecord struct {
	ID              string         `json:"id"`
	TS              time.Time      `json:"ts"`
	Content         string         `json:"content,omitempty"`
	Tags            []string       `json:"tags,omitempty"`
	Weight          float64        `json:"weight,omitempty"`
	Supersedes      string         `json:"supersedes,omitempty"`
	Root            string         `json:"root,omitempty"` // first id of the chain of replacements this record ends; survives compaction
	Embedding       []float64      `json:"embedding,omitempty"`
	Scope           string         `json:"scope,omitempty"` // empty = agent-wide (legacy); otherwise exact source thread
	Sources         []MemorySource `json:"sources,omitempty"`
	Origin          string         `json:"origin,omitempty"`           // which writer made it: api, agent, flush, excerpt, learner
	ForgottenThread string         `json:"forgotten_thread,omitempty"` // durable ingestion deny marker, not a memory

	// Tombstone bits.
	Tombstone bool   `json:"tombstone,omitempty"`
	IDTarget  string `json:"id_target,omitempty"`
	Reason    string `json:"reason,omitempty"`
}

// IsTombstone reports whether this record is a tombstone marker.
func (r MemoryRecord) IsTombstone() bool { return r.Tombstone }

// MemoryStore is the in-process journal owner. It appends to the journal,
// compacts it, and rebuilds the active set on load.
type MemoryStore struct {
	embeddingsOff    atomic.Bool // config memory.embeddings=off: keep the backend, don't use it for memory
	history          *memoryHistory
	normalized       map[string]string
	embeddingMu      sync.Mutex
	embeddingCache   map[[32]byte]embeddingCacheEntry
	embeddingRetryAt time.Time
	unembeddable     map[[32]byte]bool // content the backend refused; not retried in this process
	embeddingDim     atomic.Int64      // vector length the backend last returned
	mu               sync.RWMutex
	records          []MemoryRecord            // what the journal file holds, in order
	byID             map[string]int            // id → index in records
	roots            map[string]bool           // Root of every held record; nil until first needed
	forgotten        map[string]bool           // threads with a forget marker; nil until first needed
	compactHold      int                       // after a failed compaction: dead count to wait for
	unreadable       [][]byte                  // journal lines load could not use; saved aside before a rewrite
	keptDrops        int                       // tombstones a compaction kept (see compactLocked)
	embeddingRetry   map[string]embeddingRetry // backfill failures by record id, under embeddingMu
	active           map[string]MemoryRecord
	activeOrder      []string
	lexical          map[string]map[string]int
	postings         map[string]map[string]bool
	generation       uint64            // increments whenever what any thread can recall changes
	sharedGeneration uint64            // changes every thread can see
	scopeGeneration  map[string]uint64 // changes only one thread can see
	backend          *embeddingBackend // nil → no embeddings, lexical-only
	path             string
}

// NewMemoryStore opens (or creates) memory.jsonl at the cwd, picks
// an embedding backend from env, runs the legacy-format migration if
// needed, and returns a ready store. apiKey is kept for backward-
// compat as a forced Fireworks key when env-based detection finds
// nothing — passing "" defers entirely to env.
func NewMemoryStore(apiKey string) *MemoryStore {
	backend := detectEmbeddingBackend()
	if backend == nil && apiKey != "" {
		backend = &embeddingBackend{
			URL:    "https://api.fireworks.ai/inference/v1/embeddings",
			Model:  "nomic-ai/nomic-embed-text-v1.5",
			APIKey: apiKey, Header: "Bearer", Dim: 768, Source: "fireworks (param)",
		}
	}
	ms := &MemoryStore{
		backend: backend,
		path:    memoryFile,
		byID:    map[string]int{},
		active:  map[string]MemoryRecord{},
	}
	if backend == nil {
		logMsg("MEMORY", "embeddings disabled — lexical-only retrieval (set FIREWORKS_API_KEY / OPENAI_API_KEY / OLLAMA_HOST to enable embeddings)")
	} else {
		logMsg("MEMORY", fmt.Sprintf("embeddings via %s (model=%s dim=%d)", backend.Source, backend.Model, backend.Dim))
	}
	ms.migrateLegacyIfNeeded()
	ms.load()
	ms.compactAfterLoad()
	return ms
}

// Enabled reports whether embeddings are available. Lexical scoring
// still works either way; callers that ONLY need embeddings (RAG
// tool indexing in api.go / thinker.go) check this to short-circuit.
func (ms *MemoryStore) Enabled() bool { return ms.backend != nil }

// useEmbeddings reports whether memory records and recall queries are
// embedded. False with no backend, or when the agent's config turns them off.
func (ms *MemoryStore) useEmbeddings() bool {
	return ms != nil && ms.backend != nil && !ms.embeddingsOff.Load()
}

// migrateLegacyIfNeeded looks at the first record on disk; if it has
// the old shape (`text` field, no `id` field), the whole file is
// treated as legacy and migrated in one shot:
//  1. Copy memory.jsonl → memory.jsonl.legacy.bak
//  2. Re-read each legacy entry, write a fresh new-format record
//     with id=ULID, ts=original time, content=text, tags=["legacy",
//     "migrated"], weight=0.5, supersedes="".
//  3. Embeddings on legacy entries are preserved when their dim
//     matches the current backend; otherwise dropped (will recompute
//     on first recall if/when backend changes).
//
// One-shot, idempotent: after migration the file has only new-format
// records, the legacy bak stays for forensic reference.
func (ms *MemoryStore) migrateLegacyIfNeeded() {
	data, err := os.ReadFile(ms.path)
	if err != nil || len(data) == 0 {
		return
	}
	// Peek first non-empty line.
	lines := bytes.Split(data, []byte("\n"))
	var first []byte
	for _, l := range lines {
		if len(bytes.TrimSpace(l)) > 0 {
			first = l
			break
		}
	}
	if first == nil {
		return
	}
	var probe map[string]any
	if err := json.Unmarshal(first, &probe); err != nil {
		return
	}
	// Heuristic: legacy records have `text`, lack `id`. Tombstones
	// or new memories always have `id`.
	if _, hasText := probe["text"]; !hasText {
		return
	}
	if _, hasID := probe["id"]; hasID {
		return
	}

	// It's the legacy format. Keep a copy first, build the whole new journal
	// in memory, then swap it in with one rename: the original file is never
	// missing and never half-written.
	if err := atomicWriteFile(filepath.Join(filepath.Dir(ms.path), legacyMemoryBak), data, 0600); err != nil {
		logMsg("MEMORY", fmt.Sprintf("legacy backup failed: %v — leaving file as-is", err))
		return
	}
	logMsg("MEMORY", "migrating legacy memory.jsonl → new journal format (backup at memory.jsonl.legacy.bak)")

	var payload bytes.Buffer
	enc := json.NewEncoder(&payload)
	migrated, skipped := 0, 0
	scanner := bufio.NewScanner(bytes.NewReader(data))
	scanner.Buffer(make([]byte, 64*1024), 32<<20)
	for scanner.Scan() {
		if len(bytes.TrimSpace(scanner.Bytes())) == 0 {
			continue
		}
		var legacy struct {
			Text      string    `json:"text"`
			Time      time.Time `json:"time"`
			Embedding []float64 `json:"embedding"`
		}
		// One unreadable line costs that line only; it stays in the backup.
		if err := json.Unmarshal(scanner.Bytes(), &legacy); err != nil {
			skipped++
			continue
		}
		if legacy.Text == "" {
			continue
		}
		rec := MemoryRecord{
			ID:      newULID(),
			TS:      legacy.Time,
			Content: legacy.Text,
			Tags:    []string{"legacy", "migrated"},
			Weight:  0.5,
		}
		if rec.TS.IsZero() {
			rec.TS = time.Now().UTC()
		}
		// Preserve embedding if the dimension matches the current backend.
		if ms.backend != nil && len(legacy.Embedding) == ms.backend.Dim {
			rec.Embedding = legacy.Embedding
		}
		if err := enc.Encode(&rec); err != nil {
			skipped++
			continue
		}
		migrated++
	}
	if err := scanner.Err(); err != nil {
		logMsg("MEMORY", fmt.Sprintf("legacy migration could not read the file: %v — leaving file as-is", err))
		return
	}
	if err := atomicWriteFile(ms.path, payload.Bytes(), 0600); err != nil {
		logMsg("MEMORY", fmt.Sprintf("legacy migration could not write the new journal: %v — leaving file as-is", err))
		return
	}
	logMsg("MEMORY", fmt.Sprintf("migration: %d legacy entries → new format, %d unreadable lines left in the backup", migrated, skipped))
}

// load reads memory.jsonl into ms.records in insertion order and
// builds the byID index. Records with mismatched embedding dim against
// the active backend keep their embedding (recall just won't use it
// for cosine — falls back to lexical match for those entries).
func (ms *MemoryStore) load() {
	data, err := os.ReadFile(ms.path)
	if err != nil {
		return
	}
	for i, line := range bytes.Split(data, []byte("\n")) {
		if len(bytes.TrimSpace(line)) == 0 {
			continue
		}
		var rec MemoryRecord
		err := json.Unmarshal(line, &rec)
		if err == nil && rec.ID == "" {
			err = errors.New("no id")
		}
		if err != nil {
			// One bad line costs that line only. It is kept so that a
			// compaction does not erase it.
			logMsg("MEMORY", fmt.Sprintf("skipping unreadable journal line %d (%d bytes): %v", i+1, len(line), err))
			ms.unreadable = append(ms.unreadable, append([]byte(nil), line...))
			continue
		}
		ms.records = append(ms.records, rec)
		ms.byID[rec.ID] = len(ms.records) - 1
	}
	ms.rebuildActiveLocked()
	logMsg("MEMORY", fmt.Sprintf("loaded %d records (%d active)", len(ms.records), ms.activeCount()))
}

// activeCount counts active (non-tombstoned, non-superseded) memories.
// Caller holds ms.mu.RLock() OR is within a write-locked section.
func (ms *MemoryStore) activeCount() int {
	ms.ensureActiveLocked()
	return len(ms.active)
}

func (ms *MemoryStore) ensureActiveLocked() {
	if ms.active == nil {
		ms.rebuildActiveLocked()
	}
}

func (ms *MemoryStore) rebuildActiveLocked() {
	ms.normalized = map[string]string{}
	ms.lexical = map[string]map[string]int{}
	ms.postings = map[string]map[string]bool{}
	ms.active = make(map[string]MemoryRecord)
	ms.activeOrder = nil
	for _, rec := range ms.records {
		ms.applyActiveRecordLocked(rec)
	}
}

func (ms *MemoryStore) applyActiveRecordLocked(rec MemoryRecord) {
	if rec.ForgottenThread != "" {
		// The marker is sufficient on replay even if a crash truncated the
		// following audit tombstones.
		for id, active := range ms.active {
			if memoryFromSource(active, rec.ForgottenThread) {
				ms.removeActiveLocked(id)
			}
		}
		return
	}
	if rec.Tombstone {
		ms.removeActiveLocked(rec.IDTarget)
		return
	}
	if rec.Supersedes != "" {
		ms.removeActiveLocked(rec.Supersedes)
	}
	if _, exists := ms.active[rec.ID]; !exists {
		ms.activeOrder = append(ms.activeOrder, rec.ID)
	}
	ms.unindexLocked(rec.ID)
	ms.active[rec.ID] = rec
	ms.indexLocked(rec)
}

func (ms *MemoryStore) removeActiveLocked(id string) {
	if id == "" {
		return
	}
	if _, exists := ms.active[id]; !exists {
		return
	}
	ms.unindexLocked(id)
	delete(ms.active, id)
	for i, activeID := range ms.activeOrder {
		if activeID == id {
			ms.activeOrder = append(ms.activeOrder[:i], ms.activeOrder[i+1:]...)
			break
		}
	}
}

// Active returns the current active memories — everything not
// tombstoned and not superseded by a newer record. Returned slice is
// a copy; callers can mutate / sort freely.
func (ms *MemoryStore) Active() []MemoryRecord {
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	// Stores loaded/created through public constructors always have this
	// index. The nil case is only possible in legacy test literals.
	if ms.active == nil {
		ms.mu.RUnlock()
		ms.mu.Lock()
		ms.ensureActiveLocked()
		ms.mu.Unlock()
		ms.mu.RLock()
	}
	out := make([]MemoryRecord, 0, len(ms.active))
	for _, id := range ms.activeOrder {
		if rec, ok := ms.active[id]; ok {
			rec.Sources = append([]MemorySource(nil), rec.Sources...)
			out = append(out, rec)
		}
	}
	return out
}

// Count returns the number of currently-active memories. Used by
// telemetry and the unconscious's directive ("you have N memories").
func (ms *MemoryStore) Count() int {
	ms.mu.RLock()
	if ms.active != nil {
		n := len(ms.active)
		ms.mu.RUnlock()
		return n
	}
	ms.mu.RUnlock()
	ms.mu.Lock()
	defer ms.mu.Unlock()
	ms.ensureActiveLocked()
	return len(ms.active)
}

// Generation identifies the current in-process memory view across all
// threads. It moves whenever what any thread can recall changes.
func (ms *MemoryStore) Generation() uint64 {
	if ms == nil {
		return 0
	}
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	return ms.generation
}

// GenerationFor identifies what one thread can recall. Threads use it to keep
// one retrieval snapshot across internal continuations while still noticing a
// memory written by another thread. A record only one other thread can see
// does not move it.
func (ms *MemoryStore) GenerationFor(thread string) uint64 {
	if ms == nil {
		return 0
	}
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	return ms.sharedGeneration + ms.scopeGeneration[thread]
}

// touchLocked records that what a scope can recall changed. An empty scope is
// every thread.
func (ms *MemoryStore) touchLocked(scope string) {
	ms.generation++
	if scope == "" {
		ms.sharedGeneration++
		return
	}
	if ms.scopeGeneration == nil {
		ms.scopeGeneration = map[string]uint64{}
	}
	ms.scopeGeneration[scope]++
}

// touchForRecordLocked moves the generation of every thread whose recall the
// record changes. It runs before the record is applied, so a tombstone can
// still see what it removes.
func (ms *MemoryStore) touchForRecordLocked(rec MemoryRecord) {
	switch {
	case rec.ForgottenThread != "":
		// Removes records from that source whatever their scope.
		ms.touchLocked("")
	case rec.Tombstone:
		if target, ok := ms.active[rec.IDTarget]; ok {
			ms.touchLocked(target.Scope)
		}
	default:
		if old, ok := ms.active[rec.Supersedes]; ok && old.Scope != rec.Scope {
			ms.touchLocked(old.Scope)
		}
		// A new excerpt only repeats what its own thread just said, and that
		// thread still has those words in front of it. It is read at the
		// thread's next wake like any other record.
		if rec.Origin == MemoryOriginExcerpt && rec.Supersedes == "" {
			return
		}
		ms.touchLocked(rec.Scope)
	}
}

// All returns every record in insertion order, including tombstones
// and superseded entries. Used by the dashboard memory panel for
// debugging / audit.
func (ms *MemoryStore) All() []MemoryRecord {
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	out := make([]MemoryRecord, len(ms.records))
	copy(out, ms.records)
	for i := range out {
		out[i].Sources = append([]MemorySource(nil), out[i].Sources...)
	}
	return out
}

// append writes a record to disk and updates in-memory state. Caller
// must NOT hold ms.mu — append takes it.
func (ms *MemoryStore) append(rec MemoryRecord) error {
	return ms.appendRecords(rec)
}

func (ms *MemoryStore) appendRecords(records ...MemoryRecord) error {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	return ms.appendRecordsLocked(records...)
}

func (ms *MemoryStore) appendRecordsLocked(records ...MemoryRecord) error {
	for _, rec := range records {
		if !rec.Tombstone && rec.ForgottenThread == "" {
			if ms.forgottenLocked(rec.Scope) {
				return fmt.Errorf("memory source has been forgotten")
			}
			for _, source := range rec.Sources {
				if ms.forgottenLocked(source.ThreadID) {
					return fmt.Errorf("memory source has been forgotten")
				}
			}
		}
	}
	var payload bytes.Buffer
	enc := json.NewEncoder(&payload)
	for i := range records {
		if err := enc.Encode(&records[i]); err != nil {
			return err
		}
	}
	if err := appendJournalBytes(ms.path, payload.Bytes()); err != nil {
		return err
	}
	ms.ensureActiveLocked()
	if ms.byID == nil {
		ms.byID = map[string]int{}
	}
	for _, rec := range records {
		// The same record written again only carries a repaired embedding.
		if current, ok := ms.active[rec.ID]; !ok || rec.Tombstone || current.Content != rec.Content {
			ms.touchForRecordLocked(rec)
		}
		ms.holdRecordLocked(rec)
		ms.applyActiveRecordLocked(rec)
	}
	ms.compactIfDueLocked()
	return nil
}

// holdRecordLocked adds one journal record to the in-memory copy of the file.
func (ms *MemoryStore) holdRecordLocked(rec MemoryRecord) {
	ms.records = append(ms.records, rec)
	if rec.ID != "" {
		ms.byID[rec.ID] = len(ms.records) - 1
	}
	if rec.Root != "" && ms.roots != nil {
		ms.roots[rec.Root] = true
	}
	if rec.ForgottenThread != "" && ms.forgotten != nil {
		ms.forgotten[rec.ForgottenThread] = true
	}
}

// errMemoryNotActive is returned when a write names a record that another
// writer has replaced or removed in the meantime.
var errMemoryNotActive = errors.New("memory is no longer active")

func memoryWeight(weight float64) float64 {
	if weight <= 0 {
		return 0.7
	}
	if weight > 1 {
		return 1
	}
	return weight
}

// Remember writes a fresh memory and returns its id. weight defaults to
// 0.7 if zero. tags may be nil. Embedding is computed when a backend is
// configured; on failure the record is still written without an
// embedding (lexical recall continues to work) and repaired later by
// backfillEmbeddings.
func (ms *MemoryStore) Remember(content string, tags []string, weight float64, metadata ...MemoryMetadata) (string, error) {
	return ms.RememberContext(context.Background(), content, tags, weight, metadata...)
}

// RememberContext is Remember bounded by the caller's context.
func (ms *MemoryStore) RememberContext(ctx context.Context, content string, tags []string, weight float64, metadata ...MemoryMetadata) (string, error) {
	if strings.TrimSpace(content) == "" {
		return "", errors.New("memory_remember: content required")
	}
	rec := newMemoryRecord(newULID(), content, tags, weight, metadata)
	rec.Embedding = ms.recordEmbedding(ctx, content)
	if err := ms.append(rec); err != nil {
		return "", err
	}
	logMsg("MEMORY", fmt.Sprintf("remember: id=%s w=%.2f tags=%v len=%d", rec.ID, rec.Weight, rec.Tags, len(content)))
	return rec.ID, nil
}

func newMemoryRecord(id, content string, tags []string, weight float64, metadata []MemoryMetadata) MemoryRecord {
	rec := MemoryRecord{ID: id, TS: time.Now().UTC(), Content: content, Tags: tags, Weight: memoryWeight(weight)}
	if len(metadata) > 0 {
		rec.Scope, rec.Sources = metadata[0].Scope, append([]MemorySource(nil), metadata[0].Sources...)
		rec.Origin = metadata[0].Origin
	}
	return rec
}

// RememberWithID is Remember with a caller-supplied id instead of a
// freshly-minted ULID. Required for deterministic platform-managed
// records, where re-pushing the same source upserts rather than creating
// a duplicate row.
//
// Errors if id is empty (use Remember) or if the id is already known
// (callers that want replace-or-insert use Upsert). Refusing silent
// overwrite keeps one record per id.
func (ms *MemoryStore) RememberWithID(id, content string, tags []string, weight float64, metadata ...MemoryMetadata) (string, error) {
	return ms.RememberWithIDContext(context.Background(), id, content, tags, weight, metadata...)
}

// RememberWithIDContext is RememberWithID bounded by the caller's context.
func (ms *MemoryStore) RememberWithIDContext(ctx context.Context, id, content string, tags []string, weight float64, metadata ...MemoryMetadata) (string, error) {
	if strings.TrimSpace(id) == "" {
		return "", errors.New("memory_remember: id required (use Remember for autogen)")
	}
	if strings.TrimSpace(content) == "" {
		return "", errors.New("memory_remember: content required")
	}
	exists := fmt.Errorf("memory_remember: id %q already exists (use Supersede to replace)", id)
	if ms.HasID(id) {
		return "", exists
	}
	rec := newMemoryRecord(id, content, tags, weight, metadata)
	rec.Embedding = ms.recordEmbedding(ctx, content)
	// The embedding call ran without the lock, so another writer may have
	// used this id since the first check.
	ms.mu.Lock()
	if ms.knownLocked(id) {
		ms.mu.Unlock()
		return "", exists
	}
	err := ms.appendRecordsLocked(rec)
	ms.mu.Unlock()
	if err != nil {
		return "", err
	}
	logMsg("MEMORY", fmt.Sprintf("remember-with-id: id=%s w=%.2f tags=%v len=%d", rec.ID, rec.Weight, rec.Tags, len(content)))
	return rec.ID, nil
}

// knownLocked reports whether an id names a record the journal holds or the
// first record of a chain an active record ended.
func (ms *MemoryStore) knownLocked(id string) bool {
	if _, ok := ms.byID[id]; ok {
		return true
	}
	if ms.roots != nil {
		return ms.roots[id]
	}
	for _, rec := range ms.records {
		if rec.Root == id || rec.keptDrop() && rec.IDTarget == id {
			return true
		}
	}
	return false
}

// HasID reports whether an id is known: a record the journal still holds
// (active, tombstoned, or superseded) or the first id of a chain of
// replacements whose latest record is still held. Compaction keeps the ids
// that Core derives from a record's content and forgets the ids of other
// records that were removed without a replacement.
func (ms *MemoryStore) HasID(id string) bool {
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	return ms.knownLocked(id)
}

// ActiveByID returns the active record with exactly this id.
func (ms *MemoryStore) ActiveByID(id string) (MemoryRecord, bool) {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	ms.ensureActiveLocked()
	rec, ok := ms.active[id]
	rec.Sources = append([]MemorySource(nil), rec.Sources...)
	return rec, ok
}

// UpsertTargetID returns the active record that should be superseded
// when a caller upserts a deterministic id. The first push writes the
// deterministic id itself. Later pushes create replacement records with
// generated ids, so a repeated push of the original id must supersede the
// latest active replacement, not the already-dead original. With no active
// record left in the chain it returns the id itself.
func (ms *MemoryStore) UpsertTargetID(id string) (string, bool) {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	if !ms.knownLocked(id) {
		return "", false
	}
	if target, ok := ms.activeTargetLocked(id); ok {
		return target, true
	}
	return id, true
}

// activeTargetLocked finds the active record an id stands for: the record
// itself, or the latest replacement in its chain.
func (ms *MemoryStore) activeTargetLocked(id string) (string, bool) {
	ms.ensureActiveLocked()
	if _, ok := ms.active[id]; ok {
		return id, true
	}
	for _, activeID := range ms.activeOrder {
		r, ok := ms.active[activeID]
		if ok && (r.Root == id || ms.supersedesLocked(r.ID, id)) {
			return r.ID, true
		}
	}
	return "", false
}

func (ms *MemoryStore) supersedesLocked(candidateID, targetID string) bool {
	seen := map[string]bool{}
	for candidateID != "" && !seen[candidateID] {
		seen[candidateID] = true
		idx, ok := ms.byID[candidateID]
		if !ok {
			return false
		}
		parent := ms.records[idx].Supersedes
		if parent == targetID || ms.records[idx].Root == targetID {
			return true
		}
		candidateID = parent
	}
	return false
}

// replacementRecord builds the record that takes the place of old. It keeps
// old's scope, sources and origin unless metadata says otherwise.
func replacementRecord(old MemoryRecord, content string, tags []string, weight float64, metadata []MemoryMetadata) MemoryRecord {
	rec := MemoryRecord{
		ID:         newULID(),
		TS:         time.Now().UTC(),
		Content:    content,
		Tags:       tags,
		Weight:     memoryWeight(weight),
		Supersedes: old.ID,
		Scope:      old.Scope,
		Sources:    append([]MemorySource(nil), old.Sources...),
		Origin:     old.Origin,
	}
	if len(metadata) > 0 {
		if metadata[0].Origin != "" {
			rec.Origin = metadata[0].Origin
		}
		rec.Scope = metadata[0].Scope
		rec.Sources = mergeMemorySources(rec.Sources, metadata[0].Sources)
	}
	// API-created scoped memories may have no transcript provenance. Publishing
	// one must still retain its original scope as lineage for source forgetting.
	if old.Scope != "" && !memoryFromSource(rec, old.Scope) {
		rec.Sources = append(rec.Sources, MemorySource{ThreadID: old.Scope, EntryID: "memory:" + old.ID, Role: "memory"})
	}
	return rec
}

// replaceLocked writes rec in place of the active record old, with the
// tombstone that says why. Both lines are appended in one write.
func (ms *MemoryStore) replaceLocked(old, rec MemoryRecord, reason string) error {
	rec.Root = ms.rootLocked(rec)
	tomb := MemoryRecord{
		ID:        newULID(),
		TS:        time.Now().UTC(),
		Tombstone: true,
		IDTarget:  old.ID,
		Reason:    "superseded by " + rec.ID + ": " + reason,
	}
	return ms.appendRecordsLocked(rec, tomb)
}

// Supersede writes a NEW memory and a tombstone for oldID, linking
// them via the new record's Supersedes field. Both records are
// appended atomically (one after the other, no other writer in
// between because we hold the lock for both). Returns the new id.
//
// oldID must name an active record when the write happens. If another
// writer replaced or removed it first, the call fails with
// errMemoryNotActive and writes nothing, so one record never ends up with
// two active replacements.
func (ms *MemoryStore) Supersede(oldID, content string, tags []string, weight float64, reason string, metadata ...MemoryMetadata) (string, error) {
	return ms.SupersedeContext(context.Background(), oldID, content, tags, weight, reason, metadata...)
}

// SupersedeContext is Supersede bounded by the caller's context.
func (ms *MemoryStore) SupersedeContext(ctx context.Context, oldID, content string, tags []string, weight float64, reason string, metadata ...MemoryMetadata) (string, error) {
	if oldID == "" {
		return "", errors.New("memory_supersede: old_id required")
	}
	if strings.TrimSpace(content) == "" {
		return "", errors.New("memory_supersede: content required")
	}
	if reason == "" {
		return "", errors.New("memory_supersede: reason required")
	}
	old, ok := ms.ActiveByID(oldID)
	if !ok {
		return "", ms.inactiveError("memory_supersede", oldID)
	}
	newRec := replacementRecord(old, content, tags, weight, metadata)
	newRec.Embedding = ms.recordEmbedding(ctx, content)
	// The embedding call ran without the lock: check again that nobody
	// replaced or removed the old record in the meantime.
	ms.mu.Lock()
	ms.ensureActiveLocked()
	if _, still := ms.active[oldID]; !still {
		ms.mu.Unlock()
		return "", ms.inactiveError("memory_supersede", oldID)
	}
	err := ms.replaceLocked(old, newRec, reason)
	ms.mu.Unlock()
	if err != nil {
		return "", err
	}
	logMsg("MEMORY", fmt.Sprintf("supersede: %s → %s (%s)", oldID, newRec.ID, reason))
	return newRec.ID, nil
}

func (ms *MemoryStore) inactiveError(op, id string) error {
	if !ms.HasID(id) {
		return fmt.Errorf("%s: id %q not found", op, id)
	}
	return fmt.Errorf("%s: id %q: %w", op, id, errMemoryNotActive)
}

// Upsert writes content under a caller-chosen id: it replaces the active
// record that id stands for, or inserts a new record when there is none. The
// decision and the write happen under one lock, so two pushes of the same id
// cannot both insert or both replace the same record.
//
// It returns the id written and, when a record was replaced, that record's
// id. replace is the metadata for a replacement (none keeps the old record's
// scope and origin); insert is the metadata for a new record.
func (ms *MemoryStore) Upsert(ctx context.Context, id, content string, tags []string, weight float64, reason string, replace []MemoryMetadata, insert MemoryMetadata) (newID, replaced string, err error) {
	if strings.TrimSpace(id) == "" {
		return "", "", errors.New("memory_upsert: id required")
	}
	if strings.TrimSpace(content) == "" {
		return "", "", errors.New("memory_upsert: content required")
	}
	if reason == "" {
		return "", "", errors.New("memory_upsert: reason required")
	}
	embedding := ms.recordEmbedding(ctx, content)
	ms.mu.Lock()
	defer ms.mu.Unlock()
	if target, ok := ms.activeTargetLocked(id); ok {
		old := ms.active[target]
		rec := replacementRecord(old, content, tags, weight, replace)
		rec.Embedding = embedding
		if err := ms.replaceLocked(old, rec, reason); err != nil {
			return "", "", err
		}
		logMsg("MEMORY", fmt.Sprintf("upsert: %s → %s (%s)", target, rec.ID, reason))
		return rec.ID, target, nil
	}
	rec := newMemoryRecord(id, content, tags, weight, []MemoryMetadata{insert})
	if ms.knownLocked(id) {
		// The id was used before and nothing of its chain is active: the
		// record is wanted again. It gets a new id and stays linked to the
		// old one, so the next push of the same id finds it.
		rec.ID = newULID()
		rec.Supersedes = id
		rec.Root = ms.rootLocked(rec)
		if index, held := ms.byID[id]; held && !ms.records[index].Tombstone && len(replace) == 0 {
			rec.Scope, rec.Origin = ms.records[index].Scope, ms.records[index].Origin
			rec.Sources = append([]MemorySource(nil), ms.records[index].Sources...)
		}
	}
	rec.Embedding = embedding
	if err := ms.appendRecordsLocked(rec); err != nil {
		return "", "", err
	}
	logMsg("MEMORY", fmt.Sprintf("upsert: inserted %s w=%.2f tags=%v len=%d", rec.ID, rec.Weight, rec.Tags, len(content)))
	return rec.ID, "", nil
}

// Drop tombstones a memory by id. reason is required. Dropping a known
// record that is no longer active writes nothing.
func (ms *MemoryStore) Drop(id, reason string) error {
	if id == "" {
		return errors.New("memory_drop: id required")
	}
	if reason == "" {
		return errors.New("memory_drop: reason required")
	}
	ms.mu.Lock()
	defer ms.mu.Unlock()
	ms.ensureActiveLocked()
	if _, active := ms.active[id]; !active {
		if ms.knownLocked(id) {
			return nil
		}
		return fmt.Errorf("memory_drop: id %q not found", id)
	}
	tomb := MemoryRecord{
		ID:        newULID(),
		TS:        time.Now().UTC(),
		Tombstone: true,
		IDTarget:  id,
		Reason:    reason,
	}
	if err := ms.appendRecordsLocked(tomb); err != nil {
		return err
	}
	logMsg("MEMORY", fmt.Sprintf("drop: %s (%s)", id, reason))
	return nil
}

// Search returns active memories matching the query. Embedding-based
// when a backend is configured, lexical (BM25-ish over content + tags)
// otherwise. Used by the unconscious's memory_search tool to look up
// existing memories before deciding remember vs supersede.
func (ms *MemoryStore) Search(query string, limit int) []MemoryRecord {
	if limit <= 0 {
		limit = 10
	}
	scored := ms.scoreActive(query, scoreOpts{useEmbedding: ms.useEmbeddings()})
	if len(scored) > limit {
		scored = scored[:limit]
	}
	out := make([]MemoryRecord, len(scored))
	for i, s := range scored {
		out[i] = s.rec
	}
	return out
}

// Recall returns the top-N active memories scored by relevance to the
// given query context — multi-factor: cosine × weight × decay, with a
// lexical fallback when no embedding backend.
//
// Used by buildDynamicTurnContext for auto-injection at every turn. N
// is typically 3–5 with a token-budget cap applied by the caller.
func (ms *MemoryStore) Recall(query string, n int) []MemoryRecord {
	matches := ms.RecallMatches(query, n)
	out := make([]MemoryRecord, len(matches))
	for i, match := range matches {
		out[i] = match.Record
	}
	return out
}

// MemoryRecallMatch retains scoring metadata for request telemetry. All
// records intentionally share one path regardless of their free-form tags.
type MemoryRecallMatch struct {
	Record MemoryRecord
	Score  float64
	Signal float64
}

// MemoryRecallSkip records why a ranked automatic-recall candidate was not
// included in the bounded request context. Content stays out of telemetry;
// callers only need the record identity, rank metadata, rendered size, and
// deterministic reason.
type MemoryRecallSkip struct {
	Match      MemoryRecallMatch
	Reason     string
	EntryChars int
}

// RecallMatches is Recall with score metadata and content deduplication.
func (ms *MemoryStore) RecallMatches(query string, n int) []MemoryRecallMatch {
	return ms.RecallMatchesForContexts([]string{query}, n)
}

// RecallMatchesForContexts ranks memories against each independent piece of
// the thread's effective context (for example its standing directive and its
// current external input). Scores are combined per record instead of joining
// the texts into one long query, which would dilute a strong match from either
// source. A record relevant to both contexts ranks above one relevant to only
// one, while the normal record limit and content deduplication still apply.
func (ms *MemoryStore) RecallMatchesForContexts(queries []string, n int) []MemoryRecallMatch {
	return ms.recallIndexed(queries, n)
}

type scoreOpts struct {
	thread       *string
	useEmbedding bool
}

type scoredRec struct {
	rec    MemoryRecord
	score  float64
	signal float64
}

// scoreActive ranks all currently-active memories by relevance to a
// query. Returns sorted descending. Caller-defined options control
// whether embeddings are used. Age decay always applies, as it does in
// automatic recall, so both read paths rank a record the same way.
//
// Scoring formula:
//
//	score = signal(query, content+tags) * weight * decay(age)
//
// where signal is cosine similarity if we have an embedding backend
// AND the record has an embedding of the matching dim, otherwise
// lexical token-overlap similarity. Weight and decay are no-ops if
// not applicable (weight < 0 → treated as 0; no embedding → fall back
// to lexical for that record alone).
func (ms *MemoryStore) scoreActive(query string, opts scoreOpts) []scoredRec {
	if strings.TrimSpace(query) == "" {
		return nil
	}

	var queryEmb []float64
	if opts.useEmbedding && ms.useEmbeddings() {
		if emb, err := ms.cachedQueryEmbedding(query); err == nil {
			queryEmb = emb
		}
	}
	ms.mu.Lock()
	ms.ensureActiveLocked()
	if ms.lexical == nil {
		ms.lexical = map[string]map[string]int{}
		ms.postings = map[string]map[string]bool{}
		for _, r := range ms.active {
			ms.indexLocked(r)
		}
	}
	ms.mu.Unlock()
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	queryTokenSets := recallQueryTokenSets(query)
	now := time.Now().UTC()

	candidates := map[string]bool{}
	if queryEmb != nil {
		for id := range ms.active {
			candidates[id] = true
		}
	} else {
		for _, tokens := range queryTokenSets {
			for token := range tokens {
				for id := range ms.postings[token] {
					candidates[id] = true
				}
			}
		}
	}
	out := make([]scoredRec, 0, len(candidates))
	for id := range candidates {
		r := ms.active[id]
		if opts.thread != nil && !memoryVisible(r, *opts.thread) {
			continue
		}
		// Signal: prefer embedding cosine when both sides have one
		// of matching dim; fall back to lexical otherwise.
		var signal float64
		usedEmbedding := queryEmb != nil && len(r.Embedding) == len(queryEmb)
		if usedEmbedding {
			signal = cosineSimilarity(queryEmb, r.Embedding)
			if signal < 0 {
				signal = 0
			}
		} else {
			signal = lexicalTokenScore(queryTokenSets, ms.lexical[r.ID])
		}
		if signal <= 0 || (usedEmbedding && signal < minEmbeddingRecallSimilarity) {
			continue
		}

		// Weight floor at 0.05 so a memory with weight=0 doesn't
		// disappear entirely — the LLM's weight=0 might mean "low
		// importance" rather than "delete". Tombstone is the
		// disappearance mechanism.
		w := r.Weight
		if w <= 0 {
			w = 0.05
		}

		ageDays := now.Sub(r.TS).Hours() / 24.0
		decay := math.Pow(0.5, ageDays/memoryHalfLifeDays)

		out = append(out, scoredRec{
			rec:    r,
			score:  signal * w * decay,
			signal: signal,
		})
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].score == out[j].score {
			return out[i].rec.ID < out[j].rec.ID
		}
		return out[i].score > out[j].score
	})
	return out
}

// BuildContext renders a slice of memories as the dynamic-context
// [memories] block. Header is explicit about provenance so the LLM
// reads these as memories, not current statements — that's the
// structural defense against the fabricated-approvals failure mode.
func (ms *MemoryStore) BuildContext(records []MemoryRecord) string {
	if len(records) == 0 {
		return ""
	}
	var buf bytes.Buffer
	buf.WriteString("[memories — surfaced because they may be relevant; check the dates, do not treat as the user's current input]\n")
	for _, r := range records {
		buf.WriteString(renderMemoryContextEntry(r))
	}
	return buf.String()
}

// BuildAutomaticRecallContext filters and renders the ranked matches used by
// the automatic per-cycle memory injection. It keeps whole records whenever
// possible so procedural guidance is not silently cut in half. Only an
// individually oversized first record is deterministically excerpted.
func (ms *MemoryStore) BuildAutomaticRecallContext(matches []MemoryRecallMatch) ([]MemoryRecallMatch, string) {
	selected, _, context := ms.BuildAutomaticRecallContextDetailed(matches)
	return selected, context
}

// BuildAutomaticRecallContextDetailed is BuildAutomaticRecallContext plus the
// ranked candidates excluded by the relevance or total-size bounds. The
// detailed path lets request telemetry explain omissions without exposing
// memory content or changing the compact public helper.
func (ms *MemoryStore) BuildAutomaticRecallContextDetailed(matches []MemoryRecallMatch) ([]MemoryRecallMatch, []MemoryRecallSkip, string) {
	if len(matches) == 0 {
		return nil, nil, ""
	}
	const header = "[memories — surfaced because they may be relevant; check the dates, do not treat as the user's current input]\n"
	selected := make([]MemoryRecallMatch, 0, len(matches))
	skipped := make([]MemoryRecallSkip, 0, len(matches))
	used := len(header)
	for _, match := range matches {
		entry := renderMemoryContextEntry(match.Record)
		if match.Signal < automaticMemoryRecallMinSignal {
			skipped = append(skipped, MemoryRecallSkip{Match: match, Reason: memoryRecallSkipBelowThreshold, EntryChars: len(entry)})
			continue
		}
		if used+len(entry) <= automaticMemoryRecallMaxChars {
			selected = append(selected, match)
			used += len(entry)
			continue
		}
		if len(selected) > 0 {
			skipped = append(skipped, MemoryRecallSkip{Match: match, Reason: memoryRecallSkipSizeLimit, EntryChars: len(entry)})
			continue
		}

		// A single record can exceed the whole automatic-recall budget. Keep
		// a deterministic head/tail excerpt rather than letting one memory
		// make every model request unbounded.
		bounded := match
		overhead := len(renderMemoryContextEntry(MemoryRecord{
			TS: match.Record.TS, Tags: match.Record.Tags, Weight: match.Record.Weight,
		}))
		available := automaticMemoryRecallMaxChars - len(header) - overhead
		bounded.Record.Content = boundedMemoryContent(match.Record.Content, available)
		entry = renderMemoryContextEntry(bounded.Record)
		selected = append(selected, bounded)
		used += len(entry)
	}
	if len(selected) == 0 {
		return nil, skipped, ""
	}
	records := make([]MemoryRecord, len(selected))
	for i, match := range selected {
		records[i] = match.Record
	}
	return selected, skipped, ms.BuildContext(records)
}

func renderMemoryContextEntry(r MemoryRecord) string {
	tagStr := ""
	if len(r.Tags) > 0 {
		tags := append([]string(nil), r.Tags...)
		sort.Strings(tags)
		tagStr = " [" + strings.Join(tags, ",") + "]"
	}
	return fmt.Sprintf("- (remembered %s, w=%.2f)%s %s\n",
		r.TS.UTC().Format("2006-01-02"), r.Weight, tagStr, r.Content)
}

func boundedMemoryContent(content string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(content) <= maxBytes {
		return content
	}
	marker := "\n... [memory content bounded by core] ...\n"
	if len(marker) >= maxBytes {
		return validToolResultPrefix(content, maxBytes)
	}
	available := maxBytes - len(marker)
	head := available * 3 / 4
	tail := available - head
	return validToolResultPrefix(content, head) + marker + validToolResultSuffix(content, tail)
}

type embeddingRequest struct {
	Model string `json:"model"`
	Input string `json:"input"`
}

type embeddingResponse struct {
	Data []struct {
		Embedding []float64 `json:"embedding"`
	} `json:"data"`
}

type ollamaEmbeddingRequest struct {
	Model  string `json:"model"`
	Prompt string `json:"prompt"`
}

type ollamaEmbeddingResponse struct {
	Embedding []float64 `json:"embedding"`
}

// One client for every embedding call, so connections are reused. The
// timeout bounds a call whose caller set no deadline of its own.
var memoryEmbeddingClient = &http.Client{Timeout: 10 * time.Second}

// embeddingRefusal is the backend answering that it will not embed this
// input (too long, malformed). The backend itself is working.
type embeddingRefusal struct {
	status  int
	backend string
	body    string
}

func (e *embeddingRefusal) Error() string {
	return fmt.Sprintf("embedding API error %d (backend=%s): %s", e.status, e.backend, e.body)
}

// embed makes one call to the embedding backend. Memory code calls
// embedGuarded instead, which adds the shared failure pause.
func (ms *MemoryStore) embed(ctx context.Context, text string) ([]float64, error) {
	if ms.backend == nil {
		return nil, errMemoryDisabled
	}
	b := ms.backend
	var reqBody []byte
	if b.Source == "ollama" {
		reqBody, _ = json.Marshal(ollamaEmbeddingRequest{Model: b.Model, Prompt: text})
	} else {
		reqBody, _ = json.Marshal(embeddingRequest{Model: b.Model, Input: text})
	}

	req, err := http.NewRequestWithContext(ctx, "POST", b.URL, bytes.NewReader(reqBody))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if b.Header != "" && b.APIKey != "" {
		req.Header.Set("Authorization", b.Header+" "+b.APIKey)
	}

	resp, err := memoryEmbeddingClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		switch resp.StatusCode {
		case http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusUnprocessableEntity:
			return nil, &embeddingRefusal{status: resp.StatusCode, backend: b.Source, body: string(body)}
		}
		return nil, fmt.Errorf("embedding API error %d (backend=%s): %s", resp.StatusCode, b.Source, string(body))
	}
	if b.Source == "ollama" {
		var ollama ollamaEmbeddingResponse
		if err := json.NewDecoder(resp.Body).Decode(&ollama); err != nil {
			return nil, err
		}
		if len(ollama.Embedding) == 0 {
			return nil, errors.New("no embedding returned (ollama)")
		}
		return ollama.Embedding, nil
	}
	var result embeddingResponse
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return nil, err
	}
	if len(result.Data) == 0 || len(result.Data[0].Embedding) == 0 {
		return nil, errors.New("no embedding returned")
	}
	return result.Data[0].Embedding, nil
}

func cosineSimilarity(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	denom := math.Sqrt(normA) * math.Sqrt(normB)
	if denom == 0 {
		return 0
	}
	return dot / denom
}

// tokenize lowercases + splits on non-alphanumerics. Used by the
// lexical-fallback scorer when no embedding backend is configured.
// Cheap; we don't need linguistic correctness, just consistent
// matching between query and content.
func tokenize(s string) map[string]int {
	out := map[string]int{}
	cur := strings.Builder{}
	flush := func() {
		if cur.Len() == 0 {
			return
		}
		w := strings.ToLower(cur.String())
		out[w]++
		cur.Reset()
	}
	for _, r := range s {
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') {
			cur.WriteRune(r)
		} else {
			flush()
		}
	}
	flush()
	return out
}

// recallQueryTokenSets retains both the complete context and its logical
// lines/sentences. A standing directive often contains several independent
// responsibilities; scoring only the complete text can dilute a strong local
// match below the recall threshold. Segmenting is lexical-only and local: an
// embedding backend still receives one request per independent context.
func recallQueryTokenSets(query string) []map[string]int {
	var sets []map[string]int
	seen := make(map[string]struct{})
	add := func(text string, minTokenCount int) {
		tokens := meaningfulMemoryTokens(tokenize(text))
		tokenCount := 0
		for _, count := range tokens {
			tokenCount += count
		}
		if tokenCount < minTokenCount {
			return
		}
		keys := make([]string, 0, len(tokens))
		for token := range tokens {
			keys = append(keys, token)
		}
		sort.Strings(keys)
		var signature strings.Builder
		for _, token := range keys {
			fmt.Fprintf(&signature, "%s:%d;", token, tokens[token])
		}
		if _, duplicate := seen[signature.String()]; duplicate {
			return
		}
		seen[signature.String()] = struct{}{}
		sets = append(sets, tokens)
	}
	add(query, 1)
	for _, segment := range strings.FieldsFunc(query, func(r rune) bool {
		switch r {
		case '\n', '\r', '.', '?', '!', ';':
			return true
		default:
			return false
		}
	}) {
		// Ignore structural headings and terse generic fragments. The full
		// query remains available, so genuinely short requests still work.
		add(segment, 3)
	}
	return sets
}

// lexicalScore is the no-embeddings fallback. It counts the share of tokens
// from the strongest complete-context or logical-segment match that occur in
// the record's content + tags. Range [0, 1].
func lexicalScore(queryTokenSets []map[string]int, r MemoryRecord) float64 {
	if len(queryTokenSets) == 0 {
		return 0
	}
	doc := r.Content
	if len(r.Tags) > 0 {
		doc += " " + strings.Join(r.Tags, " ")
	}
	docTokens := tokenize(doc)
	return lexicalTokenScore(queryTokenSets, docTokens)
}

func lexicalTokenScore(queryTokenSets []map[string]int, docTokens map[string]int) float64 {
	best := 0.0
	for _, queryTokens := range queryTokenSets {
		hits := 0
		total := 0
		for q, qcount := range queryTokens {
			total += qcount
			if dc, ok := docTokens[q]; ok {
				if dc < qcount {
					hits += dc
				} else {
					hits += qcount
				}
			}
		}
		if total > 0 {
			score := float64(hits) / float64(total)
			if score > best {
				best = score
			}
		}
	}
	return best
}

var memoryRecallStopwords = map[string]struct{}{
	"a": {}, "an": {}, "and": {}, "are": {}, "as": {}, "at": {}, "be": {}, "been": {},
	"but": {}, "by": {}, "do": {}, "for": {}, "from": {}, "had": {}, "has": {}, "have": {},
	"he": {}, "her": {}, "his": {}, "i": {}, "if": {}, "in": {}, "is": {}, "it": {}, "its": {},
	"me": {}, "my": {}, "of": {}, "on": {}, "or": {}, "our": {}, "she": {}, "that": {}, "the": {},
	"their": {}, "them": {}, "they": {}, "this": {}, "to": {}, "was": {}, "we": {}, "were": {},
	"what": {}, "when": {}, "where": {}, "which": {}, "who": {}, "will": {}, "with": {}, "you": {},
	"your": {},
}

func meaningfulMemoryTokens(tokens map[string]int) map[string]int {
	filtered := make(map[string]int, len(tokens))
	for token, count := range tokens {
		if len(token) < 3 {
			continue
		}
		if _, stopword := memoryRecallStopwords[token]; stopword {
			continue
		}
		filtered[token] = count
	}
	return filtered
}

func normalizeMemoryContent(content string) string {
	return strings.ToLower(strings.Join(strings.Fields(content), " "))
}

// newULID returns a sortable, globally-unique id. We don't pull in a
// ULID library — a hex-encoded 64-bit timestamp + 64-bit random gives
// us the same monotonic-by-time + collision-free properties for our
// volume. Format: <hex_ts><hex_rand> = 32 chars total.
func newULID() string {
	ts := time.Now().UTC().UnixNano()
	var rnd [8]byte
	_, _ = rand.Read(rnd[:])
	return fmt.Sprintf("%016x%s", ts, hex.EncodeToString(rnd[:]))
}

func formatAge(d time.Duration) string {
	switch {
	case d < time.Minute:
		return fmt.Sprintf("%ds", int(d.Seconds()))
	case d < time.Hour:
		return fmt.Sprintf("%dm", int(d.Minutes()))
	case d < 24*time.Hour:
		return fmt.Sprintf("%dh", int(d.Hours()))
	default:
		return fmt.Sprintf("%dd", int(d.Hours()/24))
	}
}

// Reset commits an empty journal before invalidating every in-memory view.
func (ms *MemoryStore) Reset() error {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	// Clearing learned facts must not revoke source-forgetting privacy policy.
	var retained []MemoryRecord
	var payload bytes.Buffer
	for _, rec := range ms.records {
		if rec.ForgottenThread != "" {
			retained = append(retained, rec)
			if err := json.NewEncoder(&payload).Encode(rec); err != nil {
				return err
			}
		}
	}
	if err := atomicWriteFile(ms.path, payload.Bytes(), 0600); err != nil {
		return err
	}
	// Lines set aside from an earlier journal are memories too.
	if err := os.Remove(ms.unreadablePath()); err != nil && !os.IsNotExist(err) {
		return err
	}
	ms.unreadable = nil
	ms.records = retained
	ms.byID = map[string]int{}
	for i, rec := range retained {
		ms.byID[rec.ID] = i
	}
	ms.active = map[string]MemoryRecord{}
	ms.activeOrder = nil
	ms.lexical = nil
	ms.postings = nil
	ms.normalized = nil
	ms.embeddingMu.Lock()
	ms.embeddingCache = nil
	ms.embeddingRetryAt = time.Time{}
	ms.unembeddable = nil
	ms.embeddingRetry = nil
	ms.embeddingMu.Unlock()
	ms.indexJournalLocked()
	ms.compactHold = 0
	ms.touchLocked("")
	return nil
}

func (ms *MemoryStore) indexLocked(rec MemoryRecord) {
	if ms.normalized == nil {
		ms.normalized = map[string]string{}
	}
	ms.normalized[rec.ID] = normalizeMemoryContent(rec.Content)
	if ms.lexical == nil {
		ms.lexical = map[string]map[string]int{}
		ms.postings = map[string]map[string]bool{}
	}
	tokens := tokenize(rec.Content + " " + strings.Join(rec.Tags, " "))
	ms.lexical[rec.ID] = tokens
	for token := range tokens {
		if ms.postings[token] == nil {
			ms.postings[token] = map[string]bool{}
		}
		ms.postings[token][rec.ID] = true
	}
}
func (ms *MemoryStore) unindexLocked(id string) {
	delete(ms.normalized, id)
	for token := range ms.lexical[id] {
		delete(ms.postings[token], id)
		if len(ms.postings[token]) == 0 {
			delete(ms.postings, token)
		}
	}
	delete(ms.lexical, id)
}
