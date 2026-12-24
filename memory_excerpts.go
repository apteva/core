package core

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// The excerpts writer stores passages of new conversation history as memory
// records, with no model deciding what matters. It is differential at both
// ends: only history not processed before is read, a passage the store already
// holds is not stored again, and recall leaves out an excerpt whose text the
// thread can still see in its own context.
//
// Excerpts are ordinary records in the same journal: ranked by the same
// formula, private to their source thread, removed by forget-source. They
// carry a low weight so a curated note with the same match ranks first.
//
// They need an embedding backend. Finding a passage by meaning is the point;
// word search over a thread's own history already exists as history_search.

const (
	// One passage is about 400 tokens of conversation.
	memoryExcerptChars  = 1600
	memoryExcerptWeight = 0.3
	// Excerpts follow the volume of history, so they have their own bound.
	// Past it the oldest are dropped.
	memoryExcerptMaxRecords = 2000
	memoryExcerptInterval   = time.Minute
	memoryExcerptTag        = "excerpt"
)

type memoryExcerptState struct {
	Seen map[string]bool `json:"seen"`
}

type memoryExcerpts struct {
	mu       sync.Mutex
	state    memoryExcerptState
	loaded   bool
	seenKept int                        // size of state.Seen after its last prune
	files    map[string]excerptFileMark // history files as last processed
}

type excerptFileMark struct {
	size    int64
	modTime time.Time
}

type excerptPassage struct {
	text    string
	at      time.Time
	sources []MemorySource
}

// excerptLine is how one history entry appears inside a passage. Recall uses
// the same form to tell whether an excerpt is still visible in live context.
func excerptLine(role, content string) string {
	return role + ": " + strings.TrimSpace(content)
}

const excerptLineSeparator = "\n\n"

// buildExcerptPassages groups entries, in order, into passages of at most
// memoryExcerptChars. An entry longer than that is cut into several passages.
func buildExcerptPassages(entries []historyMemoryEntry) []excerptPassage {
	var passages []excerptPassage
	var current excerptPassage
	flush := func() {
		if current.text != "" {
			passages = append(passages, current)
		}
		current = excerptPassage{}
	}
	for _, entry := range entries {
		line := excerptLine(entry.Source.Role, entry.Content)
		if len(line) > memoryExcerptChars {
			flush()
			for rest := line; rest != ""; {
				part := validToolResultPrefix(rest, memoryExcerptChars)
				if part == "" {
					break
				}
				passages = append(passages, excerptPassage{text: part, at: entry.Timestamp, sources: []MemorySource{entry.Source}})
				rest = rest[len(part):]
			}
			continue
		}
		if current.text != "" && len(current.text)+len(excerptLineSeparator)+len(line) > memoryExcerptChars {
			flush()
		}
		if current.text != "" {
			current.text += excerptLineSeparator
		}
		current.text += line
		current.at = entry.Timestamp
		current.sources = append(current.sources, entry.Source)
	}
	flush()
	return passages
}

func (h *memoryHistory) excerptStatePath() string {
	return filepath.Join(filepath.Dir(h.path), "memory-excerpts.json")
}

func (h *memoryHistory) loadExcerptsLocked() error {
	if h.excerpts.loaded {
		return nil
	}
	data, err := os.ReadFile(h.excerptStatePath())
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	if err == nil {
		if err = json.Unmarshal(data, &h.excerpts.state); err != nil {
			return fmt.Errorf("invalid excerpt checkpoint: %w", err)
		}
	}
	if h.excerpts.state.Seen == nil {
		h.excerpts.state.Seen = map[string]bool{}
	}
	h.excerpts.files = map[string]excerptFileMark{}
	h.excerpts.loaded = true
	return nil
}

// excerptPass stores excerpts of history written since the last pass and
// returns how many records it added. It does nothing unless the excerpts
// writer is on and embeddings are available.
func (h *memoryHistory) excerptPass(ctx context.Context) (int, error) {
	if !h.settings().Excerpts || !h.store.useEmbeddings() {
		return 0, nil
	}
	h.excerpts.mu.Lock()
	defer h.excerpts.mu.Unlock()
	if err := h.loadExcerptsLocked(); err != nil {
		return 0, err
	}
	threads, err := h.files()
	if err != nil {
		return 0, err
	}
	// The journal is the second record of what was processed: an entry named
	// as the source of an excerpt the journal holds is not stored again, even
	// if the checkpoint file is lost. It is read only when some history file
	// changed, not on every pass.
	var excerpted map[string]bool
	stored := 0
	failures := 0     // backend failures in a row
	var failure error // the first thread that could not be finished
	for _, thread := range threads {
		info, err := os.Lstat(filepath.Join(h.dir, thread+".jsonl"))
		if err != nil {
			continue
		}
		mark := excerptFileMark{size: info.Size(), modTime: info.ModTime()}
		if h.excerpts.files[thread] == mark {
			continue
		}
		if excerpted == nil {
			excerpted = map[string]bool{}
			for _, record := range h.store.All() {
				if record.Origin == MemoryOriginExcerpt {
					for _, source := range record.Sources {
						excerpted[source.EntryID] = true
					}
				}
			}
		}
		var fresh []historyMemoryEntry
		err = h.scan(ctx, thread, func(entry historyMemoryEntry) bool {
			// What people and the agent said. Tool output is not conversation.
			spoken := entry.Source.Role == "user" || entry.Source.Role == "assistant"
			if spoken && len(entry.ToolResults) == 0 && !h.excerpts.state.Seen[entry.Source.EntryID] && !excerpted[entry.Source.EntryID] {
				fresh = append(fresh, entry)
			}
			return true
		}, 0)
		if err == nil {
			for _, passage := range buildExcerptPassages(fresh) {
				added, storeErr := h.storeExcerpt(ctx, thread, passage)
				if storeErr != nil {
					err = storeErr
					if failures++; failures >= memoryBackfillMaxFailures || errors.Is(err, errEmbeddingPaused) {
						break
					}
					continue
				}
				failures = 0
				if added {
					stored++
				}
			}
		}
		if err != nil {
			// Usually the embedding backend. Nothing of this thread is marked
			// seen, so the next pass reads the same history again; passages
			// already stored are recognised by their ids. One passage the
			// backend fails on must not hold up the other threads.
			if failure == nil {
				failure = err
			}
			if ctx.Err() != nil || errors.Is(err, errEmbeddingPaused) || failures >= memoryBackfillMaxFailures {
				break
			}
			continue
		}
		if len(fresh) > 0 {
			for _, entry := range fresh {
				h.excerpts.state.Seen[entry.Source.EntryID] = true
			}
			h.excerpts.seenKept = h.pruneSeen(ctx, h.excerpts.state.Seen, h.excerpts.seenKept)
			data, err := json.Marshal(h.excerpts.state)
			if err != nil {
				return stored, err
			}
			if err = atomicWriteFile(h.excerptStatePath(), data, 0600); err != nil {
				return stored, err
			}
		}
		h.excerpts.files[thread] = mark
	}
	if stored > 0 {
		if err := h.store.trimExcerpts(memoryExcerptMaxRecords); err != nil {
			return stored, err
		}
	}
	return stored, failure
}

func (h *memoryHistory) storeExcerpt(ctx context.Context, thread string, passage excerptPassage) (bool, error) {
	key, _ := json.Marshal([]any{thread, normalizeMemoryContent(passage.text)})
	sum := sha256.Sum256(key)
	id := "excerpt-" + hex.EncodeToString(sum[:16])
	if h.store.HasID(id) || h.store.holdsContent(passage.text, thread) {
		return false, nil
	}
	// An excerpt is only useful with a vector, so unlike other writers this
	// one waits for the backend. While the backend is paused the call returns
	// at once and the pass ends.
	embedding, err := h.store.embedInBackground(ctx, passage.text)
	var refusal *embeddingRefusal
	if errors.As(err, &refusal) {
		// The backend will not take this text later either.
		logMsg("MEMORY", fmt.Sprintf("[%s] excerpt cannot be embedded: %v", thread, err))
		return false, nil
	}
	if err != nil {
		return false, err
	}
	at := passage.at.UTC()
	if at.IsZero() {
		at = time.Now().UTC()
	}
	err = h.store.append(MemoryRecord{
		ID: id, TS: at, Content: passage.text, Tags: []string{memoryExcerptTag},
		Weight: memoryExcerptWeight, Embedding: embedding,
		Scope: thread, Sources: passage.sources, Origin: MemoryOriginExcerpt,
	})
	if err != nil {
		return false, err
	}
	return true, nil
}

// trimExcerpts drops the oldest excerpt records beyond max.
func (ms *MemoryStore) trimExcerpts(max int) error {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	ms.ensureActiveLocked()
	var excerpts []string
	for _, id := range ms.activeOrder {
		if ms.active[id].Origin == MemoryOriginExcerpt {
			excerpts = append(excerpts, id)
		}
	}
	if len(excerpts) <= max {
		return nil
	}
	var tombstones []MemoryRecord
	for _, id := range excerpts[:len(excerpts)-max] {
		tombstones = append(tombstones, MemoryRecord{
			ID: newULID(), TS: time.Now().UTC(), Tombstone: true, IDTarget: id,
			Reason: "oldest excerpt dropped at the excerpt limit",
		})
	}
	return ms.appendRecordsLocked(tombstones...)
}

// excerptShownIn reports whether every line of an excerpt is still present,
// word for word, in the thread's live messages. Such an excerpt would only
// repeat what the model already sees.
func excerptShownIn(record MemoryRecord, messages []Message) bool {
	if record.Origin != MemoryOriginExcerpt || record.Content == "" {
		return false
	}
	found := map[string]bool{}
	covered := 0
	for _, message := range messages {
		if message.RequestContext || (message.Role != "user" && message.Role != "assistant") || strings.TrimSpace(message.Content) == "" {
			continue
		}
		line := excerptLine(message.Role, message.Content)
		if found[line] || !strings.Contains(record.Content, line) {
			continue
		}
		found[line] = true
		covered += len(line)
	}
	if len(found) == 0 {
		return false
	}
	return covered+(len(found)-1)*len(excerptLineSeparator) == len(record.Content)
}

// startMemoryExcerpts starts the excerpts writer's loop once. The loop checks
// the switch on every pass, so turning the writer off needs no restart.
func (t *Thinker) startMemoryExcerpts() {
	t.memoryExcerptsOnce.Do(func() { go t.runMemoryExcerpts() })
}

// runMemoryExcerpts is the excerpts writer's loop on the main thinker.
func (t *Thinker) runMemoryExcerpts() {
	if t.memory == nil || t.memory.history == nil {
		return
	}
	ticker := time.NewTicker(memoryExcerptInterval)
	defer ticker.Stop()
	for {
		select {
		case <-t.quit:
			return
		case <-ticker.C:
			t.memoryExcerptPass()
		}
	}
}

func (t *Thinker) memoryExcerptPass() {
	ctx, cancel := context.WithTimeout(context.Background(), memoryExcerptInterval)
	defer cancel()
	stored, err := t.memory.history.excerptPass(ctx)
	if err != nil {
		logMsg("MEMORY", fmt.Sprintf("excerpt pass stopped: %v", err))
	}
	if t.telemetry != nil && (stored > 0 || err != nil) {
		data := map[string]any{"stored": stored}
		if err != nil {
			data["error"] = err.Error()
		}
		t.telemetry.Emit("memory.excerpts", "main", data)
	}
}
