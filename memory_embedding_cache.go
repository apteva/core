package core

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"time"
)

type embeddingCacheEntry struct {
	embedding []float64
	expires   time.Time
}

// After a failed call the backend is left alone for this long. Every memory
// embedding call, for a query or for a record, shares the pause.
const memoryEmbeddingPause = 30 * time.Second

var errEmbeddingPaused = errors.New("embedding backend cooling down")

// embedGuarded embeds text for a caller that waits for the result. While
// the backend is paused after a failure it returns at once, so a writer never
// waits on a backend that is known to be down. A call the caller cancelled and
// an input the backend refused say nothing about the backend's health and do
// not start a pause.
func (ms *MemoryStore) embedGuarded(ctx context.Context, text string) ([]float64, error) {
	if ms.embeddingPaused() {
		return nil, errEmbeddingPaused
	}
	embedding, err := ms.embed(ctx, text)
	if err != nil {
		var refusal *embeddingRefusal
		if !errors.As(err, &refusal) && ctx.Err() == nil {
			ms.embeddingMu.Lock()
			ms.embeddingRetryAt = time.Now().Add(memoryEmbeddingPause)
			ms.embeddingMu.Unlock()
		}
		return nil, err
	}
	ms.embeddingDim.Store(int64(len(embedding)))
	return embedding, nil
}

// embedInBackground is embedGuarded for writers nobody waits for. It respects
// the pause but does not start one: these writers offer the same texts again
// later, and one text a backend always fails on would otherwise keep recall on
// word matching.
func (ms *MemoryStore) embedInBackground(ctx context.Context, text string) ([]float64, error) {
	if ms.embeddingPaused() {
		return nil, errEmbeddingPaused
	}
	embedding, err := ms.embed(ctx, text)
	if err != nil {
		return nil, err
	}
	ms.embeddingDim.Store(int64(len(embedding)))
	return embedding, nil
}

// recordEmbedding returns the vector to store with a record, or nil when
// embeddings are off, the backend is paused or down, or it refused this
// content. A record saved without a vector is still found by its words;
// backfillEmbeddings adds the vector later.
func (ms *MemoryStore) recordEmbedding(ctx context.Context, content string) []float64 {
	if !ms.useEmbeddings() {
		return nil
	}
	embedding, err := ms.embedGuarded(ctx, content)
	if err != nil {
		var refusal *embeddingRefusal
		if errors.As(err, &refusal) {
			ms.markUnembeddable(content)
		}
		return nil
	}
	return embedding
}

// embeddingRetry is when the backfill may try a record again.
type embeddingRetry struct {
	failures int
	after    time.Time
}

const (
	// A record that failed waits this long, doubled per failure up to the
	// maximum, so records behind it get their turn.
	memoryBackfillRetryMin = 2 * time.Minute
	memoryBackfillRetryMax = time.Hour
	// This many failures in a row mean the backend, not the records.
	memoryBackfillMaxFailures = 3
)

func (ms *MemoryStore) backfillDue(id string) bool {
	ms.embeddingMu.Lock()
	defer ms.embeddingMu.Unlock()
	return !time.Now().Before(ms.embeddingRetry[id].after)
}

func (ms *MemoryStore) noteBackfill(id string, failed bool) {
	ms.embeddingMu.Lock()
	defer ms.embeddingMu.Unlock()
	if !failed {
		delete(ms.embeddingRetry, id)
		return
	}
	if ms.embeddingRetry == nil {
		ms.embeddingRetry = map[string]embeddingRetry{}
	}
	entry := ms.embeddingRetry[id]
	wait := memoryBackfillRetryMin << min(entry.failures, 5)
	entry.failures++
	entry.after = time.Now().Add(min(wait, memoryBackfillRetryMax))
	ms.embeddingRetry[id] = entry
}

func (ms *MemoryStore) embeddingPaused() bool {
	ms.embeddingMu.Lock()
	defer ms.embeddingMu.Unlock()
	return time.Now().Before(ms.embeddingRetryAt)
}

func (ms *MemoryStore) markUnembeddable(content string) {
	ms.embeddingMu.Lock()
	defer ms.embeddingMu.Unlock()
	if ms.unembeddable == nil {
		ms.unembeddable = map[[32]byte]bool{}
	}
	ms.unembeddable[sha256.Sum256([]byte(content))] = true
}

func (ms *MemoryStore) isUnembeddable(content string) bool {
	ms.embeddingMu.Lock()
	defer ms.embeddingMu.Unlock()
	return ms.unembeddable[sha256.Sum256([]byte(content))]
}

// A bounded content-addressed cache avoids repeated standing-directive calls.
// Failed embedding services cool down briefly; lexical retrieval stays usable.
func (ms *MemoryStore) cachedQueryEmbedding(text string) ([]float64, error) {
	key := sha256.Sum256([]byte(text))
	now := time.Now()
	ms.embeddingMu.Lock()
	if entry, ok := ms.embeddingCache[key]; ok && now.Before(entry.expires) {
		out := append([]float64(nil), entry.embedding...)
		ms.embeddingMu.Unlock()
		return out, nil
	}
	ms.embeddingMu.Unlock()
	embedding, err := ms.embedGuarded(context.Background(), text)
	if err != nil {
		return nil, err
	}
	ms.embeddingMu.Lock()
	defer ms.embeddingMu.Unlock()
	if ms.embeddingCache == nil || len(ms.embeddingCache) >= 128 {
		ms.embeddingCache = map[[32]byte]embeddingCacheEntry{}
	}
	ms.embeddingCache[key] = embeddingCacheEntry{append([]float64(nil), embedding...), now.Add(10 * time.Minute)}
	return embedding, nil
}

// How many records one backfill pass may embed.
const memoryBackfillPerPass = 16

// embeddingStaleLocked reports whether an active record has no vector, or one
// of another length than the backend now returns (the provider or the model
// changed). Such a record is matched by its words only.
func (ms *MemoryStore) embeddingStaleLocked(rec MemoryRecord) bool {
	dim := int(ms.embeddingDim.Load())
	if dim == 0 {
		dim = ms.backend.Dim
	}
	return len(rec.Embedding) != dim
}

// MissingEmbeddings counts the active records that embeddings are wanted for
// and that have no usable vector. Zero when embeddings are not in use.
func (ms *MemoryStore) MissingEmbeddings() int {
	if !ms.useEmbeddings() {
		return 0
	}
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	missing := 0
	for _, rec := range ms.active {
		if ms.embeddingStaleLocked(rec) {
			missing++
		}
	}
	return missing
}

// backfillEmbeddings embeds up to limit active records that have no usable
// vector and returns how many it repaired. A repaired record is appended
// again under its own id with the vector added; nothing else about it
// changes. The pass skips content the backend refused earlier in this process.
//
// Some backends answer an input they cannot take with a server error, so one
// failure says little about the backend: the record waits for a later pass and
// the next one is tried. Such failures do not start the pause recall shares.
func (ms *MemoryStore) backfillEmbeddings(ctx context.Context, limit int) (int, error) {
	if !ms.useEmbeddings() {
		return 0, nil
	}
	ms.mu.RLock()
	var stale []MemoryRecord
	for _, id := range ms.activeOrder {
		if rec, ok := ms.active[id]; ok && ms.embeddingStaleLocked(rec) {
			stale = append(stale, rec)
		}
	}
	ms.mu.RUnlock()
	repaired, failures := 0, 0
	var failure error
	for _, rec := range stale {
		if repaired >= limit {
			break
		}
		if ms.isUnembeddable(rec.Content) || !ms.backfillDue(rec.ID) {
			continue
		}
		if err := ctx.Err(); err != nil {
			return repaired, err
		}
		embedding, err := ms.embedInBackground(ctx, rec.Content)
		if errors.Is(err, errEmbeddingPaused) {
			return repaired, err
		}
		if err != nil {
			var refusal *embeddingRefusal
			if errors.As(err, &refusal) {
				ms.markUnembeddable(rec.Content)
				logMsg("MEMORY", fmt.Sprintf("record %s cannot be embedded: %v", rec.ID, err))
				continue
			}
			if ctx.Err() != nil {
				return repaired, err
			}
			ms.noteBackfill(rec.ID, true)
			failure = err
			if failures++; failures >= memoryBackfillMaxFailures {
				return repaired, err
			}
			continue
		}
		failures = 0
		ms.noteBackfill(rec.ID, false)
		ms.mu.Lock()
		current, ok := ms.active[rec.ID]
		if ok && current.Content == rec.Content && ms.embeddingStaleLocked(current) {
			current.Embedding = embedding
			if err := ms.appendRecordsLocked(current); err != nil {
				ms.mu.Unlock()
				return repaired, err
			}
			repaired++
		}
		ms.mu.Unlock()
	}
	return repaired, failure
}
