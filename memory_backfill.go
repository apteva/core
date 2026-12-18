package core

import (
	"context"
	"fmt"
	"time"
)

// A record saved while the embedding backend was down, paused or changed has
// no usable vector and is matched by its words only. This loop gives such
// records their vector later, a few per pass, so one bad minute at write time
// does not last for the life of the record.

const memoryBackfillInterval = time.Minute

// startMemoryBackfill starts the loop once, when there is a backend to call.
// Each pass checks the switches, so a changed level needs no restart.
func (t *Thinker) startMemoryBackfill() {
	if t.memory == nil || t.memory.backend == nil {
		return
	}
	t.memoryBackfillOnce.Do(func() { go t.runMemoryBackfill() })
}

func (t *Thinker) runMemoryBackfill() {
	ticker := time.NewTicker(memoryBackfillInterval)
	defer ticker.Stop()
	for {
		select {
		case <-t.quit:
			return
		case <-ticker.C:
			t.memoryBackfillPass()
		}
	}
}

func (t *Thinker) memoryBackfillPass() {
	// Vectors only serve the readers. With recall and search both off there
	// is nothing to pay the backend for.
	settings := t.config.MemorySettings()
	if !settings.Recall && !settings.Search {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), memoryBackfillInterval)
	defer cancel()
	repaired, err := t.memory.backfillEmbeddings(ctx, memoryBackfillPerPass)
	if repaired > 0 {
		logMsg("MEMORY", fmt.Sprintf("embedding backfill: %d records repaired, %d still without", repaired, t.memory.MissingEmbeddings()))
	}
	if t.telemetry != nil && (repaired > 0 || (err != nil && err != errEmbeddingPaused)) {
		data := map[string]any{"repaired": repaired}
		if err != nil {
			data["error"] = err.Error()
		}
		t.telemetry.Emit("memory.embedding_backfill", "main", data)
	}
}
