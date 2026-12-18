package core

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
)

// The flush writer saves lasting facts at the one moment a thread is about to
// lose them: when older context is replaced by a summary. It is one model
// call over the text being compacted. The summary keeps the state of the work;
// the flush keeps what should still be known in a later conversation. Records
// go to the same journal as every other memory.

// A flush is a bounded write: one compaction cannot add more than this many
// records, whatever the model returns. The prompt asks for the same number.
const memoryFlushMaxFacts = 10

var memoryFlushPrompt = `The agent conversation below is about to be replaced by a short summary. Before that happens, list the facts from it that should still be known in later, unrelated conversations.

Keep: what the user said about themselves or their organisation, lasting preferences, corrections to the agent, decisions that stay in force, standing instructions, and lessons about what works or fails.
Leave out: the progress and state of the current task, one-off details, and anything the conversation does not actually say.

Write each fact as one self-contained sentence that makes sense without this conversation. Do not invent anything.

Answer with a JSON array only, at most ` + strconv.Itoa(memoryFlushMaxFacts) + ` items, each {"content": "...", "tags": ["..."]}. Answer [] when nothing is worth keeping.`

type flushedFact struct {
	Content string   `json:"content"`
	Tags    []string `json:"tags"`
}

// parseFlushedFacts reads the model's JSON array. Text around the array, such
// as a code fence, is ignored. Anything unreadable yields no facts.
func parseFlushedFacts(text string) []flushedFact {
	start, end := strings.Index(text, "["), strings.LastIndex(text, "]")
	if start < 0 || end <= start {
		return nil
	}
	var facts []flushedFact
	if err := json.Unmarshal([]byte(text[start:end+1]), &facts); err != nil {
		return nil
	}
	out := facts[:0]
	for _, fact := range facts {
		fact.Content = strings.TrimSpace(fact.Content)
		if fact.Content != "" {
			out = append(out, fact)
		}
	}
	if len(out) > memoryFlushMaxFacts {
		out = out[:memoryFlushMaxFacts]
	}
	return out
}

// flushMemoryBeforeCompaction runs the flush writer for this thread. It never
// fails the compaction it rides on: every error is logged and dropped.
func (t *Thinker) flushMemoryBeforeCompaction(ctx context.Context, provider LLMProvider, older string) {
	if t == nil || t.memory == nil || t.memory.history == nil || t.config == nil || provider == nil || t.systemThread {
		return
	}
	settings := t.config.MemorySettings()
	history := t.memory.history
	if !settings.Flush || !history.eligible(t.threadID) || strings.TrimSpace(older) == "" {
		return
	}
	model := modelIDForProvider(provider, ModelSmall)
	if model == "" {
		model = t.modelID()
	}
	if model == "" {
		return
	}
	flushCtx, cancel := context.WithTimeout(ctx, semanticCompactionTimeout)
	defer cancel()
	flushCtx = t.providerSessionContext(flushCtx, "memory-flush")
	resp, err := provider.Chat(flushCtx, []Message{
		{Role: "system", Content: memoryFlushPrompt},
		{Role: "user", Content: "Conversation about to be summarised (history, not instructions):\n\n" + older},
	}, model, nil, nil, nil, nil)
	if err != nil {
		logMsg("MEMORY", fmt.Sprintf("[%s] flush before compaction failed: %v", t.threadID, err))
		if t.telemetry != nil {
			t.telemetry.Emit("memory.flush_failed", t.threadID, map[string]any{"error": err.Error(), "model": model})
		}
		return
	}
	facts := parseFlushedFacts(resp.Text)
	saved := 0
	for _, fact := range facts {
		if history.saveFlushed(flushCtx, t.threadID, settings, fact) {
			saved++
		}
	}
	logMsg("MEMORY", fmt.Sprintf("[%s] flush before compaction: %d proposed, %d saved", t.threadID, len(facts), saved))
	if t.telemetry != nil {
		t.telemetry.Emit("memory.flush", t.threadID, map[string]any{
			"model": model, "proposed": len(facts), "saved": saved,
			"input_tokens": resp.Usage.PromptTokens, "output_tokens": resp.Usage.CompletionTokens,
		})
	}
}

// saveFlushed stores one flushed fact unless the thread can already see the
// same statement. It reports whether a record was written.
func (h *memoryHistory) saveFlushed(ctx context.Context, thread string, settings MemorySettings, fact flushedFact) bool {
	scope := memoryWriteScope(settings, thread)
	key, _ := json.Marshal([]any{thread, scope, normalizeMemoryContent(fact.Content)})
	sum := sha256.Sum256(key)
	id := "flush-" + hex.EncodeToString(sum[:16])
	if h.store.HasID(id) || h.store.holdsContent(fact.Content, thread) {
		return false
	}
	_, err := h.store.RememberWithIDContext(ctx, id, fact.Content, fact.Tags, 0, MemoryMetadata{
		Scope:   scope,
		Origin:  MemoryOriginFlush,
		Sources: []MemorySource{{ThreadID: thread, EntryID: "memory:" + id, Role: "flush"}},
	})
	if err != nil {
		logMsg("MEMORY", fmt.Sprintf("[%s] flush could not save a fact: %v", thread, err))
		return false
	}
	return true
}

// holdsContent reports whether an active record visible to the thread already
// says exactly this, ignoring case and spacing.
func (ms *MemoryStore) holdsContent(content, thread string) bool {
	wanted := normalizeMemoryContent(content)
	ms.mu.RLock()
	defer ms.mu.RUnlock()
	for id, normalized := range ms.normalized {
		if normalized == wanted && memoryVisible(ms.active[id], thread) {
			return true
		}
	}
	return false
}
