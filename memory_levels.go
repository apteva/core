package core

import (
	"fmt"
	"strings"
)

// Memory levels. Every level reads and writes the same journal; a level only
// decides which writers may add records and how a thread reads them back.
//
//	off          nothing writes except the management API; nothing is recalled.
//	             The older `unconscious` flag does not start the learner here;
//	             only an explicit write.learner does.
//	notes        the agent saves and searches its own memory with tools
//	notes+flush  notes, plus facts saved when context is about to be compacted
//	retrieval    notes+flush, plus passages of new history stored without a model
//	learning     retrieval's readers, plus the background learner thread
//
// A config with no memory block behaves as it did before levels existed:
// automatic recall on, the learner on when `unconscious` is true, no agent
// memory tools.
const (
	MemoryLevelOff        = "off"
	MemoryLevelNotes      = "notes"
	MemoryLevelNotesFlush = "notes+flush"
	MemoryLevelRetrieval  = "retrieval"
	MemoryLevelLearning   = "learning"

	MemoryScopeThread = "thread"
	MemoryScopeAgent  = "agent"

	MemoryEmbeddingsAuto = "auto"
	MemoryEmbeddingsOff  = "off"

	// Who wrote a record. Stored on the record; never decides ranking.
	MemoryOriginAPI     = "api"
	MemoryOriginAgent   = "agent"
	MemoryOriginFlush   = "flush"
	MemoryOriginExcerpt = "excerpt"
	MemoryOriginLearner = "learner"
)

// MemoryWriteConfig overrides single writers of the chosen level. A nil field
// keeps the level's value.
type MemoryWriteConfig struct {
	Explicit *bool `json:"explicit,omitempty"`
	Flush    *bool `json:"flush,omitempty"`
	Excerpts *bool `json:"excerpts,omitempty"`
	Learner  *bool `json:"learner,omitempty"`
}

// MemoryReadConfig overrides single readers of the chosen level.
type MemoryReadConfig struct {
	Recall *bool `json:"recall,omitempty"`
	Search *bool `json:"search,omitempty"`
}

// MemoryConfig is the `memory` block of config.json.
type MemoryConfig struct {
	Level      string             `json:"level,omitempty"`
	Write      *MemoryWriteConfig `json:"write,omitempty"`
	Read       *MemoryReadConfig  `json:"read,omitempty"`
	Scope      string             `json:"scope,omitempty"`
	Embeddings string             `json:"embeddings,omitempty"`
}

// MemorySettings is the resolved form every caller reads.
type MemorySettings struct {
	Configured bool   `json:"configured"` // false: no memory block, legacy behaviour
	Level      string `json:"level"`
	Explicit   bool   `json:"explicit"`
	Flush      bool   `json:"flush"`
	Excerpts   bool   `json:"excerpts"`
	Learner    bool   `json:"learner"`
	Recall     bool   `json:"recall"`
	Search     bool   `json:"search"`
	Scope      string `json:"scope"`
	Embeddings string `json:"embeddings"`
}

func validateMemoryConfig(cfg *MemoryConfig) error {
	if cfg == nil {
		return nil
	}
	switch cfg.Level {
	case "", MemoryLevelOff, MemoryLevelNotes, MemoryLevelNotesFlush, MemoryLevelRetrieval, MemoryLevelLearning:
	default:
		return fmt.Errorf("memory.level: must be one of off, notes, notes+flush, retrieval, learning")
	}
	switch cfg.Scope {
	case "", MemoryScopeThread, MemoryScopeAgent:
	default:
		return fmt.Errorf("memory.scope: must be thread or agent")
	}
	switch cfg.Embeddings {
	case "", MemoryEmbeddingsAuto, MemoryEmbeddingsOff:
	default:
		return fmt.Errorf("memory.embeddings: must be auto or off")
	}
	return nil
}

func cloneMemoryConfig(cfg *MemoryConfig) *MemoryConfig {
	if cfg == nil {
		return nil
	}
	out := *cfg
	if cfg.Write != nil {
		write := *cfg.Write
		write.Explicit, write.Flush = cloneBool(write.Explicit), cloneBool(write.Flush)
		write.Excerpts, write.Learner = cloneBool(write.Excerpts), cloneBool(write.Learner)
		out.Write = &write
	}
	if cfg.Read != nil {
		read := *cfg.Read
		read.Recall, read.Search = cloneBool(read.Recall), cloneBool(read.Search)
		out.Read = &read
	}
	return &out
}

func cloneBool(v *bool) *bool {
	if v == nil {
		return nil
	}
	copied := *v
	return &copied
}

// resolveMemorySettings expands a level into its switches and applies the
// single-switch overrides. unconscious is the older boolean; it still turns the
// learner on unless the level is off or write.learner says otherwise.
func resolveMemorySettings(cfg *MemoryConfig, unconscious bool) MemorySettings {
	s := MemorySettings{Recall: true, Learner: unconscious, Scope: MemoryScopeThread, Embeddings: MemoryEmbeddingsAuto}
	if cfg == nil {
		return s
	}
	s.Configured = true
	s.Level = cfg.Level
	switch cfg.Level {
	case MemoryLevelOff:
		s.Recall, s.Learner = false, false
	case MemoryLevelNotes:
		s.Explicit, s.Search = true, true
	case MemoryLevelNotesFlush:
		s.Explicit, s.Search, s.Flush = true, true, true
	case MemoryLevelRetrieval:
		s.Explicit, s.Search, s.Flush, s.Excerpts = true, true, true, true
	case MemoryLevelLearning:
		s.Explicit, s.Search, s.Flush, s.Excerpts, s.Learner = true, true, true, true, true
	}
	if cfg.Write != nil {
		applyBool(&s.Explicit, cfg.Write.Explicit)
		applyBool(&s.Flush, cfg.Write.Flush)
		applyBool(&s.Excerpts, cfg.Write.Excerpts)
		applyBool(&s.Learner, cfg.Write.Learner)
	}
	if cfg.Read != nil {
		applyBool(&s.Recall, cfg.Read.Recall)
		applyBool(&s.Search, cfg.Read.Search)
	}
	if cfg.Scope != "" {
		s.Scope = cfg.Scope
	}
	if cfg.Embeddings != "" {
		s.Embeddings = cfg.Embeddings
	}
	return s
}

func applyBool(target *bool, override *bool) {
	if override != nil {
		*target = *override
	}
}

// MemorySettings returns the resolved memory behaviour of this agent.
func (c *Config) MemorySettings() MemorySettings {
	if c == nil {
		return resolveMemorySettings(nil, false)
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return resolveMemorySettings(c.Memory, c.Unconscious)
}

// GetMemoryConfig returns a copy of the configured memory block, or nil.
func (c *Config) GetMemoryConfig() *MemoryConfig {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return cloneMemoryConfig(c.Memory)
}

// memoryRecordOrigin names the writer of a record. Records written before the
// origin field existed are told apart by how their ids were made.
func memoryRecordOrigin(r MemoryRecord) string {
	if r.Origin != "" {
		return r.Origin
	}
	if strings.HasPrefix(r.ID, "learned-") {
		return MemoryOriginLearner
	}
	return MemoryOriginAPI
}

// memoryWriteScope is where a record saved by the agent or by a flush is
// visible: the saving thread only, or every thread of the agent.
func memoryWriteScope(settings MemorySettings, thread string) string {
	if settings.Scope == MemoryScopeAgent {
		return ""
	}
	return thread
}

// memoryStatus is the /status view of memory: what is switched on, what
// retrieval actually runs on, and how many active records each writer made.
func (t *Thinker) memoryStatus() map[string]any {
	settings := t.config.MemorySettings()
	// No level named, with or without a memory block, is the behaviour from
	// before levels existed plus whatever single switches the block sets.
	level := settings.Level
	if level == "" {
		level = "legacy"
	}
	out := map[string]any{
		"level": level,
		"write": map[string]bool{
			"explicit": settings.Explicit, "flush": settings.Flush,
			"excerpts": settings.Excerpts, "learner": settings.Learner,
		},
		"read":  map[string]bool{"recall": settings.Recall, "search": settings.Search},
		"scope": settings.Scope,
	}
	if t.memory == nil {
		return out
	}
	retrieval := "lexical only"
	if t.memory.useEmbeddings() {
		retrieval = "embeddings via " + t.memory.backend.Source
	}
	out["retrieval"] = retrieval
	origins := map[string]int{}
	for _, record := range t.memory.Active() {
		origins[memoryRecordOrigin(record)]++
	}
	out["records"] = origins
	// Active records matched by their words only, because they have no vector
	// from the current backend. The backfill works through them.
	out["without_embedding"] = t.memory.MissingEmbeddings()
	// The learner starts and stops with the process; a changed switch waits
	// for the next start.
	learnerRunning := false
	if t.threads != nil {
		_, _, learnerRunning = t.threads.threadKind("unconscious")
	}
	out["learner_running"] = learnerRunning
	var notices []string
	if settings.Excerpts && !t.memory.useEmbeddings() {
		notices = append(notices, "excerpts are on but no embedding backend is available, so no excerpts are stored")
	}
	if settings.Learner != learnerRunning {
		notices = append(notices, "the learner switch changed; it takes effect at the next start")
	}
	if len(notices) > 0 {
		out["notices"] = notices
	}
	return out
}
