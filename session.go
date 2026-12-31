package core

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	defaultLoadTail         = 50  // messages loaded into context on startup
	compactThreshold        = 500 // trigger compaction when file exceeds this
	compactKeepRecent       = 100 // keep this many recent messages after compaction
	historyDir              = "history"
	maxSessionEntryBytes    = 32 << 20
	maxCompactionInputBytes = 128 << 10
)

// SessionEntry is one line in the JSONL history file.
type SessionEntry struct {
	Work               *ThreadWork                 `json:"work,omitempty"`
	RealtimeTranscript *RealtimeTranscriptMetadata `json:"realtime_transcript,omitempty"`
	RealtimeBackend    bool                        `json:"realtime_backend,omitempty"`
	// Sequence is a per-session, monotonically increasing cursor. It makes the
	// durable history safe for consumers that need to observe a running thread:
	// unlike the in-memory context window, this cursor does not move when old
	// messages are trimmed from the model prompt.
	Sequence      int64                  `json:"seq,omitempty"`
	Timestamp     time.Time              `json:"ts"`
	Role          string                 `json:"role"` // "system", "user", "assistant", "tool_result", "_compacted"
	Content       string                 `json:"content"`
	Parts         []ContentPart          `json:"parts,omitempty"`
	ToolCalls     []NativeToolCall       `json:"tool_calls,omitempty"`
	ToolResults   []ToolResult           `json:"tool_results,omitempty"`
	Reasoning     string                 `json:"reasoning,omitempty"`
	ProviderState *ProviderResponseState `json:"provider_state,omitempty"`
	EventIDs      []string               `json:"event_ids,omitempty"`
	Summary       string                 `json:"summary,omitempty"`        // for _compacted entries
	OrigCount     int                    `json:"original_count,omitempty"` // how many messages were compacted
	TokensIn      int                    `json:"tokens_in,omitempty"`
	TokensOut     int                    `json:"tokens_out,omitempty"`
	Iteration     int                    `json:"iteration,omitempty"`
}

// Session manages persistent JSONL history for one thread.
type Session struct {
	revision  uint64
	mu        sync.Mutex
	compactMu sync.Mutex
	path      string
	threadID  string
	archive   *ToolResultArchive
	count     int // approximate line count
	nextSeq   int64
}

// NewSession creates or opens a session file for a thread.
func NewSession(baseDir, threadID string) *Session {
	dir := filepath.Join(baseDir, historyDir)
	_ = os.MkdirAll(dir, 0700)
	_ = os.Chmod(dir, 0700)
	path := safeSessionPath(dir, threadID)

	s := &Session{
		path:     path,
		threadID: threadID,
		archive:  NewToolResultArchive(baseDir, threadID),
	}

	if err := repairTornTail(path); err != nil {
		logMsg("SESSION", fmt.Sprintf("[%s] repair the end of the history file: %v", threadID, err))
	}

	// Count existing lines
	if f, err := os.Open(path); err == nil {
		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 64*1024), maxSessionEntryBytes)
		for scanner.Scan() {
			s.count++
			var entry SessionEntry
			if json.Unmarshal(scanner.Bytes(), &entry) == nil && entry.Sequence > s.nextSeq {
				s.nextSeq = entry.Sequence
			}
		}
		f.Close()
	}

	return s
}

func safeSessionPath(dir, threadID string) string {
	candidate := filepath.Join(dir, threadID+".jsonl")
	rel, err := filepath.Rel(dir, candidate)
	if err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return candidate
	}
	sum := sha256.Sum256([]byte(threadID))
	return filepath.Join(dir, fmt.Sprintf("invalid-%x.jsonl", sum[:8]))
}

// Append writes one entry to the history file.
func (s *Session) Append(entry SessionEntry) error {
	var err error
	entry, err = s.prepareEntryForDurability(entry)
	if err != nil {
		return err
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if entry.Timestamp.IsZero() {
		entry.Timestamp = time.Now()
	}
	if entry.Sequence <= 0 {
		s.nextSeq++
		entry.Sequence = s.nextSeq
	} else if entry.Sequence > s.nextSeq {
		s.nextSeq = entry.Sequence
	}

	f, err := os.OpenFile(s.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	_ = f.Chmod(0600)
	defer f.Close()

	before, err := f.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	if err := json.NewEncoder(f).Encode(entry); err != nil {
		// Leave no partial line: the next entry would be glued to it and both
		// would be unreadable.
		_ = f.Truncate(before)
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	s.count++
	return nil
}

// repairTornTail makes the file end with a complete line. A crash or a full
// disk during a write can leave part of one. A last line that is a complete
// entry only gets its newline; anything else was never saved, and is cut off.
func repairTornTail(path string) error {
	f, err := os.OpenFile(path, os.O_RDWR, 0600)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer f.Close()
	size, err := f.Seek(0, io.SeekEnd)
	if err != nil || size == 0 {
		return err
	}
	const chunk = 64 << 10
	var tail []byte
	for start := size; start > 0; {
		n := min(int64(chunk), start)
		start -= n
		buf := make([]byte, n, n+int64(len(tail)))
		if _, err := f.ReadAt(buf, start); err != nil {
			return err
		}
		if i := bytes.LastIndexByte(buf, '\n'); i >= 0 {
			tail = append(buf[i+1:], tail...)
			break
		}
		tail = append(buf, tail...)
	}
	if len(tail) == 0 {
		return nil
	}
	if json.Valid(tail) {
		_, err = f.WriteAt([]byte("\n"), size)
	} else {
		err = f.Truncate(size - int64(len(tail)))
	}
	if err != nil {
		return err
	}
	return f.Sync()
}

// appendPendingResults saves inline, synthetic and placeholder results that
// were not already committed by an async handler. Keep the live batch intact.
func (s *Session) appendPendingResults(msg Message, iteration int) error {
	var pending []ToolResult
	for _, result := range msg.ToolResults {
		if !result.journaled {
			pending = append(pending, result)
		}
	}
	if len(pending) == 0 {
		return nil
	}
	msg.ToolResults = pending
	return s.AppendMessage(msg, iteration, TokenUsage{})
}

// ArchiveToolResults stores each payload before it enters the in-memory
// conversation. The returned live message keeps the full payload through the
// short retention window; persistence stores only internal archive metadata.
func (s *Session) ArchiveToolResults(msg Message) (Message, error) {
	if s == nil || len(msg.ToolResults) == 0 {
		return msg, nil
	}
	archived := msg
	archived.ToolResults = append([]ToolResult(nil), msg.ToolResults...)
	for i := range archived.ToolResults {
		if !shouldArchiveToolResult(archived.ToolResults[i]) {
			continue
		}
		result, err := s.archive.ArchiveOrKeep(archived.ToolResults[i])
		if err != nil {
			return msg, err
		}
		archived.ToolResults[i] = result
	}
	return archived, nil
}

func (s *Session) prepareEntryForDurability(entry SessionEntry) (SessionEntry, error) {
	// Linked attachments are one-shot inputs. Persist only a stable textual
	// receipt: remote access URLs are commonly signed bearer tokens and become
	// both unsafe and unusable when replayed after expiry or restart. Inline
	// chat images are content, not access: their bytes go to the thread
	// archive and the history keeps a reference.
	entry = s.archiveChatImages(entry)
	entry, _ = projectTransientAttachmentsFromEntry(entry, true)
	if s == nil || len(entry.ToolResults) == 0 {
		return entry, nil
	}
	entry.ToolResults = append([]ToolResult(nil), entry.ToolResults...)
	for i := range entry.ToolResults {
		if !shouldArchiveToolResult(entry.ToolResults[i]) {
			continue
		}
		result, err := s.archive.ArchiveOrKeep(entry.ToolResults[i])
		if err != nil {
			return SessionEntry{}, err
		}
		entry.ToolResults[i] = metadataOnlyArchivedToolResult(result)
	}
	return entry, nil
}

// archiveChatImages moves the bytes of inline chat images into the thread
// archive and leaves a reference in their place. An image that cannot be
// archived stays inline here and is then dropped with the usual receipt.
func (s *Session) archiveChatImages(entry SessionEntry) SessionEntry {
	var parts []ContentPart
	for i, part := range entry.Parts {
		if !isInlineChatImage(part) {
			continue
		}
		if parts == nil {
			parts = append([]ContentPart(nil), entry.Parts...)
		}
		ref, ok := "", false
		if s != nil {
			ref, ok = s.archive.ArchiveChatImage(part.ImageURL.URL)
		}
		if !ok {
			// Not kept: mark it as an ordinary one-shot attachment.
			parts[i] = ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "unarchived:"}}
			continue
		}
		parts[i].ImageURL = &ImageURL{URL: ref, Detail: part.ImageURL.Detail}
	}
	if parts != nil {
		entry.Parts = parts
	}
	return entry
}

// restoreChatImages loads archived chat images back into a message read from
// the session. An image the archive no longer has becomes the usual receipt.
func (s *Session) restoreChatImages(msg Message) Message {
	var parts []ContentPart
	for i, part := range msg.Parts {
		if !isArchivedChatImage(part) {
			continue
		}
		if parts == nil {
			parts = append([]ContentPart(nil), msg.Parts...)
		}
		if url, ok := s.archive.ReadChatImage(part.ImageURL.URL); ok {
			parts[i].ImageURL = &ImageURL{URL: url, Detail: part.ImageURL.Detail}
		}
	}
	if parts == nil {
		return msg
	}
	msg.Parts = parts
	// Whatever is still a reference could not be read.
	for i := range msg.Parts {
		if isArchivedChatImage(msg.Parts[i]) {
			msg.Parts[i].ImageURL = &ImageURL{URL: "unarchived:"}
		}
	}
	msg, _ = stripAttachmentsFromMessage(msg, true)
	return msg
}

// projectEntriesForModelLoad migrates legacy full-payload entries into the
// archive and always returns bounded projections. If an archive write fails,
// the in-memory fallback is still bounded and contains no image bytes.
func (s *Session) projectEntriesForModelLoad(entries []SessionEntry, toolResultBudget ...int) []SessionEntry {
	limit := historicalToolResultPerResultChars
	if len(toolResultBudget) > 0 {
		limit = max(0, min(toolResultBudget[0], 64_000))
	}
	projected := make([]SessionEntry, len(entries))
	for i, entry := range entries {
		projected[i] = entry
		if len(entry.ToolResults) == 0 {
			continue
		}
		projected[i].ToolResults = append([]ToolResult(nil), entry.ToolResults...)
		for j, original := range entry.ToolResults {
			if !shouldArchiveToolResult(original) {
				continue
			}
			archived := original
			var err error
			if isToolResultSHA256(original.SHA256) {
				var object archivedToolResultObject
				ref := original.ArchiveRef
				if ref == "" {
					ref = original.SHA256
				}
				object, err = s.archive.Read(ref)
				if err == nil {
					archived.Content = object.Content
					archived.Images = cloneToolImages(object.Images)
					archived.IsError = object.IsError
					archived.OriginalChars = object.OriginalChars
					archived.OriginalBytes = object.OriginalBytes
					archived.OriginalImageBytes = object.OriginalImageBytes
					archived.ContentIsPreview = false
				}
			} else {
				archived, err = s.archive.ArchiveOrKeep(original)
			}
			if err != nil {
				archived = original
				archived.Images = nil
				archived.Content = deterministicToolResultExcerpt(original.Content, limit)
				archived.ContentIsPreview = true
			}
			projected[i].ToolResults[j] = projectArchivedToolResult(archived, limit)
		}
	}
	return projected
}

func (s *Session) archiveEntriesForDurability(entries []SessionEntry) ([]SessionEntry, bool, error) {
	archivedEntries := make([]SessionEntry, len(entries))
	changed := false
	for i, entry := range entries {
		archivedEntries[i] = entry
		if len(entry.ToolResults) == 0 {
			continue
		}
		archivedEntries[i].ToolResults = append([]ToolResult(nil), entry.ToolResults...)
		for j, original := range entry.ToolResults {
			if !shouldArchiveToolResult(original) {
				continue
			}
			if isToolResultSHA256(original.SHA256) && original.Content == "" && len(original.Images) == 0 && original.ContentIsPreview {
				continue
			}
			archived, err := s.archive.ArchiveOrKeep(original)
			if err != nil {
				return nil, false, fmt.Errorf("archive legacy tool result %q: %w", original.CallID, err)
			}
			archivedEntries[i].ToolResults[j] = metadataOnlyArchivedToolResult(archived)
			changed = true
		}
	}
	return archivedEntries, changed, nil
}

// AppendMessage is a convenience to append a Message as a SessionEntry.
func (s *Session) AppendMessage(msg Message, iteration int, usage TokenUsage) error {
	if err := validateToolHistory([]Message{msg}); err != nil {
		return err
	}
	entry := SessionEntry{
		RealtimeTranscript: msg.RealtimeTranscript,
		RealtimeBackend:    msg.RealtimeBackend,
		Work:               cloneThreadWork(msg.Work),
		Timestamp:          time.Now(),
		Role:               msg.Role,
		Content:            msg.Content,
		Parts:              msg.Parts,
		ToolCalls:          msg.ToolCalls,
		ToolResults:        msg.ToolResults,
		Reasoning:          msg.Reasoning,
		ProviderState:      msg.ProviderState,
		EventIDs:           append([]string(nil), msg.EventIDs...),
		TokensIn:           usage.PromptTokens,
		TokensOut:          usage.CompletionTokens,
		Iteration:          iteration,
	}
	return s.Append(entry)
}

// EventIDs returns durable API inbox IDs already represented in the session.
// It is used only during thread restoration to close the crash window between
// appending the user message and marking its inbox record consumed.
func (s *Session) EventIDs() map[string]bool {
	ids := map[string]bool{}
	if s == nil {
		return ids
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	f, err := os.Open(s.path)
	if err != nil {
		return ids
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), maxSessionEntryBytes)
	for scanner.Scan() {
		var entry SessionEntry
		if json.Unmarshal(scanner.Bytes(), &entry) != nil {
			continue
		}
		for _, id := range entry.EventIDs {
			ids[id] = true
		}
	}
	return ids
}

// LoadTail reads the last n messages from the history file and converts them to Messages.
// Skips system messages and _compacted entries (compacted summaries are prepended as context).
func (s *Session) LoadTail(n int, toolResultBudget ...int) (messages []Message, compactedSummaries []string) {
	s.mu.Lock()
	defer s.mu.Unlock()

	f, err := os.Open(s.path)
	if err != nil {
		return nil, nil
	}
	defer f.Close()

	var entries []SessionEntry
	migrationSafe := true
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), maxSessionEntryBytes)
	for scanner.Scan() {
		var entry SessionEntry
		if json.Unmarshal(scanner.Bytes(), &entry) == nil {
			entries = append(entries, entry)
		} else {
			migrationSafe = false
		}
	}
	if scanner.Err() != nil {
		migrationSafe = false
	}
	entries = sanitizeLegacyDynamicEntries(entries)
	var attachmentProjectionCount int
	entries, attachmentProjectionCount = projectTransientAttachmentsFromEntries(entries, true)
	durableEntries, migrated, archiveErr := s.archiveEntriesForDurability(entries)
	if archiveErr == nil {
		entries = durableEntries
		if (migrated || attachmentProjectionCount > 0) && migrationSafe {
			if err := s.rewriteEntriesLocked(entries); err == nil {
				s.count = len(entries)
			}
		}
	}
	entries = s.projectEntriesForModelLoad(entries, toolResultBudget...)

	// Collect compacted summaries
	for _, e := range entries {
		if e.Role == "_compacted" && e.Summary != "" {
			compactedSummaries = append(compactedSummaries, appendFileRefText(e.Summary, e.Parts))
		}
	}

	// Filter to real messages only. Entries before the last summary are either
	// covered by it or were already outside the model's window when it was
	// written; the conversation continues after it.
	var real []SessionEntry
	for _, e := range entries {
		if e.Role == "_compacted" {
			real = nil
			continue
		}
		if e.Role == "system" {
			continue
		}
		real = append(real, e)
	}

	// Take tail
	if len(real) > n {
		real = real[len(real)-n:]
	}

	// Convert to Messages
	for _, e := range real {
		msg := Message{
			RealtimeTranscript: e.RealtimeTranscript,
			RealtimeBackend:    e.RealtimeBackend,
			Work:               cloneThreadWork(e.Work),
			Role:               e.Role,
			Content:            e.Content,
			Parts:              e.Parts,
			ToolCalls:          e.ToolCalls,
			ToolResults:        e.ToolResults,
			Reasoning:          e.Reasoning,
			ProviderState:      e.ProviderState,
			EventIDs:           append([]string(nil), e.EventIDs...),
		}
		msg = s.restoreChatImages(msg)
		// Normalize role: "tool_result" → "user" with ToolResults
		if e.Role == "tool_result" {
			msg.Role = "user"
		}
		// Async handlers commit independently. Restore a single provider
		// batch so one silent result cannot hide a sibling that needs a turn.
		if n := len(messages); n > 0 && pureToolResults(msg) && pureToolResults(messages[n-1]) {
			messages[n-1].ToolResults = append(messages[n-1].ToolResults, msg.ToolResults...)
			continue
		}
		messages = append(messages, msg)
	}

	// Sanitize: remove orphaned tool_results that have no matching tool_use
	messages = sanitizeToolPairs(messages)
	// Screen captures and other "latest" images are transient. Old session
	// files may contain raw frames from before this policy; never reload them
	// into a new process.
	evictReplacedToolImages(messages, 0)

	return messages, compactedSummaries
}

func pureToolResults(m Message) bool {
	return m.Role == "user" && len(m.ToolResults) > 0 && m.Content == "" && len(m.Parts) == 0 && len(m.EventIDs) == 0 && m.Work == nil
}

// LoadAfter returns durable session entries strictly newer than after. The
// cursor is the entry Sequence, not the current in-memory context index, so a
// consumer can keep observing a long-running thread even while its prompt is
// compacted or trimmed. Entries written before sequence support return no
// cursor and are intentionally excluded; callers use this endpoint only for
// fresh, live sessions.
func (s *Session) LoadAfter(after int64, limit int) (entries []SessionEntry, nextCursor int64, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	all, err := s.readEntriesLocked()
	if err != nil {
		if os.IsNotExist(err) {
			return []SessionEntry{}, after, nil
		}
		return nil, after, err
	}
	if limit <= 0 {
		limit = 500
	}
	// Transcript revisions retain their chronological position but have a new
	// cursor so live consumers can update the same turn without missing edits.
	sort.SliceStable(all, func(i, j int) bool { return all[i].Sequence < all[j].Sequence })
	capacity := limit
	if len(all) < capacity {
		capacity = len(all)
	}
	entries = make([]SessionEntry, 0, capacity)
	nextCursor = after
	for _, entry := range all {
		if entry.Sequence <= after {
			continue
		}
		archived, _, archiveErr := s.archiveEntriesForDurability([]SessionEntry{entry})
		if archiveErr != nil {
			return nil, nextCursor, archiveErr
		}
		// Readers of the history get the receipt, never image bytes.
		projected, _ := projectTransientAttachmentsFromEntry(archived[0], false)
		entries = append(entries, projected)
		if entry.Sequence > nextCursor {
			nextCursor = entry.Sequence
		}
		if len(entries) >= limit {
			break
		}
	}
	return entries, nextCursor, nil
}

// sanitizeToolPairs fixes mismatched tool_use/tool_result pairs that
// cause referential-integrity errors on strict providers (Moonshot via
// opencode-go, Anthropic). Every tool_result.CallID must point to an
// assistant tool_calls[].id earlier in the same payload, and every
// assistant tool_call must be followed by a tool result.
//
// Handles both directions:
//   - tool_result without matching tool_use → drop the tool_result.
//   - tool_use without matching tool_result → drop the tool_use from
//     the assistant message.
//
// pendingIDs are tool call IDs with async results still in flight —
// never strip those (the iteration barrier injects placeholders for
// them so the wire payload still pairs cleanly).
//
// Note: a previous version preserved image-bearing tool_results even
// when orphaned, on the theory that screenshots had to survive. That
// produced wire payloads with unpaired tool_call_ids that Moonshot
// 400'd on. Old screenshots are already evicted to text placeholders
// after the 3-image cap (see thinker.go), so dropping orphan-with-
// image entirely is safe and matches the protocol.
func sanitizeToolPairs(messages []Message, pendingIDs ...map[string]bool) []Message {
	pending := map[string]bool{}
	if len(pendingIDs) > 0 && pendingIDs[0] != nil {
		pending = pendingIDs[0]
	}
	messages, _ = projectMalformedToolHistory(messages)
	pairedCalls, pairedResults := matchToolPairs(messages)
	latest := map[string]toolPosition{}
	for i, m := range messages {
		for j, call := range m.ToolCalls {
			latest[call.ID] = toolPosition{i, j}
		}
	}

	var result []Message
	removed := 0
	for i, m := range messages {
		// Drop results without a preceding unmatched call occurrence.
		if len(m.ToolResults) > 0 {
			var valid []ToolResult
			for j, tr := range m.ToolResults {
				if _, paired := pairedResults[toolPosition{i, j}]; paired {
					valid = append(valid, tr)
				}
			}
			if len(valid) == 0 {
				removed++
				continue
			}
			m.ToolResults = valid
		}

		// Drop orphaned tool_uses (no matching tool_result + not pending).
		if len(m.ToolCalls) > 0 && m.Role == "assistant" {
			var valid []NativeToolCall
			for j, tc := range m.ToolCalls {
				position := toolPosition{i, j}
				_, paired := pairedCalls[position]
				if paired || (pending[tc.ID] && latest[tc.ID] == position) {
					valid = append(valid, tc)
				}
			}
			if len(valid) != len(m.ToolCalls) {
				removed += len(m.ToolCalls) - len(valid)
				m.ToolCalls = valid
				// ProviderState is an atomic copy of the original Responses
				// output. Once calls are removed, replaying it would resurrect
				// the orphaned calls; fall back to reconstruction instead.
				m.ProviderState = nil
			}
		}

		result = append(result, m)
	}

	if removed > 0 {
		logMsg("SESSION", fmt.Sprintf("sanitized: fixed %d orphaned tool pairs", removed))
	}
	return result
}

// NeedsCompaction returns true if the file is large enough to compact.
func (s *Session) NeedsCompaction() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.count > compactThreshold
}

// Compact summarizes old messages and rewrites the file.
// summarize is a function that takes messages text and returns a summary.
func (s *Session) Compact(summarize func(text string) string) {
	s.compact(compactKeepRecent, false, summarize)
}

func (s *Session) ForceCompact(keepRecent int, summarize func(text string) string) {
	if keepRecent < 1 {
		keepRecent = 1
	}
	s.compact(keepRecent, true, summarize)
}

func (s *Session) compact(keepRecent int, force bool, summarize func(text string) string) {
	s.compactMu.Lock()
	defer s.compactMu.Unlock()
	s.mu.Lock()
	entries, err := s.readEntriesLocked()
	if err != nil {
		s.mu.Unlock()
		return
	}

	entries = sanitizeLegacyDynamicEntries(entries)
	entries, _ = projectTransientAttachmentsFromEntries(entries, true)
	entries, _, err = s.archiveEntriesForDurability(entries)
	if err != nil {
		s.mu.Unlock()
		return
	}
	if !force && len(entries) <= compactThreshold {
		s.count = len(entries)
		s.mu.Unlock()
		return
	}
	if force && len(entries) <= keepRecent {
		s.count = len(entries)
		s.mu.Unlock()
		return
	}

	compactionEntries := s.projectEntriesForModelLoad(entries)
	combined, realCount, compactPrefix := buildCompactionInput(compactionEntries, keepRecent)
	if compactPrefix == 0 {
		s.mu.Unlock()
		return
	}
	revision := s.revision
	s.mu.Unlock()

	// Summarization can be arbitrary caller code. Run it outside the
	// session lock so callbacks can inspect session state without
	// deadlocking, and so a slow summarizer does not block appends.
	summaryText := ""
	if summarize != nil && combined != "" {
		if result := summarize(combined); result != "" {
			summaryText = result
		}
	}
	if summarize != nil && combined != "" && summaryText == "" {
		return
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.revision != revision {
		return
	}
	// Re-read after the unlocked summarization window so entries appended
	// concurrently are preserved when the file is rewritten.
	entries, err = s.readEntriesLocked()
	if err != nil {
		return
	}
	entries = sanitizeLegacyDynamicEntries(entries)
	entries, _ = projectTransientAttachmentsFromEntries(entries, true)
	entries, _, err = s.archiveEntriesForDurability(entries)
	if err != nil {
		return
	}
	if !force && len(entries) <= compactThreshold {
		s.count = len(entries)
		return
	}
	if force && len(entries) <= keepRecent {
		s.count = len(entries)
		return
	}
	if compactPrefix > len(entries) {
		return
	}
	recent := append([]SessionEntry(nil), entries[compactPrefix:]...)
	if summaryText == "" {
		summaryText = fmt.Sprintf("Compacted %d messages.", realCount)
	}

	compactedEntry := SessionEntry{
		Timestamp: time.Now(),
		Role:      "_compacted",
		Summary:   summaryText,
	}
	compactedEntry.OrigCount, compactedEntry.Parts = compactedEntryDetails(entries[:compactPrefix])

	// Rewrite file
	newEntries := append([]SessionEntry{compactedEntry}, recent...)
	if s.rewriteEntriesLocked(newEntries) == nil {
		s.count = len(newEntries)
	}
}

func (s *Session) rewriteEntriesLocked(entries []SessionEntry) error {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	for _, e := range entries {
		if err := enc.Encode(e); err != nil {
			return err
		}
	}
	// Compaction can displace results below the normal archival threshold.
	// Preserve the original payload AND its call-ID index before replacing the
	// journal. A request/journal snapshot alone cannot satisfy history_search.
	old, err := s.readEntriesLocked()
	if err != nil && !os.IsNotExist(err) {
		return err
	}
	if err := s.archiveOriginalToolResults(old); err != nil {
		return err
	}
	if err := atomicWriteFile(s.path, buf.Bytes(), 0600); err != nil {
		return err
	}
	s.revision++
	return nil
}

func (s *Session) archiveOriginalToolResults(entries []SessionEntry) error {
	for _, entry := range entries {
		for _, result := range entry.ToolResults {
			if result.CallID == "" || result.NotArchived {
				continue
			}
			if result.SHA256 != "" || result.ArchiveRef != "" || result.ContentIsPreview {
				// Metadata/previews must resolve to the full object; never index
				// an excerpt or empty metadata as the original observation.
				ref := result.SHA256
				if ref == "" {
					ref = result.ArchiveRef
				}
				if ref == "" {
					ref, _ = s.archive.RefForCall(result.CallID)
				}
				original, err := s.archive.Read(ref)
				if err != nil {
					return fmt.Errorf("preserve original tool result %q: %w", result.CallID, err)
				}
				result.SHA256 = original.SHA256
				result.ArchiveRef = toolResultArchiveRef(original.SHA256)
			}
			if _, err := s.archive.ArchiveOrKeep(result); err != nil {
				return fmt.Errorf("preserve original tool result %q: %w", result.CallID, err)
			}
		}
	}
	return nil
}

func (s *Session) readEntriesLocked() ([]SessionEntry, error) {
	f, err := os.Open(s.path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var entries []SessionEntry
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), maxSessionEntryBytes)
	for scanner.Scan() {
		var entry SessionEntry
		if json.Unmarshal(scanner.Bytes(), &entry) == nil {
			entries = append(entries, entry)
		}
	}
	return entries, scanner.Err()
}

// buildCompactionInput renders the oldest entries for the summarizer. covered
// is how many entries the text includes: only those may be replaced by the
// summary. A long history is summarized over several compactions, each one
// starting from the previous summary.
func buildCompactionInput(entries []SessionEntry, keepRecent int) (combined string, realCount, covered int) {
	limit := len(entries) - max(1, keepRecent)
	var out strings.Builder
	for covered < limit {
		e := entries[covered]
		text := compactionEntryText(e)
		if out.Len() > 0 && out.Len()+len(text) > maxCompactionInputBytes {
			break
		}
		out.WriteString(validToolResultPrefix(text, maxCompactionInputBytes))
		covered++
	}
	// Do not separate a call from its results.
	for cut := max(0, covered); cut > 0; cut-- {
		if len(entries[cut].ToolResults) == 0 {
			covered = cut
			break
		}
	}
	for _, e := range entries[:max(0, covered)] {
		if e.Role != "_compacted" && e.Role != "system" {
			realCount++
		}
	}
	return out.String(), realCount, max(0, covered)
}

func compactionEntryText(e SessionEntry) string {
	if e.Role == "_compacted" {
		if e.Summary == "" {
			return ""
		}
		// The earlier summary is all that is left of what it covers.
		return "[previous summary]\n" + excerptForCompaction(appendFileRefText(e.Summary, e.Parts), maxCompactionInputBytes/2) + "\n"
	}
	if e.Role == "system" {
		return ""
	}
	var out strings.Builder
	fmt.Fprintf(&out, "[%s]\n%s\n", e.Role, excerptForCompaction(appendFileRefText(e.Content, e.Parts), compactionInputMessagePreviewChars))
	if len(e.ToolCalls) > 0 {
		out.WriteString("Tool calls:\n")
		for _, call := range e.ToolCalls {
			fmt.Fprintf(&out, "- id=%s name=%s args=%v\n", call.ID, call.Name, call.Args)
		}
	}
	if len(e.ToolResults) > 0 {
		out.WriteString("Tool results:\n")
		for _, result := range e.ToolResults {
			fmt.Fprintf(&out, "- call_id=%s is_error=%v content:\n%s\n", result.CallID, result.IsError, excerptForCompaction(result.Content, toolResultContextPreviewChars))
		}
	}
	return out.String()
}

func sanitizeLegacyDynamicEntries(entries []SessionEntry) []SessionEntry {
	cleaned := make([]SessionEntry, 0, len(entries))
	for _, entry := range entries {
		if legacyEntryTargetsSystemThread(entry) {
			continue
		}
		content, systemSynthetic := stripLegacySystemThreadEvents(entry.Content)
		content, dynamicSynthetic := stripLegacyDynamicContext(content)
		synthetic := systemSynthetic || dynamicSynthetic
		if !synthetic {
			cleaned = append(cleaned, entry)
			continue
		}
		entry.Content = content
		if len(entry.Parts) > 0 {
			parts := make([]ContentPart, 0, len(entry.Parts))
			for _, part := range entry.Parts {
				if part.Type == "text" {
					if content != "" {
						part.Text = content
						parts = append(parts, part)
					}
					continue
				}
				parts = append(parts, part)
			}
			entry.Parts = parts
		}
		if content == "" && len(entry.Parts) == 0 && len(entry.ToolCalls) == 0 && len(entry.ToolResults) == 0 {
			continue
		}
		cleaned = append(cleaned, entry)
	}
	return cleaned
}

func legacyEntryTargetsSystemThread(entry SessionEntry) bool {
	for _, call := range entry.ToolCalls {
		if call.Args["id"] == "unconscious" {
			return true
		}
	}
	return false
}

// stripLegacySystemThreadEvents removes unconscious-thread startup notices
// written by cores that predate the System spawn visibility guard. Those
// notices disclosed a platform-managed target and its privileged tools to the
// main model. Keep other events from the same batch intact.
func stripLegacySystemThreadEvents(content string) (string, bool) {
	if !strings.Contains(content, "[thread:unconscious] started") {
		return content, false
	}
	lines := strings.Split(content, "\n")
	kept := make([]string, 0, len(lines))
	removed := false
	for _, line := range lines {
		if strings.HasPrefix(strings.TrimSpace(line), "• [thread:unconscious] started") {
			removed = true
			continue
		}
		kept = append(kept, line)
	}
	if !removed {
		return content, false
	}
	result := strings.TrimSpace(strings.Join(kept, "\n"))
	if strings.HasSuffix(result, "Events:") {
		result = ""
	}
	return result, true
}

// retiredChatImagesPath is the small file beside the history that lists the
// chat images the thread has retired from its requests.
func retiredChatImagesPath(sessionPath string) string {
	return strings.TrimSuffix(sessionPath, ".jsonl") + ".retired-images.json"
}

// RetiredChatImages returns the chat images retired before this process
// started, so they stay out of the requests after a restart.
func (s *Session) RetiredChatImages() []string {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	data, err := os.ReadFile(retiredChatImagesPath(s.path))
	if err != nil {
		return nil
	}
	var keys []string
	if json.Unmarshal(data, &keys) != nil {
		return nil
	}
	return keys
}

// SaveRetiredChatImages records which chat images have retired. A failed
// write only means those images return once after a restart.
func (s *Session) SaveRetiredChatImages(keys []string) {
	if s == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	path := retiredChatImagesPath(s.path)
	if len(keys) == 0 {
		os.Remove(path)
		return
	}
	if data, err := json.Marshal(keys); err == nil {
		_ = atomicWriteFile(path, data, 0600)
	}
}

// Delete removes the history file.
func (s *Session) Delete() {
	s.mu.Lock()
	defer s.mu.Unlock()
	os.Remove(s.path)
	os.Remove(retiredChatImagesPath(s.path))
}

// Reset removes the durable conversation journal while keeping the Session
// object usable. Reusing the same object matters for live thinkers: replacing
// the pointer during a reset can race an in-flight append and resurrect the
// deleted history through the old Session instance.
func (s *Session) Reset() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if err := os.Remove(s.path); err != nil && !os.IsNotExist(err) {
		return err
	}
	os.Remove(retiredChatImagesPath(s.path))
	s.revision++
	s.count = 0
	s.nextSeq = 0
	return nil
}

// Rename moves the on-disk history file when a thread's id changes.
// Best-effort: a missing source file (the thread had no entries yet)
// is treated as success so the caller can rename the in-memory record
// without worrying about whether disk state existed.
func (s *Session) Rename(newThreadID string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	dir := filepath.Dir(s.path)
	newPath := safeSessionPath(dir, newThreadID)
	if newPath == s.path {
		return nil
	}
	if _, err := os.Stat(s.path); err == nil {
		if err := os.Rename(s.path, newPath); err != nil {
			return err
		}
	}
	_ = os.Rename(retiredChatImagesPath(s.path), retiredChatImagesPath(newPath))
	s.path = newPath
	if s.archive != nil {
		if err := s.archive.RenameThread(newThreadID); err != nil {
			return err
		}
	}
	s.threadID = newThreadID
	return nil
}

// Count returns the approximate number of entries.
func (s *Session) Count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.count
}
