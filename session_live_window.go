package core

import "time"

// The live conversation is the end of the journal. When it is shortened, only
// the entries it held may be replaced: older ones were never seen by whoever
// wrote the summary, and wait for the normal journal compaction.

// liveWindowStart is the index of the first journal entry that belongs to a
// live conversation of n messages.
func liveWindowStart(entries []SessionEntry, n int) int {
	for i := len(entries) - 1; i >= 0; i-- {
		if entries[i].Role == "_compacted" {
			return i + 1
		}
		if entries[i].Role == "system" {
			continue
		}
		if n == 0 {
			return i + 1
		}
		n--
	}
	return 0
}

// liveMessageCount counts the messages the journal has an entry for.
func liveMessageCount(messages []Message) int {
	n := 0
	for _, m := range messages {
		if m.Role != "system" && !m.RequestContext {
			n++
		}
	}
	return n
}

// replaceLivePrefix puts summary in the place of the older part of a live
// conversation of live messages, keeping its last retained ones as they are.
func (s *Session) replaceLivePrefix(summary string, live, retained int) error {
	s.compactMu.Lock()
	defer s.compactMu.Unlock()
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, err := s.readEntriesLocked()
	if err != nil {
		return err
	}
	start := liveWindowStart(entries, live)
	end := max(start, liveWindowStart(entries, retained))
	if start == end {
		return nil
	}
	compacted := SessionEntry{Timestamp: time.Now(), Role: "_compacted", Summary: summary}
	compacted.OrigCount, compacted.Parts = compactedEntryDetails(entries[start:end])
	next := append([]SessionEntry(nil), entries[:start]...)
	next = append(next, compacted)
	next = append(next, entries[end:]...)
	if err := s.rewriteEntriesLocked(next); err != nil {
		return err
	}
	s.count = len(next)
	return nil
}

// compactedEntryDetails returns how many messages a summary replaces and their
// file references. The references are kept apart from the model-written text,
// so summarizing cannot drop or rewrite opaque handles.
func compactedEntryDetails(entries []SessionEntry) (count int, refs []ContentPart) {
	seen := map[FileRef]bool{}
	for _, entry := range entries {
		if entry.Role != "_compacted" && entry.Role != "system" {
			count++
		}
		for _, part := range entry.Parts {
			if part.Type == "file_ref" && part.FileRef != nil && !seen[*part.FileRef] {
				seen[*part.FileRef] = true
				refs = append(refs, cloneContentParts([]ContentPart{part})...)
			}
		}
	}
	return count, refs
}
