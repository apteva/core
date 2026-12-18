package core

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
)

// Compaction keeps the journal the size of what it holds. Writers only append,
// so every replaced or dropped record, with its content and embedding, would
// otherwise stay in the file and in memory for the life of the agent.
//
// A compacted journal holds the forget markers and the active records, nothing
// else. Forget markers are privacy policy and are never removed. An active
// record that ended a chain of replacements keeps the chain's first id in
// Root, because that id is the one a writer with deterministic ids pushes
// again; the dead links in between are not needed to find the record.
//
// The new file is written whole, synced and renamed over the old one, so a
// crash leaves either the old journal or the new one.

// indexJournalLocked builds the lookups derived from ms.records.
func (ms *MemoryStore) indexJournalLocked() {
	ms.roots = map[string]bool{}
	ms.forgotten = map[string]bool{}
	for _, rec := range ms.records {
		if rec.Root != "" {
			ms.roots[rec.Root] = true
		}
		if rec.ForgottenThread != "" {
			ms.forgotten[rec.ForgottenThread] = true
		}
	}
}

// deadCountLocked counts the journal records compaction would remove.
func (ms *MemoryStore) deadCountLocked() int {
	ms.ensureActiveLocked()
	if ms.forgotten == nil {
		ms.indexJournalLocked()
	}
	return len(ms.records) - len(ms.active) - len(ms.forgotten)
}

// rootLocked returns the first id of the chain of replacements a record ends,
// or "" for a record that replaced nothing.
func (ms *MemoryStore) rootLocked(rec MemoryRecord) string {
	root := ""
	seen := map[string]bool{rec.ID: true}
	for {
		if rec.Root != "" {
			return rec.Root
		}
		if rec.Supersedes == "" || seen[rec.Supersedes] {
			return root
		}
		root = rec.Supersedes
		seen[root] = true
		index, ok := ms.byID[root]
		if !ok {
			return root
		}
		rec = ms.records[index]
	}
}

// compactAfterLoad removes whatever dead records the journal held at start.
func (ms *MemoryStore) compactAfterLoad() {
	ms.mu.Lock()
	defer ms.mu.Unlock()
	if ms.deadCountLocked() == 0 {
		return
	}
	if err := ms.compactLocked(); err != nil {
		logMsg("MEMORY", fmt.Sprintf("journal compaction failed, keeping the journal as it is: %v", err))
	}
}

// compactIfDueLocked compacts once the dead records are both numerous and at
// least as many as the live ones. It never fails the write it follows.
func (ms *MemoryStore) compactIfDueLocked() {
	dead := ms.deadCountLocked()
	if dead < memoryCompactMinDead || dead < len(ms.active) || dead < ms.compactHold {
		return
	}
	if err := ms.compactLocked(); err != nil {
		// Do not rewrite a large file on every append while the cause lasts.
		ms.compactHold = dead * 2
		logMsg("MEMORY", fmt.Sprintf("journal compaction failed, keeping the journal as it is: %v", err))
	}
}

// compactLocked rewrites the journal to the forget markers followed by the
// active records. What a thread can recall does not change, so no generation
// moves.
func (ms *MemoryStore) compactLocked() error {
	// Never rename over something that is not an ordinary journal file.
	if info, err := os.Lstat(ms.path); err != nil || !info.Mode().IsRegular() {
		return fmt.Errorf("journal is not a regular file")
	}
	ms.ensureActiveLocked()
	before := len(ms.records)
	kept := make([]MemoryRecord, 0, len(ms.active)+len(ms.forgotten))
	marked := map[string]bool{}
	for _, rec := range ms.records {
		if rec.ForgottenThread != "" && !marked[rec.ForgottenThread] {
			marked[rec.ForgottenThread] = true
			kept = append(kept, rec)
		}
	}
	for _, id := range ms.activeOrder {
		rec, ok := ms.active[id]
		if !ok {
			continue
		}
		rec.Root = ms.rootLocked(rec)
		kept = append(kept, rec)
	}
	var payload bytes.Buffer
	enc := json.NewEncoder(&payload)
	for i := range kept {
		if err := enc.Encode(&kept[i]); err != nil {
			return err
		}
	}
	if err := atomicWriteFile(ms.path, payload.Bytes(), 0600); err != nil {
		return err
	}
	ms.records = kept
	ms.byID = make(map[string]int, len(kept))
	for i, rec := range kept {
		ms.byID[rec.ID] = i
		if rec.ForgottenThread == "" {
			ms.active[rec.ID] = rec
		}
	}
	ms.indexJournalLocked()
	ms.compactHold = 0
	logMsg("MEMORY", fmt.Sprintf("journal compacted: %d records → %d (%d active)", before, len(kept), len(ms.active)))
	return nil
}
