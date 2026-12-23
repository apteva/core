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
// A compacted journal holds the forget markers, the ids described below and the
// active records, nothing else. Forget markers are privacy policy and are never
// removed. An active
// record that ended a chain of replacements keeps the chain's first id in
// Root, because that id is the one a writer with deterministic ids pushes
// again; the dead links in between are not needed to find the record.
//
// The flush writer and the learner derive a record's id from what it says and
// save nothing under an id that is already known. That is what keeps a fact a
// person deleted from coming back when the same words are read again, so those
// ids outlive the record: a tombstone with the id and no content stays.
//
// The new file is written whole, synced and renamed over the old one, so a
// crash leaves either the old journal or the new one. Lines the loader could
// not read are first saved to memory.jsonl.unreadable.

// keptDrop reports whether the record is a tombstone written by compaction.
// Every other writer states a reason.
func (r MemoryRecord) keptDrop() bool {
	return r.Tombstone && r.Reason == "" && r.IDTarget != ""
}

// contentDerivedID reports whether the writer of this record made its id from
// its content and refuses to write the same id twice.
func contentDerivedID(r MemoryRecord) bool {
	origin := memoryRecordOrigin(r)
	return origin == MemoryOriginFlush || origin == MemoryOriginLearner
}

func (ms *MemoryStore) unreadablePath() string { return ms.path + ".unreadable" }

// droppedIDsLocked returns the tombstones a compaction keeps.
func (ms *MemoryStore) droppedIDsLocked() []MemoryRecord {
	known := map[string]bool{}
	for id, rec := range ms.active {
		known[id] = true
		known[ms.rootLocked(rec)] = true
	}
	var kept []MemoryRecord
	keep := func(id string, rec MemoryRecord) {
		if id == "" || known[id] {
			return
		}
		known[id] = true
		kept = append(kept, MemoryRecord{ID: rec.ID, TS: rec.TS, Tombstone: true, IDTarget: id})
	}
	for _, rec := range ms.records {
		if !rec.Tombstone {
			continue
		}
		if rec.keptDrop() {
			keep(rec.IDTarget, rec)
			continue
		}
		index, held := ms.byID[rec.IDTarget]
		if !held {
			continue
		}
		dropped := ms.records[index]
		if ms.forgottenLocked(dropped.Scope) {
			continue // the forget marker already refuses its thread
		}
		// The first record of the chain has the derived id. Once it is
		// compacted away, only Root still names it.
		if root := ms.rootLocked(dropped); root != "" {
			if index, held := ms.byID[root]; held && contentDerivedID(ms.records[index]) || !held && memoryRecordOrigin(dropped) != MemoryOriginAPI {
				keep(root, rec)
			}
		} else if contentDerivedID(dropped) {
			keep(dropped.ID, rec)
		}
	}
	return kept
}

// saveUnreadableLocked moves the lines load could not read next to the
// journal, so rewriting it does not erase them.
func (ms *MemoryStore) saveUnreadableLocked() error {
	if len(ms.unreadable) == 0 {
		return nil
	}
	payload := append(bytes.Join(ms.unreadable, []byte("\n")), '\n')
	if err := appendJournalBytes(ms.unreadablePath(), payload); err != nil {
		return fmt.Errorf("save unreadable lines: %w", err)
	}
	logMsg("MEMORY", fmt.Sprintf("%d unreadable journal lines moved to %s", len(ms.unreadable), ms.unreadablePath()))
	ms.unreadable = nil
	return nil
}

// indexJournalLocked builds the lookups derived from ms.records.
func (ms *MemoryStore) indexJournalLocked() {
	ms.roots = map[string]bool{}
	ms.forgotten = map[string]bool{}
	ms.keptDrops = 0
	for _, rec := range ms.records {
		if rec.keptDrop() {
			ms.roots[rec.IDTarget] = true
			ms.keptDrops++
		}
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
	return len(ms.records) - len(ms.active) - len(ms.forgotten) - ms.keptDrops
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

// compactLocked rewrites the journal to the forget markers, the kept ids and
// the active records. What a thread can recall does not change, so no generation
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
	kept = append(kept, ms.droppedIDsLocked()...)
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
	if err := ms.saveUnreadableLocked(); err != nil {
		return err
	}
	if err := atomicWriteFile(ms.path, payload.Bytes(), 0600); err != nil {
		return err
	}
	ms.records = kept
	ms.byID = make(map[string]int, len(kept))
	for i, rec := range kept {
		ms.byID[rec.ID] = i
		if rec.ForgottenThread == "" && !rec.Tombstone {
			ms.active[rec.ID] = rec
		}
	}
	ms.indexJournalLocked()
	ms.compactHold = 0
	logMsg("MEMORY", fmt.Sprintf("journal compacted: %d records → %d (%d active)", before, len(kept), len(ms.active)))
	return nil
}
