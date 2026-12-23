package core

import (
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"sync"
)

var archiveBudgets = struct {
	sync.Mutex
	used map[string]int64
	// epoch moves when an archive directory is deleted by a history reset, so
	// archive objects that are still in use drop what they remember of it.
	epoch map[string]uint64
	// refused counts the results that were not archived for lack of space.
	refused map[string]int64
}{used: map[string]int64{}, epoch: map[string]uint64{}, refused: map[string]int64{}}

// errArchiveFull is returned when a write would pass the archive's size limit.
// The archive is audit history, so nothing is deleted to make room: the agent
// keeps running, the result is marked as not archived, and /status shows it.
var errArchiveFull = errors.New("tool archive capacity exceeded")

func archiveLimitBytes() int64 {
	if configured, err := strconv.ParseInt(os.Getenv("APTEVA_TOOL_ARCHIVE_MAX_BYTES"), 10, 64); err == nil && configured > 0 {
		return configured
	}
	return 1 << 30
}

// archiveUsedLocked returns the bytes under root, counted once from disk.
func archiveUsedLocked(root string) (int64, error) {
	used, ok := archiveBudgets.used[root]
	if !ok {
		err := filepath.WalkDir(root, func(_ string, d fs.DirEntry, e error) error {
			if os.IsNotExist(e) {
				return nil
			}
			if e != nil {
				return e
			}
			if !d.IsDir() {
				i, e := d.Info()
				if e != nil {
					return e
				}
				used += i.Size()
			}
			return nil
		})
		if err != nil {
			return 0, err
		}
		archiveBudgets.used[root] = used
	}
	return used, nil
}

// reserveArchiveBytes bounds disk growth without deleting audit history. The
// host can raise the limit. headroom allows a quarter more, for the snapshots
// context recovery cannot do without: they are rare, and refusing one would
// leave a thread unable to shrink its context.
func reserveArchiveBytes(root string, n int64, headroom bool) (func(bool), error) {
	root, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	limit := archiveLimitBytes()
	archiveBudgets.Lock()
	defer archiveBudgets.Unlock()
	used, err := archiveUsedLocked(root)
	if err != nil {
		return nil, err
	}
	allowed := limit
	if headroom {
		allowed += limit / 4
	}
	if n > allowed-used {
		return nil, fmt.Errorf("%w (%d bytes); increase APTEVA_TOOL_ARCHIVE_MAX_BYTES or archive history", errArchiveFull, limit)
	}
	archiveBudgets.used[root] = used + n
	epoch := archiveBudgets.epoch[root]
	return func(committed bool) {
		if !committed {
			archiveBudgets.Lock()
			defer archiveBudgets.Unlock()
			if archiveBudgets.epoch[root] == epoch {
				archiveBudgets.used[root] -= n
			}
		}
	}, nil
}

// forgetArchive drops the accounting of an archive whose directory was deleted.
func forgetArchive(root string) {
	root, err := filepath.Abs(root)
	if err != nil {
		return
	}
	archiveBudgets.Lock()
	defer archiveBudgets.Unlock()
	delete(archiveBudgets.used, root)
	delete(archiveBudgets.refused, root)
	archiveBudgets.epoch[root]++
}

func archiveEpoch(root string) uint64 {
	root, err := filepath.Abs(root)
	if err != nil {
		return 0
	}
	archiveBudgets.Lock()
	defer archiveBudgets.Unlock()
	return archiveBudgets.epoch[root]
}

// noteArchiveRefused counts one result that was not archived and returns the
// count so far.
func noteArchiveRefused(root string) int64 {
	root, err := filepath.Abs(root)
	if err != nil {
		return 0
	}
	archiveBudgets.Lock()
	defer archiveBudgets.Unlock()
	archiveBudgets.refused[root]++
	return archiveBudgets.refused[root]
}

// toolArchiveStatus is the /status view of the archive.
type toolArchiveStatus struct {
	UsedBytes   int64 `json:"used_bytes"`
	LimitBytes  int64 `json:"limit_bytes"`
	NotArchived int64 `json:"not_archived"` // results refused since start because the archive was full
	Full        bool  `json:"full"`
}

func archiveStatus(root string) (toolArchiveStatus, error) {
	root, err := filepath.Abs(root)
	if err != nil {
		return toolArchiveStatus{}, err
	}
	archiveBudgets.Lock()
	defer archiveBudgets.Unlock()
	used, err := archiveUsedLocked(root)
	refused := archiveBudgets.refused[root]
	limit := archiveLimitBytes()
	return toolArchiveStatus{UsedBytes: used, LimitBytes: limit, NotArchived: refused, Full: refused > 0 || used >= limit}, err
}
