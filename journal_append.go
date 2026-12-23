package core

import (
	"bufio"
	"errors"
	"io"
	"os"
)

// appendJournalBytes appends whole JSONL lines to a journal and syncs them. A
// write that fails halfway is cut off again. If an earlier process died in the
// middle of a line, that fragment is closed with a newline first, so the new
// line is never glued to it.
func appendJournalBytes(path string, lines []byte) error {
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_RDWR, 0600)
	if err != nil {
		return err
	}
	defer f.Close()
	_ = f.Chmod(0600)
	info, err := f.Stat()
	if err != nil {
		return err
	}
	size := info.Size()
	if info.Mode().IsRegular() && size > 0 {
		var last [1]byte
		if _, err := f.ReadAt(last[:], size-1); err != nil {
			return err
		}
		if last[0] != '\n' {
			lines = append([]byte{'\n'}, lines...)
		}
	}
	_, err = f.Write(lines)
	if err == nil {
		err = f.Sync()
	}
	if err != nil && info.Mode().IsRegular() {
		_ = f.Truncate(size)
		_ = f.Sync()
	}
	return err
}

// readJournalLines calls visit for every line of r without its newline. A line
// longer than limit is reported with oversize set and no content; limit 0
// means no limit. complete is false for a last line that has no newline yet.
// The slice is only valid during the call. visit returns false to stop.
func readJournalLines(r io.Reader, limit int, visit func(line []byte, oversize, complete bool) (bool, error)) error {
	reader := bufio.NewReaderSize(r, 64*1024)
	var line []byte
	oversize, started := false, false
	for {
		part, err := reader.ReadSlice('\n')
		if len(part) > 0 {
			started = true
		}
		complete := err == nil
		if complete {
			part = part[:len(part)-1]
		}
		if !oversize {
			if limit > 0 && len(line)+len(part) > limit {
				oversize, line = true, nil
			} else {
				line = append(line, part...)
			}
		}
		if errors.Is(err, bufio.ErrBufferFull) {
			continue
		}
		if err != nil && !errors.Is(err, io.EOF) {
			return err
		}
		if !started {
			return nil
		}
		more, visitErr := visit(line, oversize, complete)
		if visitErr != nil || !more || !complete {
			return visitErr
		}
		line, oversize, started = line[:0], false, false
	}
}
