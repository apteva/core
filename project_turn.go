package core

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"time"
)

// Server runs a project's agents on one host. A file descriptor owns a slot
// across processes and the kernel releases it even on an unclean exit.
// Asynchronous tool calls retain the turn until their handlers return.
type projectTurn struct {
	file *os.File
	refs atomic.Int64
}

func (turn *projectTurn) retain() *projectTurn {
	if turn != nil {
		turn.refs.Add(1)
	}
	return turn
}
func (turn *projectTurn) release() {
	if turn != nil && turn.refs.Add(-1) == 0 {
		turn.file.Close()
	}
}
func acquireProjectTurn(ctx context.Context, quit <-chan struct{}) (*projectTurn, error) {
	dir := os.Getenv("APTEVA_TURN_DIR")
	if dir == "" {
		return nil, nil
	}
	limit, err := strconv.Atoi(os.Getenv("APTEVA_TURN_LIMIT"))
	if err != nil || limit < 1 || limit > 10000 {
		return nil, errors.New("invalid project turn limit")
	}
	for {
		for i := 0; i < limit; i++ {
			f, err := os.OpenFile(filepath.Join(dir, strconv.Itoa(i)), os.O_CREATE|os.O_RDWR, 0600)
			if err != nil {
				return nil, err
			}
			err = lockTurn(f)
			if err == nil {
				return (&projectTurn{file: f}).retain(), nil
			}
			f.Close()
			if !errors.Is(err, errTurnBusy) {
				return nil, err
			}
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-quit:
			return nil, context.Canceled
		case <-time.After(25 * time.Millisecond):
		}
	}
}
