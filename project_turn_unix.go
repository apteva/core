//go:build !windows

package core

import (
	"os"
	"syscall"
)

const errTurnBusy = syscall.EWOULDBLOCK

func lockTurn(f *os.File) error { return syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) }
