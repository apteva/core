package core

import (
	"testing"
	"time"
)

// A rename may arrive while the thread's loop is just starting. The race
// detector is what fails here.
func TestRenameWhileThreadStarts(t *testing.T) {
	for range 200 {
		th := &Thinker{threadID: "before", quit: make(chan struct{})}
		done := make(chan struct{})
		go func() {
			defer close(done)
			th.beginRuntime()
			_ = th.threadID
			th.applyRuntimeMutations()
			time.Sleep(50 * time.Microsecond)
			th.applyRuntimeMutations()
			th.endRuntime()
		}()
		_ = th.mutateRuntime(func() error { th.threadID = "after"; return nil })
		<-done
	}
}
