package core

import (
	"testing"
	"time"
)

func TestRealtimeCallWithoutBridgeEnds(t *testing.T) {
	previous := audioBridgeTTL
	audioBridgeTTL = 150 * time.Millisecond
	t.Cleanup(func() { audioBridgeTTL = previous })
	spawn := func(t *testing.T, deferred bool) *Thinker {
		parent := realtimeSpawnFixture(t, &fakeRealtimeProvider{})
		opts := SpawnOpts{Realtime: true, Ephemeral: true, ProviderName: "fake-realtime", DeferRun: deferred, BridgeDisconnectTTL: 20 * time.Millisecond, AudioIn: make(chan []byte, 8), AudioOut: make(chan RealtimeAudioFrame, 8)}
		if err := parent.threads.SpawnWithOpts("call", "Answer.", nil, opts); err != nil {
			t.Fatal(err)
		}
		if deferred {
			if err := parent.threads.Start("call"); err != nil {
				t.Fatal(err)
			}
		}
		return parent
	}
	for _, deferred := range []bool{false, true} {
		parent := spawn(t, deferred)
		time.Sleep(60 * time.Millisecond)
		if parent.threads.Count() != 1 {
			t.Fatal("call ended before its token expired; an outbound call may still be ringing")
		}
		waitRecovery(t, func() bool { return parent.threads.Count() == 0 })
	}
	t.Run("connected", func(t *testing.T) {
		parent := spawn(t, false)
		parent.threads.realtimeBridgeConnected("call")
		time.Sleep(250 * time.Millisecond)
		if parent.threads.Count() != 1 {
			t.Fatal("a connected call was ended")
		}
	})
	t.Run("renewed but never used", func(t *testing.T) {
		parent := spawn(t, false)
		parent.threads.realtimeBridgeConnected("call")
		parent.threads.realtimeBridgeDisconnected("call")
		if _, err := parent.threads.RenewRealtimeAudioToken("call"); err != nil {
			t.Fatal(err)
		}
		waitRecovery(t, func() bool { return parent.threads.Count() == 0 })
	})
	t.Run("renamed", func(t *testing.T) {
		parent := spawn(t, false)
		_, call := parent.threads.findManagedThread("call")
		waitRecovery(t, func() bool {
			call.Thinker.mutationMu.Lock()
			defer call.Thinker.mutationMu.Unlock()
			return call.Thinker.runtimeRunning
		})
		if err := parent.threads.Rename("call", "caller-anna"); err != nil {
			t.Fatal(err)
		}
		waitRecovery(t, func() bool { return parent.threads.Count() == 0 })
	})
}

func TestRealtimeCleanupReleasesOutputState(t *testing.T) {
	parent := realtimeSpawnFixture(t, &fakeRealtimeProvider{})
	output := make(chan RealtimeAudioFrame, 8)
	if err := parent.threads.SpawnWithOpts("call", "Answer.", nil, SpawnOpts{Realtime: true, Ephemeral: true, ProviderName: "fake-realtime", AudioOut: output}); err != nil {
		t.Fatal(err)
	}
	audioOutputGateFor(output) // any interruption or bridge write creates it
	parent.threads.Kill("call")
	audioBridgeMu.Lock()
	defer audioBridgeMu.Unlock()
	if audioOutputGates[output] != nil || audioBridgeCarried[output] != nil {
		t.Fatal("output state of a finished call is kept for the life of the process")
	}
}

func TestRealtimeBridgeFollowsRename(t *testing.T) {
	rt, _ := completionFixture(t)
	f := newReplacementBridgeFixture(t, "call", rt)
	conn := f.dial(t)
	waitRecovery(t, func() bool { return audioBridgeAttached("call") })
	manager := f.thinker.threads
	manager.mu.Lock()
	thread := manager.threads["call"]
	delete(manager.threads, "call")
	thread.ID = "caller-anna"
	manager.threads["caller-anna"] = thread
	other := &Thread{ID: "call", IsRealtime: true, bridgeConnected: true}
	manager.threads["call"] = other
	manager.mu.Unlock()
	renameAudioBridgeThread("call", "caller-anna")
	_ = conn.Close()
	waitForRealtimeBridgeEvent(t, f.thinker.telemetry, "caller-anna", "realtime.bridge_disconnected")
	waitRecovery(t, func() bool { manager.mu.RLock(); defer manager.mu.RUnlock(); return !thread.bridgeConnected })
	manager.mu.RLock()
	defer manager.mu.RUnlock()
	if !other.bridgeConnected {
		t.Fatal("disconnect reported on another call that took the old name")
	}
}
