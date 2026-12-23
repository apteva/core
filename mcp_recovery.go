package core

import (
	"context"
	"errors"
	"sort"
	"sync"
	"time"
)

const (
	mcpRecoveryMaxDelay = 5 * time.Minute
	// mcpRecoveryAttemptTimeout leaves time for a server that is slow to start.
	mcpRecoveryAttemptTimeout = 3 * time.Minute
)

var mcpRecoveryFirstDelay = 5 * time.Second // shortened by tests

// mcpRecovery keeps trying the configured MCP servers that have no connection.
type mcpRecovery struct {
	mu      sync.Mutex
	missing map[string]*missingMCP
}

type missingMCP struct {
	cfg    MCPServerConfig
	ctx    context.Context // ends when the server is no longer missing, or at shutdown
	cancel context.CancelFunc

	attempts  int
	lastError string
	since     time.Time
	nextRetry time.Time // zero while an attempt runs
}

// trackMissingMCP brings the list of missing servers in line with the
// configuration and the live connections, and starts a retry for each new one.
// It runs on main's loop. failures holds the errors of attempts just made.
func (t *Thinker) trackMissingMCP(failures map[string]error) {
	if t.threadID != "main" || t.config == nil {
		return
	}
	live := map[string]bool{}
	for _, srv := range t.mcpServers {
		live[srv.GetName()] = true
	}
	wanted := map[string]MCPServerConfig{}
	for _, cfg := range t.config.GetMCPServers() {
		if !live[cfg.Name] {
			wanted[cfg.Name] = cfg
		}
	}
	r := &t.mcpRecovery
	r.mu.Lock()
	defer r.mu.Unlock()
	for name, m := range r.missing {
		if cfg, ok := wanted[name]; !ok || !sameMCPConnection(cfg, m.cfg) {
			m.cancel()
			delete(r.missing, name)
		}
	}
	if t.stopping() {
		return
	}
	for name, cfg := range wanted {
		if r.missing[name] != nil {
			continue
		}
		if r.missing == nil {
			r.missing = map[string]*missingMCP{}
		}
		now := time.Now()
		m := &missingMCP{cfg: cfg, since: now, nextRetry: now.Add(mcpRecoveryFirstDelay), lastError: "no connection was made at start"}
		if err := failures[name]; err != nil {
			m.lastError = shortMCPError(err)
		}
		m.ctx, m.cancel = context.WithCancel(context.Background())
		r.missing[name] = m
		go t.recoverMCP(m)
	}
}

func (t *Thinker) stopping() bool {
	select {
	case <-t.quit:
		return true
	default:
		return t.shuttingDown.Load()
	}
}

// recoverMCP connects one missing server, waiting longer after each failure. It
// ends when the server is connected or no longer wanted, and at shutdown.
func (t *Thinker) recoverMCP(m *missingMCP) {
	defer m.cancel()
	go func() {
		select {
		case <-t.quit:
			m.cancel()
		case <-m.ctx.Done():
		}
	}()
	for delay := mcpRecoveryFirstDelay; ; delay = min(delay*2, mcpRecoveryMaxDelay) {
		select {
		case <-m.ctx.Done():
			return
		case <-time.After(delay):
		}
		t.mcpRecovery.mu.Lock()
		m.nextRetry = time.Time{}
		t.mcpRecovery.mu.Unlock()

		ctx, cancel := context.WithTimeout(m.ctx, mcpRecoveryAttemptTimeout)
		staged := stageMCP(ctx, m.cfg, connectAnyMCPContext)
		cancel()
		err := staged.err
		if err == nil {
			err = t.commitRecoveredMCP(m, staged)
		}
		if m.ctx.Err() != nil {
			return
		}
		if err == nil {
			err = errors.New("connected, but not put in use")
		}
		t.mcpRecovery.mu.Lock()
		m.attempts++
		m.lastError = shortMCPError(err)
		m.nextRetry = time.Now().Add(min(delay*2, mcpRecoveryMaxDelay))
		t.mcpRecovery.mu.Unlock()
	}
}

// commitRecoveredMCP puts the connection in use on the loop. trackMissingMCP,
// called by the commit, then ends m.
func (t *Thinker) commitRecoveredMCP(m *missingMCP, server *stagedMCP) error {
	staged := &stagedMCPSet{servers: map[string]*stagedMCP{m.cfg.Name: server}}
	// Quiet: the tools are there for the next turn, but do not start one.
	err := t.mutateRuntimeQuietly(func() error {
		if !staged.claim() {
			return errMCPClosed
		}
		defer staged.closeAll()
		if t.stopping() {
			return errMCPClosed
		}
		if m.ctx.Err() != nil {
			return m.ctx.Err()
		}
		if err := t.commitMCP(t.config.GetMCPServers(), staged, func([]MCPServerConfig) error { return nil }); err != nil {
			return err
		}
		logMsg("MCP", "connected after a failure: "+m.cfg.Name)
		t.publishRuntimeStatus()
		t.publishContextStatus()
		return nil
	})
	if staged.claim() { // the loop ended before it ran
		staged.closeAll()
	}
	return err
}

func shortMCPError(err error) string {
	text := withoutURL(err).Error()
	if len(text) > 300 {
		text = text[:300] + "…"
	}
	return text
}

// missingMCPStatus is the /status view of a configured server that is down.
type missingMCPStatus struct {
	Name       string `json:"name"`
	Attempts   int    `json:"attempts"` // background attempts that failed
	LastError  string `json:"last_error"`
	Since      string `json:"since"`
	NextRetry  string `json:"next_retry_at,omitempty"`
	Connecting bool   `json:"connecting,omitempty"`
}

func (t *Thinker) missingMCPStatus() []missingMCPStatus {
	r := &t.mcpRecovery
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []missingMCPStatus
	for name, m := range r.missing {
		s := missingMCPStatus{Name: name, Attempts: m.attempts, LastError: m.lastError, Since: m.since.UTC().Format(time.RFC3339), Connecting: m.nextRetry.IsZero()}
		if !s.Connecting {
			s.NextRetry = m.nextRetry.UTC().Format(time.RFC3339)
		}
		out = append(out, s)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}
