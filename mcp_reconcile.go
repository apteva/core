package core

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"time"
)

// MCPReplacementError reports the connections a configuration change needed
// that could not be made. The previous configuration stays in place.
type MCPReplacementError struct {
	Connected, Attempted int
	Failed               []string
}

func (e *MCPReplacementError) Error() string {
	return fmt.Sprintf("MCP replacement failed: connected %d of %d (failed: %s); previous configuration retained",
		e.Connected, e.Attempted, strings.Join(e.Failed, ", "))
}

const (
	// mcpUpdateTimeout bounds the connections one configuration change makes.
	mcpUpdateTimeout = time.Minute
	// mcpRetryAttemptTimeout bounds the one attempt a change gives a saved
	// server that was already down. Later attempts run in the background.
	mcpRetryAttemptTimeout = 5 * time.Second
	mcpUpdateMaxPlans      = 3
)

// errMCPPlanChanged says that the connections staged for a change are not the
// ones it needs any more.
var errMCPPlanChanged = errors.New("MCP servers changed while the update was connecting")

// sameMCPConnection reports whether two entries lead to the same server.
func sameMCPConnection(a, b MCPServerConfig) bool {
	return a.URL == b.URL && a.Command == b.Command && a.Transport == b.Transport && reflect.DeepEqual(a.Args, b.Args) && reflect.DeepEqual(a.Env, b.Env)
}

// mcpPlan is what a desired server list needs, compared with the live state.
type mcpPlan struct {
	desired       []MCPServerConfig // including the host-owned servers the caller left out
	current, want map[string]MCPServerConfig
	replacement   map[string]bool   // servers whose live connection, if any, is replaced
	connect       []MCPServerConfig // must connect, or the change is refused
	retry         []MCPServerConfig // saved, unchanged and down: tried once
}

// planMCP compares desired with the live state. It runs on the loop.
func (t *Thinker) planMCP(desired []MCPServerConfig) (mcpPlan, error) {
	p := mcpPlan{
		desired:     slices.Clone(desired),
		current:     map[string]MCPServerConfig{},
		want:        map[string]MCPServerConfig{},
		replacement: map[string]bool{},
	}
	for _, c := range desired {
		if c.Name == "" {
			return p, fmt.Errorf("MCP name required")
		}
		if _, exists := p.want[c.Name]; exists {
			return p, fmt.Errorf("duplicate MCP %q", c.Name)
		}
		if err := validateMCPToolLoading(c); err != nil {
			return p, err
		}
		p.want[c.Name] = c
	}
	for _, c := range t.config.GetMCPServers() {
		p.current[c.Name] = c
		// Host-owned connections are outside the editable set.
		if _, ok := p.want[c.Name]; c.NoSpawn && !ok {
			p.want[c.Name] = c
			p.desired = append(p.desired, c)
		}
	}
	live := map[string]bool{}
	for _, srv := range t.mcpServers {
		live[srv.GetName()] = true
	}
	for _, c := range p.desired {
		old, known := p.current[c.Name]
		unchanged := sameMCPConnection(old, c)
		if live[c.Name] && (!known || c.NoSpawn || unchanged) {
			continue
		}
		p.replacement[c.Name] = true
		// A saved connection that is unchanged but not live already failed
		// before this update. Try it once more, but its failure belongs to
		// whatever broke it, not to the change being applied, so it must not
		// block that change.
		if !live[c.Name] && known && unchanged {
			p.retry = append(p.retry, c)
			continue
		}
		p.connect = append(p.connect, c)
	}
	return p, nil
}

// stagedMCPSet holds connections made for a change until the loop takes them.
// Whoever claims the set first, the commit or a caller that gave up, closes
// what is not used.
type stagedMCPSet struct {
	servers map[string]*stagedMCP
	claimed atomic.Bool
	stale   bool // set by the commit when the plan changed meanwhile
}

func (s *stagedMCPSet) claim() bool { return s.claimed.CompareAndSwap(false, true) }

// take removes and returns the connection made for c, or nil.
func (s *stagedMCPSet) take(c MCPServerConfig) *stagedMCP {
	staged := s.servers[c.Name]
	if staged == nil || staged.err != nil || !sameMCPConnection(staged.cfg, c) {
		return nil
	}
	delete(s.servers, c.Name)
	staged.cfg = c
	return staged
}

func (s *stagedMCPSet) closeAll() {
	for name, staged := range s.servers {
		if staged.conn != nil {
			staged.conn.Close()
		}
		delete(s.servers, name)
	}
}

// stageMCPPlan makes the plan's connections, all at the same time and without
// touching anything live. It fails when a server the change needs is down.
func stageMCPPlan(ctx context.Context, plan mcpPlan) (*stagedMCPSet, error) {
	ctx, cancel := context.WithTimeout(ctx, mcpUpdateTimeout)
	defer cancel()
	required := map[string]bool{}
	for _, c := range plan.connect {
		required[c.Name] = true
	}
	all := append(slices.Clone(plan.connect), plan.retry...)
	set := &stagedMCPSet{servers: map[string]*stagedMCP{}}
	var failed, down []string
	for _, staged := range stageMCPServers(ctx, all, func(ctx context.Context, c MCPServerConfig) (MCPConn, error) {
		if required[c.Name] {
			return connectAnyMCPWithRetry(ctx, c)
		}
		once, cancel := context.WithTimeout(ctx, mcpRetryAttemptTimeout)
		defer cancel()
		return connectAnyMCPContext(once, c)
	}) {
		set.servers[staged.cfg.Name] = staged
		if staged.err == nil {
			continue
		}
		if required[staged.cfg.Name] {
			failed = append(failed, staged.cfg.Name)
		} else {
			down = append(down, staged.cfg.Name)
		}
	}
	if len(down) > 0 {
		logMsg("MCP", fmt.Sprintf("still unavailable, kept in configuration: %s", strings.Join(down, ", ")))
	}
	if len(failed) > 0 {
		set.closeAll()
		return nil, &MCPReplacementError{Connected: len(plan.connect) - len(failed), Attempted: len(plan.connect), Failed: failed}
	}
	return set, nil
}

// putMCPServers applies a configuration change that names MCP servers. It
// connects before it reaches the loop: a server that does not answer costs this
// request its time, not the agent. ctx is the caller's; once it ends nothing is
// applied.
func (a *APIServer) putMCPServers(w http.ResponseWriter, r *http.Request, body configUpdate) {
	t, ctx := a.thinker, r.Context()
	for range mcpUpdateMaxPlans {
		var plan mcpPlan
		// Reads loop state only, so the current request can go on.
		done, err := t.queueRuntimeMutationCommand(runtimeMutation{quiet: true, apply: func() (err error) {
			plan, err = t.planMCP(body.MCPServers)
			return err
		}})
		if done != nil {
			select {
			case err = <-done:
			case <-ctx.Done():
				err = ctx.Err()
			case <-t.quit:
				http.Error(w, "thread stopped during update", http.StatusConflict)
				return
			}
		}
		if err == nil {
			body.staged, err = stageMCPPlan(ctx, plan)
		}
		if err != nil {
			writeConfigApplyError(w, err)
			return
		}
		staged := body.staged
		update := r.WithContext(context.WithValue(ctx, configUpdateKey{}, body))
		err = t.mutateRuntime(func() error {
			if !staged.claim() {
				return errMCPClosed
			}
			defer staged.closeAll()
			if ctx.Err() != nil {
				writeConfigApplyError(w, ctx.Err())
				return nil
			}
			a.configNow(w, update)
			return nil
		})
		if staged.claim() {
			staged.closeAll()
		}
		if err != nil {
			http.Error(w, err.Error(), http.StatusConflict)
			return
		}
		if !staged.stale {
			return
		}
	}
	http.Error(w, "apply configuration: "+errMCPPlanChanged.Error()+"; try again", http.StatusConflict)
}

// reconcileMCPTransaction plans, connects and commits in one go. Only callers
// that own the loop, or run without one, may use it.
func (a *APIServer) reconcileMCPTransaction(desired []MCPServerConfig, commit func([]MCPServerConfig) error, finalize ...func(bool, string)) error {
	plan, err := a.thinker.planMCP(desired)
	if err != nil {
		return err
	}
	staged, err := stageMCPPlan(context.Background(), plan)
	if err != nil {
		return err
	}
	defer staged.closeAll()
	return a.thinker.commitMCP(desired, staged, commit, finalize...)
}

// commitMCP puts staged connections in use. It runs on the loop and compares
// again, because the live state may have moved while they were being made.
// Nothing live is removed until every replacement is ready and the
// configuration commit succeeds. The caller closes what is left in staged.
func (t *Thinker) commitMCP(requested []MCPServerConfig, staged *stagedMCPSet, commit func([]MCPServerConfig) error, finalize ...func(bool, string)) error {
	beforeCatalog, _, _, _, _, err := t.semanticToolCatalog()
	if err != nil {
		return err
	}
	plan, err := t.planMCP(requested)
	if err != nil {
		return err
	}
	desired, current, want, replacement := plan.desired, plan.current, plan.want, plan.replacement
	stagedErrors := map[string]error{}
	for name, s := range staged.servers {
		stagedErrors[name] = s.err
	}
	var ready []*stagedMCP
	putBack := func() {
		for _, s := range ready {
			staged.servers[s.cfg.Name] = s
		}
	}
	for _, c := range plan.connect {
		s := staged.take(c)
		if s == nil {
			putBack()
			return errMCPPlanChanged
		}
		ready = append(ready, s)
	}
	for _, c := range plan.retry {
		if s := staged.take(c); s != nil {
			ready = append(ready, s)
		}
	}
	stagedRegistry := &ToolRegistry{tools: map[string]*ToolDef{}}
	stagedIndex := NewToolIndex()
	var connected []MCPConn
	for _, s := range ready {
		registerStagedMCP(s, stagedRegistry, stagedIndex, t.blobs)
		connected = append(connected, s.conn)
	}
	for _, def := range stagedRegistry.tools {
		old := t.registry.Get(def.Name)
		if old == nil {
			continue
		}
		_, retained := want[old.MCPServer]
		if !old.MCP || (retained && !replacement[old.MCPServer] && (old.MCPServer != def.MCPServer || old.MCPLocalName != def.MCPLocalName)) {
			putBack()
			return fmt.Errorf("MCP tool identity collision for %q; previous configuration retained", def.Name)
		}
	}
	if err := commit(desired); err != nil {
		putBack()
		return err
	}
	var kept []MCPConn
	for _, srv := range t.mcpServers {
		name := srv.GetName()
		_, wanted := want[name]
		if wanted && !replacement[name] {
			kept = append(kept, srv)
			continue
		}
		t.registry.RemoveByMCPServer(name)
		if t.toolIndex != nil {
			t.toolIndex.Remove(name)
		}
		srv.Close()
	}
	for _, def := range stagedRegistry.tools {
		t.registry.Register(def)
	}
	if t.toolIndex != nil {
		t.toolIndex.mu.Lock()
		t.toolIndex.entries = append(t.toolIndex.entries, stagedIndex.entries...)
		t.toolIndex.changedLocked()
		t.toolIndex.rebuildNamesLocked()
		t.toolIndex.mu.Unlock()
		for _, c := range desired {
			t.toolIndex.UpdatePolicy(c.Name, c.NoSpawn, c.ToolLoading)
			t.toolIndex.replaceServerAliases(c.Name, c.ToolAliases)
		}
	}
	t.mcpServers = append(kept, connected...)
	t.trackMissingMCP(stagedErrors)
	t.loadToolDirectory()
	reason := "mcp_configuration_changed"
	for _, c := range desired {
		if !toolLoadingEqual(current[c.Name], c) {
			reason = "tool_loading_policy_changed"
			break
		}
	}
	afterCatalog, _, _, _, _, err := t.semanticToolCatalog()
	if err != nil {
		return err
	}
	if len(finalize) > 0 {
		finalize[0](beforeCatalog != afterCatalog, reason)
	} else {
		t.refreshRuntimePrompt(reason, beforeCatalog != afterCatalog)
	}
	return nil
}
