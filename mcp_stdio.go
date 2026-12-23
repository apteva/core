package core

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
)

var errMCPClosed = errors.New("MCP connection closed")

// stdioMCP is a stdio MCP server that is started again when its process is
// gone. All threads share one connection, so without this a crash, or a write
// that had to be cut off, would take the server away from all of them for good.
// The call that met the failure is not repeated: it may have had an effect.
type stdioMCP struct {
	cfg      MCPServerConfig
	starting chan struct{} // holds one token while a process is being started
	lifetime context.Context
	cancel   context.CancelFunc

	mu     sync.Mutex
	server *MCPServer
}

func connectStdioMCP(ctx context.Context, cfg MCPServerConfig) (MCPConn, error) {
	server, err := connectMCPContext(ctx, cfg)
	if err != nil {
		return nil, err
	}
	s := &stdioMCP{cfg: cfg, starting: make(chan struct{}, 1), server: server}
	s.lifetime, s.cancel = context.WithCancel(context.Background())
	return s, nil
}

func (s *stdioMCP) current() *MCPServer {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.server
}

// live returns a running server, starting a new process if the last one ended.
// Concurrent callers wait for the same start.
func (s *stdioMCP) live(ctx context.Context) (*MCPServer, error) {
	if s.lifetime.Err() != nil {
		return nil, errMCPClosed
	}
	if server := s.current(); server.dead() == nil {
		return server, nil
	}
	select {
	case s.starting <- struct{}{}:
		defer func() { <-s.starting }()
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-s.lifetime.Done():
		return nil, errMCPClosed
	}
	old := s.current()
	reason := old.dead()
	if reason == nil {
		return old, nil // another caller restarted it
	}
	old.Close() // reap the ended process
	startCtx, cancel := context.WithTimeout(ctx, mcpInitTimeout)
	defer cancel()
	defer context.AfterFunc(s.lifetime, cancel)()
	server, err := connectMCPContext(startCtx, s.cfg)
	if err != nil {
		return nil, fmt.Errorf("restart after %q: %w", reason, err)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.lifetime.Err() != nil {
		server.Close()
		return nil, errMCPClosed
	}
	s.server = server
	fmt.Fprintf(os.Stderr, "MCP %s: restarted (%v)\n", s.cfg.Name, reason)
	return server, nil
}

func (s *stdioMCP) GetName() string { return s.cfg.Name }

func (s *stdioMCP) ListTools() ([]mcpToolDef, error) {
	ctx, cancel := context.WithTimeout(context.Background(), mcpListToolsTimeout)
	defer cancel()
	return s.ListToolsContext(ctx)
}

func (s *stdioMCP) ListToolsContext(ctx context.Context) ([]mcpToolDef, error) {
	server, err := s.live(ctx)
	if err != nil {
		return nil, err
	}
	return server.ListToolsContext(ctx)
}

func (s *stdioMCP) CallTool(name string, args map[string]string) (ToolResponse, error) {
	return s.CallToolTyped(name, args, nil)
}

func (s *stdioMCP) CallToolTyped(name string, args map[string]string, inputSchema map[string]any) (ToolResponse, error) {
	return s.CallToolContext(context.Background(), name, args, inputSchema)
}

func (s *stdioMCP) CallToolContext(ctx context.Context, name string, args map[string]string, inputSchema map[string]any) (ToolResponse, error) {
	server, err := s.live(ctx)
	if err != nil {
		return ToolResponse{}, err
	}
	return server.CallToolContext(ctx, name, args, inputSchema)
}

func (s *stdioMCP) Close() {
	s.mu.Lock()
	s.cancel()
	server := s.server
	s.mu.Unlock()
	server.Close()
}
