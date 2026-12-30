package core

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"sync"
	"time"
)

const (
	// mcpInitTimeout bounds the connection attempts nobody else bounds.
	mcpInitTimeout = 3 * time.Minute
	// mcpLoopConnectTimeout bounds a connection made on the loop itself.
	mcpLoopConnectTimeout = 30 * time.Second
	// mcpListToolsTimeout bounds one complete tools/list.
	mcpListToolsTimeout = time.Minute
	// mcpBootTimeout bounds how long the servers configured at start can hold
	// up the agent. A server that needs longer is connected in the background
	// (mcp_recovery.go).
	mcpBootTimeout = 30 * time.Second
)

// connectAnyMCP connects to an MCP server using the appropriate transport.
// It is called on the loop, so it does not wait long.
func connectAnyMCP(cfg MCPServerConfig) (MCPConn, error) {
	ctx, cancel := context.WithTimeout(context.Background(), mcpLoopConnectTimeout)
	defer cancel()
	return connectAnyMCPContext(ctx, cfg)
}

// connectAnyMCPContext is connectAnyMCP within ctx. The connection it returns
// outlives ctx.
func connectAnyMCPContext(ctx context.Context, cfg MCPServerConfig) (MCPConn, error) {
	if cfg.transport() == "http" {
		srv, err := connectMCPHTTPContext(ctx, cfg.Name, cfg.URL)
		if err != nil {
			return nil, err
		}
		return srv, nil
	}
	return connectStdioMCP(ctx, cfg)
}

// connectAnyMCPWithRetry retries over about 7 seconds. When apteva-server
// restarts the agent and the app sidecars together, the agent can be up a
// moment before the app MCP proxy is ready.
func connectAnyMCPWithRetry(ctx context.Context, cfg MCPServerConfig) (MCPConn, error) {
	delays := []time.Duration{0, time.Second, 2 * time.Second, 4 * time.Second}
	var lastErr error
	for i, delay := range delays {
		if delay > 0 {
			select {
			case <-ctx.Done():
				return nil, lastErr
			case <-time.After(delay):
			}
		}
		srv, err := connectAnyMCPContext(ctx, cfg)
		if err == nil {
			if i > 0 {
				fmt.Fprintf(os.Stderr, "MCP %s: connected on attempt %d/%d\n", cfg.Name, i+1, len(delays))
			}
			return srv, nil
		}
		lastErr = err
		fmt.Fprintf(os.Stderr, "MCP %s: attempt %d/%d failed: %v\n", cfg.Name, i+1, len(delays), err)
		if ctx.Err() != nil {
			break
		}
	}
	return nil, lastErr
}

// listMCPTools lists a connection's tools within ctx where the transport
// supports it.
func listMCPTools(ctx context.Context, srv MCPConn) ([]mcpToolDef, error) {
	if bounded, ok := srv.(interface {
		ListToolsContext(context.Context) ([]mcpToolDef, error)
	}); ok {
		return bounded.ListToolsContext(ctx)
	}
	return srv.ListTools()
}

// stagedMCP is a connection made for a server that is not in use yet. Exactly
// one of conn and err is set.
type stagedMCP struct {
	cfg   MCPServerConfig
	conn  MCPConn
	tools []mcpToolDef
	err   error
}

type mcpConnector func(context.Context, MCPServerConfig) (MCPConn, error)

// stageMCP connects one server and lists its tools.
func stageMCP(ctx context.Context, cfg MCPServerConfig, connect mcpConnector) *stagedMCP {
	srv, err := connect(ctx, cfg)
	if err != nil {
		return &stagedMCP{cfg: cfg, err: err}
	}
	tools, err := listMCPTools(ctx, srv)
	if err != nil {
		srv.Close()
		return &stagedMCP{cfg: cfg, err: fmt.Errorf("list tools: %w", err)}
	}
	return &stagedMCP{cfg: cfg, conn: srv, tools: tools}
}

// stageMCPServers connects the servers at the same time, so one that does not
// answer costs its own time only. The result is in configs order.
func stageMCPServers(ctx context.Context, configs []MCPServerConfig, connect mcpConnector) []*stagedMCP {
	staged := make([]*stagedMCP, len(configs))
	var wg sync.WaitGroup
	for i, cfg := range configs {
		wg.Go(func() { staged[i] = stageMCP(ctx, cfg, connect) })
	}
	wg.Wait()
	return staged
}

// connectAndRegisterMCP connects to MCP servers from config and
// registers tools into the registry and (if non-nil) the index. Every
// MCP tool is registered with MCP=true so it stays hidden from the
// per-turn provider tool list until a thread explicitly activates it
// via search_tools or spawn-time MCPNames preload. The index supplies
// the searchable surface for those activations.
//
// If blobs is non-nil, every registered tool is wrapped so that binary
// arguments and results flow through the blob store (see
// mcpProxyHandler). Pass nil for blobs to register plain proxies.
func connectAndRegisterMCP(configs []MCPServerConfig, registry *ToolRegistry, index *ToolIndex, blobs *BlobStore) []MCPConn {
	ctx, cancel := context.WithTimeout(context.Background(), mcpBootTimeout)
	defer cancel()
	var servers []MCPConn
	for _, s := range stageMCPServers(ctx, configs, connectAnyMCPWithRetry) {
		if s.err != nil {
			fmt.Fprintf(os.Stderr, "MCP %s: %v\n", s.cfg.Name, s.err)
			continue
		}
		registerStagedMCP(s, registry, index, blobs)
		servers = append(servers, s.conn)
	}
	return servers
}

// registerStagedMCP makes a staged connection's tools callable and searchable.
func registerStagedMCP(s *stagedMCP, registry *ToolRegistry, index *ToolIndex, blobs *BlobStore) {
	cfg, srv := s.cfg, s.conn
	var registered []mcpToolDef
	for _, tool := range s.tools {
		// Prefix with server name to avoid collisions
		fullName := cfg.Name + "_" + tool.Name
		if !registry.Register(&ToolDef{
			Name:           fullName,
			MCPLocalName:   tool.Name,
			Description:    fmt.Sprintf("[%s] %s", cfg.Name, tool.Description),
			Syntax:         buildMCPSyntax(fullName, tool.InputSchema),
			Rules:          fmt.Sprintf("Provided by MCP server '%s'.", cfg.Name),
			Handler:        mcpProxyHandler(srv, tool.Name, tool.InputSchema, blobs),
			HandlerContext: mcpProxyHandlerContext(srv, tool.Name, tool.InputSchema, blobs),
			InputSchema:    tool.InputSchema,
			MCP:            true, // hidden until activated; old MainAccess flag is gone
			MCPServer:      cfg.Name,
			lookupReceipt:  mcpReceiptLookup(srv, cfg.URL, tool),
			MCPApp:         cfg.URL != "" && isAptevaAppMCPURL(cfg.URL),
			WakeOnResult: normalizeWakeOnResultPolicy(
				func() any {
					if tool.Meta == nil {
						return nil
					}
					return tool.Meta[wakeOnResultMetaKey]
				}(),
			),
		}) {
			continue
		}
		registered = append(registered, tool)
	}

	// Mirror into the searchable index. Done after registry.Register
	// so the index's "this tool exists" claim is always consistent
	// with what the registry can actually dispatch.
	if index != nil {
		index.Add(cfg.Name, registered, cfg.NoSpawn, cfg.ToolLoading)
		for alias, rawName := range cfg.ToolAliases {
			if err := index.RegisterAlias(alias, cfg.Name+"_"+rawName); err != nil {
				logMsg("MCP", err.Error())
			}
		}
	}
	fmt.Fprintf(os.Stderr, "MCP %s (%s): %d tools registered\n", cfg.Name, cfg.transport(), len(s.tools))
}

func (c MCPServerConfig) transport() string {
	if c.Transport == "http" || c.URL != "" {
		return "http"
	}
	return "stdio"
}

// withoutURL drops the address net/http puts in its errors. A server URL can
// carry an access token, and these errors reach the model, logs and /status.
func withoutURL(err error) error {
	var withURL *url.Error
	if errors.As(err, &withURL) {
		return withURL.Err
	}
	return err
}
