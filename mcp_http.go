package core

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptrace"
	"net/url"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// MCPHTTPServer connects to an MCP server via Streamable HTTP transport.
// Per MCP spec 2025-03-26: POST for requests, single endpoint.
//
// Compatibility notes for real-world hosted MCP servers (observed against
// Composio's backend.composio.dev):
//   - Some servers host the MCP endpoint at a sub-path and respond to the
//     parent path with HTTP 307 → Location (appending "/mcp"). Go's default
//     client strips the POST body on 307 redirects, so we disable auto-
//     redirects and re-issue the POST manually with the body intact.
//     After the first successful hop we store the resolved URL and skip the
//     redirect on every subsequent call.
//   - Some servers return SSE-framed responses (`Content-Type: text/event-stream`
//     with one or more `event: message\ndata: {...}\n\n` frames) instead of
//     plain JSON, even for POST requests. We parse both.
type MCPHTTPServer struct {
	closeOnce    sync.Once
	lifetimeOnce sync.Once
	lifetime     context.Context
	cancel       context.CancelFunc
	Name         string
	mu           sync.Mutex // guards url (after redirect) and sessionID
	renewing     sync.Mutex // held while a new session is negotiated
	url          string
	sessionID    string
	nextID       atomic.Int64
	client       *http.Client
}

func connectMCPHTTP(name, url string) (*MCPHTTPServer, error) {
	ctx, cancel := context.WithTimeout(context.Background(), mcpInitTimeout)
	defer cancel()
	return connectMCPHTTPContext(ctx, name, url)
}

func connectMCPHTTPContext(ctx context.Context, name, url string) (*MCPHTTPServer, error) {
	srv := &MCPHTTPServer{
		Name: name,
		url:  url,
		client: &http.Client{
			// Tool execution has its own deadline. Allow a connector's
			// declared longer timeout without this transport cutting it short.
			Timeout: 10 * time.Minute,
			// Disable auto-redirects so we can re-issue POSTs with the body
			// preserved. http.Client would otherwise follow 307/308 but drop
			// the body for non-idempotent methods.
			CheckRedirect: func(req *http.Request, via []*http.Request) error {
				return http.ErrUseLastResponse
			},
		},
	}

	if err := srv.initialize(ctx); err != nil {
		return nil, fmt.Errorf("initialize: %w", err)
	}
	return srv, nil
}

// initialize opens a session and stores its id, if the server gives one.
func (s *MCPHTTPServer) initialize(ctx context.Context) error {
	_, headers, err := s.callWithHeadersContext(ctx, "initialize", map[string]any{
		"protocolVersion": "2025-03-26",
		"capabilities":    map[string]any{},
		"clientInfo": map[string]string{
			"name":    "apteva-core",
			"version": "1.0.0",
		},
	})
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.sessionID = headers.Get("Mcp-Session-Id")
	s.mu.Unlock()

	// Send initialized notification
	s.notify(ctx, "notifications/initialized", nil)
	return nil
}

func (s *MCPHTTPServer) session() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.sessionID
}

// renewSession replaces a session the server no longer knows. Callers that
// failed on the same session share one renewal.
func (s *MCPHTTPServer) renewSession(ctx context.Context, expired string) error {
	s.renewing.Lock()
	defer s.renewing.Unlock()
	if s.session() != expired {
		return nil
	}
	ctx, cancel := context.WithTimeout(ctx, mcpListToolsTimeout)
	defer cancel()
	logMsg("MCP-HTTP", fmt.Sprintf("%s: session expired, initializing again", s.Name))
	return s.initialize(ctx)
}

// decodeMCPBody extracts the JSON-RPC payload from either a plain JSON body
// or an SSE-framed `event: message\ndata: {...}` body. Returns the raw JSON
// bytes suitable for unmarshaling into jsonRPCResponse.
func decodeMCPBody(contentType string, body []byte) ([]byte, error) {
	ct := strings.ToLower(contentType)
	trimmed := strings.TrimSpace(string(body))
	if strings.Contains(ct, "text/event-stream") ||
		strings.HasPrefix(trimmed, "event:") ||
		strings.HasPrefix(trimmed, "data:") {
		// SSE: walk lines and take the last `data:` payload.
		var last string
		for _, line := range strings.Split(trimmed, "\n") {
			line = strings.TrimRight(line, "\r")
			if strings.HasPrefix(line, "data:") {
				last = strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			}
		}
		if last == "" {
			return nil, fmt.Errorf("SSE body had no data: line")
		}
		return []byte(last), nil
	}
	return body, nil
}

// Operator text is never a tool argument or authorization input. Only the
// local signed gateway gets it. Use the runtime span, not a provider call ID.
type operatorActivityKey struct{}
type operatorActivity struct {
	Span   string `json:"span"`
	Reason string `json:"reason,omitempty"`
}

// doPOSTContext issues a POST to the current URL, manually following 307/308
// redirects up to 3 hops while preserving the body. Returns the response
// headers + raw body bytes. Updates srv.url in-place to the post-redirect
// URL so subsequent calls skip the redirect entirely.
func (s *MCPHTTPServer) doPOSTContext(ctx context.Context, body []byte, includeAccept bool) (http.Header, []byte, int, error) {
	return s.postInSession(ctx, body, includeAccept, s.session())
}

func (s *MCPHTTPServer) postInSession(ctx context.Context, body []byte, includeAccept bool, sessionID string) (http.Header, []byte, int, error) {
	s.lifetimeOnce.Do(func() { s.lifetime, s.cancel = context.WithCancel(context.Background()) })
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(s.lifetime, cancel)
	defer stop()
	if s.lifetime.Err() != nil {
		return nil, nil, 0, s.lifetime.Err()
	}
	s.mu.Lock()
	currentURL := s.url
	s.mu.Unlock()

	for attempt := 0; attempt < 4; attempt++ {
		httpReq, err := http.NewRequestWithContext(ctx, "POST", currentURL, bytes.NewReader(body))
		if err != nil {
			return nil, nil, 0, fmt.Errorf("request: %w", withoutURL(err))
		}
		httpReq.Header.Set("Content-Type", "application/json")
		if includeAccept {
			// Accept both JSON and SSE — some servers (Composio) respond
			// with SSE even for POSTs.
			httpReq.Header.Set("Accept", "application/json, text/event-stream")
		}
		if agentID := os.Getenv("AGENT_ID"); agentID != "" && isAptevaAppMCPURL(currentURL) {
			httpReq.Header.Set("X-Apteva-Caller-Agent", agentID)
			if id, _ := ctx.Value(receiptKey{}).(string); id != "" {
				httpReq.Header.Set("X-Apteva-Receipt-ID", id)
			}
		}
		if isAptevaBlobMCPURL(currentURL) {
			if activity, ok := ctx.Value(operatorActivityKey{}).(operatorActivity); ok {
				raw, _ := json.Marshal(activity)
				httpReq.Header.Set("X-Apteva-Tool-Activity", base64.RawURLEncoding.EncodeToString(raw))
			}
			if thread, _ := ctx.Value(blobCallerThreadKey{}).(string); thread != "" {
				httpReq.Header.Set("X-Apteva-File-Thread", thread)
			}
		}
		if sessionID != "" {
			httpReq.Header.Set("Mcp-Session-Id", sessionID)
		}

		resp, err := s.client.Do(httpReq)
		if err != nil {
			return nil, nil, 0, fmt.Errorf("http: %w", withoutURL(err))
		}
		if resp.StatusCode == http.StatusTemporaryRedirect || resp.StatusCode == http.StatusPermanentRedirect {
			loc := resp.Header.Get("Location")
			resp.Body.Close()
			if loc == "" {
				return nil, nil, resp.StatusCode, fmt.Errorf("redirect with no Location header")
			}
			// Location may be relative (RFC 7231 §7.1.2). Resolve against
			// the URL we just POSTed to so "/mcp/inner" → full URL.
			base, berr := url.Parse(currentURL)
			if berr != nil {
				return nil, nil, resp.StatusCode, fmt.Errorf("parse current URL: %w", withoutURL(berr))
			}
			target, perr := url.Parse(loc)
			if perr != nil {
				return nil, nil, resp.StatusCode, fmt.Errorf("parse Location: %w", withoutURL(perr))
			}
			resolved := base.ResolveReference(target)
			if !sameOriginURL(base, resolved) {
				return nil, nil, resp.StatusCode, fmt.Errorf("cross-origin MCP redirect refused: %s://%s", resolved.Scheme, resolved.Host)
			}
			currentURL = resolved.String()
			continue
		}
		respBody, rerr := readMCPResponse(resp, body)
		resp.Body.Close()
		if rerr != nil {
			return resp.Header, nil, resp.StatusCode, fmt.Errorf("read: %w", rerr)
		}

		// Pin the post-redirect URL so the next call skips the redirect.
		if attempt > 0 {
			s.mu.Lock()
			s.url = currentURL
			s.mu.Unlock()
			logMsg("MCP-HTTP", "resolved endpoint redirect")
		}
		return resp.Header, respBody, resp.StatusCode, nil
	}
	return nil, nil, 0, fmt.Errorf("too many redirects")
}

func isAptevaAppMCPURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil {
		return false
	}
	host := u.Hostname()
	if host != "127.0.0.1" && host != "localhost" && host != "::1" {
		return false
	}
	return (strings.HasPrefix(u.Path, "/api/apps/") || strings.HasPrefix(u.Path, "/api/environment-app-gateway/")) &&
		strings.HasSuffix(u.Path, "/mcp")
}

// Identity is supplied only to server-authorized local gateway endpoints,
// never to external MCP services or from model-generated tool arguments.
func isAptevaBlobMCPURL(raw string) bool {
	u, err := url.Parse(raw)
	if err != nil || (u.Hostname() != "127.0.0.1" && u.Hostname() != "localhost" && u.Hostname() != "::1") {
		return false
	}
	return u.Query().Get("file_agent") != "" && u.Query().Get("file_auth") != "" &&
		(isAptevaAppMCPURL(raw) || strings.HasPrefix(u.Path, "/mcp/"))
}

func (s *MCPHTTPServer) callWithHeadersContext(ctx context.Context, method string, params any) (json.RawMessage, http.Header, error) {
	id := s.nextID.Add(1)
	logMsg("MCP-HTTP", fmt.Sprintf("call %s id=%d", method, id))

	req := jsonRPCRequest{
		JSONRPC: "2.0",
		ID:      id,
		Method:  method,
		Params:  params,
	}
	data, err := json.Marshal(req)
	if err != nil {
		return nil, nil, fmt.Errorf("encode %s: %w", method, err)
	}

	session := s.session()
	if method == "initialize" {
		session = ""
	}
	headers, body, status, err := s.postInSession(ctx, data, true, session)
	if err == nil && status == http.StatusNotFound && session != "" {
		// The server ended the session, for example by restarting. It did not
		// run the request, so it is sent once more in a new session.
		if err = s.renewSession(ctx, session); err != nil {
			return nil, headers, fmt.Errorf("renew MCP session: %w", err)
		}
		headers, body, status, err = s.postInSession(ctx, data, true, s.session())
	}
	if err != nil {
		return nil, headers, err
	}
	if status < 200 || status >= 300 {
		snippet := string(body)
		if len(snippet) > 500 {
			snippet = snippet[:500] + "…"
		}
		logMsg("MCP-HTTP", fmt.Sprintf("error status=%d bytes=%d", status, len(body)))
		return nil, headers, fmt.Errorf("HTTP %d: %s", status, snippet)
	}

	payload, err := decodeMCPBody(headers.Get("Content-Type"), body)
	if err != nil {
		logMsg("MCP-HTTP", fmt.Sprintf("decode error; bytes=%d", len(body)))
		return nil, headers, fmt.Errorf("decode: %w", err)
	}

	var rpcResp jsonRPCResponse
	if err := json.Unmarshal(payload, &rpcResp); err != nil {
		logMsg("MCP-HTTP", fmt.Sprintf("parse error; bytes=%d", len(payload)))
		return nil, headers, fmt.Errorf("parse: %w", err)
	}

	if rpcResp.ID != id {
		return nil, headers, fmt.Errorf("MCP response ID mismatch: got %d want %d", rpcResp.ID, id)
	}
	if rpcResp.Error != nil {
		logMsg("MCP-HTTP", fmt.Sprintf("rpc error code=%d", rpcResp.Error.Code))
		return nil, headers, fmt.Errorf("MCP error %d: %s", rpcResp.Error.Code, rpcResp.Error.Message)
	}

	logMsg("MCP-HTTP", fmt.Sprintf("ok id=%d bytes=%d", id, len(rpcResp.Result)))

	// For tools/list, also dump the full description of every tool —
	// the truncated preview above hides whether dynamic blocks (like
	// the channels MCP's AVAILABLE COMPONENTS section) actually
	// reached the agent. Costs one extra log line per tool per
	// connect but makes that question answerable from the log
	// alone.
	if method == "tools/list" {
		var listed struct {
			Tools []struct {
				Name        string         `json:"name"`
				Description string         `json:"description"`
				InputSchema map[string]any `json:"inputSchema"`
			} `json:"tools"`
		}
		if err := json.Unmarshal(rpcResp.Result, &listed); err == nil {
			for _, t := range listed.Tools {
				descPreview := t.Description
				if len(descPreview) > 2000 {
					descPreview = descPreview[:2000] + "..."
				}
				logMsg("MCP-HTTP", fmt.Sprintf("  tool name=%q description=%q schema_props=%v",
					t.Name, descPreview, schemaPropKeys(t.InputSchema)))
			}
		}
	}
	return rpcResp.Result, headers, nil
}

// schemaPropKeys extracts the property keys from an MCP tool's
// inputSchema for the dump log — quick way to verify a new arg
// (like respond's components) actually shows up in the schema the
// agent receives.
func schemaPropKeys(schema map[string]any) []string {
	props, _ := schema["properties"].(map[string]any)
	keys := make([]string, 0, len(props))
	for k := range props {
		keys = append(keys, k)
	}
	return keys
}

func (s *MCPHTTPServer) notify(ctx context.Context, method string, params any) {
	req := jsonRPCRequest{
		JSONRPC: "2.0",
		Method:  method,
		Params:  params,
	}
	data, _ := json.Marshal(req)
	// Best-effort — ignore response. doPOSTContext still handles redirects.
	_, _, _, _ = s.doPOSTContext(ctx, data, false)
}

func (s *MCPHTTPServer) ListTools() ([]mcpToolDef, error) {
	ctx, cancel := context.WithTimeout(context.Background(), mcpListToolsTimeout)
	defer cancel()
	return s.ListToolsContext(ctx)
}

func (s *MCPHTTPServer) ListToolsContext(ctx context.Context) ([]mcpToolDef, error) {
	return listAllMCPTools(func(method string, params any) (json.RawMessage, error) {
		result, _, err := s.callWithHeadersContext(ctx, method, params)
		return result, err
	})
}

func (s *MCPHTTPServer) CallTool(name string, args map[string]string) (ToolResponse, error) {
	return s.CallToolTyped(name, args, nil)
}

func (s *MCPHTTPServer) CallToolTyped(name string, args map[string]string, inputSchema map[string]any) (ToolResponse, error) {
	return s.CallToolContext(context.Background(), name, args, inputSchema)
}
func (s *MCPHTTPServer) CallToolContext(ctx context.Context, name string, args map[string]string, inputSchema map[string]any) (ToolResponse, error) {
	arguments := mcpArguments(ctx, args, inputSchema)
	// A transport failure after a write is not evidence that the remote
	// operation failed. Preserve the uncertainty even if Core outlives Server.
	var sent atomic.Bool
	trace := &httptrace.ClientTrace{WroteRequest: func(httptrace.WroteRequestInfo) { sent.Store(true) }}
	ctx = httptrace.WithClientTrace(ctx, trace)
	result, _, err := s.callWithHeadersContext(ctx, "tools/call", map[string]any{
		"name":      name,
		"arguments": arguments,
	})
	if err != nil {
		if sent.Load() && (strings.HasPrefix(err.Error(), "http:") || strings.HasPrefix(err.Error(), "read:") || strings.HasPrefix(err.Error(), "decode:") || strings.HasPrefix(err.Error(), "HTTP 5")) {
			return ToolResponse{}, fmt.Errorf("%s (%w)", interruptedToolResult, err)
		}
		return ToolResponse{}, err
	}

	var callResult mcpCallResult
	if err := json.Unmarshal(result, &callResult); err != nil {
		return ToolResponse{}, fmt.Errorf("parse result: %w", err)
	}

	return decodeMCPResult(callResult)
}

func (s *MCPHTTPServer) GetName() string { return s.Name }

func (s *MCPHTTPServer) Close() {
	s.lifetimeOnce.Do(func() { s.lifetime, s.cancel = context.WithCancel(context.Background()) })
	s.closeOnce.Do(s.cancel)
}
