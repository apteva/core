package core

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
)

// streamScript serves one SSE response per request, in order, and records the
// request bodies. The last response repeats.
type streamScript struct {
	bodies  []map[string]any
	headers []http.Header
}

func (c *streamScript) serve(t *testing.T, responses ...[]string) string {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		if err := json.Unmarshal(raw, &body); err != nil {
			t.Errorf("request body: %v", err)
		}
		n := min(len(c.bodies), len(responses)-1)
		c.bodies = append(c.bodies, body)
		c.headers = append(c.headers, r.Header.Clone())
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range responses[n] {
			_, _ = io.WriteString(w, "data: "+event+"\n\n")
		}
	}))
	t.Cleanup(server.Close)
	return server.URL
}

func (c *streamScript) lastMessages(t *testing.T, request int) string {
	t.Helper()
	raw, err := json.Marshal(c.bodies[request]["messages"])
	if err != nil {
		t.Fatal(err)
	}
	return string(raw)
}

var stopTestMessages = []Message{{Role: "system", Content: "sys"}, {Role: "user", Content: "go"}}
