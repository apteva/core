package core

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
)

// Optional fallback for descriptive lexical misses only. Never forward a
// catalog to a remote embedding provider or perform I/O under an index lock.
// Use a single bounded batch, one intent and a local, explicitly named model.
func (t *Thinker) semanticSuggestions(intent DiscoveryIntent, allowNoSpawn bool, servers map[string]bool) []IndexEntry {
	model := os.Getenv("APTEVA_DISCOVERY_EMBED_MODEL")
	if model == "" || len(intent.Query) > 1024 {
		return nil
	}
	port := 11434
	if raw := os.Getenv("APTEVA_DISCOVERY_EMBED_PORT"); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n < 1 || n > 65535 {
			return nil
		}
		port = n
	}
	scope := t.catalogScope()
	var entries []IndexEntry
	ix := t.toolIndex
	ix.mu.RLock()
	for _, e := range ix.entries {
		if !scope(e) || e.NoSpawn && !allowNoSpawn || e.LoadMode == ToolLoadAlways || len(servers) > 0 && !servers[strings.ToLower(e.Server)] || intent.Access == DiscoveryAccessReadOnly && e.Access != ToolAccessRead {
			continue
		}
		entries = append(entries, e)
		if len(entries) > 128 {
			break
		}
	}
	ix.mu.RUnlock()
	if len(entries) == 0 || len(entries) > 128 {
		return nil
	}
	inputs := []string{intent.Query}
	for _, e := range entries {
		if t.registry != nil {
			def := t.registry.Get(e.Name)
			if def == nil || !def.MCP || def.SystemOnly && !t.systemThread {
				return nil
			}
		}
		if len(e.Name) > 128 || !validToolName(e.Name) {
			return nil
		}
		inputs = append(inputs, e.Name+" "+toolDirectorySummary(e.Description)+e.Signature)
	}
	body, err := json.Marshal(map[string]any{"model": model, "input": inputs})
	if err != nil {
		return nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), 750*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "POST", "http://127.0.0.1:"+strconv.Itoa(port)+"/api/embed", bytes.NewReader(body))
	if err != nil {
		return nil
	}
	req.Header.Set("Content-Type", "application/json")
	client := http.Client{CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	res, err := client.Do(req)
	if err != nil {
		return nil
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil
	}
	var result struct {
		Embeddings [][]float64 `json:"embeddings"`
	}
	if json.NewDecoder(io.LimitReader(res.Body, 4<<20)).Decode(&result) != nil || len(result.Embeddings) != len(inputs) {
		return nil
	}
	var matches []IndexEntry
	for i, e := range entries {
		score := cosineSimilarity(result.Embeddings[0], result.Embeddings[i+1])
		if score >= 0.5 {
			e.Score = score
			e.Match = "semantic_suggestion"
			matches = append(matches, e)
		}
	}
	sort.Slice(matches, func(i, j int) bool {
		if matches[i].Score == matches[j].Score {
			return matches[i].Name < matches[j].Name
		}
		return matches[i].Score > matches[j].Score
	})
	return matches[:min(len(matches), max(1, intent.Limit), 3)]
}
