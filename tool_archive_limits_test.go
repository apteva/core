package core

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
)

func largeToolResult(callID, fill string) Message {
	return Message{Role: "tool", ToolResults: []ToolResult{{CallID: callID, ToolName: "fetch", Content: strings.Repeat(fill, 17_000/len(fill))}}}
}

func TestLargeToolResultIsSavedAfterAHistoryReset(t *testing.T) {
	t.Chdir(t.TempDir())
	api, thinker := newTestAPI()
	thinker.session = NewSession(".", "main")
	if err := thinker.session.AppendMessage(largeToolResult("c1", "a"), 1, TokenUsage{}); err != nil {
		t.Fatal(err)
	}
	before, err := archiveStatus("history/tool-results")
	if err != nil || before.UsedBytes == 0 {
		t.Fatalf("usage before reset = %+v, %v", before, err)
	}
	w := httptest.NewRecorder()
	api.config(w, httptest.NewRequest("PUT", "/config", strings.NewReader(`{"reset":{"history":true,"threads":true}}`)))
	if w.Code != 200 {
		t.Fatalf("reset: %d %s", w.Code, w.Body)
	}
	if after, _ := archiveStatus("history/tool-results"); after.UsedBytes != 0 {
		t.Fatalf("reset left %d bytes in the archive accounting", after.UsedBytes)
	}
	// The same call id and content again: the old ledger must not hide it.
	if err := thinker.session.AppendMessage(largeToolResult("c1", "a"), 1, TokenUsage{}); err != nil {
		t.Fatalf("result after reset: %v", err)
	}
	if _, ok := NewToolResultArchive(".", "main").RefForCall("c1"); !ok {
		t.Fatal("result after reset is not in the call ledger")
	}
}

func TestFullArchiveKeepsTheAgentRunningAndSaysSo(t *testing.T) {
	t.Chdir(t.TempDir())
	t.Setenv("APTEVA_TOOL_ARCHIVE_MAX_BYTES", "20000")
	api, thinker := newTestAPI()
	thinker.session = NewSession(".", "main")
	for i, fill := range []string{"a", "b"} {
		call := Message{Role: "assistant", ToolCalls: []NativeToolCall{{ID: fmt.Sprint("c", i), Name: "fetch"}}}
		if err := thinker.session.AppendMessage(call, 1, TokenUsage{}); err != nil {
			t.Fatal(err)
		}
		if err := thinker.session.AppendMessage(largeToolResult(fmt.Sprint("c", i), fill), 1, TokenUsage{}); err != nil {
			t.Fatalf("result %d: %v", i, err)
		}
	}
	saved, _ := NewSession(".", "main").LoadTail(10)
	if len(saved) != 4 {
		t.Fatalf("loaded %d messages", len(saved))
	}
	kept := saved[3].ToolResults[0]
	if !strings.HasPrefix(kept.Content, "bbbb") || !strings.Contains(kept.Content, "not archived") || !kept.NotArchived || kept.ArchiveRef != "" || len(kept.Content) > largeToolResultThresholdBytes {
		t.Fatalf("unarchived result = ref %q, %d chars: …%s", kept.ArchiveRef, len(kept.Content), kept.Content[max(0, len(kept.Content)-200):])
	}
	if strings.Contains(projectArchivedToolResult(largeToolResult("c1", "b").ToolResults[0], 2_000).Content, "history_search") {
		t.Fatal("an unarchived result promises that its text can be recovered")
	}
	// The history that holds the excerpt can still be compacted.
	if err := thinker.session.archiveOriginalToolResults([]SessionEntry{{ToolResults: []ToolResult{kept}}}); err != nil {
		t.Fatalf("compaction: %v", err)
	}

	w := httptest.NewRecorder()
	api.status(w, httptest.NewRequest("GET", "/status", nil))
	var body struct {
		Archive toolArchiveStatus `json:"tool_archive"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &body); err != nil {
		t.Fatal(err)
	}
	if a := body.Archive; !a.Full || a.NotArchived != 1 || a.LimitBytes != 20000 || a.UsedBytes == 0 || a.UsedBytes > 20000 {
		t.Fatalf("status = %+v", a)
	}
}

func TestMemoryIndexRouteRefusesRecordIDs(t *testing.T) {
	api, thinker := newTestAPI()
	thinker.memory = newJournalStore(t)
	for i := range 25 {
		if _, err := thinker.memory.Remember(fmt.Sprint("fact ", i), nil, 0.7); err != nil {
			t.Fatal(err)
		}
	}
	id := thinker.memory.Active()[3].ID
	for _, method := range []string{"DELETE", "PUT"} {
		w := httptest.NewRecorder()
		api.memoryItem(w, httptest.NewRequest(method, "/memory/"+id, strings.NewReader(`{"text":"changed"}`)))
		if w.Code != http.StatusBadRequest || thinker.memory.Count() != 25 {
			t.Fatalf("%s by record id on the index route: %d, %d records left", method, w.Code, thinker.memory.Count())
		}
	}
	w := httptest.NewRecorder()
	api.memoryItem(w, httptest.NewRequest("DELETE", "/memory/3", nil))
	if _, still := thinker.memory.ActiveByID(id); w.Code != 200 || still {
		t.Fatalf("delete by index: %d", w.Code)
	}
}

func TestDecodeOptionalJSONReadsChunkedBodies(t *testing.T) {
	var body struct {
		Directive string `json:"directive"`
	}
	chunked := httptest.NewRequest("POST", "/threads/x", io.MultiReader(strings.NewReader(`{"directive":"restricted"}`)))
	if chunked.ContentLength != -1 {
		t.Fatalf("test request has a length: %d", chunked.ContentLength)
	}
	if err := decodeOptionalJSON(chunked, &body); err != nil || body.Directive != "restricted" {
		t.Fatalf("directive=%q err=%v", body.Directive, err)
	}
	for _, empty := range []io.Reader{nil, bytes.NewReader(nil), io.MultiReader()} {
		if err := decodeOptionalJSON(httptest.NewRequest("POST", "/threads/x", empty), &body); err != nil {
			t.Fatalf("empty body: %v", err)
		}
	}
	if err := decodeOptionalJSON(httptest.NewRequest("POST", "/threads/x", strings.NewReader(`{"directive":`)), &body); err == nil {
		t.Fatal("truncated body accepted")
	}
}

func TestStatusReadsThePublishedPool(t *testing.T) {
	_, thinker := newTestAPI()
	old, next := &ProviderPool{}, &ProviderPool{}
	thinker.pool = old
	thinker.publishRuntimeStatus()
	thinker.pool = next
	if thinker.statusPool() != old {
		t.Fatal("handlers read the pool field the loop is replacing")
	}
	thinker.publishRuntimeStatus()
	if thinker.statusPool() != next {
		t.Fatal("published pool not updated")
	}
}

func TestConfigRollbackRestoresParentReports(t *testing.T) {
	cfg := &Config{path: t.TempDir(), ParentReports: []PendingParentReport{{ParentID: "main"}}} // a directory: every save fails
	if err := cfg.update(func() { cfg.ParentReports = nil }); err == nil {
		t.Fatal("save to a directory succeeded")
	}
	if len(cfg.ParentReports) != 1 {
		t.Fatal("a failed save lost a pending parent report")
	}
}

func TestTelemetryStopSendsTheLastEvents(t *testing.T) {
	received := make(chan string, 16)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		received <- r.URL.Path + " " + string(data)
	}))
	defer server.Close()
	t.Chdir(t.TempDir())
	t.Setenv("TELEMETRY_URL", server.URL+"/stored")
	t.Setenv("TELEMETRY_LIVE_URL", server.URL+"/live")
	telemetry := NewTelemetry()
	telemetry.Emit("test.last_words", "main", map[string]string{"text": "goodbye"})
	telemetry.Stop()
	close(received)
	stored, live := false, false
	for request := range received {
		if strings.Contains(request, "test.last_words") {
			stored = stored || strings.HasPrefix(request, "/stored")
			live = live || strings.HasPrefix(request, "/live")
		}
	}
	if !stored || !live {
		t.Fatalf("last events sent before exit: stored=%v live=%v", stored, live)
	}
}

func TestRuntimeJournalLoadsALargeInbox(t *testing.T) {
	path := t.TempDir() + "/config.json"
	cfg := &Config{path: path}
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	image := "data:image/png;base64," + strings.Repeat("A", 11<<20)
	for i := range 4 {
		event := PersistentThreadEvent{ID: fmt.Sprint("e", i), Text: "look", Parts: []ContentPart{{Type: "image_url", ImageURL: &ImageURL{URL: image}}}}
		if err := cfg.updateRuntime(func() { cfg.MainEvents = append(cfg.MainEvents, event) }); err != nil {
			t.Fatal(err)
		}
	}
	restored := &Config{path: path}
	if err := restored.load(); err != nil {
		t.Fatalf("restart: %v", err)
	}
	if len(restored.MainEvents) != 4 {
		t.Fatalf("restored %d events, want 4", len(restored.MainEvents))
	}
	// The journal does not keep growing by the whole inbox per change.
	if info, err := os.Stat(path + ".runtime.jsonl"); err != nil || info.Size() > runtimeJournalSnapshotBytes {
		t.Fatalf("journal size = %v, %v", info, err)
	}
}
