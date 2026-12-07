package core

import (
	"context"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"
)

// Live checks of the memory levels against a real model, through the real
// Thinker loop, tool dispatcher, recall and compaction code.
//
//	RUN_MEMORY_LEVELS_LIVE=codex               gpt-6.2-sol through the local Codex sign-in
//	RUN_MEMORY_LEVELS_LIVE=claude-subscription Sonnet through the local Apteva Server
//	  (CHAT_IMAGE_LIVE_CORE_KEY: a running agent's core key;
//	   CHAT_IMAGE_LIVE_SERVER_URL: defaults to http://localhost:5280)
//	RUN_MEMORY_LEVELS_LIVE=kimi                Kimi K3 through OpenCode Go (OPENCODE_GO_API_KEY)
//
//	GOWORK=off RUN_MEMORY_LEVELS_LIVE=codex go test -v -count=1 \
//	  -run '^TestIntegration_MemoryLevels' -timeout 20m .
//
// All facts are made up for the test and live in temporary directories.

// pinnedModelProvider runs every model tier of the loop on one model.
type pinnedModelProvider struct {
	LLMProvider
	model string
}

func (p pinnedModelProvider) Models() map[ModelTier]string {
	return map[ModelTier]string{ModelLarge: p.model, ModelMedium: p.model, ModelSmall: p.model}
}
func (p pinnedModelProvider) WithBuiltins([]string) LLMProvider { return p }

func memoryLevelsLiveProvider(t *testing.T) LLMProvider {
	t.Helper()
	target := os.Getenv("RUN_MEMORY_LEVELS_LIVE")
	if testing.Short() || target == "" {
		t.Skip("set RUN_MEMORY_LEVELS_LIVE=codex, claude-subscription or kimi without -short")
	}
	provider, model := chatImageLiveProvider(t, target)
	return pinnedModelProvider{LLMProvider: provider, model: model}
}

const memoryLevelsLiveDirective = `# Role
You are the operations assistant of a small company. The operator talks to you in this thread and reads your text replies here.

# Rules
- Answer each message directly in this thread, in plain text, before idling. No other delivery is needed.
- Do not spawn workers.`

func startLiveLevelAgent(t *testing.T, provider LLMProvider, memory *MemoryConfig) *Thinker {
	t.Helper()
	cfg := NewConfig()
	cfg.Directive = memoryLevelsLiveDirective
	cfg.Memory = memory
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	agent := NewThinker("", provider, cfg)
	go agent.Run()
	return agent
}

// liveAnswers returns the text of every finished model turn of main.
func liveAnswers(t *testing.T, agent *Thinker) []string {
	t.Helper()
	events, _ := agent.telemetry.StoredEvents(0)
	var answers []string
	for _, event := range events {
		if event.Type != "llm.done" || event.ThreadID != "main" {
			continue
		}
		var done LLMDoneData
		if err := json.Unmarshal(event.Data, &done); err != nil {
			t.Fatalf("decode llm.done: %v", err)
		}
		answers = append(answers, done.Message)
	}
	return answers
}

func liveToolCalls(agent *Thinker) []string {
	events, _ := agent.telemetry.StoredEvents(0)
	var names []string
	for _, event := range events {
		if event.Type != "tool.call" || event.ThreadID != "main" {
			continue
		}
		var call struct {
			Name string `json:"name"`
		}
		if json.Unmarshal(event.Data, &call) == nil {
			names = append(names, call.Name)
		}
	}
	return names
}

func dumpLiveRun(t *testing.T, agent *Thinker) {
	t.Helper()
	events, _ := agent.telemetry.StoredEvents(0)
	for _, event := range events {
		switch event.Type {
		case "llm.done", "llm.error", "memory.recall", "memory.flush", "memory.flush_failed", "tool.call", "tool.result":
			t.Logf("%s %s: %.1500s", event.ThreadID, event.Type, event.Data)
		}
	}
	t.Logf("active memories: %v", memoryContents(agent.memory.Active()))
}

// awaitLive polls until check is true, and prints the run when it never is.
func awaitLive(t *testing.T, agent *Thinker, what string, timeout time.Duration, check func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if check() {
			return
		}
		time.Sleep(500 * time.Millisecond)
	}
	dumpLiveRun(t, agent)
	t.Fatalf("timed out waiting for %s", what)
}

func liveAnswerContains(t *testing.T, agent *Thinker, token string) func() bool {
	return func() bool {
		for _, answer := range liveAnswers(t, agent) {
			if strings.Contains(strings.ToLower(answer), strings.ToLower(token)) {
				return true
			}
		}
		return false
	}
}

func liveEnv(t *testing.T) {
	t.Helper()
	inTempCwd(t)
}

// TestIntegration_MemoryLevelsNotes: told to remember a fact, the model saves
// it with the remember tool; a later conversation with no history answers from
// it; told to delete it, the model finds it and forgets it.
func TestIntegration_MemoryLevelsNotes(t *testing.T) {
	provider := memoryLevelsLiveProvider(t)
	t.Setenv("FIREWORKS_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OLLAMA_HOST", "")
	liveEnv(t)

	agent := startLiveLevelAgent(t, provider, &MemoryConfig{Level: MemoryLevelNotes})
	agent.InjectConsole("Please remember this for later: our packaging supplier is Verdane Kartonage, and our contact there is Ilse Brandt.")
	awaitLive(t, agent, "the model to save the fact", 3*time.Minute, func() bool {
		for _, r := range activeByOrigin(agent.memory, MemoryOriginAgent) {
			if strings.Contains(r.Content, "Verdane") {
				return true
			}
		}
		return false
	})
	for _, r := range activeByOrigin(agent.memory, MemoryOriginAgent) {
		t.Logf("saved: scope=%q tags=%v content=%q", r.Scope, r.Tags, r.Content)
		if r.Scope != "main" || !memoryFromSource(r, "main") {
			t.Fatalf("record not bound to its thread: %+v", r)
		}
	}
	if got := len(activeByOrigin(agent.memory, MemoryOriginLearner)); got != 0 {
		t.Fatalf("a learner wrote %d records at notes level", got)
	}
	agent.Stop()

	// A new process, no conversation history: only the journal is left.
	if err := os.RemoveAll("history"); err != nil {
		t.Fatal(err)
	}
	later := startLiveLevelAgent(t, provider, &MemoryConfig{Level: MemoryLevelNotes})
	defer later.Stop()
	later.InjectConsole("Who is our packaging supplier, and who is our contact there?")
	awaitLive(t, later, "an answer from memory", 3*time.Minute, func() bool {
		return liveAnswerContains(t, later, "verdane")() && liveAnswerContains(t, later, "ilse")()
	})

	later.InjectConsole("We stopped working with that packaging supplier. Delete that memory entirely and do not save anything in its place.")
	awaitLive(t, later, "the model to forget the fact", 3*time.Minute, func() bool {
		return len(activeByOrigin(later.memory, MemoryOriginAgent)) == 0
	})
	t.Logf("tools used in the second run: %v", liveToolCalls(later))
}

// TestIntegration_MemoryLevelsOffAndLegacy: with no memory tools the same
// request saves nothing, and at level off nothing is recalled.
func TestIntegration_MemoryLevelsOff(t *testing.T) {
	provider := memoryLevelsLiveProvider(t)
	t.Setenv("FIREWORKS_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OLLAMA_HOST", "")
	liveEnv(t)

	agent := startLiveLevelAgent(t, provider, &MemoryConfig{Level: MemoryLevelOff})
	defer agent.Stop()
	if _, err := agent.memory.Remember("Our packaging supplier is Verdane Kartonage.", []string{"supplier"}, 0.9, MemoryMetadata{Origin: MemoryOriginAPI}); err != nil {
		t.Fatal(err)
	}
	agent.InjectConsole("Who is our packaging supplier? If you do not know, reply exactly: UNKNOWN-SUPPLIER.")
	awaitLive(t, agent, "an answer", 3*time.Minute, func() bool { return len(liveAnswers(t, agent)) > 0 && liveAnswerContains(t, agent, "supplier")() })
	if liveAnswerContains(t, agent, "verdane")() {
		dumpLiveRun(t, agent)
		t.Fatal("level off answered from memory")
	}
	for _, name := range liveToolCalls(agent) {
		if name == "remember" || name == "memory_search" || name == "forget" {
			t.Fatalf("level off called %s", name)
		}
	}
}

// TestIntegration_MemoryLevelsFlush: a long conversation is compacted with the
// real model; the flush keeps the lasting facts as records and leaves the
// progress of the task to the summary.
func TestIntegration_MemoryLevelsFlush(t *testing.T) {
	provider := memoryLevelsLiveProvider(t)
	t.Setenv("FIREWORKS_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OLLAMA_HOST", "")
	liveEnv(t)

	// Only the flush may write: the agent's own tools are off.
	cfg := NewConfig()
	cfg.Directive = memoryLevelsLiveDirective
	cfg.Memory = &MemoryConfig{Level: MemoryLevelNotesFlush, Write: &MemoryWriteConfig{Explicit: boolPtr(false)}}
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	agent := NewThinker("", provider, cfg)
	defer agent.Stop()

	talk := []Message{
		{Role: "user", Content: "Hi, I'm Marta Oliveira, finance lead at Quillfeather Ltd. One thing to know about us: our fiscal year starts on 1 April, not in January."},
		{Role: "assistant", Content: "Thanks Marta. Noted that Quillfeather's fiscal year starts on 1 April."},
		{Role: "user", Content: "Also, always give me amounts in Swiss francs. I don't want to see euros or dollars."},
		{Role: "assistant", Content: "Understood, amounts in CHF from now on."},
		{Role: "user", Content: "Today I need the Q2 expense report checked. Start with the travel category."},
		{Role: "assistant", Content: "Travel category checked: 14 entries, total CHF 8,420, two entries without receipts (rows 6 and 11)."},
	}
	for i := 0; i < contextPressureKeepRecent+4; i++ {
		talk = append(talk,
			Message{Role: "user", Content: fmt.Sprintf("Now check row %d of the office supplies category.", i+1)},
			Message{Role: "assistant", Content: fmt.Sprintf("Row %d checked: receipt present, amount matches, CHF %d.", i+1, 40+i*3)})
	}
	agent.messages = append(agent.messages, talk...)

	result, err := agent.semanticCompactContext("live test")
	if err != nil {
		t.Fatalf("compaction: %v", err)
	}
	flushed := activeByOrigin(agent.memory, MemoryOriginFlush)
	for _, r := range flushed {
		t.Logf("flushed: tags=%v content=%q", r.Tags, r.Content)
	}
	t.Logf("summary: %.600s", result.summary)
	all := strings.ToLower(strings.Join(memoryContents(flushed), "\n"))
	if !strings.Contains(all, "april") {
		t.Fatal("the flush did not keep the fiscal year")
	}
	if !strings.Contains(all, "chf") && !strings.Contains(all, "swiss franc") {
		t.Fatal("the flush did not keep the currency preference")
	}
	if len(flushed) > 8 {
		t.Fatalf("the flush kept %d records for two lasting facts", len(flushed))
	}
	for _, r := range flushed {
		if r.Scope != "main" {
			t.Fatalf("flushed record scope: %+v", r)
		}
	}
	if got := agent.memory.Count(); got != len(flushed) {
		t.Fatalf("another writer added records: %d active, %d flushed", got, len(flushed))
	}

	// Compacting the same context again adds nothing word for word the same.
	before := agent.memory.Count()
	agent.messages = append([]Message{agent.messages[0]}, talk...)
	if _, err := agent.semanticCompactContext("live test repeat"); err != nil {
		t.Fatalf("second compaction: %v", err)
	}
	t.Logf("records after a repeated flush: %d (was %d)", agent.memory.Count(), before)
}

// hashedWordEmbeddings is a stand-in embedding service for machines with no
// embedding backend: a bag of hashed words. It is not a semantic model; it
// only lets the excerpts writer and embedding recall run end to end.
func hashedWordEmbeddings(t *testing.T) *embeddingBackend {
	t.Helper()
	const dim = 256
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Prompt string `json:"prompt"`
		}
		_ = json.NewDecoder(r.Body).Decode(&body)
		vector := make([]float64, dim)
		for word := range meaningfulMemoryTokens(tokenize(body.Prompt)) {
			h := fnv.New32a()
			_, _ = h.Write([]byte(word))
			vector[h.Sum32()%dim]++
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"embedding": vector})
	}))
	t.Cleanup(server.Close)
	return &embeddingBackend{URL: server.URL, Model: "hashed-words", Source: "ollama", Dim: dim}
}

// TestIntegration_MemoryLevelsRetrieval: a fact said in passing, which nobody
// chose to save, is found in a later conversation through an excerpt.
func TestIntegration_MemoryLevelsRetrieval(t *testing.T) {
	provider := memoryLevelsLiveProvider(t)
	realBackend := detectEmbeddingBackend()
	liveEnv(t)

	// Excerpts are the only writer, so the answer can only come from them.
	memory := &MemoryConfig{Level: MemoryLevelRetrieval, Write: &MemoryWriteConfig{Explicit: boolPtr(false), Flush: boolPtr(false)}}
	withBackend := func(agent *Thinker) {
		if realBackend == nil {
			agent.memory.backend = hashedWordEmbeddings(t)
		}
		t.Logf("embeddings: %s", agent.memory.backend.Source+"/"+agent.memory.backend.Model)
	}

	agent := startLiveLevelAgent(t, provider, memory)
	withBackend(agent)
	agent.InjectConsole("Quick one before my meeting: the spare key for the server room is kept by Tomasz Wierzba at reception. Anyway, what is 12 times 12?")
	awaitLive(t, agent, "the first answer", 3*time.Minute, liveAnswerContains(t, agent, "144"))
	time.Sleep(2 * time.Second) // let the turn reach the history file
	agent.Stop()

	stored, err := agent.memory.history.excerptPass(context.Background())
	if err != nil || stored == 0 {
		t.Fatalf("excerpt pass: stored=%d err=%v", stored, err)
	}
	for _, r := range activeByOrigin(agent.memory, MemoryOriginExcerpt) {
		t.Logf("excerpt: w=%.2f sources=%d content=%.300q", r.Weight, len(r.Sources), r.Content)
	}
	if got := agent.memory.Count(); got != len(activeByOrigin(agent.memory, MemoryOriginExcerpt)) {
		t.Fatalf("a writer other than excerpts added records: %v", memoryContents(agent.memory.Active()))
	}

	if err := os.RemoveAll("history"); err != nil {
		t.Fatal(err)
	}
	later := startLiveLevelAgent(t, provider, memory)
	defer later.Stop()
	withBackend(later)
	later.InjectConsole("Who keeps the spare key for the server room?")
	awaitLive(t, later, "an answer from the excerpt", 3*time.Minute, liveAnswerContains(t, later, "tomasz"))
}
