package core

import (
	"context"
	"os"
	"strings"
	"sync"
	"testing"
	"time"
)

// levelLoopProvider plays an agent that saves what it is told to remember and
// records everything Core sent it.
type levelLoopProvider struct {
	mu       sync.Mutex
	tools    map[string]bool
	sawText  []string
	remember string
}

func (p *levelLoopProvider) Chat(_ context.Context, messages []Message, _ string, tools []NativeTool, _ func(string), _ func(string), _ func(string, string, string)) (ChatResponse, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.tools = map[string]bool{}
	for _, tool := range tools {
		p.tools[tool.Name] = true
	}
	asked, saved := false, false
	for _, message := range messages {
		p.sawText = append(p.sawText, message.Content)
		if message.Role == "user" && strings.Contains(message.Content, "Please remember") {
			asked = true
		}
		for _, result := range message.ToolResults {
			if result.CallID == "remember-1" {
				saved = true
			}
		}
	}
	if p.remember != "" && asked && !saved && p.tools["remember"] {
		return ChatResponse{ToolCalls: []NativeToolCall{{ID: "remember-1", Name: "remember", Args: map[string]string{"content": p.remember, "tags": "user,pet"}}}}, nil
	}
	return ChatResponse{ToolCalls: []NativeToolCall{{ID: "pace", Name: "pace", Args: map[string]string{"sleep": "1h"}}}}, nil
}

func (p *levelLoopProvider) saw(text string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, content := range p.sawText {
		if strings.Contains(content, text) {
			return true
		}
	}
	return false
}

func (p *levelLoopProvider) hasTool(name string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.tools[name]
}

func (p *levelLoopProvider) Models() map[ModelTier]string {
	return map[ModelTier]string{ModelLarge: "test", ModelMedium: "test", ModelSmall: "test"}
}
func (p *levelLoopProvider) Name() string                           { return "level-loop" }
func (p *levelLoopProvider) CostPer1M() (float64, float64, float64) { return 0, 0, 0 }
func (p *levelLoopProvider) SupportsNativeTools() bool              { return true }
func (p *levelLoopProvider) AvailableBuiltinTools() []BuiltinTool   { return nil }
func (p *levelLoopProvider) SetBuiltinTools([]string)               {}
func (p *levelLoopProvider) WithBuiltins([]string) LLMProvider      { return p }

func awaitLevel(t *testing.T, what string, check func() bool) {
	t.Helper()
	deadline := time.After(15 * time.Second)
	for !check() {
		select {
		case <-deadline:
			t.Fatalf("timed out waiting for %s", what)
		case <-time.After(20 * time.Millisecond):
		}
	}
}

func startLevelAgent(t *testing.T, provider LLMProvider, memory *MemoryConfig, mutate ...func(*Config)) *Thinker {
	t.Helper()
	cfg := NewConfig()
	cfg.Directive = "You are a helpful assistant."
	cfg.Memory = memory
	for _, fn := range mutate {
		fn(cfg)
	}
	if err := cfg.Save(); err != nil {
		t.Fatal(err)
	}
	agent := NewThinker("", provider, cfg)
	go agent.Run()
	return agent
}

func TestNotesLevelSavesInOneRunAndRecallsInTheNext(t *testing.T) {
	t.Setenv("FIREWORKS_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OLLAMA_HOST", "")
	t.Chdir(t.TempDir())

	first := &levelLoopProvider{remember: "The user's dog is called Biscuit."}
	agent := startLevelAgent(t, first, &MemoryConfig{Level: MemoryLevelNotes})
	agent.InjectConsole("Please remember that my dog is called Biscuit.")
	awaitLevel(t, "the agent's note", func() bool { return len(activeByOrigin(agent.memory, MemoryOriginAgent)) == 1 })
	note := activeByOrigin(agent.memory, MemoryOriginAgent)[0]
	if note.Scope != "main" || note.Content != "The user's dog is called Biscuit." {
		t.Fatalf("note: %+v", note)
	}
	if !first.hasTool("memory_search") || !first.hasTool("forget") {
		t.Fatal("the model was not given the memory tools")
	}
	if _, _, running := agent.threads.threadKind("unconscious"); running {
		t.Fatal("the notes level started the learner thread")
	}
	agent.Stop()

	// A fresh process with an empty conversation gets the note back by recall.
	if err := os.RemoveAll("history"); err != nil {
		t.Fatal(err)
	}
	second := &levelLoopProvider{}
	again := startLevelAgent(t, second, &MemoryConfig{Level: MemoryLevelNotes})
	again.InjectConsole("What is my dog called?")
	awaitLevel(t, "the recalled note", func() bool { return second.saw("Biscuit") })
	again.Stop()

	// The same question at level off recalls nothing and offers no tools.
	if err := os.RemoveAll("history"); err != nil {
		t.Fatal(err)
	}
	third := &levelLoopProvider{}
	off := startLevelAgent(t, third, &MemoryConfig{Level: MemoryLevelOff})
	off.InjectConsole("What is my dog called?")
	awaitLevel(t, "the question to reach the model", func() bool { return third.saw("What is my dog called?") })
	time.Sleep(200 * time.Millisecond)
	if third.saw("Biscuit") {
		t.Fatal("level off still recalled a memory")
	}
	if third.hasTool("remember") || third.hasTool("memory_search") {
		t.Fatal("level off still offered memory tools")
	}
	if off.memory.Count() != 1 {
		t.Fatal("changing the level changed the stored records")
	}
	off.Stop()
}

func TestLearnerThreadFollowsTheLevel(t *testing.T) {
	t.Setenv("FIREWORKS_API_KEY", "")
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv("OLLAMA_HOST", "")
	saved := func(cfg *Config) {
		cfg.Threads = []PersistentThread{{ID: "unconscious", ParentID: "main", System: true, Directive: unconsciousDirectiveV2, Tools: []string{"review_history", "pace"}}}
	}
	running := func(agent *Thinker) bool {
		_, _, ok := agent.threads.threadKind("unconscious")
		return ok
	}
	cases := []struct {
		name   string
		memory *MemoryConfig
		mutate []func(*Config)
		want   bool
	}{
		{"learning starts it", &MemoryConfig{Level: MemoryLevelLearning}, nil, true},
		{"notes does not", &MemoryConfig{Level: MemoryLevelNotes}, nil, false},
		{"a saved learner stays off below learning", &MemoryConfig{Level: MemoryLevelNotesFlush}, []func(*Config){saved}, false},
		{"the old flag alone still starts it", nil, []func(*Config){func(c *Config) { c.Unconscious = true }}, true},
		{"without a memory block a saved learner runs as before", nil, []func(*Config){saved}, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Chdir(t.TempDir())
			agent := startLevelAgent(t, &levelLoopProvider{}, c.memory, c.mutate...)
			defer agent.Stop()
			if got := running(agent); got != c.want {
				t.Fatalf("learner running = %v, want %v", got, c.want)
			}
			if status := agent.memoryStatus(); status["learner_running"] != c.want {
				t.Fatalf("status: %+v", status)
			}
		})
	}
}
