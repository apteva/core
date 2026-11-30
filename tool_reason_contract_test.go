package core

import (
	"encoding/json"
	"strings"
	"testing"
)

// The reason leads the required list for every tool, whatever the tool's own
// required arguments, and the schema reminder says to write it first.
func TestInjectedReasonLeadsRequiredArguments(t *testing.T) {
	for name, schema := range map[string]map[string]any{
		"no required":       {"type": "object", "properties": map[string]any{"q": map[string]any{"type": "string"}}},
		"required []any":    {"type": "object", "required": []any{"id", "title"}},
		"required []string": {"type": "object", "required": []string{"id", "title"}},
		"empty schema":      {},
	} {
		out := copyAndInjectReason(schema)
		required, _ := out["required"].([]any)
		if len(required) == 0 || required[0] != "_reason" {
			t.Fatalf("%s: required = %v, want _reason first", name, required)
		}
		seen := 0
		for _, item := range required {
			if item == "_reason" {
				seen++
			}
		}
		if seen != 1 {
			t.Fatalf("%s: _reason listed %d times in %v", name, seen, required)
		}
		if _, has := schema["required"]; has && len(required) != 3 {
			t.Fatalf("%s: tool's own required arguments lost: %v", name, required)
		}
		reason, _ := out["properties"].(map[string]any)["_reason"].(map[string]any)
		description, _ := reason["description"].(string)
		if !strings.HasPrefix(description, "Written first") || len(description) > 90 {
			t.Fatalf("%s: _reason description = %q", name, description)
		}
		// Providers send the schema as JSON; the order survives encoding.
		raw, _ := json.Marshal(out["required"])
		if !strings.HasPrefix(string(raw), `["_reason"`) {
			t.Fatalf("%s: encoded required = %s", name, raw)
		}
	}
}

// Every text-model role gets the one full rule; the voice role gets only the
// short reminder, so a live call is not slowed by longer instructions.
func TestReasonRuleReachesEveryTextRole(t *testing.T) {
	for _, must := range []string{
		"Write it as the first argument",
		"names the specific item the call acts on",
		"by its name or title when you have it, otherwise its id",
		"never give different items the same reason",
		"sentence-case",
	} {
		if !strings.Contains(toolReasonContract, must) {
			t.Fatalf("rule lost %q: %s", must, toolReasonContract)
		}
	}
	for _, old := range []string{"capitalized", "maximum 6 words"} {
		if strings.Contains(toolReasonContract, old) || strings.Contains(baseSystemPrompt, old) {
			t.Fatalf("old wording %q is still present", old)
		}
	}
	for name, prompt := range map[string]string{
		"main":   baseSystemPrompt,
		"worker": baseThreadPromptTemplate,
		"leader": leaderThreadPromptTemplate,
	} {
		if strings.Count(prompt, toolReasonContract) != 1 {
			t.Fatalf("%s prompt carries the rule %d times, want once", name, strings.Count(prompt, toolReasonContract))
		}
	}
	if strings.Contains(realtimeBasePrompt, toolReasonContract) {
		t.Fatal("voice prompt carries the full rule")
	}
	if !strings.Contains(realtimeBasePrompt, "written as the first argument") {
		t.Fatal("voice prompt does not ask for the reason first")
	}
}
