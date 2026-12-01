package core

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"testing"
	"time"
)

// TestIntegration_ChatImageSurvivesToolLoading replays the case that lost the
// user's screenshot: the model must spend its first request loading the reply
// tool, and only the second request can describe the image.
//
//	RUN_CHAT_IMAGE_LIVE=codex               gpt-6.2-sol through the local Codex sign-in
//	RUN_CHAT_IMAGE_LIVE=claude-subscription Sonnet through the local Apteva Server
//	  (CHAT_IMAGE_LIVE_CORE_KEY: a running agent's core key;
//	   CHAT_IMAGE_LIVE_SERVER_URL: defaults to http://localhost:5280)
func TestIntegration_ChatImageSurvivesToolLoading(t *testing.T) {
	target := os.Getenv("RUN_CHAT_IMAGE_LIVE")
	if testing.Short() || target == "" {
		t.Skip("set RUN_CHAT_IMAGE_LIVE=codex or claude-subscription without -short")
	}
	var provider LLMProvider
	var model string
	switch target {
	case "codex":
		token := codexAccessTokenForMemorySmoke(t)
		if token == "" {
			t.Fatal("live Codex test requested without a valid local credential")
		}
		provider, model = toolReasonLiveProvider(t, token), "gpt-6.2-sol"
	case "claude-subscription":
		key := os.Getenv("CHAT_IMAGE_LIVE_CORE_KEY")
		if key == "" {
			t.Fatal("set CHAT_IMAGE_LIVE_CORE_KEY to a running agent's core key")
		}
		serverURL := strings.TrimRight(os.Getenv("CHAT_IMAGE_LIVE_SERVER_URL"), "/")
		if serverURL == "" {
			serverURL = "http://localhost:5280"
		}
		provider, model = NewClaudeSubscriptionProvider(serverURL+"/api/llm/claude-subscription/chat/completions", key), "sonnet"
	default:
		t.Fatalf("unknown RUN_CHAT_IMAGE_LIVE %q", target)
	}

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	frames := liveVideoFrames(t, rng, 2)
	t.Logf("image 1: %s background, white square %s; image 2: %s background, white square %s",
		frames[0].color, frames[0].corner, frames[1].color, frames[1].corner)

	object := func(properties map[string]any, required ...string) map[string]any {
		return map[string]any{"type": "object", "properties": properties, "required": required}
	}
	loadTool := NativeTool{Name: "load_tool", Description: "Loads a tool by name so you can call it in your next step.",
		Parameters: object(map[string]any{"name": map[string]any{"type": "string"}}, "name")}
	replyTool := NativeTool{Name: "chat_reply", Description: "Sends your answer to the user in the chat.",
		Parameters: object(map[string]any{"text": map[string]any{"type": "string"}}, "text")}

	th := newTestThinker()
	defer th.Stop()
	th.session = NewSession(t.TempDir(), "main")
	th.messages = []Message{
		{Role: "system", Content: "You answer chat messages. The only way to answer is the chat_reply tool. It is not loaded yet: first call load_tool with name \"chat_reply\", and call chat_reply only in the step after that. Never answer in plain text."},
		{Role: "user", Parts: []ContentPart{
			{Type: "text", Text: "Two screenshots. For each one: what colour is the background, and in which corner is the white square?"},
			chatImagePart(frames[0].data),
			chatImagePart(frames[1].data),
		}},
	}

	call := func(label string, tools []NativeTool) (ChatResponse, []Message) {
		t.Helper()
		request := th.prepareToolResultRequest(th.messages)
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
		defer cancel()
		resp, err := provider.Chat(ctx, request, model, tools, nil, nil, nil)
		if err != nil {
			t.Fatalf("%s: %v", label, err)
		}
		// As the request success path does.
		consumeOneShotAttachments(th.messages)
		th.markToolResultsConsumed(request)
		t.Logf("%-8s model=%s images_sent=%d prompt=%d calls=%d text=%q", label, model, len(inlineChatImages(request)), resp.Usage.PromptTokens, len(resp.ToolCalls), resp.Text)
		return resp, request
	}

	// Request 1: the model can only load the tool.
	resp, request := call("load", []NativeTool{loadTool})
	if len(inlineChatImages(request)) != 2 {
		t.Fatal("the first request did not carry both images")
	}
	if len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Name != "load_tool" {
		t.Fatalf("want one load_tool call, got calls=%+v text=%q", resp.ToolCalls, resp.Text)
	}
	th.messages = append(th.messages,
		Message{Role: "assistant", Content: resp.Text, ToolCalls: resp.ToolCalls, Reasoning: resp.Reasoning, ProviderState: resp.ProviderState},
		Message{Role: "user", ToolResults: []ToolResult{{CallID: resp.ToolCalls[0].ID, Content: "chat_reply is loaded. Call it now."}}})

	// Request 2: the answer needs the images the user sent before request 1.
	resp, request = call("reply", []NativeTool{loadTool, replyTool})
	if len(inlineChatImages(request)) != 2 {
		t.Fatal("the second request no longer carried the images")
	}
	if len(resp.ToolCalls) != 1 || resp.ToolCalls[0].Name != "chat_reply" {
		t.Fatalf("want one chat_reply call, got calls=%+v text=%q", resp.ToolCalls, resp.Text)
	}
	answer := strings.ToLower(fmt.Sprint(resp.ToolCalls[0].Args["text"]))
	t.Logf("answer: %s", answer)
	if strings.Contains(answer, "can't see") || strings.Contains(answer, "cannot see") || strings.Contains(answer, "no image") {
		t.Fatalf("the model says it has no images: %q", answer)
	}
	for i, frame := range frames {
		corner := strings.ReplaceAll(frame.corner, "-", " ")
		if !strings.Contains(answer, frame.color) || !strings.Contains(strings.ReplaceAll(answer, "-", " "), corner) {
			t.Fatalf("image %d is %s with the square %s; the answer does not say so: %q", i+1, frame.color, frame.corner, answer)
		}
	}
}
