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
//	RUN_CHAT_IMAGE_LIVE=kimi                Kimi K3 through OpenCode Go (OPENCODE_GO_API_KEY)
func TestIntegration_ChatImageSurvivesToolLoading(t *testing.T) {
	target := os.Getenv("RUN_CHAT_IMAGE_LIVE")
	if testing.Short() || target == "" {
		t.Skip("set RUN_CHAT_IMAGE_LIVE=codex, claude-subscription or kimi without -short")
	}
	provider, model := chatImageLiveProvider(t, target)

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

func chatImageLiveProvider(t *testing.T, target string) (LLMProvider, string) {
	t.Helper()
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
	case "kimi":
		loadIntegrationEnv()
		key := os.Getenv("OPENCODE_GO_API_KEY")
		if key == "" {
			t.Fatal("set OPENCODE_GO_API_KEY for the live Kimi test")
		}
		provider, model = NewOpenCodeGoProvider(key), "kimi-k3"
	default:
		t.Fatalf("unknown RUN_CHAT_IMAGE_LIVE %q", target)
	}
	return provider, model
}

// TestIntegration_ChatImageFollowUps runs the cases found in review against a
// real model (RUN_CHAT_IMAGE_LIVE as above):
//   - a picture sent again after its first copy retired is shown to the model;
//   - the image of a late tool result and a chat image in one message are
//     told apart by their labels;
//   - kimi only: a model on the same gateway that refuses image input
//     (glm-5.3) answers once Core asks again without the images.
func TestIntegration_ChatImageFollowUps(t *testing.T) {
	target := os.Getenv("RUN_CHAT_IMAGE_LIVE")
	if testing.Short() || target == "" {
		t.Skip("set RUN_CHAT_IMAGE_LIVE=codex, claude-subscription or kimi without -short")
	}
	provider, model := chatImageLiveProvider(t, target)
	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	const system = "You answer questions about the images in the conversation, in one or two plain sentences."
	const question = "What colour is the background, and in which corner is the white square?"
	ask := func(t *testing.T, th *Thinker) (string, []Message) {
		t.Helper()
		request := th.prepareToolResultRequest(th.messages)
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
		defer cancel()
		resp, err := provider.Chat(ctx, request, model, nil, nil, nil, nil)
		if err != nil {
			t.Fatalf("%s: %v", model, err)
		}
		answer := strings.ToLower(resp.Text)
		t.Logf("model=%s images_sent=%d prompt=%d answer=%q", model, len(inlineChatImages(request)), resp.Usage.PromptTokens, answer)
		return answer, request
	}
	says := func(answer string, frame liveFrame) bool {
		return strings.Contains(answer, frame.color) && strings.Contains(strings.ReplaceAll(answer, "-", " "), strings.ReplaceAll(frame.corner, "-", " "))
	}

	t.Run("picture sent again after retirement", func(t *testing.T) {
		frames := liveVideoFrames(t, rng, keptToolImagesHighCount+1)
		th := newTestThinker()
		defer th.Stop()
		th.session = NewSession(t.TempDir(), "main")
		th.messages = []Message{{Role: "system", Content: system}}
		for _, frame := range frames {
			th.messages = append(th.messages,
				Message{Role: "user", Parts: []ContentPart{{Type: "text", Text: "Keep this screenshot for later."}, chatImagePart(frame.data)}},
				Message{Role: "assistant", Content: "Noted."})
		}
		if got := len(inlineChatImages(th.prepareToolResultRequest(th.messages))); got != keptToolImagesLowCount {
			t.Fatalf("%d images sent after the batch, want %d", got, keptToolImagesLowCount)
		}
		th.messages = append(th.messages, Message{Role: "user", Parts: []ContentPart{
			{Type: "text", Text: "Here is one more screenshot. Answer about this one only. " + question}, chatImagePart(frames[0].data)}})
		answer, request := ask(t, th)
		if got := len(inlineChatImages(request[len(request)-1:])); got != 1 {
			t.Fatalf("the picture sent again was left out of the request (%d images in its message)", got)
		}
		t.Logf("sent again: %s background, white square %s", frames[0].color, frames[0].corner)
		if !says(answer, frames[0]) {
			t.Fatalf("the picture is %s with the square %s; the answer does not say so: %q", frames[0].color, frames[0].corner, answer)
		}
	})

	t.Run("late tool image beside a chat image", func(t *testing.T) {
		frames := liveVideoFrames(t, rng, 2)
		th := newTestThinker()
		defer th.Stop()
		th.session = NewSession(t.TempDir(), "main")
		parts := []ContentPart{{Type: "text", Text: "[late-result] Tool video_frames (call id=call_1) completed: 1 frame extracted.\n" +
			"For the image from video_frames and for my attached screenshot, each in its own sentence: " + question}}
		parts = append(parts, toolResponseParts(ToolResponse{Images: []ToolImage{{Data: frames[0].data}}}, "video_frames")...)
		parts = append(parts, chatImagePart(frames[1].data))
		th.messages = []Message{{Role: "system", Content: system}, {Role: "user", Parts: parts}}
		answer, request := ask(t, th)
		text := requestText(request)
		if !strings.Contains(text, "[Image from video_frames]") || !strings.Contains(text, chatImageLabel(1, 1)) {
			t.Fatalf("the request lacks the tool caption or the chat label: %q", text)
		}
		t.Logf("video_frames: %s, %s; attached: %s, %s", frames[0].color, frames[0].corner, frames[1].color, frames[1].corner)
		for i, frame := range frames {
			if !says(answer, frame) {
				t.Fatalf("image %d is %s with the square %s; the answer does not say so: %q", i+1, frame.color, frame.corner, answer)
			}
		}
	})

	if target != "kimi" {
		return
	}
	t.Run("a model that refuses images", func(t *testing.T) {
		const refusing = "glm-5.3"
		th := retryTestThinker(&fixedModelProvider{LLMProvider: NewOpenCodeGoProvider(os.Getenv("OPENCODE_GO_API_KEY")), model: refusing})
		th.session = NewSession(t.TempDir(), "main")
		frame := liveVideoFrames(t, rng, 1)[0]
		th.messages = []Message{
			{Role: "system", Content: "Answer in one short sentence."},
			{Role: "user", Parts: []ContentPart{{Type: "text", Text: "Say hello, then say whether you can see an image."}, chatImagePart(frame.data)}},
		}
		// The model on its own refuses the request while it carries the image.
		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Minute)
		defer cancel()
		if _, err := th.provider.Chat(ctx, th.messages, refusing, nil, nil, nil, nil); err == nil {
			t.Skipf("%s accepted an image; it no longer shows the refusal", refusing)
		} else {
			t.Logf("%s with the image: %v", refusing, err)
			if !isProviderRequestRejection(err) {
				t.Fatalf("Core does not read this as a refused request: %v", err)
			}
		}
		resp, err := th.callLLMWithRetry(context.Background())
		if err != nil {
			t.Fatalf("no answer after the retry without images: %v", err)
		}
		t.Logf("%s without the image: %q", refusing, resp.Text)
		if len(inlineChatImages(th.messages)) != 0 || !strings.Contains(requestText(th.messages), transientAttachmentHistoryNotice) {
			t.Fatalf("the conversation still holds the refused image: %#v", th.messages[1])
		}
	})
}
