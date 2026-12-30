package core

import (
	"context"
	"encoding/base64"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func chatImagePart(data []byte) ContentPart {
	return ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(data)}}
}

func inlineChatImages(messages []Message) []string {
	var urls []string
	for _, m := range messages {
		for _, p := range m.Parts {
			if isInlineChatImage(p) {
				urls = append(urls, p.ImageURL.URL)
			}
		}
	}
	return urls
}

func requestText(messages []Message) string {
	var b strings.Builder
	for _, m := range messages {
		b.WriteString(m.Content)
		for _, p := range m.Parts {
			b.WriteString(p.Text)
		}
		b.WriteString("\n")
	}
	return b.String()
}

func TestChatPreviewLabelsAreOptional(t *testing.T) {
	if _, _, err := parseAPIEventMessage([]byte(`[{"type":"text","text":"request","optional_image":true}]`)); err == nil {
		t.Fatal("text cannot be optional")
	}
	_, parts, err := parseAPIEventMessage([]byte(`[{"type":"text","text":"request"},{"type":"image_url","optional_image":true,"image_url":{"url":"data:image/png;base64,AQID"}}]`))
	if err != nil {
		t.Fatal(err)
	}
	msg := []Message{{Role: "user", Parts: labelChatImages(parts, func(int) int { return 0 })}}
	th := &Thinker{}
	if got := th.chatPreviewsForModel(msg, "other", "unknown"); requestText(got) != "request\n" || len(got[0].Parts) != 1 {
		t.Fatal("removed image left a misleading label")
	}
	if got := th.chatPreviewsForModel(msg, "openai-codex", "gpt-6.2-sol"); !strings.Contains(requestText(got), chatImageLabel(1, 1)) || len(inlineChatImages(got)) != 1 {
		t.Fatal("lost preview or label")
	}
}

func TestChatPreviewsFollowTheActualModel(t *testing.T) {
	th := &Thinker{config: &Config{Providers: []ProviderConfig{
		{Name: "custom", ModelCapabilities: map[string]ModelCapabilities{"shared": {InputModalities: []string{"text", "image"}}}},
		{Name: "openai-codex", ModelCapabilities: map[string]ModelCapabilities{"shared": {InputModalities: []string{"text"}}, "gpt-6.2-sol": {InputModalities: []string{"text"}}}},
	}}}
	image := chatImagePart([]byte("preview"))
	image.OptionalImage = true
	original := []Message{{Role: "user", Parts: []ContentPart{{Type: "text", Text: "blobref://first"}, image, {Type: "text", Text: "blobref://second"}, image}}}
	for _, tc := range []struct {
		provider, model string
		want            int
	}{
		{"custom", "shared", 2}, {"openai-codex", "shared", 0}, {"openai-codex", "gpt-6.2-sol", 0},
		{"unknown", "unknown", 0}, {"openai-codex", "gpt-5.4", 2}, {"custom", "shared", 2},
	} {
		got := th.chatPreviewsForModel(original, tc.provider, tc.model)
		if len(inlineChatImages(got)) != tc.want || requestText(got) != requestText(original) {
			t.Fatalf("%s/%s lost handles or projected wrong images", tc.provider, tc.model)
		}
		for _, p := range got[0].Parts {
			if p.OptionalImage {
				t.Fatal("internal marker escaped to provider")
			}
		}
		if !original[0].Parts[1].OptionalImage || len(inlineChatImages(original)) != 2 {
			t.Fatal("modified original request")
		}
	}
}

// The first request of a turn is often spent loading a tool. The image the
// user sent must still be there when the model answers.
func TestInlineChatImageStaysAfterTheFirstRequest(t *testing.T) {
	provider := &scriptedRetryProvider{name: "primary", response: ChatResponse{Text: "ok"}}
	thinker := retryTestThinker(provider)
	thinker.telemetry = &Telemetry{notify: make(chan struct{}, 1), quit: make(chan struct{})}
	frame := testFrames(t, 1)[0]
	image := chatImagePart(frame)
	thinker.messages[1] = Message{Role: "user", Parts: []ContentPart{
		{Type: "text", Text: "What is on this screenshot?"},
		image,
		{Type: "image_url", ImageURL: &ImageURL{URL: "https://objects.example.test/frame.jpg?signature=secret"}},
	}}

	for request := 1; request <= 3; request++ {
		if _, err := thinker.callLLMWithRetry(context.Background()); err != nil {
			t.Fatalf("request %d: %v", request, err)
		}
		got := inlineChatImages(thinker.messages)
		if len(got) != 1 || got[0] != image.ImageURL.URL {
			t.Fatalf("after request %d the conversation holds %d inline images, want the one the user sent", request, len(got))
		}
		// The model spent this request on a tool; the next one follows.
		thinker.messages = append(thinker.messages,
			Message{Role: "assistant", ToolCalls: []NativeToolCall{{ID: fmt.Sprintf("call-%d", request), Name: "search_tools"}}},
			Message{Role: "user", ToolResults: []ToolResult{{CallID: fmt.Sprintf("call-%d", request), Content: "loaded"}}})
	}

	// The linked image is one-shot as before: sent once, then a receipt.
	text := requestText(thinker.messages)
	if strings.Contains(text, "signature=secret") || transientAttachmentCount(thinker.messages) != 1 {
		t.Fatalf("the linked image should be gone and only the inline one left: %q", text)
	}
	if !strings.Contains(text, transientAttachmentHistoryNotice) {
		t.Fatalf("the linked image left no receipt: %q", text)
	}
	events, _ := thinker.telemetry.Events(0)
	consumed := 0
	for _, event := range events {
		if event.Type == "attachment.consumed" {
			consumed++
			if !strings.Contains(string(event.Data), `"count":1`) {
				t.Fatalf("attachment.consumed = %s, want count 1 (the linked image only)", event.Data)
			}
		}
	}
	if consumed != 1 {
		t.Fatalf("attachment.consumed emitted %d times, want once", consumed)
	}
}

// A request with a later model turn still carries the image, labelled.
func TestInlineChatImageIsSentLabelledOnLaterRequests(t *testing.T) {
	th := &Thinker{threadID: "main", session: NewSession(t.TempDir(), "main")}
	frames := testFrames(t, 2)
	th.messages = []Message{
		{Role: "system", Content: "Help."},
		{Role: "user", Parts: []ContentPart{{Type: "text", Text: "Compare these."}, chatImagePart(frames[0]), chatImagePart(frames[1])}},
	}
	first := th.prepareToolResultRequest(th.messages)
	appendToolTurn(th, "load", "search_tools", "Loaded conversations_send.", nil)
	second := th.prepareToolResultRequest(th.messages)

	for name, request := range map[string][]Message{"first": first, "second": second} {
		if got := inlineChatImages(request); len(got) != 2 {
			t.Fatalf("%s request carries %d chat images, want 2", name, len(got))
		}
		text := requestText(request)
		if !strings.Contains(text, chatImageLabel(1, 2)) || !strings.Contains(text, chatImageLabel(2, 2)) {
			t.Fatalf("%s request does not label the images: %q", name, text)
		}
	}
	// The stored message is untouched, and the earlier message is sent
	// byte-identical, so the provider's cached prefix still matches.
	if len(th.messages[1].Parts) != 3 {
		t.Fatalf("labels leaked into the stored message: %#v", th.messages[1].Parts)
	}
	if requestJSON(t, first[1:2]) != requestJSON(t, second[1:2]) {
		t.Fatal("the user message changed between requests")
	}
}

// Chat images and tool images share one budget: past the high mark the
// oldest retire, whichever kind they are. An image the model has not answered
// yet is never retired.
func TestChatImagesShareTheToolImageBudget(t *testing.T) {
	th := &Thinker{threadID: "main", session: NewSession(t.TempDir(), "main")}
	frames := testFrames(t, keptToolImagesHighCount+3)
	th.messages = []Message{
		{Role: "system", Content: "Help."},
		{Role: "user", Parts: []ContentPart{{Type: "text", Text: "Old screenshots."}, chatImagePart(frames[0]), chatImagePart(frames[1])}},
	}
	// Two chat images plus tool images up to exactly the high mark: all sent.
	for i := 2; i < keptToolImagesHighCount; i++ {
		appendToolTurn(th, fmt.Sprintf("view-%d", i), "render_view", "Rendered.", []ToolImage{{Data: frames[i], Label: "View"}})
		th.markToolResultsConsumed(th.prepareToolResultRequest(th.messages))
	}
	if got := inlineChatImages(th.prepareToolResultRequest(th.messages)); len(got) != 2 {
		t.Fatalf("at the high mark the request carries %d chat images, want 2", len(got))
	}

	// A new chat message with one more image goes over the mark.
	th.messages = append(th.messages, Message{Role: "user", Parts: []ContentPart{{Type: "text", Text: "And this one?"}, chatImagePart(frames[keptToolImagesHighCount])}})
	epoch := th.promptCacheEpoch
	request := th.prepareToolResultRequest(th.messages)
	if th.promptCacheEpoch != epoch+1 {
		t.Fatalf("cache epoch %d -> %d, want one reset for the batch", epoch, th.promptCacheEpoch)
	}
	got := inlineChatImages(request)
	if len(got) != 1 || got[0] != th.messages[len(th.messages)-1].Parts[1].ImageURL.URL {
		t.Fatalf("request carries %d chat images, want only the new unanswered one", len(got))
	}
	text := requestText(request)
	if !strings.Contains(text, chatImageRemovedNote(1, 2)) || !strings.Contains(text, chatImageRemovedNote(2, 2)) {
		t.Fatalf("the retired chat images left no note: %q", text)
	}
	total := len(got)
	for _, m := range request {
		for _, r := range m.ToolResults {
			total += len(r.Images)
		}
	}
	if total != keptToolImagesLowCount {
		t.Fatalf("request carries %d images after the batch, want the low mark %d", total, keptToolImagesLowCount)
	}
	// The stored messages keep every image; a repeat changes nothing.
	if len(inlineChatImages(th.messages)) != 3 {
		t.Fatal("retirement must not touch the stored messages")
	}
	if again := th.prepareToolResultRequest(th.messages); requestJSON(t, again) != requestJSON(t, request) || th.promptCacheEpoch != epoch+1 {
		t.Fatal("a repeated request must be byte-identical with no new reset")
	}
}

// More unanswered chat images than the budget allows are all sent once.
func TestUnansweredChatImagesAreNeverRetired(t *testing.T) {
	th := &Thinker{threadID: "main", session: NewSession(t.TempDir(), "main")}
	frames := testFrames(t, keptToolImagesHighCount+4)
	parts := []ContentPart{{Type: "text", Text: "All of these."}}
	for _, frame := range frames {
		parts = append(parts, chatImagePart(frame))
	}
	th.messages = []Message{{Role: "system", Content: "Help."}, {Role: "user", Parts: parts}}
	if got := inlineChatImages(th.prepareToolResultRequest(th.messages)); len(got) != len(frames) {
		t.Fatalf("request carries %d images, want all %d the model has not seen", len(got), len(frames))
	}
}

// The session file holds a reference, the archive holds the bytes, and a
// reload gives the model the image back.
func TestSessionKeepsInlineChatImageAcrossReload(t *testing.T) {
	dir := t.TempDir()
	session := NewSession(dir, "chat-image")
	frame := testFrames(t, 1)[0]
	image := chatImagePart(frame)
	live := Message{Role: "user", Parts: []ContentPart{
		{Type: "text", Text: "Keep this screenshot."},
		image,
		{Type: "image_url", ImageURL: &ImageURL{URL: "https://objects.example.test/frame.jpg?signature=secret"}},
	}}
	if err := session.AppendMessage(live, 1, TokenUsage{}); err != nil {
		t.Fatalf("AppendMessage: %v", err)
	}
	if live.Parts[1].ImageURL.URL != image.ImageURL.URL {
		t.Fatal("saving changed the live message")
	}

	durable, err := os.ReadFile(session.path)
	if err != nil {
		t.Fatal(err)
	}
	encoded := base64.StdEncoding.EncodeToString(frame)
	if strings.Contains(string(durable), encoded[:64]) || strings.Contains(string(durable), "signature=secret") {
		t.Fatal("the session file holds image bytes or the access link")
	}
	if !strings.Contains(string(durable), archivedChatImageScheme) {
		t.Fatalf("the session file has no archive reference: %s", durable)
	}

	loaded, _ := NewSession(dir, "chat-image").LoadTail(10)
	if len(loaded) != 1 {
		t.Fatalf("loaded %d messages", len(loaded))
	}
	if got := inlineChatImages(loaded); len(got) != 1 || got[0] != image.ImageURL.URL {
		t.Fatalf("reload gave back %d inline images, want the original", len(got))
	}
	if transientAttachmentCount(loaded) != 1 || !strings.Contains(requestText(loaded), transientAttachmentHistoryNotice) {
		t.Fatalf("the linked image should be a receipt after reload: %#v", loaded[0])
	}

	// Readers of the history get a receipt, not bytes or references.
	entries, _, err := session.LoadAfter(0, 10)
	if err != nil || len(entries) != 1 {
		t.Fatalf("LoadAfter: %d entries, err %v", len(entries), err)
	}
	if len(entries[0].Parts) != 0 || !strings.Contains(entries[0].Content, transientAttachmentHistoryNotice) {
		t.Fatalf("history readers got %#v", entries[0])
	}

	// If the archive loses the image, the message loads with a receipt.
	objects, _ := filepath.Glob(filepath.Join(dir, "*", "tool-results", "objects", "sha256", "*", "*.json"))
	if len(objects) == 0 {
		objects, _ = filepath.Glob(filepath.Join(session.archive.historyDir, "tool-results", "objects", "sha256", "*", "*.json"))
	}
	if len(objects) != 1 {
		t.Fatalf("archive holds %d objects, want the one image", len(objects))
	}
	if err := os.Remove(objects[0]); err != nil {
		t.Fatal(err)
	}
	lost, _ := NewSession(dir, "chat-image").LoadTail(10)
	if len(lost) != 1 || transientAttachmentCount(lost) != 0 || !strings.Contains(requestText(lost), transientAttachmentHistoryNotice) {
		t.Fatalf("a lost image should load as a receipt: %#v", lost)
	}
}

// Voice sessions keep the old rule: every attachment is used once.
func TestConsumeTransientAttachmentsStillRemovesInlineImages(t *testing.T) {
	messages := []Message{{Role: "user", Parts: []ContentPart{{Type: "text", Text: "Look."}, chatImagePart(testFrames(t, 1)[0])}}}
	if got := consumeTransientAttachments(messages); got != 1 || len(messages[0].Parts) != 0 {
		t.Fatalf("removed %d, parts %#v", got, messages[0].Parts)
	}
}

// A picture sent again is a new image: the first copy having retired must not
// hide it. Messages are named by their inbox event when they have one, and by
// content and copy count when they do not.
func TestChatImageSentAgainAfterRetirementIsShown(t *testing.T) {
	for _, named := range []bool{true, false} {
		t.Run(fmt.Sprintf("event_ids=%v", named), func(t *testing.T) {
			frames := testFrames(t, keptToolImagesHighCount+1)
			image := func(i, seq int) Message {
				m := Message{Role: "user", Parts: []ContentPart{{Type: "text", Text: "look"}, chatImagePart(frames[i])}}
				if named {
					m.EventIDs = []string{fmt.Sprintf("evt-%d", seq)}
				}
				return m
			}
			var r keptToolImageRetirement
			var msgs []Message
			for i := range frames {
				msgs = append(msgs, image(i, i), Message{Role: "assistant", Content: "ok"})
			}
			_, removed, retired := r.apply(msgs, nil)
			want := len(frames) - keptToolImagesLowCount
			if removed != want || retired != want {
				t.Fatalf("removed %d, retired %d, want the oldest %d", removed, retired, want)
			}

			// The first picture again, not answered yet.
			msgs = append(msgs, image(0, len(frames)))
			projected, removed, retired := r.apply(msgs, nil)
			if got := inlineChatImages(projected[len(projected)-1:]); len(got) != 1 || removed != want || retired != 0 {
				t.Fatalf("the picture sent again: %d images in its message, %d removed, %d retired", len(got), removed, retired)
			}
			// It stays once the model has answered, and the old copy stays out.
			msgs = append(msgs, Message{Role: "assistant", Content: "ok"})
			projected, removed, _ = r.apply(msgs, nil)
			if got := inlineChatImages(projected[len(projected)-2:]); len(got) != 1 || removed != want {
				t.Fatalf("after the answer: %d images in its message, %d removed", len(got), removed)
			}
			if got := inlineChatImages(projected[:1]); len(got) != 0 {
				t.Fatal("the retired first copy came back")
			}
		})
	}
}

// The images of a late tool result travel in a message. They keep their
// tool's caption, get no chat label, and stay for the following requests.
func TestLateToolImagesKeepTheirCaptionAndStay(t *testing.T) {
	frames := testFrames(t, 2)
	th := &Thinker{threadID: "main", session: NewSession(t.TempDir(), "main")}
	late := toolResponseParts(ToolResponse{Images: []ToolImage{{Data: frames[0]}}}, "video_frames")
	th.messages = []Message{
		{Role: "system", Content: "Help."},
		{Role: "user", Parts: append([]ContentPart{{Type: "text", Text: "[late-result] Tool video_frames completed."}, chatImagePart(frames[1])}, late...)},
	}
	request := th.prepareToolResultRequest(th.messages)
	text := requestText(request)
	if !strings.Contains(text, "[Image from video_frames]") || !strings.Contains(text, chatImageLabel(1, 1)) || strings.Contains(text, "of 2") {
		t.Fatalf("want the tool caption on the late image and a label on the one chat image: %q", text)
	}
	for _, part := range request[1].Parts {
		if part.ToolImage != nil {
			t.Fatal("the request carries Core's tool image marker")
		}
	}
	consumeOneShotAttachments(th.messages)
	if got := inlineChatImages(th.prepareToolResultRequest(th.messages)); len(got) != 2 {
		t.Fatalf("after the first request %d images remain, want both", len(got))
	}
	// The marker is saved with the message and loaded back.
	if err := th.session.AppendMessage(th.messages[1], 1, TokenUsage{}); err != nil {
		t.Fatal(err)
	}
	loaded, _ := th.session.LoadTail(10)
	marked := 0
	for _, part := range loaded[0].Parts {
		if isInlineChatImage(part) && part.ToolImage != nil && part.ToolImage.Tool == "video_frames" {
			marked++
		}
	}
	if marked != 1 {
		t.Fatalf("reload kept %d marked tool images, want 1", marked)
	}
	// The API payload never has the marker.
	for _, part := range convertAudioURLParts(th.messages[1].Parts) {
		if part.ToolImage != nil {
			t.Fatal("the provider payload carries Core's tool image marker")
		}
	}
}

// A late screen capture is replaced by the next image from the same tool,
// like one that arrived in time.
func TestLateLatestToolImageIsReplacedByANewerOne(t *testing.T) {
	frames := testFrames(t, 3)
	th := &Thinker{threadID: "main", session: NewSession(t.TempDir(), "main")}
	late := func(frame []byte) Message {
		parts := toolResponseParts(ToolResponse{Images: []ToolImage{{Data: frame}}}, "computer_screenshot")
		return Message{Role: "user", Parts: append([]ContentPart{{Type: "text", Text: "[late-result] Tool computer_screenshot completed."}}, parts...)}
	}
	th.messages = []Message{{Role: "system", Content: "Help."}, late(frames[0])}
	if got := inlineChatImages(th.prepareToolResultRequest(th.messages)); len(got) != 1 {
		t.Fatalf("the only late capture: %d images sent, want 1", len(got))
	}
	th.messages = append(th.messages, Message{Role: "assistant", Content: "ok"}, late(frames[1]))
	request := th.prepareToolResultRequest(th.messages)
	if got := inlineChatImages(request); len(got) != 1 || got[0] != th.messages[3].Parts[2].ImageURL.URL {
		t.Fatalf("two late captures: %d images sent, want only the newer", len(got))
	}
	if !strings.Contains(requestText(request[1:2]), "A newer image from computer_screenshot replaced this one") {
		t.Fatalf("the replaced capture left no line: %q", requestText(request[1:2]))
	}
	// A capture that arrives in time replaces the late one too.
	appendToolTurn(th, "shot-3", "computer_screenshot", "Captured.", []ToolImage{{Data: frames[2]}})
	if got := inlineChatImages(th.prepareToolResultRequest(th.messages)[:4]); len(got) != 0 {
		t.Fatalf("a newer capture arrived: %d late captures still sent", len(got))
	}
}

// Retired chat images stay retired after a restart.
func TestRetiredChatImagesStayRetiredAfterRestart(t *testing.T) {
	dir := t.TempDir()
	frames := testFrames(t, keptToolImagesHighCount+1)
	th := &Thinker{threadID: "main", session: NewSession(dir, "main")}
	th.messages = []Message{{Role: "system", Content: "Help."}}
	for i, frame := range frames {
		user := Message{Role: "user", EventIDs: []string{fmt.Sprintf("evt-%d", i)}, Parts: []ContentPart{{Type: "text", Text: "look"}, chatImagePart(frame)}}
		reply := Message{Role: "assistant", Content: "ok"}
		th.messages = append(th.messages, user, reply)
		for _, m := range []Message{user, reply} {
			if err := th.session.AppendMessage(m, i, TokenUsage{}); err != nil {
				t.Fatal(err)
			}
		}
	}
	before := th.prepareToolResultRequest(th.messages)
	if got := len(inlineChatImages(before)); got != keptToolImagesLowCount {
		t.Fatalf("before the restart %d images are sent, want %d", got, keptToolImagesLowCount)
	}
	// Enough old messages leave the history that the rest fits the budget.
	keep := 2 * (keptToolImagesLowCount + 3)

	restarted := &Thinker{threadID: "main", session: NewSession(dir, "main")}
	saved, _ := restarted.session.LoadTail(keep)
	restarted.messages = append([]Message{{Role: "system", Content: "Help."}}, saved...)
	restarted.keptToolImages.restore(restarted.session.RetiredChatImages())
	if got := len(inlineChatImages(restarted.messages)); got != keptToolImagesLowCount+3 {
		t.Fatalf("the reloaded history holds %d images, want %d", got, keptToolImagesLowCount+3)
	}
	epoch := restarted.promptCacheEpoch
	after := restarted.prepareToolResultRequest(restarted.messages)
	if got := len(inlineChatImages(after)); got != keptToolImagesLowCount || restarted.promptCacheEpoch != epoch {
		t.Fatalf("after the restart %d images are sent (cache epoch %d -> %d), want the same %d and no reset", got, epoch, restarted.promptCacheEpoch, keptToolImagesLowCount)
	}

	// A cleared conversation forgets them.
	if err := restarted.session.Reset(); err != nil {
		t.Fatal(err)
	}
	if got := restarted.session.RetiredChatImages(); len(got) != 0 {
		t.Fatalf("a reset session still lists %d retired images", len(got))
	}
}
