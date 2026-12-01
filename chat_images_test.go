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
