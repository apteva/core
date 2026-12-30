package core

import (
	"fmt"
	"net/url"
	"path"
	"slices"
	"strings"
)

// Resolve optional previews for the model actually serving this attempt.
// A fallback or later turn may use a different model. Never edit the inbox,
// archive, or the shared slice of messages for a retry.
func (t *Thinker) chatPreviewsForModel(messages []Message, provider, model string) []Message {
	var out []Message
	var include bool
	for i, msg := range messages {
		for j, part := range msg.Parts {
			if !part.OptionalImage {
				continue
			}
			if out == nil {
				include = t.acceptsChatImages(provider, model)
				out = append([]Message(nil), messages...)
			}
			parts := append([]ContentPart(nil), msg.Parts[:j]...)
			for _, p := range msg.Parts[j:] {
				if p.OptionalImage && !include {
					continue
				}
				p.OptionalImage = false
				parts = append(parts, p)
			}
			out[i].Parts = parts
			break
		}
	}
	if out == nil {
		return messages
	}
	return out
}

func (t *Thinker) acceptsChatImages(provider, model string) bool {
	if t.config != nil {
		if pc := t.config.GetProviderByName(provider); pc != nil {
			if inputs := pc.ModelCapabilities[model].InputModalities; len(inputs) > 0 {
				return slices.Contains(inputs, "image")
			}
		}
	}
	// Older connections may predate the model catalog. Keep unrecognized
	// models on the file-handle path rather than guessing from a transport.
	switch provider {
	case "openai-codex", "openai":
		return strings.HasPrefix(model, "gpt-4o") || strings.HasPrefix(model, "gpt-4.1") ||
			strings.HasPrefix(model, "gpt-5") || strings.HasPrefix(model, "gpt-6")
	case "anthropic", "claude-subscription":
		return strings.HasPrefix(model, "claude-3") || strings.HasPrefix(model, "claude-sonnet-") || strings.HasPrefix(model, "claude-opus-") || strings.HasPrefix(model, "claude-haiku-")
	case "google":
		return strings.HasPrefix(model, "gemini-")
	}
	return false
}

const transientAttachmentHistoryNotice = "[Transient attachments were supplied for immediate analysis; their content and access URLs are not retained in conversation history.]"

// parseAttachmentURLs is the compatibility adapter for tool arguments that
// carry whitespace-separated attachment URLs. Everything after this boundary
// operates on generic ContentParts rather than on the originating field, tool,
// application, host, or storage provider.
func parseAttachmentURLs(raw string) ([]ContentPart, error) {
	if strings.TrimSpace(raw) == "" {
		return nil, nil
	}
	fields := strings.Fields(raw)
	parts := make([]ContentPart, 0, len(fields))
	for i, candidate := range fields {
		parsed, err := url.Parse(candidate)
		if err != nil || parsed.Scheme == "" {
			return nil, fmt.Errorf("attachment %d is not an absolute URL", i+1)
		}
		if encodedQuerySeparators(parsed) {
			return nil, fmt.Errorf("attachment %d URL appears to contain percent-encoded query separators; copy the opaque URL exactly from its source and retry", i+1)
		}

		ext := strings.ToLower(strings.TrimPrefix(path.Ext(parsed.Path), "."))
		switch ext {
		case "mp3", "wav", "aac", "ogg", "flac", "aiff", "m4a":
			parts = append(parts, ContentPart{Type: "audio_url", AudioURL: &AudioURL{URL: candidate}})
		default:
			parts = append(parts, ContentPart{Type: "image_url", ImageURL: &ImageURL{URL: candidate}})
		}
	}
	return parts, nil
}

// encodedQuerySeparators catches the failure mode where an opaque URL was
// copied through a model and every top-level '&' became '%26'. We deliberately
// reject rather than rewrite: decoding a legitimate escaped ampersand inside a
// query value would silently change the resource or invalidate its signature.
func encodedQuerySeparators(parsed *url.URL) bool {
	if parsed == nil || parsed.RawQuery == "" || strings.Contains(parsed.RawQuery, "&") ||
		!strings.Contains(strings.ToLower(parsed.RawQuery), "%26") {
		return false
	}
	decoded, err := url.QueryUnescape(parsed.RawQuery)
	if err != nil {
		return false
	}
	segments := strings.Split(decoded, "&")
	if len(segments) < 3 {
		return false
	}
	for _, segment := range segments[1:] {
		key, _, ok := strings.Cut(segment, "=")
		if !ok || strings.TrimSpace(key) == "" {
			return false
		}
	}
	return true
}

// Chat images that arrive inline (the bytes are in the message, as a data
// URL) stay in the conversation after the first request, like the images a
// tool returns: the model often spends that first request loading a tool and
// still needs the picture afterwards. Linked images and audio stay one-shot:
// Core never downloads a link, and a signed link stops working.
//
// In the session file an inline image is a reference to the thread archive
// (see archivedChatImageScheme) so the history carries no image bytes.
const archivedChatImageScheme = "apteva-archive:sha256:"

func isInlineChatImage(part ContentPart) bool {
	if part.Type != "image_url" || part.ImageURL == nil {
		return false
	}
	u := part.ImageURL.URL
	if !strings.HasPrefix(u, "data:image/") {
		return false
	}
	comma := strings.IndexByte(u, ',')
	return comma > 0 && strings.Contains(u[:comma], ";base64")
}

func isArchivedChatImage(part ContentPart) bool {
	return part.Type == "image_url" && part.ImageURL != nil && strings.HasPrefix(part.ImageURL.URL, archivedChatImageScheme)
}

func isKeptChatImage(part ContentPart) bool {
	return isInlineChatImage(part) || isArchivedChatImage(part)
}

// isTransientAttachment reports whether a part is removed once a request has
// carried it. With keepInline, inline chat images are not.
func isTransientAttachment(part ContentPart, keepInline bool) bool {
	if part.Type == "text" || part.Type == "file_ref" {
		return false
	}
	return !keepInline || !isKeptChatImage(part)
}

// transientAttachmentCount counts every attachment, kept chat images included.
func transientAttachmentCount(messages []Message) int {
	count := 0
	for _, msg := range messages {
		for _, part := range msg.Parts {
			if isTransientAttachment(part, false) {
				count++
			}
		}
	}
	return count
}

// projectTransientAttachmentsFromMessage removes every attachment and leaves
// the history notice in their place.
func projectTransientAttachmentsFromMessage(msg Message) (Message, int) {
	return stripAttachmentsFromMessage(msg, false)
}

// stripAttachmentsFromMessage removes the message's one-shot attachments.
// With keepInline, inline chat images stay where they are.
func stripAttachmentsFromMessage(msg Message, keepInline bool) (Message, int) {
	count := 0
	var textParts []string
	var keptParts []ContentPart
	for _, part := range msg.Parts {
		if part.Type == "text" {
			if strings.TrimSpace(part.Text) != "" {
				textParts = append(textParts, part.Text)
			}
			continue
		}
		if !isTransientAttachment(part, keepInline) {
			keptParts = append(keptParts, part)
			continue
		}
		count++
	}
	if count == 0 {
		return msg, 0
	}

	projected := msg
	projected.Parts = nil
	if strings.TrimSpace(projected.Content) == "" && len(textParts) > 0 {
		projected.Content = strings.Join(textParts, "\n")
	}
	if !strings.Contains(projected.Content, transientAttachmentHistoryNotice) {
		if strings.TrimSpace(projected.Content) != "" {
			projected.Content = strings.TrimRight(projected.Content, "\n") + "\n\n"
		}
		projected.Content += transientAttachmentHistoryNotice
	}
	if len(keptParts) > 0 {
		projected.Parts = append([]ContentPart{{Type: "text", Text: projected.Content}}, keptParts...)
	}
	return projected, count
}

func projectTransientAttachmentsFromMessages(messages []Message) ([]Message, int) {
	if transientAttachmentCount(messages) == 0 {
		return messages, 0
	}
	projected := cloneMessages(messages)
	total := 0
	for i := range projected {
		var count int
		projected[i], count = projectTransientAttachmentsFromMessage(projected[i])
		total += count
	}
	return projected, total
}

// consumeTransientAttachments removes every attachment from the stored
// messages, kept chat images included.
func consumeTransientAttachments(messages []Message) int {
	return consumeAttachments(messages, false)
}

// consumeOneShotAttachments removes the attachments a completed request has
// used up. Inline chat images stay for the following requests.
func consumeOneShotAttachments(messages []Message) int {
	return consumeAttachments(messages, true)
}

func consumeAttachments(messages []Message, keepInline bool) int {
	total := 0
	for i := range messages {
		var count int
		messages[i], count = stripAttachmentsFromMessage(messages[i], keepInline)
		total += count
	}
	return total
}

func projectTransientAttachmentsFromEntry(entry SessionEntry, keepInline bool) (SessionEntry, int) {
	projected, count := stripAttachmentsFromMessage(Message{
		Content: entry.Content,
		Parts:   entry.Parts,
	}, keepInline)
	if count == 0 {
		return entry, 0
	}
	entry.Content = projected.Content
	entry.Parts = projected.Parts
	return entry, count
}

func projectTransientAttachmentsFromEntries(entries []SessionEntry, keepInline bool) ([]SessionEntry, int) {
	projected := make([]SessionEntry, len(entries))
	total := 0
	for i, entry := range entries {
		var count int
		projected[i], count = projectTransientAttachmentsFromEntry(entry, keepInline)
		total += count
	}
	return projected, total
}

func isProviderAttachmentInputError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "unable to download the file") ||
		strings.Contains(msg, "error while downloading file") ||
		strings.Contains(msg, "failed to download image") ||
		strings.Contains(msg, "invalid image url") ||
		strings.Contains(msg, "invalid_image_url")
}

// isProviderRequestRejection reports that the provider refused the request
// as sent: a client error that is not about credentials, limits or a missing
// model.
func isProviderRequestRejection(err error) bool {
	if err == nil {
		return false
	}
	if _, ok := providerCredentialFailure(err); ok {
		return false
	}
	msg := strings.ToLower(err.Error())
	for _, code := range []string{"api error 400:", "api error 413:", "api error 415:", "api error 422:"} {
		if strings.Contains(msg, code) {
			return true
		}
	}
	return false
}

const rejectedToolImagesNote = "the model could not take them"

// projectImagesFromMessages returns the request without any image: chat
// attachments become the usual notice, and tool results say their images
// were left out. It also returns how many images and attachments it removed.
func projectImagesFromMessages(messages []Message) ([]Message, int) {
	projected, count := projectTransientAttachmentsFromMessages(cloneMessages(messages))
	return projected, count + dropToolResultImages(projected)
}

// dropToolResultImages removes every image from the tool results in place.
func dropToolResultImages(messages []Message) int {
	names := toolNamesByCallID(messages)
	count := 0
	for i := range messages {
		for j := range messages[i].ToolResults {
			result := &messages[i].ToolResults[j]
			if len(result.Images) == 0 {
				continue
			}
			source := toolResultName(*result, names)
			if source == "" {
				source = "this tool"
			}
			result.Content = appendToolResultNote(result.Content, fmt.Sprintf("[%d image(s) returned by %s were removed: %s.]", len(result.Images), source, rejectedToolImagesNote))
			count += len(result.Images)
			result.Images = nil
		}
	}
	return count
}

// dropRejectedImages removes the images from the stored conversation after a
// request only went through without them, so the next request is not refused
// the same way.
func (t *Thinker) dropRejectedImages(provider string) {
	count := consumeTransientAttachments(t.messages) + dropToolResultImages(t.messages)
	t.emitAttachmentLifecycle("attachment.quarantined", count, provider, "provider_rejected_images")
	logMsg("ATTACHMENT", fmt.Sprintf("[%s] removed %d images from the conversation: %s only accepted the request without them", t.threadID, count, provider))
}

func (t *Thinker) emitAttachmentLifecycle(eventType string, count int, provider, reason string) {
	if t == nil || t.telemetry == nil || count == 0 {
		return
	}
	t.telemetry.Emit(eventType, t.threadID, map[string]any{
		"count":     count,
		"provider":  provider,
		"reason":    reason,
		"iteration": t.iteration,
	})
}
