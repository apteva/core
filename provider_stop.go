package core

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
)

// outputTruncatedError reports a response the provider cut off at its output
// token limit. Partial holds the text and usage received so far. It never
// holds tool calls: the last one may be incomplete, and a vendor stop reason
// of "ran out of tokens" is not a request to run anything.
type outputTruncatedError struct {
	Provider string
	Reason   string // the provider's own stop reason
	Partial  ChatResponse
	Tools    []string // calls that were being written and were not run
	// RaisedLimit is a higher output limit the adapter can use for another
	// attempt, or 0 when the request already used the most it can.
	RaisedLimit int
}

func (e *outputTruncatedError) Error() string {
	msg := fmt.Sprintf("%s response was cut off at the output token limit (%s)", e.Provider, e.Reason)
	if len(e.Tools) > 0 {
		msg += "; tool calls not run: " + strings.Join(e.Tools, ", ")
	}
	return msg
}

// responseBlockedError reports a response the provider refused or filtered.
// Asking the same provider again gives the same answer, so it is not retried
// there; another provider in the pool may still answer.
type responseBlockedError struct {
	Provider string
	Reason   string
	Detail   string
}

func (e *responseBlockedError) Error() string {
	msg := fmt.Sprintf("%s declined to answer (%s)", e.Provider, e.Reason)
	if e.Detail != "" {
		msg += ": " + e.Detail
	}
	return msg
}

type outputLimitContextKey struct{}

func withOutputLimit(ctx context.Context, tokens int) context.Context {
	return context.WithValue(ctx, outputLimitContextKey{}, tokens)
}

// outputLimitFromContext returns the raised limit of a repeated request, or
// the adapter's own limit.
func outputLimitFromContext(ctx context.Context, limit int) int {
	if raised, ok := ctx.Value(outputLimitContextKey{}).(int); ok && raised > limit {
		return raised
	}
	return limit
}

// raisedOutputLimit returns how far the output limit can go for this request:
// up to the ceiling, as long as prompt and output still fit the window. It
// returns 0 when that is no more than the limit already used.
func raisedOutputLimit(model string, used, ceiling, promptTokens int) int {
	limit := ceiling
	if window := ModelEffectiveContextWindow(model); window > 0 {
		limit = min(limit, window-promptTokens-window/20)
	}
	if limit <= used {
		return 0
	}
	return limit
}

const (
	// maxOutputContinuations bounds how often one answer is continued after
	// the output limit cut it off.
	maxOutputContinuations = 3
	truncatedTextNote      = "[Your previous response was cut off at the output token limit. Continue exactly where it stopped, without repeating it.]"
	truncatedToolsNote     = "[Your previous response was cut off at the output token limit while you were writing tool calls (%s). None of them ran. Make the calls again, with shorter arguments or fewer calls in one response.]"
)

// providerNoOutputTimeout ends a request whose connection stays open, for
// example on keepalives, without the model producing anything. Models can
// reason silently for many minutes, so it is long.
const providerNoOutputTimeout = 30 * time.Minute

// llmCallBudget caps one turn's inference over all attempts, fallbacks and
// continuations. Each request has its own limits based on activity (response
// headers, stream idle time, no output), so this only ends a turn that keeps
// failing slowly. Override with APTEVA_LLM_CALL_BUDGET=<seconds>.
func llmCallBudget() time.Duration {
	return time.Duration(envPositiveInt("APTEVA_LLM_CALL_BUDGET", 3600)) * time.Second
}

// llmBudgetError reports that the cap on one turn's inference ran out, along
// with the provider failure that was being retried.
type llmBudgetError struct {
	Budget time.Duration
	Last   error
}

func (e *llmBudgetError) Error() string {
	msg := fmt.Sprintf("no answer within %s over all attempts", e.Budget)
	if e.Last != nil {
		msg += "; last error: " + e.Last.Error()
	}
	return msg
}

func (e *llmBudgetError) Unwrap() []error {
	if e.Last == nil {
		return []error{context.DeadlineExceeded}
	}
	return []error{context.DeadlineExceeded, e.Last}
}

var errProviderNoOutput = errors.New("provider kept the connection open without producing output")

// chatWithOutputWatch makes one provider request and ends it when no output
// of any kind arrives for noOutput.
func chatWithOutputWatch(ctx context.Context, provider LLMProvider, messages []Message, model string, tools []NativeTool, onChunk, onThinking func(string), onToolChunk func(string, string, string), noOutput time.Duration) (ChatResponse, error) {
	if managesInferenceLifecycle(provider) {
		return provider.Chat(ctx, messages, model, tools, onChunk, onThinking, onToolChunk)
	}
	watched, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	timer := time.AfterFunc(noOutput, func() { cancel(errProviderNoOutput) })
	defer timer.Stop()
	resp, err := provider.Chat(watched, messages, model, tools,
		func(chunk string) {
			timer.Reset(noOutput)
			if onChunk != nil {
				onChunk(chunk)
			}
		},
		func(chunk string) {
			timer.Reset(noOutput)
			if onThinking != nil {
				onThinking(chunk)
			}
		},
		func(name, id, chunk string) {
			timer.Reset(noOutput)
			if onToolChunk != nil {
				onToolChunk(name, id, chunk)
			}
		})
	if err != nil && ctx.Err() == nil && errors.Is(context.Cause(watched), errProviderNoOutput) {
		return resp, fmt.Errorf("%w for %s (model=%s)", errProviderNoOutput, noOutput, model)
	}
	return resp, err
}

// chatUntilComplete asks the provider and, when the output limit cuts the
// answer off, has the model finish it. Text is continued where it stopped. A
// cut tool call is never run; the model is told and makes it again. An answer
// that is still unfinished after maxOutputContinuations comes back marked
// Truncated, or as an error when it was about to call tools or said nothing.
func chatUntilComplete(ctx context.Context, provider LLMProvider, messages []Message, model string, tools []NativeTool, onChunk, onThinking func(string), onToolChunk func(string, string, string)) (ChatResponse, error) {
	var done ChatResponse
	request := messages
	for n := 0; ; n++ {
		resp, err := chatWithOutputWatch(ctx, provider, request, model, tools, onChunk, onThinking, onToolChunk, providerNoOutputTimeout)
		var cut *outputTruncatedError
		if !errors.As(err, &cut) {
			if err != nil || n == 0 {
				return resp, err
			}
			return joinChatResponses(done, resp), nil
		}
		done = joinChatResponses(done, cut.Partial)
		logMsg("PROVIDER", fmt.Sprintf("model=%s %v; continuation %d of %d", model, cut, n+1, maxOutputContinuations))
		silent := cut.Partial.Text == "" && len(cut.Tools) == 0
		if n >= maxOutputContinuations || silent && cut.RaisedLimit == 0 {
			if silent || len(cut.Tools) > 0 {
				failed := done
				failed.Text, failed.Reasoning = "", ""
				return failed, err
			}
			done.Truncated = cut.Reason
			return done, nil
		}
		if cut.RaisedLimit > 0 {
			ctx = withOutputLimit(ctx, cut.RaisedLimit)
		}
		request = messages[:len(messages):len(messages)]
		if done.Text != "" {
			request = append(request, Message{Role: "assistant", Content: done.Text})
		}
		switch {
		case len(cut.Tools) > 0:
			request = append(request, Message{Role: "user", Content: fmt.Sprintf(truncatedToolsNote, strings.Join(cut.Tools, ", "))})
		case done.Text != "":
			request = append(request, Message{Role: "user", Content: truncatedTextNote})
		}
	}
}

// joinChatResponses appends the next part of an answer to the parts before
// it. Usage adds up, since each part was a billed request, while
// ContextTokens keeps the prompt size of the last one. Provider state
// describes a single response, so it is dropped once text was joined.
func joinChatResponses(before, next ChatResponse) ChatResponse {
	out := next
	out.Text = before.Text + next.Text
	out.Reasoning = before.Reasoning + next.Reasoning
	out.ServerResults = append(before.ServerResults[:len(before.ServerResults):len(before.ServerResults)], next.ServerResults...)
	out.GeneratedFiles = append(before.GeneratedFiles[:len(before.GeneratedFiles):len(before.GeneratedFiles)], next.GeneratedFiles...)
	if before.Text != "" {
		out.ProviderState = nil
	}
	out.Usage = joinTokenUsage(before.Usage, next.Usage)
	return out
}

func joinTokenUsage(before, next TokenUsage) TokenUsage {
	if before == (TokenUsage{}) {
		return next
	}
	return TokenUsage{
		PromptTokens:     before.PromptTokens + next.PromptTokens,
		CachedTokens:     before.CachedTokens + next.CachedTokens,
		CacheWriteTokens: before.CacheWriteTokens + next.CacheWriteTokens,
		CompletionTokens: before.CompletionTokens + next.CompletionTokens,
		AudioTokens:      before.AudioTokens + next.AudioTokens,
		ContextTokens:    next.contextTokens(),
	}
}

// contextTokens is the prompt size the model last saw. It differs from
// PromptTokens only when one answer took several requests.
func (u TokenUsage) contextTokens() int {
	if u.ContextTokens > 0 {
		return u.ContextTokens
	}
	return u.PromptTokens
}
