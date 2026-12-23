package core

import (
	"context"
	"errors"
	"testing"
)

func TestContextLengthErrorsPerProvider(t *testing.T) {
	for _, message := range []string{
		`Gemini API error 400: {"error":{"code":400,"message":"The input token count (1234567) exceeds the maximum number of tokens allowed (1048576).","status":"INVALID_ARGUMENT"}}`,
		`API error 400: {"error":{"message":"Invalid request: Your request exceeded model token limit : 262144","type":"invalid_request_error"}}`,
		`API error 400: {"error":{"message":"Input token length too long","type":"invalid_request_error"}}`,
		`API error 400: {"error":{"code":"1261","message":"Prompt too long"}}`,
		`API error 400: {"error":{"code":"1261","message":"Prompt 超长"}}`,
	} {
		if !isContextLengthError(errors.New(message)) {
			t.Errorf("not recognised: %s", message)
		}
	}
	for _, message := range []string{
		`API error 400: {"error":{"message":"max_tokens must be positive"}}`,
		`API error 429: {"error":{"message":"input token count per minute exceeded"}}`,
	} {
		if isContextLengthError(errors.New(message)) {
			t.Errorf("wrongly recognised: %s", message)
		}
	}
}

func TestAccountErrorsMarkTheProviderUnhealthy(t *testing.T) {
	for name, message := range map[string]string{
		"google key":       `Gemini API error 400: {"error":{"message":"API key not valid. Please pass a valid API key.","details":[{"reason":"API_KEY_INVALID"}]}}`,
		"anthropic credit": `Anthropic API error 400: {"error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API."}}`,
		"anthropic spend":  `Anthropic API error 429: {"error":{"type":"rate_limit_error","details":{"error_code":"enforced_spend_limit_reached"}}}`,
		"openai quota":     `OpenAI Responses API error 429: {"error":{"type":"insufficient_quota","code":"insufficient_quota"}}`,
		"openai balance":   `OpenAI Responses API error 429: {"error":{"code":"credit_balance_exhausted"}}`,
		"openai project":   `OpenAI Responses API error 429: {"error":{"code":"project_spend_limit_exceeded"}}`,
		"kimi balance":     `API error 429: {"error":{"type":"exceeded_current_quota_error"}}`,
		"glm balance":      `API error 429: {"error":{"code":"1113","message":"Insufficient balance or no resource package. Please recharge."}}`,
		"glm numeric code": `API error 429: {"error":{"code": 1113}}`,
	} {
		t.Run(name, func(t *testing.T) {
			err := errors.New(message)
			if isProviderOverloadError(err) || isProviderRequestRejection(err) || !permanentProviderError(err) {
				t.Fatal("treated as a busy provider or a bad request")
			}
			dead := &scriptedRetryProvider{name: "dead", failures: 100, failureErr: err}
			spare := &scriptedRetryProvider{name: "spare", response: ChatResponse{Text: "spare"}}
			thinker, _ := poolTestThinker(t, dead, spare)
			for range 2 {
				if resp, err := thinker.callLLMWithRetry(context.Background()); err != nil || resp.Text != "spare" {
					t.Fatalf("resp=%+v err=%v", resp, err)
				}
			}
			if dead.calls != 1 || len(thinker.pool.ProviderHealth()) != 1 {
				t.Fatalf("calls=%d health=%+v", dead.calls, thinker.pool.ProviderHealth())
			}
		})
	}
	for _, message := range []string{
		`API error 429: {"error":{"message":"Rate limit reached","code":"rate_limit_exceeded"}}`,
		`API error 429: {"error":{"code":"1302","message":"High concurrency, request id 1113"}}`,
	} {
		if reason, ok := providerCredentialFailure(errors.New(message)); ok {
			t.Errorf("rate limit read as %q: %s", reason, message)
		}
	}
}
