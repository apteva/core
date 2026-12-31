package core

import (
	"context"
	"testing"
)

func TestGenerationStopIsScopedToCurrentInference(t *testing.T) {
	th := &Thinker{}
	th.addEventExecutions([]string{"one"})
	ctx, finish := th.runtimeRequest(t.Context())
	if th.stopGeneration("other") || ctx.Err() != nil {
		t.Fatal("unrelated request stopped")
	}
	if !th.stopGeneration("one") || context.Cause(ctx) != errGenerationStopped || th.stopGeneration("one") {
		t.Fatal("expected exactly one stop")
	}
	finish()
	th.addEventExecutions([]string{"two"})
	ctx, finish = th.runtimeRequest(t.Context())
	if th.stopGeneration("one") || th.stopGeneration("two") || ctx.Err() != nil {
		t.Fatal("stopped a mixed turn")
	}
	finish()
	th.clearEventExecutions([]string{"one"})
	ctx, finish = th.runtimeRequest(t.Context())
	if th.stopGeneration("one") || ctx.Err() != nil {
		t.Fatal("late stop cancelled follow-up")
	}
	finish()
	if th.stopGeneration("two") {
		t.Fatal("cancelled after dispatch")
	}
}
