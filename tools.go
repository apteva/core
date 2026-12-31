package core

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"strings"
	"time"
)

type toolCall struct {
	canonical         []byte
	turn              *projectTurn
	work              *ThreadWork     // immutable assignment revision at inference/queue admission
	context           context.Context // optional call-owned cancellation, used by realtime
	trace             *toolTrace
	prerequisites     map[string]RequiredFirstAction
	prerequisiteNames map[string]string
	definition        *ToolDef
	resolutionError   string
	manifestHash      string
	generation        uint64
	admitted          bool
	executionIDs      []string
	Name              string
	Args              map[string]string
	Raw               string // original matched text (or synthetic for native calls)
	NativeID          string // provider-assigned ID for native tool calls (empty for text-parsed)
}

// [[tool_name key="val" key2="val2"]] — values can span multiple lines, escaped quotes allowed
var toolCallRe = regexp.MustCompile(`(?s)\[\[([\w-]+)((?:\s+\w+="(?:[^"\\]|\\.)*")*)\]\]`)
var argRe = regexp.MustCompile(`(?s)(\w+)="((?:[^"\\]|\\.)*)"`)

// stripToolCalls removes [[...]] tool call syntax from text for display
func stripToolCalls(text string) string {
	cleaned := toolCallRe.ReplaceAllString(text, "")
	return collapseWhitespace(cleaned)
}

func parseToolCalls(text string) []toolCall {
	matches := toolCallRe.FindAllStringSubmatch(text, -1)
	var calls []toolCall
	for _, m := range matches {
		name := m[1]
		args := make(map[string]string)
		for _, a := range argRe.FindAllStringSubmatch(m[2], -1) {
			// Unescape \" in values
			val := strings.ReplaceAll(a[2], `\"`, `"`)
			args[a[1]] = val
		}
		calls = append(calls, toolCall{Name: name, Args: args, Raw: m[0]})
	}
	return calls
}

// toolArgsSummary builds a short string representation of tool args.
func toolArgsSummary(call toolCall) string {
	argsSummary := ""
	for k, v := range call.Args {
		if len(argsSummary) > 0 {
			argsSummary += ", "
		}
		val := v
		if len(val) > 50 {
			val = val[:50] + "..."
		}
		argsSummary += k + "=" + val
	}
	return argsSummary
}

func executeTool(t *Thinker, call toolCall) {
	t.queueToolTrace(&call)
	launched := false
	defer func() {
		if !launched {
			call.turn.release()
			call.trace.finish("cancelled")
		}
	}()
	if call.context != nil && call.context.Err() != nil {
		t.pendingTools.Delete(call.NativeID)
		return
	}
	executionIDs := call.executionIDs
	if executionIDs == nil {
		executionIDs = t.currentEventExecutions()
	}
	call.executionIDs = executionIDs
	if call.definition == nil && call.resolutionError == "" {
		t.resolveToolCall(&call)
	}
	callData := t.prepareToolCallData(&call, executionIDs)
	generation := call.generation
	if !call.admitted {
		generation = t.toolGeneration.Load()
		call.executionIDs = executionIDs
	}
	if generation != t.toolGeneration.Load() {
		return
	}
	if !t.acquireToolSlotForContext(call.context) {
		t.pendingTools.Delete(call.NativeID)
		return
	}
	if generation != t.toolGeneration.Load() || call.context != nil && call.context.Err() != nil {
		t.releaseToolSlot()
		if call.context != nil && call.context.Err() != nil {
			t.pendingTools.Delete(call.NativeID)
		}
		return
	}
	t.asyncToolsActive.Add(1)

	// Telemetry: tool.call
	if t.telemetry != nil {
		t.telemetry.Emit("tool.call", t.threadID, call.trace.data(callData))
	}

	// Track pending async tool call. Value carries the tool name so the
	// iter-boundary placeholder injector can label its synthetic
	// tool_result and the stale-placeholder sweeper can emit a useful
	// timeout message if the goroutine never returns.
	if call.NativeID != "" {
		t.pendingTools.Store(call.NativeID, call.Name)
	}

	launched = true
	turn := call.turn
	go func() {
		defer turn.release()
		defer call.trace.finish("cancelled")
		defer t.releaseToolSlot()
		defer func() {
			t.asyncToolsActive.Add(-1)
			select {
			case t.toolCompleted <- struct{}{}:
			default:
			}
		}()
		ctx, cancel := context.WithTimeout(t.toolContext(), toolCallTimeout(call))
		if call.context != nil {
			// Retain owner shutdown/reset semantics while adding cancellation
			// of this individual provider call, including queued-call races.
			stopCallCancellation := context.AfterFunc(call.context, cancel)
			defer stopCallCancellation()
			if call.context.Err() != nil {
				cancel()
			}
		}
		ctx = withBlobCallerThread(ctx, t.threadID)
		t.toolLifecycleMu.Lock()
		if generation != t.toolGeneration.Load() || ctx.Err() != nil {
			t.toolLifecycleMu.Unlock()
			cancel()
			if call.context != nil && call.context.Err() != nil {
				t.pendingTools.Delete(call.NativeID)
			}
			return
		}
		t.toolCancels.Store(call.NativeID, context.CancelFunc(cancel))
		t.toolLifecycleMu.Unlock()
		defer func() { cancel(); t.toolCancels.Delete(call.NativeID) }()
		logMsg("TOOL", fmt.Sprintf("dispatch %s", call.Name))
		start := time.Now()
		defer func() {
			if call.NativeID != "" {
				t.pendingTools.Delete(call.NativeID)
			}
		}()
		defer func() {
			if r := recover(); r != nil {
				call.trace.finish("failed")
				logMsg("TOOL", fmt.Sprintf("PANIC %s: %v", call.Name, r))
				t.publishToolFailure(call, generation, executionIDs, fmt.Sprintf("panic: %v", r))
				if t.telemetry != nil {
					result := fmt.Sprintf("panic: %v", r)
					data := newToolResultData(
						call.NativeID, call.Name, time.Since(start).Milliseconds(), false,
						result, result, 0,
					)
					data.ExecutionIDs = executionIDs
					t.telemetry.Emit("tool.result", t.threadID, call.trace.data(data))
				}
			}
		}()
		releaseBudget, budgetErr := t.acquireExecutionBudget(ctx)
		if budgetErr != nil {
			if ctx.Err() == context.DeadlineExceeded {
				call.trace.finish("timeout")
			}
			t.publishToolFailure(call, generation, executionIDs, budgetErr.Error())
			return
		}
		defer releaseBudget()
		call.trace.start()
		wakePolicy := WakeOnResultAlways
		if t.registry != nil {
			if def := t.registry.Get(call.Name); def != nil && def.WakeOnResult != "" {
				wakePolicy = def.WakeOnResult
			}
		}
		var resp ToolResponse
		def := call.definition
		trackUsage := def != nil && def.MCP && os.Getenv("APTEVA_DISCOVERY_USAGE") == "1"
		var revision uint64
		if trackUsage {
			revision = t.toolIndex.Revision()
		}
		if call.work != nil && !t.work.current(*call.work) {
			resp = ToolResponse{Text: "Skipped: assignment changed before this operation started. Reassess the latest input.", IsError: true}
		} else if call.resolutionError != "" {
			resp = ToolResponse{Text: call.resolutionError, IsError: true}
		} else if def == nil || (def.Handler == nil && def.HandlerContext == nil) {
			resp = ToolResponse{Text: fmt.Sprintf("unknown tool %q", call.Name), IsError: true}
		} else {
			var blocked error
			if def.MCP {
				if t.session.uncertain(call.Name, call.Args) {
					blocked = fmt.Errorf("%s Automatic repeat blocked. Ask the operator to reconcile the original operation.", interruptedToolResult)
				} else {
					blocked = t.checkRequiredAction(call)
				}
				if blocked == nil {
					blocked = t.checkMCPProgress(call)
				}
			}
			if blocked != nil {
				resp = ToolResponse{Text: blocked.Error(), IsError: true}
				if t.telemetry != nil {
					t.telemetry.Emit("tool.blocked", t.threadID, call.trace.data(map[string]any{"id": call.NativeID, "name": call.Name, "manifest_hash": call.manifestHash, "reason": blocked.Error()}))
				}
			} else {
				dispatchArgs := toolDispatchArgs(t, call)
				if def.MCP {
					activity := operatorActivity{Span: call.trace.id}
					if callData.ReasonSource == "model" {
						activity.Reason = boundToolActivityLabel(strings.Join(strings.Fields(callData.Reason), " "))
					}
					ctx = context.WithValue(ctx, operatorActivityKey{}, activity)
				}
				if def.MCP && len(call.canonical) > 0 {
					ctx = context.WithValue(ctx, canonicalInput{}, call.canonical)
				}
				if t.telemetry != nil && def.MCP {
					typedArgs := mcpArguments(ctx, dispatchArgs, def.InputSchema)
					t.telemetry.Emit("tool.arguments", t.threadID, call.trace.data(newToolArgumentsData(call.NativeID, call.Name, "mcp_typed", typedArgs)))
					t.telemetry.Emit("tool.dispatch", t.threadID, call.trace.data(map[string]any{"id": call.NativeID, "manifest_hash": call.manifestHash, "resolved": toolIdentity(def), "arguments": newToolArgumentsData(call.NativeID, call.Name, "dispatched", typedArgs)}))
				}
				var receipt string
				if def.lookupReceipt != nil && call.NativeID != "" {
					receipt = toolReceiptID(t.threadID, call.NativeID, call.Name, call.Args)
					ctx = context.WithValue(ctx, receiptKey{}, receipt)
				}
				resp = t.registry.dispatchDefinition(withMemoryCaller(ctx, t.threadID), def, dispatchArgs)
				if receipt != "" && resp.IsError && strings.Contains(resp.Text, interruptedToolResult) {
					probe, cancel := context.WithTimeout(t.toolContext(), 2*time.Second)
					if def.lookupReceipt(probe, t.threadID, receipt) {
						resp = ToolResponse{Text: confirmedToolResult}
					}
					cancel()
				}
				if def.MCP && resp.IsError && strings.Contains(resp.Text, interruptedToolResult) {
					if err := t.session.flagUncertain(call.Name, call.Args, call.NativeID); err != nil {
						logMsg("TOOL", "could not persist operation hold")
						resp.Text += " Failed to save the operation hold."
					}
				}
				if def.MCP && generation == t.toolGeneration.Load() {
					t.recordMCPProgress(call, resp)
					if !resp.IsError {
						if err := t.satisfyRequiredAction(call); err != nil {
							resp = ToolResponse{Text: "failed to persist prerequisite success: " + err.Error(), IsError: true}
						}
					}
				}
			}
		}
		outcome := "success"
		if resp.IsError || inlineToolResultIsError(resp.Text) {
			outcome = "failed"
		}
		if ctx.Err() == context.DeadlineExceeded {
			outcome = "timeout"
		} else if ctx.Err() != nil || generation != t.toolGeneration.Load() {
			outcome = "cancelled"
		}
		if trackUsage && outcome == "success" && t.registry != nil && t.registry.Get(def.Name) == def && t.toolIndex.Revision() == revision {
			t.discoveryUsage.success(revision, def.Name)
		}
		call.trace.finish(outcome)
		if generation != t.toolGeneration.Load() || t.toolContext().Err() != nil {
			return
		}
		logMsg("TOOL", fmt.Sprintf("result %s (%dms): bytes=%d error=%v", call.Name, time.Since(start).Milliseconds(), len(resp.Text), resp.IsError))

		// Inject result as a proper ToolResult event (text + optional image).
		// MCP tools may opt into success-only silent delivery via
		// _meta["io.apteva/wakeOnResult"]="on_error"; those results are
		// still queued for history pairing, but do not wake the model.
		resultText := resp.Text
		toolResult := ToolResult{
			CallID:   call.NativeID,
			ToolName: call.Name,
			Content:  resultText,
			Images:   labelToolImages(resp.Images, call.Name),
			IsError:  resp.IsError,
		}

		if outcome == "success" {
			toolResult.DirectReceipt = t.directToolReceipt(call, resp)
		}

		if !t.executionGate(ExecutionPhaseToolAfter, ExecutionGate{
			Tool:    call.Name,
			CallID:  call.NativeID,
			Summary: "Tool result ready",
			Result:  resultText,
		}) {
			return
		}
		t.toolLifecycleMu.Lock()
		defer t.toolLifecycleMu.Unlock()
		if generation != t.toolGeneration.Load() {
			return
		}
		_, hasPlaceholder := t.placeholdersSent.LoadAndDelete(call.NativeID)
		toolResult.Silent = wakePolicy == WakeOnResultOnError && !resp.IsError && !t.realtimeMode
		// Pair the call on disk before publishing completion. A silent result
		// may wait indefinitely for the next input. A placeholder already
		// owns its call ID and late responses remain ordinary notices.
		if !hasPlaceholder && call.NativeID != "" && t.session != nil && !t.realtimeMode {
			msg, err := t.session.ArchiveToolResults(Message{Role: "user", ToolResults: []ToolResult{toolResult}})
			if err == nil {
				err = t.session.AppendMessage(msg, t.status().Iteration, TokenUsage{})
			}
			if err != nil {
				t.recordPersistenceFailure(err)
				return
			}
			toolResult = msg.ToolResults[0]
			toolResult.journaled = true
		}
		t.pendingTools.Delete(call.NativeID)
		// Telemetry: tool.result
		if t.telemetry != nil {
			success := !resp.IsError && !strings.HasPrefix(resp.Text, "error") && !strings.HasPrefix(resp.Text, "unknown")
			data := newToolResultData(
				call.NativeID, call.Name, time.Since(start).Milliseconds(), success,
				resp.Text, resp.Text, toolImagesBytes(resp.Images),
			)
			data.ExecutionIDs = executionIDs
			t.telemetry.Emit("tool.result", t.threadID, call.trace.data(data))
		}

		// Emit visual chunk for TUI
		resultPreviewForTUI := resp.Text
		if len(resultPreviewForTUI) > 120 {
			resultPreviewForTUI = resultPreviewForTUI[:120] + "..."
		}
		t.bus.Publish(Event{Type: EventChunk, From: t.threadID, Text: "\n← " + call.Name + ": " + resultPreviewForTUI + "\n", Iteration: t.status().Iteration})

		// Late-result routing. If the iter-boundary barrier already
		// injected a placeholder tool_result for this call id (because
		// this goroutine didn't finish in time), we CANNOT publish a
		// second ToolResult for the same id — the tool_use is already
		// paired with the placeholder, and adding a second result
		// recreates the exact duplicate-pair state that confuses the
		// model. Instead, publish the real result as a text event
		// prefixed [late-result] so it lands as a plain user message in
		// the next drain. The model gets the real answer with a clear
		// "this is the delayed result" label.
		if hasPlaceholder {
			lateText := fmt.Sprintf("[late-result] Tool %s (call id=%s) completed: %s", call.Name, call.NativeID, resultText)
			t.bus.Publish(Event{
				Type: EventInbox, To: t.threadID,
				Text: lateText, Notice: true, ExecutionIDs: executionIDs, Parts: toolResponseParts(resp, call.Name), ToolGeneration: &generation,
			})
			return
		}

		if toolResult.Silent {
			t.queueSilentToolResult(toolResult)
			return
		}

		t.bus.Publish(Event{
			Type: EventInbox, To: t.threadID,
			Text:           fmt.Sprintf("[tool:%s] %s", call.Name, resultText),
			ToolResult:     &toolResult,
			ToolGeneration: &generation,
			Parts:          resp.Parts,
			ExecutionIDs:   executionIDs,
		})
	}()
}

func toolDispatchArgs(t *Thinker, call toolCall) map[string]string {
	// Core's completion hint never reaches app/tool arguments.
	if _, ok := call.Args[completeAssignmentArg]; ok && t != nil && t.directResultPolicy(call.Name) != nil {
		args := make(map[string]string, len(call.Args))
		for k, v := range call.Args {
			if k != completeAssignmentArg {
				args[k] = v
			}
		}
		call.Args = args
	}
	if t == nil || t.registry == nil {
		return call.Args
	}
	def := t.registry.Get(call.Name)
	if def == nil || !def.MCP || (!def.MCPApp && def.MCPServer != "channels") {
		return call.Args
	}
	// Apteva app MCPs receive the current opaque thread id through the trusted
	// gateway. It is injected after telemetry and absent from the model-visible
	// schema, so the model cannot forge its caller identity.
	out := make(map[string]string, len(call.Args)+2)
	for key, value := range call.Args {
		out[key] = value
	}
	out["_apteva_caller_thread"] = t.threadID
	// The provider-native call id survives transport retries and is absent from
	// the model-visible schema. The app gateway promotes it to the trusted
	// X-Apteva-Tool-Call-ID header for sidecar idempotency ledgers.
	if strings.TrimSpace(call.NativeID) != "" {
		out["_apteva_tool_call_id"] = call.NativeID
	}
	// Compatibility for the built-in Channels MCP while it still routes the
	// legacy hidden argument directly instead of the generic caller header.
	if def.MCPServer == "channels" {
		out["_apteva_caller_context"] = t.threadID
	}
	return out
}

func collapseWhitespace(s string) string {
	lines := strings.Split(s, "\n")
	var out []string
	blank := 0
	for _, line := range lines {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			blank++
			if blank <= 1 {
				out = append(out, "")
			}
			continue
		}
		blank = 0
		out = append(out, trimmed)
	}
	return strings.Join(out, "\n")
}
