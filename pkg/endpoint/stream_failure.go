/*
Copyright 2026 The llm-d-inference-sim Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package endpoint

import (
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// AcceptsStreamFailure reports whether req is a chat or text completion, the
// requests a mid-stream failure applies to when they are streamed.
func AcceptsStreamFailure(req Request) bool {
	switch req.(type) {
	case *ChatCompletionsRequest, *TextCompletionsParsedRequest, *TextCompletionsRequest:
		return true
	}
	return false
}

// applyStreamAbort makes a response that req's abort failure applies to end
// after its first AfterTokens tokens, with the abort finish reason.
func applyStreamAbort(req api.Request, respCtx ResponseContext) {
	if failure := req.StreamFailure(); failure != nil && failure.Type == common.StreamFailureTypeAbort {
		respCtx.abortAfter(failure.AfterTokens)
	}
}

// abortAfter ends the response after its first n tokens, with the abort
// finish reason. A response with fewer tokens is left as it is.
func (respCtx *baseResponseContext) abortAfter(n int) {
	if respCtx.respTokens == nil || respCtx.respTokens.Length() < n {
		return
	}
	respCtx.respTokens.Trim(n)
	respCtx.setAborted(n)
}

// setAborted sets the abort finish reason and counts n completion tokens.
func (respCtx *baseResponseContext) setAborted(n int) {
	*respCtx.finishReasonPtr = common.AbortFinishReason
	respCtx.usage.TotalTokens += n - respCtx.usage.CompletionTokens
	respCtx.usage.CompletionTokens = n
}

// abortAfter ends a chat response after the first n tokens it streams. Those
// are the argument tokens of its tool calls, if it has any. The reasoning
// prefix keeps its length, cut to n tokens.
func (respCtx *chatCompletionsResponseCtx) abortAfter(n int) {
	if len(respCtx.toolsCalls) == 0 {
		respCtx.baseResponseContext.abortAfter(n)
		if *respCtx.finishReasonPtr == common.AbortFinishReason {
			respCtx.reasoningTokenCount = min(respCtx.reasoningTokenCount, n)
		}
		return
	}
	streamed := 0
	for i := range respCtx.toolsCalls {
		streamed += respCtx.toolsCalls[i].Function.TokenizedArguments().Length()
	}
	if streamed < n {
		return
	}
	respCtx.toolsCalls = trimToolCallArguments(respCtx.toolsCalls, n)
	respCtx.setAborted(n)
}

// trimToolCallArguments keeps the first n argument tokens of toolCalls, and the
// calls they belong to.
func trimToolCallArguments(toolCalls []api.ToolCall, n int) []api.ToolCall {
	for i := range toolCalls {
		function := &toolCalls[i].Function
		args := function.TokenizedArguments()
		if args.Length() >= n {
			function.Arguments = strings.Join(args.Strings[:n], "")
			function.SetTokenizedArguments(&api.Tokenized{Tokens: args.Tokens[:n], Strings: args.Strings[:n]})
			return toolCalls[:i+1]
		}
		n -= args.Length()
	}
	return toolCalls
}
