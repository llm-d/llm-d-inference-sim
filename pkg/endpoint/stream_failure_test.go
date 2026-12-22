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
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = Describe("stream abort", func() {
	// chatCtx returns a chat response context with the given tokens, reasoning
	// prefix and tool calls, and 4 prompt tokens.
	chatCtx := func(tokens []string, reasoning int, toolCalls []api.ToolCall, completionTokens int) *chatCompletionsResponseCtx {
		finishReason := common.StopFinishReason
		usage := api.Usage{PromptTokens: 4, CompletionTokens: completionTokens, TotalTokens: 4 + completionTokens}
		var respTokens *api.Tokenized
		if tokens != nil {
			respTokens = &api.Tokenized{Strings: tokens}
		}
		return &chatCompletionsResponseCtx{
			baseResponseContext: baseResponseContext{respTokens: respTokens, finishReasonPtr: &finishReason, usage: &usage},
			reasoningTokenCount: reasoning,
			toolsCalls:          toolCalls,
		}
	}

	toolCall := func(name string, args ...string) api.ToolCall {
		tc := api.ToolCall{Function: api.FunctionCall{Name: &name}}
		ids := make([]uint32, len(args))
		for i := range ids {
			ids[i] = uint32(i + 1)
		}
		tc.Function.SetTokenizedArguments(&api.Tokenized{Tokens: ids, Strings: args})
		return tc
	}

	It("should cut a response to n tokens, keeping the reasoning prefix that fits", func() {
		respCtx := chatCtx([]string{"a", "b", "c", "d", "e", "f"}, 4, nil, 6)
		respCtx.abortAfter(3)
		Expect(respCtx.ResponseTokens().Strings).To(Equal([]string{"a", "b", "c"}))
		Expect(*respCtx.FinishReason()).To(Equal(common.AbortFinishReason))
		Expect(respCtx.ReasoningTokenCount()).To(Equal(3))
		Expect(*respCtx.UsageData()).To(Equal(api.Usage{PromptTokens: 4, CompletionTokens: 3, TotalTokens: 7}))
	})

	It("should keep a reasoning prefix shorter than n", func() {
		respCtx := chatCtx([]string{"a", "b", "c", "d", "e", "f"}, 2, nil, 6)
		respCtx.abortAfter(4)
		Expect(respCtx.ReasoningTokenCount()).To(Equal(2))
	})

	It("should abort a response of exactly n tokens", func() {
		respCtx := chatCtx([]string{"a", "b", "c"}, 0, nil, 3)
		respCtx.abortAfter(3)
		Expect(*respCtx.FinishReason()).To(Equal(common.AbortFinishReason))
		Expect(respCtx.ResponseTokens().Strings).To(HaveLen(3))
	})

	It("should leave a response of fewer than n tokens alone", func() {
		respCtx := chatCtx([]string{"a", "b"}, 1, nil, 2)
		respCtx.abortAfter(3)
		Expect(*respCtx.FinishReason()).To(Equal(common.StopFinishReason))
		Expect(respCtx.ResponseTokens().Strings).To(HaveLen(2))
		Expect(respCtx.UsageData().CompletionTokens).To(Equal(2))
	})

	It("should cut tool call arguments to n tokens, and drop the calls after them", func() {
		respCtx := chatCtx(nil, 0, []api.ToolCall{toolCall("f", `{"a"`, `: 1}`), toolCall("g", `{"b"`, `: 2`, `}`),
			toolCall("h", `{}`)}, 20)
		respCtx.abortAfter(3)
		calls := respCtx.ToolCalls()
		Expect(calls).To(HaveLen(2))
		Expect(calls[0].Function.Arguments).To(BeEmpty())
		Expect(calls[0].Function.TokenizedArguments().Strings).To(Equal([]string{`{"a"`, `: 1}`}))
		Expect(calls[1].Function.Arguments).To(Equal(`{"b"`))
		Expect(calls[1].Function.TokenizedArguments().Tokens).To(Equal([]uint32{1}))
		Expect(*respCtx.FinishReason()).To(Equal(common.AbortFinishReason))
		Expect(respCtx.UsageData().CompletionTokens).To(Equal(3))
	})

	It("should leave tool calls with fewer than n argument tokens alone", func() {
		respCtx := chatCtx(nil, 0, []api.ToolCall{toolCall("f", `{}`)}, 5)
		respCtx.abortAfter(2)
		Expect(respCtx.ToolCalls()).To(HaveLen(1))
		Expect(*respCtx.FinishReason()).To(Equal(common.StopFinishReason))
	})

	It("should apply only to an abort failure", func() {
		req := &ChatCompletionsRequest{}
		req.SetStreamFailure(&api.StreamFailure{Type: common.StreamFailureTypeDisconnect, AfterTokens: 1})
		respCtx := chatCtx([]string{"a", "b"}, 0, nil, 2)
		applyStreamAbort(req, respCtx)
		Expect(*respCtx.FinishReason()).To(Equal(common.StopFinishReason))

		req.SetStreamFailure(&api.StreamFailure{Type: common.StreamFailureTypeAbort, AfterTokens: 1})
		applyStreamAbort(req, respCtx)
		Expect(*respCtx.FinishReason()).To(Equal(common.AbortFinishReason))
	})

	It("should accept only chat and text completions", func() {
		Expect((&ChatCompletionsRequest{}).AcceptsStreamFailure()).To(BeTrue())
		Expect((&TextCompletionsParsedRequest{}).AcceptsStreamFailure()).To(BeTrue())
		Expect((&TextCompletionsRequest{}).AcceptsStreamFailure()).To(BeTrue())
		Expect((&MessagesRequest{}).AcceptsStreamFailure()).To(BeFalse())
		Expect((&ResponsesRequest{}).AcceptsStreamFailure()).To(BeFalse())
		Expect((&GenerateRequest{}).AcceptsStreamFailure()).To(BeFalse())
	})
})
