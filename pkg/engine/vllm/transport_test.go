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

package vllm

import (
	"encoding/json"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// vLLM frames an error the same way everywhere except the Messages API, where it
// translates the same error object into the Anthropic envelope field by field,
// keeping its own error-type spelling. The OpenAI envelope pinned here is the
// shape every existing client of this simulator already parses.
var _ = Describe("error bodies", func() {
	err := api.NewError("bad request", 400, nil)
	const (
		openAIBody    = `{"error":{"message":"bad request","type":"BadRequestError","param":null,"code":400}}`
		anthropicBody = `{"type":"error","error":{"type":"BadRequestError","message":"bad request"}}`
	)

	DescribeTable("should frame a whole-response body",
		func(route api.ErrorRoute, expected string) {
			data, marshalErr := json.Marshal(New().ErrorBody(err, route))
			Expect(marshalErr).NotTo(HaveOccurred())
			Expect(string(data)).To(Equal(expected))
		},
		Entry("an OpenAI-shaped route", api.ErrorRouteDefault, openAIBody),
		Entry("the Responses API", api.ErrorRouteResponses, openAIBody),
		Entry("the Messages API", api.ErrorRouteMessages, anthropicBody),
	)

	DescribeTable("should frame a streaming frame the same way",
		func(route api.ErrorRoute, expected string) {
			data, marshalErr := json.Marshal(New().StreamErrorBody(err, route))
			Expect(marshalErr).NotTo(HaveOccurred())
			Expect(string(data)).To(Equal(expected))
		},
		Entry("an OpenAI-shaped route", api.ErrorRouteDefault, openAIBody),
		Entry("the Responses API", api.ErrorRouteResponses, openAIBody),
		Entry("the Messages API", api.ErrorRouteMessages, anthropicBody),
	)
})

// vLLM has no waiting-queue limit, so the simulator's own 429 stands, and a
// streaming request that fails before producing content gets the error's status.
var _ = Describe("full waiting queue", func() {
	It("should reject with 429 and never report it in band", func() {
		Expect(New().QueueFullStatus()).To(Equal(429))
		for _, route := range []api.ErrorRoute{api.ErrorRouteDefault, api.ErrorRouteResponses, api.ErrorRouteMessages} {
			Expect(New().StreamErrorInBand(api.NewError("queue is full", 429, nil), route)).To(BeFalse())
		}
	})
})

// vLLM has no equivalent of sglang's matched_stop: every Decorate* hook
// returns its choice unchanged.
var _ = Describe("choice decoration", func() {
	It("should leave a chat choice unchanged", func() {
		choice := api.CreateChatRespChoice(api.CreateBaseResponseChoice(0, nil), api.Message{Role: api.RoleAssistant})
		Expect(New().DecorateChatChoice(choice)).To(Equal(choice))
	})

	It("should leave a chat chunk choice unchanged", func() {
		choice := api.CreateChatRespChunkChoice(api.CreateBaseResponseChoice(0, nil), api.Message{})
		Expect(New().DecorateChatChunkChoice(choice)).To(Equal(choice))
	})

	It("should leave a text choice unchanged", func() {
		choice := api.CreateTextRespChoice(api.CreateBaseResponseChoice(0, nil), "hello")
		Expect(New().DecorateTextChoice(choice)).To(Equal(choice))
	})
})

var _ = Describe("chat tool-call finish reason", func() {
	It("should be stop for a named tool and tool_calls otherwise", func() {
		Expect(New().ChatToolCallsFinishReason(true)).To(Equal(common.StopFinishReason))
		Expect(New().ChatToolCallsFinishReason(false)).To(Equal(common.ToolsFinishReason))
	})
})

var _ = Describe("messages count_tokens decoration", func() {
	It("should add context_management with the original input tokens", func() {
		resp := New().DecorateMessagesCountTokens(api.MessagesCountTokensResponse{InputTokens: 7})
		Expect(resp.InputTokens).To(Equal(7))
		Expect(resp.ContextManagement).To(Equal(&api.MessagesContextManagement{OriginalInputTokens: 7}))
	})
})

// vLLM builds the message_delta usage like the response usage, with the input fields.
var _ = Describe("messages message_delta usage decoration", func() {
	It("should add the input fields of the full usage", func() {
		full := api.MessagesUsage{InputTokens: 3, CacheReadInputTokens: 24, OutputTokens: 5}
		usage := New().DecorateMessagesDeltaUsage(api.MessagesStreamUsage{OutputTokens: 5}, full)
		body, err := json.Marshal(usage)
		Expect(err).NotTo(HaveOccurred())
		Expect(body).To(MatchJSON(`{"input_tokens":3,"cache_creation_input_tokens":0,"cache_read_input_tokens":24,"output_tokens":5}`))
	})
})

var _ = Describe("tokenize response decoration", func() {
	strs := []string{"Hello ", "world"}
	It("should add the token strings when return_token_strs is set", func() {
		resp := New().DecorateTokenizeResponse(api.TokenizeResponse{Count: 2},
			api.TokenizeRequest{ReturnTokenStrs: true}, strs)
		Expect(resp.TokenStrs).To(Equal(strs))
	})
	It("should leave token_strs null otherwise", func() {
		resp := New().DecorateTokenizeResponse(api.TokenizeResponse{Count: 2}, api.TokenizeRequest{}, strs)
		Expect(resp.TokenStrs).To(BeNil())
	})
})

var _ = Describe("chat return_token_ids", func() {
	It("should be on", func() {
		Expect(New().ChatReturnTokenIDs()).To(BeTrue())
	})
})
