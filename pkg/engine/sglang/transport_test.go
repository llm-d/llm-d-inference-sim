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

package sglang

import (
	"encoding/json"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// sglang frames an error by three separate helpers, one per API family, and no
// two agree. Each spec below pins the exact body one of them produces.
var _ = Describe("error bodies", func() {
	badRequest := api.NewError("bad request", 400, nil)
	unavailable := api.NewError("queue is full", 503, nil)

	DescribeTable("should frame a whole-response body",
		func(route api.ErrorRoute, err api.Error, expected string) {
			data, marshalErr := json.Marshal(New().ErrorBody(err, route))
			Expect(marshalErr).NotTo(HaveOccurred())
			Expect(string(data)).To(Equal(expected))
		},
		// The error's own fields at the top level, tagged as an error object,
		// where vLLM wraps them under an "error" key.
		Entry("an OpenAI-shaped route", api.ErrorRouteDefault, badRequest,
			`{"object":"error","message":"bad request","type":"BadRequestError","param":null,"code":400}`),
		Entry("an OpenAI-shaped route, on a 503", api.ErrorRouteDefault, unavailable,
			`{"object":"error","message":"queue is full","type":"503","param":null,"code":503}`),
		// Nested, and every type on this route is spelled the same way whatever
		// the status: one helper builds them all and never varies it.
		Entry("the Responses API", api.ErrorRouteResponses, badRequest,
			`{"error":{"message":"bad request","type":"invalid_request_error","param":null,"code":400}}`),
		Entry("the Responses API, on a status of its own", api.ErrorRouteResponses,
			api.NewError("The model 'x' does not exist", 404, nil),
			`{"error":{"message":"The model 'x' does not exist","type":"invalid_request_error","param":null,"code":404}}`),
		// The Anthropic envelope, which has no field for the param or the status.
		Entry("the Messages API", api.ErrorRouteMessages, badRequest,
			`{"type":"error","error":{"type":"invalid_request_error","message":"bad request"}}`),
		Entry("/generate", api.ErrorRouteGenerate, badRequest, `{"error":{"message":"bad request"}}`),
		Entry("/generate, on a 503", api.ErrorRouteGenerate, unavailable,
			`{"object":"error","message":"queue is full","type":"503","param":null,"code":503}`),
	)

	DescribeTable("should frame a streaming frame",
		func(route api.ErrorRoute, err api.Error, expected string) {
			data, marshalErr := json.Marshal(New().StreamErrorBody(err, route))
			Expect(marshalErr).NotTo(HaveOccurred())
			Expect(string(data)).To(Equal(expected))
		},
		// Wrapped here, unlike the whole-response body above.
		Entry("an OpenAI-shaped route", api.ErrorRouteDefault, badRequest,
			`{"error":{"object":"error","message":"bad request","type":"BadRequestError","param":null,"code":400}}`),
		Entry("an OpenAI-shaped route, on a 503", api.ErrorRouteDefault, unavailable,
			`{"error":{"object":"error","message":"queue is full","type":"SERVICE_UNAVAILABLE","param":null,"code":503}}`),
		// The error's own type survives here, unlike in a whole-response body.
		Entry("the Responses API", api.ErrorRouteResponses, badRequest,
			`{"error":{"message":"bad request","type":"BadRequestError","param":null,"code":400}}`),
		Entry("the Messages API", api.ErrorRouteMessages, badRequest,
			`{"type":"error","error":{"type":"invalid_request_error","message":"bad request"}}`),
		Entry("/generate", api.ErrorRouteGenerate, badRequest,
			`{"error":{"message":"bad request","type":"invalid_request_error","code":400,"retryable":false}}`),
		// The scheduler's abort is an output event, not an error frame.
		Entry("/generate, on a 503", api.ErrorRouteGenerate, unavailable,
			`{"text":"","output_ids":[],"meta_info":{"finish_reason":`+
				`{"type":"abort","message":"queue is full","status_code":503,"err_type":null}}}`),
	)

	// On /v1/messages the type is drawn from Anthropic's own vocabulary rather
	// than this engine's usual spelling, and a server error's message is replaced.
	DescribeTable("should map a Messages API error to Anthropic's vocabulary",
		func(code int, message, expectedType, expectedMessage string) {
			data, marshalErr := json.Marshal(New().ErrorBody(api.NewError(message, code, nil),
				api.ErrorRouteMessages))
			Expect(marshalErr).NotTo(HaveOccurred())

			var body api.MessagesErrorResponse
			Expect(json.Unmarshal(data, &body)).To(Succeed())
			Expect(body.Type).To(Equal(api.MessagesTypeError))
			Expect(body.Error.Type).To(Equal(expectedType))
			Expect(body.Error.Message).To(Equal(expectedMessage))
		},
		Entry("bad request", 400, "messages must not be empty", "invalid_request_error", "messages must not be empty"),
		Entry("unauthorized", 401, "no key", "authentication_error", "no key"),
		Entry("not found", 404, "no such model", "not_found_error", "no such model"),
		Entry("too many requests", 429, "slow down", "rate_limit_error", "slow down"),
		// No server error's own message reaches the client, whichever 5xx it is.
		Entry("service unavailable", 503, "loading", "overloaded_error", "Internal server error"),
		Entry("server error", 500, "tokenizer blew up", "api_error", "Internal server error"),
		// A status the map does not name still gets a documented type.
		Entry("unnamed status", 418, "teapot", "api_error", "teapot"),
	)
})

// sglang's scheduler aborts a request with 503 when --max-queued-requests is
// reached. A streaming request on the chat and text completion routes gets that
// abort as the only frame of a 200 response.
var _ = Describe("full waiting queue", func() {
	It("should reject with 503", func() {
		Expect(New().QueueFullStatus()).To(Equal(503))
	})

	DescribeTable("should report a streaming request's error in band",
		func(code int, route api.ErrorRoute, expected bool) {
			Expect(New().StreamErrorInBand(api.NewError("message", code, nil), route)).To(Equal(expected))
		},
		Entry("a 503 on an OpenAI-shaped route", 503, api.ErrorRouteDefault, true),
		Entry("a 503 on the Responses API", 503, api.ErrorRouteResponses, false),
		Entry("a 503 on the Messages API", 503, api.ErrorRouteMessages, false),
		Entry("a 400 on an OpenAI-shaped route", 400, api.ErrorRouteDefault, false),
		Entry("a 500 on an OpenAI-shaped route", 500, api.ErrorRouteDefault, false),
		Entry("a 503 on /generate", 503, api.ErrorRouteGenerate, true),
		Entry("a 400 on /generate", 400, api.ErrorRouteGenerate, true),
		Entry("a 500 on /generate", 500, api.ErrorRouteGenerate, false),
	)
})

// sglang reports matched_stop as null on every completion choice: no request
// can match a stop condition today, since stop-sequence matching is not
// simulated.
var _ = Describe("choice decoration", func() {
	It("should set matched_stop to null on a chat choice", func() {
		choice := api.CreateChatRespChoice(api.CreateBaseResponseChoice(0, nil), api.Message{Role: api.RoleAssistant})
		Expect(New().DecorateChatChoice(choice).MatchedStop).To(MatchJSON("null"))
	})

	It("should keep the index on the tool calls of a chat choice", func() {
		name := "get_weather"
		choice := api.CreateChatRespChoice(api.CreateBaseResponseChoice(0, nil), api.Message{
			Role: api.RoleAssistant,
			ToolCalls: []api.ToolCall{{ID: "call-0", Type: "function", Index: 0,
				Function: api.FunctionCall{Name: &name, Arguments: "{}"}}},
		})
		out, err := json.Marshal(New().DecorateChatChoice(choice).Message.ToolCalls)
		Expect(err).NotTo(HaveOccurred())
		Expect(out).To(MatchJSON(`[{"id":"call-0","type":"function","index":0,"function":{"name":"get_weather","arguments":"{}"}}]`))
	})

	It("should set matched_stop to null on a chat chunk choice", func() {
		choice := api.CreateChatRespChunkChoice(api.CreateBaseResponseChoice(0, nil), api.Message{})
		Expect(New().DecorateChatChunkChoice(choice).MatchedStop).To(MatchJSON("null"))
	})

	It("should set matched_stop to null on a text choice", func() {
		choice := api.CreateTextRespChoice(api.CreateBaseResponseChoice(0, nil), "hello")
		Expect(New().DecorateTextChoice(choice).MatchedStop).To(MatchJSON("null"))
	})
})

var _ = Describe("forwarded prompt token ids", func() {
	It("should be ignored, since sglang has no kv_transfer_params", func() {
		Expect(New().ForwardedPromptTokenIDs(&common.Configuration{})).To(BeFalse())
		Expect(New().ForwardedPromptTokenIDs(&common.Configuration{EnablePromptTokenIDs: true})).To(BeFalse())
	})
})

// sglang's count_tokens response carries input_tokens alone.
var _ = Describe("messages count_tokens decoration", func() {
	It("should leave the response unchanged", func() {
		resp := api.MessagesCountTokensResponse{InputTokens: 7}
		Expect(New().DecorateMessagesCountTokens(resp)).To(Equal(resp))
	})
})

// sglang's message_delta usage carries output_tokens alone.
var _ = Describe("messages message_delta usage decoration", func() {
	It("should leave the usage unchanged", func() {
		full := api.MessagesUsage{InputTokens: 3, CacheReadInputTokens: 24, OutputTokens: 5}
		usage := New().DecorateMessagesDeltaUsage(api.MessagesStreamUsage{OutputTokens: 5}, full)
		body, err := json.Marshal(usage)
		Expect(err).NotTo(HaveOccurred())
		Expect(body).To(MatchJSON(`{"output_tokens":5}`))
	})
})

// sglang's /tokenize has no return_token_strs.
var _ = Describe("tokenize response decoration", func() {
	It("should leave the response unchanged", func() {
		resp := api.TokenizeResponse{Count: 2}
		Expect(New().DecorateTokenizeResponse(resp, api.TokenizeRequest{ReturnTokenStrs: true},
			[]string{"Hello ", "world"})).To(Equal(resp))
	})
})

// sglang's chat completions return token ids in a different layout from vLLM's,
// so the simulator leaves them off chat.
var _ = Describe("chat return_token_ids", func() {
	It("should be off", func() {
		Expect(New().ChatReturnTokenIDs()).To(BeFalse())
	})
})

// sglang does not read X-Request-Id.
var _ = Describe("request ID header", func() {
	DescribeTable("should be read without --enable-request-id-headers",
		func(route api.ErrorRoute, expected bool) {
			Expect(New().ReadsRequestIDHeader(route)).To(Equal(expected))
		},
		Entry("an OpenAI-shaped route", api.ErrorRouteDefault, false),
		Entry("the Messages API", api.ErrorRouteMessages, false),
		Entry("the Responses API", api.ErrorRouteResponses, false),
	)
})
