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

package communication

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"
)

func eventTypesFromChunk(chunk sseChunk) []string {
	Expect(chunk).NotTo(BeNil())
	named, ok := chunk.(*namedEventChunk)
	Expect(ok).To(BeTrue())
	return named.names
}

func eventPayloadsFromChunk(chunk sseChunk) []json.RawMessage {
	named := chunk.(*namedEventChunk)
	out := make([]json.RawMessage, len(named.data))
	for i, d := range named.data {
		b, err := json.Marshal(d)
		Expect(err).NotTo(HaveOccurred())
		out[i] = b
	}
	return out
}

var _ = Describe("Responses HTTP tool streaming", func() {
	It("builds function_call output items with call_ id derived from fc_ id", func() {
		name := "get_weather"
		item := functionCallOutputItem(api.ToolCall{
			ID: "fc_abc123",
			Function: api.FunctionCall{
				Name:      &name,
				Arguments: `{"city":"Paris"}`,
			},
		}, api.ResponsesStatusCompleted)
		Expect(item.ID).To(Equal("fc_abc123"))
		Expect(item.CallID).To(Equal("call_abc123"))
		Expect(item.Name).To(Equal("get_weather"))
		Expect(item.Arguments).To(Equal(`{"city":"Paris"}`))
		Expect(item.Status).To(Equal(api.ResponsesStatusCompleted))
	})

	It("emits function_call SSE events for argument tokens", func() {
		b := &responsesHTTPRespBuilder{inToolMode: true}
		name := "get_weather"

		first := &api.ToolCall{
			ID:   "fc_abc123",
			Type: "function",
			Function: api.FunctionCall{
				Name:      &name,
				Arguments: `{"city":`,
			},
		}
		chunk1 := b.createToolChunk(first)
		Expect(eventTypesFromChunk(chunk1)).To(Equal([]string{
			api.ResponsesEventOutputItemAdded,
			api.ResponsesEventFunctionCallArgumentsDelta,
		}))
		payloads := eventPayloadsFromChunk(chunk1)
		Expect(string(payloads[0])).To(ContainSubstring(`"type":"function_call"`))
		Expect(string(payloads[0])).To(ContainSubstring(`"name":"get_weather"`))
		Expect(string(payloads[0])).To(ContainSubstring(`"status":"in_progress"`))
		Expect(string(payloads[0])).To(ContainSubstring(`"call_id":"call_abc123"`))
		var added map[string]any
		Expect(json.Unmarshal(payloads[0], &added)).To(Succeed())
		Expect(added).To(HaveKeyWithValue("item", HaveKeyWithValue("arguments", "")))

		second := &api.ToolCall{
			ID:   "fc_abc123",
			Type: "function",
			Function: api.FunctionCall{
				Arguments: `"Paris"}`,
			},
		}
		chunk2 := b.createToolChunk(second)
		Expect(eventTypesFromChunk(chunk2)).To(Equal([]string{
			api.ResponsesEventFunctionCallArgumentsDelta,
		}))

		last := b.createLastChunk(nil, "tool_calls", 0)
		Expect(eventTypesFromChunk(last)).To(Equal([]string{
			api.ResponsesEventFunctionCallArgumentsDone,
			api.ResponsesEventOutputItemDone,
		}))
		lastPayloads := eventPayloadsFromChunk(last)
		var argsDone api.ResponsesItemEvent
		Expect(json.Unmarshal(lastPayloads[0], &argsDone)).To(Succeed())
		Expect(argsDone.Name).To(Equal("get_weather"))
		Expect(argsDone.Arguments).To(Equal(`{"city":"Paris"}`))
		Expect(argsDone.ItemID).To(Equal("fc_abc123"))
		Expect(string(lastPayloads[1])).To(ContainSubstring(`"status":"completed"`))

		for i, payload := range append(append(payloads, eventPayloadsFromChunk(chunk2)...), lastPayloads...) {
			var event map[string]any
			Expect(json.Unmarshal(payload, &event)).To(Succeed())
			Expect(event).To(HaveKeyWithValue("sequence_number", BeNumerically("==", i)), event["type"])
			Expect(event).To(HaveKeyWithValue("output_index", BeNumerically("==", 0)), event["type"])
			Expect(event).NotTo(HaveKey("content_index"), event["type"])
		}
	})
})

var _ = Describe("Tool calls cut at the token limit", func() {
	// Neither tool takes parameters, so every call takes 5 tokens: 3 for the call and
	// 2 for its arguments "{}".
	const (
		callTokens = 5
		chatTools  = `[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}},` +
			`{"type":"function","function":{"name":"get_date","parameters":{"type":"object","properties":{}}}}]`
		chatNamed      = `{"type":"function","function":{"name":"get_time"}}`
		responsesTools = `,"tools":[{"type":"function","name":"get_time","parameters":{"type":"object","properties":{}}}]`
	)

	DescribeTable("returns the chat completion tool calls the engine parses",
		func(toolChoice string, maxTokens int, keepsCutNamedToolCall bool, expectedArguments ...string) {
			ctx := context.Background()
			sim := newRunningSim(ctx)
			config, err := sim.Context.Config().Copy()
			Expect(err).NotTo(HaveOccurred())
			config.ToolCalls.ToolCallExtraCallProbability = 100
			sim.Context.SetConfig(config)

			req := &endpoint.ChatCompletionsRequest{}
			body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello"}],"max_tokens":%d,`+
				`"tools":%s,"tool_choice":%s}`, common.TestModelName, maxTokens, chatTools, toolChoice)
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			req.SetRequestID("cut-tool-calls")
			numChoices, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
			Expect(topErr).To(BeNil())

			transport := fakeTransport{keepsCutNamedToolCall: keepsCutNamedToolCall}
			c := &Communication{logger: klog.Background(), transport: transport}
			httpCtx := &fasthttp.RequestCtx{}
			c.sendNonStream(httpCtx, *respChan, &chatComplHTTPRespBuilder{transport: transport}, numChoices)

			var resp struct {
				Choices []struct {
					FinishReason string `json:"finish_reason"`
					Message      struct {
						ToolCalls []struct {
							Function struct {
								Arguments string `json:"arguments"`
							} `json:"function"`
						} `json:"tool_calls"`
					} `json:"message"`
				} `json:"choices"`
			}
			Expect(json.Unmarshal(httpCtx.Response.Body(), &resp)).To(Succeed())
			Expect(resp.Choices).To(HaveLen(1))
			Expect(resp.Choices[0].FinishReason).To(Equal(common.LengthFinishReason))
			arguments := make([]string, 0, len(resp.Choices[0].Message.ToolCalls))
			for _, toolCall := range resp.Choices[0].Message.ToolCalls {
				arguments = append(arguments, toolCall.Function.Arguments)
			}
			Expect(arguments).To(Equal(expectedArguments))
		},
		Entry("none for required when the limit falls between two calls", `"required"`, callTokens, true),
		Entry("the calls before the limit for auto", `"auto"`, callTokens, true, "{}"),
		Entry("the cut call to a named function when the engine keeps it", chatNamed, callTokens-1, true, "{"),
		Entry("none for a cut call to a named function when the engine parses it", chatNamed, callTokens-1, false),
	)

	// sendResponses returns the output items of a /v1/responses response and, when it is
	// streamed, first the items of its output_item.done events.
	sendResponses := func(fields string, stream bool, transport fakeTransport) []any {
		ctx := context.Background()
		sim := newRunningSim(ctx)
		req := &endpoint.ResponsesRequest{}
		Expect(req.Unmarshal([]byte(fmt.Sprintf(`{"model":%q,"input":"hello there my friend","stream":%t%s}`,
			common.TestModelName, stream, fields)))).To(Succeed())
		req.SetRequestID("cut-output-item")
		_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())

		c := &Communication{logger: klog.Background(), transport: transport}
		builder := &responsesHTTPRespBuilder{transport: transport}
		httpCtx := &fasthttp.RequestCtx{}
		if !stream {
			c.sendNonStream(httpCtx, *respChan, builder, 1)
			var resp struct {
				Output []any `json:"output"`
			}
			Expect(json.Unmarshal(httpCtx.Response.Body(), &resp)).To(Succeed())
			return resp.Output
		}

		first := <-respChan.Channel
		c.sendStream(httpCtx, *respChan, builder, 1, first, nil, func() {})
		out, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		var items []any
		for _, line := range strings.Split(string(out), "\n") {
			data, ok := strings.CutPrefix(line, api.SSEDataPrefix)
			if !ok {
				continue
			}
			var event struct {
				Type     string `json:"type"`
				Item     any    `json:"item"`
				Response struct {
					Output []any `json:"output"`
				} `json:"response"`
			}
			Expect(json.Unmarshal([]byte(data), &event)).To(Succeed())
			switch event.Type {
			case api.ResponsesEventOutputItemDone:
				items = append(items, event.Item)
			case api.ResponsesEventCompleted, api.ResponsesEventIncomplete:
				items = append(items, event.Response.Output...)
			}
		}
		return items
	}

	DescribeTable("gives the output item status incomplete when the limit cuts it",
		func(fields string, stream bool, keepsCutNamedToolCall bool, itemType string, status string) {
			items := sendResponses(fields, stream, fakeTransport{keepsCutNamedToolCall: keepsCutNamedToolCall})
			count := 1
			if stream {
				count = 2
			}
			Expect(items).To(HaveLen(count))
			Expect(items).To(HaveEach(And(HaveKeyWithValue("type", itemType), HaveKeyWithValue("status", status))))
		},
		Entry("a message", `,"max_output_tokens":1`, false, false,
			api.ResponsesOutputMessage, api.ResponsesStatusIncomplete),
		Entry("a streamed message", `,"max_output_tokens":1`, true, false,
			api.ResponsesOutputMessage, api.ResponsesStatusIncomplete),
		Entry("a streamed message that ends before the limit", "", true, false,
			api.ResponsesOutputMessage, api.ResponsesStatusCompleted),
		Entry("a streamed function call", fmt.Sprintf(`%s,"tool_choice":"required","max_output_tokens":%d`,
			responsesTools, callTokens-1), true, false, api.ResponsesOutputFunctionCall, api.ResponsesStatusIncomplete),
		Entry("a call to a named function that the engine keeps", fmt.Sprintf(
			`%s,"tool_choice":{"type":"function","name":"get_time"},"max_output_tokens":%d`, responsesTools, callTokens-1),
			false, true, api.ResponsesOutputFunctionCall, api.ResponsesStatusIncomplete),
	)
})
