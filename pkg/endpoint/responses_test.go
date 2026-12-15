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
	"encoding/json"
	"strings"
	"time"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

func mustTool(name string) api.Tool {
	body := `{"model":"m","input":"x","tools":[{
		"type": "function",
		"name": "` + name + `",
		"description": "test tool ` + name + `",
		"parameters": {
			"type": "object",
			"properties": {"city": {"type": "string"}},
			"required": ["city"]
		}
	}]}`
	var req api.ResponsesRequest
	Expect(json.Unmarshal([]byte(body), &req)).To(Succeed())
	Expect(req.Tools).To(HaveLen(1))
	return req.Tools[0]
}

func newResponsesToolTestCtx(tools []api.Tool, choice api.ToolChoice, input []api.InputItem) *responsesReqCtx {
	cfg := &common.Configuration{
		ToolCalls: common.ToolCallConfig{
			MaxToolCallIntegerParam:                   100,
			MinToolCallIntegerParam:                   0,
			MaxToolCallNumberParam:                    100,
			MinToolCallNumberParam:                    0,
			MaxToolCallArrayParamLength:               5,
			MinToolCallArrayParamLength:               1,
			ToolCallNotRequiredParamProbability:       50,
			ObjectToolCallNotRequiredParamProbability: 50,
		},
	}
	runtime := &fakeRuntime{
		config:    cfg,
		random:    common.NewRandom(time.Now().UnixNano(), 8080),
		tokenizer: tokenizer.NewSimpleTokenizer(),
	}

	req := &ResponsesRequest{}
	req.Tools = tools
	req.ToolChoice = choice
	req.Input = input
	req.RequestID = "req-test"

	return &responsesReqCtx{
		baseRequestContext: baseRequestContext{runtime: runtime},
		req:                req,
		toolIDPrefix:       api.ResponsesFunctionCallIDPrefix,
	}
}

var _ = Describe("Responses createToolCalls policy", func() {
	It("emits exactly one tool call when tools are present", func() {
		ctx := newResponsesToolTestCtx(
			[]api.Tool{mustTool("get_weather"), mustTool("get_temperature")},
			api.ToolChoice{},
			[]api.InputItem{&api.InputMessage{
				Type:    "message",
				Role:    api.RoleUser,
				Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "weather?"}},
			}},
		)
		calls, tokens, finish, err := ctx.createToolCalls()
		Expect(err).NotTo(HaveOccurred())
		Expect(calls).To(HaveLen(1))
		Expect(tokens).To(BeNumerically(">", 0))
		Expect(finish).To(Equal(common.ToolsFinishReason))
		Expect(calls[0].ID).To(HavePrefix(api.ResponsesFunctionCallIDPrefix))
		Expect(calls[0].Function.Name).NotTo(BeNil())
		Expect(*calls[0].Function.Name).To(BeElementOf("get_weather", "get_temperature"))
	})

	It("returns nil when function_call_output is already in input", func() {
		ctx := newResponsesToolTestCtx(
			[]api.Tool{mustTool("get_weather")},
			api.ToolChoice{},
			[]api.InputItem{
				&api.InputMessage{
					Type:    "message",
					Role:    api.RoleUser,
					Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "weather?"}},
				},
				&api.InputFunctionCall{
					Type: "function_call", CallID: "call_1", Name: "get_weather", Arguments: `{"city":"Paris"}`,
				},
				&api.InputFunctionCallOutput{Type: "function_call_output", CallID: "call_1", Output: "sunny"},
			},
		)
		calls, tokens, finish, err := ctx.createToolCalls()
		Expect(err).NotTo(HaveOccurred())
		Expect(calls).To(BeNil())
		Expect(tokens).To(Equal(0))
		Expect(finish).To(Equal(""))
	})

	It("returns nil when tool_choice is none", func() {
		ctx := newResponsesToolTestCtx(
			[]api.Tool{mustTool("get_weather")},
			api.NewToolChoiceNone(),
			[]api.InputItem{&api.InputMessage{
				Type:    "message",
				Role:    api.RoleUser,
				Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "weather?"}},
			}},
		)
		calls, _, finish, err := ctx.createToolCalls()
		Expect(err).NotTo(HaveOccurred())
		Expect(calls).To(BeNil())
		Expect(finish).To(Equal(""))
	})

	It("honors forced function tool_choice", func() {
		ctx := newResponsesToolTestCtx(
			[]api.Tool{mustTool("get_weather"), mustTool("get_temperature")},
			api.NewToolChoiceFunction("get_temperature"),
			[]api.InputItem{&api.InputMessage{
				Type:    "message",
				Role:    api.RoleUser,
				Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "need data"}},
			}},
		)
		calls, _, finish, err := ctx.createToolCalls()
		Expect(err).NotTo(HaveOccurred())
		Expect(calls).To(HaveLen(1))
		Expect(finish).To(Equal(common.ToolsFinishReason))
		Expect(*calls[0].Function.Name).To(Equal("get_temperature"))
	})

	It("keeps tools disabled after function_call_output even with a later user message", func() {
		ctx := newResponsesToolTestCtx(
			[]api.Tool{mustTool("get_weather")},
			api.ToolChoice{},
			[]api.InputItem{
				&api.InputMessage{
					Type:    "message",
					Role:    api.RoleUser,
					Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "weather?"}},
				},
				&api.InputFunctionCall{
					Type: "function_call", CallID: "call_1", Name: "get_weather", Arguments: `{"city":"Paris"}`,
				},
				&api.InputFunctionCallOutput{Type: "function_call_output", CallID: "call_1", Output: "sunny"},
				&api.InputMessage{
					Type:    "message",
					Role:    api.RoleUser,
					Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "and the stock price?"}},
				},
			},
		)
		calls, tokens, finish, err := ctx.createToolCalls()
		Expect(err).NotTo(HaveOccurred())
		Expect(calls).To(BeNil())
		Expect(tokens).To(Equal(0))
		Expect(finish).To(Equal(""))
	})

	It("does not force-required for allowed_tools tool_choice", func() {
		var choice api.ToolChoice
		Expect(json.Unmarshal([]byte(`{
			"type": "allowed_tools",
			"allowed_tools": {
				"mode": "auto",
				"tools": [{"type": "function", "name": "get_weather"}]
			}
		}`), &choice)).To(Succeed())
		Expect(choice.OfAllowedTools).NotTo(BeNil())
		Expect(shouldForceRequiredToolChoice(choice)).To(BeFalse())
		Expect(shouldForceRequiredToolChoice(api.ToolChoice{})).To(BeTrue())
		Expect(shouldForceRequiredToolChoice(api.NewToolChoiceFunction("get_weather"))).To(BeFalse())
	})

	It("does not force-required for custom tool_choice", func() {
		var choice api.ToolChoice
		Expect(json.Unmarshal([]byte(`{"type":"custom","custom":{"name":"my_custom"}}`), &choice)).To(Succeed())
		Expect(choice.OfCustomToolChoice).NotTo(BeNil())
		Expect(shouldForceRequiredToolChoice(choice)).To(BeFalse())
	})
})

var _ = Describe("Responses convertInputToMessages", func() {
	It("includes function_call and function_call_output in tokenized prompt", func() {
		tok := tokenizer.NewSimpleTokenizer()
		msgOnly := convertInputToMessages([]api.InputItem{
			&api.InputMessage{
				Type:    "message",
				Role:    api.RoleUser,
				Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "weather?"}},
			},
		})
		withTools := convertInputToMessages([]api.InputItem{
			&api.InputMessage{
				Type:    "message",
				Role:    api.RoleUser,
				Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "weather?"}},
			},
			&api.InputFunctionCall{
				Type: "function_call", ID: "fc_1", CallID: "call_1",
				Name: "get_weather", Arguments: `{"city":"Paris"}`,
			},
			&api.InputFunctionCallOutput{
				Type: "function_call_output", CallID: "call_1", Output: "sunny, 22C",
			},
		})
		Expect(withTools).To(HaveLen(3))
		Expect(withTools[1].Role).To(Equal(api.RoleAssistant))
		Expect(withTools[1].ToolCalls).To(HaveLen(1))
		Expect(withTools[2].Role).To(Equal("tool"))
		Expect(withTools[2].Content.Raw).To(Equal("sunny, 22C"))

		tokensOnly, _, _, err := tok.RenderMessages(msgOnly, api.RenderTools{}, "")
		Expect(err).NotTo(HaveOccurred())
		tokensWith, _, _, err := tok.RenderMessages(withTools, api.RenderTools{}, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(len(tokensWith)).To(BeNumerically(">", len(tokensOnly)))
	})
})

var _ = Describe("Responses tokenizedPromptForEcho", func() {
	It("echoes function_call_output text when it is the last input item", func() {
		ctx := newResponsesToolTestCtx(
			[]api.Tool{mustTool("get_weather")},
			api.ToolChoice{},
			[]api.InputItem{
				&api.InputMessage{
					Type:    "message",
					Role:    api.RoleUser,
					Content: []api.InputContent{{Type: api.ResponsesInputText, Text: "weather?"}},
				},
				&api.InputFunctionCallOutput{
					Type: "function_call_output", CallID: "call_1", Output: "sunny, 22C",
				},
			},
		)
		tokenized, err := ctx.tokenizedPromptForEcho()
		Expect(err).NotTo(HaveOccurred())
		Expect(strings.Join(tokenized.Strings, "")).To(Equal("sunny, 22C"))
	})

	It("echoes function_call name and arguments when it is the last input item", func() {
		ctx := newResponsesToolTestCtx(
			nil,
			api.ToolChoice{},
			[]api.InputItem{
				&api.InputFunctionCall{
					Type: "function_call", CallID: "call_1",
					Name: "get_weather", Arguments: `{"city":"Paris"}`,
				},
			},
		)
		tokenized, err := ctx.tokenizedPromptForEcho()
		Expect(err).NotTo(HaveOccurred())
		Expect(strings.Join(tokenized.Strings, "")).To(Equal(`get_weather({"city":"Paris"})`))
	})
})

var _ = Describe("createSingleToolCall", func() {
	It("never returns more than one call", func() {
		cfg := &common.ToolCallConfig{
			MaxToolCallIntegerParam:                   100,
			MinToolCallIntegerParam:                   0,
			MaxToolCallNumberParam:                    100,
			MinToolCallNumberParam:                    0,
			MaxToolCallArrayParamLength:               5,
			MinToolCallArrayParamLength:               1,
			ToolCallNotRequiredParamProbability:       50,
			ObjectToolCallNotRequiredParamProbability: 50,
		}
		random := common.NewRandom(1, 8080)
		tok := tokenizer.NewSimpleTokenizer()
		tools := []api.Tool{mustTool("get_weather"), mustTool("get_temperature")}
		for range 20 {
			calls, _, err := createSingleToolCall(
				tools,
				api.NewToolChoiceRequired(),
				cfg,
				random,
				tok,
				api.ResponsesFunctionCallIDPrefix,
			)
			Expect(err).NotTo(HaveOccurred())
			Expect(calls).To(HaveLen(1))
		}
	})
})

var _ = Describe("Responses instructions tokenization", func() {
	DescribeTable("prepends instructions to the input messages",
		func(instructions string) {
			req := &ResponsesRequest{}
			Expect(req.Unmarshal([]byte(`{"input":"Hello world"}`))).To(Succeed())
			req.Instructions = instructions
			tk := tokenizer.NewSimpleTokenizer()
			ctx := &responsesReqCtx{
				baseRequestContext: baseRequestContext{runtime: &fakeRuntime{tokenizer: tk}},
				req:                req,
			}
			expectedMessages := []api.Message{}
			if instructions != "" {
				expectedMessages = append(expectedMessages, api.Message{
					Role: "system", Content: api.ChatComplContent{Raw: instructions},
				})
			}
			expectedMessages = append(expectedMessages, api.Message{
				Role: api.RoleUser, Content: api.ChatComplContent{Raw: "Hello world"},
			})
			expectedTokens, expectedStrings, _, err := tk.RenderMessages(expectedMessages, api.RenderTools{}, "")
			Expect(err).NotTo(HaveOccurred())
			tokens, tokenStrings, _, err := ctx.encode()
			Expect(err).NotTo(HaveOccurred())
			Expect(tokenStrings).To(Equal(expectedStrings))
			Expect(tokens).To(Equal(expectedTokens))
			Expect(req.Input).To(HaveLen(1))
		},
		Entry("with instructions", "Reply in French"),
		Entry("without instructions", ""),
	)
})

var _ = Describe("Responses render", func() {
	Describe("ValidateBody", func() {
		It("rejects an empty input", func() {
			req := &ResponsesRenderRequest{}
			Expect(req.Unmarshal([]byte(`{"input":[]}`))).To(Succeed())
			err := req.ValidateBody()
			Expect(err).NotTo(BeNil())
			Expect(err.Message).To(ContainSubstring("input must not be empty"))
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
		})

		It("rejects previous_response_id", func() {
			req := &ResponsesRenderRequest{}
			Expect(req.Unmarshal([]byte(`{"input":"hello","previous_response_id":"resp_1"}`))).To(Succeed())
			err := req.ValidateBody()
			Expect(err).NotTo(BeNil())
			Expect(err.Message).To(ContainSubstring("previous_response_id"))
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
		})

		It("accepts a request without previous_response_id", func() {
			req := &ResponsesRenderRequest{}
			Expect(req.Unmarshal([]byte(`{"input":"hello"}`))).To(Succeed())
			Expect(req.ValidateBody()).To(BeNil())
		})
	})

	It("renders the same prompt as the generation path", func() {
		tk := tokenizer.NewSimpleTokenizer()
		renderReq := &ResponsesRenderRequest{}
		Expect(renderReq.Unmarshal([]byte(`{
			"input": [
				{"type": "message", "role": "user",
				 "content": [{"type": "input_text", "text": "weather?"}]},
				{"type": "function_call", "call_id": "call_1",
				 "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
				{"type": "function_call_output", "call_id": "call_1", "output": "sunny, 22C"}
			],
			"instructions": "Reply in French"
		}`))).To(Succeed())

		ctx := &responsesReqCtx{
			baseRequestContext: baseRequestContext{runtime: &fakeRuntime{tokenizer: tk}},
			req:                &renderReq.ResponsesRequest,
		}
		expectedTokens, _, _, err := ctx.encode()
		Expect(err).NotTo(HaveOccurred())

		tokens, features, err := renderReq.Render(tk, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(tokens).To(HaveLen(1))
		Expect(tokens[0]).To(Equal(expectedTokens))
		Expect(features).To(BeNil())
	})
})

var _ = Describe("ResponsesRequest.ValidateBody", func() {
	It("rejects an empty input", func() {
		req := &ResponsesRequest{}
		Expect(req.Unmarshal([]byte(`{"input":[]}`))).To(Succeed())
		err := req.ValidateBody()
		Expect(err).NotTo(BeNil())
		Expect(err.Message).To(ContainSubstring("input must not be empty"))
	})

	It("rejects an empty input through Validate", func() {
		req := &ResponsesRequest{}
		Expect(req.Unmarshal([]byte(`{"input":[]}`))).To(Succeed())
		err := req.Validate(nil)
		Expect(err).NotTo(BeNil())
		Expect(err.Message).To(ContainSubstring("input must not be empty"))
	})

	It("accepts previous_response_id: the stateless boundary is the render endpoint's", func() {
		req := &ResponsesRequest{}
		Expect(req.Unmarshal([]byte(`{"input":"hello","previous_response_id":"resp_1"}`))).To(Succeed())
		Expect(req.PreviousResponseID).NotTo(BeNil())
		Expect(req.ValidateBody()).To(BeNil())
	})
})

// vLLM renders a Responses request's tools into the prompt in the Chat Completions
// shape, so the prompt tokens count them as they do on /v1/chat/completions.
var _ = Describe("Responses tools in the rendered prompt", func() {
	const params = `{"type":"object","properties":{"z":{},"a":{}},"required":["z"]}`
	const chatTools = `[{"type":"function","function":{"name":"f","description":"d","parameters":` + params + `}}]`

	encode := func(body string) api.RenderTools {
		var req ResponsesRequest
		Expect(req.Unmarshal([]byte(body))).To(Succeed())
		tk := &recordingTokenizer{}
		reqCtx := req.BuildRequestContext(&fakeRuntime{tokenizer: tk}, common.Channel[*ResponseInfo]{}, 0, func() {})
		_, _, _, err := reqCtx.(*responsesReqCtx).encode()
		Expect(err).NotTo(HaveOccurred())
		Expect(tk.calls).To(Equal(1))
		return tk.tools
	}

	It("passes flat Responses tools in the Chat Completions shape, keeping parameters' key order", func() {
		got := encode(`{"model":"m","input":"hi","tools":[{"type":"function","name":"f","description":"d","parameters":` + params + `}]}`)
		Expect(string(got.Tools)).To(Equal(chatTools))
	})

	It("passes the same tools to /v1/responses/render", func() {
		var req ResponsesRenderRequest
		Expect(req.Unmarshal([]byte(`{"model":"m","input":"hi","tools":[{"type":"function","name":"f","description":"d","parameters":` + params + `}]}`))).To(Succeed())
		tk := &recordingTokenizer{}
		_, _, err := req.Render(tk, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(string(tk.tools.Tools)).To(Equal(chatTools))
	})

	It("passes no tools when the request has none", func() {
		Expect(encode(`{"model":"m","input":"hi"}`).Tools).To(BeNil())
	})
})
