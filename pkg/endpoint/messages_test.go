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
	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("Messages render tools", func() {
	const tools = `[{"name":"f","description":"d","input_schema":{"properties":{"z":{},"a":{}}}}]`
	// vLLM adds type:"object" to an input_schema that has none, after its other keys
	const chatTools = `[{"type":"function","function":{"name":"f","description":"d","parameters":{"properties":{"z":{},"a":{}},"type":"object"}}}]`
	const messages = `"messages":[{"role":"user","content":"hi"}]`

	render := func(body string) api.RenderTools {
		var req MessagesRequest
		Expect(req.Unmarshal([]byte(body))).To(Succeed())
		tk := &recordingTokenizer{}
		_, _, err := req.Render(tk, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(tk.calls).To(Equal(1))
		return tk.tools
	}

	It("gives generation tokenization the same tools and tool_choice", func() {
		var req MessagesRequest
		Expect(req.Unmarshal([]byte(`{"model":"m",` + messages + `,"tools":` + tools +
			`,"tool_choice":{"type":"none"}}`))).To(Succeed())
		tk := &recordingTokenizer{}
		reqCtx := req.BuildRequestContext(&fakeRuntime{tokenizer: tk}, common.Channel[*ResponseInfo]{}, 0, func() {})
		_, _, _, err := reqCtx.(*messagesReqCtx).encode()
		Expect(err).NotTo(HaveOccurred())
		Expect(tk.calls).To(Equal(1))
		Expect(string(tk.tools.Tools)).To(Equal(chatTools))
		Expect(string(tk.tools.ToolChoice)).To(Equal(`"none"`))
	})

	DescribeTable("limits a response to one tool call when disable_parallel_tool_use is true",
		func(field string, calls int) {
			var req MessagesRequest
			Expect(req.Unmarshal([]byte(`{"model":"m",` + messages + `,"tools":[{"name":"a"},{"name":"b"}]` +
				`,"tool_choice":{"type":"any"` + field + `}}`))).To(Succeed())
			Expect(createdToolCalls(&req)).To(HaveLen(calls))
		},
		Entry("true", `,"disable_parallel_tool_use":true`, 1),
		Entry("a true string", `,"disable_parallel_tool_use":"true"`, 1),
		Entry("false", `,"disable_parallel_tool_use":false`, 2),
		Entry("null", `,"disable_parallel_tool_use":null`, 2),
		Entry("omitted", ``, 2),
	)

	It("rejects a disable_parallel_tool_use that is not a boolean", func() {
		var req MessagesRequest
		Expect(req.Unmarshal([]byte(`{"model":"m",` + messages + `,"tool_choice":{"type":"any","disable_parallel_tool_use":"maybe"}}`))).To(
			MatchError("tool_choice.disable_parallel_tool_use must be a boolean"))
	})

	It("accepts tool_choice any without tools", func() {
		var req MessagesRequest
		Expect(req.Unmarshal([]byte(`{"model":"m","max_tokens":5,` + messages + `,"tool_choice":{"type":"any"}}`))).To(Succeed())
		Expect(req.Validate(nil)).To(BeNil())
	})

	DescribeTable("defaults a missing input_schema type to object, as vLLM does",
		func(schema string, expected string) {
			got := render(`{"model":"m",` + messages + `,"tools":[{"name":"f","input_schema":` + schema + `}]}`)
			Expect(string(got.Tools)).To(Equal(
				`[{"type":"function","function":{"name":"f","parameters":` + expected + `}}]`))
		},
		Entry("a schema without type", `{"properties":{"b":{},"a":{}}}`, `{"properties":{"b":{},"a":{}},"type":"object"}`),
		Entry("an empty schema", `{}`, `{"type":"object"}`),
		Entry("an empty schema with whitespace", `{ }`, `{"type":"object"}`),
		Entry("a schema with a type", `{"type":"string","enum":["a"]}`, `{"type":"string","enum":["a"]}`),
		Entry("a schema with a null type", `{"type":null}`, `{"type":null}`),
	)

	It("converts the tools to the chat form, keeping the input_schema key order", func() {
		got := render(`{"model":"m",` + messages + `,"tools":` + tools + `}`)
		Expect(string(got.Tools)).To(Equal(chatTools))
		Expect(got.ToolChoice).To(BeNil())
	})

	It("omits a missing description", func() {
		got := render(`{"model":"m",` + messages + `,"tools":[{"name":"f","input_schema":{"type":"object"}}]}`)
		Expect(string(got.Tools)).To(Equal(`[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]`))
	})

	DescribeTable("maps tool_choice as vLLM does",
		func(choice string, expected string) {
			got := render(`{"model":"m",` + messages + `,"tools":` + tools + `,"tool_choice":` + choice + `}`)
			Expect(string(got.Tools)).To(Equal(chatTools))
			Expect(got.ToolChoice).To(MatchJSON(expected))
		},
		Entry("auto", `{"type":"auto"}`, `"auto"`),
		Entry("any", `{"type":"any"}`, `"required"`),
		Entry("none", `{"type":"none"}`, `"none"`),
		Entry("tool", `{"type":"tool","name":"f"}`, `{"type":"function","function":{"name":"f"}}`),
	)

	It("passes neither when the request has none", func() {
		got := render(`{"model":"m",` + messages + `}`)
		Expect(got.Tools).To(BeNil())
		Expect(got.ToolChoice).To(BeNil())
	})
})

var _ = Describe("Messages rendering of the client's body", func() {
	const body = `{"model":"m","max_tokens":5,"system":"S","messages":[{"role":"user","content":"hi"}]}`
	chatMessages := []api.Message{
		{Role: "system", Content: api.ChatComplContent{Raw: "S"}},
		{Role: "user", Content: api.ChatComplContent{Raw: "hi"}},
	}

	It("renders a copy of the body with its chat conversion for render", func() {
		data := []byte(body)
		var req MessagesRenderRequest
		Expect(req.Unmarshal(data)).To(Succeed())
		copy(data, "XXXX")
		tk := &recordingTokenizer{}
		tokens, _, err := req.Render(tk, api.MMPayloadNone)
		Expect(err).NotTo(HaveOccurred())
		Expect(tokens).To(Equal([][]uint32{{7}}))
		Expect(string(tk.anthropic.Body)).To(Equal(body))
		Expect(tk.anthropic.Messages).To(Equal(chatMessages))
		Expect(tk.anthropic.CountTokens).To(BeFalse())
		Expect(tk.mmPayload).To(Equal(api.MMPayloadNone))
	})

	It("marks a count_tokens request", func() {
		var req MessagesCountTokensRequest
		Expect(req.Unmarshal([]byte(body))).To(Succeed())
		tk := &recordingTokenizer{}
		_, _, err := req.Render(tk, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(string(tk.anthropic.Body)).To(Equal(body))
		Expect(tk.anthropic.CountTokens).To(BeTrue())
	})

	It("renders the body for generation", func() {
		var req MessagesRequest
		Expect(req.Unmarshal([]byte(body))).To(Succeed())
		tk := &recordingTokenizer{}
		reqCtx := req.BuildRequestContext(&fakeRuntime{tokenizer: tk}, common.Channel[*ResponseInfo]{}, 0, func() {})
		Expect(reqCtx.Request()).To(BeIdenticalTo(&req.ChatCompletionsRequest))
		_, _, _, err := reqCtx.(*messagesReqCtx).encode()
		Expect(err).NotTo(HaveOccurred())
		Expect(tk.calls).To(Equal(1))
		Expect(string(tk.anthropic.Body)).To(Equal(body))
		Expect(tk.anthropic.Messages).To(Equal(chatMessages))
		Expect(tk.anthropic.CountTokens).To(BeFalse())
		Expect(tk.mmPayload).To(BeEmpty())
	})
})

var _ = Describe("Messages render and count_tokens body validation", func() {
	const messages = `"messages":[{"role":"user","content":"hi"}]`

	DescribeTable("render requires a positive max_tokens, as /v1/messages does",
		func(maxTokens string, expectedMsg string) {
			var req MessagesRenderRequest
			Expect(req.Unmarshal([]byte(`{"model":"m",` + messages + maxTokens + `}`))).To(Succeed())
			err := req.ValidateBody()
			if expectedMsg == "" {
				Expect(err).To(BeNil())
				return
			}
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(ContainSubstring(expectedMsg))
		},
		Entry("missing", ``, "max_tokens is required"),
		Entry("zero", `,"max_tokens":0`, common.InvalidMaxTokensErrMsg),
		Entry("negative", `,"max_tokens":-5`, common.InvalidMaxTokensErrMsg),
		Entry("positive", `,"max_tokens":10`, ""),
	)

	It("reports an empty messages array before a missing max_tokens", func() {
		var req MessagesRenderRequest
		Expect(req.Unmarshal([]byte(`{"model":"m","messages":[]}`))).To(Succeed())
		err := req.ValidateBody()
		Expect(err).NotTo(BeNil())
		Expect(err.Message).To(ContainSubstring("messages must not be empty"))
	})

	It("does not require max_tokens for count_tokens", func() {
		var req MessagesRequest
		Expect(req.Unmarshal([]byte(`{"model":"m",` + messages + `}`))).To(Succeed())
		Expect(req.ValidateBody()).To(BeNil())
	})
})

var _ = Describe("Messages forwarded prompt token ids", func() {
	const text = `[{"role":"user","content":"hi"}]`

	// unmarshal parses a body with forwarded ids, and whether the engine uses them.
	unmarshal := func(messages string, fields string, used bool) *MessagesRequest {
		req := &MessagesRequest{}
		req.SetUsesForwardedPromptTokenIDs(used)
		Expect(req.Unmarshal([]byte(`{"model":"m","max_tokens":5,"messages":` + messages +
			`,"kv_transfer_params":{"prompt_token_ids":[11,12]}` + fields + `}`))).To(Succeed())
		return req
	}

	encode := func(req *MessagesRequest) ([]uint32, int) {
		tk := &recordingTokenizer{}
		reqCtx := req.BuildRequestContext(&fakeRuntime{tokenizer: tk}, common.Channel[*ResponseInfo]{}, 0, func() {})
		tokens, _, _, err := reqCtx.(*messagesReqCtx).encode()
		Expect(err).NotTo(HaveOccurred())
		return tokens, tk.calls
	}

	It("uses the ids as the prompt without rendering", func() {
		req := unmarshal(text, "", true)
		Expect(req.Validate(&ToolsValidator{})).To(BeNil())
		tokens, renders := encode(req)
		Expect(tokens).To(Equal([]uint32{11, 12}))
		Expect(renders).To(BeZero())
	})

	It("renders the messages when the engine does not use the ids", func() {
		req := unmarshal(text, "", false)
		Expect(req.Validate(&ToolsValidator{})).To(BeNil())
		tokens, renders := encode(req)
		Expect(tokens).To(Equal([]uint32{7}))
		Expect(renders).To(Equal(1))
	})

	DescribeTable("ignores the ids only for the images vLLM's conversion keeps",
		func(messages string, fields string, ignored bool) {
			Expect(unmarshal(messages, fields, true).forwardedPrompt.ignored).To(Equal(ignored))
		},
		Entry("text", text, ``, false),
		Entry("echo and return_prompt_text, which the conversion drops", text,
			`,"echo":true,"return_prompt_text":true`, false),
		Entry("an image", `[{"role":"user","content":[{"type":"text","text":"hi"},`+
			`{"type":"image","source":{"type":"url","url":"u"}}]}]`, ``, true),
		Entry("an image of the assistant", `[{"role":"assistant","content":[`+
			`{"type":"image","source":{"type":"url","url":"u"}}]}]`, ``, true),
		Entry("an image in a system message", `[{"role":"system","content":[`+
			`{"type":"image","source":{"type":"url","url":"u"}}]}]`, ``, false),
		Entry("an image in a user's tool_result", `[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t",`+
			`"content":[{"type":"image","source":{"type":"url","url":"u"}}]}]}]`, ``, true),
		Entry("an image in an assistant's tool_result", `[{"role":"assistant","content":[{"type":"tool_result",`+
			`"tool_use_id":"t","content":[{"type":"image","source":{"type":"url","url":"u"}}]}]}]`, ``, false),
		Entry("a text tool_result", `[{"role":"user","content":[{"type":"tool_result","tool_use_id":"t",`+
			`"content":[{"type":"text","text":"ok"}]}]}]`, ``, false),
	)
})
