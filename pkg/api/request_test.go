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

package api

import (
	"encoding/json"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

const (
	model  = "test_model"
	prompt = "Hello, world!"
)

var _ = Describe("render requests", func() {
	It("creates a new text completions render request with correct fields", func() {
		req := NewTextCompletionsRenderRequest(model, prompt)

		Expect(req.Model()).To(Equal(model))
		Expect(req.Prompt).To(Equal(prompt))
		Expect(req.Endpoint()).To(Equal("/v1/completions"))
		Expect(req.IsMultiModal()).To(BeFalse())
	})

	It("creates a new chat completions render request with correct fields", func() {
		messages := []Message{
			{
				Role: RoleUser,
				Content: ChatComplContent{
					Raw: prompt,
				},
			},
		}
		req := NewChatCompletionsRenderRequest(model, messages, RenderTools{}, "")

		Expect(req.Model()).To(Equal(model))
		Expect(req.Messages).To(HaveLen(1))
		Expect(req.Endpoint()).To(Equal("/v1/chat/completions"))
	})
})

var _ = Describe("GetN", func() {
	It("returns 1 when N is nil", func() {
		req := &baseCompletionsRequest{}
		Expect(req.GetN()).To(Equal(1))
	})

	It("returns 1 when N is zero", func() {
		n := 0
		req := &baseCompletionsRequest{N: &n}
		Expect(req.GetN()).To(Equal(1))
	})

	It("returns 1 when N is negative", func() {
		n := -5
		req := &baseCompletionsRequest{N: &n}
		Expect(req.GetN()).To(Equal(1))
	})

	It("returns the value when N is positive", func() {
		n := 3
		req := &baseCompletionsRequest{N: &n}
		Expect(req.GetN()).To(Equal(3))
	})

	It("unmarshals n from JSON", func() {
		jsonData := []byte(`{"n": 5, "prompt": "test"}`)
		var req TextCompletionsParsedRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).NotTo(HaveOccurred())
		Expect(req.GetN()).To(Equal(5))
	})

	It("unmarshals n from chat completions JSON", func() {
		jsonData := []byte(`{"n": 3, "model": "test", "messages": [{"role": "user", "content": "hi"}]}`)
		var req ChatCompletionsRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).NotTo(HaveOccurred())
		Expect(req.GetN()).To(Equal(3))
	})

	It("defaults to 1 when n is absent from JSON", func() {
		jsonData := []byte(`{"model": "test", "messages": [{"role": "user", "content": "hi"}]}`)
		var req ChatCompletionsRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).NotTo(HaveOccurred())
		Expect(req.GetN()).To(Equal(1))
	})
})

var _ = Describe("Message PlainText", func() {
	Context("role:tool message with ToolCallID", func() {
		It("includes tool_call_id in the role prefix when includeRole is true", func() {
			msg := Message{
				Role:       "tool",
				ToolCallID: "call_abc123",
				Content:    ChatComplContent{Raw: "sunny"},
			}
			Expect(msg.PlainText(true)).To(Equal("tool(call_abc123): sunny"))
		})

		It("omits the role prefix when includeRole is false", func() {
			msg := Message{
				Role:       "tool",
				ToolCallID: "call_abc123",
				Content:    ChatComplContent{Raw: "sunny"},
			}
			Expect(msg.PlainText(false)).To(Equal("sunny"))
		})
	})

	Context("assistant message with ToolCalls", func() {
		It("appends each tool call as [name(args)] when includeRole is true", func() {
			funcName := "get_weather"
			msg := Message{
				Role: RoleAssistant,
				ToolCalls: []ToolCall{
					{
						ID:   "call_xyz",
						Type: "function",
						Function: FunctionCall{
							Name:      &funcName,
							Arguments: `{"location":"NYC"}`,
						},
					},
				},
			}
			Expect(msg.PlainText(true)).To(Equal(`assistant: [get_weather({"location":"NYC"})]`))
		})
	})

	Context("JSON roundtrip", func() {
		It("marshals and unmarshals tool_call_id", func() {
			msg := Message{
				Role:       "tool",
				ToolCallID: "call_abc123",
				Content:    ChatComplContent{Raw: "result"},
			}
			data, err := json.Marshal(msg)
			Expect(err).NotTo(HaveOccurred())
			Expect(string(data)).To(ContainSubstring(`"tool_call_id":"call_abc123"`))

			var got Message
			Expect(json.Unmarshal(data, &got)).To(Succeed())
			Expect(got.ToolCallID).To(Equal("call_abc123"))
		})

		It("deserializes tool_call_id from a chat completions request message", func() {
			jsonData := []byte(`{"role":"tool","tool_call_id":"call_abc123","content":"result"}`)
			var msg Message
			Expect(json.Unmarshal(jsonData, &msg)).To(Succeed())
			Expect(msg.ToolCallID).To(Equal("call_abc123"))
			Expect(msg.Content.Raw).To(Equal("result"))
		})
	})
})

var _ = Describe("TextCompletionsParsedRequest prompt", func() {
	Context("UnmarshalJSON", func() {
		It("should unmarshal a string prompt as a one-element slice", func() {
			jsonData := []byte(`{"prompt": "Hello, world!"}`)
			var req TextCompletionsParsedRequest
			err := json.Unmarshal(jsonData, &req)
			Expect(err).NotTo(HaveOccurred())
			Expect(req.Prompt).To(Equal([]PromptInput{{Text: "Hello, world!"}}))
		})

		It("should unmarshal an array prompt", func() {
			jsonData := []byte(`{"prompt": ["Hello", "world"]}`)
			var req TextCompletionsParsedRequest
			err := json.Unmarshal(jsonData, &req)
			Expect(err).NotTo(HaveOccurred())
			Expect(req.Prompt).To(Equal([]PromptInput{{Text: "Hello"}, {Text: "world"}}))
		})

		It("should return error for invalid prompt type", func() {
			jsonData := []byte(`{"prompt": 123}`)
			var req TextCompletionsParsedRequest
			err := json.Unmarshal(jsonData, &req)
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("prompt must be a string, an array of strings, an array of token ids, or an array of arrays of token ids"))
		})

		It("should leave Prompt nil when the field is absent or null", func() {
			var req TextCompletionsParsedRequest
			Expect(json.Unmarshal([]byte(`{}`), &req)).To(Succeed())
			Expect(req.Prompt).To(BeNil())

			req = TextCompletionsParsedRequest{}
			Expect(json.Unmarshal([]byte(`{"prompt": null}`), &req)).To(Succeed())
			Expect(req.Prompt).To(BeNil())
		})
	})
})

var _ = Describe("InputContent UnmarshalJSON", func() {
	It("should unmarshal input_text content", func() {
		jsonData := []byte(`{"type": "input_text", "text": "hello"}`)
		var content InputContent
		err := json.Unmarshal(jsonData, &content)
		Expect(err).NotTo(HaveOccurred())
		Expect(content.Type).To(Equal(ResponsesInputText))
		Expect(content.Text).To(Equal("hello"))
	})

	It("should unmarshal input_image content", func() {
		jsonData := []byte(`{"type": "input_image", "image_url": "https://example.com/img.png"}`)
		var content InputContent
		err := json.Unmarshal(jsonData, &content)
		Expect(err).NotTo(HaveOccurred())
		Expect(content.Type).To(Equal(ResponsesInputImage))
		Expect(content.ImageURL).To(Equal("https://example.com/img.png"))
	})

	It("should unmarshal input_audio content", func() {
		jsonData := []byte(`{"type": "input_audio", "data": "base64audiodata", "format": "wav"}`)
		var content InputContent
		err := json.Unmarshal(jsonData, &content)
		Expect(err).NotTo(HaveOccurred())
		Expect(content.Type).To(Equal(ResponsesInputAudio))
		Expect(content.AudioData).To(Equal("base64audiodata"))
		Expect(content.AudioFormat).To(Equal("wav"))
	})

	It("should reject unsupported content type", func() {
		jsonData := []byte(`{"type": "input_video", "url": "http://example.com/v.mp4"}`)
		var content InputContent
		err := json.Unmarshal(jsonData, &content)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("unsupported input content type"))
	})

	It("should default to input_text when type is empty", func() {
		jsonData := []byte(`{"text": "hello"}`)
		var content InputContent
		err := json.Unmarshal(jsonData, &content)
		Expect(err).NotTo(HaveOccurred())
		Expect(content.Type).To(Equal(ResponsesInputText))
		Expect(content.Text).To(Equal("hello"))
	})
})

var _ = Describe("ResponsesRequest UnmarshalJSON with content types", func() {
	It("should unmarshal request with text input", func() {
		jsonData := []byte(`{"model":"m","input":"hello"}`)
		var req ResponsesRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).NotTo(HaveOccurred())
		Expect(req.Input).To(HaveLen(1))
		msg := req.Input[0].(*InputMessage)
		Expect(msg.Content).To(HaveLen(1))
		Expect(msg.Content[0].Type).To(Equal(ResponsesInputText))
		Expect(msg.Content[0].Text).To(Equal("hello"))
	})

	It("should unmarshal request with mixed image and text content", func() {
		jsonData := []byte(`{
			"model": "m",
			"input": [{
				"role": "user",
				"content": [
					{"type": "input_text", "text": "Describe this image"},
					{"type": "input_image", "image_url": "https://example.com/cat.jpg"}
				]
			}]
		}`)
		var req ResponsesRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).NotTo(HaveOccurred())
		Expect(req.Input).To(HaveLen(1))
		msg := req.Input[0].(*InputMessage)
		Expect(msg.Content).To(HaveLen(2))
		Expect(msg.Content[0].Type).To(Equal(ResponsesInputText))
		Expect(msg.Content[0].Text).To(Equal("Describe this image"))
		Expect(msg.Content[1].Type).To(Equal(ResponsesInputImage))
		Expect(msg.Content[1].ImageURL).To(Equal("https://example.com/cat.jpg"))
	})

	It("should unmarshal request with audio content", func() {
		jsonData := []byte(`{
			"model": "m",
			"input": [{
				"role": "user",
				"content": [
					{"type": "input_text", "text": "Transcribe this audio"},
					{"type": "input_audio", "data": "base64encodedaudio", "format": "mp3"}
				]
			}]
		}`)
		var req ResponsesRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).NotTo(HaveOccurred())
		Expect(req.Input).To(HaveLen(1))
		msg := req.Input[0].(*InputMessage)
		Expect(msg.Content).To(HaveLen(2))
		Expect(msg.Content[0].Type).To(Equal(ResponsesInputText))
		Expect(msg.Content[1].Type).To(Equal(ResponsesInputAudio))
		Expect(msg.Content[1].AudioData).To(Equal("base64encodedaudio"))
		Expect(msg.Content[1].AudioFormat).To(Equal("mp3"))
	})

	It("should unmarshal request with image, audio, and text content combined", func() {
		jsonData := []byte(`{
			"model": "m",
			"input": [{
				"role": "user",
				"content": [
					{"type": "input_text", "text": "What do you see and hear?"},
					{"type": "input_image", "image_url": "https://example.com/photo.png"},
					{"type": "input_audio", "data": "audiobase64", "format": "wav"}
				]
			}]
		}`)
		var req ResponsesRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).NotTo(HaveOccurred())
		msg := req.Input[0].(*InputMessage)
		Expect(msg.Content).To(HaveLen(3))
		Expect(msg.Content[0].Type).To(Equal(ResponsesInputText))
		Expect(msg.Content[1].Type).To(Equal(ResponsesInputImage))
		Expect(msg.Content[2].Type).To(Equal(ResponsesInputAudio))
	})
})

var _ = Describe("InputMessage PlainText with content types", func() {
	It("should include image URL in plain text", func() {
		msg := &InputMessage{
			Role: RoleUser,
			Content: []InputContent{
				{Type: ResponsesInputText, Text: "Look at this"},
				{Type: ResponsesInputImage, ImageURL: "https://example.com/cat.jpg"},
			},
		}
		text := msg.PlainText(false)
		Expect(text).To(Equal("Look at this\nimage: https://example.com/cat.jpg"))
	})

	It("should include audio format in plain text", func() {
		msg := &InputMessage{
			Role: RoleUser,
			Content: []InputContent{
				{Type: ResponsesInputText, Text: "Listen to this"},
				{Type: ResponsesInputAudio, AudioData: "base64data", AudioFormat: "wav"},
			},
		}
		text := msg.PlainText(false)
		Expect(text).To(Equal("Listen to this\naudio: wav"))
	})

	It("should include role when requested", func() {
		msg := &InputMessage{
			Role: RoleUser,
			Content: []InputContent{
				{Type: ResponsesInputText, Text: "hello"},
				{Type: ResponsesInputImage, ImageURL: "https://example.com/img.png"},
			},
		}
		text := msg.PlainText(true)
		Expect(text).To(Equal("user: hello\nimage: https://example.com/img.png"))
	})
})

var _ = Describe("ResponsesRequest tools and function call input", func() {

	DescribeTable("coerces parallel_tool_calls using the upstream boolean forms",
		func(values []string, expected bool) {
			for _, value := range values {
				var req ResponsesRequest
				body := []byte(`{"input":"hello","parallel_tool_calls":` + value + `}`)
				Expect(json.Unmarshal(body, &req)).To(Succeed(), "parallel_tool_calls: %s", value)
				Expect(req.ParallelToolCalls).To(HaveValue(Equal(expected)), "parallel_tool_calls: %s", value)
			}
		},
		Entry("false", []string{`false`, `0`, `-0.0`, `"0"`, `"f"`, `"FALSE"`, `"n"`, `"no"`, `"off"`}, false),
		Entry("true", []string{`true`, `1`, `1.0`, `1e0`, `"1"`, `"t"`, `"true"`, `"Y"`, `"yes"`, `"ON"`}, true),
	)

	DescribeTable("clears parallel_tool_calls on a reused request",
		func(body string) {
			var req ResponsesRequest
			Expect(json.Unmarshal([]byte(`{"input":"hello","parallel_tool_calls":false}`), &req)).To(Succeed())
			Expect(json.Unmarshal([]byte(body), &req)).To(Succeed())
			Expect(req.ParallelToolCalls).To(BeNil())
		},
		Entry("when omitted", `{"input":"hello"}`),
		Entry("when null", `{"input":"hello","parallel_tool_calls":null}`),
	)

	It("unmarshals flat function tools and tool_choice", func() {
		jsonData := []byte(`{
			"model": "m",
			"input": "hello",
			"tool_choice": "auto",
			"tools": [{
				"type": "function",
				"name": "get_weather",
				"description": "Get weather",
				"parameters": {
					"type": "object",
					"properties": {"city": {"type": "string"}},
					"required": ["city"]
				}
			}]
		}`)
		var req ResponsesRequest
		Expect(json.Unmarshal(jsonData, &req)).To(Succeed())
		Expect(req.Tools).To(HaveLen(1))
		Expect(req.Tools[0].Type).To(Equal("function"))
		Expect(req.Tools[0].Function.Name).To(Equal("get_weather"))
		Expect(req.Tools[0].Function.Parameters["type"]).To(Equal("object"))
		Expect(req.GetTools()).To(HaveLen(1))
	})

	It("clears echoed tools when reusing a request", func() {
		var req ResponsesRequest
		var resp ResponsesResponse
		Expect(json.Unmarshal([]byte(`{"input":"hello","tools":[{"name":"lookup","parameters":{"type":"object"},"strict":true}]}`), &req)).To(Succeed())
		Expect(req.Tools).To(HaveLen(1))
		tool := req.Tools[0]
		resp.SetToolSettings(&req)
		Expect(json.Marshal(resp.Tools)).To(MatchJSON(`[{"type":"function","name":"lookup","parameters":{"type":"object"},"strict":true}]`))

		Expect(json.Unmarshal([]byte(`{"input":"another request"}`), &req)).To(Succeed())
		resp.SetToolSettings(&req)
		Expect(json.Marshal(resp.Tools)).To(MatchJSON(`[]`))

		req.Tools = []Tool{tool}
		resp.SetToolSettings(&req)
		Expect(json.Marshal(resp.Tools)).To(MatchJSON(`[{"type":"function","name":"lookup","parameters":{"type":"object"}}]`))
	})

	It("unmarshals function_call and function_call_output input items", func() {
		jsonData := []byte(`{
			"model": "m",
			"input": [
				{"type": "message", "role": "user", "content": "weather?"},
				{
					"type": "function_call",
					"id": "fc_1",
					"call_id": "call_1",
					"name": "get_weather",
					"arguments": "{\"city\":\"Paris\"}",
					"status": "completed"
				},
				{
					"type": "function_call_output",
					"call_id": "call_1",
					"output": "sunny"
				}
			]
		}`)
		var req ResponsesRequest
		Expect(json.Unmarshal(jsonData, &req)).To(Succeed())
		Expect(req.Input).To(HaveLen(3))
		_, okMsg := req.Input[0].(*InputMessage)
		Expect(okMsg).To(BeTrue())
		fc, okFC := req.Input[1].(*InputFunctionCall)
		Expect(okFC).To(BeTrue())
		Expect(fc.CallID).To(Equal("call_1"))
		Expect(fc.Name).To(Equal("get_weather"))
		out, okOut := req.Input[2].(*InputFunctionCallOutput)
		Expect(okOut).To(BeTrue())
		Expect(out.Output).To(Equal("sunny"))
		Expect(HasFunctionCallOutput(req.Input)).To(BeTrue())
	})

	It("rejects unknown input item types", func() {
		jsonData := []byte(`{
			"model": "m",
			"input": [{"type": "reasoning", "id": "rs_1"}]
		}`)
		var req ResponsesRequest
		Expect(json.Unmarshal(jsonData, &req)).To(HaveOccurred())
	})

	It("rejects nested non-function tool types", func() {
		jsonData := []byte(`{
			"model": "m",
			"input": "hello",
			"tools": [{
				"type": "custom",
				"function": {
					"name": "get_weather",
					"description": "Get weather",
					"parameters": {"type": "object", "properties": {}}
				}
			}]
		}`)
		var req ResponsesRequest
		err := json.Unmarshal(jsonData, &req)
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring(`unsupported tool type "custom"`))
	})
})

var _ = Describe("MessagesRequest system", func() {
	systemMessage := func(body string) Message {
		var req MessagesRequest
		Expect(json.Unmarshal([]byte(body), &req)).To(Succeed())
		msgs := req.ToChatCompletionsRequest().Messages
		Expect(msgs).NotTo(BeEmpty())
		Expect(msgs[0].Role).To(Equal("system"))
		return msgs[0]
	}

	It("should accept a string", func() {
		msg := systemMessage(`{"system":"be brief","messages":[{"role":"user","content":"hi"}]}`)
		Expect(msg.Content.Raw).To(Equal("be brief"))
	})

	It("should accept text blocks and join their text as vLLM does", func() {
		msg := systemMessage(`{"system":[{"type":"text","text":"be "},` +
			`{"type":"text","text":"brief","cache_control":{"type":"ephemeral"}}],` +
			`"messages":[{"role":"user","content":"hi"}]}`)
		Expect(msg.Content.Raw).To(Equal("be brief"))
	})

	It("should drop text blocks holding Claude Code's billing header, as vLLM does", func() {
		msg := systemMessage(`{"system":[{"type":"text","text":"x-anthropic-billing-header: cch=1a2b;"},` +
			`{"type":"text","text":"be brief"}],"messages":[{"role":"user","content":"hi"}]}`)
		Expect(msg.Content.Raw).To(Equal("be brief"))
	})

	It("should omit the system message when only a billing header block is given", func() {
		var req MessagesRequest
		Expect(json.Unmarshal([]byte(`{"system":[{"type":"text","text":"x-anthropic-billing-header: cch=1a2b;"}],`+
			`"messages":[{"role":"user","content":"hi"}]}`), &req)).To(Succeed())
		msgs := req.ToChatCompletionsRequest().Messages
		Expect(msgs).To(HaveLen(1))
		Expect(msgs[0].Role).To(Equal("user"))
	})

	It("should keep a string system prompt that starts with the billing header", func() {
		msg := systemMessage(`{"system":"x-anthropic-billing-header: cch=1a2b;","messages":[{"role":"user","content":"hi"}]}`)
		Expect(msg.Content.Raw).To(Equal("x-anthropic-billing-header: cch=1a2b;"))
	})

	It("should drop the billing header from a system message in string form", func() {
		var req MessagesRequest
		Expect(json.Unmarshal([]byte(`{"messages":[{"role":"system","content":"x-anthropic-billing-header: cch=1a2b;"},`+
			`{"role":"user","content":"hi"}]}`), &req)).To(Succeed())
		msgs := req.ToChatCompletionsRequest().Messages
		Expect(msgs).To(HaveLen(1))
		Expect(msgs[0].Role).To(Equal("user"))
	})

	It("should drop billing header blocks from a system message and join the rest", func() {
		msg := systemMessage(`{"messages":[{"role":"system","content":[` +
			`{"type":"text","text":"x-anthropic-billing-header: cch=1a2b;"},` +
			`{"type":"text","text":"be "},{"type":"text","text":"brief"}]},` +
			`{"role":"user","content":"hi"}]}`)
		Expect(msg.Content.Raw).To(Equal("be brief"))
	})

	It("should omit the system message when no block has text", func() {
		var req MessagesRequest
		Expect(json.Unmarshal([]byte(`{"system":[],"messages":[{"role":"user","content":"hi"}]}`), &req)).To(Succeed())
		msgs := req.ToChatCompletionsRequest().Messages
		Expect(msgs).To(HaveLen(1))
		Expect(msgs[0].Role).To(Equal("user"))
	})
})

var _ = Describe("MessagesRequest tool_result", func() {
	convertAs := func(role, content string) []Message {
		var req MessagesRequest
		Expect(json.Unmarshal([]byte(`{"messages":[{"role":"`+role+`","content":[`+content+`]}]}`), &req)).To(Succeed())
		return req.ToChatCompletionsRequest().Messages
	}
	convert := func(content string) []Message { return convertAs(RoleUser, content) }
	image := func(url string) ChatComplContentBlock {
		return ChatComplContentBlock{Type: "image_url", ImageURL: &ChatComplURLBlock{Url: url}}
	}
	text := ChatComplContent{Structured: []ChatComplContentBlock{{Type: ContentTypeText, Text: "next"}}}

	It("should come before the rest of the user message", func() {
		msgs := convert(`{"type":"tool_result","tool_use_id":"t1","content":"Sunny"},` +
			`{"type":"tool_result","tool_use_id":"t2","content":[{"type":"text","text":"7C"}]},` +
			`{"type":"text","text":"next"}`)
		Expect(msgs).To(Equal([]Message{
			{Role: "tool", ToolCallID: "t1", Content: ChatComplContent{Raw: "Sunny"}},
			{Role: "tool", ToolCallID: "t2", Content: ChatComplContent{Raw: "7C"}},
			{Role: RoleUser, Content: text},
		}))
	})

	It("should keep its images in a user message after the tool message", func() {
		msgs := convert(`{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a cat"},` +
			`{"type":"image","source":{"type":"base64","media_type":"image/png","data":"aGk="}},` +
			`{"type":"image","source":{"type":"url","url":"https://example.com/cat.png"}}]},` +
			`{"type":"text","text":"next"}`)
		Expect(msgs).To(Equal([]Message{
			{Role: "tool", ToolCallID: "t1", Content: ChatComplContent{Raw: "a cat"}},
			{Role: RoleUser, Content: ChatComplContent{Structured: []ChatComplContentBlock{
				image("data:image/png;base64,aGk="), image("https://example.com/cat.png")}}},
			{Role: RoleUser, Content: text},
		}))
	})

	It("should skip an image without a URL", func() {
		msgs := convert(`{"type":"tool_result","tool_use_id":"t1","content":[{"type":"image","source":{"type":"url"}}]}`)
		Expect(msgs).To(Equal([]Message{{Role: "tool", ToolCallID: "t1"}}))
	})

	It("should stay behind the tool call of the same assistant message", func() {
		msgs := convertAs("assistant", `{"type":"tool_use","id":"t1","name":"f","input":{}},`+
			`{"type":"tool_result","tool_use_id":"t1","content":"Sunny"}`)
		Expect(msgs).To(HaveLen(2))
		Expect(msgs[0].ToolCalls).To(HaveLen(1))
		Expect(msgs[1]).To(Equal(Message{Role: "tool", ToolCallID: "t1", Content: ChatComplContent{Raw: "Sunny"}}))
	})
})
