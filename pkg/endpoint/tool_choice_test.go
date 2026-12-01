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
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
)

var _ = Describe("named tool_choice validation", func() {
	const notInTools = "The tool `get_time` specified in `tool_choice` does not match any of the specified `tools`"
	const toolsNotSet = "When using `tool_choice`, `tools` must be set."
	const weatherTool = `[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{}}}}]`

	DescribeTable("chat completions",
		func(fields string, wantErr string) {
			req := &ChatCompletionsRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]` + fields + `}`))).To(Succeed())
			validator, verr := NewToolsValidator()
			Expect(verr).NotTo(HaveOccurred())
			err := req.Validate(validator)
			if wantErr == "" {
				Expect(err).To(BeNil())
				return
			}
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(Equal(wantErr))
			Expect(err.Param).To(HaveValue(Equal("tool_choice")))
		},
		Entry("accepts a named tool that is in tools",
			`,"tools":`+weatherTool+`,"tool_choice":{"type":"function","function":{"name":"get_weather"}}`, ""),
		Entry("rejects a named tool that is not in tools",
			`,"tools":`+weatherTool+`,"tool_choice":{"type":"function","function":{"name":"get_time"}}`, notInTools),
		Entry("rejects a named tool with an empty tools array",
			`,"tools":[],"tool_choice":{"type":"function","function":{"name":"get_time"}}`, toolsNotSet),
		Entry("rejects a named tool with tools omitted",
			`,"tool_choice":{"type":"function","function":{"name":"get_time"}}`, toolsNotSet),
		Entry("accepts auto", `,"tools":`+weatherTool+`,"tool_choice":"auto"`, ""),
		Entry("accepts required", `,"tools":`+weatherTool+`,"tool_choice":"required"`, ""),
		Entry("accepts no tool_choice", `,"tools":`+weatherTool, ""),
		Entry("accepts none with tools omitted", `,"tool_choice":"none"`, ""),
	)

	const invalidFunction = "Invalid value for `function`: `None` in `tool_choice`! " +
		"Correct usage: `{\"type\": \"function\", \"function\": {\"name\": \"my_function\"}}`"
	const custom = `,"tool_choice":{"type":"custom","custom":{"name":"get_weather"}}`
	const allowedTools = `,"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto",` +
		`"tools":[{"type":"function","function":{"name":"get_weather"}}]}}`
	const flatFunction = `,"tool_choice":{"type":"function","name":"get_weather"}`
	const unknownString = `,"tool_choice":"banana"`
	const invalidString = "Invalid value for `tool_choice`: banana! " +
		`Only named tools, "none", "auto" or "required" are supported.`

	DescribeTable("chat completions rejects Responses API tool_choice shapes",
		func(fields string, wantErr string, wantParam string) {
			req := &ChatCompletionsRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]` + fields + `}`))).To(Succeed())
			validator, verr := NewToolsValidator()
			Expect(verr).NotTo(HaveOccurred())
			err := req.Validate(validator)
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(Equal(wantErr))
			Expect(err.Param).To(HaveValue(Equal(wantParam)))
		},
		Entry("custom with tools", `,"tools":`+weatherTool+custom, invalidFunction, "tool_choice.function"),
		Entry("allowed_tools with tools", `,"tools":`+weatherTool+allowedTools, invalidFunction, "tool_choice.function"),
		Entry("custom with tools omitted", custom, toolsNotSet, "tool_choice"),
		Entry("allowed_tools with an empty tools array", `,"tools":[]`+allowedTools, toolsNotSet, "tool_choice"),
		Entry("the flat function shape with tools", `,"tools":`+weatherTool+flatFunction, invalidFunction, "tool_choice.function"),
		Entry("the flat function shape naming a tool not in tools",
			`,"tools":`+weatherTool+`,"tool_choice":{"type":"function","name":"get_time"}`, invalidFunction, "tool_choice.function"),
		Entry("the flat function shape with tools omitted", flatFunction, toolsNotSet, "tool_choice"),
		Entry("an unknown string with tools", `,"tools":`+weatherTool+unknownString, invalidString, "tool_choice"),
		Entry("an unknown string with tools omitted", unknownString, toolsNotSet, "tool_choice"),
		Entry("an unknown string before an invalid n", `,"n":0,"tools":`+weatherTool+unknownString, invalidString, "tool_choice"),
	)

	It("leaves custom and allowed_tools to the Responses API", func() {
		const responsesTool = `,"tools":[{"type":"function","name":"get_weather","parameters":{"type":"object","properties":{}}}]`
		validator, verr := NewToolsValidator()
		Expect(verr).NotTo(HaveOccurred())
		for _, choice := range []string{
			`{"type":"custom","custom":{"name":"get_weather"}}`,
			`{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","name":"get_weather"}]}}`,
		} {
			req := &ResponsesRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"m","input":"hi"` + responsesTool + `,"tool_choice":` + choice + `}`))).To(Succeed())
			Expect(req.Validate(validator)).To(BeNil(), choice)
		}
	})

	DescribeTable("chat completions render",
		func(fields string, wantErr string, wantParam string) {
			req := &ChatCompletionsRenderRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]` + fields + `}`))).To(Succeed())
			err := req.ValidateBody()
			if wantErr == "" {
				Expect(err).To(BeNil())
				return
			}
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(Equal(wantErr))
			if wantParam == "" {
				Expect(err.Param).To(BeNil())
			} else {
				Expect(err.Param).To(HaveValue(Equal(wantParam)))
			}
		},
		Entry("rejects a named tool that is not in tools",
			`,"tools":`+weatherTool+`,"tool_choice":{"type":"function","function":{"name":"get_time"}}`, notInTools, "tool_choice"),
		Entry("rejects a named tool with tools omitted",
			`,"tool_choice":{"type":"function","function":{"name":"get_time"}}`, toolsNotSet, "tool_choice"),
		Entry("rejects required with tools omitted", `,"tool_choice":"required"`, toolsNotSet, "tool_choice"),
		Entry("rejects required with an empty tools array", `,"tools":[],"tool_choice":"required"`, toolsNotSet, "tool_choice"),
		Entry("rejects custom with tools", `,"tools":`+weatherTool+custom, invalidFunction, "tool_choice.function"),
		Entry("rejects the flat function shape", `,"tools":`+weatherTool+flatFunction, invalidFunction, "tool_choice.function"),
		Entry("rejects an unknown string", `,"tools":`+weatherTool+unknownString, invalidString, "tool_choice"),
		Entry("rejects an unknown string before an invalid n",
			`,"n":0,"tools":`+weatherTool+unknownString, invalidString, "tool_choice"),
		Entry("rejects n of 0", `,"n":0`, "n must be at least 1", ""),
		Entry("rejects max_tokens of 0", `,"max_tokens":0`, common.InvalidMaxTokensErrMsg, ""),
		Entry("rejects a negative min_tokens", `,"min_tokens":-1`, "min_tokens must be greater than or equal to 0, got -1.", ""),
		Entry("accepts a named tool that is in tools",
			`,"tools":`+weatherTool+`,"tool_choice":{"type":"function","function":{"name":"get_weather"}}`, "", ""),
		// the streaming rule for remote decode is the simulator's own; vLLM's render route does not apply it
		Entry("accepts streaming with do_remote_decode", `,"stream":true,"kv_transfer_params":{"do_remote_decode":true}`, "", ""),
	)

	DescribeTable("chat completions render after rendering",
		func(fields string, promptTokens int, wantErr string) {
			req := &ChatCompletionsRenderRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]` + fields + `}`))).To(Succeed())
			err := req.ValidateRendered([][]uint32{make([]uint32, promptTokens)}, 100)
			if wantErr == "" {
				Expect(err).To(BeNil())
				return
			}
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(Equal(wantErr))
		},
		Entry("rejects min_tokens above max_tokens", `,"max_tokens":4,"min_tokens":8`, 3,
			"min_tokens must be less than or equal to max_tokens=4, got 8."),
		Entry("rejects min_tokens above the room left in the context window", `,"min_tokens":98`, 3,
			"min_tokens must be less than or equal to max_tokens=97, got 98."),
		Entry("accepts min_tokens equal to the room left in the context window", `,"min_tokens":97`, 3, ""),
		Entry("rejects a prompt that fills the context window", "", 100,
			"This model's maximum context length is 100 tokens. However, you requested 100 tokens in the messages. "+
				"Please reduce the length of the messages"),
	)
})
