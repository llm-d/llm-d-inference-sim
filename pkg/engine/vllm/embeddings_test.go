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
	"fmt"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

var _ = Describe("EmbeddingInputLimit with a context window of 4 tokens", func() {
	const window = 4

	request := func(truncate string) *api.EmbeddingRequest {
		return &api.EmbeddingRequest{TruncatePromptTokens: json.RawMessage(truncate)}
	}

	DescribeTable("returns the number of tokens to embed",
		func(truncate string, tokenCount int, expected int) {
			limit, err := Engine{}.EmbeddingInputLimit(request(truncate), window)
			Expect(err).To(BeNil())

			kept, err := limit(tokenCount, false)
			Expect(err).To(BeNil())
			Expect(kept).To(Equal(expected))
		},
		Entry("an input at the limit", "", 4, 4),
		Entry("a null value is no truncation", "null", 4, 4),
		Entry("-1 cuts to the window", "-1", 6, 4),
		Entry("the window size cuts to the window", "4", 6, 4),
		Entry("a smaller value cuts further", "2", 3, 2),
		Entry("a value above the input length keeps the input", "4", 2, 2),
	)

	DescribeTable("rejects the request for its truncate_prompt_tokens",
		func(truncate string, expectedParam string, expectedMessage string) {
			_, err := Engine{}.EmbeddingInputLimit(request(truncate), window)

			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Param).To(HaveValue(Equal(expectedParam)))
			Expect(err.Message).To(Equal(expectedMessage))
		},
		Entry("below -1", "-2", "body.truncate_prompt_tokens",
			"truncate_prompt_tokens must be an integer of at least -1, got -2."),
		Entry("not an integer", `"abc"`, "body.truncate_prompt_tokens",
			`truncate_prompt_tokens must be an integer of at least -1, got "abc".`),
		Entry("above the window", "5", "truncate_prompt_tokens",
			"truncate_prompt_tokens=5 cannot be greater than max_model_len = 4. "+
				"Please request a smaller truncation size. (parameter=truncate_prompt_tokens, value=5)"),
	)

	DescribeTable("rejects an input",
		func(truncate string, tokenCount int, isText bool, expectedMessage string) {
			limit, err := Engine{}.EmbeddingInputLimit(request(truncate), window)
			Expect(err).To(BeNil())

			_, err = limit(tokenCount, isText)
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(Equal(expectedMessage))
		},
		Entry("token ids one over the limit", "", 5, false, tooLongMessage("at least 5", 5)),
		Entry("token ids further over the limit", "", 6, false, tooLongMessage("6", 6)),
		Entry("text over the limit", "", 10, true, tooLongMessage("at least 5", 5)),
		Entry("an input that truncate_prompt_tokens cuts to nothing", "0", 3, false, "The decoder prompt cannot be empty"),
		Entry("an empty input", "", 0, false, "The decoder prompt cannot be empty"),
	)
})

func tooLongMessage(count string, value int) string {
	return fmt.Sprintf("This model's maximum context length is 4 tokens. However, your prompt contains %s input tokens, "+
		"which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. "+
		"(parameter=input_tokens, value=%d)", count, value)
}
