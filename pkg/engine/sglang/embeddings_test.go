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
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

var _ = Describe("EmbeddingInputLimit", func() {
	DescribeTable("embeds every token of an input within the limit",
		func(contextLen int, tokenCount int) {
			limit, err := New().EmbeddingInputLimit(&api.EmbeddingRequest{}, contextLen)
			Expect(err).To(BeNil())

			kept, err := limit(tokenCount, false)
			Expect(err).To(BeNil())
			Expect(kept).To(Equal(tokenCount))
		},
		Entry("an input at the limit", 16, 10),
		Entry("the smallest context length that leaves room for an input", 7, 1),
		Entry("a context length that leaves no room for an input applies no limit", 6, 100),
	)

	DescribeTable("rejects an input one token over the limit",
		func(contextLen int, tokenCount int, expectedMessage string) {
			limit, err := New().EmbeddingInputLimit(&api.EmbeddingRequest{}, contextLen)
			Expect(err).To(BeNil())

			_, err = limit(tokenCount, false)
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Param).To(BeNil())
			Expect(err.Message).To(Equal(expectedMessage))
		},
		Entry("a context length of 16", 16, 11,
			"Input length (11 tokens) exceeds the maximum allowed length (10 tokens). "+
				"This model's maximum context length is 10 tokens on this server. "+
				"Use a shorter input or enable --allow-auto-truncate."),
		Entry("a context length of 7", 7, 2,
			"Input length (2 tokens) exceeds the maximum allowed length (1 tokens). "+
				"This model's maximum context length is 1 tokens on this server. "+
				"Use a shorter input or enable --allow-auto-truncate."),
	)
})
