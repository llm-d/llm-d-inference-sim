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
	"encoding/json"
	"fmt"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

type reasoningRequest struct{ endpoint.Request }

func (reasoningRequest) GetRequestID() string { return "same-prompt" }

type reasoningRequestCtx struct{ endpoint.RequestContext }

func (reasoningRequestCtx) Request() endpoint.Request { return reasoningRequest{} }

type reasoningRespCtx struct {
	*cachedPromptRespCtx
	tokens    *api.Tokenized
	reasoning int
	sendUsage bool
}

func (r *reasoningRespCtx) RequestContext() endpoint.RequestContext { return reasoningRequestCtx{} }
func (r *reasoningRespCtx) ResponseTokens() *api.Tokenized          { return r.tokens }
func (r *reasoningRespCtx) ReasoningTokenCount() int                { return r.reasoning }
func (r *reasoningRespCtx) SendUsageData() bool                     { return r.sendUsage }
func (r *reasoningRespCtx) SendImage() bool                         { return false }
func (r *reasoningRespCtx) HasAudioOutput() bool                    { return false }

type reasoningTransport struct {
	fakeTransport
	field string
}

func (t reasoningTransport) ReasoningFieldName() string { return t.field }

var _ = Describe("chat completion reasoning usage", func() {
	DescribeTable("reports the emitted reasoning split for both engines",
		func(field string, reasoning int) {
			tokens := api.Tokenized{Strings: []string{"one", "two", "three", "four"}}
			contexts := []endpoint.ResponseContext{
				&reasoningRespCtx{cachedPromptRespCtx: &cachedPromptRespCtx{usage: api.Usage{
					PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}}, tokens: &tokens, reasoning: reasoning, sendUsage: true},
				&reasoningRespCtx{cachedPromptRespCtx: &cachedPromptRespCtx{usage: api.Usage{
					PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}}, tokens: &tokens, reasoning: reasoning, sendUsage: true},
			}
			builder := &chatComplHTTPRespBuilder{transport: reasoningTransport{field: field}}
			response := builder.createResponse(contexts, []api.Tokenized{tokens, tokens})
			data, err := json.Marshal(response)
			Expect(err).NotTo(HaveOccurred())
			var wire struct {
				Usage struct {
					PromptTokens            int `json:"prompt_tokens"`
					CompletionTokens        int `json:"completion_tokens"`
					CompletionTokensDetails struct {
						ReasoningTokens int `json:"reasoning_tokens"`
					} `json:"completion_tokens_details"`
				} `json:"usage"`
			}
			Expect(json.Unmarshal(data, &wire)).To(Succeed())
			Expect(wire.Usage.PromptTokens).To(Equal(3))
			Expect(wire.Usage.CompletionTokens).To(Equal(8))
			Expect(wire.Usage.CompletionTokensDetails.ReasoningTokens).To(Equal(reasoning * 2))
			Expect(string(data)).To(ContainSubstring(`"completion_tokens_details":{"reasoning_tokens":`))
			if reasoning > 0 {
				Expect(string(data)).To(ContainSubstring(`"` + field + `":"onetwo"`))
			}

			chunk := builder.createUsageChunk(contexts)
			Expect(chunk).NotTo(BeNil())
			chunkData, err := chunk.SSEBytes()
			Expect(err).NotTo(HaveOccurred())
			Expect(string(chunkData)).To(ContainSubstring(`"reasoning_tokens":`))
			Expect(string(chunkData)).To(ContainSubstring(`"completion_tokens":8`))
			Expect(string(chunkData)).To(ContainSubstring(fmt.Sprintf(`"reasoning_tokens":%d`, reasoning*2)))
		},
		Entry("vLLM without reasoning", api.ReasoningField, 0),
		Entry("vLLM with reasoning", api.ReasoningField, 2),
		Entry("SGLang without reasoning", api.ReasoningContentField, 0),
		Entry("SGLang with reasoning", api.ReasoningContentField, 2),
	)

	It("omits a final usage chunk when include_usage is disabled", func() {
		ctx := &reasoningRespCtx{cachedPromptRespCtx: &cachedPromptRespCtx{}, sendUsage: false}
		builder := &chatComplHTTPRespBuilder{}
		Expect(builder.createUsageChunk([]endpoint.ResponseContext{ctx})).To(BeNil())
	})
})
