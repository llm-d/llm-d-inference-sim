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

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// The simulator runs in echo mode here, so the generated text of a choice is
// its prompt. The echo request field then shows as the prompt sent twice.
var _ = Describe("text completions echo", func() {
	newRequest := func(body string) (*endpoint.TextCompletionsParsedRequest, *Communication) {
		req := &endpoint.TextCompletionsParsedRequest{}
		Expect(req.Unmarshal([]byte(body))).To(Succeed())
		return req, &Communication{logger: klog.Background(), transport: fakeTransport{}}
	}

	nonStream := func(body string) api.TextCompletionsResponse {
		req, c := newRequest(body)
		ctx := context.Background()
		numChoices, _, respChan, topErr, _ := newRunningSim(ctx).HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())

		httpCtx := &fasthttp.RequestCtx{}
		c.sendNonStream(httpCtx, *respChan, &textComplHTTPRespBuilder{transport: c.transport}, numChoices)
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))

		var resp api.TextCompletionsResponse
		Expect(json.Unmarshal(httpCtx.Response.Body(), &resp)).To(Succeed())
		return resp
	}

	// stream returns the text of each chunk per choice index and the final usage.
	stream := func(body string) (map[int][]string, *api.Usage) {
		req, c := newRequest(body)
		ctx := context.Background()
		numChoices, _, respChan, topErr, _ := newRunningSim(ctx).HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		first := <-respChan.Channel

		httpCtx := &fasthttp.RequestCtx{}
		c.sendStream(httpCtx, *respChan, &textComplHTTPRespBuilder{transport: c.transport}, numChoices, first, nil, func() {})
		raw, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())

		texts := map[int][]string{}
		var usage *api.Usage
		for _, frame := range strings.Split(string(raw), "\n\n") {
			data, found := strings.CutPrefix(frame, "data: ")
			if !found || data == "[DONE]" {
				continue
			}
			var chunk api.TextCompletionsResponse
			Expect(json.Unmarshal([]byte(data), &chunk)).To(Succeed())
			for _, choice := range chunk.Choices {
				idx := choice.Index
				texts[idx] = append(texts[idx], choice.Text)
			}
			if len(chunk.Choices) == 0 {
				usage = chunk.Usage
			}
		}
		return texts, usage
	}

	// body is a request for two prompts with two choices each, plus extra fields.
	body := func(extra string) string {
		return fmt.Sprintf(`{"model":%q,"prompt":["alpha","beta"],"n":2%s}`, common.TestModelName, extra)
	}

	It("prepends the prompt to the text of every choice", func() {
		resp := nonStream(body(`,"echo":true`))
		Expect(resp.Choices).To(HaveLen(4))
		for i, want := range []string{"alphaalpha", "alphaalpha", "betabeta", "betabeta"} {
			Expect(resp.Choices[i].Text).To(Equal(want), fmt.Sprintf("choice %d", i))
		}
	})

	It("returns only the prompt for each choice when echo is true and max_tokens is zero", func() {
		resp := nonStream(body(`,"echo":true,"max_tokens":0,"return_token_ids":true`))
		Expect(resp.Choices).To(HaveLen(4))
		for i, prompt := range []string{"alpha", "alpha", "beta", "beta"} {
			Expect(resp.Choices[i].Text).To(Equal(prompt))
			Expect(resp.Choices[i].TokenIDs).To(BeEmpty())
		}
		Expect(resp.Usage.CompletionTokens).To(BeZero())
		Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens))
	})

	It("streams each prompt once with no generated tokens for a zero-token echo", func() {
		texts, usage := stream(body(`,"echo":true,"max_tokens":0,"stream":true,"stream_options":{"include_usage":true}`))
		Expect(texts).To(HaveLen(4))
		for i, prompt := range []string{"alpha", "alpha", "beta", "beta"} {
			Expect(strings.Join(texts[i], "")).To(Equal(prompt))
		}
		Expect(usage).NotTo(BeNil())
		Expect(usage.CompletionTokens).To(BeZero())
		Expect(usage.TotalTokens).To(Equal(usage.PromptTokens))
	})

	It("rejects zero without echo and negative limits even with echo", func() {
		for _, extra := range []string{`,"max_tokens":0`, `,"max_tokens":0,"echo":false`, `,"max_tokens":-1,"echo":true`} {
			req, _ := newRequest(body(extra))
			err := req.Validate(nil)
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(err.Message).To(Equal(common.InvalidMaxTokensErrMsg))
		}
	})

	It("leaves the usage unchanged", func() {
		withEcho := nonStream(body(`,"echo":true`))
		without := nonStream(body(``))
		Expect(withEcho.Usage).To(Equal(without.Usage))
	})

	It("does not prepend the prompt when echo is false or absent", func() {
		for _, extra := range []string{``, `,"echo":false`, `,"echo":null`} {
			resp := nonStream(body(extra))
			Expect(resp.Choices).To(HaveLen(4))
			for i, want := range []string{"alpha", "alpha", "beta", "beta"} {
				Expect(resp.Choices[i].Text).To(Equal(want), fmt.Sprintf("choice %d, extra %q", i, extra))
			}
		}
	})

	It("streams the prompt once in the first chunk of every choice", func() {
		texts, usage := stream(body(`,"echo":true,"stream":true,"stream_options":{"include_usage":true}`))
		Expect(texts).To(HaveLen(4))
		for i, prompt := range []string{"alpha", "alpha", "beta", "beta"} {
			Expect(texts[i][0]).To(HavePrefix(prompt))
			Expect(strings.Join(texts[i], "")).To(Equal(prompt + prompt))
		}

		_, usageWithoutEcho := stream(body(`,"stream":true,"stream_options":{"include_usage":true}`))
		Expect(usage).To(Equal(usageWithoutEcho))
	})
})

var _ = Describe("echo padding", func() {
	var c *Communication

	BeforeEach(func() {
		sim := newRunningSim(context.Background())
		DeferCleanup(func() {
			Eventually(sim.OpenRequests).Should(BeZero())
			sim.Stop()
		})
		c = New(klog.Background(), sim, &sim.Context)
		c.transport = fakeTransport{}
	})

	DescribeTable("returns chat text and logprobs matching the output token ids",
		func(prompt, extra string, stream bool, wantTokens int, wantReason string) {
			if stream {
				extra += `,"stream":true,"stream_options":{"include_usage":true}`
			}
			ctx := &fasthttp.RequestCtx{}
			ctx.Request.SetRequestURI("/v1/chat/completions")
			ctx.Request.SetBodyString(fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],`+
				`"max_tokens":8,"return_token_ids":true,"logprobs":true%s}`, common.TestModelName, prompt, extra))
			c.HandleChatCompletions(ctx)
			Expect(ctx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))

			var text strings.Builder
			var ids []uint32
			var logprobs []api.LogprobsContent
			var finishReason *string
			var usage *api.Usage
			if stream {
				for line := range strings.SplitSeq(string(ctx.Response.Body()), "\n") {
					data, ok := strings.CutPrefix(line, api.SSEDataPrefix)
					if !ok || data == api.SSEDoneMarker {
						continue
					}
					var chunk api.ChatCompletionsRespChunk
					Expect(json.Unmarshal([]byte(data), &chunk)).To(Succeed())
					usage = chunk.Usage
					for _, choice := range chunk.Choices {
						text.WriteString(choice.Delta.Content.Raw)
						ids = append(ids, choice.TokenIDs...)
						if choice.Logprobs != nil {
							logprobs = append(logprobs, choice.Logprobs.Content...)
						}
						finishReason = choice.FinishReason
					}
				}
			} else {
				var resp api.ChatCompletionsResponse
				Expect(json.Unmarshal(ctx.Response.Body(), &resp)).To(Succeed())
				Expect(resp.Choices).To(HaveLen(1))
				choice := resp.Choices[0]
				usage, finishReason = resp.Usage, choice.FinishReason
				text.WriteString(choice.Message.Content.Raw)
				ids = choice.TokenIDs
				if choice.Logprobs != nil {
					logprobs = choice.Logprobs.Content
				}
			}

			Expect(finishReason).To(HaveValue(Equal(wantReason)))
			Expect(usage).NotTo(BeNil())
			Expect(usage.CompletionTokens).To(Equal(wantTokens))
			Expect(usage.TotalTokens).To(Equal(usage.PromptTokens + wantTokens))
			Expect(ids).To(HaveLen(wantTokens))
			decoded, err := c.runtime.GetTokenizer().Detokenize(ids)
			Expect(err).NotTo(HaveOccurred())
			if wantTokens > 0 {
				Expect(decoded).NotTo(BeEmpty())
			}
			Expect(text.String()).To(Equal(decoded))
			Expect(text.String()).To(HavePrefix(prompt))
			Expect(logprobs).To(HaveLen(wantTokens))
			for i, lp := range logprobs {
				token, err := c.runtime.GetTokenizer().Detokenize(ids[i : i+1])
				Expect(err).NotTo(HaveOccurred())
				Expect(lp.Token).To(Equal(token))
			}
		},
		Entry("pads an empty message to min_tokens", "", `,"min_tokens":4`, false, 4, common.StopFinishReason),
		Entry("streams padding for an empty message", "", `,"min_tokens":4`, true, 4, common.StopFinishReason),
		Entry("pads to max_tokens with ignore_eos", "", `,"ignore_eos":true`, false, 8, common.LengthFinishReason),
		Entry("streams padding to max_tokens with ignore_eos", "", `,"ignore_eos":true`, true, 8, common.LengthFinishReason),
		Entry("leaves an empty message unpadded by default", "", "", false, 0, common.StopFinishReason),
		Entry("streams an empty message without padding", "", "", true, 0, common.StopFinishReason),
		Entry("keeps the text before the padding", "hello", `,"min_tokens":4`, false, 4, common.StopFinishReason),
		Entry("streams the text before the padding", "hello", `,"min_tokens":4`, true, 4, common.StopFinishReason),
	)

	DescribeTable("keeps token-id prompts free of text when padded", func(ids []uint32) {
		resp, err := NewInferenceServer(c).Generate(context.Background(), &vllmpb.GenerateRequest{
			Prompt:   &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: ids}},
			Stopping: &vllmpb.StoppingCriteria{MaxNewTokens: 4, IgnoreEos: true},
		})
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.GetOutputs().GetTokenIds()).To(HaveLen(4))
		Expect(resp.GetOutputs().GetText()).To(BeEmpty())
	},
		Entry("empty", []uint32{}),
		Entry("non-empty", []uint32{1, 2}),
	)
})
