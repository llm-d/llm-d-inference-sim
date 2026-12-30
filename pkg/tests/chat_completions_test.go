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

package tests

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/dataset"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
)

var _ = Describe("Simulator", forEachEngine(func() {

	DescribeTable("chat completions streaming",
		func(model string, mode string) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", model, "--mode", mode}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, true)
			stream := openaiclient.Chat.Completions.NewStreaming(ctx, params)
			defer func() {
				err := stream.Close()
				Expect(err).NotTo(HaveOccurred())
			}()
			tokens := []string{}
			role := ""
			var chunk openai.ChatCompletionChunk
			numberOfChunksWithUsage := 0
			for stream.Next() {
				chunk = stream.Current()
				for _, choice := range chunk.Choices {
					if choice.Delta.Role != "" {
						role = choice.Delta.Role
					} else if choice.FinishReason == "" {
						tokens = append(tokens, choice.Delta.Content)
					}
				}
				if chunk.Usage.CompletionTokens != 0 || chunk.Usage.PromptTokens != 0 || chunk.Usage.TotalTokens != 0 {
					numberOfChunksWithUsage++
				}
				Expect(string(chunk.Object)).To(Equal(api.ChatCompletionChunkObject))

				var rawChunk map[string]any
				Expect(json.Unmarshal([]byte(chunk.RawJSON()), &rawChunk)).To(Succeed())
				if choices, ok := rawChunk["choices"].([]any); ok && len(choices) > 0 {
					expectMatchedStop(choices[0].(map[string]any))
				}
			}

			Expect(numberOfChunksWithUsage).To(Equal(1))
			Expect(err).NotTo(HaveOccurred())
			Expect(chunk.Usage.PromptTokens).To(Equal(userMsgChatTokens))
			Expect(chunk.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(chunk.Usage.TotalTokens).To(Equal(chunk.Usage.PromptTokens + chunk.Usage.CompletionTokens))

			msg := strings.Join(tokens, "")
			if mode == common.ModeRandom {
				// in case of random mode ensure that the returned message could be output of the random text generator
				Expect(dataset.IsValidText(msg)).To(BeTrue())
			} else {
				// in case of echo mode check that the text is returned as-is
				Expect(msg).Should(Equal(testUserMessage))
			}
			Expect(role).Should(Equal("assistant"))
		},
		func(model string, mode string) string {
			return "model: " + model + " mode: " + mode
		},
		Entry(nil, common.TestModelName, common.ModeRandom),
		Entry(nil, common.TestModelName, common.ModeEcho),
		Entry(nil, common.QwenModelName, common.ModeEcho),
	)

	DescribeTable("chat completions streaming with stream-interval",
		func(args []string, expectedChunks int) {
			ctx := context.TODO()
			args = append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}, args...)
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, true)
			params.MaxCompletionTokens = openai.Int(10)
			stream := openaiclient.Chat.Completions.NewStreaming(ctx, params, option.WithJSONSet("ignore_eos", true))
			defer func() {
				Expect(stream.Close()).To(Succeed())
			}()
			contentChunks := 0
			var chunk openai.ChatCompletionChunk
			for stream.Next() {
				chunk = stream.Current()
				for _, choice := range chunk.Choices {
					if choice.Delta.Content != "" {
						contentChunks++
					}
				}
			}
			Expect(stream.Err()).NotTo(HaveOccurred())
			Expect(chunk.Usage.CompletionTokens).To(Equal(int64(10)))
			Expect(contentChunks).To(Equal(expectedChunks))
		},
		// the first token is sent alone, the remaining 9 are grouped by the interval
		Entry("default interval", []string{}, 10),
		Entry("interval 4", []string{"--stream-interval", "4"}, 4),
		Entry("interval 3", []string{"--stream-interval", "3"}, 4),
		Entry("interval larger than response", []string{"--stream-interval", "20"}, 2),
	)

	It("Should send logprobs per token in chat completions streaming with stream-interval", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--stream-interval", "4"}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, true)
		params.MaxCompletionTokens = openai.Int(10)
		params.Logprobs = openai.Bool(true)
		params.TopLogprobs = openai.Int(2)
		stream := openaiclient.Chat.Completions.NewStreaming(ctx, params, option.WithJSONSet("ignore_eos", true))
		defer func() {
			Expect(stream.Close()).To(Succeed())
		}()
		var lens []int
		for stream.Next() {
			for _, choice := range stream.Current().Choices {
				if choice.Delta.Content == "" {
					continue
				}
				var joined strings.Builder
				for _, lp := range choice.Logprobs.Content {
					joined.WriteString(lp.Token)
					Expect(lp.TopLogprobs).To(HaveLen(2))
				}
				Expect(joined.String()).To(Equal(choice.Delta.Content))
				lens = append(lens, len(choice.Logprobs.Content))
			}
		}
		Expect(stream.Err()).NotTo(HaveOccurred())
		Expect(lens).To(Equal([]int{1, 4, 4, 1}))
	})

	It("Should send length finish_reason chunk in chat completions streaming", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, true)
		params.MaxTokens = param.NewOpt(int64(1))
		stream := openaiclient.Chat.Completions.NewStreaming(ctx, params)
		defer func() {
			err := stream.Close()
			Expect(err).NotTo(HaveOccurred())
		}()

		var finishReason string
		for stream.Next() {
			for _, choice := range stream.Current().Choices {
				if choice.FinishReason != "" {
					finishReason = choice.FinishReason
				}
			}
		}
		Expect(stream.Err()).NotTo(HaveOccurred())
		Expect(finishReason).To(Equal(common.LengthFinishReason))
	})

	It("honors min_tokens and max_completion_tokens", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"min_tokens":6,"max_tokens":5,"max_completion_tokens":20}`,
			common.TestModelName, testUserMessage)
		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		var response map[string]any
		Expect(json.Unmarshal(body, &response)).To(Succeed())
		usage := response["usage"].(map[string]any)
		Expect(usage["completion_tokens"]).To(BeNumerically(">=", 6))
		Expect(usage["completion_tokens"]).To(BeNumerically("<=", 20))
	})

	DescribeTable("rejects invalid min_tokens",
		func(minTokens int, maxCompletionTokens int, contextWindow int, expectedMessage string) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			if contextWindow > 0 {
				args = append(args, engineFlag(common.FieldContextWindow), strconv.Itoa(contextWindow))
			}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"min_tokens":%d,"max_completion_tokens":%d}`,
				common.TestModelName, testUserMessage, minTokens, maxCompletionTokens)
			resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
			Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			Expect(string(body)).To(ContainSubstring(expectedMessage))
		},
		Entry("negative minimum", -1, 20, 0, "min_tokens must be greater than or equal to 0"),
		Entry("minimum above requested maximum", 21, 20, 0, "min_tokens must be less than or equal to max_tokens=20"),
		Entry("minimum above context-clamped maximum", 100, 1000, 100, "min_tokens must be less than or equal to max_tokens="),
	)

	It("does not alter echo responses for a valid min_tokens", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeEcho)
		Expect(err).NotTo(HaveOccurred())

		reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"min_tokens":1}`,
			common.TestModelName, testUserMessage)
		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		var response map[string]any
		Expect(json.Unmarshal(body, &response)).To(Succeed())
		choices := response["choices"].([]any)
		message := choices[0].(map[string]any)["message"].(map[string]any)
		Expect(message["content"]).To(Equal(testUserMessage))
	})

	It("pads the echoed last message to min_tokens when the full prompt is longer", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeEcho)
		Expect(err).NotTo(HaveOccurred())

		systemMessage := strings.Repeat("system message ", 20)
		minTokens := getTextPromptTokensCountForTestModel(testUserMessage) + 5
		reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"system","content":%q},{"role":"user","content":%q}],"min_tokens":%d}`,
			common.TestModelName, systemMessage, testUserMessage, minTokens)
		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		var response map[string]any
		Expect(json.Unmarshal(body, &response)).To(Succeed())
		usage := response["usage"].(map[string]any)
		Expect(usage["completion_tokens"]).To(BeNumerically("==", minTokens))
		choices := response["choices"].([]any)
		Expect(choices[0].(map[string]any)["finish_reason"]).To(Equal(common.StopFinishReason))
		content := choices[0].(map[string]any)["message"].(map[string]any)["content"].(string)
		Expect(content).To(HavePrefix(testUserMessage))
		Expect(dataset.IsValidText(strings.TrimPrefix(content, testUserMessage))).To(BeTrue())
	})

	DescribeTable("chat completions",
		func(model string, mode string, maxTokens int, maxCompletionTokens int) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", model, "--mode", mode}
			server, _, client, err := startServerHandle(ctx, mode, args, nil)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			numTokens := 0
			// if maxTokens and maxCompletionTokens are passed
			// maxCompletionTokens is used
			if maxTokens != 0 {
				params.MaxTokens = param.NewOpt(int64(maxTokens))
				numTokens = maxTokens
			}
			if maxCompletionTokens != 0 {
				params.MaxCompletionTokens = param.NewOpt(int64(maxCompletionTokens))
				numTokens = maxCompletionTokens
			}
			resp, err := openaiclient.Chat.Completions.New(ctx, params)

			if err != nil {
				var openaiError *openai.Error
				if errors.As(err, &openaiError) {
					if openaiError.StatusCode == 400 {
						errMsg, err := io.ReadAll(openaiError.Response.Body)
						Expect(err).NotTo(HaveOccurred())
						if strings.Contains(string(errMsg), common.InvalidMaxTokensErrMsg) {
							return
						}
					}
				}
			}
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			var rawResp map[string]any
			Expect(json.Unmarshal([]byte(resp.RawJSON()), &rawResp)).To(Succeed())
			expectMatchedStop(rawResp["choices"].([]any)[0].(map[string]any))

			Expect(resp.Usage.PromptTokens).To(Equal(userMsgChatTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			msg := resp.Choices[0].Message.Content
			Expect(msg).ShouldNot(BeEmpty())

			if mode == common.ModeEcho {
				if numTokens > 0 && int64(numTokens) < userMsgChatTokens {
					// the echo is longer than max_tokens, so it is truncated to it
					Expect(resp.Usage.CompletionTokens).To(Equal(int64(numTokens)))
					Expect(msg).ShouldNot(Equal(testUserMessage))
					Expect(rawResp["choices"].([]any)[0].(map[string]any)["finish_reason"]).To(Equal(common.LengthFinishReason))
				} else {
					// in case of echo mode check that the text is returned as-is
					Expect(msg).Should(Equal(testUserMessage))
				}
			} else {
				if numTokens > 0 {
					_, tokens, err := server.Context.Tokenizer.RenderText(msg)
					Expect(err).NotTo(HaveOccurred())
					Expect(int64(len(tokens))).Should(BeNumerically("<=", numTokens))
				} else {
					// in case of random mode ensure that the returned message could be output of the random text generator
					Expect(dataset.IsValidText(msg)).To(BeTrue())
				}
			}
		},
		func(model string, mode string, maxTokens int, maxCompletionTokens int) string {
			return fmt.Sprintf("model: %s mode: %s max_tokens: %d max_completion_tokens: %d",
				model, mode, maxTokens, maxCompletionTokens)
		},
		Entry(nil, common.TestModelName, common.ModeRandom, 2, 0),
		Entry(nil, common.TestModelName, common.ModeEcho, 2, 0),
		Entry(nil, common.TestModelName, common.ModeRandom, 1000, 0),
		Entry(nil, common.TestModelName, common.ModeEcho, 1000, 0),
		Entry(nil, common.TestModelName, common.ModeRandom, 1000, 2),
		Entry(nil, common.TestModelName, common.ModeEcho, 1000, 2),
		Entry(nil, common.TestModelName, common.ModeRandom, 0, 2),
		Entry(nil, common.TestModelName, common.ModeEcho, 0, 2),
		Entry(nil, common.TestModelName, common.ModeRandom, 0, 1000),
		Entry(nil, common.TestModelName, common.ModeEcho, 0, 1000),
		Entry(nil, common.TestModelName, common.ModeRandom, 0, 0),
		Entry(nil, common.TestModelName, common.ModeEcho, 0, 0),
		Entry(nil, common.TestModelName, common.ModeRandom, -1, 0),
		Entry(nil, common.TestModelName, common.ModeEcho, -1, 0),
		Entry(nil, common.TestModelName, common.ModeRandom, 0, -1),
		Entry(nil, common.QwenModelName, common.ModeEcho, 1000, 0),
		Entry(nil, common.QwenModelName, common.ModeRandom, 1000, 0),
	)

	DescribeTable("chat completions with n parameter",
		func(mode string, n int) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", mode, engineFlag(common.FieldConcurrency), "10"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)
			params.N = param.NewOpt(int64(n))
			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())

			// Exact number of choices must match n
			Expect(resp.Choices).To(HaveLen(n))
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			// Prompt tokens should be counted once, not n times
			Expect(resp.Usage.PromptTokens).To(Equal(userMsgChatTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			// Each choice must have valid content and a sequential index
			for i, choice := range resp.Choices {
				Expect(choice.Index).To(BeEquivalentTo(i))
				msg := choice.Message.Content
				Expect(msg).ShouldNot(BeEmpty())

				if mode == common.ModeEcho {
					Expect(msg).Should(Equal(testUserMessage))
				} else {
					Expect(dataset.IsValidText(msg)).To(BeTrue())
				}
			}
		},
		func(mode string, n int) string {
			return fmt.Sprintf("mode: %s n: %d", mode, n)
		},
		Entry(nil, common.ModeRandom, 1),
		Entry(nil, common.ModeEcho, 1),
		Entry(nil, common.ModeRandom, 3),
		Entry(nil, common.ModeEcho, 3),
		Entry(nil, common.ModeRandom, 5),
	)

	DescribeTable("chat completions streaming with n parameter",
		func(mode string, n int) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", mode, engineFlag(common.FieldConcurrency), "10"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, true)
			params.N = param.NewOpt(int64(n))
			stream := openaiclient.Chat.Completions.NewStreaming(ctx, params)
			defer func() {
				err := stream.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			tokensPerChoice := make(map[int64][]string)
			roles := make(map[int64]string)
			var chunk openai.ChatCompletionChunk
			numberOfChunksWithUsage := 0
			var streamCreated int64
			for stream.Next() {
				chunk = stream.Current()
				if streamCreated == 0 {
					streamCreated = chunk.Created
					Expect(streamCreated).To(BeNumerically(">", 0))
				}
				Expect(chunk.Created).To(Equal(streamCreated), "all choice and usage chunks must have the same created time")
				for _, choice := range chunk.Choices {
					if choice.Delta.Role != "" {
						roles[choice.Index] = choice.Delta.Role
					} else if choice.FinishReason == "" {
						tokensPerChoice[choice.Index] = append(tokensPerChoice[choice.Index], choice.Delta.Content)
					}
				}
				if chunk.Usage.CompletionTokens != 0 || chunk.Usage.PromptTokens != 0 || chunk.Usage.TotalTokens != 0 {
					numberOfChunksWithUsage++
				}
			}
			Expect(stream.Err()).NotTo(HaveOccurred())

			Expect(numberOfChunksWithUsage).To(Equal(1))
			// Prompt tokens counted once
			Expect(chunk.Usage.PromptTokens).To(Equal(userMsgChatTokens))
			Expect(chunk.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(chunk.Usage.TotalTokens).To(Equal(chunk.Usage.PromptTokens + chunk.Usage.CompletionTokens))

			// Exactly n choices must have been seen
			Expect(tokensPerChoice).To(HaveLen(n))
			for i := int64(0); i < int64(n); i++ {
				Expect(roles[i]).To(Equal("assistant"), "choice %d missing role", i)
				msg := strings.Join(tokensPerChoice[i], "")
				Expect(msg).ShouldNot(BeEmpty(), "choice %d has empty content", i)
				if mode == common.ModeEcho {
					Expect(msg).Should(Equal(testUserMessage))
				} else {
					Expect(dataset.IsValidText(msg)).To(BeTrue())
				}
			}
		},
		func(mode string, n int) string {
			return fmt.Sprintf("mode: %s n: %d", mode, n)
		},
		Entry(nil, common.ModeRandom, 1),
		Entry(nil, common.ModeEcho, 1),
		Entry(nil, common.ModeRandom, 3),
		Entry(nil, common.ModeEcho, 3),
	)

	// Compare the captured vLLM opening delta; require role and empty content on SGLang.
	DescribeTable("chat completions first stream chunk delta",
		func(n int, stream bool) {
			// First data frame of a streamed n=1 chat completion, captured from the vllm/vllm-openai:v0.34.0
			// image serving Qwen/Qwen3-0.6B. An n=2 capture from pip-installed vllm 0.34.0 at temperature 0.7
			// opened both choices with the same delta.
			const vllmFirstFrame = `{"id":"chatcmpl-a05eaed661903522","object":"chat.completion.chunk","created":1797013407,"model":"Qwen/Qwen3-0.6B","choices":[{"index":0,"delta":{"role":"assistant","content":""},"logprobs":null,"finish_reason":null}],"prompt_token_ids":null,"prompt_text":null}`
			var golden struct {
				Choices []struct {
					Delta map[string]any `json:"delta"`
				} `json:"choices"`
			}
			Expect(json.Unmarshal([]byte(vllmFirstFrame), &golden)).To(Succeed())
			wantFirstDelta := golden.Choices[0].Delta

			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho, engineFlag(common.FieldConcurrency), "10"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			// vLLM rejects n>1 with greedy sampling, so the request uses the n=2 capture's temperature.
			reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"n":%d,"stream":%t,"temperature":0.7}`,
				common.TestModelName, testUserMessage, n, stream)
			resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			if !stream {
				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				var response map[string]any
				Expect(json.Unmarshal(body, &response)).To(Succeed())
				choices, ok := response["choices"].([]any)
				Expect(ok).To(BeTrue(), "response: %s", body)
				Expect(choices).To(HaveLen(n))
				for _, c := range choices {
					choice, ok := c.(map[string]any)
					Expect(ok).To(BeTrue(), "response: %s", body)
					message, ok := choice["message"].(map[string]any)
					Expect(ok).To(BeTrue(), "response: %s", body)
					Expect(message).To(HaveKeyWithValue("role", "assistant"))
					Expect(message).To(HaveKeyWithValue("content", testUserMessage))
				}
				return
			}

			checkFirstChunkStream(resp.Body, n, wantFirstDelta, currentEngine == "sglang", testUserMessage)
		},
		func(n int, stream bool) string {
			return fmt.Sprintf("n: %d stream: %t", n, stream)
		},
		Entry(nil, 1, true),
		Entry(nil, 2, true),
		Entry(nil, 1, false),
	)

	It("echo mode with structured content blocks", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client),
			option.WithMaxRetries(0))

		params := openai.ChatCompletionNewParams{
			Messages: []openai.ChatCompletionMessageParamUnion{
				openai.UserMessage(
					[]openai.ChatCompletionContentPartUnionParam{
						openai.TextContentPart("Describe this"),
						openai.ImageContentPart(openai.ChatCompletionContentPartImageImageURLParam{
							URL: "https://example.com/img.png",
						}),
					},
				),
			},
			Model: common.TestModelName,
		}

		resp, err := openaiclient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.Choices).ShouldNot(BeEmpty())

		msg := resp.Choices[0].Message.Content
		Expect(msg).To(Equal("Describe this\nimage: https://example.com/img.png"))
	})

	It("echo mode with structured content blocks streaming", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client),
			option.WithMaxRetries(0))

		params := openai.ChatCompletionNewParams{
			Messages: []openai.ChatCompletionMessageParamUnion{
				openai.UserMessage(
					[]openai.ChatCompletionContentPartUnionParam{
						openai.TextContentPart("Describe this"),
						openai.ImageContentPart(openai.ChatCompletionContentPartImageImageURLParam{
							URL: "https://example.com/img.png",
						}),
					},
				),
			},
			Model:         common.TestModelName,
			StreamOptions: openai.ChatCompletionStreamOptionsParam{IncludeUsage: param.NewOpt(true)},
		}

		stream := openaiclient.Chat.Completions.NewStreaming(ctx, params)
		defer func() {
			err := stream.Close()
			Expect(err).NotTo(HaveOccurred())
		}()

		var tokens []string
		for stream.Next() {
			chunk := stream.Current()
			for _, choice := range chunk.Choices {
				if choice.Delta.Content != "" {
					tokens = append(tokens, choice.Delta.Content)
				}
			}
		}
		Expect(stream.Err()).NotTo(HaveOccurred())

		msg := strings.Join(tokens, "")
		Expect(msg).To(Equal("Describe this\nimage: https://example.com/img.png"))
	})

	It("Should accept audio_url content in chat completions request", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		reqBody := fmt.Sprintf(`{
			"model": "%s",
			"messages": [{
				"role": "user",
				"content": [
					{"type": "audio_url", "audio_url": {"url": "https://example.com/sample.flac"}}
				]
			}]
		}`, common.TestModelName)

		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()

		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())

		var respObj map[string]any
		Expect(json.Unmarshal(body, &respObj)).To(Succeed())

		choices := respObj["choices"].([]any)
		Expect(choices).NotTo(BeEmpty())
		message := choices[0].(map[string]any)["message"].(map[string]any)
		Expect(message["role"]).To(Equal("assistant"))
		Expect(message["content"]).NotTo(BeEmpty())

		usage := respObj["usage"].(map[string]any)
		Expect(usage["prompt_tokens"]).To(BeNumerically(">", 0))
		Expect(usage["completion_tokens"]).To(BeNumerically(">", 0))
	})

	It("chat completions with an empty messages array is rejected with 400", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		reqBody := fmt.Sprintf(`{"model": "%s", "messages": []}`, common.TestModelName)

		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()

		Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		Expect(string(body)).To(ContainSubstring("messages must not be empty"))
	})

	DescribeTable("streaming chat completions with logprobs",
		func(mode string, logprobs bool, topLogprobs int) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, true)
			params.Logprobs = param.NewOpt(logprobs)
			if logprobs && topLogprobs > 0 {
				params.TopLogprobs = param.NewOpt(int64(topLogprobs))
			}

			stream := openaiclient.Chat.Completions.NewStreaming(ctx, params)
			defer func() {
				err := stream.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			tokens := []string{}
			chunksWithLogprobs := 0

			for stream.Next() {
				chunk := stream.Current()
				for _, choice := range chunk.Choices {
					if choice.FinishReason == "" && choice.Delta.Content != "" {
						tokens = append(tokens, choice.Delta.Content)

						// Check logprobs in streaming chunks
						if logprobs && len(choice.Logprobs.Content) > 0 {
							chunksWithLogprobs++
							logprobContent := choice.Logprobs.Content[0]
							Expect(logprobContent.Token).To(Equal(choice.Delta.Content))
							Expect(logprobContent.Logprob).To(BeNumerically("<=", 0))

							// Without top_logprobs, vLLM returns no alternatives.
							Expect(logprobContent.TopLogprobs).To(HaveLen(topLogprobs))
							if topLogprobs > 0 {
								Expect(logprobContent.TopLogprobs[0].Token).To(Equal(choice.Delta.Content))
							}
						}
					}
				}
			}

			msg := strings.Join(tokens, "")
			if mode == common.ModeRandom {
				Expect(dataset.IsValidText(msg)).To(BeTrue())
			} else {
				Expect(msg).Should(Equal(testUserMessage))
			}

			if logprobs {
				Expect(chunksWithLogprobs).To(BeNumerically(">", 0), "Should have chunks with logprobs")
			} else {
				Expect(chunksWithLogprobs).To(Equal(0), "Should not have chunks with logprobs when not requested")
			}
		},
		func(mode string, logprobs bool, topLogprobs int) string {
			return fmt.Sprintf("mode: %s logprobs: %t top_logprobs: %d", mode, logprobs, topLogprobs)
		},
		Entry(nil, common.ModeEcho, true, 0),  // logprobs=true, default top_logprobs
		Entry(nil, common.ModeEcho, true, 2),  // logprobs=true, top_logprobs=2
		Entry(nil, common.ModeEcho, false, 0), // logprobs=false
	)

	DescribeTable("non-streaming chat completions with logprobs",
		func(mode string, logprobsParam interface{}) {
			ctx := context.TODO()
			server, _, client, err := startServerHandle(ctx, mode, nil, nil)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)
			if logprobsParam != nil {
				if logprobs, ok := logprobsParam.(bool); ok && logprobs {
					params.Logprobs = param.NewOpt(true)
					params.TopLogprobs = param.NewOpt(int64(2))
				}
			}
			chatResp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(chatResp.Choices).ShouldNot(BeEmpty())

			if logprobsParam != nil {
				Expect(chatResp.Choices[0].Logprobs.Content).NotTo(BeEmpty())
				_, tokens, err := server.Context.Tokenizer.RenderText(chatResp.Choices[0].Message.Content)
				Expect(err).NotTo(HaveOccurred())
				Expect(chatResp.Choices[0].Logprobs.Content).To(HaveLen(len(tokens)))
			} else {
				Expect(chatResp.Choices[0].Logprobs.Content).To(BeNil())
			}
		},
		func(mode string, logprobsParam interface{}) string {
			return fmt.Sprintf("mode: %s logprobs: %v", mode, logprobsParam)
		},
		Entry(nil, common.ModeEcho, true), // with logprobs
		Entry(nil, common.ModeEcho, nil),  // without logprobs
	)

	It("non-streaming chat completions with logprobs and no top_logprobs return no alternatives", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeEcho)
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)
		params.Logprobs = param.NewOpt(true)
		chatResp, err := openaiclient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())
		Expect(chatResp.Choices).ShouldNot(BeEmpty())

		content := chatResp.Choices[0].Logprobs.Content
		Expect(content).NotTo(BeEmpty())
		for _, lp := range content {
			Expect(lp.Logprob).To(BeNumerically("<=", 0))
			// vLLM and SGLang default top_logprobs to 0.
			Expect(lp.TopLogprobs).To(BeEmpty())
		}
	})

	Context("chat completions with image output (omni mode)", func() {
		const syntheticImagePrefix = "data:image/png;base64,"

		newOmniClient := func(client *http.Client) openai.Client {
			return openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client),
				option.WithMaxRetries(0))
		}

		omniParams := func() openai.ChatCompletionNewParams {
			return openai.ChatCompletionNewParams{
				Messages:  []openai.ChatCompletionMessageParamUnion{openai.UserMessage("hello")},
				Model:     common.TestModelName,
				MaxTokens: param.NewOpt(int64(5)),
			}
		}

		assertNoImage := func(ctx context.Context, openaiclient openai.Client, opts ...option.RequestOption) {
			resp, err := openaiclient.Chat.Completions.New(ctx, omniParams(), opts...)
			Expect(err).NotTo(HaveOccurred())
			var rawResp map[string]any
			Expect(json.Unmarshal([]byte(resp.RawJSON()), &rawResp)).To(Succeed())
			choices := rawResp["choices"].([]any)
			message := choices[0].(map[string]any)["message"].(map[string]any)
			_, isString := message["content"].(string)
			Expect(isString).To(BeTrue(), "expected plain string content, not image blocks")
		}

		assertImage := func(ctx context.Context, openaiclient openai.Client, opts ...option.RequestOption) {
			resp, err := openaiclient.Chat.Completions.New(ctx, omniParams(), opts...)
			Expect(err).NotTo(HaveOccurred())
			var rawResp map[string]any
			Expect(json.Unmarshal([]byte(resp.RawJSON()), &rawResp)).To(Succeed())
			choices := rawResp["choices"].([]any)
			message := choices[0].(map[string]any)["message"].(map[string]any)
			contentBlocks, isArray := message["content"].([]any)
			Expect(isArray).To(BeTrue(), "expected structured content array")
			Expect(contentBlocks).To(HaveLen(2))
			Expect(contentBlocks[1].(map[string]any)["type"]).To(Equal("image_url"))
		}

		It("Should include image content blocks in non-streaming response when omni + X-Send-Image: true", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient := newOmniClient(client)
			resp, err := openaiclient.Chat.Completions.New(ctx, omniParams(),
				option.WithHeader(communication.XSendImageHeader, "true"))
			Expect(err).NotTo(HaveOccurred())

			var rawResp map[string]any
			Expect(json.Unmarshal([]byte(resp.RawJSON()), &rawResp)).To(Succeed())

			choices := rawResp["choices"].([]any)
			message := choices[0].(map[string]any)["message"].(map[string]any)
			contentBlocks := message["content"].([]any)
			Expect(contentBlocks).To(HaveLen(2))

			textBlock := contentBlocks[0].(map[string]any)
			Expect(textBlock["type"]).To(Equal("text"))
			Expect(textBlock["text"]).NotTo(BeEmpty())

			imageBlock := contentBlocks[1].(map[string]any)
			Expect(imageBlock["type"]).To(Equal("image_url"))
			imageURL := imageBlock["image_url"].(map[string]any)
			Expect(imageURL["url"].(string)).To(HavePrefix(syntheticImagePrefix))
		})

		It("Should include image chunk in streaming response when omni + X-Send-Image: true", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient := newOmniClient(client)
			stream := openaiclient.Chat.Completions.NewStreaming(ctx, omniParams(),
				option.WithHeader(communication.XSendImageHeader, "true"))
			defer func() { Expect(stream.Close()).To(Succeed()) }()

			var imageChunk map[string]any
			for stream.Next() {
				var rawChunk map[string]any
				Expect(json.Unmarshal([]byte(stream.Current().RawJSON()), &rawChunk)).To(Succeed())
				if rawChunk["modality"] == "image" {
					imageChunk = rawChunk
				}
			}
			Expect(stream.Err()).NotTo(HaveOccurred())

			Expect(imageChunk).NotTo(BeNil(), "expected an image modality chunk in the stream")
			choices := imageChunk["choices"].([]any)
			delta := choices[0].(map[string]any)["delta"].(map[string]any)
			contentBlocks := delta["content"].([]any)
			Expect(contentBlocks).To(HaveLen(1))
			imageBlock := contentBlocks[0].(map[string]any)
			Expect(imageBlock["type"]).To(Equal("image_url"))
			imageURL := imageBlock["image_url"].(map[string]any)
			Expect(imageURL["url"].(string)).To(HavePrefix(syntheticImagePrefix))
		})

		It("Should use structured text blocks for token chunks in streaming when omni + X-Send-Image: true", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient := newOmniClient(client)
			stream := openaiclient.Chat.Completions.NewStreaming(ctx, omniParams(),
				option.WithHeader(communication.XSendImageHeader, "true"))
			defer func() { Expect(stream.Close()).To(Succeed()) }()

			var tokenChunks []map[string]any
			for stream.Next() {
				var rawChunk map[string]any
				Expect(json.Unmarshal([]byte(stream.Current().RawJSON()), &rawChunk)).To(Succeed())
				if rawChunk["modality"] == "image" {
					continue
				}
				choices, ok := rawChunk["choices"].([]any)
				if !ok || len(choices) == 0 {
					continue
				}
				delta := choices[0].(map[string]any)["delta"].(map[string]any)
				if _, isArray := delta["content"].([]any); isArray {
					tokenChunks = append(tokenChunks, rawChunk)
				}
			}
			Expect(stream.Err()).NotTo(HaveOccurred())

			Expect(tokenChunks).NotTo(BeEmpty(), "expected token chunks with structured content")
			for _, chunk := range tokenChunks {
				choices := chunk["choices"].([]any)
				delta := choices[0].(map[string]any)["delta"].(map[string]any)
				blocks := delta["content"].([]any)
				Expect(blocks).To(HaveLen(1))
				block := blocks[0].(map[string]any)
				Expect(block["type"]).To(Equal("text"))
				Expect(block["text"]).NotTo(BeEmpty())
			}
		})

		It("Should NOT include image when omni mode is disabled even with X-Send-Image: true", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			assertNoImage(ctx, newOmniClient(client), option.WithHeader(communication.XSendImageHeader, "true"))
		})

		It("Should NOT include image when X-Send-Image header is absent even in omni mode", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			assertNoImage(ctx, newOmniClient(client))
		})

		It("Should emit image in non-streaming response when omni + image-emission-rate 100, no header", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni", "--image-emission-rate", "100"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			assertImage(ctx, newOmniClient(client))
		})

		It("Should NOT emit image when omni + image-emission-rate 0, no header", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni", "--image-emission-rate", "0"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			assertNoImage(ctx, newOmniClient(client))
		})

		It("Should emit image via X-Send-Image header even when image-emission-rate is 0", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni", "--image-emission-rate", "0"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			assertImage(ctx, newOmniClient(client), option.WithHeader(communication.XSendImageHeader, "true"))
		})

		Context("with admin config update", func() {
			It("toggles image emission by updating image-emission-rate via /admin/config", func() {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni", "--image-emission-rate", "0"}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				openaiclient := newOmniClient(client)

				// rate=0: no image emitted without header.
				assertNoImage(ctx, openaiclient)

				// Enable 100%: image always emitted.
				resp := postAdminConfig(client, `{"image-emission-rate":100}`)
				Expect(resp.Body.Close()).To(Succeed())
				Expect(resp.StatusCode).To(Equal(http.StatusOK))
				assertImage(ctx, openaiclient)

				// Back to 0: no image again.
				resp = postAdminConfig(client, `{"image-emission-rate":0}`)
				Expect(resp.Body.Close()).To(Succeed())
				Expect(resp.StatusCode).To(Equal(http.StatusOK))
				assertNoImage(ctx, openaiclient)
			})

			It("rejects an out-of-range image-emission-rate", func() {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--omni"}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				resp := postAdminConfig(client, `{"image-emission-rate":101}`)
				defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
				Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
			})
		})
	})
}))

var _ = DescribeTable("first chunk stream check",
	func(stream string, wantErr string) {
		err := InterceptGomegaFailure(func() {
			checkFirstChunkStream(strings.NewReader(stream), 1, map[string]any{"role": "assistant", "content": ""}, false, "Hi")
		})
		if wantErr == "" {
			Expect(err).NotTo(HaveOccurred())
		} else {
			Expect(err).To(MatchError(ContainSubstring(wantErr)))
		}
	},
	Entry("accepts a well-formed stream",
		sseEvents(testOpener, testText, testFinish, "[DONE]"), ""),
	Entry("rejects a finish reason on the opener",
		sseEvents(strings.Replace(testOpener, `"finish_reason":null`, `"finish_reason":"stop"`, 1), testText, testFinish, "[DONE]"),
		"must not finish on the opener"),
	Entry("rejects an opener without finish_reason",
		sseEvents(strings.Replace(testOpener, `,"finish_reason":null`, "", 1), testText, testFinish, "[DONE]"),
		"missing finish_reason"),
	Entry("rejects wrong text",
		sseEvents(testOpener, strings.Replace(testText, "Hi", "Ho", 1), testFinish, "[DONE]"),
		"choice 0 echoed text"),
	Entry("rejects events without blank separators",
		"data: "+testOpener+"\ndata: "+testText+"\ndata: "+testFinish+"\ndata: [DONE]\n\n",
		"one data line"),
	Entry("rejects a second [DONE]",
		sseEvents(testOpener, testText, testFinish, "[DONE]", "[DONE]"),
		"early or repeated [DONE]"),
	Entry("rejects a trailing data:[DONE] without a space",
		sseEvents(testOpener, testText, testFinish, "[DONE]")+"data:[DONE]\n\n",
		"early or repeated [DONE]"),
	Entry("rejects several same-index choices in one event",
		sseEvents(`{"choices":[`+testChoice(testOpener)+`,`+testChoice(testText)+`,`+testChoice(testFinish)+`]}`, "[DONE]"),
		"one choice"),
	Entry("rejects a fractional index",
		sseEvents(testOpener, strings.Replace(testText, `"index":0`, `"index":0.5`, 1), testFinish, "[DONE]"),
		"index"),
	Entry("rejects an unterminated final event",
		strings.TrimSuffix(sseEvents(testOpener, testText, testFinish, "[DONE]"), "\n\n"),
		"blank line"),
)

const (
	testOpener = `{"choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`
	testText   = `{"choices":[{"index":0,"delta":{"content":"Hi"},"finish_reason":null}]}`
	testFinish = `{"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`
)

// sseEvents writes each payload as a "data: " line followed by a blank line, the framing the simulator uses.
func sseEvents(payloads ...string) string {
	var b strings.Builder
	for _, p := range payloads {
		b.WriteString("data: " + p + "\n\n")
	}
	return b.String()
}

// testChoice returns the single choice object of a one-choice frame.
func testChoice(frame string) string {
	return strings.TrimSuffix(strings.TrimPrefix(frame, `{"choices":[`), `]}`)
}

// checkFirstChunkStream reads a streamed chat completion as raw SSE and checks the events of each of the n choices
// in order: an opener matching wantFirstDelta (or carrying its keys when subset is set) with an explicit null finish
// reason, then text events that together equal wantText, then one {} event with finish reason "stop". The stream must
// use the simulator's framing: every event is one "data: " line followed by a blank line, carries one choice (no usage
// is requested), and the stream ends with exactly one [DONE] event.
func checkFirstChunkStream(body io.Reader, n int, wantFirstDelta map[string]any, subset bool, wantText string) {
	type event struct {
		delta  map[string]any
		finish any
	}
	raw, err := io.ReadAll(body)
	Expect(err).NotTo(HaveOccurred())
	Expect(string(raw)).To(HaveSuffix("\n\n"), "final event must end with a blank line")
	blocks := strings.Split(strings.TrimSuffix(string(raw), "\n\n"), "\n\n")
	events := make(map[int][]event)
	for i, block := range blocks {
		data, ok := strings.CutPrefix(block, "data: ")
		Expect(ok && !strings.Contains(data, "\n")).To(BeTrue(), "each event must be one data line: %q", block)
		if i == len(blocks)-1 {
			Expect(data).To(Equal("[DONE]"), "stream must end with one [DONE]")
			break
		}
		Expect(data).NotTo(Equal("[DONE]"), "early or repeated [DONE]")
		var frame struct {
			Choices []map[string]json.RawMessage `json:"choices"`
		}
		Expect(json.Unmarshal([]byte(data), &frame)).To(Succeed(), "event: %s", data)
		Expect(frame.Choices).To(HaveLen(1), "each event must carry one choice: %s", data)
		choice := frame.Choices[0]
		var index int
		Expect(json.Unmarshal(choice["index"], &index)).To(Succeed(), "index must be an integer: %s", data)
		Expect(index).To(BeNumerically(">=", 0), "index must not be negative: %s", data)
		var delta map[string]any
		Expect(json.Unmarshal(choice["delta"], &delta)).To(Succeed(), "event: %s", data)
		Expect(delta).NotTo(BeNil(), "missing delta: %s", data)
		finishRaw, ok := choice["finish_reason"]
		Expect(ok).To(BeTrue(), "missing finish_reason: %s", data)
		var finish any
		Expect(json.Unmarshal(finishRaw, &finish)).To(Succeed(), "event: %s", data)
		events[index] = append(events[index], event{delta: delta, finish: finish})
	}

	Expect(events).To(HaveLen(n))
	for i := 0; i < n; i++ {
		ev := events[i]
		Expect(len(ev)).To(BeNumerically(">=", 3), "choice %d needs an opener, text and a finish event: %v", i, ev)
		opener, text, last := ev[0], ev[1:len(ev)-1], ev[len(ev)-1]
		if subset {
			// No SGLang capture was taken, so only the keys this change adds are checked.
			for k, v := range wantFirstDelta {
				Expect(opener.delta).To(HaveKeyWithValue(k, v),
					"choice %d first delta must carry role and empty content", i)
			}
		} else {
			Expect(opener.delta).To(Equal(wantFirstDelta),
				"choice %d first delta must carry role and empty content", i)
		}
		Expect(opener.finish).To(BeNil(), "choice %d must not finish on the opener", i)
		var got strings.Builder
		for _, e := range text {
			Expect(e.finish).To(BeNil(), "choice %d finished before its last event", i)
			Expect(e.delta).NotTo(HaveKey("role"), "choice %d later event must not repeat role", i)
			content, ok := e.delta["content"].(string)
			Expect(ok && content != "").To(BeTrue(), "choice %d text event must carry text: %v", i, e.delta)
			got.WriteString(content)
		}
		Expect(got.String()).To(Equal(wantText), "choice %d echoed text", i)
		Expect(last.delta).To(BeEmpty(), "choice %d finish delta must be {}", i)
		Expect(last.finish).To(Equal("stop"), "choice %d must finish with stop", i)
	}
}
