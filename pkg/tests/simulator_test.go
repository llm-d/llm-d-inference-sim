/*
Copyright 2025 The llm-d-inference-sim Authors.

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
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
)

// The features here are vLLM's own: encoder-only mode, the KV cache and its
// events, and the Mooncake bootstrap query. The simulator behavior that no
// engine decides lives in simulator_core_test.go, which runs under each
// registered engine.
var _ = Describe("Simulator", withEngine(vllmEngine, func() {

	DescribeTable("mm encoder only",
		func(model string, mode string, maxTokens int) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", model, "--mm-encoder-only", "--mm-processor-kwargs", "args",
				"--ec-transfer-config", "cfg", "--enforce-eager", "--no-enable-prefix-caching"}
			server, _, client, err := startServerHandle(ctx, mode, args, nil)
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client),
				option.WithMaxRetries(0))

			params := openai.ChatCompletionNewParams{
				Messages: []openai.ChatCompletionMessageParamUnion{
					openai.UserMessage(
						[]openai.ChatCompletionContentPartUnionParam{
							{
								OfImageURL: &openai.ChatCompletionContentPartImageParam{
									ImageURL: openai.ChatCompletionContentPartImageImageURLParam{
										URL: hostImagesURL + "/llmd.png",
									},
								},
							},
						},
					),
				},
				Model:     model,
				MaxTokens: param.NewOpt(int64(maxTokens)),
			}

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			Expect(resp.Usage.CompletionTokens).To(BeNumerically("<=", maxTokens))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			msg := resp.Choices[0].Message.Content
			Expect(msg).ShouldNot(BeEmpty())
			for _, t := range msg {
				Expect(t).To(Equal('!'))
			}
			_, tokens, err := server.Context.Tokenizer.RenderText(msg)
			Expect(err).NotTo(HaveOccurred())
			Expect(int64(len(tokens))).Should(BeNumerically("<=", maxTokens))
		},
		func(model string, mode string, maxTokens int) string {
			return fmt.Sprintf("model: %s max_tokens: %d",
				model, maxTokens)
		},
		Entry(nil, common.TestModelName, common.ModeEcho, 1),
		Entry(nil, common.QwenModelName, common.ModeRandom, 1),
		Entry(nil, common.TestModelName, common.ModeRandom, 10),
		Entry(nil, common.QwenModelName, common.ModeEcho, 10),
	)

	It("Should return ec_transfer_params on chat completions in MMEncoderOnly mode when messages contain images", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mm-encoder-only",
			"--mm-processor-kwargs", "args", "--ec-transfer-config", "cfg",
			"--enforce-eager", "--no-enable-prefix-caching"}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		reqBody := fmt.Sprintf(`{
				"model": "%s",
				"messages": [
					{"role": "user", "content": [
						{"type": "text", "text": "describe"},
						{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
						{"type": "image_url", "image_url": {"url": "https://example.com/b.png"}}
					]}
				],
				"max_tokens": 1
			}`, common.TestModelName)

		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			err := resp.Body.Close()
			Expect(err).NotTo(HaveOccurred())
		}()

		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())

		var chatResp api.ChatCompletionsResponse
		Expect(json.Unmarshal(body, &chatResp)).To(Succeed())
		Expect(chatResp.Choices).To(HaveLen(1))
		Expect(chatResp.ECTransferParams).To(HaveLen(2))
		for _, params := range chatResp.ECTransferParams {
			Expect(params.PeerHost).NotTo(BeEmpty())
			Expect(params.PeerPort).To(BeNumerically(">", 0))
			Expect(params.SizeBytes).To(BeNumerically(">", 0))
			Expect(params.NixlAgentData).NotTo(BeEmpty())
		}
	})

	It("Should not return ec_transfer_params on chat completions when no images in request", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mm-encoder-only",
			"--mm-processor-kwargs", "args", "--ec-transfer-config", "cfg",
			"--enforce-eager", "--no-enable-prefix-caching"}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		reqBody := fmt.Sprintf(`{
				"model": "%s",
				"messages": [{"role": "user", "content": "hi"}],
				"max_tokens": 1
			}`, common.TestModelName)

		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			err := resp.Body.Close()
			Expect(err).NotTo(HaveOccurred())
		}()

		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())

		var chatResp api.ChatCompletionsResponse
		Expect(json.Unmarshal(body, &chatResp)).To(Succeed())
		Expect(chatResp.ECTransferParams).To(BeNil())
	})

	Context("cache hit threshold", func() {
		type completionRequestParams struct {
			Prompt            string   `json:"prompt"`
			Model             string   `json:"model"`
			MaxTokens         int      `json:"max_tokens"`
			CacheHitThreshold *float64 `json:"cache_hit_threshold,omitempty"`
			Stream            bool     `json:"stream,omitempty"`
			N                 int      `json:"n,omitempty"`
		}

		createCompletionRequest := func(params completionRequestParams) *http.Request {
			reqBodyBytes, err := json.Marshal(params)
			Expect(err).NotTo(HaveOccurred())

			req, err := http.NewRequest("POST", "http://localhost/v1/completions", strings.NewReader(string(reqBodyBytes)))
			Expect(err).NotTo(HaveOccurred())
			req.Header.Set("Content-Type", "application/json")

			return req
		}

		setupKVCacheServer := func(enableKVCache bool, globalThreshold *float64, model string) *http.Client {
			ctx := context.TODO()

			args := []string{"cmd", "--model", model, "--mode", common.ModeEcho}

			if enableKVCache {
				args = append(args, "--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8")
			}
			if globalThreshold != nil {
				args = append(args, "--global-cache-hit-threshold", fmt.Sprintf("%f", *globalThreshold))
			}
			client, err := startServerWithArgsAndEnv(ctx, common.ModeEcho, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			return client
		}

		populateCache := func(client *http.Client) {
			req1 := createCompletionRequest(completionRequestParams{
				Prompt:    prompt1,
				Model:     common.QwenModelName,
				MaxTokens: 1000,
			})
			resp1, err := client.Do(req1)
			Expect(err).NotTo(HaveOccurred())
			err = resp1.Body.Close()
			Expect(err).NotTo(HaveOccurred())
		}

		testCacheHitThreshold := func(secondPrompt string, cacheHitThreshold float64, expectCacheThresholdFinishReason bool, checkImmediateResponse bool) {
			client := setupKVCacheServer(true, nil, common.QwenModelName)

			populateCache(client)

			// Second request: test cache hit threshold
			req2 := createCompletionRequest(completionRequestParams{
				Prompt:            secondPrompt,
				Model:             common.QwenModelName,
				MaxTokens:         1000,
				CacheHitThreshold: &cacheHitThreshold,
			})
			var startTime time.Time
			if checkImmediateResponse {
				startTime = time.Now()
			}
			resp2, err := client.Do(req2)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp2.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			if checkImmediateResponse {
				elapsed := time.Since(startTime)
				Expect(elapsed).To(BeNumerically("<", 100*time.Millisecond), "Response should be immediate")
			}

			Expect(resp2.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp2.Body)
			Expect(err).NotTo(HaveOccurred())

			var completionResp map[string]interface{}
			err = json.Unmarshal(body, &completionResp)
			Expect(err).NotTo(HaveOccurred())

			choices := completionResp["choices"].([]interface{})
			Expect(choices).To(HaveLen(1))
			firstChoice := choices[0].(map[string]interface{})

			if expectCacheThresholdFinishReason {
				Expect(firstChoice["finish_reason"]).To(Equal(common.CacheThresholdFinishReason))

				// Verify response is empty (no tokens generated)
				text := firstChoice["text"].(string)
				Expect(text).To(BeEmpty())

				// Verify usage data
				usage := completionResp["usage"].(map[string]interface{})
				Expect(usage["completion_tokens"]).To(Equal(float64(0)))
				Expect(usage["prompt_tokens"]).To(BeNumerically(">", 0))
			} else {
				// Should have normal finish reason, not cache_threshold. max_tokens is set
				// well above the prompt length, so echo mode returns it unmodified and
				// finishes with "stop" rather than "length".
				finishReason := firstChoice["finish_reason"].(string)
				Expect(finishReason).To(Equal(common.StopFinishReason))

				// Should have generated tokens
				text := firstChoice["text"].(string)
				Expect(text).NotTo(BeEmpty())
			}
		}

		It("Should return cache_threshold finish reason when hit rate is below threshold", func() {
			testCacheHitThreshold(prompt2, 0.9, true, true)
		})

		It("Should proceed with normal processing when hit rate is at or above threshold", func() {
			testCacheHitThreshold(prompt1+prompt2, 0.3, false, false)
		})

		It("Should return cache_threshold finish reason in streaming response when threshold not met", func() {
			globalCacheHitThreshold := 0.9
			client := setupKVCacheServer(true, &globalCacheHitThreshold, common.QwenModelName)

			populateCache(client)

			req2 := createCompletionRequest(completionRequestParams{
				Prompt:    prompt2,
				Model:     common.QwenModelName,
				MaxTokens: 1000,
				Stream:    true,
			})
			startTime := time.Now()
			resp2, err := client.Do(req2)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp2.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			elapsed := time.Since(startTime)
			Expect(elapsed).To(BeNumerically("<", 100*time.Millisecond))

			Expect(resp2.StatusCode).To(Equal(http.StatusOK))

			// Read streaming response
			reader := bufio.NewReader(resp2.Body)
			chunksWithFinishReason := 0
			hasCacheThreshold := false

			for {
				line, err := reader.ReadString('\n')
				if err == io.EOF {
					break
				}
				Expect(err).NotTo(HaveOccurred())

				if strings.HasPrefix(line, api.SSEDataPrefix) {
					data := strings.TrimPrefix(line, api.SSEDataPrefix)
					if strings.TrimSpace(data) == api.SSEDoneMarker {
						break
					}

					var chunk map[string]interface{}
					err = json.Unmarshal([]byte(data), &chunk)
					if err != nil {
						continue
					}

					choices, ok := chunk["choices"].([]interface{})
					if !ok || len(choices) == 0 {
						continue
					}

					firstChoice, ok := choices[0].(map[string]interface{})
					if !ok {
						continue
					}

					finishReason, ok := firstChoice["finish_reason"].(string)
					if ok && finishReason != "" {
						chunksWithFinishReason++
						if finishReason == common.CacheThresholdFinishReason {
							hasCacheThreshold = true
						}
					}
				}
			}

			Expect(hasCacheThreshold).To(BeTrue(), "Should have cache_threshold finish reason in streaming response")
			Expect(chunksWithFinishReason).To(BeNumerically(">", 0), "Should have at least one chunk with finish reason")
		})

		DescribeTable("opens and closes an empty stream below the cache hit threshold",
			func(path, input string, want []string) {
				threshold := 0.5
				client := setupKVCacheServer(true, &threshold, common.TestModelName)
				body := fmt.Sprintf(`{"model":%q,"stream":true,%s}`, common.TestModelName, input)
				resp := postJSON(client, path, body)
				defer func() { Expect(resp.Body.Close()).To(Succeed()) }()

				var events []string
				scanner := bufio.NewScanner(resp.Body)
				for scanner.Scan() {
					if event, ok := strings.CutPrefix(scanner.Text(), "event: "); ok {
						events = append(events, event)
					}
				}
				Expect(scanner.Err()).NotTo(HaveOccurred())
				Expect(events).To(Equal(want))
			},
			Entry("messages", "/v1/messages", `"max_tokens":20,"messages":[{"role":"user","content":"hello world"}]`, []string{
				api.MessagesEventMessageStart, api.MessagesEventContentBlockStart, api.MessagesEventPing,
				api.MessagesEventContentBlockStop, api.MessagesEventMessageDelta, api.MessagesEventMessageStop,
			}),
			Entry("responses", "/v1/responses", `"input":"hello world"`, []string{
				api.ResponsesEventCreated, api.ResponsesEventInProgress, api.ResponsesEventOutputItemAdded,
				api.ResponsesEventContentPartAdded, api.ResponsesEventTextDone, api.ResponsesEventContentPartDone,
				api.ResponsesEventOutputItemDone, api.ResponsesEventCompleted,
			}),
		)

		DescribeTable("Should return cache_threshold for every choice when the hit rate is below the threshold",
			func(stream bool) {
				globalThreshold := 0.5
				client := setupKVCacheServer(true, &globalThreshold, common.QwenModelName)

				// The prompt fills whole blocks, so the choices that respond after one
				// that added the prompt to the cache would see a hit rate above the
				// threshold.
				n := 3
				req := createCompletionRequest(completionRequestParams{
					Prompt:    prompt1 + prompt2,
					Model:     common.QwenModelName,
					MaxTokens: 1000,
					Stream:    stream,
					N:         n,
				})
				resp, err := client.Do(req)
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					err := resp.Body.Close()
					Expect(err).NotTo(HaveOccurred())
				}()
				Expect(resp.StatusCode).To(Equal(http.StatusOK))

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())

				finishReasons := make(map[int][]string)
				texts := make(map[int]string)
				collect := func(data string) {
					var completion struct {
						Choices []struct {
							Index        int     `json:"index"`
							Text         string  `json:"text"`
							FinishReason *string `json:"finish_reason"`
						} `json:"choices"`
					}
					Expect(json.Unmarshal([]byte(data), &completion)).To(Succeed())
					for _, choice := range completion.Choices {
						texts[choice.Index] += choice.Text
						if choice.FinishReason != nil {
							finishReasons[choice.Index] = append(finishReasons[choice.Index], *choice.FinishReason)
						}
					}
				}
				if stream {
					for _, line := range strings.Split(string(body), "\n") {
						if data, ok := strings.CutPrefix(line, api.SSEDataPrefix); ok && data != api.SSEDoneMarker {
							collect(data)
						}
					}
				} else {
					collect(string(body))
				}

				Expect(finishReasons).To(HaveLen(n))
				for i := range n {
					Expect(finishReasons[i]).To(Equal([]string{common.CacheThresholdFinishReason}), "choice %d", i)
					Expect(texts[i]).To(BeEmpty(), "choice %d", i)
				}
			},
			Entry("non-streamed", false),
			Entry("streamed", true),
		)

		It("Should use global cache hit threshold when request doesn't specify cache_hit_threshold", func() {
			globalThreshold := 0.9
			client := setupKVCacheServer(true, &globalThreshold, common.QwenModelName)

			populateCache(client)

			// Second request: test global cache hit threshold
			req2 := createCompletionRequest(completionRequestParams{
				Prompt:    prompt2,
				Model:     common.QwenModelName,
				MaxTokens: 1000,
			})
			startTime := time.Now()
			resp2, err := client.Do(req2)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp2.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			elapsed := time.Since(startTime)
			Expect(elapsed).To(BeNumerically("<", 100*time.Millisecond), "Response should be immediate")

			Expect(resp2.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp2.Body)
			Expect(err).NotTo(HaveOccurred())

			var completionResp map[string]interface{}
			err = json.Unmarshal(body, &completionResp)
			Expect(err).NotTo(HaveOccurred())

			choices := completionResp["choices"].([]interface{})
			Expect(choices).To(HaveLen(1))
			firstChoice := choices[0].(map[string]interface{})

			Expect(firstChoice["finish_reason"]).To(Equal(common.CacheThresholdFinishReason))
		})

		It("Should use request cache_hit_threshold over global threshold when both are set", func() {
			// Set global threshold to 1.0 (very high, would fail for any request with < 100% cache hit)
			globalThreshold := 1.0
			client := setupKVCacheServer(true, &globalThreshold, common.QwenModelName)

			// Request with global threshold 1.0 (would fail with 0% cache hit) but request threshold 0.0
			// This demonstrates that request threshold takes precedence over global threshold
			threshold := 0.0
			req := createCompletionRequest(completionRequestParams{
				Prompt:            prompt1,
				Model:             common.QwenModelName,
				MaxTokens:         1000,
				CacheHitThreshold: &threshold,
			})
			resp, err := client.Do(req)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var completionResp map[string]interface{}
			err = json.Unmarshal(body, &completionResp)
			Expect(err).NotTo(HaveOccurred())

			choices := completionResp["choices"].([]interface{})
			Expect(choices).To(HaveLen(1))
			firstChoice := choices[0].(map[string]interface{})
			finishReason, ok := firstChoice["finish_reason"].(string)
			Expect(ok).To(BeTrue())
			// Should proceed normally because request threshold (0.0) is used, not global (1.0)
			// With 0% cache hit rate initially:
			// - Global threshold 1.0 would fail (0% < 1.0) -> cache_threshold
			// - Request threshold 0.0 passes (0% >= 0.0) -> normal finish reason
			// This proves request threshold takes precedence over global threshold
			Expect(finishReason).To(Or(Equal(common.StopFinishReason), Equal(common.LengthFinishReason)))
			Expect(finishReason).NotTo(Equal(common.CacheThresholdFinishReason))
		})

		testSimpleRequestWithKVCacheDisabled := func(cacheHitThreshold *float64, globalThreshold *float64) {
			client := setupKVCacheServer(false, globalThreshold, common.TestModelName)

			req := createCompletionRequest(completionRequestParams{
				Prompt:            "Hello world",
				Model:             common.TestModelName,
				MaxTokens:         5,
				CacheHitThreshold: cacheHitThreshold,
			})
			resp, err := client.Do(req)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var completionResp map[string]interface{}
			err = json.Unmarshal(body, &completionResp)
			Expect(err).NotTo(HaveOccurred())

			choices := completionResp["choices"].([]interface{})
			Expect(choices).To(HaveLen(1))
			firstChoice := choices[0].(map[string]interface{})

			finishReason, ok := firstChoice["finish_reason"].(string)
			Expect(ok).To(BeTrue())
			Expect(finishReason).To(Or(Equal(common.StopFinishReason), Equal(common.LengthFinishReason)))
		}

		Context("When KV cache is disabled", func() {
			It("Should ignore cache_hit_threshold defined in the request", func() {
				threshold := 1.0
				testSimpleRequestWithKVCacheDisabled(&threshold, nil)
			})

			It("Should ignore global_cache_hit_threshold command line argument", func() {
				globalThreshold := 0.9
				testSimpleRequestWithKVCacheDisabled(nil, &globalThreshold)
			})
		})
	})

	Context("kv-events for requests", func() {
		ctx := context.TODO()
		model := common.QwenModelName
		mode := common.ModeRandom
		longPrompt := "This is a test message for kv cache events, has to be long enough to be tokenized into multiple blocks."

		It("chat completions", func() {
			// create kv events listener
			topic := kvcache.CreateKVEventsTopic("localhost", common.DefaultPort, model)
			sub, zmqEndpoint := common.CreateSub(ctx, topic)
			//nolint
			defer sub.Close()

			// start the server
			args := []string{"cmd", "--model", model, "--mode", mode,
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
				"--event-batch-size", "1", "--zmq-endpoint", zmqEndpoint}
			client, err := startServerWithArgsAndEnv(ctx, mode, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			requestsDone := make(chan struct{})
			go func() {
				defer close(requestsDone)
				defer GinkgoRecover()
				time.Sleep(200 * time.Millisecond)

				openaiclient, params := getOpenAIClientAndChatParams(client, model, longPrompt, false)
				resp, err := openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Choices).ShouldNot(BeEmpty())
			}()

			// read one event
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			storedCount, removedCount, _ := kvcache.CountKVEventBlocks(msg.Frames, topic, 0)
			Expect(storedCount).To(Equal(5))
			Expect(removedCount).To(Equal(0))
			// The server stops when the spec ends, which would fail a running request.
			Eventually(requestsDone, 10*time.Second).Should(BeClosed())
		})

		It("completions", func() {
			// create kv events listener
			topic := kvcache.CreateKVEventsTopic("localhost", common.DefaultPort, model)
			sub, zmqEndpoint := common.CreateSub(ctx, topic)
			//nolint
			defer sub.Close()

			// start the server
			args := []string{"cmd", "--model", model, "--mode", mode,
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
				"--event-batch-size", "1", "--zmq-endpoint", zmqEndpoint}
			client, err := startServerWithArgsAndEnv(ctx, mode, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			requestsDone := make(chan struct{})
			go func() {
				defer close(requestsDone)
				defer GinkgoRecover()
				time.Sleep(200 * time.Millisecond)

				openaiclient, params := getOpenAIClientAndCompletionParams(client, model, longPrompt, false)
				resp, err := openaiclient.Completions.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Choices).ShouldNot(BeEmpty())
			}()

			// read one event
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			storedCount, removedCount, _ := kvcache.CountKVEventBlocks(msg.Frames, topic, 0)
			Expect(storedCount).To(Equal(2))
			Expect(removedCount).To(Equal(0))
			// The server stops when the spec ends, which would fail a running request.
			Eventually(requestsDone, 10*time.Second).Should(BeClosed())
		})

		It("passive", func() {
			// start the server with passive zmq endpoint
			freePort, err := common.FreeTCPPort()
			Expect(err).NotTo(HaveOccurred())
			zmqEndpoint := fmt.Sprintf("tcp://*:%d", freePort)
			args := []string{"cmd", "--model", model, "--mode", mode,
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
				"--event-batch-size", "1", "--zmq-endpoint", zmqEndpoint}
			client, err := startServerWithArgsAndEnv(ctx, mode, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			// create kv events listener
			topic := kvcache.CreateKVEventsTopic("localhost", common.DefaultPort, model)
			sub := common.NewSub(ctx)
			err = sub.Dial(zmqEndpoint)
			Expect(err).NotTo(HaveOccurred())
			err = sub.SetOption(zmq4.OptionSubscribe, topic)
			Expect(err).NotTo(HaveOccurred())
			//nolint
			defer sub.Close()

			requestsDone := make(chan struct{})
			go func() {
				defer close(requestsDone)
				defer GinkgoRecover()
				time.Sleep(200 * time.Millisecond)

				openaiclient, params := getOpenAIClientAndChatParams(client, model, longPrompt, false)
				resp, err := openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Choices).ShouldNot(BeEmpty())
			}()

			// read one event
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			storedCount, removedCount, _ := kvcache.CountKVEventBlocks(msg.Frames, topic, 0)
			Expect(storedCount).To(Equal(5))
			Expect(removedCount).To(Equal(0))
			// The server stops when the spec ends, which would fail a running request.
			Eventually(requestsDone, 10*time.Second).Should(BeClosed())
		})

		// extendedPrompt shares all blocks of longPrompt and adds enough text to push past the next block boundary.
		extendedPrompt := longPrompt + " This extra sentence pushes it past the next block boundary for the test."

		DescribeTable("parent_block_hash on second request with shared prefix",
			func(useMapFormat string) {
				// Two consecutive completions: the first stores all blocks with no parent
				// (ParentHash == 0 / EmptyBlockHash). The second extends the prompt by one
				// extra block; its store event must carry the hash of the last block from
				// the first request as parent.
				topic := kvcache.CreateKVEventsTopic("localhost", common.DefaultPort, model)
				sub, zmqEndpoint := common.CreateSub(ctx, topic)
				//nolint
				defer sub.Close()

				// The format flag is written with "=", since pflag takes no value for
				// a boolean flag: as a separate argument, "false" would be a
				// positional and the flag would be true in both entries.
				args := []string{"cmd", "--model", model, "--mode", mode,
					"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
					"--event-batch-size", "1", "--zmq-endpoint", zmqEndpoint,
					"--use-vllm-map-event-format=" + useMapFormat}

				client, err := startServerWithArgsAndEnv(ctx, mode, args, map[string]string{"POD_IP": "localhost"})
				Expect(err).NotTo(HaveOccurred())

				requestsDone := make(chan struct{})
				go func() {
					defer close(requestsDone)
					defer GinkgoRecover()
					time.Sleep(200 * time.Millisecond)

					// First request — all blocks new, no cached prefix
					openaiclient, params := getOpenAIClientAndCompletionParams(client, model, longPrompt, false)
					resp, err := openaiclient.Completions.New(ctx, params)
					Expect(err).NotTo(HaveOccurred())
					Expect(resp.Choices).ShouldNot(BeEmpty())

					// Second request — shares the prefix, stores at least one new block
					openaiclient2, params2 := getOpenAIClientAndCompletionParams(client, model, extendedPrompt, false)
					resp2, err := openaiclient2.Completions.New(ctx, params2)
					Expect(err).NotTo(HaveOccurred())
					Expect(resp2.Choices).ShouldNot(BeEmpty())
				}()

				// First event: all blocks new -> parent must be EmptyBlockHash (0)
				msg1, err := sub.Recv()
				Expect(err).NotTo(HaveOccurred())
				events1, _, _ := kvcache.ParseKVEvent(msg1.Frames, topic, 0)
				Expect(events1).NotTo(BeEmpty())
				Expect(events1[0].ParentHash).To(Equal(uint64(0)))
				lastHashFromFirst := events1[0].BlockHashes[len(events1[0].BlockHashes)-1]

				// Second event: only the extra block(s) are new -> parent == last block of first request
				msg2, err := sub.Recv()
				Expect(err).NotTo(HaveOccurred())
				events2, _, _ := kvcache.ParseKVEvent(msg2.Frames, topic, 1)
				Expect(events2).NotTo(BeEmpty())
				Expect(events2[0].ParentHash).To(Equal(lastHashFromFirst))
				// The server stops when the spec ends, which would fail a running request.
				Eventually(requestsDone, 10*time.Second).Should(BeClosed())
			},
			Entry("array format (legacy)", "false"),
			Entry("map format (vLLM PR #42892)", "true"),
		)

	})

	Context("Mooncake bootstrap query", func() {
		queryEngines := func(client *http.Client) map[string]map[string]string {
			resp, err := client.Get("http://localhost/query")
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			engines := map[string]map[string]string{}
			Expect(json.Unmarshal(body, &engines)).To(Succeed())
			return engines
		}

		It("Should return a dp_rank to engine_id map on /query", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			engines := queryEngines(client)
			Expect(engines).To(HaveKey("0"))
			Expect(engines["0"]).To(HaveKey("engine_id"))
			Expect(engines["0"]["engine_id"]).NotTo(BeEmpty())
		})

		It("Should return the same engine ids by multiple calls", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			firstCall := queryEngines(client)
			secondCall := queryEngines(client)
			Expect(secondCall).To(Equal(firstCall))
		})
	})

	Context("kv-events replay", func() {
		const (
			replayModel  = common.QwenModelName
			replayMode   = common.ModeRandom
			replayPrompt = "This is a test message for kv cache events, has to be long enough to be tokenized into multiple blocks."
		)

		// setupReplayServer starts the simulator with replay enabled on a freshly
		// probed free port (see freeTCPPort), rather than a fixed port that could
		// collide with other tests or a leftover process.
		// Returns the HTTP client, the PUB subscriber (for watching live events),
		// the topic, and the replay endpoint the simulator was told to bind.
		setupReplayServer := func(ctx context.Context) (*http.Client, zmq4.Socket, string, string) {
			topic := kvcache.CreateKVEventsTopic("localhost", common.DefaultPort, replayModel)
			sub, zmqEndpoint := common.CreateSub(ctx, topic)

			replayPort, err := common.FreeTCPPort()
			Expect(err).NotTo(HaveOccurred())
			replayEndpoint := fmt.Sprintf("tcp://127.0.0.1:%d", replayPort)

			args := []string{"cmd", "--model", replayModel, "--mode", replayMode,
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
				"--event-batch-size", "1", "--zmq-endpoint", zmqEndpoint,
				"--kv-events-replay-endpoint", replayEndpoint,
				"--kv-events-replay-queue-size", "64",
			}
			client, err := startServerWithArgsAndEnv(ctx, replayMode, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())
			return client, sub, topic, replayEndpoint
		}

		// sendReplayRequestAndRecv requests replay from startSeq via the shared
		// kvcache.SendReplayRequestAndRecv helper and aggregates the blocks in the
		// returned batches, skipping the end-of-replay sentinel (identified by its
		// empty topic frame). Returns (totalStoredBlocks, lastSeq).
		sendReplayRequestAndRecv := func(ctx context.Context, replayEndpoint string, startSeq uint64) (int, uint64) {
			msgs := kvcache.SendReplayRequestAndRecv(ctx, replayEndpoint, startSeq)

			totalStored := 0
			var lastSeq uint64
			for _, msg := range msgs {
				if len(msg.Frames[0]) == 0 {
					break
				}
				seq := binary.BigEndian.Uint64(msg.Frames[1])
				stored, _, _ := kvcache.CountKVEventBlocks(msg.Frames, kvcache.CreateKVEventsTopic("localhost", common.DefaultPort, replayModel), seq)
				totalStored += stored
				lastSeq = seq
			}
			return totalStored, lastSeq
		}

		// startSubReceiver pumps all PUB messages from sub into a channel.
		startSubReceiver := func(sub zmq4.Socket) chan zmq4.Msg {
			ch := make(chan zmq4.Msg, 64)
			go func() {
				for {
					msg, err := sub.Recv()
					if err != nil {
						return
					}
					ch <- msg
				}
			}()
			return ch
		}

		// drainPubUntilQuiet reads live PUB events until idle, returning
		// total stored blocks and last sequence number seen.
		drainPubUntilQuiet := func(msgCh chan zmq4.Msg, topic string, timeout time.Duration) (totalStored int, lastSeq uint64) {
			for {
				select {
				case msg := <-msgCh:
					if len(msg.Frames) != 3 {
						continue
					}
					seq := binary.BigEndian.Uint64(msg.Frames[1])
					stored, _, _ := kvcache.CountKVEventBlocks(msg.Frames, topic, seq)
					totalStored += stored
					lastSeq = seq
				case <-time.After(timeout):
					return
				}
			}
		}

		It("stores published batches and replays them from a given sequence number", func() {
			ctx := context.TODO()
			client, sub, topic, replayEndpoint := setupReplayServer(ctx)
			defer sub.Close() //nolint:errcheck

			msgCh := startSubReceiver(sub)

			// Allow replayer socket to bind
			time.Sleep(300 * time.Millisecond)

			// Trigger two chat completions
			for range 2 {
				openaiclient, params := getOpenAIClientAndChatParams(client, replayModel, replayPrompt, false)
				resp, err := openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Choices).ShouldNot(BeEmpty())
			}

			// Drain all live events; record last seq published
			storedTotal, lastSeq := drainPubUntilQuiet(msgCh, topic, 500*time.Millisecond)
			Expect(storedTotal).To(BeNumerically(">", 0))

			// Request replay from the last seq — exactly that one batch should come back
			replayedTotal, replayedLastSeq := sendReplayRequestAndRecv(ctx, replayEndpoint, lastSeq)
			Expect(replayedTotal).To(BeNumerically(">", 0))
			Expect(replayedLastSeq).To(Equal(lastSeq))
		})

		It("replays all stored batches when startSeq is 0", func() {
			ctx := context.TODO()
			client, sub, topic, replayEndpoint := setupReplayServer(ctx)
			defer sub.Close() //nolint:errcheck

			msgCh := startSubReceiver(sub)

			time.Sleep(300 * time.Millisecond)

			// Trigger one completion
			openaiclient, params := getOpenAIClientAndChatParams(client, replayModel, replayPrompt, false)
			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())

			// Count blocks from the live PUB stream
			origTotal, _ := drainPubUntilQuiet(msgCh, topic, 500*time.Millisecond)
			Expect(origTotal).To(BeNumerically(">", 0))

			// Replay from seq 0 — all stored batches must be returned
			replayedTotal, _ := sendReplayRequestAndRecv(ctx, replayEndpoint, 0)
			Expect(replayedTotal).To(Equal(origTotal))
		})

		It("returns only the sentinel when startSeq is beyond all stored batches", func() {
			ctx := context.TODO()
			client, sub, topic, replayEndpoint := setupReplayServer(ctx)
			defer sub.Close() //nolint:errcheck

			msgCh := startSubReceiver(sub)

			time.Sleep(300 * time.Millisecond)

			// Trigger one completion
			openaiclient, params := getOpenAIClientAndChatParams(client, replayModel, replayPrompt, false)
			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())

			// Drain live events
			drainPubUntilQuiet(msgCh, topic, 500*time.Millisecond)

			// Ask for a seq far beyond what was stored — only the sentinel comes back
			replayedTotal, _ := sendReplayRequestAndRecv(ctx, replayEndpoint, 999999)
			Expect(replayedTotal).To(Equal(0))
		})
	})
}))
