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
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

const (
	lora1 = "lora1"
	lora2 = "lora2"
)

var emptyArray = []string{}
var lora1Arr = []string{lora1}
var lora2Arr = []string{lora2}

var paramsLora1 openai.ChatCompletionNewParams = openai.ChatCompletionNewParams{
	Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage(testUserMessage),
	},
	Model: "lora1",
}

var paramsLora2 openai.ChatCompletionNewParams = openai.ChatCompletionNewParams{
	Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage(testUserMessage),
	},
	Model: "lora2",
}

var paramsLora3 openai.ChatCompletionNewParams = openai.ChatCompletionNewParams{
	Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage(testUserMessage),
	},
	Model: "lora3",
}

var paramsLora4 openai.ChatCompletionNewParams = openai.ChatCompletionNewParams{
	Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage(testUserMessage),
	},
	Model: "lora4",
}

var paramsLora5 openai.ChatCompletionNewParams = openai.ChatCompletionNewParams{
	Messages: []openai.ChatCompletionMessageParamUnion{
		openai.UserMessage(testUserMessage),
	},
	Model: "lora5",
}

var _ = Describe("Simulator metrics", Ordered, withEngine(vllmEngine, func() {
	It("should send correct running and waiting requests metrics", func() {
		// Three requests, only two can run in parallel, we expect
		// two running requests and one waiting request in the metrics
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--time-to-first-token", "3s", "--max-num-seqs", "2"}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)

		for range 3 {
			go func() {
				defer GinkgoRecover()
				_, err := openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
			}()
		}

		Eventually(func(g Gomega) {
			metricsResp, err := client.Get(metricsUrl)
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

			data, err := io.ReadAll(metricsResp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 2)))
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqWaitingMetricName, 1)))
		}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
	})

	It("should stop running a streamed request and free its KV cache blocks once the client disconnects", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--inter-token-latency", "50ms", "--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8"}

		client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
		Expect(err).NotTo(HaveOccurred())

		// The prompt spans several KV cache blocks. Generating all 200 tokens
		// takes 10s, far longer than eventuallyMetrics waits.
		prompt := strings.Repeat(testUserMessage+" ", 8)
		reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"stream":true,"max_tokens":200,"ignore_eos":true}`,
			common.TestModelName, prompt)
		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		DeferCleanup(func() { _ = resp.Body.Close() })
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		_, err = bufio.NewReader(resp.Body).ReadString('\n')
		Expect(err).NotTo(HaveOccurred())

		kvCacheUsagePrefix := getCountMetricPrefix(common.TestModelName, vllm.VLLMKVCacheUsageMetricName)
		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 1)))
			kvCacheUsage := findFloatMetric(strings.Split(metricsData, "\n"), kvCacheUsagePrefix)
			g.Expect(kvCacheUsage).NotTo(BeNil())
			g.Expect(*kvCacheUsage).To(BeNumerically(">", 0))
		})

		Expect(resp.Body.Close()).To(Succeed())

		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMKVCacheUsageMetricName, 0)))
		})
	})

	It("should count tokens while a streamed request runs and keep them once it is aborted", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--inter-token-latency", "50ms"}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		// Generating all 200 tokens takes 10s, far longer than eventuallyMetrics waits.
		reqBody := fmt.Sprintf(`{"model":%q,"prompt":%q,"stream":true,"max_tokens":200,"ignore_eos":true}`,
			common.TestModelName, testUserMessage)
		resp, err := client.Post("http://localhost/v1/completions", "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		DeferCleanup(func() { _ = resp.Body.Close() })
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		promptTokens := getCountMetricLine(common.TestModelName, vllm.VLLMPromptTokensTotalMetricName, float64(userMsgTokens))
		generationTokensPrefix := getCountMetricPrefix(common.TestModelName, vllm.VLLMGenerationTokensTotalMetricName)
		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 1)))
			g.Expect(metricsData).To(ContainSubstring(promptTokens))
			generationTokens := findIntMetric(strings.Split(metricsData, "\n"), generationTokensPrefix)
			g.Expect(generationTokens).NotTo(BeNil())
			g.Expect(*generationTokens).To(BeNumerically(">", 1))
		})

		Expect(resp.Body.Close()).To(Succeed())

		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(promptTokens))
			generationTokens := findIntMetric(strings.Split(metricsData, "\n"), generationTokensPrefix)
			g.Expect(generationTokens).NotTo(BeNil())
			g.Expect(*generationTokens).To(And(BeNumerically(">", 1), BeNumerically("<", 200)))
		})
	})

	DescribeTable("should count the tokens of the response usage once",
		func(path, body string, choices int, headers map[string]string) {
			ctx := context.TODO()
			client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--tool-call-extra-call-probability", "100"})
			Expect(err).NotTo(HaveOccurred())

			req, err := http.NewRequest(http.MethodPost, "http://localhost"+path,
				strings.NewReader(fmt.Sprintf(`{"model":%q,%s}`, common.TestModelName, body)))
			Expect(err).NotTo(HaveOccurred())
			req.Header.Set("Content-Type", "application/json")
			for name, value := range headers {
				req.Header.Set(name, value)
			}
			resp, err := client.Do(req)
			Expect(err).NotTo(HaveOccurred())
			defer func() { _ = resp.Body.Close() }()
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			var result struct {
				Usage api.Usage `json:"usage"`
			}
			Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
			Expect(result.Usage.PromptTokens).To(BeNumerically(">", 0))

			eventuallyThenConsistentlyMetrics(client, func(g Gomega, metricsData string) {
				// each choice counts the prompt, which the usage has once
				g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName,
					vllm.VLLMPromptTokensTotalMetricName, float64(result.Usage.PromptTokens*choices))))
				g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName,
					vllm.VLLMGenerationTokensTotalMetricName, float64(result.Usage.CompletionTokens))))
			})
		},
		Entry("one choice", "/v1/completions", `"prompt":"hello there","max_tokens":7,"ignore_eos":true`, 1, nil),
		Entry("a single token", "/v1/completions", `"prompt":"hello there","max_tokens":1`, 1, nil),
		Entry("several choices", "/v1/completions", `"prompt":"hello there","max_tokens":7,"ignore_eos":true,"n":3`, 3, nil),
		Entry("a remote prefill", "/v1/completions",
			`"prompt":"hello there","max_tokens":7,"ignore_eos":true,"kv_transfer_params":{"do_remote_prefill":true}`, 1, nil),
		Entry("several tool calls", "/v1/chat/completions",
			`"messages":[{"role":"user","content":"hello"}],"tool_choice":"required","tools":[`+
				`{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}},`+
				`{"type":"function","function":{"name":"get_date","parameters":{"type":"object","properties":{}}}}]`, 1, nil),
		Entry("a response cut by the cache threshold", "/v1/completions", `"prompt":"hello there"`, 1,
			map[string]string{communication.CacheThresholdFinishReasonHeader: "true"}),
	)

	It("should not expose lora_requests_info when no LoRA modules are configured", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)
		_, err = openaiclient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())

		consistentlyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).NotTo(ContainSubstring(vllm.VLLMLoRARequestsMetricName))
		})
	})

	It("should not expose a lora_requests_info sample before the first LoRA request", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}"}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		consistentlyMetrics(client, func(g Gomega, metricsData string) {
			for _, line := range strings.Split(metricsData, "\n") {
				g.Expect(line).NotTo(HavePrefix(vllm.VLLMLoRARequestsMetricName + "{"))
			}
		})

		openaiclient, params := getOpenAIClientAndChatParams(client, "lora1", testUserMessage, false)
		_, err = openaiclient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())

		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(isLoraMetricPresent(strings.Split(metricsData, "\n"), lora1Arr, emptyArray)).To(BeTrue())
		})
	})

	DescribeTable("should send correct running and waiting requests metrics with failures",
		func(stream bool) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--max-model-len", "2",
				"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}"}

			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, "lora1", testUserMessage, stream)

			if stream {
				s := openaiclient.Chat.Completions.NewStreaming(ctx, params)
				for s.Next() {
				}
				Expect(s.Err()).To(HaveOccurred())
				s.Close() //nolint:errcheck
			} else {
				_, err = openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).To(HaveOccurred())
			}

			scrape := func(g Gomega) string {
				metricsResp, err := client.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))
				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				return string(data)
			}

			// There should be no running or waiting requests
			Eventually(func(g Gomega) {
				metricsData := scrape(g)
				g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 0)))
				g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqWaitingMetricName, 0)))
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())

			// We sent one request, rejected for its context length before it ran.
			// A free worker took it without queueing it, so lora1 is reported
			// neither as running nor as waiting. Watched over a window, since an
			// absence seen once could be a scrape taken before the update.
			Consistently(func(g Gomega) {
				metricsLines := strings.Split(scrape(g), "\n")
				g.Expect(isLoraMetricPresent(metricsLines, lora1Arr, emptyArray)).To(BeFalse())
				g.Expect(isLoraMetricPresent(metricsLines, emptyArray, lora1Arr)).To(BeFalse())
			}).WithTimeout(500 * time.Millisecond).WithPolling(25 * time.Millisecond).Should(Succeed())
		},
		Entry("no streaming", false),
		Entry("streaming", true),
	)

	It("Should record correct prompt and generation token counts", func() {
		ctx := context.TODO()

		prompt := strings.Repeat("hello ", 25)
		maxTokens := 25
		model := common.TestModelName
		expectedPromptTokensCnt := getChatPromptTokensCountForTestModel(prompt)

		args := []string{"cmd", "--model", model, "--mode", common.ModeRandom,
			"--time-to-first-token", "100ms", "--max-num-seqs", "4"}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client))

		params := openai.ChatCompletionNewParams{
			Messages: []openai.ChatCompletionMessageParamUnion{
				openai.UserMessage(prompt),
			},
			Model:       model,
			MaxTokens:   openai.Int(int64(maxTokens)),
			Temperature: openai.Float(0.0),
		}

		_, err = openaiclient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())

		Eventually(func(g Gomega) {
			metricsResp, err := client.Get(metricsUrl)
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

			data, err := io.ReadAll(metricsResp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)
			// request_prompt_tokens_bucket and request_params_max_tokens_bucket
			buckets := metrics.BuildBuckets(1024, vllm.TokenBucketMantissas)

			for _, boundary := range buckets {
				if boundary <= 20 {
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(model, vllm.VLLMPromptTokensMetricName, boundary, 0)))
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(model, vllm.VLLMParamMaxTokensMetricName, boundary, 0)))
				} else {
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(model, vllm.VLLMPromptTokensMetricName, boundary, 1)))
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(model, vllm.VLLMParamMaxTokensMetricName, boundary, 1)))
				}
			}
			g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(model, vllm.VLLMPromptTokensMetricName, math.Inf(1), 1)))
			g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(model, vllm.VLLMParamMaxTokensMetricName, math.Inf(1), 1)))

			g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(`vllm:prompt_tokens_total{model_name="%s"} %d`, model, expectedPromptTokensCnt)))

			// request_generation_tokens
			// We do not verify the distribution of the number of tokens generated per request,
			// as the number of generated tokens is unpredictable in this test.
			// Therefore, we only verify the number of requests and the total number of generated tokens,
			// and skip the bucket distribution.
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(model, vllm.VLLMGenerationTokensMetricName+"_count", 1)))
			// request_success_total
			g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(`vllm:request_success_total{finished_reason="(stop|length)",model_name="%s"} 1`, common.TestModelName)))
		}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
	})

	It("Should record correct metrics for text completions with array prompt", func() {
		ctx := context.TODO()

		const numPrompts = 3
		const maxNumSeqs = 2
		prompts := []string{
			strings.Repeat("hello ", 25),
			strings.Repeat("world ", 30),
			strings.Repeat("foo ", 20),
		}
		Expect(prompts).To(HaveLen(numPrompts))

		var expectedPromptTokensTotal int64
		for _, p := range prompts {
			tokens, _, err := tokenizerMngr.TestTokenizer().RenderText(p)
			Expect(err).NotTo(HaveOccurred())
			expectedPromptTokensTotal += int64(len(tokens))
		}

		// TTFT is high enough to observe maxNumSeqs running and the rest waiting.
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--time-to-first-token", "1.5s", "--max-num-seqs", strconv.Itoa(maxNumSeqs)}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client))

		params := openai.CompletionNewParams{
			Prompt: openai.CompletionNewParamsPromptUnion{OfArrayOfStrings: prompts},
			Model:  openai.CompletionNewParamsModel(common.TestModelName),
		}

		done := make(chan struct{})
		go func() {
			defer close(done)
			defer GinkgoRecover()
			_, err := openaiclient.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
		}()

		// While the sub-requests are running (TTFT hasn't fired), maxNumSeqs should be in
		// "running" and the rest in "waiting".
		Eventually(func(g Gomega) {
			metricsResp, err := client.Get(metricsUrl)
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))
			data, err := io.ReadAll(metricsResp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, maxNumSeqs)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLMReqWaitingMetricName, numPrompts-maxNumSeqs)))
		}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())

		<-done
		Eventually(func(g Gomega) {
			metricsResp, err := client.Get(metricsUrl)
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))
			data, err := io.ReadAll(metricsResp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)

			// No running/waiting after all sub-requests complete.
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLMReqWaitingMetricName, 0)))

			// Each prompt in the array produces its own sub-request, so histograms/counters
			// should observe numPrompts samples.
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLME2EReqLatencyMetricName+"_count", numPrompts)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLMMaxNumGenerationTokensMetricName+"_count", numPrompts)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLMPromptTokensMetricName+"_count", numPrompts)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, vllm.VLLMGenerationTokensMetricName+"_count", numPrompts)))
			g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(
				`vllm:request_success_total{finished_reason="(stop|length)",model_name="%s"} %d`,
				common.TestModelName, numPrompts)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(
				`vllm:prompt_tokens_total{model_name="%s"} %d`, common.TestModelName, expectedPromptTokensTotal)))
		}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
	})

	DescribeTable("should send correct lora metrics",
		func(stream bool) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--time-to-first-token", "3s",
				"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}",
				"{\"name\":\"lora2\",\"path\":\"/path/to/lora2\"}"}

			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client))

			if stream {
				stream1 := openaiclient.Chat.Completions.NewStreaming(ctx, paramsLora1)
				for stream1.Next() {
				}
				stream1.Close() //nolint:errcheck

				stream2 := openaiclient.Chat.Completions.NewStreaming(ctx, paramsLora2)
				for stream2.Next() {
				}
				stream2.Close() //nolint:errcheck
			} else {
				_, err = openaiclient.Chat.Completions.New(ctx, paramsLora1)
				Expect(err).NotTo(HaveOccurred())

				_, err = openaiclient.Chat.Completions.New(ctx, paramsLora2)
				Expect(err).NotTo(HaveOccurred())
			}

			eventuallyMetrics(client, func(g Gomega, metricsData string) {
				metricsLines := strings.Split(metricsData, "\n")

				// We sent two sequentual requests to two different LoRAs, we expect to see (in this order)
				// 1. running: lora1, waiting: empty
				// 2. running: lora2, waiting: empty
				// 3. running: empty, waiting: empty
				g.Expect(isLoraMetricPresent(metricsLines, lora1Arr, emptyArray)).To(BeTrue())
				g.Expect(isLoraMetricPresent(metricsLines, lora2Arr, emptyArray)).To(BeTrue())
				g.Expect(isLoraMetricPresent(metricsLines, emptyArray, emptyArray)).To(BeTrue())

				// Check the order
				timestamp1 := getLoraValidTimestamp(metricsLines, lora1Arr, emptyArray)
				timestamp2 := getLoraValidTimestamp(metricsLines, lora2Arr, emptyArray)
				timestamp3 := getLoraValidTimestamp(metricsLines, emptyArray, emptyArray)

				g.Expect(timestamp1 <= timestamp2).To(BeTrue())
				g.Expect(timestamp2 <= timestamp3).To(BeTrue())
			})
		},
		Entry("no streaming", false),
		Entry("streaming", true),
	)

	It("Should send correct lora metrics for parallel requests with delay", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--time-to-first-token", "3s",
			"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}",
			"{\"name\":\"lora2\",\"path\":\"/path/to/lora2\"}"}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client))

		var wg sync.WaitGroup
		wg.Add(2)

		// sends three requests with a delay of 0.5 second between them
		// request1 for lora1, request2 for lora2, and request 3 for lora1
		go func() {
			time.Sleep(500 * time.Millisecond)
			defer wg.Done()
			defer GinkgoRecover()
			_, err := openaiclient.Chat.Completions.New(ctx, paramsLora2)
			Expect(err).NotTo(HaveOccurred())
		}()
		go func() {
			time.Sleep(1 * time.Second)
			defer wg.Done()
			defer GinkgoRecover()
			_, err := openaiclient.Chat.Completions.New(ctx, paramsLora1)
			Expect(err).NotTo(HaveOccurred())
		}()

		_, err = openaiclient.Chat.Completions.New(ctx, paramsLora1)
		Expect(err).NotTo(HaveOccurred())

		wg.Wait()

		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			metricsLines := strings.Split(metricsData, "\n")

			// max_loras is 1 by default
			// We sent 3 requests, we expect to see (in this order)
			// 1. running: lora1, waiting: empty
			// 2. running: lora1, waiting: lora2
			// 3. running: empty, waiting: lora2
			// 4. running: lora2, waiting: empty
			// 5. running: empty, waiting: empty
			// (Requests 1 and 3 can run in parallel)
			g.Expect(isLoraMetricPresent(metricsLines, lora1Arr, emptyArray)).To(BeTrue())
			g.Expect(isLoraMetricPresent(metricsLines, lora1Arr, lora2Arr)).To(BeTrue())
			g.Expect(isLoraMetricPresent(metricsLines, emptyArray, lora2Arr)).To(BeTrue())
			g.Expect(isLoraMetricPresent(metricsLines, lora2Arr, emptyArray)).To(BeTrue())
			g.Expect(isLoraMetricPresent(metricsLines, emptyArray, emptyArray)).To(BeTrue())

			// Check the order
			timestamp1 := getLoraValidTimestamp(metricsLines, lora1Arr, emptyArray)
			timestamp2 := getLoraValidTimestamp(metricsLines, lora1Arr, lora2Arr)
			timestamp3 := getLoraValidTimestamp(metricsLines, emptyArray, lora2Arr)
			timestamp4 := getLoraValidTimestamp(metricsLines, lora2Arr, emptyArray)
			timestamp5 := getLoraValidTimestamp(metricsLines, emptyArray, emptyArray)

			// in case of requests sent with delay the order is well-defined
			g.Expect(timestamp1 <= timestamp2).To(BeTrue())
			g.Expect(timestamp2 <= timestamp3).To(BeTrue())
			g.Expect(timestamp3 <= timestamp4).To(BeTrue())
			g.Expect(timestamp4 <= timestamp5).To(BeTrue())
		})
	})

	It("Should send correct lora metrics for parallel requests without delay", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--time-to-first-token", "3s",
			"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}",
			"{\"name\":\"lora2\",\"path\":\"/path/to/lora2\"}"}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client))

		var wg sync.WaitGroup
		wg.Add(1)

		// send two requests with lora1 and lora2 in parallel
		go func() {
			defer wg.Done()
			defer GinkgoRecover()
			_, err := openaiclient.Chat.Completions.New(ctx, paramsLora2)
			Expect(err).NotTo(HaveOccurred())
		}()

		_, err = openaiclient.Chat.Completions.New(ctx, paramsLora1)
		Expect(err).NotTo(HaveOccurred())

		wg.Wait()

		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			metricsLines := strings.Split(metricsData, "\n")

			// We sent two parallel requests: first to lora1 and then to lora2,
			// we expect to see metrics in this order:
			// 1. running: one of the loras, waiting: another lora
			// 2. running: empty, waiting: another lora
			// 3. running: the second lora, waiting: empty
			// 4. running: empty, waiting: empty
			g.Expect(isLoraMetricPresent(metricsLines, lora1Arr, lora2Arr) || isLoraMetricPresent(metricsLines, lora2Arr, lora1Arr)).To(BeTrue())
			g.Expect(isLoraMetricPresent(metricsLines, emptyArray, lora1Arr) || isLoraMetricPresent(metricsLines, emptyArray, lora2Arr)).To(BeTrue())
			g.Expect(isLoraMetricPresent(metricsLines, lora1Arr, emptyArray) || isLoraMetricPresent(metricsLines, lora2Arr, emptyArray)).To(BeTrue())
			g.Expect(isLoraMetricPresent(metricsLines, emptyArray, emptyArray)).To(BeTrue())

			// Check the order:
			l1RunningL2Waiting, err := getLoraTimestamp(metricsLines, lora1Arr, lora2Arr)
			g.Expect(err).NotTo(HaveOccurred())
			l2RunningL1Waiting, err := getLoraTimestamp(metricsLines, lora2Arr, lora1Arr)
			g.Expect(err).NotTo(HaveOccurred())
			l1WaitingEmptyRunning, err := getLoraTimestamp(metricsLines, emptyArray, lora1Arr)
			g.Expect(err).NotTo(HaveOccurred())
			l2WaitingEmptyRunning, err := getLoraTimestamp(metricsLines, emptyArray, lora2Arr)
			g.Expect(err).NotTo(HaveOccurred())
			l1RunningEmptyWaiting, err := getLoraTimestamp(metricsLines, lora1Arr, emptyArray)
			g.Expect(err).NotTo(HaveOccurred())
			l2RunningEmptyWaiting, err := getLoraTimestamp(metricsLines, lora2Arr, emptyArray)
			g.Expect(err).NotTo(HaveOccurred())
			emptyTimestamp := getLoraValidTimestamp(metricsLines, emptyArray, emptyArray)

			if l1RunningL2Waiting != nil {
				g.Expect(l2RunningL1Waiting).To(BeNil())
				g.Expect(l2WaitingEmptyRunning).NotTo(BeNil())
				g.Expect(l2RunningEmptyWaiting).NotTo(BeNil())
				g.Expect(*l1RunningL2Waiting <= *l2WaitingEmptyRunning).To(BeTrue())
				g.Expect(*l2WaitingEmptyRunning <= *l2RunningEmptyWaiting).To(BeTrue())
				g.Expect(*l2RunningEmptyWaiting <= emptyTimestamp).To(BeTrue())
			} else {
				g.Expect(l2RunningL1Waiting).NotTo(BeNil())
				g.Expect(l1WaitingEmptyRunning).NotTo(BeNil())
				g.Expect(l1RunningEmptyWaiting).NotTo(BeNil())
				g.Expect(*l2RunningL1Waiting <= *l1WaitingEmptyRunning).To(BeTrue())
				g.Expect(*l1WaitingEmptyRunning <= *l1RunningEmptyWaiting).To(BeTrue())
				g.Expect(*l1RunningEmptyWaiting <= emptyTimestamp).To(BeTrue())
			}
		})
	})

	It("should send correct ttft, tpot and inter_token_latency metrics", func() {
		// Send one request, check that ttft, tpot, and inter_token_latency are as defined in the simulator command line params
		ctx := context.TODO()
		// use mode echo to be sure that response is more than one token - this makes sure that tpot is reported to prometheus
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
			"--time-to-first-token", "200ms", "--inter-token-latency", "80ms"}

		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)

		var reqWg, metricsWg sync.WaitGroup
		metricsWg.Add(1)
		reqWg.Add(1)

		go func() {
			defer reqWg.Done()
			defer GinkgoRecover()

			_, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
		}()

		go func() {
			defer metricsWg.Done()
			defer GinkgoRecover()

			reqWg.Wait()
			Eventually(func(g Gomega) {
				metricsResp, err := client.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				metricsData := string(data)
				metricsLines := strings.Split(metricsData, "\n")

				// ttft
				for _, boundary := range common.TTFTBucketsBoundaries {
					if boundary <= 0.1 {
						// buckets up to 0.1 should be empty
						g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMTTFTMetricName, boundary, 0)))
					} else {
						// buckets higher than 0.1 should contain a single sample
						g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMTTFTMetricName, boundary, 1)))
					}
				}
				g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMTTFTMetricName, math.Inf(1), 1)))

				// helper to validate a latency metric (used for both tpot and inter_token_latency)
				validateLatencyMetric := func(metricName string) {
					for _, boundary := range common.TPOTBucketsBoundaries {
						if boundary <= 0.075 {
							// ensure that values for buckets up to 0.075 have count 0
							g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, metricName, boundary, 0)))
						} else {
							// buckets higher than 0.075 should be greater than 0, we don't know the exact value since it depends on the random response length
							count := findIntMetric(metricsLines, getFloatBucketMetricPrefix(common.TestModelName, metricName, boundary))
							g.Expect(count).ToNot(BeNil())
							g.Expect(*count).To(BeNumerically(">", 0))
						}
					}
					count := findIntMetric(metricsLines, getFloatBucketMetricPrefix(common.TestModelName, metricName, math.Inf(1)))
					g.Expect(count).ToNot(BeNil())
					g.Expect(*count).To(BeNumerically(">", 0))
				}

				// validate legacy tpot metric
				validateLatencyMetric(vllm.VLLMTPOTMetricName)

				// validate new inter_token_latency metric
				validateLatencyMetric(vllm.VLLMInterTokenLatencyMetricName)

				// validate request tpot metric
				validateLatencyMetric(vllm.VLLMReqTPOTMetricName)
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
		}()

		metricsWg.Wait()
	})

	It("Should export process_start_time_seconds like vLLM", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		metricsResp, err := client.Get(metricsUrl)
		Expect(err).NotTo(HaveOccurred())
		defer func() { _ = metricsResp.Body.Close() }()
		data, err := io.ReadAll(metricsResp.Body)
		Expect(err).NotTo(HaveOccurred())

		var start float64
		for _, line := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(line, "process_start_time_seconds ") {
				start, err = strconv.ParseFloat(strings.TrimPrefix(line, "process_start_time_seconds "), 64)
				Expect(err).NotTo(HaveOccurred())
			}
		}
		Expect(start).To(BeNumerically(">", 0))
	})

	Context("kv cache metrics", func() {
		It("Should send correct kv cache usage metrics", func() {
			// Three requests, there are should be two blocks in the kv cache, because
			// the first and the second prompt share a block.
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
				"--time-to-first-token", "5s"}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client))

			paramsArray := []openai.CompletionNewParams{
				{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String("What is the weather like in Haifa today? Is it cold?"),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				},
				{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String("What is the weather like in Haifa today?"),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				},
				{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String("What is the weather like in New York today?"),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				},
			}

			for _, params := range paramsArray {
				go func() {
					defer GinkgoRecover()
					_, err := openaiclient.Completions.New(ctx, params)
					Expect(err).NotTo(HaveOccurred())
				}()
			}

			var wg sync.WaitGroup
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer GinkgoRecover()

				Eventually(func(g Gomega) {
					metricsResp, err := client.Get(metricsUrl)
					g.Expect(err).NotTo(HaveOccurred())
					defer func() { _ = metricsResp.Body.Close() }()
					g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

					data, err := io.ReadAll(metricsResp.Body)
					g.Expect(err).NotTo(HaveOccurred())
					metricsData := string(data)
					// Expect three running requests and two blocks in the kv cache - usage 2/16=0.125
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqRunningMetricName, 3)))
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqWaitingMetricName, 0)))
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMKVCacheUsageMetricName, 0.125)))
				}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())

				Eventually(func(g Gomega) {
					metricsResp, err := client.Get(metricsUrl)
					g.Expect(err).NotTo(HaveOccurred())
					defer func() { _ = metricsResp.Body.Close() }()
					g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

					data, err := io.ReadAll(metricsResp.Body)
					g.Expect(err).NotTo(HaveOccurred())
					metricsData := string(data)
					// The requests finished running, expect 0 usage
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqRunningMetricName, 0)))
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqWaitingMetricName, 0)))
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMKVCacheUsageMetricName, 0)))
				}).WithTimeout(8 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
			}()
			wg.Wait()
		})

		It("Should send correct kv cache usage metrics for sequentual requests", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
				"--time-to-first-token", "5s", "--max-num-seqs", "2"}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client))

			paramsArray := []openai.CompletionNewParams{
				{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String("What is the weather like in Haifa today? Is it cold?"),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				},
				{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String("What is the weather like in Haifa today?"),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				},
				{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String("What is the weather like in New York today?"),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				},
			}

			for i, params := range paramsArray {
				go func() {
					defer GinkgoRecover()
					time.Sleep(time.Duration(i*500) * time.Millisecond)
					_, err := openaiclient.Completions.New(ctx, params)
					Expect(err).NotTo(HaveOccurred())
				}()
			}

			var wg sync.WaitGroup
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer GinkgoRecover()

				Eventually(func(g Gomega) {
					metricsResp, err := client.Get(metricsUrl)
					g.Expect(err).NotTo(HaveOccurred())
					defer func() { _ = metricsResp.Body.Close() }()
					g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

					data, err := io.ReadAll(metricsResp.Body)
					g.Expect(err).NotTo(HaveOccurred())
					metricsData := string(data)
					// The requests were sent with 500 millisecond intervals, and the first two should be still running.
					// The third is waiting, and is still not in the kv-cache.
					// We expect one block in the kv-cache, usage 1/16=0.0625.
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqRunningMetricName, 2)))
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqWaitingMetricName, 1)))
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMKVCacheUsageMetricName, 0.0625)))
				}).WithTimeout(3 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
			}()
			wg.Wait()
		})

		It("Should increment prefix cache counters for requests with shared prefixes", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "64", "--block-size", "8",
				"--time-to-first-token", "100ms"}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client))

			// Send requests sequentially so the cache is populated between requests
			prompts := []string{
				"What is the weather like in Haifa today?",
				"What is the weather like in Haifa today? Is it cold?",
			}
			for _, prompt := range prompts {
				_, err = openaiclient.Completions.New(ctx, openai.CompletionNewParams{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String(prompt),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				})
				Expect(err).NotTo(HaveOccurred())
			}

			Eventually(func(g Gomega) {
				metricsResp, err := client.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				metricsLines := strings.Split(string(data), "\n")

				// prefix_cache_queries should reflect total prompt tokens across both requests
				queries := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMPrefixCacheQueriesTotalMetricName))
				g.Expect(queries).NotTo(BeNil())
				g.Expect(*queries).To(BeNumerically(">", 0))

				// The second request shares a prefix with the first, so hits should be non-zero
				hits := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMPrefixCacheHitsTotalMetricName))
				g.Expect(hits).NotTo(BeNil())
				g.Expect(*hits).To(BeNumerically(">", 0))

				// Hits cannot exceed queries
				g.Expect(*hits).To(BeNumerically("<=", *queries))
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
		})

		It("Should serve a prompt that the GPU cache evicted from the CPU tier", func() {
			ctx := context.TODO()
			const blockSize = 8
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "8", "--kv-cache-cpu-size", "64", "--block-size", strconv.Itoa(blockSize)}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())
			openaiclient := openai.NewClient(option.WithBaseURL(baseURL), option.WithHTTPClient(client))

			// complete returns the number of prompt tokens and how many of them were cached.
			complete := func(prompt string) (int, int) {
				resp, err := openaiclient.Completions.New(ctx, openai.CompletionNewParams{
					Prompt:    openai.CompletionNewParamsPromptUnion{OfString: openai.String(prompt)},
					Model:     openai.CompletionNewParamsModel(common.TestModelName),
					MaxTokens: openai.Int(1),
				})
				Expect(err).NotTo(HaveOccurred())
				return int(resp.Usage.PromptTokens), int(resp.Usage.PromptTokensDetails.CachedTokens)
			}
			first, second := strings.Repeat("one two three four ", 11), strings.Repeat("five six seven eight ", 11)
			for _, prompt := range []string{first, second} {
				promptTokens, cached := complete(prompt)
				// Two prompts of at least five blocks do not fit into the GPU cache together.
				Expect(promptTokens).To(BeNumerically(">=", 5*blockSize))
				Expect(cached).To(BeZero())
			}
			promptTokens, cached := complete(first)
			Expect(cached).To(Equal((promptTokens - 1) / blockSize * blockSize))

			Eventually(func(g Gomega) {
				metricsResp, err := client.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				metricsLines := strings.Split(string(data), "\n")

				hits := findIntMetric(metricsLines, getCountMetricPrefix(common.TestModelName, vllm.VLLMPrefixCacheHitsTotalMetricName))
				externalHits := findIntMetric(metricsLines, getCountMetricPrefix(common.TestModelName, vllm.VLLMExternalPrefixCacheHitsTotalMetricName))
				transferred := findIntMetric(metricsLines, fmt.Sprintf("%s{model_name=\"%s\",source=\"external_kv_transfer\"}",
					vllm.VLLMPromptTokensBySourceTotalMetricName, common.TestModelName))
				for _, value := range []*int{hits, externalHits, transferred} {
					g.Expect(value).NotTo(BeNil())
				}
				g.Expect(*externalHits).To(BeNumerically(">", 0))
				g.Expect(*hits + *externalHits).To(Equal(cached))
				g.Expect(*transferred).To(Equal(*externalHits))
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
		})

		It("Should split prompt tokens by source", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "64", "--block-size", "8",
				"--time-to-first-token", "100ms"}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client))

			// The second prompt shares a prefix with the first, so part of it comes from the prefix cache
			for _, prompt := range []string{
				"What is the weather like in Haifa today?",
				"What is the weather like in Haifa today? Is it cold?",
			} {
				_, err = openaiclient.Completions.New(ctx, openai.CompletionNewParams{
					Prompt: openai.CompletionNewParamsPromptUnion{
						OfString: openai.String(prompt),
					},
					Model: openai.CompletionNewParamsModel(common.QwenModelName),
				})
				Expect(err).NotTo(HaveOccurred())
			}
			// A remote prefill transfers the prompt tokens that are not in the prefix cache
			sendCompletionsRequestForLatencyTest(client, common.QwenModelName, "Tell me a story about a dragon", false, true)

			sourcePrefix := func(source string) string {
				return fmt.Sprintf("%s{model_name=\"%s\",source=\"%s\"}",
					vllm.VLLMPromptTokensBySourceTotalMetricName, common.QwenModelName, source)
			}
			Eventually(func(g Gomega) {
				metricsResp, err := client.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				metricsLines := strings.Split(string(data), "\n")

				promptTokens := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMPromptTokensTotalMetricName))
				hits := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMPrefixCacheHitsTotalMetricName))
				cached := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMPromptTokensCachedTotalMetricName))
				preemptions := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMNumPreemptionsTotalMetricName))
				computed := findIntMetric(metricsLines, sourcePrefix("local_compute"))
				cacheHit := findIntMetric(metricsLines, sourcePrefix("local_cache_hit"))
				transferred := findIntMetric(metricsLines, sourcePrefix("external_kv_transfer"))
				externalHits := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMExternalPrefixCacheHitsTotalMetricName))
				externalQueries := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMExternalPrefixCacheQueriesTotalMetricName))
				for _, value := range []*int{promptTokens, hits, cached, preemptions, computed, cacheHit, transferred, externalHits, externalQueries} {
					g.Expect(value).NotTo(BeNil())
				}

				g.Expect(*cacheHit).To(BeNumerically(">", 0))
				g.Expect(*cacheHit).To(Equal(*hits))
				g.Expect(*computed).To(BeNumerically(">", 0))
				g.Expect(*transferred).To(BeNumerically(">", 0))
				g.Expect(*computed + *cacheHit + *transferred).To(Equal(*promptTokens))
				g.Expect(*cached).To(Equal(*cacheHit + *transferred))
				g.Expect(*externalHits).To(Equal(*transferred))
				g.Expect(*externalQueries).To(Equal(*transferred))
				g.Expect(*preemptions).To(BeZero())
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
		})

		It("Should scope prefix cache hits to the request's cache salt", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "64", "--block-size", "8"}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client))

			prefixHits := func() int {
				metricsResp, err := client.Get(metricsUrl)
				Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				data, err := io.ReadAll(metricsResp.Body)
				Expect(err).NotTo(HaveOccurred())
				hits := findIntMetric(strings.Split(string(data), "\n"),
					getCountMetricPrefix(common.QwenModelName, vllm.VLLMPrefixCacheHitsTotalMetricName))
				if hits == nil {
					return 0
				}
				return *hits
			}
			complete := func(prompt, salt string) {
				_, err := openaiclient.Completions.New(ctx, openai.CompletionNewParams{
					Prompt: openai.CompletionNewParamsPromptUnion{OfString: openai.String(prompt)},
					Model:  openai.CompletionNewParamsModel(common.QwenModelName),
				}, option.WithJSONSet("cache_salt", salt))
				Expect(err).NotTo(HaveOccurred())
			}

			prompt := "What is the weather like in Haifa today?"
			complete(prompt, "tenant-a")
			complete(prompt+" Is it cold?", "tenant-b")
			Consistently(prefixHits).WithTimeout(300 * time.Millisecond).WithPolling(25 * time.Millisecond).Should(BeZero())

			complete(prompt+" Is it cold?", "tenant-a")
			Eventually(prefixHits).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(BeNumerically(">", 0))
		})

		It("Should send correct kv cache usage metrics for parallel /responses requests", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8",
				"--time-to-first-token", "2s"}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			requests := []struct {
				input        string
				instructions string
			}{
				{"What is the weather like in Haifa today? Is it cold?", "Reply in French"},
				{"What is the weather like in Haifa today?", "Reply in French"},
				{"What is the weather like in Haifa today?", "Reply in English"},
				{"What is the weather like in New York today?", "Reply in English"},
			}

			for _, req := range requests {
				go func() {
					defer GinkgoRecover()
					time.Sleep(100 * time.Millisecond)
					openaiclient, params := getOpenAIClientAndResponsesParams(client, common.QwenModelName, req.input,
						req.instructions)
					_, err := openaiclient.Responses.New(ctx, params)
					Expect(err).NotTo(HaveOccurred())
				}()
			}

			var wg sync.WaitGroup
			wg.Go(func() {
				defer GinkgoRecover()

				Eventually(func(g Gomega) {
					metricsResp, err := client.Get(metricsUrl)
					g.Expect(err).NotTo(HaveOccurred())
					defer func() { _ = metricsResp.Body.Close() }()
					g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

					data, err := io.ReadAll(metricsResp.Body)
					g.Expect(err).NotTo(HaveOccurred())
					metricsData := string(data)
					// Expect four running requests
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqRunningMetricName, 4)))
					// Each rendered prompt fills 3 blocks, including the system instructions and chat delimiters.
					// The first two requests share 2 prefix blocks and have distinct third blocks (4 total).
					// The English requests share 2 prefix blocks and have distinct third blocks (4 more).
					// Different instructions prevent block sharing between the two pairs: 8/16 = 0.5.
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMKVCacheUsageMetricName, 0.5)))
				}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())

				Eventually(func(g Gomega) {
					metricsResp, err := client.Get(metricsUrl)
					g.Expect(err).NotTo(HaveOccurred())
					defer func() { _ = metricsResp.Body.Close() }()
					g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

					data, err := io.ReadAll(metricsResp.Body)
					g.Expect(err).NotTo(HaveOccurred())
					metricsData := string(data)
					// The requests finished running, expect 0 usage
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqRunningMetricName, 0)))
					g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMKVCacheUsageMetricName, 0)))
				}).WithTimeout(3 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
			})
			wg.Wait()
		})

		It("Should increment prefix cache counters for /responses requests with shared prefixes", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--enable-kvcache", "--kv-cache-size", "64", "--block-size", "8",
				"--time-to-first-token", "100ms"}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			// Send requests sequentially so the cache is populated between requests
			inputs := []string{
				"What is the weather like in Haifa today?",
				"What is the weather like in Haifa today? Is it cold?",
			}
			for _, input := range inputs {
				openaiclient, params := getOpenAIClientAndResponsesParams(client, common.QwenModelName, input, "You are a helpful weather assistant.")
				_, err = openaiclient.Responses.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
			}

			Eventually(func(g Gomega) {
				metricsResp, err := client.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				metricsLines := strings.Split(string(data), "\n")

				queries := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMPrefixCacheQueriesTotalMetricName))
				g.Expect(queries).NotTo(BeNil())
				g.Expect(*queries).To(BeNumerically(">", 0))

				// The second request shares a prefix with the first, so hits should be non-zero
				hits := findIntMetric(metricsLines, getCountMetricPrefix(common.QwenModelName, vllm.VLLMPrefixCacheHitsTotalMetricName))
				g.Expect(hits).NotTo(BeNil())
				g.Expect(*hits).To(BeNumerically(">", 0))

				g.Expect(*hits).To(BeNumerically("<=", *queries))
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
		})

		DescribeTable("Should send correct kv cache config metrics", func(cacheDType, expectedDType string) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				"--kv-cache-size", "16", "--block-size", "8", "--enable-kvcache"}
			if cacheDType != "" {
				args = append(args, "--kv-cache-dtype", cacheDType)
			}

			client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom, args, map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			metricsResp, err := client.Get(metricsUrl)
			Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

			data, err := io.ReadAll(metricsResp.Body)
			Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)
			Expect(metricsData).To(ContainSubstring(fmt.Sprintf(
				"vllm:cache_config_info{block_size=\"8\",cache_dtype=%q,num_cpu_blocks=\"0\",num_gpu_blocks=\"16\"} 1", expectedDType)))
		},
			Entry("default dtype", "", "auto"),
			Entry("explicit auto dtype", "auto", "auto"),
			Entry("TurboQuant dtype", "turboquant_4bit_nc", "turboquant_4bit_nc"),
		)

	})

	Context("single request latency metrics", func() {
		DescribeTable("should calculate all latency related metrics correctly for a single request",
			func(testNamePrefix string, ttft int, prefillTimePerToken int, interTokenLatency int,
				kvcacheTransferLatency int, kvCacheTransferTimePerToken int, doRemotePrefill bool) {

				_, tokens, err := tokenizerMngr.TestTokenizer().RenderText(testUserMessage)
				Expect(err).ShouldNot(HaveOccurred())
				numOfTokens := len(tokens)

				// send a single request with a prompt of 4 tokens and echo mode, so output tokens number of 4 too
				singleRequestLatencyTest(ttft, prefillTimePerToken, interTokenLatency, kvcacheTransferLatency,
					kvCacheTransferTimePerToken, false, numOfTokens, doRemotePrefill)
				singleRequestLatencyTest(ttft, prefillTimePerToken, interTokenLatency, kvcacheTransferLatency,
					kvCacheTransferTimePerToken, true, numOfTokens, doRemotePrefill)
			},
			func(testNamePrefix string, ttft int, prefillTimePerToken int, interTokenLatency int,
				kvcacheTransferLatency int, kvCacheTransferTimePerToken int, doRemotePrefill bool) string {
				return fmt.Sprintf("%s\nttft: %d, prefillTimePerToken: %d, interTokenLatency: %d, kvcacheTransferLatency: %d, kvCacheTransferTimePerToken: %d, doRemotePrefill: %t",
					testNamePrefix, ttft, prefillTimePerToken, interTokenLatency, kvcacheTransferLatency, kvCacheTransferTimePerToken, doRemotePrefill)
			},
			// Params order: testName, ttft, prefillTimePerToken, interTokenLatency, kvcacheTransferLatency, kvCacheTransferTimePerToken, doRemotePrefill)
			Entry(nil, "constant prefill + inter token time", 0, 0, 100, 0, 0, false),
			Entry(nil, "constant prefill + inter token time", 900, 0, 100, 0, 0, false),
			Entry(nil, "constant prefill + inter token time", 1000, 0, 100, 0, 0, false),
			Entry(nil, "prefill per token + inter token time", 0, 100, 100, 0, 0, false),
			Entry(nil, "remote prefill constant time", 0, 0, 0, 1000, 0, true),
			Entry(nil, "remote prefill constant time with non-remote times", 5000, 5000, 0, 1000, 0, true),
			Entry(nil, "remote prefill time per transferfed token", 0, 0, 0, 0, 100, true),
		)
	})

	It("should report a request as waiting during its KV transfer and as running after it", func() {
		client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName,
			"--mode", common.ModeEcho, "--kv-cache-transfer-latency", "1s", "--inter-token-latency", "300ms"})
		Expect(err).NotTo(HaveOccurred())

		done := make(chan struct{})
		go func() {
			defer GinkgoRecover()
			defer close(done)
			sendCompletionsRequestForLatencyTest(client, common.TestModelName, testUserMessage, false, true)
		}()

		expectRequests := func(waiting, running float64) {
			eventuallyMetrics(client, func(g Gomega, metricsData string) {
				g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqWaitingMetricName, waiting)))
				g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, running)))
			})
		}
		expectRequests(1, 0)
		expectRequests(0, 1)
		Eventually(done, 10*time.Second).Should(BeClosed())
		expectRequests(0, 0)
	})

	Context("multiple requests latency metrics", func() {
		It("should calculate waiting and inference time correctly", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--time-to-first-token", "1200ms", "--max-num-seqs", "1",
			}

			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)

			var reqWg sync.WaitGroup
			reqWg.Add(2)

			// send two requests
			for range 2 {
				go func() {
					defer reqWg.Done()
					defer GinkgoRecover()

					_, err := openaiclient.Chat.Completions.New(ctx, params)
					Expect(err).NotTo(HaveOccurred())
				}()
			}

			reqWg.Wait()
			Eventually(func(g Gomega) {
				metricsResp, err := client.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				metricsData := string(data)

				for _, boundary := range common.RequestLatencyBucketsBoundaries {
					if boundary < 1.5 {
						g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMReqInferenceTimeMetricName, boundary, 0)))
						// the first request starts right away, with a queue time of 0
						g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMReqQueueTimeMetricName, boundary, 1)))
					} else {
						g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMReqInferenceTimeMetricName, boundary, 2)))
						g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMReqQueueTimeMetricName, boundary, 2)))
					}
				}
				g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMReqInferenceTimeMetricName, math.Inf(1), 2)))
				g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMReqQueueTimeMetricName, math.Inf(1), 2)))
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
		})

		It("should include the time a request waits in the queue in the time to first token", func() {
			ctx := context.TODO()
			ttft := 1800 * time.Millisecond
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--time-to-first-token", ttft.String(), "--max-num-seqs", "1",
			}

			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)

			var reqWg sync.WaitGroup
			reqWg.Add(2)

			// the single worker serves one request at a time, the other one waits in the queue
			for range 2 {
				go func() {
					defer reqWg.Done()
					defer GinkgoRecover()

					_, err := openaiclient.Chat.Completions.New(ctx, params)
					Expect(err).NotTo(HaveOccurred())
				}()
			}

			reqWg.Wait()
			prefill := ttft.Seconds()
			eventuallyMetrics(client, func(g Gomega, metricsData string) {
				// The first request reports its prefill time. The second one reports the time it waited for
				// the first (about one prefill) on top of its own prefill.
				for _, boundary := range common.TTFTBucketsBoundaries {
					expected := 0
					if boundary >= prefill {
						expected++
					}
					if boundary >= 2*prefill {
						expected++
					}
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMTTFTMetricName, boundary, expected)))
				}
				g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMTTFTMetricName, math.Inf(1), 2)))

				// the prefill time excludes the wait in the queue for both requests
				for _, boundary := range common.RequestLatencyBucketsBoundaries {
					expected := 0
					if boundary >= prefill {
						expected = 2
					}
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMPrefillTimeMetricName, boundary, expected)))
				}
				g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMPrefillTimeMetricName, math.Inf(1), 2)))
			})
		})
	})
}))

var _ = Describe("build125Buckets", Ordered, func() {
	It("should create valid 125 buckets", func() {
		// tests the build125Buckets function with various inputs.
		tests := []struct {
			name     string
			maxValue int
			want     []float64
		}{
			{
				name:     "max_value zero",
				maxValue: 0,
				want:     []float64{}, // no bucket <= 0
			},
			{
				name:     "max_value one",
				maxValue: 1,
				want:     []float64{1},
			},
			{
				name:     "max_value five",
				maxValue: 5,
				want:     []float64{1, 2, 5},
			},
			{
				name:     "max_value ten",
				maxValue: 10,
				want:     []float64{1, 2, 5, 10},
			},
			{
				name:     "max_value 100",
				maxValue: 100,
				want:     []float64{1, 2, 5, 10, 20, 50, 100},
			},
			{
				name:     "max_value 999",
				maxValue: 999,
				want:     []float64{1, 2, 5, 10, 20, 50, 100, 200, 500},
			},
			{
				name:     "max_value 1024",
				maxValue: 1024,
				want:     []float64{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000},
			},
			{
				name:     "max_value 4096",
				maxValue: 4096,
				want:     []float64{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000},
			},
			{
				name:     "max_value 32768",
				maxValue: 32768,
				want:     []float64{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000},
			},
			{
				name:     "max_value just below power of 10",
				maxValue: 99,
				want:     []float64{1, 2, 5, 10, 20, 50},
			},
			{
				name:     "max_value negative",
				maxValue: -1,
				want:     []float64{}, // no positive bucket <= -1
			},
		}

		for _, test := range tests {
			got := metrics.BuildBuckets(test.maxValue, vllm.TokenBucketMantissas)
			Expect(got).To(Equal(test.want))
		}
	})
})
