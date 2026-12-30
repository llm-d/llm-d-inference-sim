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
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3/packages/param"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/sglang"
)

var _ = Describe("sglang engine", func() {
	var client *http.Client

	BeforeEach(func() {
		var err error
		client, err = startServerWithArgs(context.TODO(),
			[]string{"cmd", "--engine", "sglang", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--enable-metrics"})
		Expect(err).NotTo(HaveOccurred())
	})

	It("Should serve the OpenAI-compatible endpoints", func() {
		message := "This is a test."
		openaiclient, params := getOpenAIClientAndTextParams(client, common.TestModelName, message, false)
		resp, err := openaiclient.Completions.New(context.TODO(), params)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.Choices).To(HaveLen(1))
		Expect(resp.Choices[0].Text).To(Equal(message))
	})

	It("Should report itself as the owner of the model", func() {
		resp, err := client.Get(baseURL + "/models")
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		var models api.ModelsResponse
		Expect(json.Unmarshal(body, &models)).To(Succeed())
		Expect(models.Data).To(HaveLen(1))
		Expect(models.Data[0].OwnedBy).To(Equal("sglang"))
	})

	// The engine reports the sglang:-prefixed subset of sglang's metrics, with
	// the per-request ones split by request kind, so one non-streaming and one
	// streaming request are needed to see both halves of the split.
	It("Should expose the sglang metrics", func() {
		openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)
		_, err := openaiclient.Chat.Completions.New(context.TODO(), params)
		Expect(err).NotTo(HaveOccurred())

		_, streamParams := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, true)
		stream := openaiclient.Chat.Completions.NewStreaming(context.TODO(), streamParams)
		for stream.Next() {
		}
		Expect(stream.Err()).NotTo(HaveOccurred())
		Expect(stream.Close()).To(Succeed())

		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, sglang.SGLangRunningReqsMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, sglang.SGLangQueueReqsMetricName, 0)))

			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, sglang.SGLangContextLenMetricName, 1024)))

			// Both requests reached first token, decode, and completion, so each
			// of the request-kind series carries exactly one of them.
			for _, isStreaming := range []string{"false", "true"} {
				for _, metric := range []string{
					sglang.SGLangTTFTMetricName,
					sglang.SGLangE2EReqLatencyMetricName,
					sglang.SGLangReqTPOTMetricName,
				} {
					g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{is_streaming="%s",model_name="%s"} 1`,
						metric, isStreaming, common.TestModelName)))
				}
				g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="%s",model_name="%s"} 1`,
					sglang.SGLangRequestsTotalMetricName, isStreaming, common.TestModelName)))
				g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(`%s{is_streaming="%s",model_name="%s"} [1-9]`,
					sglang.SGLangPromptTokensTotalMetricName, isStreaming, common.TestModelName)))
				g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(`%s{is_streaming="%s",model_name="%s"} [1-9]`,
					sglang.SGLangGenerationTokensTotalMetricName, isStreaming, common.TestModelName)))
			}

			// Both requests started on a free worker and contributed a zero wait.
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_sum{model_name="%s"} 0`,
				sglang.SGLangQueueTimeMetricName, common.TestModelName)))
			for _, metric := range []string{
				sglang.SGLangQueueTimeMetricName,
				sglang.SGLangPromptTokensHistMetricName,
				sglang.SGLangUncachedPromptTokensHistMetricName,
				sglang.SGLangGenerationTokensHistMetricName,
			} {
				g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{model_name="%s"} 2`,
					metric, common.TestModelName)))
			}

			g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(`%s_count{model_name="%s"} [1-9]`,
				sglang.SGLangInterTokenLatencyMetricName, common.TestModelName)))

			// With no KV cache, no prompt token is cached, so the uncached
			// histogram's sum matches the prompt histogram's.
			metricsLines := strings.Split(metricsData, "\n")
			promptSum := findFloatMetric(metricsLines, sglang.SGLangPromptTokensHistMetricName+"_sum")
			uncachedSum := findFloatMetric(metricsLines, sglang.SGLangUncachedPromptTokensHistMetricName+"_sum")
			g.Expect(promptSum).NotTo(BeNil())
			g.Expect(*promptSum).To(BeNumerically(">", 0))
			g.Expect(uncachedSum).To(HaveValue(Equal(*promptSum)))
		})
	})

	// No vLLM metric leaks into this engine's surface.
	It("Should expose no vllm metrics", func() {
		Expect(sampleMetrics(client)).NotTo(ContainSubstring("vllm:"))
	})

	// The Messages API's envelope is the same for every engine; the error type
	// inside it is Anthropic's own vocabulary under this engine, where vLLM keeps
	// its "BadRequestError" spelling.
	It("Should report a Messages API error in Anthropic's vocabulary", func() {
		body := `{"model":"` + common.TestModelName + `","max_tokens":100,"messages":[]}`
		resp, err := client.Post("http://localhost/v1/messages", "application/json",
			bytes.NewBufferString(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))

		respBody, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		var errResp api.MessagesErrorResponse
		Expect(json.Unmarshal(respBody, &errResp)).To(Succeed())
		Expect(errResp.Type).To(Equal(api.MessagesTypeError))
		Expect(errResp.Error.Type).To(Equal("invalid_request_error"))
		Expect(errResp.Error.Message).To(ContainSubstring("messages must not be empty"))
	})

	// The Responses API nests its errors whatever the engine, and this engine
	// spells every error type there the same way whatever the status.
	It("Should report a Responses API error in sglang's format", func() {
		body := `{"model":"no-such-model","input":"hello"}`
		resp, err := client.Post(baseURL+"/responses", "application/json", bytes.NewBufferString(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		Expect(resp.StatusCode).To(Equal(http.StatusNotFound))

		respBody, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		var errResp api.ErrorResponse
		Expect(json.Unmarshal(respBody, &errResp)).To(Succeed())
		Expect(errResp.Error.Type).To(Equal("invalid_request_error"))
		Expect(errResp.Error.Code).To(Equal(http.StatusNotFound))
		Expect(errResp.Error.Message).To(ContainSubstring("does not exist"))
	})

	// sglang puts the error's own fields at the top level, where vLLM wraps them
	// under an "error" key.
	It("Should report an error in sglang's format", func() {
		resp, err := client.Post(baseURL+"/completions", "application/json",
			bytes.NewBufferString(`{"model":"`+common.TestModelName+`","prompt":"hi","max_tokens":0}`))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		var errBody map[string]any
		Expect(json.Unmarshal(body, &errBody)).To(Succeed())
		Expect(errBody).To(HaveKeyWithValue("object", "error"))
		Expect(errBody).To(HaveKey("message"))
		Expect(errBody).NotTo(HaveKey("error"))
	})

	// Every route vLLM's BindHTTP registers, so that a route added there is
	// either implemented here or reported as absent rather than inherited.
	DescribeTable("should not register a vLLM-only route",
		func(method string, route string) {
			req, err := http.NewRequest(method, "http://localhost"+route, http.NoBody)
			Expect(err).NotTo(HaveOccurred())
			req.Header.Set("Content-Type", "application/json")

			resp, err := client.Do(req)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()
			Expect(resp.StatusCode).To(Equal(http.StatusNotFound))
		},
		Entry("generate", http.MethodPost, "/inference/v1/generate"),
		Entry("load_lora_adapter", http.MethodPost, "/v1/load_lora_adapter"),
		Entry("unload_lora_adapter", http.MethodPost, "/v1/unload_lora_adapter"),
		Entry("mooncake query", http.MethodGet, "/query"),
		Entry("sleep", http.MethodPost, "/sleep"),
		Entry("wake_up", http.MethodPost, "/wake_up"),
		Entry("is_sleeping", http.MethodGet, "/is_sleeping"),
		Entry("completions render", http.MethodPost, "/v1/completions/render"),
		Entry("chat completions render", http.MethodPost, "/v1/chat/completions/render"),
		Entry("responses render", http.MethodPost, "/v1/responses/render"),
		Entry("messages render", http.MethodPost, "/v1/messages/render"),
		Entry("chat completions derender", http.MethodPost, "/v1/chat/completions/derender"),
		Entry("completions derender", http.MethodPost, "/v1/completions/derender"),
	)

	It("Should serve System One with SGLang's response shape and served model", func() {
		body := `{"model":"a-different-name","state":"test","questions":{
			"choice":{"type":"choice","criteria":{"first":null,"second":"other"}},
			"score":{"type":"score","criteria":[{"label":"low"},"high"]},
			"noul":{"type":"noul","instructions":"Is this a test?"}}}`
		resp, err := client.Post(baseURL+"/systemone", "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		var result map[string]json.RawMessage
		Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
		Expect(result).To(HaveLen(3))
		Expect(string(result["model"])).To(Equal(fmt.Sprintf("%q", common.TestModelName)))
		var usage api.DecisionUsage
		Expect(json.Unmarshal(result["usage"], &usage)).To(Succeed())
		Expect(usage.InputTokens).To(BeNumerically(">", 0))
		Expect(usage.OutputTokens).To(BeZero())
		var answers map[string]map[string]json.RawMessage
		Expect(json.Unmarshal(result["answers"], &answers)).To(Succeed())
		Expect(answers).To(HaveLen(3))
		Expect(string(answers["choice"]["choice"])).To(Equal(`"first"`))
		for _, kind := range []string{"choice", "score", "noul"} {
			Expect(answers[kind]).NotTo(HaveKey("x_label_mass"), "answer: %s", kind)
		}
		Expect(string(answers["choice"]["probabilities"])).To(MatchJSON(`{"first":0.6666666666666666,"second":0.3333333333333333}`))
		Expect(string(answers["score"]["legend"])).To(MatchJSON(`{"0":{"label":"low"},"1":"high"}`))
		Expect(answers["noul"]).To(HaveKey("noul"))
		Expect(answers["noul"]).NotTo(HaveKey("probabilities"))
		Expect(answers["noul"]).NotTo(HaveKey("confidence"))
	})

	DescribeTable("Should reject System One schema errors with a detail list",
		func(body, errorType, loc string) {
			resp, err := client.Post(baseURL+"/systemone", "application/json", strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
			Expect(resp.StatusCode).To(Equal(http.StatusUnprocessableEntity))
			var result struct {
				Detail []map[string]json.RawMessage `json:"detail"`
			}
			Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
			Expect(result.Detail).NotTo(BeEmpty())
			Expect(string(result.Detail[0]["type"])).To(Equal(fmt.Sprintf("%q", errorType)))
			Expect(string(result.Detail[0]["loc"])).To(MatchJSON(loc))
			Expect(result.Detail[0]).To(HaveKey("msg"))
			Expect(result.Detail[0]).NotTo(HaveKey("input"))
		},
		Entry("missing model", `{"state":"x","questions":{"q":{"type":"choice","criteria":{"a":null}}}}`,
			"missing", `["body","model"]`),
		Entry("null model", `{"model":null,"state":"x","questions":{"q":{"type":"choice","criteria":{"a":null}}}}`,
			"string_type", `["body","model"]`),
		Entry("refused field", `{"model":"m","state":"x","temperature":1,"questions":{"q":{"type":"choice","criteria":{"a":null}}}}`,
			"value_error", `["body","temperature"]`),
		Entry("unknown question field", `{"model":"m","state":"x","questions":{"q":{"type":"choice","criteria":{"a":null},"typo":1}}}`,
			"extra_forbidden", `["body","questions","q","choice","typo"]`),
		Entry("empty noul question", `{"model":"m","state":"x","questions":{"q":{"type":"noul"}}}`,
			"value_error", `["body","questions","q","noul"]`),
		Entry("blank score level", `{"model":"m","state":"x","questions":{"q":{"type":"score","criteria":[" "]}}}`,
			"value_error", `["body","questions","q","score","criteria",0]`),
		Entry("malformed JSON", `{!`, "json_invalid", `["body",1]`),
	)

	It("Should serve more than 64 System One questions", func() {
		questions := make(map[string]any, 65)
		for i := range 65 {
			questions[fmt.Sprintf("q%d", i)] = map[string]string{"type": "noul", "instructions": "Is this a test?"}
		}
		body, err := json.Marshal(map[string]any{"model": common.TestModelName, "state": "x", "questions": questions})
		Expect(err).NotTo(HaveOccurred())
		resp, err := client.Post(baseURL+"/systemone", "application/json", bytes.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		var result struct {
			Answers map[string]api.SystemOneAnswer `json:"answers"`
		}
		Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
		Expect(result.Answers).To(HaveLen(65))
		Expect(result.Answers["q64"].Noul).NotTo(BeNil())
	})

	It("Should reject System One images with SGLang's 400 error object", func() {
		body := `{"model":"m","state":"x","images":["image.png"],"questions":{"q":{"type":"choice","criteria":{"a":null}}}}`
		resp, err := client.Post(baseURL+"/systemone", "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
		var result map[string]json.RawMessage
		Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
		Expect(string(result["object"])).To(Equal(`"error"`))
	})

	It("Should serve Decisions with keyed answers, prompt version, and OpenAI usage", func() {
		body := `{"model":"requested","input":{"text":"test"},"prompt_format_version":1,
			"temperature":2,"return_prompt_token_ids":true,"questions":[
				{"id":"team","type":"choice","question":"Who?","options":[{"name":"billing"},{"name":"shipping"}]},
				{"id":"level","type":"score","question":"How much?","levels":["low","high"]},
				{"id":"urgent","type":"yes_no","question":"Urgent?","no":{"why":"routine"}}
			]}`
		resp, err := client.Post(baseURL+"/decisions", "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		var result sglang.SGLangDecisionsResponse
		Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
		Expect(result.Object).To(Equal("decisions"))
		Expect(result.Model).To(Equal("requested"))
		Expect(result.PromptFormatVersion).To(Equal(1))
		Expect(result.Answers).To(HaveLen(3))
		choice, ok := result.Answers.ByID("team")
		Expect(ok).To(BeTrue())
		Expect(choice.Choice).NotTo(BeNil())
		Expect(*choice.Choice).To(Equal("billing"))
		Expect(choice.LabelMass).To(Equal(1.0))
		Expect(choice.Probabilities["billing"]).To(BeNumerically("~", 0.585786, 0.000001))
		scoreAnswer, ok := result.Answers.ByID("level")
		Expect(ok).To(BeTrue())
		Expect(scoreAnswer.Score).NotTo(BeNil())
		Expect(*scoreAnswer.Score).To(BeNumerically("~", 0.414214, 0.000001))
		urgent, ok := result.Answers.ByID("urgent")
		Expect(ok).To(BeTrue())
		Expect(urgent.Choice).To(BeNil())
		Expect(urgent.Probabilities).To(HaveKey("yes"))
		promptTokens := 0
		for _, answer := range result.Answers {
			Expect(answer.PromptTokenIDs).NotTo(BeEmpty())
			Expect(answer.LabelTokenIDs).To(HaveLen(2))
			Expect(answer.LabelTokenIDs[0]).NotTo(Equal(answer.LabelTokenIDs[1]))
			promptTokens += len(answer.PromptTokenIDs)
		}
		Expect(result.Usage.PromptTokens).To(Equal(promptTokens))
		Expect(result.Usage.TotalTokens).To(Equal(promptTokens))
		Expect(result.Usage.CompletionTokens).To(BeZero())
	})

	It("Should default the Decisions model and omit token IDs unless requested", func() {
		body := `{"input":"x","questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`
		resp, err := client.Post(baseURL+"/decisions", "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		var result sglang.SGLangDecisionsResponse
		Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
		Expect(result.Model).To(Equal("default"))
		answer, ok := result.Answers.ByID("q")
		Expect(ok).To(BeTrue())
		Expect(answer.PromptTokenIDs).To(BeNil())
		Expect(answer.LabelTokenIDs).To(BeNil())
	})

	DescribeTable("Should reject invalid Decisions with SGLang's 400 error object",
		func(body string) {
			resp, err := client.Post(baseURL+"/decisions", "application/json", strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
			Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
			var result map[string]json.RawMessage
			Expect(json.NewDecoder(resp.Body).Decode(&result)).To(Succeed())
			Expect(string(result["object"])).To(Equal(`"error"`))
			Expect(string(result["code"])).To(Equal(`400`))
		},
		Entry("unknown request field", `{"input":"x","unexpected":true,"questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`),
		Entry("unknown question field", `{"input":"x","questions":[{"id":"q","type":"yes_no","question":"Valid?","unexpected":true}]}`),
		Entry("duplicate IDs", `{"input":"x","questions":[{"id":"q","type":"yes_no","question":"A?"},{"id":"q","type":"yes_no","question":"B?"}]}`),
		Entry("zero temperature", `{"input":"x","temperature":0,"questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`),
		Entry("unsupported version", `{"input":"x","prompt_format_version":2,"questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`),
		Entry("non-empty read_kwargs", `{"input":"x","read_kwargs":{"foo":1},"questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`),
		Entry("images", `{"input":"x","images":[{"url":"image.png"}],"questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`),
		Entry("vLLM predicate", `{"model":"m","input":"x","questions":[{"type":"predicate","instructions":"Valid?"}]}`),
		Entry("too few options", `{"input":"x","questions":[{"id":"q","type":"choice","question":"Valid?","options":[{"name":"one"}]}]}`),
		Entry("too few score levels", `{"input":"x","questions":[{"id":"q","type":"score","question":"Valid?","levels":["low"]}]}`),
	)

	It("Should accept null or empty read_kwargs on Decisions", func() {
		for _, field := range []string{`"read_kwargs":null,`, `"read_kwargs":{},`} {
			body := `{"input":"x",` + field + `"questions":[{"id":"q","type":"yes_no","question":"Valid?"}]}`
			resp, err := client.Post(baseURL+"/decisions", "application/json", strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(http.StatusOK), "body: %s", body)
			Expect(resp.Body.Close()).To(Succeed())
		}
	})

	It("Should not serve /detokenize", func() {
		resp, err := client.Post("http://localhost/detokenize", "application/json",
			strings.NewReader(`{"tokens":[1]}`))
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.Body.Close()).To(Succeed())
		Expect(resp.StatusCode).To(Equal(http.StatusNotFound))
	})

	It("Should serve the routes sglang has: /tokenize and /v1/messages/count_tokens", func() {
		for path, body := range map[string]string{
			"/tokenize": `{"model":"` + common.TestModelName + `","prompt":"hi"}`,
			"/v1/messages/count_tokens": `{"model":"` + common.TestModelName +
				`","messages":[{"role":"user","content":"hi"}]}`,
		} {
			resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Body.Close()).To(Succeed())
			Expect(resp.StatusCode).To(Equal(http.StatusOK), "path %s", path)
		}
	})
})

var _ = Describe("sglang engine startup", func() {
	It("Should start with the KV cache enabled", func() {
		_, err := startServerWithArgsAndEnv(context.TODO(), "",
			[]string{"cmd", "--engine", "sglang", "--model", common.TestModelName, "--enable-kvcache", "--page-size", "32"},
			map[string]string{"POD_IP": "localhost"})
		Expect(err).NotTo(HaveOccurred())
	})

	It("Should refuse a config file written for vLLM", func() {
		_, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--engine", "sglang", "--config", "../../manifests/vllm-config.yaml"})
		Expect(err).To(MatchError(ContainSubstring("does not recognize the following configuration key(s)")))
	})

	// Metrics are opt-in under this engine, as they are in sglang, which mounts
	// nothing at /metrics without --enable-metrics.
	DescribeTable("Should serve no metrics route unless metrics are enabled",
		func(args ...string) {
			client, err := startServerWithArgs(context.TODO(),
				append([]string{"cmd", "--engine", "sglang", "--model", common.TestModelName}, args...))
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Get(baseURL + "/metrics")
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()
			Expect(resp.StatusCode).To(Equal(http.StatusNotFound))
		},
		Entry("no flag at all"),
		// Written with "=" or as the negative spelling, since pflag gives a bool
		// flag a NoOptDefVal: in the separate-argument form the value is a
		// positional and the flag is true.
		Entry("turned off explicitly", "--enable-metrics=false"),
		Entry("turned off by its no- form", "--no-enable-metrics"),
	)
})

var _ = Describe("sglang engine failed requests", func() {
	It("Should not count a rejected request in any finished-request metric", func() {
		client, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--engine", "sglang", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--enable-metrics", "--context-length", "7"})
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndTextParams(client, common.TestModelName, "hi", false)
		params.MaxTokens = param.NewOpt(int64(1))
		resp, err := openaiclient.Completions.New(context.TODO(), params)
		Expect(err).NotTo(HaveOccurred())
		promptTokens := resp.Usage.PromptTokens
		generationTokens := resp.Usage.CompletionTokens

		_, params = getOpenAIClientAndTextParams(client, common.TestModelName, strings.Repeat("hello ", 25), false)
		_, err = openaiclient.Completions.New(context.TODO(), params)
		Expect(err).To(HaveOccurred())

		eventuallyThenConsistentlyMetrics(client, func(g Gomega, metricsData string) {
			for _, metric := range []string{
				sglang.SGLangRequestsTotalMetricName,
				sglang.SGLangE2EReqLatencyMetricName + "_count",
			} {
				g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="false",model_name="%s"} 1`,
					metric, common.TestModelName)))
			}
			for _, metric := range []string{
				sglang.SGLangPromptTokensHistMetricName,
				sglang.SGLangUncachedPromptTokensHistMetricName,
				sglang.SGLangGenerationTokensHistMetricName,
			} {
				g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{model_name="%s"} 1`,
					metric, common.TestModelName)))
			}
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="false",model_name="%s"} %d`,
				sglang.SGLangPromptTokensTotalMetricName, common.TestModelName, promptTokens)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="false",model_name="%s"} %d`,
				sglang.SGLangGenerationTokensTotalMetricName, common.TestModelName, generationTokens)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{is_streaming="false",model_name="%s"} 1`,
				sglang.SGLangTTFTMetricName, common.TestModelName)))
		})
	})
})

var _ = Describe("sglang engine queued requests", func() {
	It("Should include the time a request waits in the queue in the time to first token", func() {
		ctx := context.TODO()
		ttft := 1500 * time.Millisecond
		client, err := startServerWithArgs(ctx,
			[]string{"cmd", "--engine", "sglang", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--enable-metrics", "--time-to-first-token", ttft.String(), "--max-running-requests", "1"})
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

		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			// The first request reports its prefill time (1.5s). The second one also
			// reports the time it waited for the first (about one prefill), so about 3s.
			// Check the total (about 4.5s) with a tolerance so a slow machine does not
			// fail the test. Without the queue time the total would be about 3s.
			labels := fmt.Sprintf(`{is_streaming="false",model_name="%s"}`, common.TestModelName)
			g.Expect(metricsData).To(ContainSubstring(sglang.SGLangTTFTMetricName + "_count" + labels + " 2"))
			total := findFloatMetric(strings.Split(metricsData, "\n"), sglang.SGLangTTFTMetricName+"_sum"+labels)
			g.Expect(total).To(HaveValue(BeNumerically("~", 3*ttft.Seconds(), 0.5)))
		})
	})
})
