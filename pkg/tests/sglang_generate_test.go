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
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/sglang"
)

const (
	routedRankOverrideHeader  = "x-override-routed-dp-rank"
	requestHeaderOverridesEnv = "SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES"
)

// generateOutput is one /generate response body or stream event.
type generateOutput struct {
	Text      string   `json:"text"`
	OutputIDs []uint32 `json:"output_ids"`
	MetaInfo  struct {
		ID               string         `json:"id"`
		FinishReason     map[string]any `json:"finish_reason"`
		PromptTokens     int            `json:"prompt_tokens"`
		CompletionTokens int            `json:"completion_tokens"`
		CachedTokens     *int           `json:"cached_tokens"`
		DPRank           *int           `json:"dp_rank"`
	} `json:"meta_info"`
}

// postGenerate posts body to /generate and returns the response and its body.
func postGenerate(client *http.Client, body string, headers map[string]string) (*http.Response, string) {
	req, err := http.NewRequest(http.MethodPost, "http://localhost/generate", strings.NewReader(body))
	Expect(err).NotTo(HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	for name, value := range headers {
		req.Header.Set(name, value)
	}
	resp, err := client.Do(req)
	Expect(err).NotTo(HaveOccurred())
	data, err := io.ReadAll(resp.Body)
	Expect(err).NotTo(HaveOccurred())
	Expect(resp.Body.Close()).To(Succeed())
	return resp, string(data)
}

func parseGenerate(body string) generateOutput {
	var out generateOutput
	ExpectWithOffset(1, json.Unmarshal([]byte(body), &out)).To(Succeed(), body)
	return out
}

// generateEvents returns the data of every event of a stream, which must end
// with [DONE], without that last one.
func generateEvents(body string) []string {
	var events []string
	for event := range strings.SplitSeq(strings.TrimSuffix(body, "\n\n"), "\n\n") {
		data, ok := strings.CutPrefix(event, "data: ")
		ExpectWithOffset(1, ok).To(BeTrue(), "event %q", event)
		events = append(events, data)
	}
	last := len(events) - 1
	ExpectWithOffset(1, events[last]).To(Equal("[DONE]"))
	return events[:last]
}

var _ = Describe("sglang /generate", func() {
	args := func(extra ...string) []string {
		return append([]string{"cmd", "--engine", "sglang", "--model", common.TestModelName,
			"--mode", common.ModeEcho}, extra...)
	}

	Context("requests", func() {
		var client *http.Client

		BeforeEach(func() {
			var err error
			client, err = startServerWithArgs(context.TODO(), args())
			Expect(err).NotTo(HaveOccurred())
		})

		It("answers a text prompt", func() {
			resp, body := postGenerate(client, `{"text":"This is a test."}`, nil)
			Expect(resp.StatusCode).To(Equal(http.StatusOK), body)

			out := parseGenerate(body)
			Expect(out.Text).To(Equal("This is a test."))
			Expect(out.OutputIDs).NotTo(BeEmpty())
			Expect(out.MetaInfo.ID).NotTo(BeEmpty())
			Expect(out.MetaInfo.PromptTokens).To(Equal(len(out.OutputIDs)))
			Expect(out.MetaInfo.CompletionTokens).To(Equal(len(out.OutputIDs)))
			Expect(out.MetaInfo.CachedTokens).To(HaveValue(Equal(0)))
			Expect(out.MetaInfo.DPRank).To(BeNil())
			Expect(out.MetaInfo.FinishReason).To(Equal(map[string]any{"type": "stop", "matched": nil}))
		})

		It("answers an input_ids prompt, which wins over text", func() {
			resp, body := postGenerate(client, `{"text":"one two three four","input_ids":[7,8,9]}`, nil)
			Expect(resp.StatusCode).To(Equal(http.StatusOK), body)

			out := parseGenerate(body)
			Expect(out.OutputIDs).To(Equal([]uint32{7, 8, 9}))
			Expect(out.MetaInfo.PromptTokens).To(Equal(3))
		})

		It("cuts the output at sampling_params.max_new_tokens", func() {
			resp, body := postGenerate(client,
				`{"input_ids":[7,8,9],"sampling_params":{"max_new_tokens":2}}`, nil)
			Expect(resp.StatusCode).To(Equal(http.StatusOK), body)

			out := parseGenerate(body)
			Expect(out.OutputIDs).To(Equal([]uint32{7, 8}))
			Expect(out.MetaInfo.CompletionTokens).To(Equal(2))
			Expect(out.MetaInfo.FinishReason).To(Equal(
				map[string]any{"type": "length", "length": 2.0, "ignored_stop": nil}))
		})

		DescribeTable("generates up to SGLang's default without max_new_tokens",
			func(samplingParams string, expected int) {
				ids := strings.TrimSuffix(strings.Repeat("7,", 200), ",")
				resp, body := postGenerate(client, `{"input_ids":[`+ids+`],"sampling_params":`+samplingParams+`}`, nil)
				Expect(resp.StatusCode).To(Equal(http.StatusOK), body)
				Expect(parseGenerate(body).OutputIDs).To(HaveLen(expected))
			},
			Entry("no sampling params", `null`, 128),
			Entry("a missing max_new_tokens", `{}`, 128),
			Entry("a null max_new_tokens, which sets no limit", `{"max_new_tokens":null}`, 200),
		)

		It("streams the output generated so far in every event", func() {
			resp, body := postGenerate(client, `{"input_ids":[7,8,9],"stream":true}`, nil)
			Expect(resp.StatusCode).To(Equal(http.StatusOK), body)
			Expect(resp.Header.Get("Content-Type")).To(Equal("text/event-stream"))

			events := generateEvents(body)
			Expect(events).To(HaveLen(3))
			for i, event := range events {
				out := parseGenerate(event)
				Expect(out.OutputIDs).To(Equal([]uint32{7, 8, 9}[:i+1]))
				Expect(out.Text).To(Equal([]string{"7,", "7,8,", "7,8,9"}[i]))
				Expect(out.MetaInfo.PromptTokens).To(Equal(3))
				Expect(out.MetaInfo.CompletionTokens).To(Equal(i + 1))
				if i < 2 {
					Expect(event).To(ContainSubstring(`"finish_reason":null`))
				} else {
					Expect(out.MetaInfo.FinishReason).To(HaveKeyWithValue("type", "stop"))
				}
			}
		})

		DescribeTable("rejects a request it cannot serve",
			func(body, message string) {
				resp, data := postGenerate(client, body, nil)
				Expect(resp.StatusCode).To(Equal(http.StatusBadRequest), data)
				Expect(data).To(MatchJSON(`{"error":{"message":"` + message + `"}}`))
			},
			Entry("no prompt", `{}`, "Either text, input_ids or input_embeds should be provided."),
			Entry("empty input_ids", `{"input_ids":[]}`, "input_ids cannot be empty."),
			// With one rank only rank 0 exists.
			Entry("a rank past the only one", `{"text":"hi","routed_dp_rank":1}`,
				"routed_dp_rank=1 out of range [0, 1)"),
			Entry("a batch of texts", `{"text":["a","b"]}`,
				"Failed to read and parse request body, batch requests are not simulated on /generate"),
			Entry("a batch of input_ids", `{"input_ids":[[1],[2]]}`,
				"Failed to read and parse request body, batch requests are not simulated on /generate"),
			Entry("parallel sampling", `{"text":"hi","sampling_params":{"n":2}}`,
				"n > 1 is not simulated on /generate"),
		)

		It("reports the error of a streaming request in band", func() {
			resp, body := postGenerate(client, `{"text":"hi","stream":true,"routed_dp_rank":1}`, nil)
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			Expect(resp.Header.Get("Content-Type")).To(Equal("text/event-stream"))
			events := generateEvents(body)
			Expect(events).To(HaveLen(1))
			Expect(events[0]).To(MatchJSON(`{"error":{"message":"routed_dp_rank=1 out of range [0, 1)",` +
				`"type":"invalid_request_error","code":400,"retryable":false}}`))
		})

		It("reports a prompt over the context length of a streaming request in band", func() {
			ids := strings.TrimSuffix(strings.Repeat("7,", 2000), ",")
			resp, body := postGenerate(client, `{"input_ids":[`+ids+`],"stream":true}`, nil)
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			events := generateEvents(body)
			Expect(events).To(HaveLen(1))
			Expect(events[0]).To(ContainSubstring(`"type":"invalid_request_error"`))
		})

		It("accepts rank 0 with one rank", func() {
			resp, body := postGenerate(client, `{"text":"hi","routed_dp_rank":0}`, nil)
			Expect(resp.StatusCode).To(Equal(http.StatusOK), body)
		})
	})

	It("reports zero cached tokens and metrics for empty prompts with the KV cache enabled", func() {
		client, err := startServerWithArgsAndEnv(context.TODO(), "",
			[]string{"cmd", "--engine", "sglang", "--model", common.TestModelName,
				"--enable-kvcache", "--enable-metrics", "--kv-events-config", "{}"},
			map[string]string{"POD_IP": "127.0.0.1"})
		Expect(err).NotTo(HaveOccurred())

		resp, body := postGenerate(client, `{"text":""}`, nil)
		Expect(resp.StatusCode).To(Equal(http.StatusOK), body)
		out := parseGenerate(body)
		Expect(out.MetaInfo.PromptTokens).To(BeZero())
		Expect(out.MetaInfo.CachedTokens).To(HaveValue(BeZero()))

		resp, body = postGenerate(client, `{"text":"","stream":true}`, nil)
		Expect(resp.StatusCode).To(Equal(http.StatusOK), body)
		Expect(resp.Header.Get("Content-Type")).To(Equal("text/event-stream"))
		events := generateEvents(body)
		Expect(events).NotTo(BeEmpty())
		for _, event := range events {
			streamOut := parseGenerate(event)
			Expect(streamOut.MetaInfo.PromptTokens).To(BeZero())
			Expect(streamOut.MetaInfo.CachedTokens).To(HaveValue(BeZero()))
		}

		eventuallyThenConsistentlyMetrics(client, func(g Gomega, metricsData string) {
			// Wait for both histogram counts before asserting sums and prefix-cache metrics.
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{model_name="%s"} 2`,
				sglang.SGLangPromptTokensHistMetricName, common.TestModelName)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{model_name="%s"} 2`,
				sglang.SGLangUncachedPromptTokensHistMetricName, common.TestModelName)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_sum{model_name="%s"} 0`,
				sglang.SGLangPromptTokensHistMetricName, common.TestModelName)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_sum{model_name="%s"} 0`,
				sglang.SGLangUncachedPromptTokensHistMetricName, common.TestModelName)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, sglang.SGLangPageSizeMetricName, 1)))
			g.Expect(metricsData).To(ContainSubstring(
				getCountMetricLine(common.TestModelName, sglang.SGLangCacheHitRateMetricName, 0)))
			g.Expect(metricsData).NotTo(ContainSubstring(sglang.SGLangCachedTokensTotalMetricName + "{"))
		})
	})

	It("is not served by the vllm engine", func() {
		client, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--engine", "vllm", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		resp, _ := postGenerate(client, `{"text":"hi"}`, nil)
		Expect(resp.StatusCode).To(Equal(http.StatusNotFound))
	})

	Context("data-parallel rank", func() {
		start := func(extra ...string) *http.Client {
			client, _, err := startSinglePortDataParallelServer(context.TODO(),
				args(append([]string{"--data-parallel-size", "3", "--data-parallel-single-port"}, extra...)...))
			Expect(err).NotTo(HaveOccurred())
			return client
		}
		expectRank := func(client *http.Client, body string, headers map[string]string, rank int) {
			resp, data := postGenerate(client, body, headers)
			ExpectWithOffset(1, resp.StatusCode).To(Equal(http.StatusOK), data)
			ExpectWithOffset(1, parseGenerate(data).MetaInfo.DPRank).To(HaveValue(Equal(rank)))
			ExpectWithOffset(1, resp.Header.Get(communication.ServedDataParallelRankHeader)).To(Equal(string(rune('0' + rank))))
		}

		It("comes from routed_dp_rank in the body", func() {
			client := start()
			for _, rank := range []int{2, 0, 1, 2} {
				expectRank(client, `{"text":"hi","routed_dp_rank":`+string(rune('0'+rank))+`}`, nil, rank)
			}
		})

		It("does not come from x-data-parallel-rank", func() {
			client := start()
			headers := map[string]string{communication.DataParallelRankHeader: "2"}
			expectRank(client, `{"text":"hi","routed_dp_rank":1}`, headers, 1)
			// Without a rank in the body the ranks take turns whatever the header names.
			for _, rank := range []int{0, 1, 2} {
				expectRank(client, `{"text":"hi"}`, headers, rank)
			}
			// Nor is its value checked.
			expectRank(client, `{"text":"hi"}`, map[string]string{communication.DataParallelRankHeader: "9"}, 0)
		})

		It("ignores the override header by default", func() {
			client := start()
			expectRank(client, `{"text":"hi","routed_dp_rank":1}`, map[string]string{routedRankOverrideHeader: "2"}, 1)
			expectRank(client, `{"text":"hi","routed_dp_rank":1}`, map[string]string{routedRankOverrideHeader: "one"}, 1)
		})

		DescribeTable("comes from the override header over the body when overrides are on",
			func(env string, extra ...string) {
				if env != "" {
					Expect(os.Setenv(requestHeaderOverridesEnv, env)).To(Succeed())
					DeferCleanup(os.Unsetenv, requestHeaderOverridesEnv)
				}
				client := start(extra...)
				override := map[string]string{routedRankOverrideHeader: "2"}
				expectRank(client, `{"text":"hi","routed_dp_rank":1}`, override, 2)
				expectRank(client, `{"text":"hi"}`, override, 2)
				// It also replaces a rank that is out of range.
				expectRank(client, `{"text":"hi","routed_dp_rank":7}`, override, 2)
				expectRank(client, `{"text":"hi","routed_dp_rank":1}`, nil, 1)
			},
			Entry("by the environment variable", "1"),
			Entry("by the flag", "", "--enable-request-header-overrides"),
		)

		It("rejects a rank out of range without giving up a turn", func() {
			client := start("--enable-request-header-overrides")
			expectRank(client, `{"text":"hi"}`, nil, 0)
			for _, rank := range []string{"3", "-1"} {
				expected := `{"error":{"message":"routed_dp_rank=` + rank + ` out of range [0, 3)"}}`
				resp, body := postGenerate(client, `{"text":"hi","routed_dp_rank":`+rank+`}`, nil)
				Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
				Expect(body).To(MatchJSON(expected))

				resp, body = postGenerate(client, `{"text":"hi"}`, map[string]string{routedRankOverrideHeader: rank})
				Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
				Expect(body).To(MatchJSON(expected))
			}
			expectRank(client, `{"text":"hi"}`, nil, 1)
		})

		It("rejects an override header that is not an integer, before a stream starts", func() {
			client := start("--enable-request-header-overrides")
			for _, value := range []string{"one", ""} {
				resp, body := postGenerate(client, `{"text":"hi","stream":true}`,
					map[string]string{routedRankOverrideHeader: value})
				Expect(resp.StatusCode).To(Equal(http.StatusBadRequest), "value %q: %s", value, body)
				var out map[string]any
				Expect(json.Unmarshal([]byte(body), &out)).To(Succeed())
				Expect(out).To(HaveKeyWithValue("object", "error"))
				Expect(out).To(HaveKeyWithValue("type", "400"))
				Expect(out).To(HaveKeyWithValue("code", 400.0))
				Expect(out["message"]).To(HavePrefix("invalid x-override-routed-dp-rank header '" + value + "'"))
			}
		})

		It("still comes from x-data-parallel-rank on the OpenAI routes", func() {
			client := start("--enable-request-header-overrides")
			req, err := http.NewRequest(http.MethodPost, "http://localhost/v1/completions",
				strings.NewReader(`{"prompt":"hello","max_tokens":2,"routed_dp_rank":1}`))
			Expect(err).NotTo(HaveOccurred())
			req.Header.Set(communication.DataParallelRankHeader, "2")
			req.Header.Set(routedRankOverrideHeader, "0")
			resp, err := client.Do(req)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Body.Close()).To(Succeed())
			Expect(resp.Header.Get(communication.ServedDataParallelRankHeader)).To(Equal("2"))
		})
	})
})
