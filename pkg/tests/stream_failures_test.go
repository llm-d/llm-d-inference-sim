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
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
)

// streamedFrame holds the fields of a streamed chat or text completion frame
// that the mid-stream failure specs look at.
type streamedFrame struct {
	Choices []struct {
		Text         string  `json:"text"`
		FinishReason *string `json:"finish_reason"`
		Delta        struct {
			Content string `json:"content"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *struct {
		CompletionTokens int `json:"completion_tokens"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
		Code    int    `json:"code"`
	} `json:"error"`
}

// streamedResult is what a client read from a streamed response.
type streamedResult struct {
	status int
	// frames are the data payloads received, [DONE] excluded.
	frames []streamedFrame
	// done reports whether the stream ended with data: [DONE].
	done bool
	// readErr is the error that ended the read, nil when the response ended.
	readErr error
	// body is the response body of a request that was not streamed.
	body []byte
}

// tokens returns the content tokens the frames carried, one per frame with content.
func (r streamedResult) tokens() []string {
	var tokens []string
	for _, frame := range r.frames {
		for _, choice := range frame.Choices {
			if text := choice.Delta.Content + choice.Text; text != "" {
				tokens = append(tokens, text)
			}
		}
	}
	return tokens
}

// finishReasons returns the finish reasons the frames carried.
func (r streamedResult) finishReasons() []string {
	var reasons []string
	for _, frame := range r.frames {
		for _, choice := range frame.Choices {
			if choice.FinishReason != nil {
				reasons = append(reasons, *choice.FinishReason)
			}
		}
	}
	return reasons
}

var _ = Describe("Mid-stream failures", func() {
	const prompt = "one two three four five six seven eight"
	chatBody := fmt.Sprintf(`{"model": "%s", "stream": true, "stream_options": {"include_usage": true}, `+
		`"messages": [{"role": "user", "content": "%s"}]}`, common.TestModelName, prompt)
	textBody := fmt.Sprintf(`{"model": "%s", "stream": true, "prompt": "%s"}`, common.TestModelName, prompt)

	startServer := func(extraArgs ...string) *http.Client {
		args := append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}, extraArgs...)
		client, err := startServerWithArgs(context.TODO(), args)
		Expect(err).NotTo(HaveOccurred())
		return client
	}

	// post sends body to path with the given X-Stream-Failure value, unless it
	// is empty, and reads the response for at most timeout.
	post := func(client *http.Client, path, body, failure string, timeout time.Duration) streamedResult {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://localhost"+path, strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		req.Header.Set("Content-Type", "application/json")
		if failure != "" {
			req.Header.Set(communication.XStreamFailureHeader, failure)
		}
		resp, err := client.Do(req)
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		result := streamedResult{status: resp.StatusCode}
		if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
			result.body, result.readErr = io.ReadAll(resp.Body)
			return result
		}
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			payload, ok := strings.CutPrefix(scanner.Text(), "data: ")
			if !ok {
				continue
			}
			if payload == "[DONE]" {
				result.done = true
				continue
			}
			var frame streamedFrame
			Expect(json.Unmarshal([]byte(payload), &frame)).To(Succeed(), payload)
			result.frames = append(result.frames, frame)
		}
		result.readErr = scanner.Err()
		return result
	}

	chat := func(client *http.Client, failure string) streamedResult {
		return post(client, "/v1/chat/completions", chatBody, failure, 5*time.Second)
	}

	Context("from the request header", forEachEngine(func() {
		// Each engine's specs use their own header values, since a value fails
		// only the first request in the process that carries it.
		It("should drop the connection after N tokens on disconnect", func() {
			result := chat(startServer(), "disconnect;after=3;id=disconnect-"+currentEngine)
			Expect(result.status).To(Equal(http.StatusOK))
			Expect(result.tokens()).To(Equal([]string{"one ", "two ", "three "}))
			Expect(result.done).To(BeFalse())
			Expect(result.readErr).To(HaveOccurred())
		})

		It("should send an error frame and end the stream after N tokens on error_event", func() {
			result := chat(startServer(), "error_event;after=3;id=error_event-"+currentEngine)
			Expect(result.readErr).NotTo(HaveOccurred())
			Expect(result.tokens()).To(Equal([]string{"one ", "two ", "three "}))
			last := result.frames[len(result.frames)-1]
			Expect(last.Error).NotTo(BeNil())
			Expect(last.Error.Message).To(Equal("Internal server error"))
			Expect(result.done).To(BeTrue())
		})

		It("should end the choice with the abort finish reason after N tokens on abort", func() {
			result := chat(startServer(), "abort;after=3;id=abort-"+currentEngine)
			Expect(result.readErr).NotTo(HaveOccurred())
			Expect(result.tokens()).To(Equal([]string{"one ", "two ", "three "}))
			Expect(result.finishReasons()).To(Equal([]string{common.AbortFinishReason}))
			usage := result.frames[len(result.frames)-1].Usage
			Expect(usage).NotTo(BeNil())
			Expect(usage.CompletionTokens).To(Equal(3))
			Expect(result.done).To(BeTrue())
		})

		It("should stop sending after N tokens and keep the connection open on stall", func() {
			result := post(startServer(), "/v1/chat/completions", chatBody, "stall;after=3;id=stall-"+currentEngine, 500*time.Millisecond)
			Expect(result.tokens()).To(Equal([]string{"one ", "two ", "three "}))
			Expect(result.done).To(BeFalse())
			Expect(result.readErr).To(MatchError(context.DeadlineExceeded))
		})

		It("should not use a value up on a request rejected before its stream starts", func() {
			client := startServer()
			value := "abort;after=2;id=rejected-" + currentEngine
			body := fmt.Sprintf(`{"model": "no-such-model", "stream": true, "messages": [{"role": "user", "content": "%s"}]}`,
				prompt)
			Expect(post(client, "/v1/chat/completions", body, value, 5*time.Second).status).To(Equal(http.StatusNotFound))
			Expect(chat(client, value).finishReasons()).To(Equal([]string{common.AbortFinishReason}))
		})

		It("should fail a text completion too", func() {
			result := post(startServer(), "/v1/completions", textBody, "error_event;after=2;id=text-"+currentEngine, 5*time.Second)
			Expect(result.tokens()).To(Equal([]string{"one ", "two "}))
			Expect(result.frames[len(result.frames)-1].Error).NotTo(BeNil())
		})
	}))

	Context("on vllm", withEngine(vllmEngine, func() {
		It("should fail only the first request with a given header value", func() {
			client := startServer()
			Expect(chat(client, "abort;after=2;id=once").finishReasons()).To(Equal([]string{common.AbortFinishReason}))
			retry := chat(client, "abort;after=2;id=once")
			Expect(retry.finishReasons()).To(Equal([]string{common.StopFinishReason}))
			Expect(retry.tokens()).To(HaveLen(8))
			// Another value fails again.
			Expect(chat(client, "abort;after=2;id=twice").finishReasons()).To(Equal([]string{common.AbortFinishReason}))
		})

		It("should end the last chunk before the failure at N tokens when chunks hold several tokens", func() {
			result := chat(startServer("--stream-interval", "3"), "disconnect;after=2;id=interval")
			Expect(strings.Join(result.tokens(), "")).To(Equal("one two "))
		})

		It("should not fail a choice that ends before N tokens", func() {
			result := chat(startServer(), "error_event;after=100;id=short")
			Expect(result.finishReasons()).To(Equal([]string{common.StopFinishReason}))
			Expect(result.tokens()).To(HaveLen(8))
		})

		DescribeTable("should reject an invalid header value",
			func(value, message string) {
				result := chat(startServer(), value)
				Expect(result.status).To(Equal(http.StatusBadRequest))
				Expect(apiErrorFromBody(result.body).Message).To(ContainSubstring(message))
			},
			Entry("an unknown type", "drop;after=2", `unknown failure type "drop"`),
			Entry("no token count", "abort", "missing after=<N>"),
			Entry("a token count below 1", "abort;after=0", `after must be a positive integer, got "0"`),
			Entry("an unknown parameter", "abort;after=2;delay=1", `unknown parameter "delay"`),
		)

		It("should ignore the header on a request that is not streamed", func() {
			client := startServer()
			body := fmt.Sprintf(`{"model": "%s", "messages": [{"role": "user", "content": "%s"}]}`,
				common.TestModelName, prompt)
			result := post(client, "/v1/chat/completions", body, "abort;after=2;id=unary", 5*time.Second)
			Expect(result.status).To(Equal(http.StatusOK))
			Expect(string(result.body)).To(ContainSubstring(`"finish_reason":"stop"`))
			// The value was not used up by the request it did not apply to.
			Expect(chat(client, "abort;after=2;id=unary").finishReasons()).To(Equal([]string{common.AbortFinishReason}))
		})

		It("should not use a value up on a request failed by --failure-injection-rate", func() {
			client := startServer("--failure-injection-rate", "100", "--failure-types", common.FailureTypeRateLimit)
			Expect(chat(client, "abort;after=2;id=injected").status).To(Equal(http.StatusTooManyRequests))
			resp := postAdminConfig(client, `{"failure-injection-rate": 0}`)
			Expect(resp.Body.Close()).To(Succeed())
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			Expect(chat(client, "abort;after=2;id=injected").finishReasons()).To(Equal([]string{common.AbortFinishReason}))
		})

		It("should report the abort finish reason at 0 in fake metrics that leave it out", func() {
			client := startServer("--fake-metrics", `{"request-success-total":{"stop":2}}`)
			eventuallyMetrics(client, func(g Gomega, metricsData string) {
				g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(
					`vllm:request_success_total{finished_reason="abort",model_name="%s"} 0`, common.TestModelName)))
			})
		})

		It("should accept the abort finish reason in fake metrics", func() {
			client := startServer("--fake-metrics", `{"request-success-total":{"stop":2,"abort":1}}`)
			eventuallyMetrics(client, func(g Gomega, metricsData string) {
				g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(
					`vllm:request_success_total{finished_reason="abort",model_name="%s"} 1`, common.TestModelName)))
			})
		})

		It("should count an aborted request as finished with the abort reason", func() {
			client := startServer()
			chat(client, "abort;after=3;id=abort-metrics")
			eventuallyMetrics(client, func(g Gomega, metricsData string) {
				g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(
					`vllm:request_success_total{finished_reason="abort",model_name="%s"} 1`, common.TestModelName)))
			})
		})

		DescribeTable("should count a cut-off request as failed, not finished",
			func(failure string, timeout time.Duration) {
				client := startServer()
				post(client, "/v1/chat/completions", chatBody, failure, timeout)
				eventuallyMetrics(client, func(g Gomega, metricsData string) {
					g.Expect(metricsData).To(ContainSubstring(
						getCountMetricLine(common.TestModelName, "vllm:num_requests_running", 0)))
					g.Expect(metricsData).NotTo(MatchRegexp(`vllm:request_success_total\{[^}]*\} [1-9]`))
				})
			},
			Entry("disconnect", "disconnect;after=3;id=disconnect-metrics", 5*time.Second),
			Entry("error_event", "error_event;after=3;id=error-metrics", 5*time.Second),
			Entry("stall", "stall;after=3;id=stall-metrics", 500*time.Millisecond),
		)
	}))

	Context("from the configuration", withEngine(vllmEngine, func() {
		It("should fail every streamed request at the configured rate, type and token count", func() {
			client := startServer("--stream-failure-injection-rate", "100", "--stream-failure-types", "abort",
				"--stream-failure-after-tokens", "2")
			result := chat(client, "")
			Expect(result.tokens()).To(HaveLen(2))
			Expect(result.finishReasons()).To(Equal([]string{common.AbortFinishReason}))
		})

		It("should draw the token count from the configured range", func() {
			client := startServer("--stream-failure-injection-rate", "100", "--stream-failure-types", "abort",
				"--stream-failure-after-tokens", "2", "--stream-failure-after-tokens-max", "4")
			for range 10 {
				Expect(len(chat(client, "").tokens())).To(BeNumerically("~", 3, 1))
			}
		})

		It("should apply the existing failure injection first", func() {
			client := startServer("--failure-injection-rate", "100", "--failure-types", common.FailureTypeRateLimit,
				"--stream-failure-injection-rate", "100")
			Expect(chat(client, "").status).To(Equal(http.StatusTooManyRequests))
		})

		It("should leave requests that are not streamed alone", func() {
			client := startServer("--stream-failure-injection-rate", "100", "--stream-failure-types", "abort",
				"--stream-failure-after-tokens", "2")
			body := fmt.Sprintf(`{"model": "%s", "messages": [{"role": "user", "content": "%s"}]}`,
				common.TestModelName, prompt)
			result := post(client, "/v1/chat/completions", body, "", 5*time.Second)
			Expect(string(result.body)).To(ContainSubstring(`"finish_reason":"stop"`))
		})

		It("should apply a rate set through /admin/config", func() {
			client := startServer()
			Expect(chat(client, "").finishReasons()).To(Equal([]string{common.StopFinishReason}))
			resp := postAdminConfig(client, `{"stream-failure-injection-rate": 100, "stream-failure-types": ["error_event"], `+
				`"stream-failure-after-tokens": 2}`)
			Expect(resp.Body.Close()).To(Succeed())
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			result := chat(client, "")
			Expect(result.tokens()).To(HaveLen(2))
			Expect(result.frames[len(result.frames)-1].Error).NotTo(BeNil())
		})
	}))
})
