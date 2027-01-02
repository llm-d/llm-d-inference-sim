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
	"context"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

var _ = Describe("gRPC Metrics", Ordered, withEngine(vllmEngine, func() {

	It("should send correct running and waiting requests metrics via gRPC", func() {
		// Three requests, only two can run in parallel, we expect
		// two running requests and one waiting request in the metrics
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--time-to-first-token", "3s", "--max-num-seqs", "2"}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeRandom, args, nil)
		Expect(err).NotTo(HaveOccurred())

		maxTokens := uint32(128)
		req := pb.GenerateRequest{
			RequestId: "grpc-metrics-test",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
			SamplingParams: &pb.SamplingParams{
				MaxTokens: &maxTokens,
			},
		}

		for range 3 {
			go func() {
				defer GinkgoRecover()
				out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
				err := comm.Generate(&req, &out)
				Expect(err).NotTo(HaveOccurred())
			}()
		}

		Eventually(func(g Gomega) {
			metricsResp, err := httpClient.Get(metricsUrl)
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

	It("should stop running a streamed gRPC request once the client goes away", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
			"--inter-token-latency", "50ms"}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		// Echoing all 200 prompt tokens takes 10s, far longer than eventuallyMetrics waits.
		inputIDs := make([]uint32, 200)
		for i := range inputIDs {
			inputIDs[i] = uint32(i + 1)
		}
		maxTokens := uint32(len(inputIDs))
		req := pb.GenerateRequest{
			RequestId: "grpc-disconnect-test",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: inputIDs,
				},
			},
			SamplingParams: &pb.SamplingParams{
				MaxTokens: &maxTokens,
			},
			Stream: true,
		}

		streamCtx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		generateDone := make(chan struct{})
		go func() {
			defer close(generateDone)
			out := mockGenerateServer{start: time.Now(), ctx: streamCtx}
			_ = comm.Generate(&req, &out)
		}()

		eventuallyMetrics(httpClient, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 1)))
		})

		cancel()

		eventuallyMetrics(httpClient, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 0)))
		})
		Eventually(generateDone).Should(BeClosed())
	})

	It("should stop a gRPC request cancelled during its time to first token", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
			"--time-to-first-token", "10s"}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		maxTokens := uint32(4)
		req := pb.GenerateRequest{
			RequestId: "grpc-ttft-abort-test",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
			SamplingParams: &pb.SamplingParams{
				MaxTokens: &maxTokens,
			},
		}

		callCtx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		generateErr := make(chan error, 1)
		go func() {
			defer GinkgoRecover()
			out := mockGenerateServer{start: time.Now(), ctx: callCtx}
			generateErr <- comm.Generate(&req, &out)
		}()

		eventuallyMetrics(httpClient, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 1)))
		})

		cancel()

		Eventually(generateErr).Should(Receive(WithTransform(status.Code, Equal(codes.Canceled))))
		eventuallyMetrics(httpClient, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLME2EReqLatencyMetricName+"_count", 1)))
		})
	})

	It("should drop a gRPC request cancelled while it is queued", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
			"--time-to-first-token", "10s", "--max-num-seqs", "1"}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		maxTokens := uint32(4)
		newReq := func(id string) *pb.GenerateRequest {
			return &pb.GenerateRequest{
				RequestId: id,
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						InputIds: []uint32{32, 45, 78, 13},
					},
				},
				SamplingParams: &pb.SamplingParams{
					MaxTokens: &maxTokens,
				},
			}
		}

		runningCtx, cancelRunning := context.WithCancel(context.Background())
		DeferCleanup(cancelRunning)
		runningErr := make(chan error, 1)
		go func() {
			defer GinkgoRecover()
			out := mockGenerateServer{start: time.Now(), ctx: runningCtx}
			runningErr <- comm.Generate(newReq("grpc-running"), &out)
		}()
		eventuallyMetrics(httpClient, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 1)))
		})

		queuedCtx, cancelQueued := context.WithCancel(context.Background())
		DeferCleanup(cancelQueued)
		queuedErr := make(chan error, 1)
		go func() {
			defer GinkgoRecover()
			out := mockGenerateServer{start: time.Now(), ctx: queuedCtx}
			queuedErr <- comm.Generate(newReq("grpc-queued"), &out)
		}()
		eventuallyMetrics(httpClient, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqWaitingMetricName, 1)))
		})

		// Cancelling the running request frees its worker, which then drops the
		// cancelled queued request.
		cancelQueued()
		cancelRunning()

		Eventually(runningErr).Should(Receive(WithTransform(status.Code, Equal(codes.Canceled))))
		Eventually(queuedErr).Should(Receive(WithTransform(status.Code, Equal(codes.Canceled))))
		eventuallyMetrics(httpClient, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqRunningMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqWaitingMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMReqQueueTimeMetricName+"_count", 1)))
			// Only the running request is reported as failed; the dropped one never ran.
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLME2EReqLatencyMetricName+"_count", 1)))
		})
	})

	It("should send correct token metrics via gRPC", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		maxTokens := uint32(25)
		inputTokens := []uint32{32, 45, 78, 13, 99, 100, 101, 102, 103, 104,
			105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115}
		expectedPromptTokensCnt := len(inputTokens)

		req := pb.GenerateRequest{
			RequestId: "grpc-token-metrics",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: inputTokens,
				},
			},
			SamplingParams: &pb.SamplingParams{
				MaxTokens: &maxTokens,
			},
		}

		out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
		err = comm.Generate(&req, &out)
		Expect(err).NotTo(HaveOccurred())

		Eventually(func(g Gomega) {
			metricsResp, err := httpClient.Get(metricsUrl)
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

			data, err := io.ReadAll(metricsResp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)

			// Check prompt tokens and max tokens bucket distributions
			buckets := metrics.BuildBuckets(1024, vllm.TokenBucketMantissas)
			for _, boundary := range buckets {
				if boundary <= 20 {
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMPromptTokensMetricName, boundary, 0)))
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMParamMaxTokensMetricName, boundary, 0)))
				} else {
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMPromptTokensMetricName, boundary, 1)))
					g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMParamMaxTokensMetricName, boundary, 1)))
				}
			}
			g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMPromptTokensMetricName, math.Inf(1), 1)))
			g.Expect(metricsData).To(ContainSubstring(getFloatBucketMetricLine(common.TestModelName, vllm.VLLMParamMaxTokensMetricName, math.Inf(1), 1)))

			g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(`vllm:prompt_tokens_total{model_name="%s"} %d`, common.TestModelName, expectedPromptTokensCnt)))

			// Check generation tokens - in echo mode we get the same number of tokens back
			// We only check the count since the response length is deterministic in echo mode
			// and skip the bucket distribution.
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.TestModelName, vllm.VLLMGenerationTokensMetricName+"_count", 1)))
			// request_success_total
			g.Expect(metricsData).To(MatchRegexp(fmt.Sprintf(`vllm:request_success_total{finished_reason="(stop|length)",model_name="%s"} 1`, common.TestModelName)))
		}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
	})

	It("should send correct ttft, tpot and inter_token_latency metrics via gRPC", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
			"--time-to-first-token", "200ms", "--inter-token-latency", "80ms"}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		maxTokens := uint32(128)
		req := pb.GenerateRequest{
			RequestId: "grpc-latency-metrics",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
			SamplingParams: &pb.SamplingParams{
				MaxTokens: &maxTokens,
			},
			Stream: true,
		}

		var reqWg, metricsWg sync.WaitGroup
		metricsWg.Add(1)
		reqWg.Add(1)

		go func() {
			defer reqWg.Done()
			defer GinkgoRecover()
			out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
			err := comm.Generate(&req, &out)
			Expect(err).NotTo(HaveOccurred())
		}()

		go func() {
			defer metricsWg.Done()
			defer GinkgoRecover()

			// Wait for request to complete
			reqWg.Wait()
			Eventually(func(g Gomega) {
				metricsResp, err := httpClient.Get(metricsUrl)
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = metricsResp.Body.Close() }()
				g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

				data, err := io.ReadAll(metricsResp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				metricsData := string(data)
				metricsLines := strings.Split(metricsData, "\n")

				// Check TTFT buckets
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

				// Check TPOT, inter-token latency and request TPOT buckets
				for _, metricName := range []string{vllm.VLLMTPOTMetricName, vllm.VLLMInterTokenLatencyMetricName, vllm.VLLMReqTPOTMetricName} {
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
			}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
		}()

		metricsWg.Wait()
	})

	// Skip LoRA test for now as gRPC protobuf doesn't have LoraRequest field yet
	XIt("should send correct lora metrics via gRPC", func() {
		// This test is skipped because the gRPC protobuf definition doesn't include LoraRequest field
		// TODO: Add this test once the protobuf is updated to support LoRA requests
	})

	Context("latency metrics via gRPC", func() {
		DescribeTable("should calculate all latency related metrics correctly for a single gRPC request",
			func(testNamePrefix string, ttft int, prefillTimePerToken int, interTokenLatency int,
				kvcacheTransferLatency int, kvCacheTransferTimePerToken int, doRemotePrefill bool) {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
					"--time-to-first-token", fmt.Sprintf("%dms", ttft),
					"--prefill-time-per-token", fmt.Sprintf("%dms", prefillTimePerToken),
					"--inter-token-latency", fmt.Sprintf("%dms", interTokenLatency)}

				if doRemotePrefill {
					args = append(args, "--kv-cache-transfer-latency", fmt.Sprintf("%dms", interTokenLatency))
					args = append(args, "--kv-cache-transfer-time-per-token", fmt.Sprintf("%dms", kvCacheTransferTimePerToken))
				}

				_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, nil)
				Expect(err).NotTo(HaveOccurred())

				maxTokens := uint32(128)
				numOfTokens := 10
				inputTokens := make([]uint32, numOfTokens)
				for i := range inputTokens {
					inputTokens[i] = uint32(100 + i)
				}

				req := pb.GenerateRequest{
					RequestId: "grpc-latency-single",
					Input: &pb.GenerateRequest_Tokenized{
						Tokenized: &pb.TokenizedInput{
							InputIds: inputTokens,
						},
					},
					SamplingParams: &pb.SamplingParams{
						MaxTokens: &maxTokens,
					},
				}

				out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
				err = comm.Generate(&req, &out)
				Expect(err).NotTo(HaveOccurred())

				checkLatencyMetrics(httpClient, common.TestModelName, numOfTokens, numOfTokens, ttft, prefillTimePerToken,
					interTokenLatency, kvcacheTransferLatency, kvCacheTransferTimePerToken, doRemotePrefill)
			},
			func(testNamePrefix string, ttft int, prefillTimePerToken int, interTokenLatency int,
				kvcacheTransferLatency int, kvCacheTransferTimePerToken int, doRemotePrefill bool) string {
				return fmt.Sprintf("%s: ttft=%d, prefillTimePerToken=%d, interTokenLatency=%d, remotePrefill=%t",
					testNamePrefix, ttft, prefillTimePerToken, interTokenLatency, doRemotePrefill)
			},
			Entry(nil, "gRPC", 100, 10, 50, 0, 0, false),
		)
	})

	It("should send correct kv cache usage metrics via gRPC", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeEcho,
			"--time-to-first-token", "300ms", "--inter-token-latency", "100ms",
			"--max-num-seqs", "3", "--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8"}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, map[string]string{"POD_IP": "localhost"})
		Expect(err).NotTo(HaveOccurred())

		maxTokens := uint32(128)

		// Send three requests with unique IDs
		for i := range 3 {
			go func(idx int) {
				defer GinkgoRecover()
				req := pb.GenerateRequest{
					RequestId: fmt.Sprintf("grpc-kvcache-%d", idx),
					Input: &pb.GenerateRequest_Tokenized{
						Tokenized: &pb.TokenizedInput{
							InputIds: []uint32{32, 45, 78, 13, 99, 100, 101, 102},
						},
					},
					SamplingParams: &pb.SamplingParams{
						MaxTokens: &maxTokens,
					},
				}
				out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
				err := comm.Generate(&req, &out)
				Expect(err).NotTo(HaveOccurred())
			}(i)
		}

		checkMetrics := func(g Gomega, running int, kvCacheUsage float64) {
			metricsResp, err := httpClient.Get(metricsUrl)
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

			data, err := io.ReadAll(metricsResp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqRunningMetricName, float64(running))))
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMReqWaitingMetricName, 0)))
			g.Expect(metricsData).To(ContainSubstring(getCountMetricLine(common.QwenModelName, vllm.VLLMKVCacheUsageMetricName, kvCacheUsage)))
		}

		// Expect three running requests and one block in the kv cache (shared by all 3 requests) - usage 1/16=0.0625
		Eventually(func(g Gomega) {
			checkMetrics(g, 3, 0.0625)
		}).WithTimeout(2 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())

		// The requests finished running, expect 0 usage
		Eventually(func(g Gomega) {
			checkMetrics(g, 0, 0)
		}).WithTimeout(5 * time.Second).WithPolling(25 * time.Millisecond).Should(Succeed())
	})

	It("should calculate waiting and inference time correctly via gRPC", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
			"--time-to-first-token", "1200ms", "--max-num-seqs", "1"}

		_, comm, httpClient, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		maxTokens := uint32(128)
		req := pb.GenerateRequest{
			RequestId: "grpc-timing",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
			SamplingParams: &pb.SamplingParams{
				MaxTokens: &maxTokens,
			},
		}

		var reqWg sync.WaitGroup
		reqWg.Add(2)

		// Send two requests - only one can run at a time, so one will wait
		for range 2 {
			go func() {
				defer reqWg.Done()
				defer GinkgoRecover()
				out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
				err := comm.Generate(&req, &out)
				Expect(err).NotTo(HaveOccurred())
			}()
		}

		reqWg.Wait()
		Eventually(func(g Gomega) {
			metricsResp, err := httpClient.Get(metricsUrl)
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { _ = metricsResp.Body.Close() }()
			g.Expect(metricsResp.StatusCode).To(Equal(http.StatusOK))

			data, err := io.ReadAll(metricsResp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			metricsData := string(data)

			// Check that inference time and queue time buckets are populated correctly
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
}))
