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

package simulator

import (
	"context"
	"os"
	"strings"
	"sync/atomic"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/sglang"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// blockingTokenizer renders a text prompt only once release is closed.
type blockingTokenizer struct {
	tokenizer.Tokenizer
	release chan struct{}
	calls   atomic.Int64
}

func (b *blockingTokenizer) RenderText(text string) ([]uint32, []string, error) {
	b.calls.Add(1)
	<-b.release
	return b.Tokenizer.RenderText(text)
}

var _ = Describe("KV transfer of a remote prefill", func() {
	type testEngine interface {
		common.Engine
		Engine
	}

	// startSim starts a simulator with its processing loop and workers, and a
	// metrics bus that nothing drains.
	startSim := func(engine testEngine, args ...string) (*Simulator, *metrics.MetricsBus) {
		oldArgs := os.Args
		defer func() { os.Args = oldArgs }()
		os.Args = append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}, args...)
		config, err := common.ParseCommandParamsAndLoadConfig(engine)
		Expect(err).NotTo(HaveOccurred())

		sim, err := New(klog.Background())
		Expect(err).NotTo(HaveOccurred())
		sim.Context.SetConfig(config)
		sim.Context.Tokenizer = tokenizer.NewSimpleTokenizer()
		sim.Context.Engine = engine
		Expect(sim.InitializeSim(context.Background())).To(Succeed())
		DeferCleanup(sim.Stop)
		return sim, useUnreadMetricsBus(sim)
	}

	newRequest := func(id string, promptTokens int, remotePrefill bool) *endpoint.TextCompletionsParsedRequest {
		req := newTextCompletionsRequestWithChoices(id, 1)
		req.Prompt = []api.PromptInput{{Text: strings.TrimSpace(strings.Repeat("a ", promptTokens))}}
		req.KVParams = &api.KVTransferParams{DoRemotePrefill: remotePrefill}
		return req
	}

	send := func(ctx context.Context, sim *Simulator, req endpoint.Request) *common.Channel[*endpoint.ResponseInfo] {
		_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		return respChan
	}

	// finished reports whether respChan was closed, and drops what it holds.
	finished := func(respChan *common.Channel[*endpoint.ResponseInfo]) func() bool {
		return func() bool {
			for {
				select {
				case _, open := <-respChan.Channel:
					if !open {
						return true
					}
				default:
					return false
				}
			}
		}
	}

	freeWorkers := func(sim *Simulator) func() int {
		return func() int { return len(sim.freeWorkers) }
	}

	It("waits in the queue while workers are free, then runs without a prefill", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-latency", "400ms", "--time-to-first-token", "10s",
			"--max-num-seqs", "2")
		held := send(context.Background(), sim, newRequest("held", 4, true))

		Eventually(bus.RequestQueued.Channel).Should(HaveLen(1))
		Consistently(freeWorkers(sim), 200*time.Millisecond).Should(Equal(2))
		Expect(bus.RequestDequeued.Channel).To(BeEmpty())
		Expect(bus.RequestRunning.Channel).To(BeEmpty())
		// The shutdown drain waits for held requests.
		Expect(sim.OpenRequests()).To(Equal(int64(1)))

		Eventually(finished(held), 5*time.Second).Should(BeTrue())
		Expect(bus.RequestDequeued.Channel).To(HaveLen(1))
		var prefill metrics.PrefillEnded
		Expect(bus.PrefillEnded.Channel).To(Receive(&prefill))
		Expect(prefill.PrefillDuration).To(BeZero())
		Expect(prefill.TimeToFirstToken).To(BeNumerically(">=", 0.4))
		var succeeded metrics.RequestSucceeded
		Expect(bus.RequestSucceeded.Channel).To(Receive(&succeeded))
		Expect(succeeded.QueueTime).To(BeNumerically(">=", 0.4))
		Expect(succeeded.InferenceTime).To(BeNumerically("<", 0.4))
	})

	It("does not block requests that arrive later", func() {
		sim, _ := startSim(vllm.New(), "--kv-cache-transfer-latency", "500ms", "--time-to-first-token", "50ms",
			"--max-num-seqs", "1")
		held := send(context.Background(), sim, newRequest("held", 4, true))
		first := send(context.Background(), sim, newRequest("first", 4, false))
		// Queued behind the held request, and dequeued when the worker finishes the first.
		second := send(context.Background(), sim, newRequest("second", 4, false))

		Eventually(finished(second), 5*time.Second, time.Millisecond).Should(BeTrue())
		Expect(finished(first)()).To(BeTrue())
		Expect(finished(held)()).To(BeFalse())
		Eventually(finished(held), 5*time.Second).Should(BeTrue())
	})

	It("starts each of several requests when its own transfer ends", func() {
		sim, _ := startSim(vllm.New(), "--latency-calculator", common.PerPromptTokenLatencyCalculator,
			"--kv-cache-transfer-time-per-token", "10ms", "--max-num-seqs", "4")
		start := time.Now()
		long := send(context.Background(), sim, newRequest("long", 90, true))
		short := send(context.Background(), sim, newRequest("short", 10, true))
		middle := send(context.Background(), sim, newRequest("middle", 50, true))

		Eventually(finished(short), 5*time.Second, time.Millisecond).Should(BeTrue())
		Expect(time.Since(start)).To(BeNumerically(">=", 100*time.Millisecond))
		Expect(finished(middle)()).To(BeFalse())
		Eventually(finished(middle), 5*time.Second, time.Millisecond).Should(BeTrue())
		Expect(time.Since(start)).To(BeNumerically(">=", 500*time.Millisecond))
		Expect(finished(long)()).To(BeFalse())
		Eventually(finished(long), 5*time.Second, time.Millisecond).Should(BeTrue())
		Expect(time.Since(start)).To(BeNumerically(">=", 900*time.Millisecond))
	})

	It("starts a request that arrives after an earlier transfer ended", func() {
		sim, _ := startSim(vllm.New(), "--kv-cache-transfer-latency", "50ms")
		for range 3 {
			Eventually(finished(send(context.Background(), sim, newRequest("held", 4, true))), 5*time.Second).Should(BeTrue())
		}
	})

	It("starts all requests whose transfers ended by the time the loop looks", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-latency", "200ms", "--max-num-seqs", "4",
			"--inter-token-latency", "1h")
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		for range 3 {
			send(ctx, sim, newRequest("held", 4, true))
		}
		Eventually(bus.RequestQueued.Channel).Should(HaveLen(3))
		// The lock stops the loop at the fourth request until every transfer ended.
		sim.queueLock.Lock()
		send(ctx, sim, newRequest("last", 4, true))
		time.Sleep(300 * time.Millisecond)
		sim.queueLock.Unlock()

		// None of them finishes, so no worker looks for another request.
		Eventually(bus.RequestRunning.Channel).Should(HaveLen(4))
	})

	It("runs a request whose transfer ended while every worker was busy, ahead of later arrivals", func() {
		sim, _ := startSim(vllm.New(), "--kv-cache-transfer-latency", "50ms", "--time-to-first-token", "300ms",
			"--max-num-seqs", "1")
		running := send(context.Background(), sim, newRequest("running", 4, false))
		held := send(context.Background(), sim, newRequest("held", 4, true))
		later := send(context.Background(), sim, newRequest("later", 4, false))

		Eventually(finished(held), 5*time.Second, time.Millisecond).Should(BeTrue())
		Expect(finished(running)()).To(BeTrue())
		Expect(finished(later)()).To(BeFalse())
		Eventually(finished(later), 5*time.Second).Should(BeTrue())
	})

	It("reports the stage of the transfer until a worker takes the request", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-latency", "100ms", "--time-to-first-token", "600ms",
			"--max-num-seqs", "1")
		running := send(context.Background(), sim, newRequest("running", 4, false))
		// A request without a transfer is in no stage, also when it is queued.
		later := send(context.Background(), sim, newRequest("later", 4, false))
		Eventually(bus.RequestQueued.Channel).Should(HaveLen(1))
		Expect(bus.KVFetches.Channel).To(BeEmpty())
		held := send(context.Background(), sim, newRequest("held", 4, true))

		var fetches metrics.KVFetchesChanged
		Eventually(bus.KVFetches.Channel).Should(Receive(&fetches))
		Expect(fetches).To(Equal(metrics.KVFetchesChanged{InProgress: 1}))
		Eventually(bus.KVFetches.Channel).Should(Receive(&fetches))
		Expect(fetches).To(Equal(metrics.KVFetchesChanged{CompletedWaiting: 1}))
		Expect(finished(running)()).To(BeFalse())
		Eventually(bus.KVFetches.Channel, 5*time.Second).Should(Receive(&fetches))
		Expect(fetches).To(Equal(metrics.KVFetchesChanged{}))
		Eventually(finished(held), 5*time.Second).Should(BeTrue())
		Eventually(finished(later), 5*time.Second).Should(BeTrue())
	})

	It("counts requests per stage and leaves out one that was abandoned", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-time-per-token", "100ms", "--max-num-seqs", "1",
			"--inter-token-latency", "1h")
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		abandonedCtx, abandon := context.WithCancel(ctx)
		send(abandonedCtx, sim, newRequest("abandoned", 600, true))
		send(ctx, sim, newRequest("long", 600, true))
		send(ctx, sim, newRequest("first", 1, true))
		send(ctx, sim, newRequest("second", 2, true))
		abandon()

		// The only worker keeps the first request, so the second one stays queued.
		Eventually(func() metrics.KVFetchesChanged {
			var fetches metrics.KVFetchesChanged
			for {
				select {
				case fetches = <-bus.KVFetches.Channel:
				default:
					return fetches
				}
			}
		}, 5*time.Second, 50*time.Millisecond).Should(Equal(metrics.KVFetchesChanged{InProgress: 1, CompletedWaiting: 1}))
	})

	It("takes a LoRA slot only once its transfer ended", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-latency", "200ms", "--time-to-first-token", "600ms",
			"--max-num-seqs", "2", "--max-loras", "1",
			"--lora-modules", `{"name":"lora1","path":"/lora1"}`, `{"name":"lora2","path":"/lora2"}`)
		heldReq := newRequest("held", 4, true)
		heldReq.Model = "lora1"
		held := send(context.Background(), sim, heldReq)
		otherReq := newRequest("other", 4, false)
		otherReq.Model = "lora2"
		other := send(context.Background(), sim, otherReq)

		// The held request leaves the only slot to lora2, and then waits for it
		// although its transfer ended and a worker is free.
		Eventually(bus.RequestRunning.Channel).Should(HaveLen(1))
		Expect(sim.Context.loraIsLoaded("lora2")).To(BeTrue())
		Consistently(finished(held), 400*time.Millisecond).Should(BeFalse())
		Expect(sim.freeWorkers).To(HaveLen(1))
		Eventually(finished(other), 5*time.Second).Should(BeTrue())
		Eventually(finished(held), 5*time.Second).Should(BeTrue())
		var succeeded metrics.RequestSucceeded
		Expect(bus.RequestSucceeded.Channel).To(Receive())
		Expect(bus.RequestSucceeded.Channel).To(Receive(&succeeded))
		Expect(succeeded.QueueTime).To(BeNumerically(">=", 0.5))
	})

	It("keeps its place in the queue", func() {
		sim := newHandleRequestTestSim(context.Background(), 3, "--kv-cache-transfer-latency", "100ms")
		sim.queueCapacity = 3
		for _, req := range []endpoint.Request{newRequest("first", 4, false), newRequest("held", 4, true),
			newRequest("last", 4, false)} {
			send(context.Background(), sim, req)
			sim.addRequestToQueue(<-sim.newRequests.Channel)
		}
		start := time.Now()

		Expect(sim.dequeue().Request().GetRequestID()).To(HavePrefix("first"))
		time.Sleep(time.Until(start.Add(100 * time.Millisecond)))
		Expect(sim.dequeue().Request().GetRequestID()).To(HavePrefix("held"))
		Expect(sim.dequeue().Request().GetRequestID()).To(HavePrefix("last"))
		Expect(sim.dequeue()).To(BeNil())
	})

	It("is open while its prompt is tokenized", func() {
		sim, _ := startSim(vllm.New(), "--kv-cache-transfer-latency", "10ms")
		blocking := &blockingTokenizer{Tokenizer: sim.Context.Tokenizer, release: make(chan struct{})}
		sim.Context.Tokenizer = blocking
		result := make(chan *common.Channel[*endpoint.ResponseInfo], 1)
		go func() {
			defer GinkgoRecover()
			result <- send(context.Background(), sim, newRequest("held", 4, true))
		}()

		Eventually(sim.OpenRequests).Should(Equal(int64(1)))
		close(blocking.release)
		var held *common.Channel[*endpoint.ResponseInfo]
		Eventually(result).Should(Receive(&held))
		Eventually(finished(held), 5*time.Second).Should(BeTrue())
		Eventually(sim.OpenRequests).Should(BeZero())
		Expect(blocking.calls.Load()).To(Equal(int64(1)))
	})

	It("counts toward the waiting queue limit", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-latency", "300ms", "--max-num-seqs", "4",
			"--max-waiting-queue-length", "1")
		held := send(context.Background(), sim, newRequest("held", 4, true))
		rejected := send(context.Background(), sim, newRequest("rejected", 4, true))

		var response *endpoint.ResponseInfo
		Eventually(rejected.Channel).Should(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(response.Err.Code).To(Equal(fasthttp.StatusTooManyRequests))
		Eventually(finished(held), 5*time.Second).Should(BeTrue())
		Expect(bus.RequestQueued.Channel).To(HaveLen(1))
		Expect(bus.RequestSucceeded.Channel).To(HaveLen(1))
	})

	It("drops a request abandoned during its transfer once the transfer ends", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-latency", "200ms")
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		held := send(ctx, sim, newRequest("held", 4, true))
		Eventually(bus.RequestQueued.Channel).Should(HaveLen(1))
		cancel()

		Eventually(finished(held), 5*time.Second).Should(BeTrue())
		Expect(bus.RequestDequeued.Channel).To(HaveLen(1))
		Expect(bus.RequestRunning.Channel).To(BeEmpty())
		Eventually(sim.OpenRequests).Should(BeZero())
	})

	It("drops abandoned requests from the queue when another transfer ends", func() {
		sim, bus := startSim(vllm.New(), "--kv-cache-transfer-time-per-token", "100ms",
			"--max-waiting-queue-length", "2", "--lora-modules", `{"name":"lora1","path":"/path/to/lora1"}`)
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		abandonedReq := newRequest("abandoned", 600, true)
		abandonedReq.Model = "lora1"
		abandoned := send(ctx, sim, abandonedReq)
		Eventually(bus.RequestQueued.Channel).Should(HaveLen(1))
		cancel()

		Eventually(finished(send(context.Background(), sim, newRequest("short", 1, true))), 5*time.Second).Should(BeTrue())
		Eventually(finished(abandoned), 5*time.Second).Should(BeTrue())
		Expect(bus.RequestDequeued.Channel).To(HaveLen(2))
		Expect(bus.RequestRunning.Channel).To(HaveLen(1))
		Expect(bus.LoRAChanged.Channel).To(Receive(Equal(
			metrics.LoRAChanged{Model: "lora1", State: metrics.LoRAWaiting, Queued: true})))
		Expect(bus.LoRAChanged.Channel).To(Receive(Equal(
			metrics.LoRAChanged{Model: "lora1", State: metrics.LoRADropped, Queued: true})))
		Eventually(sim.OpenRequests).Should(BeZero())
	})

	DescribeTable("answers a request that never reads the transferred blocks without waiting for them",
		func(newReq func() *endpoint.TextCompletionsParsedRequest, args ...string) {
			sim, bus := startSim(vllm.New(), append([]string{"--kv-cache-transfer-latency", "1h"}, args...)...)
			Eventually(finished(send(context.Background(), sim, newReq()))).Should(BeTrue())
			Expect(bus.RequestQueued.Channel).To(BeEmpty())
		},
		Entry("prompt over the context window", func() *endpoint.TextCompletionsParsedRequest {
			return newRequest("too-long", 20, true)
		}, "--max-model-len", "10"),
		Entry("forced cache_threshold finish reason", func() *endpoint.TextCompletionsParsedRequest {
			req := newRequest("threshold", 4, true)
			req.SetCacheThresholdFinishReason(true)
			return req
		}),
		Entry("KV lease that ran out", func() *endpoint.TextCompletionsParsedRequest {
			req := newRequest("expired", 4, true)
			req.KVParams.RemoteBlocksExpiryUnixMs = time.Now().Add(-time.Second).UnixMilli()
			return req
		}),
	)

	It("goes straight to a free worker when the transfer takes no time", func() {
		sim, bus := startSim(vllm.New(), "--time-to-first-token", "1h")
		Eventually(finished(send(context.Background(), sim, newRequest("no-latency", 4, true)))).Should(BeTrue())
		Expect(bus.RequestQueued.Channel).To(BeEmpty())
	})

	It("is part of the time to first token on a worker under sglang", func() {
		sim, bus := startSim(sglang.New(), "--kv-cache-transfer-latency", "100ms", "--time-to-first-token", "10s")
		Eventually(finished(send(context.Background(), sim, newRequest("sglang", 4, true))), 5*time.Second).Should(BeTrue())

		Expect(bus.RequestQueued.Channel).To(BeEmpty())
		var prefill metrics.PrefillEnded
		Expect(bus.PrefillEnded.Channel).To(Receive(&prefill))
		Expect(prefill.PrefillDuration).To(Equal(0.1))
	})
})
