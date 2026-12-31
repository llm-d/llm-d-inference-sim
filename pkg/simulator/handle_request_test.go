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
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/sglang"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"
)

func ptrInt(v int) *int { return &v }

// newHandleRequestTestSim builds a Simulator with a real (echo-mode)
// dataset, tokenizer, latency calculator and metrics -- everything
// HandleRequest/processRequest touch -- via SimContext.initialize, but
// deliberately skips InitializeSim. InitializeSim also starts the
// processing() goroutine and worker pool, which would immediately start
// draining newRequests as fast as items arrive; that makes it effectively
// impossible to deterministically observe newRequests full. Building
// newRequests by hand here, with nothing consuming it, keeps this test in
// full control of the channel's occupancy and lets it drive worker-side
// processing (sim.processRequest) explicitly, one call at a time.
func newHandleRequestTestSim(ctx context.Context, newRequestsCapacity int, extraArgs ...string) *Simulator {
	oldArgs := os.Args
	defer func() { os.Args = oldArgs }()
	os.Args = append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}, extraArgs...)

	engine := vllm.New()
	config, err := common.ParseCommandParamsAndLoadConfig(engine)
	Expect(err).NotTo(HaveOccurred())

	sim, err := New(klog.Background())
	Expect(err).NotTo(HaveOccurred())
	sim.Context.SetConfig(config)
	sim.Context.Tokenizer = tokenizer.NewSimpleTokenizer()
	sim.Context.Engine = engine

	Expect(sim.Context.initialize(ctx)).To(Succeed())

	sim.newRequests = common.Channel[endpoint.RequestContext]{
		Channel: make(chan endpoint.RequestContext, newRequestsCapacity),
		Name:    "newRequests",
	}
	return sim
}

// useUnreadMetricsBus gives sim a metrics bus that nothing drains, so a test
// can read the events that processing emits.
func useUnreadMetricsBus(sim *Simulator) *metrics.MetricsBus {
	bus, err := metrics.NewMetricsBus(context.Background(), *sim.Context.Config(), prometheus.NewRegistry(),
		klog.Background(), metrics.NewStubAdapter)
	Expect(err).NotTo(HaveOccurred())
	sim.Context.metricsBus = bus
	return bus
}

func newTextCompletionsRequestWithChoices(id string, n int) *endpoint.TextCompletionsParsedRequest {
	req := &endpoint.TextCompletionsParsedRequest{}
	req.RequestID = id
	req.Model = common.TestModelName
	req.Prompt = []api.PromptInput{{Text: "hi"}}
	req.N = ptrInt(n)
	return req
}

var _ = Describe("HandleRequest enqueue failure", func() {
	It("returns a 429 error instead of dropping the request when newRequests is full", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)

		// The first request fills the only slot in newRequests; nothing drains
		// it, so it stays there.
		numChoices, _, fillChan, topErr, _ := sim.HandleRequest(context.Background(), newTextCompletionsRequestWithChoices("fill", 1))
		Expect(topErr).To(BeNil())
		Expect(numChoices).To(Equal(1))
		Expect(fillChan).NotTo(BeNil())
		Expect(sim.newRequests.Channel).To(HaveLen(1))

		// The second request has nowhere to go: its sub-request must come back
		// as a 429 error on its own response channel instead of being silently
		// dropped.
		numChoices, _, overflowChan, topErr, _ := sim.HandleRequest(context.Background(), newTextCompletionsRequestWithChoices("overflow", 1))
		Expect(topErr).To(BeNil())
		Expect(numChoices).To(Equal(1))

		var response *endpoint.ResponseInfo
		Expect(overflowChan.Channel).To(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(response.Err.Code).To(Equal(fasthttp.StatusTooManyRequests))
		Expect(response.Err.Message).To(ContainSubstring("channel is full"))

		// The failed sub-request must still signal done, so its response
		// channel closes rather than leaving the (would-be) HTTP reader
		// blocked forever. The actual close() runs on the background goroutine
		// HandleRequest spawns for this (wg.Wait(); close(...)), so give it a
		// moment rather than asserting synchronously.
		Eventually(overflowChan.Channel).Should(BeClosed())
	})

	It("returns the engine's full-queue status when newRequests is full", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)
		sim.Context.Engine = sglang.New()

		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), newTextCompletionsRequestWithChoices("fill", 1))
		Expect(topErr).To(BeNil())
		Expect(sim.newRequests.Channel).To(HaveLen(1))

		_, _, overflowChan, topErr, _ := sim.HandleRequest(context.Background(), newTextCompletionsRequestWithChoices("overflow", 1))
		Expect(topErr).To(BeNil())

		var response *endpoint.ResponseInfo
		Expect(overflowChan.Channel).To(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(response.Err.Code).To(Equal(fasthttp.StatusServiceUnavailable))
		Eventually(overflowChan.Channel).Should(BeClosed())
	})

	It("does not affect sibling choices that already made it into newRequests and are being processed", func() {
		sim := newHandleRequestTestSim(context.Background(), 2)

		// One request, 3 choices, newRequests capacity 2: choices 0 and 1 fit,
		// choice 2 overflows. Nothing drains newRequests concurrently here (no
		// processing() goroutine is running), so this split is deterministic.
		numChoices, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), newTextCompletionsRequestWithChoices("multi", 3))
		Expect(topErr).To(BeNil())
		Expect(numChoices).To(Equal(3))
		Expect(sim.newRequests.Channel).To(HaveLen(2))

		// Simulate the two surviving sub-requests already having been picked up
		// and run by a worker, by draining them from newRequests and running the
		// real worker-side processing on them directly.
		reqCtx1 := <-sim.newRequests.Channel
		reqCtx2 := <-sim.newRequests.Channel
		sim.processRequest(reqCtx1)
		sim.processRequest(reqCtx2)

		// respChan is shared by all 3 choices of this one request; it closes once
		// all 3 have signalled done (2 via real completion above, 1 via the
		// immediate enqueue-failure path).
		var errCount, completedCount int
		var sawErr *api.Error
		for response := range respChan.Channel {
			if response.Err != nil {
				errCount++
				sawErr = response.Err
				continue
			}
			if response.Status == endpoint.ResponseEndOfTokens {
				completedCount++
			}
		}

		Expect(errCount).To(Equal(1))
		Expect(sawErr.Code).To(Equal(fasthttp.StatusTooManyRequests))
		Expect(sawErr.Message).To(ContainSubstring("channel is full"))
		// The two choices that made it into newRequests must complete normally
		// (one ResponseEndOfTokens marker each), unaffected by their sibling's
		// enqueue failure.
		Expect(completedCount).To(Equal(2))
	})
})

var _ = Describe("HandleRequest with n > 1 and the KV cache enabled", func() {
	It("lets the choices of one request hold KV-cache blocks at the same time", func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		sim := newHandleRequestTestSim(context.Background(), 2,
			"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8")

		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), newTextCompletionsRequestWithChoices("kv", 2))
		Expect(topErr).To(BeNil())
		reqCtx1 := <-sim.newRequests.Channel
		reqCtx2 := <-sim.newRequests.Channel

		// Both choices run concurrently: each starts before either ends.
		_, err := reqCtx1.HandleRequest()
		Expect(err).To(BeNil())
		_, err = reqCtx2.HandleRequest()
		Expect(err).To(BeNil())
		reqCtx1.KVCacheOnRequestEnd()
		reqCtx2.KVCacheOnRequestEnd()
	})

	It("gives every choice cache_threshold when the prompt's hit rate is below the threshold", func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		sim := newHandleRequestTestSim(context.Background(), 2,
			"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8", "--global-cache-hit-threshold", "0.5")

		// The prompt fills whole blocks: once one choice holds them, the other's
		// hit rate is above the threshold.
		req := newTextCompletionsRequestWithChoices("threshold", 2)
		req.Prompt = []api.PromptInput{{Text: "the quick brown fox jumps over the lazy dog while the old cat sleeps under the tree"}}
		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		reqCtx1 := <-sim.newRequests.Channel
		reqCtx2 := <-sim.newRequests.Channel

		for _, reqCtx := range []endpoint.RequestContext{reqCtx1, reqCtx2} {
			respCtx, err := reqCtx.HandleRequest()
			Expect(err).To(BeNil())
			Expect(*respCtx.FinishReason()).To(Equal(common.CacheThresholdFinishReason))
		}
		reqCtx1.KVCacheOnRequestEnd()
		reqCtx2.KVCacheOnRequestEnd()
	})
})

var _ = Describe("Concurrent requests with the same client request ID", func() {
	It("holds KV-cache blocks for each of them until it ends", func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		sim := newHandleRequestTestSim(context.Background(), 2,
			"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8")
		usage := func() float64 {
			families, err := sim.Context.prometheusRegistry.Gather()
			Expect(err).NotTo(HaveOccurred())
			for _, family := range families {
				if family.GetName() == "vllm:kv_cache_usage_perc" {
					return family.GetMetric()[0].GetGauge().GetValue()
				}
			}
			return 0
		}

		// Two requests sent with the same X-Request-Id header.
		reqCtxs := make([]endpoint.RequestContext, 0, 2)
		for range 2 {
			req := newTextCompletionsRequestWithChoices("same-id", 1)
			req.Prompt = []api.PromptInput{{Text: "the quick brown fox jumps over the lazy dog while the old cat sleeps under the tree"}}
			_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
			Expect(topErr).To(BeNil())
			reqCtxs = append(reqCtxs, <-sim.newRequests.Channel)
		}
		for _, reqCtx := range reqCtxs {
			_, err := reqCtx.HandleRequest()
			Expect(err).To(BeNil())
		}
		Eventually(usage).Should(BeNumerically(">", 0))
		held := usage()

		reqCtxs[1].KVCacheOnRequestEnd()
		Consistently(usage).Should(Equal(held))
		reqCtxs[0].KVCacheOnRequestEnd()
		Eventually(usage).Should(BeZero())
	})
})

var _ = Describe("Sleep with a request in flight", func() {
	It("reports an empty KV cache", func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		GinkgoT().Setenv("VLLM_SERVER_DEV_MODE", "1")
		sim := newHandleRequestTestSim(context.Background(), 1, "--enable-sleep-mode",
			"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8")
		usage := func() float64 {
			families, err := sim.Context.prometheusRegistry.Gather()
			Expect(err).NotTo(HaveOccurred())
			for _, family := range families {
				if family.GetName() == "vllm:kv_cache_usage_perc" {
					return family.GetMetric()[0].GetGauge().GetValue()
				}
			}
			return -1
		}

		req := newTextCompletionsRequestWithChoices("in-flight", 1)
		req.Prompt = []api.PromptInput{{Text: "the quick brown fox jumps over the lazy dog while the old cat sleeps under the tree"}}
		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		reqCtx := <-sim.newRequests.Channel
		_, err := reqCtx.HandleRequest()
		Expect(err).To(BeNil())
		Eventually(usage).Should(BeNumerically(">", 0))

		Expect(sim.Context.Sleep()).To(BeTrue())
		reqCtx.KVCacheOnRequestEnd()
		Eventually(usage).Should(BeZero())
	})
})

var _ = Describe("simulateResponseProcessing", func() {
	type processingResult struct {
		sent      int
		completed bool
	}

	// startProcessing runs req up to simulateResponseProcessing on a goroutine
	// and returns its response context, its response channel and a channel for its result.
	startProcessing := func(sim *Simulator, ctx context.Context, req endpoint.Request) (
		endpoint.ResponseContext, *common.Channel[*endpoint.ResponseInfo], chan processingResult) {
		_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		reqCtx := <-sim.newRequests.Channel
		DeferCleanup(reqCtx.SignalDone)
		respCtx, err := reqCtx.HandleRequest()
		Expect(err).To(BeNil())

		completed := make(chan processingResult, 1)
		go func() {
			sent, ok := sim.simulateResponseProcessing(respCtx)
			completed <- processingResult{sent: sent, completed: ok}
		}()
		return respCtx, respChan, completed
	}

	It("stops waiting for the first token once the response is abandoned", func() {
		sim := newHandleRequestTestSim(context.Background(), 1, "--time-to-first-token", "10s")
		bus := useUnreadMetricsBus(sim)

		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		_, respChan, completed := startProcessing(sim, ctx, newTextCompletionsRequestWithChoices("ttft", 1))
		Consistently(completed).ShouldNot(Receive())

		cancel()
		Eventually(completed).Should(Receive(Equal(processingResult{sent: 0, completed: false})))
		Expect(respChan.Channel).To(BeEmpty())
		Expect(bus.PrefillStarted.Channel).To(HaveLen(1))
		Expect(bus.PrefillEnded.Channel).To(BeEmpty())
	})

	It("reports the prompt tokens of a remote prefill when prefill starts", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)
		bus := useUnreadMetricsBus(sim)
		local := newTextCompletionsRequestWithChoices("local", 1)
		remote := newTextCompletionsRequestWithChoices("remote", 1)
		remote.KVParams = &api.KVTransferParams{DoRemotePrefill: true}
		for _, step := range []struct {
			req    *endpoint.TextCompletionsParsedRequest
			tokens int
		}{{local, 0}, {remote, 1}} {
			_, _, completed := startProcessing(sim, context.Background(), step.req)
			Eventually(completed).Should(Receive())
			var started metrics.PrefillStarted
			Expect(bus.PrefillStarted.Channel).To(Receive(&started))
			Expect(started.RemotePrefillTokens).To(Equal(step.tokens), step.req.RequestID)
		}
	})

	It("does not start prefill for a response abandoned after request validation", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)
		bus := useUnreadMetricsBus(sim)
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		_, _, _, topErr, _ := sim.HandleRequest(ctx, newTextCompletionsRequestWithChoices("abandoned", 1))
		Expect(topErr).To(BeNil())
		reqCtx := <-sim.newRequests.Channel
		DeferCleanup(reqCtx.SignalDone)
		respCtx, err := reqCtx.HandleRequest()
		Expect(err).To(BeNil())

		cancel()
		_, completed := sim.simulateResponseProcessing(respCtx)
		Expect(completed).To(BeFalse())
		Expect(bus.PrefillStarted.Channel).To(BeEmpty())
	})

	It("stops waiting for the next token once the response is abandoned", func() {
		sim := newHandleRequestTestSim(context.Background(), 1, "--inter-token-latency", "10s")
		bus := useUnreadMetricsBus(sim)

		req := newTextCompletionsRequestWithChoices("itl", 1)
		req.Prompt = []api.PromptInput{{Text: "hello there, how are you"}}
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		_, respChan, completed := startProcessing(sim, ctx, req)

		// Once the first token is out, the worker is waiting for the second.
		Eventually(func(g Gomega) {
			var response *endpoint.ResponseInfo
			g.Expect(respChan.Channel).To(Receive(&response))
			g.Expect(response.Tokens).NotTo(BeNil())
		}).Should(Succeed())
		Consistently(completed).ShouldNot(Receive())

		cancel()
		Eventually(completed).Should(Receive(Equal(processingResult{sent: 1, completed: false})))
		Expect(respChan.Channel).To(BeEmpty())
		Expect(bus.TokenGenerated.Channel).To(BeEmpty())
		Expect(bus.DecodeEnded.Channel).To(BeEmpty())
	})

	It("observes decode metrics before waiting for the image, and stops waiting once the response is abandoned", func() {
		sim := newHandleRequestTestSim(context.Background(), 1, "--omni", "--time-to-generate-image", "10s")
		bus := useUnreadMetricsBus(sim)

		req := &endpoint.ChatCompletionsRequest{}
		Expect(req.Unmarshal([]byte(`{"model":"` + common.TestModelName +
			`","messages":[{"role":"user","content":"hi"}],"stream":true}`))).To(Succeed())
		req.SetRequestID("image")
		req.SetSendImage(true)

		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		respCtx, respChan, completed := startProcessing(sim, ctx, req)

		// Once the last token is out, the worker is waiting for the image.
		Eventually(func(g Gomega) {
			var response *endpoint.ResponseInfo
			g.Expect(respChan.Channel).To(Receive(&response))
			g.Expect(response.Status).To(Equal(endpoint.ResponseEndOfTokens))
		}).Should(Succeed())
		Eventually(bus.DecodeEnded.Channel).Should(HaveLen(1))
		Consistently(completed).ShouldNot(Receive())

		cancel()
		Eventually(completed).Should(Receive(Equal(processingResult{
			sent: respCtx.ResponseTokens().Length(), completed: false})))
	})
})

var _ = Describe("processRequest", func() {
	It("skips prefill for a queued request that finishes with cache_threshold", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)
		bus := useUnreadMetricsBus(sim)
		sim.queueCapacity = 1

		req := newTextCompletionsRequestWithChoices("threshold", 1)
		req.SetCacheThresholdFinishReason(true)
		_, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		sim.addRequestToQueue(<-sim.newRequests.Channel)

		reqCtx := sim.dequeue()
		Expect(reqCtx).NotTo(BeNil())
		sim.processRequest(reqCtx)

		var response *endpoint.ResponseInfo
		Expect(respChan.Channel).To(Receive(&response))
		Expect(response.RespCtx.FinishReason()).NotTo(BeNil())
		Expect(*response.RespCtx.FinishReason()).To(Equal(common.CacheThresholdFinishReason))
		Expect(bus.RequestDequeued.Channel).To(HaveLen(1))
		Expect(bus.PrefillStarted.Channel).To(BeEmpty())
	})

	It("drops a request abandoned while queued without running it", func() {
		sim := newHandleRequestTestSim(context.Background(), 1,
			"--lora-modules", `{"name":"lora1","path":"/path/to/lora1"}`, "--max-loras", "1")
		bus := useUnreadMetricsBus(sim)
		sim.queueCapacity = 1

		req := newTextCompletionsRequestWithChoices("queued", 1)
		req.Model = "lora1"
		ctx, cancel := context.WithCancel(context.Background())
		_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		sim.addRequestToQueue(<-sim.newRequests.Channel)

		cancel()
		reqCtx := sim.dequeue()
		Expect(reqCtx).NotTo(BeNil())
		sim.processRequest(reqCtx)

		Expect(sim.Context.nRunningReqs.Load()).To(BeZero())
		Expect(bus.RequestQueued.Channel).To(HaveLen(1))
		Expect(bus.RequestDequeued.Channel).To(HaveLen(1))
		Expect(bus.PrefillStarted.Channel).To(BeEmpty())
		Expect(bus.RequestRunning.Channel).To(BeEmpty())
		Expect(bus.RequestFailed.Channel).To(BeEmpty())
		Expect(bus.RequestSucceeded.Channel).To(BeEmpty())
		Expect(bus.LoRAChanged.Channel).To(Receive(Equal(
			metrics.LoRAChanged{Model: "lora1", State: metrics.LoRAWaiting, Queued: true})))
		Expect(bus.LoRAChanged.Channel).To(Receive(Equal(
			metrics.LoRAChanged{Model: "lora1", State: metrics.LoRADropped, Queued: true})))
		Expect(bus.LoRAChanged.Channel).To(BeEmpty())
		Expect(respChan.Channel).To(BeEmpty())
		Eventually(respChan.Channel).Should(BeClosed())
	})

	DescribeTable("answers a request rejected before it started without counting it as running or failed",
		func(maxModelLen string, newReq func() endpoint.Request) {
			sim := newHandleRequestTestSim(context.Background(), 1, "--max-model-len", maxModelLen)
			bus := useUnreadMetricsBus(sim)

			_, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), newReq())
			Expect(topErr).To(BeNil())
			sim.processRequest(<-sim.newRequests.Channel)

			var response *endpoint.ResponseInfo
			Expect(respChan.Channel).To(Receive(&response))
			Expect(response.Err).NotTo(BeNil())
			Expect(response.Err.Code).To(Equal(fasthttp.StatusBadRequest))
			Eventually(respChan.Channel).Should(BeClosed())

			Expect(sim.Context.nRunningReqs.Load()).To(BeZero())
			Expect(bus.RequestRunning.Channel).To(BeEmpty())
			Expect(bus.RequestFailed.Channel).To(BeEmpty())
			Expect(bus.RequestSucceeded.Channel).To(BeEmpty())
		},
		Entry("prompt over the context window", "10", func() endpoint.Request {
			req := newTextCompletionsRequestWithChoices("too-long", 1)
			req.Prompt = []api.PromptInput{{Text: "one two three four five six seven eight nine ten eleven twelve"}}
			return req
		}),
		Entry("min_tokens over max_tokens", "1024", func() endpoint.Request {
			req := &endpoint.ChatCompletionsRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"` + common.TestModelName +
				`","messages":[{"role":"user","content":"hi"}],"max_tokens":2,"min_tokens":5}`))).To(Succeed())
			req.SetRequestID("min-tokens")
			return req
		}),
		Entry("decision prompt over the context window", "10", func() endpoint.Request {
			req := &endpoint.DecisionRequest{Protocol: vllm.NewDecisionsProtocol()}
			Expect(req.Unmarshal([]byte(`{"model":"` + common.TestModelName +
				`","input":"one two three four five six seven eight nine ten eleven twelve",` +
				`"questions":[{"type":"predicate","instructions":"q"}]}`))).To(Succeed())
			return req
		}),
	)

	It("rejects a LoRA request that never queued without touching the waiting set", func() {
		sim := newHandleRequestTestSim(context.Background(), 1, "--max-model-len", "10",
			"--lora-modules", `{"name":"lora1","path":"/path/to/lora1"}`, "--max-loras", "1")
		bus := useUnreadMetricsBus(sim)

		req := newTextCompletionsRequestWithChoices("lora-direct-too-long", 1)
		req.Model = "lora1"
		req.Prompt = []api.PromptInput{{Text: "one two three four five six seven eight nine ten eleven twelve"}}
		_, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		// Straight to a worker, as when one is free: it never emitted LoRAWaiting.
		sim.processRequest(<-sim.newRequests.Channel)

		var response *endpoint.ResponseInfo
		Expect(respChan.Channel).To(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(bus.RequestRunning.Channel).To(BeEmpty())
		Expect(bus.LoRAChanged.Channel).To(BeEmpty())
		Eventually(respChan.Channel).Should(BeClosed())
	})

	It("starts a LoRA request that never queued without releasing a waiting reference", func() {
		sim := newHandleRequestTestSim(context.Background(), 1,
			"--lora-modules", `{"name":"lora1","path":"/path/to/lora1"}`, "--max-loras", "1")
		bus := useUnreadMetricsBus(sim)

		req := newTextCompletionsRequestWithChoices("lora-direct", 1)
		req.Model = "lora1"
		_, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		go sim.processRequest(<-sim.newRequests.Channel)

		Eventually(bus.LoRAChanged.Channel).Should(Receive(Equal(
			metrics.LoRAChanged{Model: "lora1", State: metrics.LoRARunning, Queued: false})))
		for range respChan.Channel {
		}
	})

	It("moves a LoRA request rejected before it started out of the waiting set without running it", func() {
		sim := newHandleRequestTestSim(context.Background(), 1, "--max-model-len", "10",
			"--lora-modules", `{"name":"lora1","path":"/path/to/lora1"}`, "--max-loras", "1")
		bus := useUnreadMetricsBus(sim)
		sim.queueCapacity = 1

		req := newTextCompletionsRequestWithChoices("lora-too-long", 1)
		req.Model = "lora1"
		req.Prompt = []api.PromptInput{{Text: "one two three four five six seven eight nine ten eleven twelve"}}
		_, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		sim.addRequestToQueue(<-sim.newRequests.Channel)
		reqCtx := sim.dequeue()
		Expect(reqCtx).NotTo(BeNil())
		sim.processRequest(reqCtx)

		var response *endpoint.ResponseInfo
		Expect(respChan.Channel).To(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(response.Err.Code).To(Equal(fasthttp.StatusBadRequest))
		Expect(sim.Context.nRunningReqs.Load()).To(BeZero())
		Expect(bus.RequestRunning.Channel).To(BeEmpty())
		Expect(bus.RequestFailed.Channel).To(BeEmpty())
		Expect(bus.LoRAChanged.Channel).To(Receive(Equal(
			metrics.LoRAChanged{Model: "lora1", State: metrics.LoRAWaiting, Queued: true})))
		Expect(bus.LoRAChanged.Channel).To(Receive(Equal(
			metrics.LoRAChanged{Model: "lora1", State: metrics.LoRADropped, Queued: true})))
		Expect(bus.LoRAChanged.Channel).To(BeEmpty())
		Eventually(respChan.Channel).Should(BeClosed())
	})

	It("counts a request that fails after it started as running and failed", func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		sim := newHandleRequestTestSim(context.Background(), 1,
			"--enable-kvcache", "--kv-cache-size", "1", "--block-size", "8")
		bus := useUnreadMetricsBus(sim)

		// A prompt of several full blocks does not fit in a one-block KV cache.
		req := newTextCompletionsRequestWithChoices("no-kv-capacity", 1)
		req.Prompt = []api.PromptInput{{Text: strings.Repeat("one two three four five six seven eight ", 4)}}
		_, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		sim.processRequest(<-sim.newRequests.Channel)

		var response *endpoint.ResponseInfo
		Expect(respChan.Channel).To(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(response.Err.Code).To(Equal(fasthttp.StatusInternalServerError))
		Expect(sim.Context.nRunningReqs.Load()).To(BeZero())
		Expect(bus.RequestRunning.Channel).To(HaveLen(1))
		Expect(bus.RequestFailed.Channel).To(HaveLen(1))
		Expect(bus.RequestSucceeded.Channel).To(BeEmpty())
	})

	leasedRequest := func(expiry time.Time) *endpoint.TextCompletionsParsedRequest {
		req := newTextCompletionsRequestWithChoices("leased", 1)
		req.KVParams = &api.KVTransferParams{DoRemotePrefill: true, RemoteBlocksExpiryUnixMs: expiry.UnixMilli()}
		return req
	}

	It("counts a decode whose KV lease ran out as running and failed", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)
		bus := useUnreadMetricsBus(sim)

		_, _, respChan, topErr, _ := sim.HandleRequest(context.Background(), leasedRequest(time.Now().Add(-time.Second)))
		Expect(topErr).To(BeNil())
		sim.processRequest(<-sim.newRequests.Channel)

		var response *endpoint.ResponseInfo
		Expect(respChan.Channel).To(Receive(&response))
		Expect(response.Err).To(BeNil())
		Expect(response.Status).To(Equal(endpoint.ResponseStatusCreated))
		Expect(respChan.Channel).To(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(response.Err.Code).To(Equal(fasthttp.StatusInternalServerError))
		Expect(sim.Context.nRunningReqs.Load()).To(BeZero())
		Expect(bus.RequestRunning.Channel).To(HaveLen(1))
		Expect(bus.RequestFailed.Channel).To(HaveLen(1))
		Expect(bus.RequestSucceeded.Channel).To(BeEmpty())
	})

	It("serves a decode whose KV lease runs out after it arrived", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)
		bus := useUnreadMetricsBus(sim)

		expiry := time.Now().Add(200 * time.Millisecond)
		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), leasedRequest(expiry))
		Expect(topErr).To(BeNil())
		reqCtx := <-sim.newRequests.Channel
		Expect(reqCtx.StartProcessingTime()).To(BeTemporally("<", expiry))
		Eventually(time.Now).Should(BeTemporally(">", expiry))
		sim.processRequest(reqCtx)

		Expect(bus.RequestFailed.Channel).To(BeEmpty())
		Expect(bus.RequestSucceeded.Channel).To(HaveLen(1))
	})

	It("ignores the lease of a record without do_remote_prefill", func() {
		sim := newHandleRequestTestSim(context.Background(), 1)
		bus := useUnreadMetricsBus(sim)

		req := leasedRequest(time.Now().Add(-time.Second))
		req.KVParams.DoRemotePrefill = false
		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		sim.processRequest(<-sim.newRequests.Channel)

		Expect(bus.RequestSucceeded.Channel).To(HaveLen(1))
	})

	It("reports the full prompt and no cached or generated tokens on the failure event of a request that fails before generation", func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		sim := newHandleRequestTestSim(context.Background(), 1,
			"--enable-kvcache", "--kv-cache-size", "1", "--block-size", "8")
		bus := useUnreadMetricsBus(sim)

		prompt := strings.Repeat("one two three four five six seven eight ", 4)
		promptTokens, _, err := sim.Context.Tokenizer.RenderText(prompt)
		Expect(err).NotTo(HaveOccurred())
		Expect(promptTokens).NotTo(BeEmpty())

		req := newTextCompletionsRequestWithChoices("no-kv-capacity", 1)
		req.Prompt = []api.PromptInput{{Text: prompt}}
		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		sim.processRequest(<-sim.newRequests.Channel)

		var failed metrics.RequestFailed
		Expect(bus.RequestFailed.Channel).To(Receive(&failed))
		Expect(failed.PromptTokens).To(Equal(len(promptTokens)))
		Expect(failed.CachedPromptTokens).To(BeZero())
		Expect(failed.GenerationTokens).To(BeZero())
	})

	DescribeTable("reports streaming and finish reason on the prefill, decode and success events",
		func(stream bool) {
			sim := newHandleRequestTestSim(context.Background(), 1)
			bus := useUnreadMetricsBus(sim)

			req := newTextCompletionsRequestWithChoices("stream", 1)
			req.Prompt = []api.PromptInput{{Text: "hello there, how are you"}}
			req.Stream = stream
			_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
			Expect(topErr).To(BeNil())
			sim.processRequest(<-sim.newRequests.Channel)

			var prefill metrics.PrefillEnded
			Expect(bus.PrefillEnded.Channel).To(Receive(&prefill))
			Expect(prefill.IsStreaming).To(Equal(stream))

			var decode metrics.DecodeEnded
			Expect(bus.DecodeEnded.Channel).To(Receive(&decode))
			Expect(decode.IsStreaming).To(Equal(stream))
			Expect(decode.FinishReason).To(Equal(common.StopFinishReason))

			var succeeded metrics.RequestSucceeded
			Expect(bus.RequestSucceeded.Channel).To(Receive(&succeeded))
			Expect(succeeded.IsStreaming).To(Equal(stream))
			Expect(succeeded.FinishReason).To(Equal(common.StopFinishReason))
		},
		Entry("streaming", true),
		Entry("non-streaming", false),
	)

	It("reports the prompt tokens served from the prefix cache on the success event", func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		sim := newHandleRequestTestSim(context.Background(), 1,
			"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8")
		bus := useUnreadMetricsBus(sim)

		runRequest := func(id string) metrics.RequestSucceeded {
			req := newTextCompletionsRequestWithChoices(id, 1)
			req.Prompt = []api.PromptInput{{Text: "one two three four five six seven eight nine ten eleven twelve"}}
			_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
			Expect(topErr).To(BeNil())
			sim.processRequest(<-sim.newRequests.Channel)
			var succeeded metrics.RequestSucceeded
			Expect(bus.RequestSucceeded.Channel).To(Receive(&succeeded))
			return succeeded
		}

		Expect(runRequest("first").CachedPromptTokens).To(BeZero())
		second := runRequest("second")
		Expect(second.CachedPromptTokens).To(Equal(8))
		Expect(second.PromptTokens).To(BeNumerically(">", second.CachedPromptTokens))
	})

	DescribeTable("reports the output token limit the request ran with on the success event",
		func(maxTokensField string, expected func(promptTokens int) int64) {
			sim := newHandleRequestTestSim(context.Background(), 1, "--max-model-len", "64")
			bus := useUnreadMetricsBus(sim)

			req := &endpoint.ChatCompletionsRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"` + common.TestModelName +
				`","messages":[{"role":"user","content":"hello there"}]` + maxTokensField + `}`))).To(Succeed())
			req.SetRequestID("max-tokens")
			_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
			Expect(topErr).To(BeNil())
			sim.processRequest(<-sim.newRequests.Channel)

			var succeeded metrics.RequestSucceeded
			Expect(bus.RequestSucceeded.Channel).To(Receive(&succeeded))
			Expect(succeeded.MaxTokens).NotTo(BeNil())
			Expect(*succeeded.MaxTokens).To(Equal(expected(succeeded.PromptTokens)))
		},
		Entry("max_tokens within the context", `,"max_tokens":5`,
			func(int) int64 { return 5 }),
		Entry("max_tokens beyond the context is capped", `,"max_tokens":500`,
			func(promptTokens int) int64 { return int64(64 - promptTokens) }),
		Entry("no max_tokens is the rest of the context", ``,
			func(promptTokens int) int64 { return int64(64 - promptTokens) }),
	)
})

var _ = Describe("sleepUnlessDone", func() {
	closed := make(chan struct{})
	close(closed)

	DescribeTable("reports whether it waited without done being closed",
		func(d time.Duration, done <-chan struct{}, expected bool) {
			start := time.Now()
			Expect(sleepUnlessDone(d, done)).To(Equal(expected))
			if expected {
				Expect(time.Since(start)).To(BeNumerically(">=", d))
			} else {
				Expect(time.Since(start)).To(BeNumerically("<", time.Second))
			}
		},
		Entry("waits the full time when done is nil", 50*time.Millisecond, nil, true),
		Entry("returns early once done is closed", 10*time.Second, closed, false),
		Entry("stops a loop without latency once done is closed", time.Duration(0), closed, false),
	)
})

var _ = Describe("simulateInterTokenLatency", func() {
	It("does not add timer overshoot to the decode time of a long response", func() {
		const tokens = 20000
		sim := newHandleRequestTestSim(context.Background(), 1,
			"--inter-token-latency", "10us", "--max-model-len", "100000")
		bus := useUnreadMetricsBus(sim)

		req := newTextCompletionsRequestWithChoices("long", 1)
		req.Prompt = []api.PromptInput{{Text: strings.Repeat("token ", tokens)}}
		_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
		Expect(topErr).To(BeNil())
		sim.processRequest(<-sim.newRequests.Channel)

		var decode metrics.DecodeEnded
		Expect(bus.DecodeEnded.Channel).To(Receive(&decode))
		// The latencies add up to 0.2s. Timers fire tens of microseconds late,
		// so a full wait for every token would take more than 1s.
		Expect(decode.DecodeDuration).To(And(BeNumerically(">=", 0.19), BeNumerically("<", 0.6)))
	})
})

var _ = Describe("Limit of unfinished requests", func() {
	send := func(sim *Simulator, id string, choices int) *api.Error {
		_, _, _, err, _ := sim.HandleRequest(context.Background(), newTextCompletionsRequestWithChoices(id, choices))
		return err
	}

	It("rejects requests over max-num-queued-reqs until others finish", func() {
		sim := newHandleRequestTestSim(context.Background(), 4, "--max-num-queued-reqs", "2")
		Expect(send(sim, "first", 1)).To(BeNil())
		Expect(send(sim, "second", 1)).To(BeNil())
		Expect(send(sim, "third", 1)).To(Equal(&api.Error{
			Message: "The engine is currently busy and cannot accept new requests. Please try again later or on a different instance.",
			Type:    "Service Unavailable",
			Code:    fasthttp.StatusServiceUnavailable,
		}))
		Expect(sim.newRequests.Channel).To(HaveLen(2))

		// Each choice counts, so two do not fit where one request does.
		sim.processRequest(<-sim.newRequests.Channel)
		Expect(send(sim, "choices", 2)).NotTo(BeNil())
		Expect(send(sim, "fourth", 1)).To(BeNil())
		Expect(sim.newRequests.Channel).To(HaveLen(2))
	})

	It("does not count a request that the full queue rejected", func() {
		sim := newHandleRequestTestSim(context.Background(), 1, "--max-num-queued-reqs", "2")
		for _, id := range []string{"fill", "overflow", "overflow again"} {
			Expect(send(sim, id, 1)).To(BeNil())
		}
		Expect(sim.newRequests.Channel).To(HaveLen(1))
		Expect(sim.nUnfinished.Load()).To(Equal(int64(1)))
	})

	DescribeTable("counts the ranks behind one port together",
		func(shared bool, args ...string) {
			oldArgs := os.Args
			defer func() { os.Args = oldArgs }()
			os.Args = append([]string{"cmd", "--model", common.TestModelName, "--data-parallel-size", "2",
				"--max-num-queued-reqs", "1", "--time-to-first-token", "1h"}, args...)
			engine := vllm.New()
			config, err := common.ParseCommandParamsAndLoadConfig(engine)
			Expect(err).NotTo(HaveOccurred())
			ctx, cancel := context.WithCancel(context.Background())
			DeferCleanup(cancel)
			ranks, err := Start(ctx, config, klog.Background(), engine)
			Expect(err).NotTo(HaveOccurred())
			for _, rank := range ranks {
				DeferCleanup(rank.Stop)
			}

			Expect(send(ranks[0], "first", 1)).To(BeNil())
			Expect(send(ranks[1], "second", 1) != nil).To(Equal(shared))
		},
		Entry("one port", true, "--data-parallel-single-port"),
		Entry("a port per rank", false),
	)
})
