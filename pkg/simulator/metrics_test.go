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
	"strconv"

	"github.com/go-logr/logr"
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
	"k8s.io/klog/v2"
)

var _ = Describe("Disabled metrics", func() {
	It("exposes no registry and registers no collectors", func() {
		oldArgs := os.Args
		defer func() { os.Args = oldArgs }()
		os.Args = []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}

		engine := vllm.New()
		config, err := common.ParseCommandParamsAndLoadConfig(engine)
		Expect(err).NotTo(HaveOccurred())
		// No engine disables metrics yet, so turn them off by hand.
		config.EnableMetrics = false

		sim, err := New(klog.Background())
		Expect(err).NotTo(HaveOccurred())
		sim.Context.SetConfig(config)
		sim.Context.Tokenizer = tokenizer.NewSimpleTokenizer()
		sim.Context.Engine = engine

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		Expect(sim.Context.initialize(ctx)).To(Succeed())

		Expect(sim.MetricsRegistry()).To(BeNil())
		families, err := sim.Context.prometheusRegistry.Gather()
		Expect(err).NotTo(HaveOccurred())
		Expect(families).To(BeEmpty())
		Expect(sim.Context.metricsBus.Close()).To(Succeed())
	})
})

// metricTotals polls registry for the metric families named in want, each added
// up over its series. A histogram counts its samples.
func metricTotals(registry *prometheus.Registry, want map[string]float64) func() map[string]float64 {
	return func() map[string]float64 {
		families, err := registry.Gather()
		Expect(err).NotTo(HaveOccurred())

		totals := make(map[string]float64, len(want))
		for _, family := range families {
			if _, ok := want[family.GetName()]; !ok {
				continue
			}
			for _, metric := range family.GetMetric() {
				totals[family.GetName()] += metric.GetGauge().GetValue() + metric.GetCounter().GetValue() +
					float64(metric.GetHistogram().GetSampleCount())
			}
		}
		return totals
	}
}

var _ = Describe("Request lifecycle metrics", func() {
	// The metrics each engine counts from request lifecycle events.
	vllmTotals := func(waiting, running, succeeded, finished float64) map[string]float64 {
		return map[string]float64{
			vllm.VLLMReqWaitingMetricName:       waiting,
			vllm.VLLMReqRunningMetricName:       running,
			vllm.VLLMSuccessTotalMetricName:     succeeded,
			vllm.VLLME2EReqLatencyMetricName:    finished,
			vllm.VLLMReqInferenceTimeMetricName: finished,
			vllm.VLLMReqQueueTimeMetricName:     finished,
		}
	}
	sglangTotals := func(waiting, running, finished float64) map[string]float64 {
		return map[string]float64{
			sglang.SGLangQueueReqsMetricName:     waiting,
			sglang.SGLangRunningReqsMetricName:   running,
			sglang.SGLangRequestsTotalMetricName: finished,
			sglang.SGLangE2EReqLatencyMetricName: finished,
		}
	}

	// submit hands sim n requests. Every other one is a decode whose KV lease ran
	// out, which fails after it started.
	submit := func(ctx context.Context, sim *Simulator, n int) []*common.Channel[*endpoint.ResponseInfo] {
		responses := make([]*common.Channel[*endpoint.ResponseInfo], 0, n)
		for i := range n {
			req := newTextCompletionsRequestWithChoices(strconv.Itoa(i), 1)
			if i%2 == 0 {
				req.KVParams = &api.KVTransferParams{DoRemotePrefill: true, RemoteBlocksExpiryUnixMs: 1}
			}
			_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
			Expect(topErr).To(BeNil())
			responses = append(responses, respChan)
		}
		return responses
	}

	// With one worker and a waiting queue of one, each queue on the bus and in the
	// adapter holds two events, so a group fills both and has one to spare.
	const group = 5

	// fillQueues runs four groups of requests on a bus that is not started, so
	// nothing drains its queues or the adapter's. One group fails, one succeeds, one
	// is left running and one waiting.
	fillQueues := func(ctx context.Context, engine Engine) (*Simulator, *prometheus.Registry) {
		sim := newHandleRequestTestSim(ctx, 4*group, "--max-num-seqs", "1", "--max-waiting-queue-length", "1")
		sim.Context.logger = logr.Discard()
		sim.queueCapacity = 4 * group
		registry := prometheus.NewRegistry()
		bus, err := metrics.NewMetricsBus(ctx, *sim.Context.Config(), registry, logr.Discard(),
			engine.NewMetricsAdapter)
		Expect(err).NotTo(HaveOccurred())
		sim.Context.metricsBus = bus

		submit(ctx, sim, 4*group)
		for range 4 * group {
			sim.addRequestToQueue(<-sim.newRequests.Channel)
		}
		for range 2 * group {
			sim.processRequest(sim.dequeue())
		}
		for range group {
			reqCtx := sim.dequeue()
			DeferCleanup(reqCtx.SignalDone)
			reqCtx.HandleRequest()
		}
		// processRequest signals done for the requests it runs, this for those the
		// test leaves waiting.
		DeferCleanup(func() {
			for reqCtx := sim.dequeue(); reqCtx != nil; reqCtx = sim.dequeue() {
				reqCtx.SignalDone()
			}
		})
		return sim, registry
	}

	DescribeTable("count every event that finds the bus and adapter queues full",
		func(engine Engine, want map[string]float64) {
			ctx, cancel := context.WithCancel(context.Background())
			DeferCleanup(cancel)
			sim, registry := fillQueues(ctx, engine)
			Expect(sim.Context.metricsBus.Start(ctx)).To(Succeed())

			totals := metricTotals(registry, want)
			Eventually(totals).Should(Equal(want))
			Consistently(totals).Should(Equal(want))
		},
		Entry("vLLM", vllm.New(), vllmTotals(group, group, group, 2*group)),
		Entry("SGLang", sglang.New(), sglangTotals(group, group, 2*group)),
	)

	DescribeTable("leave out the events queued before and emitted after a switch to fake metrics",
		func(engine Engine, names map[string]float64) {
			ctx, cancel := context.WithCancel(context.Background())
			DeferCleanup(cancel)
			sim, registry := fillQueues(ctx, engine)
			sim.Context.metricsBus.ApplyFakeMetricsUpdate(engine.NewFakeMetrics())

			totals := metricTotals(registry, names)
			atSwitch := totals()
			for range group {
				sim.processRequest(sim.dequeue())
			}
			Expect(sim.Context.metricsBus.Start(ctx)).To(Succeed())
			Consistently(totals).Should(Equal(atSwitch))
		},
		Entry("vLLM", vllm.New(), vllmTotals(0, 0, 0, 0)),
		Entry("SGLang", sglang.New(), sglangTotals(0, 0, 0)),
	)

	const requests = 500

	DescribeTable("add up once concurrent requests have finished",
		func(engine Engine, want map[string]float64) {
			ctx := context.Background()
			sim := newTestSim("--max-num-seqs", "2", "--max-waiting-queue-length", strconv.Itoa(requests))
			sim.Context.logger = logr.Discard()
			sim.Context.Engine = engine
			Expect(sim.InitializeSim(ctx)).To(Succeed())
			DeferCleanup(sim.Stop)

			for _, respChan := range submit(ctx, sim, requests) {
				for range respChan.Channel {
				}
			}

			totals := metricTotals(sim.MetricsRegistry(), want)
			Eventually(totals).Should(Equal(want))
			Consistently(totals).Should(Equal(want))
		},
		Entry("vLLM", vllm.New(), vllmTotals(0, 0, requests/2, requests)),
		Entry("SGLang", sglang.New(), sglangTotals(0, 0, requests)),
	)
})
