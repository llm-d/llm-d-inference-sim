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

// Unit tests for VLLMMetricsAdapter that do not duplicate the integration
// coverage under pkg/tests/. These cover paths not otherwise exercised: bus
// nil-safety, adapter initial values, direct event handler invocations,
// fake-mode filtering, and ApplyFakeMetricsUpdate scalar/reset paths reached
// without booting the simulator.

package vllm

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/go-logr/logr"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
)

func newTestConfig() common.Configuration {
	return common.Configuration{
		Model:                      common.TestModelName,
		ServedModelNames:           []string{common.TestModelName},
		DisplayModelName:           common.TestModelName,
		Lora:                       common.LoraConfig{MaxLoras: 2},
		MaxNumSeqs:                 4,
		MaxWaitingQueueLength:      8,
		MaxModelLen:                1024,
		KVCache:                    common.KVCacheConfig{KVCacheSize: 128, TokenBlockSize: 16, KVCacheDType: "auto"},
		FakeMetricsRefreshInterval: 20 * time.Millisecond,
	}
}

// newTestAdapter builds a VLLMMetricsAdapter with a fresh Prometheus registry
// and a canceled-on-cleanup context, which stops all updater goroutines and
// the ticker.
func newTestAdapter(cfg common.Configuration) (*vllmMetricsAdapter, *metrics.MetricsBus) {
	ctx, cancel := context.WithCancel(context.Background())
	DeferCleanup(cancel)

	registry := prometheus.NewRegistry()
	adapter, err := newMetricsAdapter(ctx, registry, logr.Discard(), cfg)
	Expect(err).NotTo(HaveOccurred())
	Expect(adapter.Start(ctx)).To(Succeed())

	bus, err := metrics.NewMetricsBus(ctx, cfg, registry, logr.Discard(),
		func(context.Context, *prometheus.Registry, logr.Logger,
			common.Configuration) (metrics.MetricsAdapter, error) {
			return adapter, nil
		})
	Expect(err).NotTo(HaveOccurred())

	return adapter, bus
}

var _ = Describe("MetricsBus", func() {
	It("has a nil-safe ApplyFakeMetricsUpdate", func() {
		var b *metrics.MetricsBus
		Expect(func() { b.ApplyFakeMetricsUpdate(&VLLMFakeMetrics{}) }).NotTo(Panic())
	})

	It("treats a nil fake-metrics update as a no-op on a live bus", func() {
		_, bus := newTestAdapter(newTestConfig())
		Expect(func() { bus.ApplyFakeMetricsUpdate(nil) }).NotTo(Panic())
	})
})

var _ = Describe("VLLMMetricsAdapter", func() {
	Describe("initial values", func() {
		It("starts request and cache gauges at zero and stamps cache_config_info", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			Expect(testutil.ToFloat64(adapter.runningRequests.WithLabelValues(common.TestModelName))).To(BeZero())
			Expect(testutil.ToFloat64(adapter.waitingRequests.WithLabelValues(common.TestModelName))).To(BeZero())
			Expect(testutil.ToFloat64(adapter.kvCacheUsagePercentage.WithLabelValues(common.TestModelName))).To(BeZero())
			// cache_config_info is a one-shot gauge stamped with 1 by setInitialValues.
			Expect(testutil.ToFloat64(adapter.cacheConfig.WithLabelValues("16", "auto", "0", "128"))).To(Equal(float64(1)))
		})

		It("exports the size of the CPU tier only when there is one", func() {
			adapter, _ := newTestAdapter(newTestConfig())
			Expect(testutil.GatherAndCount(adapter.registry, VLLMKVOffloadConfigName)).To(BeZero())

			cfg := newTestConfig()
			cfg.KVCache.KVCacheCPUSize = 512
			adapter, _ = newTestAdapter(cfg)
			Expect(testutil.ToFloat64(adapter.kvOffloadConfig.WithLabelValues(common.TestModelName, "512", "1", "0", "8192"))).
				To(Equal(float64(1)))
		})

		It("exports the preemption, external prefix cache and prompt token source counters at zero before the first request", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			expected := fmt.Sprintf(`
# HELP vllm:external_prefix_cache_hits_total External prefix cache hits from KV connector cross-instance cache sharing, in terms of number of cached tokens.
# TYPE vllm:external_prefix_cache_hits_total counter
vllm:external_prefix_cache_hits_total{model_name=%[1]q} 0
# HELP vllm:external_prefix_cache_queries_total External prefix cache queries from KV connector cross-instance cache sharing, in terms of number of queried tokens.
# TYPE vllm:external_prefix_cache_queries_total counter
vllm:external_prefix_cache_queries_total{model_name=%[1]q} 0
# HELP vllm:num_preemptions_total Cumulative number of preemption from the engine.
# TYPE vllm:num_preemptions_total counter
vllm:num_preemptions_total{model_name=%[1]q} 0
# HELP vllm:prompt_tokens_by_source_total Number of prompt tokens by source.
# TYPE vllm:prompt_tokens_by_source_total counter
vllm:prompt_tokens_by_source_total{model_name=%[1]q,source="external_kv_transfer"} 0
vllm:prompt_tokens_by_source_total{model_name=%[1]q,source="local_cache_hit"} 0
vllm:prompt_tokens_by_source_total{model_name=%[1]q,source="local_compute"} 0
# HELP vllm:prompt_tokens_cached_total Number of cached prompt tokens (local + external).
# TYPE vllm:prompt_tokens_cached_total counter
vllm:prompt_tokens_cached_total{model_name=%[1]q} 0
`, common.TestModelName)
			Expect(testutil.GatherAndCompare(adapter.registry, strings.NewReader(expected),
				VLLMExternalPrefixCacheHitsTotalMetricName, VLLMExternalPrefixCacheQueriesTotalMetricName,
				VLLMNumPreemptionsTotalMetricName, VLLMPromptTokensBySourceTotalMetricName,
				VLLMPromptTokensCachedTotalMetricName)).To(Succeed())
		})
	})

	Describe("event handlers", func() {
		It("updates the waiting gauge on queue/dequeue", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnRequestQueued(metrics.RequestQueued{})
			adapter.OnRequestQueued(metrics.RequestQueued{})
			Eventually(metrics.GaugeValue(adapter.waitingRequests)).Should(Equal(float64(2)))

			adapter.OnRequestDequeued(metrics.RequestDequeued{})
			Eventually(metrics.GaugeValue(adapter.waitingRequests)).Should(Equal(float64(1)))
		})

		It("updates the running gauge on OnRequestRunning", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnRequestRunning(metrics.RequestRunning{})
			adapter.OnRequestRunning(metrics.RequestRunning{})
			Eventually(metrics.GaugeValue(adapter.runningRequests)).Should(Equal(float64(2)))
		})

		It("counts tokens while the request runs", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnPrefillEnded(metrics.PrefillEnded{PromptTokens: 10, GenerationTokens: 1})
			adapter.OnTokenGenerated(metrics.TokenGenerated{InterTokenLatency: 0.01})
			adapter.OnTokenGenerated(metrics.TokenGenerated{InterTokenLatency: 0.01})

			Eventually(metrics.CounterValue(adapter.promptTokensTotal, common.TestModelName)).Should(Equal(float64(10)))
			Eventually(metrics.CounterValue(adapter.generationTokensTotal, common.TestModelName)).Should(Equal(float64(3)))

			adapter.OnRequestSucceeded(metrics.RequestSucceeded{PromptTokens: 10, GenerationTokens: 5, UnreportedTokens: 2,
				GenTokensPerChoice: []int{5}, FinishReason: common.ToolsFinishReason})
			Eventually(metrics.CounterValue(adapter.generationTokensTotal, common.TestModelName)).Should(Equal(float64(5)))
			Consistently(metrics.CounterValue(adapter.promptTokensTotal, common.TestModelName), 50*time.Millisecond).
				Should(Equal(float64(10)))
		})

		It("buffers the generation token counter for every token", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			_, _, _, tokens := metrics.ChannelCapacities(adapter.config)
			Expect(adapter.generationTokensTotalChan.Channel).To(HaveCap(tokens))
		})

		It("decrements running and counts the request on success", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnRequestRunning(metrics.RequestRunning{})
			Eventually(metrics.GaugeValue(adapter.runningRequests)).Should(Equal(float64(1)))

			adapter.OnRequestSucceeded(metrics.RequestSucceeded{
				PromptTokens:       10,
				GenerationTokens:   20,
				GenTokensPerChoice: []int{20},
				FinishReason:       "stop",
				E2ELatency:         0.5,
				InferenceTime:      0.4,
			})
			Eventually(metrics.GaugeValue(adapter.runningRequests)).Should(BeZero())
			Eventually(metrics.CounterValue(adapter.requestSuccessTotal, common.TestModelName, "stop")).Should(Equal(float64(1)))
		})

		It("exports the max generation tokens histogram under vLLM's name", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnRequestSucceeded(metrics.RequestSucceeded{GenTokensPerChoice: []int{3}, FinishReason: "stop"})
			Eventually(func() (int, error) {
				return testutil.GatherAndCount(adapter.registry, "vllm:request_max_num_generation_tokens")
			}).Should(Equal(1))
		})

		It("observes a zero time per output token for a single-token output", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnDecodeEnded(metrics.DecodeEnded{GenerationTokens: 0, DecodeDuration: 0.002, FinishReason: "length"})

			Eventually(func(g Gomega) {
				families, err := adapter.registry.Gather()
				g.Expect(err).NotTo(HaveOccurred())
				found := false
				for _, family := range families {
					if family.GetName() == VLLMReqTPOTMetricName && len(family.GetMetric()) == 1 {
						found = true
						g.Expect(family.GetMetric()[0].GetHistogram().GetSampleCount()).To(Equal(uint64(1)))
						g.Expect(family.GetMetric()[0].GetHistogram().GetSampleSum()).To(BeZero())
					}
				}
				g.Expect(found).To(BeTrue())
			}).Should(Succeed())
		})

		It("observes queue time with the e2e latency of each finished request", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnRequestDequeued(metrics.RequestDequeued{})
			adapter.OnRequestSucceeded(metrics.RequestSucceeded{GenTokensPerChoice: []int{1}, FinishReason: "stop", QueueTime: 0})
			adapter.OnRequestFailed(metrics.RequestFailed{QueueTime: 0.2})

			Eventually(func(g Gomega) {
				families, err := adapter.registry.Gather()
				g.Expect(err).NotTo(HaveOccurred())
				var queueCount, e2eCount uint64
				var queueSum float64
				for _, family := range families {
					if len(family.GetMetric()) != 1 {
						continue
					}
					histogram := family.GetMetric()[0].GetHistogram()
					switch family.GetName() {
					case VLLMReqQueueTimeMetricName:
						queueCount, queueSum = histogram.GetSampleCount(), histogram.GetSampleSum()
					case VLLME2EReqLatencyMetricName:
						e2eCount = histogram.GetSampleCount()
					}
				}
				g.Expect(queueCount).To(Equal(uint64(2)))
				g.Expect(queueSum).To(BeNumerically("~", 0.2, 1e-9))
				g.Expect(e2eCount).To(Equal(uint64(2)))
			}).Should(Succeed())
		})

		It("labels request_success_total with vLLM's finished_reason", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnRequestSucceeded(metrics.RequestSucceeded{GenTokensPerChoice: []int{1}, FinishReason: "stop"})
			expected := fmt.Sprintf(`
# HELP vllm:request_success_total Count of successfully processed requests.
# TYPE vllm:request_success_total counter
vllm:request_success_total{finished_reason="stop",model_name=%q} 1
`, common.TestModelName)
			Eventually(func() error {
				return testutil.GatherAndCompare(adapter.registry, strings.NewReader(expected), VLLMSuccessTotalMetricName)
			}).Should(Succeed())
		})

		It("counts a request that ended in tool calls under vLLM's stop finished_reason", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnRequestSucceeded(metrics.RequestSucceeded{GenTokensPerChoice: []int{1},
				FinishReason: common.ToolsFinishReason})
			expected := fmt.Sprintf(`
# HELP vllm:request_success_total Count of successfully processed requests.
# TYPE vllm:request_success_total counter
vllm:request_success_total{finished_reason="stop",model_name=%q} 1
`, common.TestModelName)
			Eventually(func() error {
				return testutil.GatherAndCompare(adapter.registry, strings.NewReader(expected), VLLMSuccessTotalMetricName)
			}).Should(Succeed())
		})

		It("updates the KV-cache usage gauge", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnKVCacheUsageChanged(metrics.KVCacheUsageChanged{KVCacheUsagePerc: 0.75})
			Eventually(metrics.GaugeValue(adapter.kvCacheUsagePercentage)).Should(Equal(0.75))
		})

		It("stamps each lora_requests_info series later than the one before it", func() {
			cfg := newTestConfig()
			cfg.Lora.LoraModules = []common.LoraModule{{Name: "lora1", Path: "/lora1"}}
			adapter, _ := newTestAdapter(cfg)

			// label order: max_lora, running_lora_adapters, waiting_lora_adapters
			waiting := func() float64 { return testutil.ToFloat64(adapter.loraInfo.WithLabelValues("2", "", "lora1")) }
			running := func() float64 { return testutil.ToFloat64(adapter.loraInfo.WithLabelValues("2", "lora1", "")) }

			adapter.OnLoRASetsChanged(metrics.LoRASetsChanged{Waiting: map[string]int{"lora1": 1}})
			Eventually(waiting).ShouldNot(BeZero())
			adapter.OnLoRASetsChanged(metrics.LoRASetsChanged{Running: map[string]int{"lora1": 1}})
			Eventually(running).Should(BeNumerically(">", waiting()))
		})

		It("splits prompt tokens by source", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnPrefillEnded(metrics.PrefillEnded{PromptTokens: 100, CachedPromptTokens: 40, GenerationTokens: 1})
			adapter.OnPrefillEnded(metrics.PrefillEnded{PromptTokens: 50, CachedPromptTokens: 10,
				DoRemotePrefill: true, GenerationTokens: 1})

			expected := fmt.Sprintf(`
# HELP vllm:prompt_tokens_by_source_total Number of prompt tokens by source.
# TYPE vllm:prompt_tokens_by_source_total counter
vllm:prompt_tokens_by_source_total{model_name=%[1]q,source="external_kv_transfer"} 40
vllm:prompt_tokens_by_source_total{model_name=%[1]q,source="local_cache_hit"} 50
vllm:prompt_tokens_by_source_total{model_name=%[1]q,source="local_compute"} 60
# HELP vllm:prompt_tokens_cached_total Number of cached prompt tokens (local + external).
# TYPE vllm:prompt_tokens_cached_total counter
vllm:prompt_tokens_cached_total{model_name=%[1]q} 90
`, common.TestModelName)
			Eventually(func() error {
				return testutil.GatherAndCompare(adapter.registry, strings.NewReader(expected),
					VLLMPromptTokensBySourceTotalMetricName, VLLMPromptTokensCachedTotalMetricName)
			}).Should(Succeed())
			Eventually(metrics.CounterValue(adapter.promptTokensTotal, common.TestModelName)).Should(Equal(float64(150)))
		})

		It("counts the tokens of a remote prefill as external prefix cache queries and hits", func() {
			adapter, _ := newTestAdapter(newTestConfig())
			hits := metrics.CounterValue(adapter.externalPrefixCacheHitsTotal, common.TestModelName)
			queries := metrics.CounterValue(adapter.externalPrefixCacheQueriesTotal, common.TestModelName)

			adapter.OnPrefillStarted(metrics.PrefillStarted{RemotePrefillTokens: 40})
			adapter.OnPrefillStarted(metrics.PrefillStarted{QueueTime: 0.1})
			adapter.OnPrefillStarted(metrics.PrefillStarted{RemotePrefillTokens: 10})
			Eventually(hits).Should(Equal(float64(50)))
			Eventually(queries).Should(Equal(float64(50)))
		})

		It("counts the tokens of the CPU tier as external prefix cache hits", func() {
			adapter, _ := newTestAdapter(newTestConfig())
			bySource := func(source string) func() float64 {
				return func() float64 {
					return testutil.ToFloat64(adapter.promptTokensBySourceTotal.WithLabelValues(common.TestModelName, source))
				}
			}

			adapter.OnPrefixCacheQueried(metrics.PrefixCacheQueried{QueriedTokens: 100, CachedPromptTokens: 60,
				CPUQueriedTokens: 85, CPUCachedTokens: 45})
			adapter.OnPrefillEnded(metrics.PrefillEnded{PromptTokens: 100, CachedPromptTokens: 60, CPUCachedTokens: 45,
				GenerationTokens: 1})
			Eventually(metrics.CounterValue(adapter.prefixCacheQueriesTotal, common.TestModelName)).Should(Equal(float64(100)))
			Eventually(metrics.CounterValue(adapter.prefixCacheHitsTotal, common.TestModelName)).Should(Equal(float64(15)))
			Eventually(metrics.CounterValue(adapter.externalPrefixCacheQueriesTotal, common.TestModelName)).Should(Equal(float64(85)))
			Eventually(metrics.CounterValue(adapter.externalPrefixCacheHitsTotal, common.TestModelName)).Should(Equal(float64(45)))
			Eventually(bySource(promptSourceLocalCacheHit)).Should(Equal(float64(15)))
			Eventually(bySource(promptSourceExternalKVTransfer)).Should(Equal(float64(45)))
			Eventually(bySource(promptSourceLocalCompute)).Should(Equal(float64(40)))
			Eventually(metrics.CounterValue(adapter.promptTokensCachedTotal, common.TestModelName)).Should(Equal(float64(60)))
		})

		It("accumulates prefix-cache counters", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			adapter.OnPrefixCacheQueried(metrics.PrefixCacheQueried{QueriedTokens: 100, CachedPromptTokens: 40})
			adapter.OnPrefixCacheQueried(metrics.PrefixCacheQueried{QueriedTokens: 50, CachedPromptTokens: 10})
			Eventually(metrics.CounterValue(adapter.prefixCacheQueriesTotal, common.TestModelName)).Should(Equal(float64(150)))
			Eventually(metrics.CounterValue(adapter.prefixCacheHitsTotal, common.TestModelName)).Should(Equal(float64(50)))
		})
	})

	Describe("fake mode", func() {
		It("drops real-path events", func() {
			cfg := newTestConfig()
			cfg.FakeMetrics = &VLLMFakeMetrics{}
			adapter, _ := newTestAdapter(cfg)

			adapter.OnRequestQueued(metrics.RequestQueued{})
			adapter.OnRequestRunning(metrics.RequestRunning{})
			adapter.OnKVCacheUsageChanged(metrics.KVCacheUsageChanged{KVCacheUsagePerc: 0.9})
			adapter.OnPrefixCacheQueried(metrics.PrefixCacheQueried{QueriedTokens: 5, CachedPromptTokens: 3})
			adapter.OnPrefillEnded(metrics.PrefillEnded{PromptTokens: 5, GenerationTokens: 1})
			adapter.OnTokenGenerated(metrics.TokenGenerated{InterTokenLatency: 0.01})

			// Nothing should change; Consistently gives the updater goroutines a
			// chance to run and still find zeros.
			Consistently(metrics.GaugeValue(adapter.waitingRequests), 50*time.Millisecond).Should(BeZero())
			Expect(metrics.GaugeValue(adapter.runningRequests)()).To(BeZero())
			Expect(metrics.GaugeValue(adapter.kvCacheUsagePercentage)()).To(BeZero())
			Expect(metrics.CounterValue(adapter.prefixCacheQueriesTotal, common.TestModelName)()).To(BeZero())
			Expect(metrics.CounterValue(adapter.promptTokensTotal, common.TestModelName)()).To(BeZero())
			Expect(metrics.CounterValue(adapter.generationTokensTotal, common.TestModelName)()).To(BeZero())
		})

		It("applies fixed scalar values via ApplyUpdate", func() {
			cfg := newTestConfig()
			cfg.FakeMetrics = &VLLMFakeMetrics{}
			adapter, _ := newTestAdapter(cfg)

			kv := 0.4
			upd := &VLLMFakeMetrics{
				RunningRequests:        &common.FakeMetricWithFunction{FixedValue: 3},
				WaitingRequests:        &common.FakeMetricWithFunction{FixedValue: 7},
				KVCacheUsagePercentage: &common.FakeMetricWithFunction{FixedValue: kv},
			}
			adapter.ApplyFakeMetricsUpdate(upd)

			Eventually(metrics.GaugeValue(adapter.runningRequests)).Should(Equal(float64(3)))
			Eventually(metrics.GaugeValue(adapter.waitingRequests)).Should(Equal(float64(7)))
			Eventually(metrics.GaugeValue(adapter.kvCacheUsagePercentage)).Should(Equal(kv))
		})

		It("enters fake mode from a real-metrics adapter on first ApplyUpdate", func() {
			adapter, _ := newTestAdapter(newTestConfig())

			Expect(adapter.fake.Load()).To(BeNil())

			kv := 0.95
			upd := &VLLMFakeMetrics{
				RunningRequests:        &common.FakeMetricWithFunction{FixedValue: 20},
				WaitingRequests:        &common.FakeMetricWithFunction{FixedValue: 10},
				KVCacheUsagePercentage: &common.FakeMetricWithFunction{FixedValue: kv},
			}
			adapter.ApplyFakeMetricsUpdate(upd)

			Expect(adapter.fake.Load()).NotTo(BeNil())
			Eventually(metrics.GaugeValue(adapter.runningRequests)).Should(Equal(float64(20)))
			Eventually(metrics.GaugeValue(adapter.waitingRequests)).Should(Equal(float64(10)))
			Eventually(metrics.GaugeValue(adapter.kvCacheUsagePercentage)).Should(Equal(kv))

			// Real-path events must no-op after entering fake mode.
			adapter.OnRequestRunning(metrics.RequestRunning{})
			adapter.OnKVCacheUsageChanged(metrics.KVCacheUsageChanged{KVCacheUsagePerc: 0.1})
			Consistently(metrics.GaugeValue(adapter.runningRequests)).Should(Equal(float64(20)))
			Consistently(metrics.GaugeValue(adapter.kvCacheUsagePercentage)).Should(Equal(kv))
		})

		It("enters fake mode concurrently with real-path event handlers without data races", func() {
			adapter, _ := newTestAdapter(newTestConfig())
			done := make(chan struct{})
			go func() {
				defer close(done)
				for range 2000 {
					adapter.OnRequestQueued(metrics.RequestQueued{})
					adapter.OnRequestRunning(metrics.RequestRunning{})
					adapter.OnKVCacheUsageChanged(metrics.KVCacheUsageChanged{KVCacheUsagePerc: 0.25})
				}
			}()
			for range 50 {
				adapter.ApplyFakeMetricsUpdate(&VLLMFakeMetrics{
					RunningRequests:        &common.FakeMetricWithFunction{FixedValue: 9},
					WaitingRequests:        &common.FakeMetricWithFunction{FixedValue: 3},
					KVCacheUsagePercentage: &common.FakeMetricWithFunction{FixedValue: 0.8},
				})
			}
			<-done
			Expect(adapter.fake.Load()).NotTo(BeNil())
			Eventually(metrics.GaugeValue(adapter.runningRequests)).Should(Equal(float64(9)))
			Eventually(metrics.GaugeValue(adapter.waitingRequests)).Should(Equal(float64(3)))
			Eventually(metrics.GaugeValue(adapter.kvCacheUsagePercentage)).Should(Equal(0.8))
		})

		It("starts and stops the ticker as generators are enabled and cleared", func() {
			cfg := newTestConfig()
			cfg.FakeMetrics = &VLLMFakeMetrics{}
			adapter, _ := newTestAdapter(cfg)

			// Enable a generator: ticker must come up.
			upd := &VLLMFakeMetrics{
				RunningRequests: &common.FakeMetricWithFunction{
					IsFunction: true,
					Function: &common.FunctionInfo{
						Name:   common.RampFuncName,
						Start:  0,
						End:    5,
						Period: 100 * time.Millisecond,
					},
				},
			}
			adapter.ApplyFakeMetricsUpdate(upd)

			Expect(adapter.generators.Running()).To(BeTrue(), "expected ticker running after generator enabled")

			// Replace the generator with a fixed value: generator set becomes empty,
			// ticker must stop.
			upd2 := &VLLMFakeMetrics{
				RunningRequests: &common.FakeMetricWithFunction{FixedValue: 2},
			}
			adapter.ApplyFakeMetricsUpdate(upd2)

			Expect(adapter.generators.Running()).To(BeFalse(), "expected ticker stopped after generators cleared")
		})

		It("stops the ticker on Close", func() {
			cfg := newTestConfig()
			cfg.FakeMetrics = &VLLMFakeMetrics{}
			adapter, _ := newTestAdapter(cfg)

			upd := &VLLMFakeMetrics{
				WaitingRequests: &common.FakeMetricWithFunction{
					IsFunction: true,
					Function: &common.FunctionInfo{
						Name:   common.RampFuncName,
						Start:  0,
						End:    10,
						Period: 100 * time.Millisecond,
					},
				},
			}
			adapter.ApplyFakeMetricsUpdate(upd)
			Expect(adapter.Close()).To(Succeed())

			Expect(adapter.generators.Running()).To(BeFalse(), "expected ticker stopped after Close")

			adapter.ApplyFakeMetricsUpdate(&VLLMFakeMetrics{
				WaitingRequests: &common.FakeMetricWithFunction{FixedValue: 1},
			})
			adapter.ApplyFakeMetricsUpdate(upd)
			Expect(adapter.generators.Running()).To(BeFalse(), "expected no ticker restart after Close")
		})

		It("resets collectors in place and drops stale series", func() {
			cfg := newTestConfig()
			cfg.FakeMetrics = &VLLMFakeMetrics{}
			adapter, _ := newTestAdapter(cfg)

			ttft := adapter.ttft
			promptTokensTotal := adapter.promptTokensTotal
			requestSuccessTotal := adapter.requestSuccessTotal

			firstTotal, secondTotal := int64(10), int64(4)
			adapter.ApplyFakeMetricsUpdate(&VLLMFakeMetrics{
				TTFTBucketValues:    []int{1, 2},
				TotalPromptTokens:   &firstTotal,
				RequestSuccessTotal: map[string]int64{"stop": 3, "length": 2},
			})
			Eventually(metrics.CounterValue(adapter.promptTokensTotal, common.TestModelName)).Should(Equal(float64(firstTotal)))
			Eventually(metrics.CounterValue(adapter.requestSuccessTotal, common.TestModelName, "length")).Should(Equal(float64(2)))

			adapter.ApplyFakeMetricsUpdate(&VLLMFakeMetrics{
				TTFTBucketValues:    []int{0, 1},
				TotalPromptTokens:   &secondTotal,
				RequestSuccessTotal: map[string]int64{"stop": 1},
			})
			Eventually(metrics.CounterValue(adapter.promptTokensTotal, common.TestModelName)).Should(Equal(float64(secondTotal)))
			Eventually(metrics.CounterValue(adapter.requestSuccessTotal, common.TestModelName, "stop")).Should(Equal(float64(1)))
			Expect(metrics.CounterValue(adapter.requestSuccessTotal, common.TestModelName, "length")()).To(Equal(float64(0)))
			Expect(testutil.CollectAndCount(adapter.requestSuccessTotal)).To(Equal(len(common.RequiredFinishReasons)))

			Expect(adapter.ttft).To(BeIdenticalTo(ttft))
			Expect(adapter.promptTokensTotal).To(BeIdenticalTo(promptTokensTotal))
			Expect(adapter.requestSuccessTotal).To(BeIdenticalTo(requestSuccessTotal))
			Expect(testutil.GatherAndCount(adapter.registry, VLLMTTFTMetricName)).To(Equal(1))
		})
	})

})
