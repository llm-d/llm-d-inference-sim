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

// Unit tests for the bus itself. Adapter-side coverage lives with each
// engine's adapter (vLLM's is in pkg/engine/vllm).

package metrics

import (
	"context"
	"time"

	"github.com/go-logr/logr"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

func newBusTestConfig() common.Configuration {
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

var _ = Describe("LoRA ref counting on the bus", func() {
	It("moves adapters through waiting -> running -> done, or waiting -> dropped", func() {
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)

		bus, err := NewMetricsBus(ctx, newBusTestConfig(), prometheus.NewRegistry(), logr.Discard(),
			NewStubAdapter)
		Expect(err).NotTo(HaveOccurred())
		Expect(bus.Start(ctx)).To(Succeed())

		send := func(name string, state LoRAState) {
			common.WriteToChannel(bus.LoRAChanged,
				LoRAChanged{Model: name, State: state, Queued: true},
				logr.Discard())
		}

		send("a", LoRAWaiting)
		send("b", LoRAWaiting)
		Eventually(loraKeys(&bus.waitingLoras)).Should(ConsistOf("a", "b"))

		send("a", LoRARunning)
		Eventually(loraKeys(&bus.waitingLoras)).Should(ConsistOf("b"))
		Eventually(loraKeys(&bus.runningLoras)).Should(ConsistOf("a"))

		send("a", LoRADone)
		send("b", LoRARunning)
		send("b", LoRADone)
		Eventually(loraKeys(&bus.waitingLoras)).Should(BeEmpty())
		Eventually(loraKeys(&bus.runningLoras)).Should(BeEmpty())

		send("c", LoRAWaiting)
		Eventually(loraKeys(&bus.waitingLoras)).Should(ConsistOf("c"))
		send("c", LoRADropped)
		Eventually(loraKeys(&bus.waitingLoras)).Should(BeEmpty())
		Consistently(loraKeys(&bus.runningLoras)).Should(BeEmpty())
	})
})

var _ = Describe("LoRA waiting references", func() {
	It("releases a waiting reference only for a request that queued", func() {
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)

		bus, err := NewMetricsBus(ctx, newBusTestConfig(), prometheus.NewRegistry(), logr.Discard(),
			NewStubAdapter)
		Expect(err).NotTo(HaveOccurred())
		Expect(bus.Start(ctx)).To(Succeed())

		send := func(state LoRAState, queued bool) {
			common.WriteToChannel(bus.LoRAChanged, LoRAChanged{Model: "a", State: state, Queued: queued},
				logr.Discard())
		}

		// B queues for adapter a, then A, which went straight to a free worker,
		// starts on the same adapter: B is still waiting.
		send(LoRAWaiting, true)
		send(LoRARunning, false)
		Eventually(loraKeys(&bus.runningLoras)).Should(ConsistOf("a"))
		Consistently(loraKeys(&bus.waitingLoras)).Should(ConsistOf("a"))

		// A rejected request that never queued releases nothing either.
		send(LoRADropped, false)
		Consistently(loraKeys(&bus.waitingLoras)).Should(ConsistOf("a"))

		send(LoRARunning, true)
		Eventually(loraKeys(&bus.waitingLoras)).Should(BeEmpty())
	})
})

var _ = Describe("Disabled metrics bus", func() {
	It("discards every write and closes without an adapter", func() {
		bus := NewDisabledMetricsBus()

		Expect(func() {
			common.WriteToChannel(bus.RequestQueued, RequestQueued{}, logr.Discard())
			common.WriteToChannel(bus.RequestSucceeded, RequestSucceeded{}, logr.Discard())
			common.WriteToChannel(bus.LoRAChanged, LoRAChanged{Model: "a", State: LoRAWaiting}, logr.Discard())
			bus.ApplyFakeMetricsUpdate(&stubFakeMetrics{})
		}).NotTo(Panic())
		Expect(common.WriteToChannelWithError(bus.TokenGenerated, TokenGenerated{})).To(Succeed())
		Expect(bus.Close()).To(Succeed())
	})
})

var _ = DescribeTable("Emitting on a bus that nothing drains returns",
	func(disabled, shutDown bool) {
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		bus := NewDisabledMetricsBus()
		if !disabled {
			var err error
			bus, err = NewMetricsBus(ctx, newBusTestConfig(), prometheus.NewRegistry(), logr.Discard(),
				NewStubAdapter)
			Expect(err).NotTo(HaveOccurred())
		}
		if shutDown {
			Expect(bus.Start(ctx)).To(Succeed())
		}

		// Far more events than the queues hold.
		done := make(chan struct{})
		go func() {
			defer close(done)
			for range 1000 {
				bus.EmitRequestQueued(RequestQueued{})
				bus.EmitRequestDequeued(RequestDequeued{})
				bus.EmitRequestRunning(RequestRunning{})
				bus.EmitRequestSucceeded(RequestSucceeded{})
				bus.EmitRequestFailed(RequestFailed{})
			}
		}()
		if shutDown {
			cancel()
		}
		Eventually(done).Should(BeClosed())
		Expect(bus.Close()).To(Succeed())
	},
	Entry("when it is disabled", true, false),
	Entry("when it never started", false, false),
	Entry("when it shuts down meanwhile", false, true),
)

type stubFakeMetrics struct{}

func (*stubFakeMetrics) Validate() error         { return nil }
func (*stubFakeMetrics) New() common.FakeMetrics { return &stubFakeMetrics{} }

// loraKeys returns a poller that snapshots the string keys of a sync.Map-like
// container (any type implementing Range).
func loraKeys(m interface {
	Range(func(any, any) bool)
}) func() []string {
	return func() []string {
		var got []string
		m.Range(func(k, _ any) bool {
			if s, ok := k.(string); ok {
				got = append(got, s)
			}
			return true
		})
		return got
	}
}
