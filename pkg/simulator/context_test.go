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
	"errors"
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
	"github.com/llm-d/llm-d-inference-sim/pkg/dataset"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

var _ = Describe("SimContext", func() {
	DescribeTable("RandomResponses",
		func(ds dataset.Dataset, want bool) {
			Expect((&SimContext{dataset: ds}).RandomResponses()).To(Equal(want))
		},
		Entry("random text", &dataset.DefaultDataset{}, true),
		Entry("echo", &dataset.EchoDataset{}, false),
		Entry("dataset file", &dataset.CustomDataset{}, false),
		Entry("mm-encoder-only", &dataset.MMEncoderOnlyDataset{}, false),
	)
})

type lifecycleHook struct {
	metrics.StubAdapter
	tokenizer.Tokenizer
	fn func() error
}

func (h lifecycleHook) Close() error                                        { return h.fn() }
func (lifecycleHook) TraceRequest(*tracing.FinishedRequest)                 {}
func (h lifecycleHook) Shutdown(context.Context) error                      { return h.fn() }
func (h lifecycleHook) EncodeEvent(kvcache.Event) ([]byte, error)           { return []byte{0x80}, h.fn() }
func (h lifecycleHook) RenderOutputText(string) ([]uint32, []string, error) { return nil, nil, h.fn() }

type lifecycleEngine struct {
	vllm.Engine
	onEvent  func(string, int, bool)
	onEncode func() error
	encGate  <-chan struct{}
	encErr   error
}

func (e lifecycleEngine) NewMetricsAdapter(ctx context.Context, _ *prometheus.Registry, _ logr.Logger,
	cfg common.Configuration) (metrics.MetricsAdapter, error) {
	return lifecycleHook{fn: func() error { e.onEvent("m", cfg.Rank, ctx.Err() != nil); return nil }}, nil
}
func (e lifecycleEngine) NewRequestTracer(cfg common.Configuration) (tracing.RequestTracer, error) {
	if e.onEvent == nil {
		return nil, nil
	}
	return lifecycleHook{fn: func() error { e.onEvent("t", cfg.Rank, true); return nil }}, nil
}
func (e lifecycleEngine) NewKVEventEncoder(cfg common.Configuration) (kvcache.EventEncoder, error) {
	if e.encErr != nil && cfg.Rank == 2 {
		<-e.encGate
		return nil, e.encErr
	}
	return lifecycleHook{fn: e.onEncode}, nil
}

func newLifecycleSim(eng Engine) (*Simulator, *common.Configuration) {
	cfg := common.NewConfig()
	vllm.New().ApplyDefaults(cfg)
	cfg.Model, cfg.ServedModelNames = common.TestModelName, []string{common.TestModelName}
	cfg.Mode, cfg.IP, cfg.KVCache.EnableKVCache, cfg.KVCache.ZMQEndpoint = common.ModeEcho, "127.0.0.1", true, ""
	sim, err := New(GinkgoLogr)
	Expect(err).NotTo(HaveOccurred())
	sim.Context.SetConfig(cfg)
	sim.Context.Tokenizer, sim.Context.Engine = tokenizer.NewSimpleTokenizer(), eng
	return sim, cfg
}

var _ = Describe("KV cache helper lifecycle", func() {
	runAsync := func(fn func()) <-chan struct{} {
		done := make(chan struct{})
		go func() { defer close(done); fn() }()
		return done
	}

	It("guards nil state, waits for kvcacheDone, and stops delayed ZMQ publish", func() {
		sim, cfg := newLifecycleSim(nil)
		Expect(sim.Stop).NotTo(Panic())
		Expect(sim.InitializeSim(context.Background())).To(HaveOccurred())
		Expect(sim.Context.kvcacheDone).To(BeNil())

		var closed atomic.Bool
		held := make(chan struct{})
		closeHeld := sync.OnceFunc(func() { close(held) })
		defer closeHeld()
		cfg.KVCache.EnableKVCache = false
		sim.Context.Engine = lifecycleEngine{onEvent: func(string, int, bool) { closed.Store(true) }}
		Expect(sim.InitializeSim(context.Background())).To(Succeed())
		sim.Context.kvcacheDone = held
		stopped := runAsync(sim.Stop)
		Eventually(sim.newRequests.Done, time.Second).Should(BeClosed())
		Consistently(closed.Load, 20*time.Millisecond).Should(BeFalse())
		closeHeld()
		Eventually(stopped, time.Second).Should(BeClosed())
		Expect(closed.Load()).To(BeTrue())
		Expect(sim.Stop).NotTo(Panic())

		var encoded atomic.Int32
		sim, cfg = newLifecycleSim(lifecycleEngine{onEncode: func() error { encoded.Add(1); return nil }})
		cfg.EnableMetrics, cfg.EnableSleepMode, cfg.DevMode = false, true, true
		cfg.KVCache.KVCacheSize, cfg.KVCache.EventBatchSize = 1, 10
		cfg.KVCache.ZMQEndpoint, cfg.KVCache.KVEventFlushInterval, cfg.KVCache.KVEventDelay = "tcp://*:0", 0, time.Hour
		Expect(sim.InitializeSim(context.Background())).To(Succeed())
		stop := sync.OnceValue(func() <-chan struct{} { return runAsync(sim.Stop) })
		DeferCleanup(func() { Eventually(stop(), time.Second).Should(BeClosed()) })
		for range 3 {
			Expect(sim.Context.Sleep()).To(BeTrue())
		}
		Eventually(encoded.Load, time.Second).Should(BeNumerically(">=", int32(3)))
		Eventually(stop(), time.Second).Should(BeClosed())
		Expect(sim.Context.kvcacheDone).To(BeClosed())
	})

	// Swap the default resolver before other specs start background ZMQ dialers.
	DescribeTable("cancels held replay DNS and runs ordered teardown", SpecPriority(1),
		func(multiRank bool, wantEvents []string) {
			entered, canceled, release := make(chan struct{}), make(chan struct{}), make(chan struct{})
			onEnter, onCancel := sync.OnceFunc(func() { close(entered) }), sync.OnceFunc(func() { close(canceled) })
			var events []string
			var sims []*Simulator
			var err error
			errBoom := errors.New("init boom")
			eng := lifecycleEngine{onEvent: func(k string, rank int, canceled bool) {
				events = append(events, fmt.Sprintf("%s%d:%t", k, rank, canceled))
			}}
			sim, cfg := newLifecycleSim(eng)
			// Rank 1 offsets past 65535 so Go cannot share rank 0's DNS lookup.
			cfg.KVCache.KVEventsReplayEndpoint = "tcp://sim-replay.example.test.:65535"
			prev := net.DefaultResolver
			net.DefaultResolver = &net.Resolver{PreferGo: true, Dial: func(dctx context.Context, _, _ string) (net.Conn, error) {
				onEnter()
				select {
				case <-dctx.Done():
					onCancel()
					return nil, dctx.Err()
				case <-release:
					return nil, errors.New("released")
				}
			}}
			var done <-chan struct{}
			if multiRank {
				cfg.DPSize, cfg.DPSinglePort, eng.encGate, eng.encErr = 3, true, entered, errBoom
				done = runAsync(func() { sims, err = Start(context.Background(), cfg, GinkgoLogr, eng) })
			} else {
				cfg.Rank, cfg.Mode = 0, common.ModeRandom
				sim.Context.Tokenizer = lifecycleHook{Tokenizer: sim.Context.Tokenizer, fn: func() error { <-entered; return errBoom }}
				done = runAsync(func() { err = sim.InitializeSim(context.Background()) })
			}
			DeferCleanup(func() {
				onEnter()
				close(release)
				Eventually(done, time.Second).Should(BeClosed())
				net.DefaultResolver = prev
			})
			Eventually(done, 2*time.Second).Should(BeClosed())
			Expect(err).To(MatchError(errBoom))
			Expect(sims).To(BeNil())
			if !multiRank {
				Expect(sim.Context.kvcacheDone).To(BeClosed())
			}
			Eventually(canceled, time.Second).Should(BeClosed())
			Expect(events).To(Equal(wantEvents))
		},
		Entry("on InitializeSim failure", false, []string{"m0:true", "t0:true"}),
		Entry("on Start multi-rank failure and rollback Stop", true, []string{"m2:true", "t2:true", "m1:true", "t1:true", "m0:true", "t0:true"}),
	)
})
