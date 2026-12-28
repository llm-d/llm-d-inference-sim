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
	"os"
	"path/filepath"
	"sync"
	"time"

	"github.com/go-logr/logr"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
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

type simTestDouble struct {
	vllm.Engine
	metrics.MetricsAdapter
	tokenizer.Tokenizer
	fn      func(int) error
	failErr error
}

func (d simTestDouble) Close() error                                        { return d.fn(0) }
func (d simTestDouble) RenderOutputText(string) ([]uint32, []string, error) { return nil, nil, d.fn(0) }
func (d simTestDouble) NewMetricsAdapter(_ context.Context, _ *prometheus.Registry, _ logr.Logger, cfg common.Configuration) (metrics.MetricsAdapter, error) {
	return simTestDouble{MetricsAdapter: metrics.StubAdapter{}, fn: func(int) error { return d.fn(cfg.Rank) }}, nil
}
func (d simTestDouble) NewKVEventEncoder(cfg common.Configuration) (kvcache.EventEncoder, error) {
	if d.failErr != nil && cfg.Rank == 2 {
		return nil, d.failErr
	}
	return d.Engine.NewKVEventEncoder(cfg)
}
func newKVSimCfg(endpoint string) *common.Configuration {
	cfg := common.NewConfig()
	vllm.New().ApplyDefaults(cfg)
	cfg.IP, cfg.Model, cfg.ServedModelNames = "127.0.0.1", common.TestModelName, []string{common.TestModelName}
	cfg.Mode, cfg.EnableMetrics, cfg.EnableSleepMode, cfg.DevMode = common.ModeEcho, false, true, true
	cfg.KVCache.EnableKVCache, cfg.KVCache.EventBatchSize, cfg.KVCache.KVEventFlushInterval, cfg.KVCache.ZMQEndpoint = true, 1, 0, endpoint
	return cfg
}

var _ = Describe("KV cache publisher lifecycle", func() {
	It("guards nil state, waits for kvcacheDone before metrics close, and rolls back multi-rank Start", func() {
		sim, err := New(GinkgoLogr)
		Expect(err).NotTo(HaveOccurred())
		cfg := newKVSimCfg("")
		cfg.KVCache.EnableKVCache, cfg.EnableMetrics = false, true
		sim.Context.SetConfig(cfg)
		sim.Context.Tokenizer = tokenizer.NewSimpleTokenizer()
		Expect(sim.Stop).NotTo(Panic())
		Expect(sim.InitializeSim(context.Background())).To(HaveOccurred())
		Expect(sim.Context.kvcacheDone).To(BeNil())

		closed, held, stopped := make(chan struct{}, 2), make(chan struct{}), make(chan struct{})
		closeHeld := sync.OnceFunc(func() { close(held) })
		defer closeHeld()
		sim.Context.Engine = simTestDouble{fn: func(int) error { closed <- struct{}{}; return nil }}
		Expect(sim.InitializeSim(context.Background())).To(Succeed())
		sim.Context.kvcacheDone = held
		go func() { defer close(stopped); sim.Stop() }()
		Eventually(sim.newRequests.Done, time.Second).Should(BeClosed())
		Consistently(closed, 20*time.Millisecond).ShouldNot(Receive())
		closeHeld()
		Eventually(stopped, time.Second).Should(BeClosed())
		Expect(closed).To(Receive())
		Expect(sim.Stop).NotTo(Panic())

		errBoom, dpCfg := errors.New("rank 2 boom"), newKVSimCfg("")
		dpCfg.EnableMetrics, dpCfg.DPSize, dpCfg.Rank = true, 3, -1
		var closedRanks []int
		sims, err := Start(context.Background(), dpCfg, GinkgoLogr, simTestDouble{
			fn: func(r int) error { closedRanks = append(closedRanks, r); return nil }, failErr: errBoom,
		})
		Expect(err).To(MatchError(errBoom))
		Expect(sims).To(BeNil())
		Expect(closedRanks).To(Equal([]int{1, 0}))
	})

	DescribeTable("releases bound ZMQ endpoint on Stop, reuse, and InitializeSim dataset failure",
		func(useIPC bool) {
			var bindEP string
			var assertReleased func()
			if useIPC {
				dir, err := os.MkdirTemp("/tmp", "kv-")
				Expect(err).NotTo(HaveOccurred())
				DeferCleanup(os.RemoveAll, dir)
				sock := filepath.Join(dir, "s")
				bindEP, assertReleased = "ipc://"+sock, func() { Expect(os.Stat(sock)).Error().To(MatchError(os.ErrNotExist)) }
			} else {
				port, err := common.FreeTCPPort()
				Expect(err).NotTo(HaveOccurred())
				bindEP = fmt.Sprintf("tcp://*:%d", port)
				assertReleased = func() {
					ln, e := net.Listen("tcp", fmt.Sprintf("0.0.0.0:%d", port))
					Expect(e).NotTo(HaveOccurred())
					Expect(ln.Close()).To(Succeed())
				}
			}
			cfg := newKVSimCfg(bindEP)
			sims, err := Start(context.Background(), cfg, GinkgoLogr, vllm.New())
			Expect(err).NotTo(HaveOccurred())
			defer sims[0].Stop()
			Expect(sims[0].Context.Sleep()).To(BeTrue())
			sims[0].Stop()
			Expect(sims[0].Context.kvcacheDone).To(BeClosed())
			assertReleased()
			if !useIPC {
				sims2, err := Start(context.Background(), cfg, GinkgoLogr, vllm.New())
				Expect(err).NotTo(HaveOccurred())
				sims2[0].Stop()
				assertReleased()
			}
			cfg.Mode = common.ModeRandom
			sim, err := New(GinkgoLogr)
			Expect(err).NotTo(HaveOccurred())
			sim.Context.SetConfig(cfg)
			errRender := errors.New("forced render error")
			sim.Context.Engine, sim.Context.Tokenizer = vllm.New(), simTestDouble{Tokenizer: tokenizer.NewSimpleTokenizer(), fn: func(int) error { return errRender }}
			Expect(sim.InitializeSim(context.Background())).To(And(MatchError(errRender), MatchError(ContainSubstring("dataset initialization error"))))
			Expect(sim.Context.kvcacheDone).To(BeClosed())
			assertReleased()
		},
		Entry("TCP", false), Entry("IPC", true),
	)
})
