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

package kvcache

import (
	"fmt"
	"math/rand"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// Compare against the existing scan implementation across interleaved release
// times, reused blocks, model-load changes between batches, and exhaustion.
var _ = Describe("batch eviction", func() {
	for _, modelCount := range []int{1, 7, 8, 64, 512} {
		for _, seed := range []int64{1, 2, 3, 4, 5} {
			It(fmt.Sprintf("matches the scan with %d models and seed %d", modelCount, seed), func() {
				rng := rand.New(rand.NewSource(seed))
				base, candidate := newUnusedBlocks(), newUnusedBlocks()
				now := time.Unix(0, 0)
				for round := 0; round < 6; round++ {
					for i := 0; i < modelCount*3; i++ {
						model := fmt.Sprintf("model-%d", rng.Intn(modelCount))
						keys := []blockKey{{hash: uint64(rng.Intn(32)), modelName: model}, {hash: uint64(32 + rng.Intn(32)), modelName: model}}
						now = now.Add(time.Duration(rng.Intn(2)) * time.Nanosecond)
						base.add(keys, now)
						candidate.add(keys, now)
						if rng.Intn(5) == 0 {
							base.remove(keys[0])
							candidate.remove(keys[0])
						}
					}
					loaded := make(map[string]struct{})
					for i := 0; i < modelCount; i++ {
						if round == 0 || (round > 1 && rng.Intn(2) == 0) {
							loaded[fmt.Sprintf("model-%d", i)] = struct{}{}
						}
					}
					count := modelCount*2 + 1
					if round == 5 {
						count = base.len() + 2
					}
					if round == 2 {
						count = 1
					}
					batch := candidate.buildEvictionBatch(loaded)
					for j := 0; j < count; j++ {
						want, wantOK := base.evict(loaded)
						got, gotOK := batch.evict()
						Expect(gotOK).To(Equal(wantOK), "round %d eviction %d", round, j)
						Expect(got).To(Equal(want), "round %d eviction %d", round, j)
						Expect(candidate.len()).To(Equal(base.len()), "round %d eviction %d", round, j)
					}
					expectConsistent(candidate)
					for key := range base.blocks {
						Expect(candidate.contains(key)).To(BeTrue(), "missing remaining key %v", key)
					}
				}
			})
		}
	}

	DescribeTable("selects the heap at both size cutoffs", func(models, count int, wantBatch bool) {
		u := newUnusedBlocks()
		for i := range models {
			u.add(keys(fmt.Sprintf("model-%d", i), 1, 2), time.Unix(0, 0))
		}
		batch := u.newEvictionBatch(nil, count)
		if wantBatch {
			Expect(batch).NotTo(BeNil())
		} else {
			Expect(batch).To(BeNil())
		}
	},
		Entry("below the model-list cutoff", 7, 8, false),
		Entry("below the eviction-count cutoff", 8, 7, false),
		Entry("at both cutoffs", 8, 8, true),
		Entry("above both cutoffs", 9, 9, true),
		Entry("one model and many evictions", 1, 512, false),
		Entry("many models and no evictions", 64, 0, false),
	)

	It("preserves prefix reuse, eviction events, and capacity rejection", func(ctx SpecContext) {
		const capacity = 30
		config := &common.Configuration{
			IP:      "127.0.0.1",
			KVCache: common.KVCacheConfig{KVCacheSize: capacity},
		}
		cache, err := newBlockCache(ctx, config, logr.Discard(), nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())
		tokensFor := func(hashes []uint64) [][]uint32 {
			tokens := make([][]uint32, len(hashes))
			for i, hash := range hashes {
				tokens[i] = []uint32{uint32(hash)}
			}
			return tokens
		}
		for i := range 10 {
			model := fmt.Sprintf("adapter-%d", i)
			cache.setModelLoaded(model)
			first := uint64(3*i + 1)
			hashes := []uint64{first, first + 1, first + 2}
			_, err := cache.startRequest(&testRequest{id: model, model: model}, hashes, tokensFor(hashes))
			Expect(err).NotTo(HaveOccurred())
			Expect(cache.finishRequest(model)).To(Succeed())
			Expect(cache.eventChan.Channel).To(Receive())
		}
		for _, model := range []string{"adapter-0", "adapter-7", "adapter-8", "adapter-9"} {
			cache.setModelUnloaded(model)
		}

		model, loraID := "adapter-0", 10
		request := &testRequest{id: "replacement", model: model, loraName: &model, loraID: &loraID}
		hashes := []uint64{1, 2, 3, 31, 32, 33, 34, 35, 36, 37, 38}
		hits, err := cache.startRequest(request, hashes, tokensFor(hashes))
		Expect(err).NotTo(HaveOccurred())
		Expect(hits).To(Equal(3))
		parent := uint64(3)
		want := make([]Event, 0, 9)
		for _, hash := range []uint64{24, 23, 22, 27, 26, 25, 30, 29} {
			want = append(want, Event{Action: ActionRemove, Hashes: []uint64{hash}, Tokens: []uint32{uint32(hash)}})
		}
		want = append(want, Event{
			Action: ActionStore, ParentHash: &parent, LoraName: &model, LoraID: &loraID,
			Hashes: hashes[3:], Tokens: []uint32{31, 32, 33, 34, 35, 36, 37, 38},
		})
		Expect(cache.eventChan.Channel).To(HaveLen(len(want)))
		for i, expected := range want {
			Expect(cache.eventChan.Channel).To(Receive(Equal(expected)), "KV event %d", i)
		}
		Expect(cache.cachedBlocks(model, hashes)).To(Equal(len(hashes)))
		Expect(cache.cachedBlocks("adapter-9", []uint64{28, 29, 30})).To(Equal(1))

		overflow := make([]uint64, 20)
		for i := range overflow {
			overflow[i] = uint64(100 + i)
		}
		rejected := &testRequest{id: "overflow", model: model}
		_, err = cache.startRequest(rejected, overflow, tokensFor(overflow))
		Expect(err).To(MatchError(capacityError))
		requests, total, unused := cache.getStats()
		Expect(requests).To(Equal(1))
		Expect(total).To(Equal(capacity))
		Expect(unused).To(Equal(capacity - len(hashes)))
		Expect(cache.eventChan.Channel).To(BeEmpty())
		Expect(cache.blockToTokens).To(HaveLen(capacity))
	})
})

func BenchmarkEvictionBatch(b *testing.B) {
	for _, models := range []int{1, 4, 7, 8, 9, 16, 64, 512} {
		for _, count := range []int{1, 4, 7, 8, 9, 16, 512} {
			for _, algorithm := range []string{"scan", "heap"} {
				b.Run(fmt.Sprintf("models_%d/evict_%d/%s", models, count, algorithm), func(b *testing.B) {
					b.ReportAllocs()
					for i := 0; i < b.N; i++ {
						b.StopTimer()
						u := newUnusedBlocks()
						loaded := make(map[string]struct{}, models)
						for m := 0; m < models; m++ {
							model := fmt.Sprintf("model-%d", m)
							size := 8192 / models
							if m < 8192%models {
								size++
							}
							keys := make([]blockKey, size)
							for k := range keys {
								keys[k] = blockKey{hash: uint64(k + 1), modelName: model}
							}
							u.add(keys, time.Unix(0, int64(m)))
							if m%2 == 0 {
								loaded[model] = struct{}{}
							}
						}
						b.StartTimer()
						// Force each algorithm independently so the crossover is
						// measurable even below the production cutoffs.
						if algorithm == "heap" {
							batch := u.buildEvictionBatch(loaded)
							for j := 0; j < count; j++ {
								if _, ok := batch.evict(); !ok {
									b.Fatal("empty")
								}
							}
						} else {
							for j := 0; j < count; j++ {
								if _, ok := u.evict(loaded); !ok {
									b.Fatal("empty")
								}
							}
						}
					}
				})
			}
		}
	}
}
