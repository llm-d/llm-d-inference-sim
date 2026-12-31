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
	"context"

	"github.com/go-logr/logr"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
)

var _ = Describe("CPU tier", func() {
	blocks := func(hashes ...uint64) []blockKey { return promptKeys(common.TestModelName, hashes) }

	It("evicts the least recently used blocks, the end of a prompt first", func() {
		tier := newCPUTier(4)
		stored, evicted := tier.store(blocks(1, 2, 3))
		Expect(stored).To(Equal(blocks(1, 2, 3)))
		Expect(evicted).To(BeEmpty())

		// Blocks 1 and 2 are used again, which leaves block 3 as the oldest one.
		stored, evicted = tier.store(blocks(1, 2, 4, 5))
		Expect(stored).To(Equal(blocks(4, 5)))
		Expect(evicted).To(Equal(blocks(3)))

		_, evicted = tier.store(blocks(6))
		Expect(evicted).To(Equal(blocks(5)))
		Expect(tier.hits(blocks(1, 2, 4, 5))).To(Equal(3))
		Expect(tier.hits(blocks(5, 1, 2))).To(BeZero())
	})

	DescribeTable("stores the first blocks of a prompt that does not fit",
		func(size int, expected []blockKey) {
			tier := newCPUTier(size)
			stored, evicted := tier.store(blocks(1, 2, 3))
			Expect(stored).To(Equal(expected))
			Expect(evicted).To(BeEmpty())
			Expect(tier.hits(blocks(1, 2, 3))).To(Equal(size))
		},
		Entry("two of three blocks", 2, blocks(1, 2)),
		Entry("no tier", 0, nil),
	)

	Context("behind the GPU cache", func() {
		const blockSize, gpuBlocks = 16, 4

		newHelper := func(cpuBlocks int) *KVCacheHelper {
			helper, err := NewKVCacheHelper(context.Background(), &common.Configuration{
				IP: localhost, Model: common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: gpuBlocks, KVCacheCPUSize: cpuBlocks,
					TokenBlockSize: blockSize, EventBatchSize: 1},
			}, logr.Discard(), nil, nil, nil)
			Expect(err).NotTo(HaveOccurred())
			return helper
		}

		// prompt returns n tokens. Prompts with different first tokens share no block.
		prompt := func(first uint32, n int) []uint32 {
			tokens := make([]uint32, n)
			for i := range tokens {
				tokens[i] = first + uint32(i)
			}
			return tokens
		}

		run := func(helper *KVCacheHelper, tokens []uint32, minHitRate float64, remotePrefill bool) (metrics.PrefixCacheQueried, bool) {
			req := &api.ChatCompletionsRequest{}
			req.SetDisplayedModel(common.TestModelName)
			req.SetRequestID("req")
			req.SetTokenizedPrompt(&api.Tokenized{Tokens: tokens})
			req.KVParams = &api.KVTransferParams{DoRemotePrefill: remotePrefill}
			stats, started, err := helper.OnRequestStart(req, minHitRate)
			Expect(err).NotTo(HaveOccurred())
			Expect(req.GetNumberOfCachedPromptTokens()).To(Equal(stats.CachedPromptTokens))
			Expect(req.GetNumberOfCPUCachedPromptTokens()).To(Equal(stats.CPUCachedTokens))
			if started {
				Expect(helper.OnRequestEnd("req")).To(Succeed())
			}
			return stats, started
		}

		events := func(helper *KVCacheHelper) []Event {
			var events []Event
			for {
				select {
				case event := <-helper.blockCache.eventChan.Channel:
					events = append(events, event)
				default:
					return events
				}
			}
		}

		// The first prompt fills the GPU cache, and the second one evicts as many
		// blocks as it has itself.
		DescribeTable("finds the blocks that the GPU cache evicted",
			func(secondPromptBlocks int, remotePrefill bool, expected metrics.PrefixCacheQueried) {
				helper := newHelper(64)
				first := prompt(1, gpuBlocks*blockSize+1)
				stats, _ := run(helper, first, 0, false)
				Expect(stats).To(Equal(metrics.PrefixCacheQueried{QueriedTokens: 65, CPUQueriedTokens: 65}))
				run(helper, prompt(1000, secondPromptBlocks*blockSize), 0, false)

				stats, _ = run(helper, first, 0, remotePrefill)
				Expect(stats).To(Equal(expected))
			},
			Entry("all blocks in the CPU tier", 4, false,
				metrics.PrefixCacheQueried{QueriedTokens: 65, CachedPromptTokens: 64, CPUQueriedTokens: 65, CPUCachedTokens: 64}),
			Entry("the end of the prompt in the CPU tier", 1, false,
				metrics.PrefixCacheQueried{QueriedTokens: 65, CachedPromptTokens: 64, CPUQueriedTokens: 17, CPUCachedTokens: 16}),
			Entry("a remote prefill sends what the GPU cache lacks", 1, true,
				metrics.PrefixCacheQueried{QueriedTokens: 65, CachedPromptTokens: 48}),
		)

		It("recomputes the last block of a prompt of full blocks", func() {
			helper := newHelper(64)
			first := prompt(1, 2*blockSize)
			run(helper, first, 0, false)
			run(helper, prompt(1000, gpuBlocks*blockSize), 0, false)
			stats, _ := run(helper, first, 0, false)
			Expect(stats).To(Equal(
				metrics.PrefixCacheQueried{QueriedTokens: 32, CachedPromptTokens: 16, CPUQueriedTokens: 32, CPUCachedTokens: 16}))
		})

		It("counts the blocks of the CPU tier toward the cache hit threshold", func() {
			helper := newHelper(64)
			first := prompt(1, 2*blockSize+1)
			run(helper, first, 0, false)
			run(helper, prompt(1000, gpuBlocks*blockSize), 0, false)

			stats, started := run(helper, first, 0.99, false)
			Expect(started).To(BeFalse())
			Expect(stats).To(Equal(
				metrics.PrefixCacheQueried{QueriedTokens: 33, CachedPromptTokens: 32, CPUQueriedTokens: 33, CPUCachedTokens: 32}))
			_, started = run(helper, first, 0.9, false)
			Expect(started).To(BeTrue())
		})

		It("reports the blocks of the CPU tier after those of the GPU cache", func() {
			helper := newHelper(3)
			run(helper, prompt(1, 2*blockSize), 0, false)
			first := events(helper)
			Expect(first).To(HaveLen(3))
			Expect(first[0]).To(And(HaveField("Action", ActionStore), HaveField("Medium", BeEmpty()), HaveField("Tokens", HaveLen(32))))
			for i, hash := range first[0].Hashes {
				Expect(first[i+1]).To(Equal(Event{Action: ActionStore, Hashes: []uint64{hash}, Tokens: []uint32{}, Medium: MediumCPU}))
			}

			// The GPU cache has room for the second prompt, the CPU tier has not.
			run(helper, prompt(1000, 2*blockSize), 0, false)
			second := events(helper)
			Expect(second).To(HaveLen(4))
			Expect(second[0].Medium).To(BeEmpty())
			Expect(second[1]).To(Equal(Event{Action: ActionRemove, Hashes: first[2].Hashes, Medium: MediumCPU}))
			Expect(second[2].Hashes).To(Equal(second[0].Hashes[:1]))
			Expect(second[3].Hashes).To(Equal(second[0].Hashes[1:]))
		})

		It("copies blocks of output tokens with the next prompt that has them", func() {
			helper := newHelper(64)
			tokens := prompt(1, 2*blockSize)
			req := &api.ChatCompletionsRequest{}
			req.SetDisplayedModel(common.TestModelName)
			req.SetRequestID("first")
			req.SetTokenizedPrompt(&api.Tokenized{Tokens: tokens[:blockSize]})
			_, _, err := helper.OnRequestStart(req, 0)
			Expect(err).NotTo(HaveOccurred())
			Expect(helper.OnTokenGenerated(req, tokens[blockSize:])).To(Succeed())
			Expect(helper.OnRequestEnd("first")).To(Succeed())
			// the first block in both tiers, then the block of output tokens in the GPU cache
			Expect(events(helper)).To(HaveExactElements(HaveField("Medium", ""), HaveField("Medium", MediumCPU), HaveField("Medium", "")))

			run(helper, tokens, 0, false)
			Expect(events(helper)).To(HaveExactElements(HaveField("Medium", MediumCPU)))
		})

		It("is empty after a discard", func() {
			helper := newHelper(64)
			run(helper, prompt(1, gpuBlocks*blockSize), 0, false)
			helper.Discard()
			helper.Activate()
			stats, _ := run(helper, prompt(1, gpuBlocks*blockSize), 0, false)
			Expect(stats.CachedPromptTokens).To(BeZero())
		})
	})
})
