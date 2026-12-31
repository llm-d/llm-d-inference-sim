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
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"testing"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("Generated blocks", func() {
	It("caches full blocks of fed-back output tokens, chained to the prompt", func() {
		helper, err := NewKVCacheHelper(context.Background(), &common.Configuration{
			IP: localhost, Model: common.TestModelName,
			KVCache: common.KVCacheConfig{KVCacheSize: 64, TokenBlockSize: 8, EventBatchSize: 1},
		}, logr.Discard(), nil, nil, nil)
		Expect(err).NotTo(HaveOccurred())
		cases := []struct {
			requestTokens, responseTokens []uint32
			model, salt                   string
			cached                        int
		}{
			{
				requestTokens:  []uint32{1, 2, 3, 4},
				responseTokens: []uint32{5, 6, 7, 8, 9},
				model:          "model-a",
				salt:           `"tenant-a"`,
				cached:         0,
			},
			{
				requestTokens:  []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9},
				responseTokens: []uint32{},
				model:          "model-a",
				salt:           `"tenant-a"`,
				cached:         8,
			},
			{
				requestTokens:  []uint32{1, 2, 3, 4, 5, 6, 7, 8},
				responseTokens: []uint32{9, 10, 11, 12, 13, 14, 15, 16, 17},
				model:          "model-a",
				salt:           `"tenant-b"`,
				cached:         0,
			},
			{
				requestTokens:  []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17},
				responseTokens: []uint32{},
				model:          "model-a",
				salt:           `"tenant-b"`,
				cached:         16,
			},
			{
				requestTokens:  []uint32{31, 32, 33, 34, 35, 36, 37, 38, 9, 10, 11, 12, 13, 14, 15, 16, 17},
				responseTokens: []uint32{},
				model:          "model-a",
				salt:           `"tenant-b"`,
				cached:         0,
			},
			{
				requestTokens:  []uint32{1, 2, 3, 4},
				responseTokens: []uint32{5, 6, 7, 8},
				model:          "model-a",
				salt:           `"tenant-c"`,
				cached:         0,
			},
			{
				requestTokens:  []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9},
				responseTokens: []uint32{},
				model:          "model-a",
				salt:           `"tenant-c"`,
				cached:         0,
			},
		}
		for i, tc := range cases {
			var req api.ChatCompletionsRequest
			Expect(json.Unmarshal([]byte(fmt.Sprintf(`{"model":%q,"cache_salt":%s}`, tc.model, tc.salt)), &req)).To(Succeed())
			req.SetDisplayedModel(tc.model)
			req.SetRequestID(strconv.Itoa(i))
			req.SetTokenizedPrompt(&api.Tokenized{Tokens: tc.requestTokens})
			stats, _, err := helper.OnRequestStart(&req, 0)

			Expect(err).NotTo(HaveOccurred())
			Expect(stats.CachedPromptTokens).To(Equal(tc.cached), "case %d", i)
			for emitted := range tc.responseTokens {
				Expect(helper.OnTokenGenerated(&req, tc.responseTokens[:emitted])).To(Succeed())
			}
			Expect(helper.OnRequestEnd(req.GetRequestID())).To(Succeed())
		}
	})
	It("does not store generated blocks after the cache is discarded and reactivated", func() {
		helper, err := NewKVCacheHelper(context.Background(), &common.Configuration{
			IP: localhost, Model: common.TestModelName,
			KVCache: common.KVCacheConfig{KVCacheSize: 64, TokenBlockSize: 4, EventBatchSize: 1},
		}, logr.Discard(), nil, nil, nil)
		Expect(err).NotTo(HaveOccurred())

		var req api.ChatCompletionsRequest
		req.SetDisplayedModel("model-a")
		req.SetRequestID("0")
		req.SetTokenizedPrompt(&api.Tokenized{Tokens: []uint32{1, 2}})
		_, _, err = helper.OnRequestStart(&req, 0)
		Expect(err).NotTo(HaveOccurred())
		numCached, _, _ := helper.blockCache.requestBlocks(req.GetRequestID())
		helper.Discard()
		helper.Activate()

		Expect(helper.blockCache.appendBlocks(&req, nil, numCached, []uint64{1}, [][]uint32{{1, 2, 3, 4}})).To(Succeed())
		_, _, exists := helper.blockCache.requestBlocks(req.GetRequestID())
		Expect(exists).To(BeFalse())
	})
	It("stores the blocks missed while the cache was full, as copies of their tokens", func() {
		const blockSize = 4
		helper, err := NewKVCacheHelper(context.Background(), &common.Configuration{
			IP: localhost, Model: common.TestModelName,
			KVCache: common.KVCacheConfig{KVCacheSize: 4, TokenBlockSize: blockSize, EventBatchSize: 1},
		}, logr.Discard(), nil, nil, nil)
		Expect(err).NotTo(HaveOccurred())
		start := func(id string, tokens []uint32) (*api.ChatCompletionsRequest, int) {
			var req api.ChatCompletionsRequest
			req.SetDisplayedModel("model-a")
			req.SetRequestID(id)
			req.SetTokenizedPrompt(&api.Tokenized{Tokens: tokens})
			stats, _, err := helper.OnRequestStart(&req, 0)
			Expect(err).NotTo(HaveOccurred())
			return &req, stats.CachedPromptTokens
		}

		tokens := []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
		prompt, output := slices.Clone(tokens[:6]), slices.Clone(tokens[6:])
		req, _ := start("generating", prompt)
		other, _ := start("other", []uint32{21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32})
		generate := func(n int) []blockKey {
			Expect(helper.OnTokenGenerated(req, output[:n])).To(Succeed())
			return helper.blockCache.requestToBlocks[req.GetRequestID()]
		}

		// The other request leaves no room for the two blocks completed by now.
		Expect(generate(6)).To(HaveLen(1))
		Expect(helper.OnRequestEnd(other.GetRequestID())).To(Succeed())
		// Stores both, the first of which begins with the end of the prompt.
		Expect(generate(7)).To(HaveLen(3))
		blocks := generate(10)
		Expect(blocks).To(HaveLen(4))

		// The prompt's own full block shares the prompt's memory, so leave that part as is.
		clear(prompt[blockSize:])
		clear(output)
		for i, key := range blocks {
			Expect(helper.blockCache.blockToTokens[key]).To(Equal(tokens[i*blockSize : (i+1)*blockSize]))
		}
		Expect(helper.OnRequestEnd(req.GetRequestID())).To(Succeed())
		_, cached := start("next", tokens)
		Expect(cached).To(Equal(len(tokens)))
	})
	It("allocates for the new blocks only, not for the prefix before them", func() {
		result := testing.Benchmark(BenchmarkGeneratedBlocks)
		// Allow bookkeeping overhead, but not a copy of the whole prefix for each block.
		Expect(result.AllocedBytesPerOp()).To(BeNumerically("<", 8*result.Bytes))
	})
})

// BenchmarkGeneratedBlocks measures a request whose output fills 64 new blocks
// after a cached prompt of 64 blocks. Each iteration evicts the blocks that the
// previous one generated.
func BenchmarkGeneratedBlocks(b *testing.B) {
	const blocks, blockSize = 64, 128
	helper, err := NewKVCacheHelper(context.Background(), &common.Configuration{
		IP: localhost, Model: common.TestModelName,
		KVCache: common.KVCacheConfig{KVCacheSize: 2 * blocks, TokenBlockSize: blockSize},
	}, logr.Discard(), nil, nil, nil)
	if err != nil {
		b.Fatal(err)
	}
	// Nothing consumes the events here, and writes to a full channel would be measured too.
	helper.blockCache.eventChan.Channel = nil
	prompt, output := make([]uint32, blocks*blockSize), make([]uint32, blocks*blockSize)
	var req api.ChatCompletionsRequest
	req.SetTokenizedPrompt(&api.Tokenized{Tokens: prompt})
	b.SetBytes(int64(4 * (len(prompt) + len(output))))
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		output[0] = uint32(i) // changes the hash of every generated block
		if _, _, err := helper.OnRequestStart(&req, 0); err != nil {
			b.Fatal(err)
		}
		for end := blockSize; end <= len(output); end += blockSize {
			if err := helper.OnTokenGenerated(&req, output[:end]); err != nil {
				b.Fatal(err)
			}
		}
		if err := helper.OnRequestEnd(req.GetRequestID()); err != nil {
			b.Fatal(err)
		}
	}
}
