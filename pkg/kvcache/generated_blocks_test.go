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
	"strconv"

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
})
