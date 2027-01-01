/*
Copyright 2025 The llm-d-inference-sim Authors.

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
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/eventtest"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

const (
	req1ID    = "req1"
	req2ID    = "req2"
	req3ID    = "req3"
	localhost = "127.0.0.1"
)

type ActionType int

const (
	actionStartRequest ActionType = iota
	actionFinishRequest
)

type testRequest struct {
	id          string
	model       string
	loraName    *string
	loraID      *int
	cacheSalt   *string
	mmFeatures  *api.RenderMMFeatures
	blockHashes []uint64
	tokens      [][]uint32
}

// ensure testRequest implements the Request interface
var _ Request = (*testRequest)(nil)

func (t *testRequest) GetRequestID() string {
	return t.id
}

func (t *testRequest) GetDisplayedModel() string {
	if t.model != "" {
		return t.model
	}
	return common.TestModelName
}

func (t *testRequest) GetLoraName() *string {
	return t.loraName
}

func (t *testRequest) GetLoraID() *int {
	return t.loraID
}

func (t *testRequest) GetCacheSalt() *string {
	return t.cacheSalt
}

func (t *testRequest) MMFeatures() *api.RenderMMFeatures {
	return t.mmFeatures
}

type expectedBlockInfo struct {
	exists   bool
	refCount int
}

type testAction struct {
	action                 ActionType
	request                testRequest
	isError                bool
	errMsg                 string
	expectedActiveRequests int
	expectedTotalBlocks    int
	expectedUnusedBlocks   int
	expectedBlocksInfo     map[uint64]expectedBlockInfo
}

func newStartAction(request testRequest) testAction {
	return testAction{
		action:                 actionStartRequest,
		request:                request,
		isError:                false,
		expectedActiveRequests: -1,
		expectedTotalBlocks:    -1,
		expectedUnusedBlocks:   -1,
	}
}
func newInvalidTestAction(action ActionType, request testRequest, errMsg string) testAction {
	return testAction{
		action:                 action,
		request:                request,
		isError:                true,
		errMsg:                 errMsg,
		expectedActiveRequests: -1,
		expectedTotalBlocks:    -1,
		expectedUnusedBlocks:   -1,
	}
}
func newTestActionWithExpectedValues(action ActionType, request testRequest, expectedActiveRequests int,
	expectedTotalBlocks int, expectedUnusedBlocks int, expectedBlocksInfo map[uint64]expectedBlockInfo) testAction {
	return testAction{
		action:                 action,
		request:                request,
		isError:                false,
		expectedActiveRequests: expectedActiveRequests,
		expectedTotalBlocks:    expectedTotalBlocks,
		expectedUnusedBlocks:   expectedUnusedBlocks,
		expectedBlocksInfo:     expectedBlocksInfo,
	}
}

type testCase struct {
	name                  string
	cacheSize             int
	actions               []testAction
	expectedRemovedBlocks int
	expectedStoredBlocks  int
}

type threadTestCase struct {
	name              string
	cacheSize         int
	numGoroutines     int
	numOperations     int
	minBlockLen       int
	maxBlockLen       int
	maxHashValue      uint64
	shouldUseAllCache bool
}

var _ = Describe("CreateKVEventsTopic", func() {
	It("embeds the ip, serving port and model in the topic", func() {
		Expect(CreateKVEventsTopic("10.0.0.1", common.DefaultPort, "Qwen/Qwen2.5-1.5B-Instruct")).
			To(Equal(fmt.Sprintf("kv@10.0.0.1:%d@Qwen/Qwen2.5-1.5B-Instruct", common.DefaultPort)))
	})

	It("uses a distinct topic per data-parallel rank serving port", func() {
		model := "Qwen/Qwen2.5-1.5B-Instruct"
		topic0 := CreateKVEventsTopic("10.0.0.1", common.DefaultPort, model)
		topic1 := CreateKVEventsTopic("10.0.0.1", common.DefaultPort+1, model)
		topic2 := CreateKVEventsTopic("10.0.0.1", common.DefaultPort+2, model)
		Expect(topic0).NotTo(Equal(topic1))
		Expect(topic0).NotTo(Equal(topic2))
		Expect(topic1).NotTo(Equal(topic2))
	})
})

var _ = Describe("configured ZMQ topic", func() {
	newCacheWithTopic := func(configured string, replayEndpoint string) *blockCache {
		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:            4,
				EventBatchSize:         1,
				ZMQTopic:               configured,
				KVEventsReplayEndpoint: replayEndpoint,
			},
		}
		bc, err := newBlockCache(context.Background(), config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())
		return bc
	}

	It("falls back to the generated topic when unset", func() {
		bc := newCacheWithTopic("", "")
		Expect(bc.eventSender.topic).To(Equal("kv@127.0.0.1:1234@model"))
	})

	It("replaces the generated topic verbatim when set", func() {
		bc := newCacheWithTopic("kv-events", "")
		Expect(bc.eventSender.topic).To(Equal("kv-events"))
	})

	It("gives the replayer the same topic as the live stream", func() {
		bc := newCacheWithTopic("kv-events", "tcp://127.0.0.1:5999")
		Expect(bc.eventSender.replayer).NotTo(BeNil())
		Expect(bc.eventSender.replayer.topic).To(Equal(bc.eventSender.topic))
	})
})

var _ = Describe("reported prefix cache hits", func() {
	const defaultBlockSize = 16

	newHelper := func(blockSize int, bus *metrics.MetricsBus) *KVCacheHelper {
		helper, err := NewKVCacheHelper(context.Background(), &common.Configuration{
			IP: localhost, Model: common.TestModelName,
			KVCache: common.KVCacheConfig{KVCacheSize: 64, TokenBlockSize: blockSize, EventBatchSize: 1},
		}, logr.Discard(), nil, bus, nil)
		Expect(err).NotTo(HaveOccurred())
		return helper
	}

	promptTokens := func(n int) []uint32 {
		tokens := make([]uint32, n)
		for i := range tokens {
			tokens[i] = uint32(i + 1)
		}
		return tokens
	}

	newRequest := func(id string, tokens []uint32) *api.ChatCompletionsRequest {
		req := &api.ChatCompletionsRequest{}
		req.SetDisplayedModel(common.TestModelName)
		req.SetRequestID(id)
		req.SetTokenizedPrompt(&api.Tokenized{Tokens: tokens})
		return req
	}

	start := func(helper *KVCacheHelper, id string, tokens []uint32, minHitRate float64) (int, bool) {
		req := newRequest(id, tokens)
		stats, started, err := helper.OnRequestStart(req, minHitRate)
		Expect(err).NotTo(HaveOccurred())
		Expect(req.GetNumberOfCachedPromptTokens()).To(Equal(stats.CachedPromptTokens))
		if started {
			Expect(helper.OnRequestEnd(id)).To(Succeed())
		}
		return stats.CachedPromptTokens, started
	}

	DescribeTable("caps a full hit at one block below the prompt length",
		func(blockSize, nTokens, expected int) {
			helper := newHelper(blockSize, nil)
			tokens := promptTokens(nTokens)
			cached, started := start(helper, "first", tokens, 0)
			Expect(started).To(BeTrue())
			Expect(cached).To(BeZero())
			cached, started = start(helper, "second", tokens, 0)
			Expect(started).To(BeTrue())
			Expect(cached).To(Equal(expected))
		},
		Entry("32-token prompt, both blocks resident", defaultBlockSize, 32, 16),
		Entry("40-token prompt, trailing partial block", defaultBlockSize, 40, 32),
		Entry("33-token prompt, last token in a partial block", defaultBlockSize, 33, 32),
		Entry("16-token prompt, single resident block", defaultBlockSize, 16, 0),
		Entry("1-token prompt at block size 1, single resident block", 1, 1, 0),
		Entry("2-token prompt at block size 1, both blocks resident", 1, 2, 1),
		Entry("empty prompt at block size 1", 1, 0, 0),
		Entry("empty prompt at block size 2", 2, 0, 0),
		Entry("empty prompt at block size 16", defaultBlockSize, 0, 0),
	)

	DescribeTable("applies the cache-hit threshold to the capped hit",
		func(minHitRate float64, expectStarted bool) {
			helper := newHelper(defaultBlockSize, nil)
			tokens := promptTokens(32)
			_, started := start(helper, "first", tokens, 0)
			Expect(started).To(BeTrue())
			// both blocks are resident, but only 16 of 32 tokens count as cached
			cached, started := start(helper, "second", tokens, minHitRate)
			Expect(started).To(Equal(expectStarted))
			Expect(cached).To(Equal(defaultBlockSize))
		},
		Entry("rejects when only the uncapped hit meets the threshold", 0.75, false),
		Entry("accepts when the capped hit meets the threshold", 0.5, true),
	)

	DescribeTable("handles empty prompts without negative cached tokens",
		func(blockSize int, minHitRate float64, expectStarted bool) {
			bus := &metrics.MetricsBus{
				PrefixCacheQuery: common.NewChannel[metrics.PrefixCacheQueried]("test", 4, nil),
			}
			helper := newHelper(blockSize, bus)
			req := newRequest("empty", promptTokens(0))

			stats, started, err := helper.OnRequestStart(req, minHitRate)
			Expect(err).NotTo(HaveOccurred())
			Expect(started).To(Equal(expectStarted))
			Expect(stats).To(Equal(metrics.PrefixCacheQueried{}))
			Expect(req.GetNumberOfCachedPromptTokens()).To(BeZero())
			Expect(bus.PrefixCacheQuery.Channel).To(Receive(Equal(metrics.PrefixCacheQueried{})))
			Expect(bus.PrefixCacheQuery.Channel).NotTo(Receive())

			if !expectStarted {
				activeReqs, totalBlocks, unusedBlocks := helper.blockCache.getStats()
				Expect(activeReqs).To(BeZero())
				Expect(totalBlocks).To(BeZero())
				Expect(unusedBlocks).To(BeZero())
				_, _, exists := helper.blockCache.requestBlocks(req.GetRequestID())
				Expect(exists).To(BeFalse())
				return
			}

			activeReqs, totalBlocks, unusedBlocks := helper.blockCache.getStats()
			Expect(activeReqs).To(Equal(1))
			Expect(totalBlocks).To(BeZero())
			Expect(unusedBlocks).To(BeZero())
			numBlocks, _, exists := helper.blockCache.requestBlocks(req.GetRequestID())
			Expect(exists).To(BeTrue())
			Expect(numBlocks).To(BeZero())

			Expect(helper.OnTokenGenerated(req, promptTokens(blockSize))).To(Succeed())
			numBlocks, lastHash, exists := helper.blockCache.requestBlocks(req.GetRequestID())
			Expect(exists).To(BeTrue())
			Expect(numBlocks).To(Equal(1))
			activeReqs, totalBlocks, unusedBlocks = helper.blockCache.getStats()
			Expect(activeReqs).To(Equal(1))
			Expect(totalBlocks).To(Equal(1))
			Expect(unusedBlocks).To(BeZero())
			refCount, inCache := helper.blockCache.getBlockInfo(blockKey{hash: lastHash, modelName: common.TestModelName})
			Expect(inCache).To(BeTrue())
			Expect(refCount).To(Equal(1))

			Expect(helper.OnRequestEnd(req.GetRequestID())).To(Succeed())
			_, _, exists = helper.blockCache.requestBlocks(req.GetRequestID())
			Expect(exists).To(BeFalse())
			activeReqs, totalBlocks, unusedBlocks = helper.blockCache.getStats()
			Expect(activeReqs).To(BeZero())
			Expect(totalBlocks).To(Equal(1))
			Expect(unusedBlocks).To(Equal(1))
			refCount, inCache = helper.blockCache.getBlockInfo(blockKey{hash: lastHash, modelName: common.TestModelName})
			Expect(inCache).To(BeTrue())
			Expect(refCount).To(BeZero())
		},
		Entry("admits empty prompt at block size 1 with minHitRate 0", 1, 0.0, true),
		Entry("rejects empty prompt at block size 1 with minHitRate 0.25", 1, 0.25, false),
		Entry("admits empty prompt at block size 2 with minHitRate 0", 2, 0.0, true),
		Entry("admits empty prompt at block size 16 with minHitRate 0", defaultBlockSize, 0.0, true),
	)
})

var _ = Describe("KV cache", Ordered, func() {
	random := common.NewRandom(time.Now().UnixNano(), 8080)

	req1 := testRequest{id: req1ID, blockHashes: []uint64{1, 2}, tokens: [][]uint32{{1}, {2}}}
	req2 := testRequest{id: req2ID, blockHashes: []uint64{3, 4}, tokens: [][]uint32{{3}, {4}}}
	req2_1 := testRequest{id: req2ID, blockHashes: []uint64{1, 3}, tokens: [][]uint32{{1}, {3}}}
	req3 := testRequest{id: req3ID, blockHashes: []uint64{5, 6}, tokens: [][]uint32{{5}, {6}}}

	generalTestEntries := make([]any, 0, 5)
	for _, tc := range []testCase{
		{
			name:      "single request",
			cacheSize: 3,
			actions: []testAction{
				newTestActionWithExpectedValues(actionStartRequest, req1, 1, 2, 0, nil),
				newTestActionWithExpectedValues(actionFinishRequest, req1, 0, 2, 2, nil),
			},
			expectedRemovedBlocks: 0,
			expectedStoredBlocks:  2,
		},
		{
			name:      "two requests",
			cacheSize: 5,
			actions: []testAction{
				newStartAction(req1),
				newTestActionWithExpectedValues(actionStartRequest, req2, 2, 4, 0, nil),
				newTestActionWithExpectedValues(actionFinishRequest, req1, 1, 4, 2, nil),
				newTestActionWithExpectedValues(actionFinishRequest, req2, 0, 4, 4, nil),
			},
			expectedRemovedBlocks: 0,
			expectedStoredBlocks:  4,
		},
		{
			name:      "reusing blocks",
			cacheSize: 5,
			actions: []testAction{
				newStartAction(req1),
				// Check block '1' reference count (should be 2)
				newTestActionWithExpectedValues(actionStartRequest, req2_1, 2, 3, 0, map[uint64]expectedBlockInfo{1: {true, 2}}),
				// Check block '1' reference count (should be 1)
				newTestActionWithExpectedValues(actionFinishRequest, req1, 1, 3, 1, map[uint64]expectedBlockInfo{1: {true, 1}}),
			},
			expectedRemovedBlocks: 0,
			expectedStoredBlocks:  3,
		},
		{
			name:      "block eviction",
			cacheSize: 4,
			actions: []testAction{
				newStartAction(req1),
				newStartAction(req2),
				newTestActionWithExpectedValues(actionFinishRequest, req2, -1, -1, -1, map[uint64]expectedBlockInfo{3: {true, 0}}),
				newTestActionWithExpectedValues(actionStartRequest, req3, -1, -1, -1, map[uint64]expectedBlockInfo{
					5: {true, 1},
					3: {false, 0},
				}),
			},
			expectedRemovedBlocks: 2,
			expectedStoredBlocks:  6,
		},
		{
			name:      "cache full, no eviction",
			cacheSize: 4,
			actions: []testAction{
				newStartAction(req1),
				newStartAction(req2),
				newInvalidTestAction(actionStartRequest, req3, capacityError),
			},
			expectedRemovedBlocks: 0,
			expectedStoredBlocks:  4,
		},
	} {
		generalTestEntries = append(generalTestEntries, Entry(tc.name, tc))
	}

	generalTestFunc := func(test testCase) {
		time.Sleep(300 * time.Millisecond)

		ctx, cancel := context.WithCancel(context.Background())

		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:    test.cacheSize,
				EventBatchSize: 1,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		wg := sync.WaitGroup{}
		wg.Add(1)

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		go func() {
			blockCache.start(ctx)
			wg.Done()
		}()

		defer func() {
			cancel()
			wg.Wait() // wait for goroutine to exit
		}()

		var senders eventtest.Senders
		senders.Go(sub, func() {
			// Make sure that the subscriber listens before the events are published
			time.Sleep(time.Second)

			for _, action := range test.actions {
				var err error
				switch action.action {
				case actionStartRequest:
					_, err = blockCache.startRequest(&action.request, action.request.blockHashes, action.request.tokens)
				case actionFinishRequest:
					err = blockCache.finishRequest(action.request.id)
				}

				if action.isError {
					Expect(err).To(HaveOccurred())
					if len(action.errMsg) > 0 {
						Expect(err.Error()).To(Equal(action.errMsg))
					}
					continue
				}

				// ensure that error has not occurred
				Expect(err).NotTo(HaveOccurred())

				// check cache info if required
				if action.expectedActiveRequests >= 0 || action.expectedTotalBlocks >= 0 || action.expectedUnusedBlocks >= 0 {
					activeRequests, totalBlocks, unusedBlocks := blockCache.getStats()
					if action.expectedActiveRequests >= 0 {
						Expect(activeRequests).To(Equal(action.expectedActiveRequests))
					}
					if action.expectedTotalBlocks >= 0 {
						Expect(totalBlocks).To(Equal(action.expectedTotalBlocks))
					}
					if action.expectedUnusedBlocks >= 0 {
						Expect(unusedBlocks).To(Equal(action.expectedUnusedBlocks))
					}
				}

				// check specific blocks info if required
				if len(action.expectedBlocksInfo) > 0 {
					for block, expectedInfo := range action.expectedBlocksInfo {
						refCount, exists := blockCache.getBlockInfo(blockKey{hash: block, modelName: action.request.GetDisplayedModel()})
						if expectedInfo.exists {
							Expect(exists).To(BeTrue())
						} else {
							Expect(exists).To(BeFalse())
						}
						if expectedInfo.refCount >= 0 {
							Expect(refCount).To(Equal(expectedInfo.refCount))
						}
					}
				}
			}
		})

		storedCount := 0
		removedCount := 0
		expectedTotal := test.expectedRemovedBlocks + test.expectedStoredBlocks

		for i, seq := 0, uint64(0); i < expectedTotal; i, seq = storedCount+removedCount, seq+1 {
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			stored, removed := countStubEventBlocks(msg.Frames, topic, seq)
			storedCount += stored
			removedCount += removed
		}
		Expect(removedCount).To(Equal(test.expectedRemovedBlocks))
		Expect(storedCount).To(Equal(test.expectedStoredBlocks))
		senders.Wait()
	}
	DescribeTable("general tests", append([]any{generalTestFunc}, generalTestEntries...)...)

	It("events / should send events correctly", func() {
		ctx, cancel := context.WithCancel(context.Background())

		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize: 4,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		wg := sync.WaitGroup{}
		wg.Add(1)

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		go func() {
			blockCache.start(ctx)
			wg.Done()
		}()

		defer func() {
			cancel()
			wg.Wait() // wait for goroutine to exit
		}()

		expectedRemovedBlocks := []uint64{2, 4}
		expectedStoredBlocks := []uint64{1, 2, 3, 4, 5, 6}

		var senders eventtest.Senders
		senders.Go(sub, func() {
			// Make sure that the subscriber listens before the events are published
			time.Sleep(time.Second)

			req1 := testRequest{id: "req1", blockHashes: []uint64{1, 2}, tokens: [][]uint32{{1}, {2}}}
			req2 := testRequest{id: "req2", blockHashes: []uint64{3, 4}, tokens: [][]uint32{{1}, {2}}}
			req3 := testRequest{id: "req3", blockHashes: []uint64{1, 3}, tokens: [][]uint32{{1}, {2}}}
			req4 := testRequest{id: "req4", blockHashes: []uint64{5, 6}, tokens: [][]uint32{{1}, {2}}}

			// blocks 1 and 2 stored
			alreadyInCache, err := blockCache.startRequest(&req1, req1.blockHashes, req1.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(alreadyInCache).To(Equal(0))
			// blocks 3 and 4 stored
			alreadyInCache, err = blockCache.startRequest(&req2, req2.blockHashes, req2.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(alreadyInCache).To(Equal(0))
			// no new blocks stored, reuse of 1 and 3
			alreadyInCache, err = blockCache.startRequest(&req3, req3.blockHashes, req3.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(alreadyInCache).To(Equal(2))
			// no space left - should fail
			alreadyInCache, err = blockCache.startRequest(&req4, req4.blockHashes, req4.tokens)
			Expect(err).To(HaveOccurred())
			Expect(alreadyInCache).To(Equal(0))

			err = blockCache.finishRequest(req1.id)
			Expect(err).NotTo(HaveOccurred())
			err = blockCache.finishRequest(req2.id)
			Expect(err).NotTo(HaveOccurred())
			// now 2 and 4 are not in use

			// blocks 2 and 4 should be removed, and 5 and 6 stored
			alreadyInCache, err = blockCache.startRequest(&req4, req4.blockHashes, req4.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(alreadyInCache).To(Equal(0))
		})

		removedBlocks := make([]uint64, 0)
		storedBlocks := make([]uint64, 0)
		count := uint64(0)
		for {
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			for _, e := range decodeStubEvents(msg.Frames, topic, count) {
				switch e.Action {
				case ActionStore:
					storedBlocks = append(storedBlocks, e.Hashes...)
				case ActionRemove:
					removedBlocks = append(removedBlocks, e.Hashes...)
				case ActionAllBlocksCleared:
				}
			}
			count++

			if len(removedBlocks) == len(expectedRemovedBlocks) && len(storedBlocks) == len(expectedStoredBlocks) {
				break
			}
		}
		Expect(removedBlocks).To(Equal(expectedRemovedBlocks))
		Expect(storedBlocks).To(Equal(expectedStoredBlocks))
		senders.Wait()
	})

	It("events / should set the parent hash correctly", func() {
		ctx, cancel := context.WithCancel(context.Background())

		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:    10,
				EventBatchSize: 1,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		wg := sync.WaitGroup{}
		wg.Add(1)

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		go func() {
			blockCache.start(ctx)
			wg.Done()
		}()

		defer func() {
			cancel()
			wg.Wait()
		}()

		var senders eventtest.Senders
		senders.Go(sub, func() {
			time.Sleep(time.Second)

			// req1: blocks 1,2,3 all new, no cached prefix -> parent should be EmptyBlockHash
			req1 := testRequest{id: "req1", blockHashes: []uint64{1, 2, 3}, tokens: [][]uint32{{1}, {2}, {3}}}
			_, err := blockCache.startRequest(&req1, req1.blockHashes, req1.tokens)
			Expect(err).NotTo(HaveOccurred())
			err = blockCache.finishRequest(req1.id)
			Expect(err).NotTo(HaveOccurred())

			// req2: blocks 1,2,3,4 — first 3 are already cached (prefix hit), only block 4 is new
			// -> parent of block 4 is block 3 (blockHashes[2])
			req2 := testRequest{id: "req2", blockHashes: []uint64{1, 2, 3, 4}, tokens: [][]uint32{{1}, {2}, {3}, {4}}}
			_, err = blockCache.startRequest(&req2, req2.blockHashes, req2.tokens)
			Expect(err).NotTo(HaveOccurred())
		})

		// collect req1 store event (3 new blocks, no parent)
		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		events := decodeStubEvents(msg.Frames, topic, 0)
		Expect(events).To(HaveLen(1))
		Expect(events[0].Hashes).To(Equal([]uint64{1, 2, 3}))
		Expect(events[0].ParentHash).To(BeNil())

		// collect req2 store event (only block 4 is new, parent is block 3)
		msg, err = sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		events = decodeStubEvents(msg.Frames, topic, 1)
		Expect(events).To(HaveLen(1))
		Expect(events[0].Hashes).To(Equal([]uint64{4}))
		Expect(events[0].ParentHash).To(HaveValue(Equal(uint64(3)))) // hash of last cached block
		senders.Wait()
	})

	DescribeTable("thread safety",
		func(testCase threadTestCase) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   "model",
				KVCache: common.KVCacheConfig{KVCacheSize: testCase.cacheSize},
			}
			blockCache, err := newBlockCache(ctx, &config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())
			var wg sync.WaitGroup

			// Start multiple goroutines performing concurrent operations
			for i := range testCase.numGoroutines {
				wg.Add(1)
				go func(id int) {
					defer wg.Done()
					defer GinkgoRecover()

					for j := range testCase.numOperations {
						reqID := fmt.Sprintf("req_%d_%d", id, j)
						hashes, tokens := createRandomArray(testCase.minBlockLen, testCase.maxBlockLen,
							testCase.maxHashValue, random)

						req := testRequest{
							id:          reqID,
							blockHashes: hashes,
							tokens:      tokens,
						}
						_, err := blockCache.startRequest(&req, hashes, tokens)
						if err != nil {
							// some operations may fail due to cache being full, which is expected
							Expect(err.Error()).To(Equal(capacityError))
							continue
						}

						time.Sleep(time.Duration(random.RandomInt(1, 100)) * time.Microsecond)

						err = blockCache.finishRequest(reqID)
						Expect(err).NotTo(HaveOccurred())
					}
				}(i)
			}

			wg.Wait()

			activeReqs, totalBlocks, unusedBlocks := blockCache.getStats()
			fmt.Printf("Thread safety test completed. Final stats: Active requests: %d, Total blocks: %d, Unused blocks: %d\n",
				activeReqs, totalBlocks, unusedBlocks)
			if testCase.shouldUseAllCache {
				Expect(totalBlocks).To(Equal(testCase.cacheSize))
			}
			Expect(totalBlocks).To(Equal(unusedBlocks))
		},
		Entry("run add/remove requests in parallel, use partial cache", threadTestCase{
			name:              "run add/remove requests in parallel, use partial cache",
			cacheSize:         1000,
			numGoroutines:     50,
			numOperations:     100,
			minBlockLen:       2,
			maxBlockLen:       10,
			maxHashValue:      100,
			shouldUseAllCache: false,
		}),
		Entry("run add/remove requests in parallel, use all cache", threadTestCase{
			name:              "run add/remove requests in parallel, use all cache",
			cacheSize:         100,
			numGoroutines:     50,
			numOperations:     10,
			minBlockLen:       2,
			maxBlockLen:       10,
			maxHashValue:      100,
			shouldUseAllCache: true,
		}),
	)

	Context("model-aware blocks", func() {
		const loraModel = "loraX"

		It("same hash different model should be stored as separate blocks", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 10},
			}

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			reqA := testRequest{id: "reqA", model: common.TestModelName, blockHashes: []uint64{1, 2}, tokens: [][]uint32{{1}, {2}}}
			reqB := testRequest{id: "reqB", model: loraModel, blockHashes: []uint64{1, 2}, tokens: [][]uint32{{1}, {2}}}

			_, err = blockCache.startRequest(&reqA, reqA.blockHashes, reqA.tokens)
			Expect(err).NotTo(HaveOccurred())
			_, err = blockCache.startRequest(&reqB, reqB.blockHashes, reqB.tokens)
			Expect(err).NotTo(HaveOccurred())

			// 4 distinct blocks (2 per model), 2 active requests
			activeReqs, totalBlocks, unusedBlocks := blockCache.getStats()
			Expect(activeReqs).To(Equal(2))
			Expect(totalBlocks).To(Equal(4))
			Expect(unusedBlocks).To(Equal(0))

			// blocks are independent per model
			refCount, exists := blockCache.getBlockInfo(blockKey{hash: 1, modelName: common.TestModelName})
			Expect(exists).To(BeTrue())
			Expect(refCount).To(Equal(1))

			refCount, exists = blockCache.getBlockInfo(blockKey{hash: 1, modelName: loraModel})
			Expect(exists).To(BeTrue())
			Expect(refCount).To(Equal(1))

			// finishing reqA only affects base model blocks
			err = blockCache.finishRequest(reqA.id)
			Expect(err).NotTo(HaveOccurred())

			refCount, exists = blockCache.getBlockInfo(blockKey{hash: 1, modelName: common.TestModelName})
			Expect(exists).To(BeTrue())
			Expect(refCount).To(Equal(0)) // unused

			refCount, exists = blockCache.getBlockInfo(blockKey{hash: 1, modelName: loraModel})
			Expect(exists).To(BeTrue())
			Expect(refCount).To(Equal(1)) // still in use
		})

		It("should not reuse blocks across models", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 10},
			}

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			reqA := testRequest{id: "reqA", model: common.TestModelName, blockHashes: []uint64{1, 2}, tokens: [][]uint32{{1}, {2}}}
			_, err = blockCache.startRequest(&reqA, reqA.blockHashes, reqA.tokens)
			Expect(err).NotTo(HaveOccurred())
			err = blockCache.finishRequest(reqA.id)
			Expect(err).NotTo(HaveOccurred())

			// same hashes but different model - should NOT find them in cache
			reqB := testRequest{id: "reqB", model: loraModel, blockHashes: []uint64{1, 2}, tokens: [][]uint32{{1}, {2}}}
			alreadyInCache, err := blockCache.startRequest(&reqB, reqB.blockHashes, reqB.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(alreadyInCache).To(Equal(0))

			_, totalBlocks, _ := blockCache.getStats()
			Expect(totalBlocks).To(Equal(4))
		})

	})

	Context("LRU eviction", func() {
		const lora1 = "lora1"
		const lora2 = "lora2"

		It("evicts the deepest block in a completed prefix chain first", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 3},
			}

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			seed := testRequest{
				id:          "seed",
				blockHashes: []uint64{1, 2, 3},
				tokens:      [][]uint32{{1}, {2}, {3}},
			}
			_, err = blockCache.startRequest(&seed, seed.blockHashes, seed.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(blockCache.finishRequest(seed.id)).To(Succeed())

			replacement := testRequest{
				id:          "replacement",
				blockHashes: []uint64{4},
				tokens:      [][]uint32{{4}},
			}
			_, err = blockCache.startRequest(&replacement, replacement.blockHashes, replacement.tokens)
			Expect(err).NotTo(HaveOccurred())

			for _, blockHash := range []uint64{1, 2} {
				_, exists := blockCache.getBlockInfo(blockKey{hash: blockHash, modelName: common.TestModelName})
				Expect(exists).To(BeTrue(), "ancestor block %d should remain cached", blockHash)
			}
			_, exists := blockCache.getBlockInfo(blockKey{hash: 3, modelName: common.TestModelName})
			Expect(exists).To(BeFalse(), "deepest block should be evicted first")
		})

		It("preserves LRU order across completed prefix chains", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 4},
			}

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			oldRequest := testRequest{id: "old", blockHashes: []uint64{1}, tokens: [][]uint32{{1}}}
			_, err = blockCache.startRequest(&oldRequest, oldRequest.blockHashes, oldRequest.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(blockCache.finishRequest(oldRequest.id)).To(Succeed())

			newRequest := testRequest{
				id:          "new",
				blockHashes: []uint64{2, 3, 4},
				tokens:      [][]uint32{{2}, {3}, {4}},
			}
			_, err = blockCache.startRequest(&newRequest, newRequest.blockHashes, newRequest.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(blockCache.finishRequest(newRequest.id)).To(Succeed())

			replacement := testRequest{id: "replacement", blockHashes: []uint64{5}, tokens: [][]uint32{{5}}}
			_, err = blockCache.startRequest(&replacement, replacement.blockHashes, replacement.tokens)
			Expect(err).NotTo(HaveOccurred())

			_, exists := blockCache.getBlockInfo(blockKey{hash: 1, modelName: common.TestModelName})
			Expect(exists).To(BeFalse(), "the least recently used chain should be evicted first")
			for _, blockHash := range []uint64{2, 3, 4} {
				_, exists := blockCache.getBlockInfo(blockKey{hash: blockHash, modelName: common.TestModelName})
				Expect(exists).To(BeTrue(), "newer chain block %d should remain cached", blockHash)
			}
		})

		It("evicts several blocks for one request in eviction order", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 6},
			}

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			older := testRequest{id: "older", blockHashes: []uint64{1, 2, 3}, tokens: [][]uint32{{1}, {2}, {3}}}
			newer := testRequest{id: "newer", blockHashes: []uint64{4, 5, 6}, tokens: [][]uint32{{4}, {5}, {6}}}
			for _, req := range []testRequest{older, newer} {
				_, err = blockCache.startRequest(&req, req.blockHashes, req.tokens)
				Expect(err).NotTo(HaveOccurred())
				Expect(blockCache.finishRequest(req.id)).To(Succeed())
			}

			// four new blocks: the whole older chain goes first, then the deepest block of the newer one
			large := testRequest{id: "large", blockHashes: []uint64{7, 8, 9, 10}, tokens: [][]uint32{{7}, {8}, {9}, {10}}}
			_, err = blockCache.startRequest(&large, large.blockHashes, large.tokens)
			Expect(err).NotTo(HaveOccurred())

			for _, blockHash := range []uint64{1, 2, 3, 6} {
				_, exists := blockCache.getBlockInfo(blockKey{hash: blockHash, modelName: common.TestModelName})
				Expect(exists).To(BeFalse(), "block %d should have been evicted", blockHash)
			}
			for _, blockHash := range []uint64{4, 5} {
				_, exists := blockCache.getBlockInfo(blockKey{hash: blockHash, modelName: common.TestModelName})
				Expect(exists).To(BeTrue(), "block %d should remain cached", blockHash)
			}
		})

		It("moves a reused block behind blocks that stayed unused", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 4},
			}

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			chainA := testRequest{id: "chainA", blockHashes: []uint64{1, 2}, tokens: [][]uint32{{1}, {2}}}
			chainB := testRequest{id: "chainB", blockHashes: []uint64{3, 4}, tokens: [][]uint32{{3}, {4}}}
			// reuses block 1 only, after both chains became unused
			reuse := testRequest{id: "reuse", blockHashes: []uint64{1}, tokens: [][]uint32{{1}}}
			for _, req := range []testRequest{chainA, chainB, reuse} {
				_, err = blockCache.startRequest(&req, req.blockHashes, req.tokens)
				Expect(err).NotTo(HaveOccurred())
				Expect(blockCache.finishRequest(req.id)).To(Succeed())
			}

			// three new blocks evict 2, 4 and 3, which stayed unused; block 1 was used last
			next := testRequest{id: "next", blockHashes: []uint64{5, 6, 7}, tokens: [][]uint32{{5}, {6}, {7}}}
			_, err = blockCache.startRequest(&next, next.blockHashes, next.tokens)
			Expect(err).NotTo(HaveOccurred())

			for _, blockHash := range []uint64{2, 3, 4} {
				_, exists := blockCache.getBlockInfo(blockKey{hash: blockHash, modelName: common.TestModelName})
				Expect(exists).To(BeFalse(), "block %d should have been evicted", blockHash)
			}
			_, exists := blockCache.getBlockInfo(blockKey{hash: 1, modelName: common.TestModelName})
			Expect(exists).To(BeTrue(), "the most recently used block should remain cached")
		})

		It("evicts older base-model blocks before newer LoRA blocks", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 4},
			}

			bCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			reqL1 := testRequest{id: "reqL1", model: common.TestModelName, blockHashes: []uint64{10, 20}, tokens: [][]uint32{{10}, {20}}}
			reqL2 := testRequest{id: "reqL2", model: lora2, blockHashes: []uint64{30, 40}, tokens: [][]uint32{{30}, {40}}}

			_, err = bCache.startRequest(&reqL1, reqL1.blockHashes, reqL1.tokens)
			Expect(err).NotTo(HaveOccurred())
			_, err = bCache.startRequest(&reqL2, reqL2.blockHashes, reqL2.tokens)
			Expect(err).NotTo(HaveOccurred())

			// finish both - all 4 blocks become unused, cache is full
			err = bCache.finishRequest(reqL1.id)
			Expect(err).NotTo(HaveOccurred())
			err = bCache.finishRequest(reqL2.id)
			Expect(err).NotTo(HaveOccurred())

			// The older base-model chain is evicted first, irrespective of model.
			reqNew := testRequest{id: "reqNew", model: lora1, blockHashes: []uint64{50}, tokens: [][]uint32{{50}}}
			_, err = bCache.startRequest(&reqNew, reqNew.blockHashes, reqNew.tokens)
			Expect(err).NotTo(HaveOccurred())

			// The deepest block of the older chain is the exact victim.
			verifySingleBlockEviction(bCache, common.TestModelName, reqL1.blockHashes)
			_, exists := bCache.getBlockInfo(blockKey{hash: 20, modelName: common.TestModelName})
			Expect(exists).To(BeFalse())
			verifyAllBlocksRetained(bCache, lora2, reqL2.blockHashes)
		})

		It("evicts the deepest block when all cached blocks belong to one LoRA", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 3},
			}

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			// Fill the cache with one LoRA chain.
			req1 := testRequest{id: "req1", model: lora1, blockHashes: []uint64{1, 2, 3}, tokens: [][]uint32{{1}, {2}, {3}}}
			_, err = blockCache.startRequest(&req1, req1.blockHashes, req1.tokens)
			Expect(err).NotTo(HaveOccurred())
			err = blockCache.finishRequest(req1.id)
			Expect(err).NotTo(HaveOccurred())

			// A new block evicts the deepest block in the completed chain.
			reqNew := testRequest{id: "reqNew", model: lora1, blockHashes: []uint64{99}, tokens: [][]uint32{{99}}}
			_, err = blockCache.startRequest(&reqNew, reqNew.blockHashes, reqNew.tokens)
			Expect(err).NotTo(HaveOccurred())

			// exactly one of the three original blocks should be evicted
			surviving := 0
			for i := 1; i <= 3; i++ {
				_, exists := blockCache.getBlockInfo(blockKey{hash: uint64(i), modelName: lora1})
				if exists {
					surviving++
				}
			}
			Expect(surviving).To(Equal(2), "expected exactly 1 eviction out of 3 blocks")
			_, exists := blockCache.getBlockInfo(blockKey{hash: 3, modelName: lora1})
			Expect(exists).To(BeFalse())
		})

		It("preserves active shared blocks and emits removal events in cross-model LRU order", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			config := &common.Configuration{
				IP:      localhost,
				Port:    1234,
				Model:   common.TestModelName,
				KVCache: common.KVCacheConfig{KVCacheSize: 4},
			}
			bc, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			older := testRequest{id: "older", blockHashes: []uint64{10, 20}, tokens: [][]uint32{{10}, {20}}}
			shared := testRequest{id: "shared", blockHashes: []uint64{10}, tokens: [][]uint32{{10}}}
			newer := testRequest{id: "newer", model: lora2, blockHashes: []uint64{30, 40}, tokens: [][]uint32{{30}, {40}}}
			for _, req := range []testRequest{older, shared, newer} {
				_, err = bc.startRequest(&req, req.blockHashes, req.tokens)
				Expect(err).NotTo(HaveOccurred())
			}
			Expect(bc.finishRequest(older.id)).To(Succeed())
			Expect(bc.finishRequest(newer.id)).To(Succeed())

			// The event sender is not running in this test. Drain the two initial stores.
			for i := 0; i < 2; i++ {
				var event Event
				Expect(bc.eventChan.Channel).To(Receive(&event))
				Expect(event.Action).To(Equal(ActionStore))
			}
			Expect(bc.eventChan.Channel).NotTo(Receive())

			replacement := testRequest{id: "replacement", model: lora1, blockHashes: []uint64{50, 60}, tokens: [][]uint32{{50}, {60}}}
			_, err = bc.startRequest(&replacement, replacement.blockHashes, replacement.tokens)
			Expect(err).NotTo(HaveOccurred())

			for _, hash := range []uint64{20, 40} {
				var event Event
				Expect(bc.eventChan.Channel).To(Receive(&event))
				Expect(event.Action).To(Equal(ActionRemove))
				Expect(event.Hashes).To(Equal([]uint64{hash}))
				Expect(event.Tokens).To(Equal([]uint32{uint32(hash)}))
			}
			var event Event
			Expect(bc.eventChan.Channel).To(Receive(&event))
			Expect(event.Action).To(Equal(ActionStore))
			Expect(event.Hashes).To(Equal([]uint64{50, 60}))
			Expect(bc.eventChan.Channel).NotTo(Receive())

			refCount, exists := bc.getBlockInfo(blockKey{hash: 10, modelName: common.TestModelName})
			Expect(exists).To(BeTrue())
			Expect(refCount).To(Equal(1))
			_, exists = bc.getBlockInfo(blockKey{hash: 30, modelName: lora2})
			Expect(exists).To(BeTrue())
			_, exists = bc.getBlockInfo(blockKey{hash: 20, modelName: common.TestModelName})
			Expect(exists).To(BeFalse())
			_, exists = bc.getBlockInfo(blockKey{hash: 40, modelName: lora2})
			Expect(exists).To(BeFalse())
		})
	})

	It("lora fields in events / store events should carry lora metadata", func() {
		ctx, cancel := context.WithCancel(context.Background())

		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: common.TestModelName,
			KVCache: common.KVCacheConfig{
				KVCacheSize:    10,
				EventBatchSize: 1,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		wg := sync.WaitGroup{}
		wg.Add(1)

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		go func() {
			blockCache.start(ctx)
			wg.Done()
		}()

		defer func() {
			cancel()
			wg.Wait()
		}()

		loraName := "lora1"
		loraID := 1

		var senders eventtest.Senders
		senders.Go(sub, func() {
			time.Sleep(time.Second)

			// base model request - no lora info
			reqBase := testRequest{
				id:          "reqBase",
				model:       common.TestModelName,
				blockHashes: []uint64{1, 2},
				tokens:      [][]uint32{{1}, {2}},
			}
			_, err := blockCache.startRequest(&reqBase, reqBase.blockHashes, reqBase.tokens)
			Expect(err).NotTo(HaveOccurred())

			// lora request - with lora info
			reqLora := testRequest{
				id:          "reqLora",
				model:       loraName,
				loraName:    &loraName,
				loraID:      &loraID,
				blockHashes: []uint64{3, 4},
				tokens:      [][]uint32{{3}, {4}},
			}
			_, err = blockCache.startRequest(&reqLora, reqLora.blockHashes, reqLora.tokens)
			Expect(err).NotTo(HaveOccurred())
		})

		// collect 2 store events
		storedEvents := make([]Event, 0)
		seq := uint64(0)
		for len(storedEvents) < 2 {
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			storedEvents = append(storedEvents, decodeStubStoredEvents(msg.Frames, topic, seq)...)
			seq++
		}

		// first event (base model) should have nil lora fields
		Expect(storedEvents[0].LoraName).To(BeNil())
		Expect(storedEvents[0].LoraID).To(BeNil())
		Expect(storedEvents[0].Hashes).To(Equal([]uint64{1, 2}))

		// second event (lora) should carry lora metadata
		Expect(storedEvents[1].LoraName).To(HaveValue(Equal(loraName)))
		Expect(storedEvents[1].LoraID).To(HaveValue(Equal(loraID)))
		Expect(storedEvents[1].Hashes).To(Equal([]uint64{3, 4}))
		senders.Wait()
	})

	It("lora fields in events / same prompt with base model and lora should produce separate events", func() {
		ctx, cancel := context.WithCancel(context.Background())

		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: common.TestModelName,
			KVCache: common.KVCacheConfig{
				KVCacheSize:    10,
				EventBatchSize: 1,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		wg := sync.WaitGroup{}
		wg.Add(1)

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		go func() {
			blockCache.start(ctx)
			wg.Done()
		}()

		defer func() {
			cancel()
			wg.Wait()
		}()

		loraName := "lora1"
		loraID := 1

		var senders eventtest.Senders
		senders.Go(sub, func() {
			time.Sleep(time.Second)

			// same hashes, different models
			req1 := testRequest{
				id:          "req1",
				model:       common.TestModelName,
				blockHashes: []uint64{10, 20},
				tokens:      [][]uint32{{10}, {20}},
			}
			_, err := blockCache.startRequest(&req1, req1.blockHashes, req1.tokens)
			Expect(err).NotTo(HaveOccurred())

			req2 := testRequest{
				id:          "req2",
				model:       loraName,
				loraName:    &loraName,
				loraID:      &loraID,
				blockHashes: []uint64{10, 20},
				tokens:      [][]uint32{{10}, {20}},
			}
			_, err = blockCache.startRequest(&req2, req2.blockHashes, req2.tokens)
			Expect(err).NotTo(HaveOccurred())
		})

		// both requests store new blocks (4 total) since models differ
		storedEvents := make([]Event, 0)
		seq := uint64(0)
		totalStoredHashes := 0
		for totalStoredHashes < 4 {
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			events := decodeStubStoredEvents(msg.Frames, topic, seq)
			for _, e := range events {
				totalStoredHashes += len(e.Hashes)
			}
			storedEvents = append(storedEvents, events...)
			seq++
		}

		Expect(totalStoredHashes).To(Equal(4))
		Expect(storedEvents).To(HaveLen(2))

		// first event: base model, no lora
		Expect(storedEvents[0].LoraName).To(BeNil())
		Expect(storedEvents[0].Hashes).To(Equal([]uint64{10, 20}))

		// second event: lora
		Expect(storedEvents[1].LoraName).To(HaveValue(Equal(loraName)))
		Expect(storedEvents[1].LoraID).To(HaveValue(Equal(loraID)))
		Expect(storedEvents[1].Hashes).To(Equal([]uint64{10, 20}))
		senders.Wait()
	})

	It("cache salt in events / only the store event starting at the request's first block carries the salt", func() {
		ctx, cancel := context.WithCancel(context.Background())

		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: common.TestModelName,
			KVCache: common.KVCacheConfig{
				KVCacheSize:    10,
				EventBatchSize: 1,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		wg := sync.WaitGroup{}
		wg.Add(1)

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		go func() {
			blockCache.start(ctx)
			wg.Done()
		}()

		defer func() {
			cancel()
			wg.Wait()
		}()

		salt := "tenant-a"

		var senders eventtest.Senders
		senders.Go(sub, func() {
			time.Sleep(time.Second)

			first := testRequest{
				id:          "first",
				cacheSalt:   &salt,
				blockHashes: []uint64{1, 2},
				tokens:      [][]uint32{{1}, {2}},
			}
			_, err := blockCache.startRequest(&first, first.blockHashes, first.tokens)
			Expect(err).NotTo(HaveOccurred())

			// extends the cached prefix, so its store event starts after block 0
			continuation := testRequest{
				id:          "continuation",
				cacheSalt:   &salt,
				blockHashes: []uint64{1, 2, 3},
				tokens:      [][]uint32{{1}, {2}, {3}},
			}
			_, err = blockCache.startRequest(&continuation, continuation.blockHashes, continuation.tokens)
			Expect(err).NotTo(HaveOccurred())
		})

		storedEvents := make([]Event, 0)
		seq := uint64(0)
		for len(storedEvents) < 2 {
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			storedEvents = append(storedEvents, decodeStubStoredEvents(msg.Frames, topic, seq)...)
			seq++
		}

		Expect(storedEvents[0].Hashes).To(Equal([]uint64{1, 2}))
		Expect(storedEvents[0].CacheSalt).To(HaveValue(Equal(salt)))

		Expect(storedEvents[1].Hashes).To(Equal([]uint64{3}))
		Expect(storedEvents[1].ParentHash).To(HaveValue(Equal(uint64(2))))
		Expect(storedEvents[1].CacheSalt).To(BeNil())
		senders.Wait()
	})

	It("multimodal extra keys in events / each stored block lists the items it overlaps with their block offsets", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		config := &common.Configuration{
			IP:      localhost,
			Port:    1234,
			Model:   common.TestModelName,
			KVCache: common.KVCacheConfig{KVCacheSize: 10, TokenBlockSize: 4},
		}
		bc, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		// the image takes tokens 2-5: the end of block 0 and the start of block 1
		image := oneImage(2, 4)
		nextStore := func() Event {
			var event Event
			Expect(bc.eventChan.Channel).To(Receive(&event))
			Expect(event.Action).To(Equal(ActionStore))
			return event
		}

		first := testRequest{id: "first", mmFeatures: image}
		_, err = bc.startRequest(&first, []uint64{1}, [][]uint32{{1, 2, 3, 4}})
		Expect(err).NotTo(HaveOccurred())
		Expect(nextStore().MMExtraKeys).To(Equal([][]MMExtraKey{{{Identifier: "img", Offset: 2}}}))

		// starts on the cached block 0, so its store event begins at block 1
		second := testRequest{id: "second", mmFeatures: image}
		_, err = bc.startRequest(&second, []uint64{1, 2}, [][]uint32{{1, 2, 3, 4}, {5, 6, 7, 8}})
		Expect(err).NotTo(HaveOccurred())
		event := nextStore()
		Expect(event.Hashes).To(Equal([]uint64{2}))
		Expect(event.MMExtraKeys).To(Equal([][]MMExtraKey{{{Identifier: "img", Offset: -2}}}))

		// blocks completed during generation: block 1 overlaps the image, block 2 does not
		parent := uint64(1)
		Expect(bc.appendBlocks(&first, &parent, 1, []uint64{3, 4},
			[][]uint32{{5, 6, 7, 9}, {9, 10, 11, 12}})).To(Succeed())
		event = nextStore()
		Expect(event.Hashes).To(Equal([]uint64{3, 4}))
		Expect(event.MMExtraKeys).To(Equal([][]MMExtraKey{{{Identifier: "img", Offset: -2}}, nil}))
		Expect(bc.eventChan.Channel).NotTo(Receive())
	})

	DescribeTable("multimodal extra keys of a block",
		func(features *api.RenderMMFeatures, block int, expected []MMExtraKey) {
			Expect(blockMMExtraKeys(sortedMMItems(features), 4, block)).To(Equal(expected))
		},
		Entry("no multimodal features", nil, 0, nil),
		Entry("an item inside the block", oneImage(5, 2), 1, []MMExtraKey{{Identifier: "img", Offset: 1}}),
		Entry("an item that began in an earlier block", oneImage(1, 6), 1, []MMExtraKey{{Identifier: "img", Offset: -3}}),
		Entry("an item that ends where the block starts", oneImage(0, 4), 1, nil),
		Entry("items of two modalities, in placeholder order",
			&api.RenderMMFeatures{
				MMHashes: map[string][]string{"image": {"img"}, "audio": {"aud"}},
				MMPlaceholders: map[string][]api.RenderPlaceholder{
					"image": {{Offset: 3, Length: 1}},
					"audio": {{Offset: 1, Length: 1}},
				},
			}, 0, []MMExtraKey{{Identifier: "aud", Offset: 1}, {Identifier: "img", Offset: 3}}),
		Entry("a hash without a placeholder",
			&api.RenderMMFeatures{
				MMHashes:       map[string][]string{"image": {"img", "orphan"}},
				MMPlaceholders: map[string][]api.RenderPlaceholder{"image": {{Offset: 0, Length: 1}}},
			}, 0, []MMExtraKey{{Identifier: "img", Offset: 0}}),
	)

	It("events / flushes immediately per event when kv-event-flush-interval is 0", func() {
		ctx, cancel := context.WithCancel(context.Background())

		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:          16,
				EventBatchSize:       16,
				KVEventFlushInterval: 0,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		wg := sync.WaitGroup{}
		wg.Add(1)
		go func() {
			defer wg.Done()
			blockCache.start(ctx)
		}()
		defer func() {
			cancel()
			wg.Wait()
		}()

		time.Sleep(200 * time.Millisecond)

		start := time.Now()
		req1 := testRequest{id: "req1", blockHashes: []uint64{1}, tokens: [][]uint32{{1}}}
		_, err = blockCache.startRequest(&req1, req1.blockHashes, req1.tokens)
		Expect(err).NotTo(HaveOccurred())

		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		Expect(time.Since(start)).To(BeNumerically("<", 500*time.Millisecond))
		stored := decodeStubStoredEvents(msg.Frames, topic, 0)
		Expect(stored).To(HaveLen(1))
		Expect(stored[0].Hashes).To(Equal([]uint64{1}))
	})

	It("events / flushes partial batch after custom kv-event-flush-interval", func() {
		ctx, cancel := context.WithCancel(context.Background())

		flushInterval := 80 * time.Millisecond
		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:          16,
				EventBatchSize:       16,
				KVEventFlushInterval: flushInterval,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		wg := sync.WaitGroup{}
		wg.Add(1)
		go func() {
			defer wg.Done()
			blockCache.start(ctx)
		}()
		defer func() {
			cancel()
			wg.Wait()
		}()

		time.Sleep(200 * time.Millisecond)

		start := time.Now()
		req1 := testRequest{id: "req1", blockHashes: []uint64{1}, tokens: [][]uint32{{1}}}
		_, err = blockCache.startRequest(&req1, req1.blockHashes, req1.tokens)
		Expect(err).NotTo(HaveOccurred())

		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		// Must flush much faster than the default 1s interval.
		Expect(time.Since(start)).To(BeNumerically("<", 500*time.Millisecond))
		stored := decodeStubStoredEvents(msg.Frames, topic, 0)
		Expect(stored).To(HaveLen(1))
		Expect(stored[0].Hashes).To(Equal([]uint64{1}))
	})

	It("events / delays publishing by kv-event-delay", func() {
		ctx, cancel := context.WithCancel(context.Background())

		publishDelay := 150 * time.Millisecond
		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:          16,
				EventBatchSize:       1,
				KVEventFlushInterval: 0,
				KVEventDelay:         publishDelay,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		wg := sync.WaitGroup{}
		wg.Add(1)
		go func() {
			defer wg.Done()
			blockCache.start(ctx)
		}()
		defer func() {
			cancel()
			wg.Wait()
		}()

		time.Sleep(200 * time.Millisecond)

		start := time.Now()
		req1 := testRequest{id: "req1", blockHashes: []uint64{1}, tokens: [][]uint32{{1}}}
		_, err = blockCache.startRequest(&req1, req1.blockHashes, req1.tokens)
		Expect(err).NotTo(HaveOccurred())

		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		Expect(time.Since(start)).To(BeNumerically(">=", publishDelay))
		stored := decodeStubStoredEvents(msg.Frames, topic, 0)
		Expect(stored).To(HaveLen(1))
		Expect(stored[0].Hashes).To(Equal([]uint64{1}))
	})

	It("events / does not add up kv-event-delay over batches published back to back", func() {
		ctx, cancel := context.WithCancel(context.Background())

		const batches = 10
		publishDelay := 100 * time.Millisecond
		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:          batches,
				EventBatchSize:       1,
				KVEventFlushInterval: 0,
				KVEventDelay:         publishDelay,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		wg := sync.WaitGroup{}
		wg.Add(1)
		go func() {
			defer wg.Done()
			blockCache.start(ctx)
		}()
		defer func() {
			cancel()
			wg.Wait()
		}()

		time.Sleep(200 * time.Millisecond)

		start := time.Now()
		for i := range batches {
			req := testRequest{
				id:          fmt.Sprintf("req-%d", i),
				blockHashes: []uint64{uint64(i + 1)},
				tokens:      [][]uint32{{uint32(i + 1)}},
			}
			_, err := blockCache.startRequest(&req, req.blockHashes, req.tokens)
			Expect(err).NotTo(HaveOccurred())
		}

		for i := range batches {
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			Expect(binary.BigEndian.Uint64(msg.Frames[1])).To(Equal(uint64(i)))
		}
		// Each batch is delayed once, so the last one arrives about one delay after the first event.
		Expect(time.Since(start)).To(And(BeNumerically(">=", publishDelay), BeNumerically("<", 5*publishDelay)))
	})

	It("events / flushes partial batches every kv-event-flush-interval while kv-event-delay is set", func() {
		ctx, cancel := context.WithCancel(context.Background())

		flushInterval := 50 * time.Millisecond
		config := &common.Configuration{
			IP:    localhost,
			Port:  1234,
			Model: "model",
			KVCache: common.KVCacheConfig{
				KVCacheSize:          16,
				EventBatchSize:       16,
				KVEventFlushInterval: flushInterval,
				KVEventDelay:         300 * time.Millisecond,
			},
		}

		topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
		sub, endpoint := common.CreateSub(ctx, topic)
		config.KVCache.ZMQEndpoint = endpoint
		//nolint
		defer sub.Close()

		blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		wg := sync.WaitGroup{}
		wg.Add(1)
		go func() {
			defer wg.Done()
			blockCache.start(ctx)
		}()
		defer func() {
			cancel()
			wg.Wait()
		}()

		time.Sleep(200 * time.Millisecond)

		for i := range 3 {
			req := testRequest{
				id:          fmt.Sprintf("req-%d", i),
				blockHashes: []uint64{uint64(i + 1)},
				tokens:      [][]uint32{{uint32(i + 1)}},
			}
			_, err := blockCache.startRequest(&req, req.blockHashes, req.tokens)
			Expect(err).NotTo(HaveOccurred())
			time.Sleep(3 * flushInterval)
		}

		// Events come in three flush intervals apart, so each is flushed alone
		// unless the delay holds up the flush timer.
		for seq := range 2 {
			msg, err := sub.Recv()
			Expect(err).NotTo(HaveOccurred())
			Expect(decodeStubStoredEvents(msg.Frames, topic, uint64(seq))).To(HaveLen(1))
		}
	})

	It("events / drops live frames deterministically by seed while advancing sequence numbers and populating replay", func() {
		collectSeqs := func(seed int64, dropRate float64, totalEvents int) ([]uint64, int) {
			ctx, cancel := context.WithCancel(context.Background())

			config := &common.Configuration{
				IP:    localhost,
				Port:  1234,
				Model: "model",
				Seed:  seed,
				KVCache: common.KVCacheConfig{
					KVCacheSize:             64,
					EventBatchSize:          1,
					KVEventFlushInterval:    0,
					KVEventDropRate:         dropRate,
					KVEventsReplayEndpoint:  "tcp://127.0.0.1:0",
					KVEventsReplayQueueSize: 64,
				},
			}

			topic := CreateKVEventsTopic(localhost, config.Port, config.Model)
			sub, endpoint := common.CreateSub(ctx, topic)
			config.KVCache.ZMQEndpoint = endpoint
			//nolint
			defer sub.Close()

			blockCache, err := newBlockCache(ctx, config, GinkgoLogr, nil, stubEncoder{})
			Expect(err).NotTo(HaveOccurred())

			wg := sync.WaitGroup{}
			wg.Add(1)
			go func() {
				defer wg.Done()
				blockCache.start(ctx)
			}()
			defer func() {
				cancel()
				wg.Wait()
			}()

			time.Sleep(200 * time.Millisecond)

			for i := range totalEvents {
				req := testRequest{
					id:          fmt.Sprintf("req-%d", i),
					blockHashes: []uint64{uint64(i + 1)},
					tokens:      [][]uint32{{uint32(i + 1)}},
				}
				_, err := blockCache.startRequest(&req, req.blockHashes, req.tokens)
				Expect(err).NotTo(HaveOccurred())
			}

			// Wait until all events have been processed by the sender into the replay queue.
			Eventually(func() int {
				return blockCache.eventSender.replayer.queue.len()
			}, 2*time.Second, 10*time.Millisecond).Should(Equal(totalEvents))

			// Drain any live PUB frames received within a short window.
			received := make([]uint64, 0)
			recvDone := make(chan struct{})
			go func() {
				defer close(recvDone)
				defer GinkgoRecover()
				for {
					msg, err := sub.Recv()
					if err != nil {
						return
					}
					Expect(msg.Frames).To(HaveLen(3))
					received = append(received, binary.BigEndian.Uint64(msg.Frames[1]))
				}
			}()

			time.Sleep(200 * time.Millisecond)
			_ = sub.Close()
			<-recvDone

			return received, blockCache.eventSender.replayer.queue.len()
		}

		// dropRate = 1.0 drops all live PUB frames while storing every batch in replay.
		seqsAllDropped, replayCount := collectSeqs(42, 1.0, 5)
		Expect(seqsAllDropped).To(BeEmpty())
		Expect(replayCount).To(Equal(5))

		// dropRate = 0.5 with a fixed seed produces identical non-contiguous sequence numbers.
		seqsRun1, replayCount1 := collectSeqs(42, 0.5, 20)
		seqsRun2, replayCount2 := collectSeqs(42, 0.5, 20)
		Expect(replayCount1).To(Equal(20))
		Expect(replayCount2).To(Equal(20))
		Expect(seqsRun1).To(Equal(seqsRun2))
		Expect(seqsRun1).ToNot(BeEmpty())
		Expect(len(seqsRun1)).To(BeNumerically("<", 20))

		// Verify at least one sequence gap (seq > prev + 1 or seq[0] > 0).
		hasGap := seqsRun1[0] > 0
		for i := 1; i < len(seqsRun1); i++ {
			Expect(seqsRun1[i]).To(BeNumerically(">", seqsRun1[i-1]))
			if seqsRun1[i] > seqsRun1[i-1]+1 {
				hasGap = true
			}
		}
		Expect(hasGap).To(BeTrue())
	})
})

// returns kv event content - array of blocks hash values and array of tokens for each block
// both arrays are of the same length, tokens array is the same for all blocks
func createRandomArray(minArrLen, maxArrLen int, maxValue uint64, random *common.Random) ([]uint64, [][]uint32) {
	// Random length between a and b (inclusive)
	length := random.RandomInt(minArrLen, maxArrLen)

	// Create array with random values
	hashes := make([]uint64, 0)
	tokens := make([][]uint32, 0)
	seen := make(map[uint64]struct{})

	for len(hashes) < length {
		val := uint64(random.RandomInt(0, int(maxValue)))
		if _, exists := seen[val]; !exists {
			seen[val] = struct{}{}
			hashes = append(hashes, val)
			tokens = append(tokens, []uint32{1, 2})
		}
	}

	return hashes, tokens
}

// BenchmarkEvictManyBlocks measures a request whose new blocks all have to evict unused ones:
// 20,000 new blocks into a full cache of 40,000 unused blocks.
func BenchmarkEvictManyBlocks(b *testing.B) {
	const blocks = 20000
	chain := func(id string, first uint64) testRequest {
		req := testRequest{id: id}
		for i := range uint64(blocks) {
			req.blockHashes = append(req.blockHashes, first+i)
			req.tokens = append(req.tokens, []uint32{uint32(first + i)})
		}
		return req
	}
	config := &common.Configuration{
		IP:      localhost,
		Port:    1234,
		Model:   common.TestModelName,
		KVCache: common.KVCacheConfig{KVCacheSize: 2 * blocks},
	}
	for range b.N {
		b.StopTimer()
		ctx, cancel := context.WithCancel(context.Background())
		blockCache, err := newBlockCache(ctx, config, logr.Discard(), nil, stubEncoder{})
		if err != nil {
			b.Fatal(err)
		}
		for _, req := range []testRequest{chain("a", 0), chain("b", blocks)} {
			if _, err := blockCache.startRequest(&req, req.blockHashes, req.tokens); err != nil {
				b.Fatal(err)
			}
			if err := blockCache.finishRequest(req.id); err != nil {
				b.Fatal(err)
			}
		}
		req := chain("c", 2*blocks)
		b.StartTimer()
		if _, err := blockCache.startRequest(&req, req.blockHashes, req.tokens); err != nil {
			b.Fatal(err)
		}
		cancel()
	}
}

func oneImage(offset, length int) *api.RenderMMFeatures {
	return &api.RenderMMFeatures{
		MMHashes:       map[string][]string{"image": {"img"}},
		MMPlaceholders: map[string][]api.RenderPlaceholder{"image": {{Offset: offset, Length: length}}},
	}
}

type hookEncoder func(Event) error

func (h hookEncoder) EncodeEvent(ev Event) ([]byte, error) {
	if err := h(ev); err != nil {
		return nil, err
	}
	return stubEncoder{}.EncodeEvent(ev)
}

var _ = Describe("KVEventSender publisher lifecycle", func() {
	errForcedEncode, topic := errors.New("forced encode error"), CreateKVEventsTopic(localhost, 1234, "model")
	DescribeTable("closes publisher across modes and exit paths",
		func(delay time.Duration, mode, exitKind string) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			var pub *common.Publisher
			var probe func() error
			var sock string
			switch mode {
			case "tcp":
				port, err := common.FreeTCPPort()
				Expect(err).NotTo(HaveOccurred())
				pub, err = common.NewPublisher(ctx, fmt.Sprintf("tcp://*:%d", port))
				Expect(err).NotTo(HaveOccurred())
				probe = func() error {
					ln, e := net.Listen("tcp", fmt.Sprintf("0.0.0.0:%d", port))
					if ln != nil {
						_ = ln.Close()
					}
					return e
				}
			case "ipc":
				dir, err := os.MkdirTemp("/tmp", "kv-")
				Expect(err).NotTo(HaveOccurred())
				DeferCleanup(os.RemoveAll, dir)
				sock = filepath.Join(dir, "s")
				pub, err = common.NewPublisher(ctx, "ipc://"+sock)
				Expect(err).NotTo(HaveOccurred())
			}
			encoded, calls := make(chan struct{}, 4), 0
			enc := hookEncoder(func(Event) error {
				if calls++; exitKind == "encodeErr" && calls > 1 {
					return errForcedEncode
				}
				encoded <- struct{}{}
				return nil
			})
			ch, done := common.Channel[Event]{Channel: make(chan Event, 8), Name: "test-events", Done: ctx.Done()}, make(chan error, 1)
			sender := NewKVEventSender(pub, topic, ch, 1, 0, delay, 0, nil, enc, 0, logr.Discard(), nil)
			go func() { done <- sender.Run(ctx) }()
			sentAt, ev := time.Now(), Event{Action: ActionStore, Hashes: []uint64{1}, Tokens: []uint32{1}}
			ch.Channel <- ev
			switch exitKind {
			case "cancel":
				cancel()
				Eventually(done, 2*time.Second).Should(Receive(MatchError(context.Canceled)))
			case "close":
				ch.Channel <- ev
				close(ch.Channel)
				if pub != nil && delay > 0 {
					Eventually(encoded, time.Second).Should(Receive())
					Eventually(encoded, time.Second).Should(Receive())
					Consistently(probe, 50*time.Millisecond, 10*time.Millisecond).Should(MatchError(syscall.EADDRINUSE))
					Expect(done).NotTo(Receive())
				}
				Eventually(done, 2*time.Second).Should(Receive(Succeed()))
				if pub != nil {
					Expect(time.Since(sentAt)).To(BeNumerically(">=", delay))
				}
			case "encodeErr":
				ch.Channel <- ev
				Eventually(done, 2*time.Second).Should(Receive(MatchError(errForcedEncode)))
			}
			if probe != nil {
				Expect(probe()).To(Succeed())
			} else if sock != "" {
				Expect(os.Stat(sock)).Error().To(MatchError(os.ErrNotExist))
			}
		},
		Entry("direct TCP cancel", time.Duration(0), "tcp", "cancel"),
		Entry("direct TCP close", time.Duration(0), "tcp", "close"),
		Entry("direct TCP encodeErr", time.Duration(0), "tcp", "encodeErr"),
		Entry("direct IPC cancel", time.Duration(0), "ipc", "cancel"),
		Entry("direct nil cancel", time.Duration(0), "nil", "cancel"),
		Entry("delayed TCP cancel", 20*time.Millisecond, "tcp", "cancel"),
		Entry("delayed TCP close drains before Close", 150*time.Millisecond, "tcp", "close"),
		Entry("delayed TCP encodeErr", 20*time.Millisecond, "tcp", "encodeErr"),
		Entry("delayed IPC cancel", 20*time.Millisecond, "ipc", "cancel"),
		Entry("delayed nil close", 20*time.Millisecond, "nil", "close"),
	)
})
