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
	"encoding/binary"
	"fmt"
	"math/rand"
	"strconv"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/vmihailenco/msgpack/v5"
)

// cacheView is what a subscriber knows about each cached block.
type cacheView map[uint64]blockView

type blockView struct {
	parent, tokens, salt, lora, mmKeys string
}

// apply updates the view with events, as a router does with live events.
func (v cacheView) apply(events []Event) {
	for _, ev := range events {
		switch ev.Action {
		case ActionStore:
			parent, size := ev.ParentHash, len(ev.Tokens)/len(ev.Hashes)
			for i, hash := range ev.Hashes {
				block := blockView{tokens: fmt.Sprint(ev.Tokens[i*size : (i+1)*size])}
				if parent != nil {
					ExpectWithOffset(1, v).To(HaveKey(*parent), "block %d is stored before its parent", hash)
					block.parent = strconv.FormatUint(*parent, 10)
				}
				if ev.LoraName != nil {
					block.lora = fmt.Sprint(*ev.LoraName, *ev.LoraID)
				}
				if i == 0 && ev.CacheSalt != nil {
					block.salt = *ev.CacheSalt
				}
				if i < len(ev.MMExtraKeys) && len(ev.MMExtraKeys[i]) > 0 {
					block.mmKeys = fmt.Sprint(ev.MMExtraKeys[i])
				}
				v[hash] = block
				parent = &hash
			}
		case ActionRemove:
			for _, hash := range ev.Hashes {
				delete(v, hash)
			}
		case ActionAllBlocksCleared:
			clear(v)
		}
	}
}

// decodeStubBatch returns the events of a batch published with stubEncoder.
func decodeStubBatch(rawEvents []msgpack.RawMessage) []Event {
	events := make([]Event, len(rawEvents))
	for i, raw := range rawEvents {
		ExpectWithOffset(1, msgpack.Unmarshal(raw, &events[i])).To(Succeed())
	}
	return events
}

var _ = Describe("KV events snapshots", func() {
	It("matches the published events after every batch", func() {
		rng := rand.New(rand.NewSource(GinkgoRandomSeed()))
		cache, err := newBlockCache(context.Background(), &common.Configuration{
			IP: localhost, Model: common.TestModelName,
			KVCache: common.KVCacheConfig{KVCacheSize: 16, TokenBlockSize: 1, EventBatchSize: 1},
		}, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())

		// Prompts are paths in a tree, so they share prefixes. A block's hash
		// stands for its path.
		hashes := map[string]uint64{}
		newRequest := func(id int) testRequest {
			req := testRequest{id: strconv.Itoa(id)}
			path := ""
			if rng.Intn(4) == 0 {
				salt := fmt.Sprintf("tenant-%d", rng.Intn(2))
				req.cacheSalt, path = &salt, salt
			}
			for range 1 + rng.Intn(5) {
				token := rng.Intn(3)
				path = fmt.Sprintf("%s/%d", path, token)
				if hashes[path] == 0 {
					hashes[path] = uint64(len(hashes) + 1)
				}
				req.blockHashes = append(req.blockHashes, hashes[path])
				req.tokens = append(req.tokens, []uint32{uint32(token)})
			}
			return req
		}

		snapshotter := newKVEventsSnapshotter("", 0, stubEncoder{}, GinkgoLogr)
		live := cacheView{}
		var running []string
		removed := 0
		for i := range 400 {
			switch {
			case i == 200:
				cache.discard()
				cache.activate()
				running = nil
			case len(running) == 3:
				Expect(cache.finishRequest(running[0])).To(Succeed())
				running = running[1:]
			default:
				req := newRequest(i)
				_, err := cache.startRequest(&req, req.blockHashes, req.tokens)
				Expect(err).NotTo(HaveOccurred())
				running = append(running, req.id)
			}

			var batch []Event
			for len(cache.eventChan.Channel) > 0 {
				ev := <-cache.eventChan.Channel
				if ev.Action == ActionRemove {
					removed++
				}
				batch = append(batch, ev)
			}
			snapshotter.record(uint64(i), batch)
			live.apply(batch)

			seq, events := snapshotter.snapshot()
			Expect(seq).To(Equal(int64(i)))
			joined := cacheView{}
			joined.apply(events)
			Expect(joined).To(Equal(live))
		}
		Expect(removed).To(BeNumerically(">", 20), "the cache evicts")
	})

	It("stores a chain in one event and keeps LoRA, salt and multimodal keys", func() {
		lora, loraID, salt := "adapter", 7, "tenant"
		parent := uint64(2)
		image := []MMExtraKey{{Identifier: "image", Offset: -1}}
		snapshotter := newKVEventsSnapshotter("", 0, stubEncoder{}, GinkgoLogr)
		seq, events := snapshotter.snapshot()
		Expect(seq).To(Equal(int64(-1)))
		Expect(events).To(BeEmpty())

		snapshotter.record(0, []Event{
			{Action: ActionStore, Hashes: []uint64{1, 2, 3}, Tokens: []uint32{10, 11, 20, 21, 30, 31}, LoraName: &lora, LoraID: &loraID,
				CacheSalt: &salt, MMExtraKeys: [][]MMExtraKey{nil, image, nil}},
			{Action: ActionRemove, Hashes: []uint64{3}},
			{Action: ActionStore, Hashes: []uint64{4}, Tokens: []uint32{40, 41}, ParentHash: &parent, LoraName: &lora, LoraID: &loraID},
		})
		_, events = snapshotter.snapshot()
		Expect(events).To(HaveLen(1))
		Expect(events[0].Hashes).To(Equal([]uint64{1, 2, 4}))
		Expect(events[0].Tokens).To(Equal([]uint32{10, 11, 20, 21, 40, 41}))
		Expect(events[0].MMExtraKeys).To(Equal([][]MMExtraKey{nil, image, nil}))
		Expect(*events[0].LoraName).To(Equal(lora))
		Expect(*events[0].LoraID).To(Equal(loraID))
		Expect(*events[0].CacheSalt).To(Equal(salt))
	})

	It("starts a new event where the LoRA ID changes", func() {
		lora, oldID, newID, parent := "adapter", 1, 2, uint64(1)
		snapshotter := newKVEventsSnapshotter("", 0, stubEncoder{}, GinkgoLogr)
		snapshotter.record(0, []Event{
			{Action: ActionStore, Hashes: []uint64{1}, Tokens: []uint32{10}, LoraName: &lora, LoraID: &oldID},
			{Action: ActionStore, Hashes: []uint64{2}, Tokens: []uint32{20}, ParentHash: &parent, LoraName: &lora, LoraID: &newID},
		})
		_, events := snapshotter.snapshot()
		Expect(events).To(HaveLen(2))
		Expect(*events[0].LoraID).To(Equal(oldID))
		Expect(*events[1].LoraID).To(Equal(newID))
	})

	It("sends heartbeats while every batch with events is dropped", func() {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		sub, endpoint := common.CreateSub(ctx, "")
		defer sub.Close() //nolint:errcheck
		cache, err := newBlockCache(ctx, &common.Configuration{
			IP: localhost, Port: 1234, Model: common.TestModelName,
			KVCache: common.KVCacheConfig{
				KVCacheSize: 4, TokenBlockSize: 1, EventBatchSize: 1, KVEventDropRate: 1,
				ZMQEndpoint: endpoint, KVSnapshotEndpoint: "tcp://127.0.0.1:0",
			},
		}, GinkgoLogr, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())
		go cache.start(ctx)

		heartbeat := func() uint64 {
			msg, err := sub.Recv()
			ExpectWithOffset(1, err).NotTo(HaveOccurred())
			var batch msgpackIdentifiedEventBatch
			ExpectWithOffset(1, msgpack.Unmarshal(msg.Frames[2], &batch)).To(Succeed())
			ExpectWithOffset(1, batch.Events).To(BeEmpty())
			return binary.BigEndian.Uint64(msg.Frames[1])
		}
		first := heartbeat()
		req := testRequest{id: "a", blockHashes: []uint64{1}, tokens: [][]uint32{{1}}}
		_, err = cache.startRequest(&req, req.blockHashes, req.tokens)
		Expect(err).NotTo(HaveOccurred())
		Expect(heartbeat()).To(Equal(first + 2))
	})

	It("lets a late subscriber load a snapshot and follow the live events", func() {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		config := &common.Configuration{
			IP: localhost, Port: 1234, Model: common.TestModelName, Rank: 3,
			KVCache: common.KVCacheConfig{KVCacheSize: 4, TokenBlockSize: 1, EventBatchSize: 1},
		}
		sub, endpoint := common.CreateSub(ctx, "")
		defer sub.Close() //nolint:errcheck
		port, err := common.FreeTCPPort()
		Expect(err).NotTo(HaveOccurred())
		config.KVCache.ZMQEndpoint = endpoint
		config.KVCache.KVSnapshotEndpoint = fmt.Sprintf("tcp://127.0.0.1:%d", port)
		helper, err := NewKVCacheHelper(ctx, config, GinkgoLogr, nil, nil, stubEncoder{})
		Expect(err).NotTo(HaveOccurred())
		done := make(chan struct{})
		go func() {
			defer close(done)
			helper.Run(ctx)
		}()

		cache := helper.blockCache
		request := func(id string, hashes ...uint64) {
			req := testRequest{id: id, blockHashes: hashes}
			for _, hash := range hashes {
				req.tokens = append(req.tokens, []uint32{uint32(hash)})
			}
			_, err := cache.startRequest(&req, req.blockHashes, req.tokens)
			Expect(err).NotTo(HaveOccurred())
			Expect(cache.finishRequest(id)).To(Succeed())
		}
		nextLive := func() (uint64, msgpackIdentifiedEventBatch) {
			msg, err := sub.Recv()
			ExpectWithOffset(1, err).NotTo(HaveOccurred())
			var batch msgpackIdentifiedEventBatch
			ExpectWithOffset(1, msgpack.Unmarshal(msg.Frames[2], &batch)).To(Succeed())
			return binary.BigEndian.Uint64(msg.Frames[1]), batch
		}

		// Nothing is cached yet, so the first live message is a heartbeat.
		first, heartbeat := nextLive()
		Expect(heartbeat.Events).To(BeEmpty())
		Expect(heartbeat.PublisherID).To(HaveLen(publisherIDSize))
		Expect(*heartbeat.DataParallelRank).To(Equal(3))

		// follow applies the live batches from the first one on to full, up to one
		// that satisfies the condition.
		full, next := cacheView{}, first+1
		follow := func(last func(seq uint64) bool) {
			for stop := false; !stop; next++ {
				seq, batch := nextLive()
				ExpectWithOffset(1, seq).To(Equal(next))
				ExpectWithOffset(1, batch.PublisherID).To(Equal(heartbeat.PublisherID))
				full.apply(decodeStubBatch(batch.Events))
				stop = last(seq)
			}
		}
		// snapshot returns the sequence that a snapshot covers and its blocks.
		snapshot := func() (uint64, cacheView) {
			frames := RequestSnapshot(ctx, config.KVCache.KVSnapshotEndpoint)
			ExpectWithOffset(1, frames[1]).To(Equal(heartbeat.PublisherID))
			joined := cacheView{}
			for _, payload := range frames[2:] {
				var batch msgpackEventBatch
				ExpectWithOffset(1, msgpack.Unmarshal(payload, &batch)).To(Succeed())
				ExpectWithOffset(1, *batch.DataParallelRank).To(Equal(3))
				joined.apply(decodeStubBatch(batch.Events))
			}
			return binary.BigEndian.Uint64(frames[0]), joined
		}

		request("a", 1, 2, 3)
		request("b", 1, 4)
		var cut uint64
		var joined cacheView
		Eventually(func() cacheView {
			cut, joined = snapshot()
			return joined
		}, 5*time.Second).Should(HaveLen(4))
		follow(func(seq uint64) bool { return seq == cut })
		Expect(joined).To(Equal(full))

		// The request evicts 3 and 2, the least recently used blocks.
		request("c", 1, 5, 6)
		follow(func(uint64) bool { return len(full) == 4 && full[6] != blockView{} })
		Expect(full).NotTo(HaveKey(uint64(2)))
		Expect(full).NotTo(HaveKey(uint64(3)))
		cut, joined = snapshot()
		Expect(cut).To(BeNumerically(">=", next-1))
		Expect(joined).To(Equal(full))

		// The idle publisher goes on with heartbeats.
		follow(func(seq uint64) bool { return seq > cut })
		Expect(joined).To(Equal(full))

		cancel()
		Eventually(done, 3*time.Second).Should(BeClosed())
	})
})
