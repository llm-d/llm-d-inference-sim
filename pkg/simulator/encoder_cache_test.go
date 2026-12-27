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
	"fmt"
	"strconv"
	"sync"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

var _ = Describe("encoderCache", func() {
	start := time.Now()
	perEmbedding := func(embeddings int) time.Duration { return time.Duration(embeddings) * time.Millisecond }
	items := func(hashAndLength ...any) []endpoint.MMItem {
		var out []endpoint.MMItem
		for i := 0; i < len(hashAndLength); i += 2 {
			out = append(out, endpoint.MMItem{Hash: hashAndLength[i].(string), Length: hashAndLength[i+1].(int)})
		}
		return out
	}
	// wait returns the encode wait of a request that arrives at the given time after start.
	wait := func(c *encoderCache, after time.Duration, hashAndLength ...any) time.Duration {
		now := start.Add(after)
		return c.encode(items(hashAndLength...), now, perEmbedding).Sub(now)
	}

	It("charges a new item and not a repeated one", func() {
		c := newEncoderCache(100)
		Expect(wait(c, 0, "a", 16)).To(Equal(16 * time.Millisecond))
		Expect(wait(c, time.Second, "a", 16)).To(BeZero())
		Expect(wait(c, time.Second, "b", 16)).To(Equal(16 * time.Millisecond))
	})

	It("charges every item when the size is 0", func() {
		c := newEncoderCache(0)
		Expect(wait(c, 0, "a", 16)).To(Equal(16 * time.Millisecond))
		Expect(wait(c, time.Second, "a", 16)).To(Equal(16 * time.Millisecond))
	})

	It("adds up the new items of one request and charges a repeated hash once", func() {
		c := newEncoderCache(100)
		Expect(wait(c, 0, "a", 16, "b", 8, "a", 16)).To(Equal(24 * time.Millisecond))
		c = newEncoderCache(0)
		Expect(wait(c, 0, "a", 16, "b", 8, "a", 16)).To(Equal(24 * time.Millisecond))
	})

	It("lets a hit wait for the rest of an encode that is still running", func() {
		c := newEncoderCache(100)
		Expect(wait(c, 0, "a", 20)).To(Equal(20 * time.Millisecond))
		Expect(wait(c, 5*time.Millisecond, "a", 20)).To(Equal(15 * time.Millisecond))
		Expect(wait(c, 5*time.Millisecond, "a", 20, "b", 4)).To(Equal(15 * time.Millisecond))
		Expect(wait(c, 5*time.Millisecond, "a", 20, "c", 40)).To(Equal(40 * time.Millisecond))
		Expect(wait(c, 20*time.Millisecond, "a", 20)).To(BeZero())
	})

	It("evicts the entry used longest ago, not the one stored first", func() {
		c := newEncoderCache(32)
		wait(c, 0, "a", 16)
		wait(c, time.Second, "b", 16)
		wait(c, 2*time.Second, "a", 16)
		wait(c, 3*time.Second, "c", 16)
		Expect(wait(c, 4*time.Second, "a", 16)).To(BeZero())
		Expect(wait(c, 4*time.Second, "b", 16)).To(Equal(16 * time.Millisecond))
	})

	It("evicts only as many entries as the new item needs", func() {
		c := newEncoderCache(64)
		wait(c, 0, "a", 16, "b", 16, "c", 16, "d", 16)
		wait(c, time.Second, "e", 20)
		Expect(wait(c, 2*time.Second, "c", 16, "d", 16, "e", 20)).To(BeZero())
		Expect(wait(c, 2*time.Second, "a", 16)).To(Equal(16 * time.Millisecond))
	})

	It("keeps the last items of a request whose new items do not fit together", func() {
		c := newEncoderCache(32)
		Expect(wait(c, 0, "a", 16, "b", 16, "c", 16)).To(Equal(48 * time.Millisecond))
		Expect(wait(c, time.Second, "b", 16, "c", 16)).To(BeZero())
		Expect(wait(c, time.Second, "a", 16)).To(Equal(16 * time.Millisecond))
	})

	DescribeTable("does not charge a cached item that shares a request with new ones when the cache is full",
		func(request []any, charged int, kept []string) {
			c := newEncoderCache(32)
			wait(c, 0, "b", 16)
			wait(c, time.Second, "c", 16)
			Expect(wait(c, 2*time.Second, request...)).To(Equal(time.Duration(charged) * time.Millisecond))
			Expect(c.entries).To(HaveLen(len(kept)))
			for _, hash := range kept {
				Expect(c.entries).To(HaveKey(hash))
			}
		},
		Entry("new item first", []any{"a", 16, "b", 16}, 16, []string{"a", "b"}),
		Entry("cached item first", []any{"b", 16, "a", 16}, 16, []string{"a", "b"}),
		Entry("cached item after two new ones", []any{"a", 16, "d", 16, "b", 16}, 32, []string{"a", "d"}),
	)

	It("charges an item larger than the cache every time and evicts nothing for it", func() {
		c := newEncoderCache(32)
		wait(c, 0, "a", 16)
		Expect(wait(c, time.Second, "big", 33)).To(Equal(33 * time.Millisecond))
		Expect(wait(c, 2*time.Second, "big", 33)).To(Equal(33 * time.Millisecond))
		Expect(wait(c, 3*time.Second, "a", 16)).To(BeZero())
	})

	It("is empty after clear", func() {
		c := newEncoderCache(32)
		wait(c, 0, "a", 16)
		c.clear()
		Expect(wait(c, time.Second, "a", 16)).To(Equal(16 * time.Millisecond))
		Expect(c.used).To(Equal(16))
	})

	It("stays within its size under concurrent requests", func() {
		c := newEncoderCache(64)
		var wg sync.WaitGroup
		for i := range 16 {
			wg.Go(func() {
				for j := range 200 {
					c.encode(items(strconv.Itoa(i*j%23), 16, strconv.Itoa(j%7), 8), time.Now(), perEmbedding)
				}
			})
		}
		wg.Wait()

		size := 0
		for hash, elem := range c.entries {
			Expect(elem.Value.(*encoderCacheEntry).hash).To(Equal(hash))
			size += elem.Value.(*encoderCacheEntry).size
		}
		Expect(c.entries).To(HaveLen(c.lru.Len()))
		Expect(size).To(Equal(c.used))
		Expect(c.used).To(BeNumerically("<=", 64))
	})
})

var _ = Describe("encoder cache in request processing", func() {
	const encodeTime = 160 * time.Millisecond // 16 embeddings per image at 10ms
	newSim := func(extraArgs ...string) *Simulator {
		return newHandleRequestTestSim(context.Background(), 4, append([]string{"--mm-encoder-only",
			"--encoder-cache-size", "64", "--encode-time-per-token", "10ms"}, extraArgs...)...)
	}
	newRequest := func(url string) *endpoint.ChatCompletionsRequest {
		req := &endpoint.ChatCompletionsRequest{}
		Expect(req.Unmarshal([]byte(fmt.Sprintf(`{"model":"%s","max_tokens":1,"messages":[{"role":"user","content":[
			{"type":"image_url","image_url":{"url":"%s"}}]}]}`, common.TestModelName, url)))).To(Succeed())
		return req
	}
	process := func(sim *Simulator, ctx context.Context, req endpoint.Request) time.Duration {
		_, _, _, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		begin := time.Now()
		sim.processRequest(<-sim.newRequests.Channel)
		return time.Since(begin)
	}

	It("delays a new image and not a repeated one", func() {
		sim := newSim()
		Expect(process(sim, context.Background(), newRequest("http://a"))).To(BeNumerically(">=", encodeTime))
		Expect(process(sim, context.Background(), newRequest("http://a"))).To(BeNumerically("<", encodeTime/2))
		Expect(process(sim, context.Background(), newRequest("http://b"))).To(BeNumerically(">=", encodeTime))
	})

	It("encodes nothing for a request that is abandoned before its first token wait", func() {
		sim := newSim()
		ctx, cancel := context.WithCancel(context.Background())
		_, _, _, topErr, _ := sim.HandleRequest(ctx, newRequest("http://a"))
		Expect(topErr).To(BeNil())
		reqCtx := <-sim.newRequests.Channel
		respCtx, err := reqCtx.HandleRequest()
		Expect(err).To(BeNil())
		Expect(respCtx.MMItems()).To(HaveLen(1))
		cancel()
		Expect(sim.Context.simulateTTFT(respCtx, reqCtx.ResponseChannel().Done)).To(BeFalse())
		Expect(sim.Context.encoderCache.entries).To(BeEmpty())
	})

	It("encodes nothing for a request that ends with cache_threshold", func() {
		sim := newSim()
		req := newRequest("http://a")
		req.SetCacheThresholdFinishReason(true)
		Expect(process(sim, context.Background(), req)).To(BeNumerically("<", encodeTime/2))
		Expect(sim.Context.encoderCache.entries).To(BeEmpty())
	})

	It("lets a waiting request finish when the one that encodes is aborted", func() {
		sim := newSim()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		_, _, _, topErr, _ := sim.HandleRequest(ctx, newRequest("http://a"))
		Expect(topErr).To(BeNil())
		aborted := make(chan struct{})
		go func() {
			defer close(aborted)
			sim.processRequest(<-sim.newRequests.Channel)
		}()
		Eventually(func() int {
			sim.Context.encoderCache.mu.Lock()
			defer sim.Context.encoderCache.mu.Unlock()
			return len(sim.Context.encoderCache.entries)
		}).WithPolling(time.Millisecond).Should(Equal(1))
		cancel()
		Eventually(aborted).Should(BeClosed())

		elapsed := process(sim, context.Background(), newRequest("http://a"))
		Expect(elapsed).To(BeNumerically(">", 0))
		Expect(elapsed).To(BeNumerically("<=", encodeTime+encodeTime/2))
	})

	It("is emptied by sleep", func() {
		GinkgoT().Setenv("VLLM_SERVER_DEV_MODE", "1")
		sim := newSim("--enable-sleep-mode")
		process(sim, context.Background(), newRequest("http://a"))
		Expect(sim.Context.encoderCache.entries).To(HaveLen(1))
		Expect(sim.Context.Sleep()).To(BeTrue())
		Expect(sim.Context.encoderCache.entries).To(BeEmpty())
	})

	It("adds no encode time outside encoder-only mode", func() {
		sim := newHandleRequestTestSim(context.Background(), 4, "--encode-time-per-token", "10ms")
		Expect(sim.Context.encoderCache).To(BeNil())
		Expect(process(sim, context.Background(), newRequest("http://a"))).To(BeNumerically("<", encodeTime/2))
	})
})
