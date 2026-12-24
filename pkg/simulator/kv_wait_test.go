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
	"strings"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
)

var _ = Describe("processRequest with a full KV cache", func() {
	// blocksPrompt returns a prompt of n blocks of 8 tokens. Prompts with
	// different prefixes share no blocks.
	blocksPrompt := func(prefix string, n int) string {
		var b strings.Builder
		for i := range 8 * n {
			fmt.Fprintf(&b, "%s%d ", prefix, i)
		}
		return b.String()
	}

	submit := func(ctx context.Context, sim *Simulator, id, prompt string) (endpoint.RequestContext,
		*common.Channel[*endpoint.ResponseInfo]) {
		req := newTextCompletionsRequestWithChoices(id, 1)
		req.Prompt = []api.PromptInput{{Text: prompt}}
		_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		return <-sim.newRequests.Channel, respChan
	}

	expectCompleted := func(respChan *common.Channel[*endpoint.ResponseInfo]) {
		var last *endpoint.ResponseInfo
		for response := range respChan.Channel {
			Expect(response.Err).To(BeNil())
			last = response
		}
		Expect(last).NotTo(BeNil())
		Expect(last.Status).To(Equal(endpoint.ResponseEndOfTokens))
	}

	var sim *Simulator
	var bus *metrics.MetricsBus
	var running endpoint.RequestContext

	BeforeEach(func() {
		GinkgoT().Setenv("POD_IP", "localhost")
		sim = newHandleRequestTestSim(context.Background(), 1,
			"--enable-kvcache", "--kv-cache-size", "4", "--block-size", "8")
		bus = useUnreadMetricsBus(sim)

		// The running request holds 3 of the 4 blocks.
		running, _ = submit(context.Background(), sim, "running", blocksPrompt("a", 3))
		_, err := running.HandleRequest()
		Expect(err).To(BeNil())
	})

	It("waits for blocks as a waiting request and completes once a running request frees them", func() {
		waiting, respChan := submit(context.Background(), sim, "waiting", blocksPrompt("b", 2))
		go sim.processRequest(waiting)

		Eventually(bus.RequestQueued.Channel).Should(HaveLen(1))
		Consistently(respChan.Channel).WithTimeout(100 * time.Millisecond).ShouldNot(Receive())
		Expect(bus.RequestDequeued.Channel).To(BeEmpty())
		Expect(sim.Context.nRunningReqs.Load()).To(Equal(int64(1)))

		running.KVCacheOnRequestEnd()
		expectCompleted(respChan)
		Expect(bus.RequestDequeued.Channel).To(HaveLen(1))
		var succeeded metrics.RequestSucceeded
		Expect(bus.RequestSucceeded.Channel).To(Receive(&succeeded))
		Expect(succeeded.QueueTime).To(BeNumerically(">=", 0.1))
		Expect(succeeded.InferenceTime).To(BeNumerically("<", succeeded.QueueTime))
	})

	It("fails a request larger than the whole cache without waiting", func() {
		tooLarge, respChan := submit(context.Background(), sim, "too-large", blocksPrompt("b", 5))
		sim.processRequest(tooLarge)

		var response *endpoint.ResponseInfo
		Expect(respChan.Channel).To(Receive(&response))
		Expect(response.Err).NotTo(BeNil())
		Expect(response.Err.Code).To(Equal(fasthttp.StatusInternalServerError))
		Expect(bus.RequestQueued.Channel).To(BeEmpty())
	})

	It("lets the next waiting request start once an earlier one is abandoned", func() {
		ctx, cancel := context.WithCancel(context.Background())
		abandoned, abandonedChan := submit(ctx, sim, "abandoned", blocksPrompt("b", 2))
		go sim.processRequest(abandoned)
		Eventually(bus.RequestQueued.Channel).Should(HaveLen(1))

		// Its one block is free, but it waits behind the earlier request.
		next, nextChan := submit(context.Background(), sim, "next", blocksPrompt("c", 1))
		go sim.processRequest(next)
		Eventually(bus.RequestQueued.Channel).Should(HaveLen(2))
		Consistently(nextChan.Channel).WithTimeout(100 * time.Millisecond).ShouldNot(Receive())

		cancel()
		expectCompleted(nextChan)
		Eventually(abandonedChan.Channel).Should(BeClosed())
		Expect(bus.RequestDequeued.Channel).To(HaveLen(2))
		Expect(bus.RequestRunning.Channel).To(HaveLen(2))
		Expect(bus.RequestFailed.Channel).To(BeEmpty())
	})
})
