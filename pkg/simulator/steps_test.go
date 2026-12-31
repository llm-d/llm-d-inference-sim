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
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// stepRequest is a request as far as engineSteps knows it.
type stepRequest struct {
	endpoint.RequestContext
	req  endpoint.Request
	gone chan struct{}
}

func (r *stepRequest) Request() endpoint.Request { return r.req }

func (r *stepRequest) ResponseChannel() common.Channel[*endpoint.ResponseInfo] {
	return common.Channel[*endpoint.ResponseInfo]{Done: r.gone}
}

var _ = Describe("engineSteps", func() {
	const maxTokens = 512
	var steps engineSteps

	newRequest := func() *stepRequest {
		return &stepRequest{req: &endpoint.TextCompletionsRequest{}, gone: make(chan struct{})}
	}
	// start admits a request with the given prompt tokens and lets it join. running
	// includes it.
	start := func(tokens, running int) *prefill {
		p := &prefill{reqCtx: newRequest(), tokens: tokens, done: make(chan struct{})}
		steps.admit(&worker{}, p.reqCtx)
		steps.join(p, running)
		return p
	}

	BeforeEach(func() {
		steps = newEngineSteps(&common.Configuration{MaxNumBatchedTokens: maxTokens, MaxNumSeqs: 32,
			StepTimes: common.StepTimes{{Tokens: 1, Time: time.Hour}, {Tokens: maxTokens, Time: 2 * time.Hour}}})
	})

	It("splits a long prompt over steps and admits a request to the step that has room", func() {
		long := start(3000, 1)
		for range 5 {
			Expect(long.chunk).To(Equal(maxTokens))
			Expect(steps.canAdmit()).To(BeFalse())
			steps.next(1)
		}
		Expect(long.chunk).To(Equal(440))
		Expect(steps.canAdmit()).To(BeTrue())

		short := start(1, 2)
		Expect(steps.tokens).To(Equal(441))
		Expect(long.done).NotTo(BeClosed())
		Expect(short.done).NotTo(BeClosed())

		steps.next(2)
		Expect(long.done).To(BeClosed())
		Expect(short.done).To(BeClosed())
		Expect(steps.end).To(BeNil())
		Expect(steps.canAdmit()).To(BeTrue())
	})

	It("gives each generating request one token before the prompts", func() {
		first := start(600, 13)
		Expect(first.chunk).To(Equal(500))
		steps.next(13)
		Expect(first.chunk).To(Equal(100))
		second := start(1000, 14)
		Expect(second.chunk).To(Equal(400))

		// the first request generates now
		steps.next(14)
		Expect(second.chunk).To(Equal(499))
	})

	It("admits no request to a step that is already running, even if it has room", func() {
		start(600, 1)
		steps.next(1)
		Expect(steps.tokens).To(Equal(88))
		Expect(steps.canAdmit()).To(BeTrue())
		steps.close()
		Expect(steps.canAdmit()).To(BeFalse())
		steps.next(1)
		Expect(steps.canAdmit()).To(BeTrue())
	})

	It("lengthens a step for the request that joins it", func() {
		start(1, 1)
		stepStart := steps.start
		start(maxTokens-1, 2)
		Expect(steps.start).To(Equal(stepStart))
		Expect(steps.times.At(steps.tokens)).To(Equal(2 * time.Hour))
	})

	It("admits no other request until the last one has joined or ended", func() {
		w := &worker{}
		steps.admit(w, newRequest())
		Expect(steps.canAdmit()).To(BeFalse())
		steps.release(&worker{})
		Expect(steps.canAdmit()).To(BeFalse())
		steps.release(w)
		Expect(steps.canAdmit()).To(BeTrue())
	})

	It("does not wait for a request that is prefilled remotely", func() {
		reqCtx := newRequest()
		req := &endpoint.TextCompletionsRequest{}
		req.KVParams = &api.KVTransferParams{DoRemotePrefill: true}
		reqCtx.req = req
		steps.admit(&worker{}, reqCtx)
		Expect(steps.canAdmit()).To(BeTrue())
	})

	It("drops a prompt whose response is abandoned when the step ends", func() {
		abandoned := start(3000, 1)
		close(abandoned.reqCtx.(*stepRequest).gone)
		steps.next(1)
		Expect(abandoned.done).NotTo(BeClosed())
		Expect(steps.prefills).To(BeEmpty())
		Expect(steps.end).To(BeNil())
	})

	DescribeTable("admits every request without steps", func(cfg *common.Configuration) {
		steps = newEngineSteps(cfg)
		steps.admit(&worker{}, newRequest())
		Expect(steps.canAdmit()).To(BeTrue())
	},
		Entry("no budget", &common.Configuration{}),
		Entry("encoder-only mode", &common.Configuration{MaxNumBatchedTokens: maxTokens, MMEncoderOnly: true}),
	)
})
