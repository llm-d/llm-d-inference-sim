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

package communication

import (
	"context"
	"io"
	"strings"
	"time"

	"github.com/go-logr/logr"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

var _ = Describe("SSE keep-alive comments", func() {
	const interval = 50 * time.Millisecond

	// stream runs a completion of two tokens, waits for the pauses before the
	// first and the last response, and returns the body the client reads.
	stream := func(keepAlive, beforeFirst, beforeLast time.Duration) string {
		GinkgoHelper()
		ctx := context.Background()
		sim := newRunningSim(ctx)
		req := &endpoint.TextCompletionsParsedRequest{}
		req.RequestID = "idle-stream"
		req.Model = common.TestModelName
		req.Prompt = []api.PromptInput{{Text: "one two"}}
		req.Stream = true
		numChoices, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		var responses []*endpoint.ResponseInfo
		for response := range respChan.Channel {
			responses = append(responses, response)
		}
		Expect(len(responses)).To(BeNumerically(">", 1))

		slow := common.Channel[*endpoint.ResponseInfo]{Channel: make(chan *endpoint.ResponseInfo), Name: "slow"}
		go func() {
			defer close(slow.Channel)
			time.Sleep(beforeFirst)
			for i, response := range responses {
				if i == len(responses)-1 {
					time.Sleep(beforeLast)
				}
				slow.Channel <- response
			}
		}()

		c := &Communication{logger: logr.Discard(), transport: fakeTransport{}, sseKeepAlive: keepAlive}
		httpCtx := &fasthttp.RequestCtx{}
		httpCtx.Init2(nil, nil, false)
		handedOff := c.handleStream(httpCtx, slow, &textComplHTTPRespBuilder{transport: c.transport}, numChoices, nil, func() {})
		Expect(handedOff).To(BeTrue())
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
		body, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		return string(body)
	}

	It("sends one each interval before the first token and between tokens", func() {
		body := stream(interval, 5*interval/2, 3*interval/2)
		Expect(strings.Count(body, sseKeepAliveComment)).To(Equal(3))
		Expect(body).To(HavePrefix(sseKeepAliveComment + sseKeepAliveComment + "data: "))
		Expect(body).To(HaveSuffix("data: [DONE]\n\n"))
	})

	DescribeTable("sends none",
		func(keepAlive, pause time.Duration) {
			Expect(stream(keepAlive, pause, pause)).NotTo(ContainSubstring("keep-alive"))
		},
		Entry("when they are off", time.Duration(0), 2*interval),
		Entry("while the stream is busy", 20*interval, time.Duration(0)),
	)

	It("answers a request that fails after a comment in band", func() {
		failed := common.Channel[*endpoint.ResponseInfo]{Channel: make(chan *endpoint.ResponseInfo), Name: "failed"}
		go func() {
			time.Sleep(3 * interval / 2)
			err := api.NewError("queue is full", fasthttp.StatusTooManyRequests, nil)
			failed.Channel <- &endpoint.ResponseInfo{Err: &err}
		}()
		c := &Communication{logger: logr.Discard(), transport: fakeTransport{}, sseKeepAlive: interval}
		httpCtx := &fasthttp.RequestCtx{}
		httpCtx.Init2(nil, nil, false)
		handedOff := c.handleStream(httpCtx, failed, &textComplHTTPRespBuilder{transport: c.transport}, 1, nil, func() {})
		Expect(handedOff).To(BeTrue())
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
		body, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		Expect(string(body)).To(HavePrefix(sseKeepAliveComment + "data: "))
		Expect(string(body)).To(ContainSubstring("queue is full"))
	})
})
