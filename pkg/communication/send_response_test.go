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
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/go-logr/logr/funcr"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/simulator"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// stubEngine is the engine these tests wire into the simulator. The metrics
// stub covers everything but the KV-event encoder, which pkg/metrics cannot
// supply without importing pkg/kvcache and closing an import cycle.
type stubEngine struct {
	metrics.StubAdapter
}

// NewKVEventEncoder is never called: these tests leave the KV cache disabled,
// and the simulator only builds an encoder when it is enabled.
func (stubEngine) NewKVEventEncoder(_ common.Configuration) (kvcache.EventEncoder, error) {
	return nil, nil
}

func (stubEngine) NewRequestTracer(common.Configuration) (tracing.RequestTracer, error) {
	return nil, nil
}

func (stubEngine) NewFakeMetrics() common.FakeMetrics { return nil }

func (stubEngine) QueueFullStatus() int { return fasthttp.StatusTooManyRequests }

func (stubEngine) QueuesKVTransfer() bool { return true }

func (stubEngine) EmbeddingInputLimit(_ *api.EmbeddingRequest, _ int) (func(int, bool) (int, *api.Error), *api.Error) {
	return func(tokenCount int, _ bool) (int, *api.Error) { return tokenCount, nil }, nil
}

// newRunningSim builds and starts a real Simulator (echo mode), so
// HandleRequest produces genuine ResponseInfo entries -- including real,
// non-nil RespCtx values -- via the actual worker pool. Built directly via
// common.NewConfig rather than command-line parsing, since pkg/communication
// cannot import pkg/engine/vllm (which itself imports pkg/communication).
func newRunningSim(ctx context.Context) *simulator.Simulator {
	config := common.NewConfig()
	config.Model = common.TestModelName
	config.Mode = common.ModeEcho
	config.ServedModelNames = []string{config.Model}
	config.DisplayModelName = config.Model

	sim, err := simulator.New(klog.Background())
	Expect(err).NotTo(HaveOccurred())
	sim.Context.SetConfig(config)
	sim.Context.Tokenizer = tokenizer.NewSimpleTokenizer()
	sim.Context.Engine = stubEngine{}

	Expect(sim.InitializeSim(ctx)).To(Succeed())
	return sim
}

var _ = Describe("sendNonStream missing-choice guard", func() {
	It("returns a 500 instead of building a response with a nil respCtx when a choice never receives any entry", func() {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		req := &endpoint.TextCompletionsParsedRequest{}
		req.RequestID = "multi"
		req.Model = common.TestModelName
		req.Prompt = []api.PromptInput{{Text: "hi"}}
		n := 2
		req.N = &n

		numChoices, isStream, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		Expect(numChoices).To(Equal(2))
		Expect(isStream).To(BeFalse())

		// Relay every real entry for choice 0 into a fresh channel, but drop every
		// entry for choice 1 -- simulating a choice whose respCtx never arrived --
		// then close it once the real channel closes (both choices have completed).
		filtered := common.Channel[*endpoint.ResponseInfo]{
			Channel: make(chan *endpoint.ResponseInfo, 100),
			Name:    "filtered",
		}
		for response := range respChan.Channel {
			if response.ChoiceIdx == 1 {
				continue
			}
			filtered.Channel <- response
		}
		close(filtered.Channel)

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		c.sendNonStream(httpCtx, filtered, nil, numChoices)

		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusInternalServerError))
		Expect(string(httpCtx.Response.Body())).To(ContainSubstring("no tokens for choice index: 1"))
	})
})

// The missing-choice guard ends the stream with an error frame, confirming the
// streaming goroutine returns via that check instead of calling
// rc.FinishReason() on a nil ResponseContext, which would panic it (and, since
// nothing recovers a goroutine panic, crash the whole process).
var _ = Describe("sendStream missing-choice guard", func() {
	It("streams an error instead of panicking when a choice never receives any entry", func() {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		req := &endpoint.TextCompletionsParsedRequest{}
		req.RequestID = "multi-stream"
		req.Model = common.TestModelName
		req.Prompt = []api.PromptInput{{Text: "hi"}}
		req.Stream = true
		n := 2
		req.N = &n

		numChoices, isStream, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		Expect(numChoices).To(Equal(2))
		Expect(isStream).To(BeTrue())

		// Mirror handleStream: peek the first response before committing to a
		// stream. Drop every remaining entry for whichever choice "first" is NOT,
		// so that choice ends up with zero entries -- simulating a choice whose
		// respCtx never arrived -- while the other choice streams normally.
		first := <-respChan.Channel
		Expect(first).NotTo(BeNil())
		missingChoice := 1 - first.ChoiceIdx

		filtered := common.Channel[*endpoint.ResponseInfo]{
			Channel: make(chan *endpoint.ResponseInfo, 100),
			Name:    "filtered",
		}
		for response := range respChan.Channel {
			if response.ChoiceIdx == missingChoice {
				continue
			}
			filtered.Channel <- response
		}
		close(filtered.Channel)

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		httpCtx.SetStatusCode(fasthttp.StatusOK)
		httpCtx.SetContentType("text/event-stream")

		c.sendStream(httpCtx, filtered, &textComplHTTPRespBuilder{transport: c.transport}, numChoices, first, nil, func() {})

		body, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		Expect(string(body)).To(ContainSubstring(fmt.Sprintf("no tokens for choice index: %d", missingChoice)))
		Expect(string(body)).To(ContainSubstring("[DONE]"))
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
	})
})

// When the client disconnects, fasthttp closes the body stream and recycles ctx
// for another request, so the stream goroutine must not touch ctx after a
// failed write.
var _ = Describe("sendStream client disconnect", func() {
	It("leaves ctx untouched and calls abort when writing to the stream fails", func() {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		req := &endpoint.TextCompletionsParsedRequest{}
		req.RequestID = "disconnect-stream"
		req.Model = common.TestModelName
		req.Prompt = []api.PromptInput{{Text: "hi"}}
		req.Stream = true

		numChoices, isStream, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		Expect(isStream).To(BeTrue())

		first := <-respChan.Channel
		Expect(first).NotTo(BeNil())
		// Buffer the remaining entries so the simulator never blocks on a stream
		// that stops reading.
		buffered := common.Channel[*endpoint.ResponseInfo]{
			Channel: make(chan *endpoint.ResponseInfo, 100),
			Name:    "buffered",
		}
		for response := range respChan.Channel {
			buffered.Channel <- response
		}
		close(buffered.Channel)

		var logMu sync.Mutex
		var logs strings.Builder
		logger := funcr.New(func(_, args string) {
			logMu.Lock()
			defer logMu.Unlock()
			logs.WriteString(args + "\n")
		}, funcr.Options{})

		c := &Communication{logger: logger, transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		httpCtx.SetStatusCode(fasthttp.StatusOK)
		httpCtx.SetContentType("text/event-stream")

		aborted := make(chan struct{})
		c.sendStream(httpCtx, buffered, &textComplHTTPRespBuilder{transport: c.transport}, numChoices, first, nil,
			func() { close(aborted) })

		// The goroutine is blocked writing the first chunk into the pipe, since
		// nothing reads it. Closing the read end fails that write, as a client
		// disconnect does.
		bodyStream, ok := httpCtx.Response.BodyStream().(io.Closer)
		Expect(ok).To(BeTrue())
		Expect(bodyStream.Close()).To(Succeed())

		Eventually(func() string {
			logMu.Lock()
			defer logMu.Unlock()
			return logs.String()
		}, "1s").Should(ContainSubstring("closed pipe"))
		Eventually(aborted).Should(BeClosed())

		Consistently(func() int {
			return httpCtx.Response.StatusCode()
		}, "200ms").Should(Equal(fasthttp.StatusOK))
		Expect(string(httpCtx.Response.Header.ContentType())).To(Equal("text/event-stream"))
	})
})

// A sub-request error ends the stream while its siblings may still be
// producing, so the stream goroutine aborts without waiting for the channel to
// close.
var _ = Describe("sendStream sub-request error", func() {
	It("ends the stream and calls abort while the channel is still open", func() {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		req := &endpoint.TextCompletionsParsedRequest{}
		req.RequestID = "error-stream"
		req.Model = common.TestModelName
		req.Prompt = []api.PromptInput{{Text: "hi"}}
		req.Stream = true

		numChoices, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		first := <-respChan.Channel
		Expect(first).NotTo(BeNil())

		// Never closed: a sibling sub-request is still running.
		pending := common.Channel[*endpoint.ResponseInfo]{
			Channel: make(chan *endpoint.ResponseInfo, 1),
			Name:    "pending",
		}
		subReqErr := api.NewError("sub-request failed", fasthttp.StatusBadRequest, nil)
		pending.Channel <- &endpoint.ResponseInfo{Err: &subReqErr}

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		aborted := make(chan struct{})
		c.sendStream(httpCtx, pending, &textComplHTTPRespBuilder{transport: c.transport}, numChoices, first, nil,
			func() { close(aborted) })

		body, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		Expect(string(body)).To(ContainSubstring("sub-request failed"))
		Expect(string(body)).To(ContainSubstring("[DONE]"))
		Expect(aborted).To(BeClosed())
	})
})

// streamErrorRecorder answers StreamErrorInBand with inBand and records what it
// was asked.
type streamErrorRecorder struct {
	fakeTransport
	inBand bool
	asked  int
	code   int
	route  api.ErrorRoute
}

func (r *streamErrorRecorder) StreamErrorInBand(err api.Error, route api.ErrorRoute) bool {
	r.asked++
	r.code, r.route = err.Code, route
	return r.inBand
}

// A streaming request whose first response is an error gets that error's
// status, unless the engine reports it as a frame of a 200 stream.
var _ = Describe("handleStream first-response error", func() {
	queueFull := api.NewError("waiting requests queue is full", fasthttp.StatusServiceUnavailable, nil)
	failed := func() common.Channel[*endpoint.ResponseInfo] {
		channel := common.Channel[*endpoint.ResponseInfo]{
			Channel: make(chan *endpoint.ResponseInfo, 1),
			Name:    "failed",
		}
		channel.Channel <- &endpoint.ResponseInfo{Err: &queueFull}
		return channel
	}

	It("asks the engine about the error and its route, and answers with the error's status", func() {
		transport := &streamErrorRecorder{}
		c := &Communication{logger: klog.Background(), transport: transport}
		httpCtx := &fasthttp.RequestCtx{}
		httpCtx.Request.SetRequestURI("/v1/messages")
		handedOff := c.handleStream(httpCtx, failed(), &textComplHTTPRespBuilder{transport: transport}, 1, nil, func() {})

		Expect(transport.asked).To(Equal(1))
		Expect(transport.code).To(Equal(fasthttp.StatusServiceUnavailable))
		Expect(transport.route).To(Equal(api.ErrorRouteMessages))
		Expect(handedOff).To(BeFalse())
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusServiceUnavailable))
		Expect(string(httpCtx.Response.Header.ContentType())).To(Equal("application/json"))
		Expect(string(httpCtx.Response.Body())).To(ContainSubstring("waiting requests queue is full"))
	})

	It("streams the error as the only frame when the engine reports it in band", func() {
		transport := &streamErrorRecorder{inBand: true}
		c := &Communication{logger: klog.Background(), transport: transport}
		httpCtx := newCompletionsRequestCtx("")
		aborted := make(chan struct{})
		var abortOnce sync.Once
		handedOff := c.handleStream(httpCtx, failed(), &textComplHTTPRespBuilder{transport: transport}, 1, nil,
			func() { abortOnce.Do(func() { close(aborted) }) })

		// The other sub-requests are stopped before the client reads anything.
		Expect(aborted).To(BeClosed())
		Expect(transport.route).To(Equal(api.ErrorRouteDefault))
		Expect(handedOff).To(BeTrue())
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
		Expect(string(httpCtx.Response.Header.ContentType())).To(Equal("text/event-stream"))
		body, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		frames := strings.Split(strings.TrimSpace(string(body)), "\n\n")
		Expect(frames).To(HaveLen(2), "body: %s", string(body))
		Expect(frames[0]).To(ContainSubstring("waiting requests queue is full"))
		Expect(frames[1]).To(Equal("data: [DONE]"))
	})

	DescribeTable("gives back the X-Stream-Failure value of the failed request",
		func(inBand bool, value string) {
			transport := &streamErrorRecorder{inBand: inBand}
			c := &Communication{logger: klog.Background(), transport: transport}
			req := &api.ChatCompletionsRequest{}
			Expect(applyStreamFailureHeader(req, value)).To(BeNil())
			httpCtx := newCompletionsRequestCtx("")
			if c.handleStream(httpCtx, failed(), &textComplHTTPRespBuilder{transport: transport}, 1,
				req.StreamFailure(), func() {}) {
				_, err := io.ReadAll(httpCtx.Response.BodyStream())
				Expect(err).NotTo(HaveOccurred())
			}

			retry := &api.ChatCompletionsRequest{}
			Expect(applyStreamFailureHeader(retry, value)).To(BeNil())
			Expect(retry.StreamFailure()).NotTo(BeNil())
		},
		Entry("with an error status", false, "abort;after=2;id=unit-first-error-status"),
		Entry("with an error frame", true, "abort;after=2;id=unit-first-error-frame"),
	)
})

// The choices of one request can end with different finish reasons: under a
// cache hit threshold, a later choice can hit the blocks an earlier one
// allocated. The stream must then decide cache_threshold per choice.
var _ = Describe("sendStream cache_threshold choice", func() {
	It("emits its finish chunk when another choice streams first", func() {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		newStreamReq := func(id string, cacheThreshold bool) *endpoint.TextCompletionsParsedRequest {
			req := &endpoint.TextCompletionsParsedRequest{}
			req.RequestID = id
			req.Model = common.TestModelName
			req.Prompt = []api.PromptInput{{Text: "hi"}}
			req.Stream = true
			req.SetCacheThresholdFinishReason(cacheThreshold)
			return req
		}

		// Choice 0 streams tokens and choice 1 ends with cache_threshold, in that order.
		merged := common.Channel[*endpoint.ResponseInfo]{
			Channel: make(chan *endpoint.ResponseInfo, 100),
			Name:    "merged",
		}
		for choiceIdx, cacheThreshold := range []bool{false, true} {
			_, _, respChan, topErr, _ := sim.HandleRequest(ctx, newStreamReq(fmt.Sprintf("mixed-%d", choiceIdx), cacheThreshold))
			Expect(topErr).To(BeNil())
			for response := range respChan.Channel {
				response.ChoiceIdx = choiceIdx
				merged.Channel <- response
			}
		}
		close(merged.Channel)
		first := <-merged.Channel

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		c.sendStream(httpCtx, merged, &textComplHTTPRespBuilder{transport: c.transport}, 2, first, nil, func() {})

		body, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		Expect(string(body)).To(ContainSubstring(`"index":1,"finish_reason":"cache_threshold"`))
		Expect(string(body)).NotTo(ContainSubstring(`"error"`))
		Expect(string(body)).To(ContainSubstring("[DONE]"))
	})
})

var _ = Describe("sendStream empty response", func() {
	stream := func(req endpoint.Request, body string, respBuilder responseBuilder) string {
		ctx := context.Background()
		sim := newRunningSim(ctx)
		Expect(req.Unmarshal([]byte(body))).To(Succeed())
		req.SetRequestID("empty")
		numChoices, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		first := <-respChan.Channel

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		c.sendStream(httpCtx, *respChan, respBuilder, numChoices, first, nil, func() {})

		out, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		Expect(string(out)).NotTo(ContainSubstring(`"error"`))
		return string(out)
	}
	expectInOrder := func(out string, frames ...string) {
		rest := out
		for _, frame := range frames {
			i := strings.Index(rest, frame)
			Expect(i).To(BeNumerically(">=", 0), "%q missing or out of order in:\n%s", frame, out)
			rest = rest[i+len(frame):]
		}
	}

	It("opens and finishes a chat choice", func() {
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":""}],"stream":true,"stream_options":{"include_usage":true}}`,
			common.TestModelName)
		out := stream(&endpoint.ChatCompletionsRequest{}, body, &chatComplHTTPRespBuilder{transport: fakeTransport{}})
		expectInOrder(out, `"role":"assistant"`, `"index":0,"finish_reason":"stop"`, `"usage":{"prompt_tokens"`, "data: [DONE]")
	})

	It("opens and closes a Messages content block", func() {
		body := fmt.Sprintf(`{"model":%q,"max_tokens":5,"messages":[{"role":"user","content":[{"type":"text","text":""}]}],"stream":true}`,
			common.TestModelName)
		out := stream(&endpoint.MessagesRequest{}, body, &messagesHTTPRespBuilder{transport: fakeTransport{}})
		expectInOrder(out, "event: message_start", "event: content_block_start", "event: content_block_stop",
			"event: message_delta", `"stop_reason":"end_turn"`, "event: message_stop")
	})

	It("opens and closes a Responses output item", func() {
		body := fmt.Sprintf(`{"model":%q,"input":[{"role":"user","content":""}],"stream":true}`, common.TestModelName)
		out := stream(&endpoint.ResponsesRequest{}, body, &responsesHTTPRespBuilder{transport: fakeTransport{}})
		expectInOrder(out, "event: response.created", "event: response.in_progress", "event: response.output_item.added",
			"event: response.content_part.added", "event: response.output_text.done", "event: response.content_part.done",
			"event: response.output_item.done", "event: response.completed")
	})

	It("sends the finish reason of a generate output", func() {
		body := fmt.Sprintf(`{"model":%q,"token_ids":[],"sampling_params":{"max_tokens":5},"stream":true}`, common.TestModelName)
		out := stream(&endpoint.GenerateRequest{}, body, &generateHTTPRespBuilder{})
		expectInOrder(out, `"finish_reason":"stop"`, "data: [DONE]")
	})
})

// The choices of one request can end with different finish reasons. The last
// chunk of each streamed choice must carry that choice's own reason, not the
// reason of the choice that responded first.
var _ = Describe("sendStream finish_reason per choice", func() {
	DescribeTable("puts each choice's own finish_reason in its last chunk",
		func(body string, newReq func() endpoint.Request, builder responseBuilder) {
			ctx := context.Background()
			sim := newRunningSim(ctx)

			// Choice 0 is capped by max_tokens and streams first, choice 1 is not.
			merged := common.Channel[*endpoint.ResponseInfo]{
				Channel: make(chan *endpoint.ResponseInfo, 100),
				Name:    "merged",
			}
			for choiceIdx, maxTokens := range []string{`,"max_tokens":1`, ""} {
				req := newReq()
				Expect(req.Unmarshal([]byte(fmt.Sprintf(body, common.TestModelName, maxTokens)))).To(Succeed())
				req.SetRequestID(fmt.Sprintf("finish-%d", choiceIdx))
				_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
				Expect(topErr).To(BeNil())
				for response := range respChan.Channel {
					response.ChoiceIdx = choiceIdx
					merged.Channel <- response
				}
			}
			close(merged.Channel)
			first := <-merged.Channel

			c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
			httpCtx := &fasthttp.RequestCtx{}
			c.sendStream(httpCtx, merged, builder, 2, first, nil, func() {})

			out, err := io.ReadAll(httpCtx.Response.BodyStream())
			Expect(err).NotTo(HaveOccurred())
			Expect(string(out)).To(ContainSubstring(`"index":0,"finish_reason":"length"`))
			Expect(string(out)).To(ContainSubstring(`"index":1,"finish_reason":"stop"`))
			Expect(string(out)).To(ContainSubstring("[DONE]"))
		},
		Entry("for text completions",
			`{"model":%q,"prompt":"hello there my friend","stream":true%s}`,
			func() endpoint.Request { return &endpoint.TextCompletionsParsedRequest{} },
			&textComplHTTPRespBuilder{transport: fakeTransport{}}),
		Entry("for chat completions",
			`{"model":%q,"messages":[{"role":"user","content":"hello there my friend"}],"stream":true%s}`,
			func() endpoint.Request { return &endpoint.ChatCompletionsRequest{} },
			&chatComplHTTPRespBuilder{transport: fakeTransport{}}),
	)

	It("ends a tool-call choice with tool_calls when a text choice streams first", func() {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		// Choice 0 answers in text and streams first, choice 1 calls a tool.
		tools := `[{"type":"function","function":{"name":"get_weather","parameters":` +
			`{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}]`
		merged := common.Channel[*endpoint.ResponseInfo]{
			Channel: make(chan *endpoint.ResponseInfo, 100),
			Name:    "merged",
		}
		for choiceIdx, toolChoice := range []string{"none", "required"} {
			req := &endpoint.ChatCompletionsRequest{}
			body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello there my friend"}],`+
				`"stream":true,"tools":%s,"tool_choice":%q}`, common.TestModelName, tools, toolChoice)
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			req.SetRequestID(fmt.Sprintf("tools-%d", choiceIdx))
			_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
			Expect(topErr).To(BeNil())
			for response := range respChan.Channel {
				response.ChoiceIdx = choiceIdx
				merged.Channel <- response
			}
		}
		close(merged.Channel)
		first := <-merged.Channel

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		c.sendStream(httpCtx, merged, &chatComplHTTPRespBuilder{transport: fakeTransport{}}, 2, first, nil, func() {})

		out, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		Expect(string(out)).To(ContainSubstring(`"index":0,"finish_reason":"stop"`))
		Expect(string(out)).To(ContainSubstring(`"tool_calls":[`))
		Expect(string(out)).To(ContainSubstring(`"finish_reason":"tool_calls"`))
		Expect(string(out)).To(ContainSubstring("[DONE]"))
	})

	DescribeTable("takes a tool-call choice's finish reason from the engine",
		func(stream bool, toolChoice string, expected string) {
			ctx := context.Background()
			sim := newRunningSim(ctx)

			tools := `[{"type":"function","function":{"name":"get_weather","parameters":` +
				`{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}]`
			req := &endpoint.ChatCompletionsRequest{}
			body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"hello there my friend"}],`+
				`"stream":%t,"tools":%s,"tool_choice":%s}`, common.TestModelName, stream, tools, toolChoice)
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			req.SetRequestID("named-tool")
			numChoices, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
			Expect(topErr).To(BeNil())

			transport := namedToolStopTransport{}
			c := &Communication{logger: klog.Background(), transport: transport}
			builder := &chatComplHTTPRespBuilder{transport: transport}
			httpCtx := &fasthttp.RequestCtx{}
			var out []byte
			if stream {
				first := <-respChan.Channel
				c.sendStream(httpCtx, *respChan, builder, numChoices, first, nil, func() {})
				var err error
				out, err = io.ReadAll(httpCtx.Response.BodyStream())
				Expect(err).NotTo(HaveOccurred())
			} else {
				c.sendNonStream(httpCtx, *respChan, builder, numChoices)
				out = httpCtx.Response.Body()
			}
			Expect(string(out)).To(ContainSubstring(`"tool_calls":[`))
			Expect(strings.Count(string(out), `"finish_reason":"`)).To(Equal(1), string(out))
			Expect(string(out)).To(ContainSubstring(`"finish_reason":"`+expected+`"`), string(out))
		},
		Entry("named tool", false, `{"type":"function","function":{"name":"get_weather"}}`, common.StopFinishReason),
		Entry("named tool, streaming", true, `{"type":"function","function":{"name":"get_weather"}}`,
			common.StopFinishReason),
		Entry("required", false, `"required"`, common.ToolsFinishReason),
		Entry("required, streaming", true, `"required"`, common.ToolsFinishReason),
	)
})

// namedToolStopTransport ends a call to a tool named in tool_choice with stop.
type namedToolStopTransport struct {
	fakeTransport
}

func (namedToolStopTransport) ChatToolCallsFinishReason(named bool) string {
	if named {
		return common.StopFinishReason
	}
	return common.ToolsFinishReason
}

var _ = Describe("sendStream responses events", func() {
	DescribeTable("serializes sequence numbers, indexes and required fields", func(includeLogprobs bool) {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		req := &endpoint.ResponsesRequest{}
		body := fmt.Sprintf(`{"model":%q,"input":"hello there my friend","stream":true`, common.TestModelName)
		if includeLogprobs {
			body += `,"include":["message.output_text.logprobs"],"top_logprobs":2`
		}
		Expect(req.Unmarshal([]byte(body + "}"))).To(Succeed())
		req.SetRequestID("seq")
		_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		first := <-respChan.Channel

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		c.sendStream(httpCtx, *respChan, &responsesHTTPRespBuilder{}, 1, first, nil, func() {})

		out, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())

		withContentIndex := map[string]bool{
			api.ResponsesEventContentPartAdded: true,
			api.ResponsesEventTextDelta:        true,
			api.ResponsesEventTextDone:         true,
			api.ResponsesEventContentPartDone:  true,
		}
		responseEvents := map[string]bool{
			api.ResponsesEventCreated:    true,
			api.ResponsesEventInProgress: true,
			api.ResponsesEventCompleted:  true,
		}
		var types []string
		for _, line := range strings.Split(string(out), "\n") {
			data, ok := strings.CutPrefix(line, api.SSEDataPrefix)
			if !ok {
				continue
			}
			var event map[string]any
			Expect(json.Unmarshal([]byte(data), &event)).To(Succeed())
			eventType, _ := event["type"].(string)
			Expect(event).To(HaveKeyWithValue("sequence_number", BeNumerically("==", len(types))), eventType)
			if responseEvents[eventType] {
				Expect(event).NotTo(HaveKey("output_index"), eventType)
				Expect(event).To(HaveKeyWithValue("response", responsesDefaultToolSettings()), eventType)
				if eventType != api.ResponsesEventCompleted {
					Expect(event).To(HaveKeyWithValue("response", HaveKeyWithValue("output", []any{})), eventType)
				}
			} else {
				Expect(event).To(HaveKeyWithValue("output_index", BeNumerically("==", 0)), eventType)
			}
			if withContentIndex[eventType] {
				Expect(event).To(HaveKeyWithValue("content_index", BeNumerically("==", 0)), eventType)
			} else {
				Expect(event).NotTo(HaveKey("content_index"), eventType)
			}
			if part, ok := event["part"].(map[string]any); ok {
				Expect(part).To(HaveKeyWithValue("text", BeAssignableToTypeOf("")), eventType)
				Expect(part).To(HaveKeyWithValue("annotations", Equal([]any{})), eventType)
			}
			if eventType == api.ResponsesEventContentPartAdded {
				Expect(event).To(HaveKeyWithValue("part", HaveKeyWithValue("text", "")))
			}
			switch {
			case eventType == api.ResponsesEventTextDelta && includeLogprobs:
				Expect(event).To(HaveKeyWithValue("logprobs", Not(BeEmpty())), eventType)
			case eventType == api.ResponsesEventTextDelta || eventType == api.ResponsesEventTextDone:
				Expect(event).To(HaveKeyWithValue("logprobs", []any{}), eventType)
			default:
				Expect(event).NotTo(HaveKey("logprobs"), eventType)
			}
			types = append(types, eventType)
		}
		Expect(types).To(ContainElements(api.ResponsesEventCreated, api.ResponsesEventOutputItemAdded,
			api.ResponsesEventContentPartAdded, api.ResponsesEventTextDelta, api.ResponsesEventTextDone,
			api.ResponsesEventContentPartDone, api.ResponsesEventOutputItemDone, api.ResponsesEventCompleted))
	},
		Entry("default text events", false),
		Entry("text events with requested logprobs", true),
	)
})

func responsesDefaultToolSettings() OmegaMatcher {
	return And(
		HaveKeyWithValue("parallel_tool_calls", true),
		HaveKeyWithValue("tool_choice", "none"),
		HaveKeyWithValue("tools", []any{}),
	)
}

var _ = DescribeTable("Responses usage on the wire", func(usage api.Usage, cached int) {
	ctx := &cachedPromptRespCtx{usage: usage}
	contexts := []endpoint.ResponseContext{ctx}
	builder := &responsesHTTPRespBuilder{}
	full := builder.createResponse(contexts, []api.Tokenized{{}}).(*api.ResponsesResponse)
	chunk := builder.createUsageChunk(contexts).(*namedEventChunk)
	terminal := chunk.data[0].(*api.ResponsesResponseEvent)
	Expect(terminal.Type).To(Equal(api.ResponsesEventCompleted))

	expected := fmt.Sprintf(`{"input_tokens":%d,"output_tokens":%d,"total_tokens":%d,
		"input_tokens_details":{"cached_tokens":%d,"cache_write_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}`,
		usage.PromptTokens, usage.CompletionTokens, usage.TotalTokens, cached)
	for _, response := range []*api.ResponsesResponse{full, terminal.Response} {
		Expect(json.Marshal(response.Usage)).To(MatchJSON(expected))
	}
},
	Entry("reports cached prompt tokens", api.Usage{PromptTokens: 12, CompletionTokens: 3, TotalTokens: 15,
		PromptTokensDetails: &api.PromptTokensDetails{CachedTokens: 8}}, 8),
	Entry("includes zero counts when token details are absent", api.Usage{}, 0),
)

var _ = Describe("Responses response envelopes", func() {
	// send returns the terminal event type, response, and streamed response envelopes.
	send := func(fields string, stream bool) (string, map[string]any, map[string]map[string]any) {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		req := &endpoint.ResponsesRequest{}
		Expect(req.Unmarshal([]byte(fmt.Sprintf(`{"model":%q,"input":"hello there my friend","stream":%t%s}`,
			common.TestModelName, stream, fields)))).To(Succeed())
		req.SetRequestID("status")
		_, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		if !stream {
			c.sendNonStream(httpCtx, *respChan, &responsesHTTPRespBuilder{transport: fakeTransport{}}, 1)
			var resp map[string]any
			Expect(json.Unmarshal(httpCtx.Response.Body(), &resp)).To(Succeed())
			return "", resp, nil
		}

		first := <-respChan.Channel
		c.sendStream(httpCtx, *respChan, &responsesHTTPRespBuilder{}, 1, first, nil, func() {})
		out, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		var lastType string
		var lastResp map[string]any
		envelopes := make(map[string]map[string]any)
		for _, line := range strings.Split(string(out), "\n") {
			data, ok := strings.CutPrefix(line, api.SSEDataPrefix)
			if !ok {
				continue
			}
			var event map[string]any
			Expect(json.Unmarshal([]byte(data), &event)).To(Succeed())
			lastType, _ = event["type"].(string)
			lastResp, _ = event["response"].(map[string]any)
			if lastResp != nil {
				envelopes[lastType] = lastResp
			}
		}
		return lastType, lastResp, envelopes
	}

	DescribeTable("is incomplete when max_output_tokens cuts the answer",
		func(stream bool, wantEvent string) {
			eventType, resp, _ := send(`,"max_output_tokens":1`, stream)
			Expect(eventType).To(Equal(wantEvent))
			Expect(resp).To(responsesDefaultToolSettings())
			Expect(resp).To(HaveKeyWithValue("status", api.ResponsesStatusIncomplete))
			Expect(resp).To(HaveKeyWithValue("usage", And(
				HaveKeyWithValue("input_tokens_details", And(
					HaveKeyWithValue("cached_tokens", float64(0)),
					HaveKeyWithValue("cache_write_tokens", float64(0)),
				)),
				HaveKeyWithValue("output_tokens_details", HaveKeyWithValue("reasoning_tokens", float64(0))),
			)))
			Expect(resp).To(HaveKeyWithValue("incomplete_details",
				HaveKeyWithValue("reason", api.ResponsesIncompleteMaxTokens)))
		},
		Entry("non-streamed", false, ""),
		Entry("streamed", true, api.ResponsesEventIncomplete),
	)

	DescribeTable("stays completed when the answer ends before the limit",
		func(stream bool, wantEvent string) {
			eventType, resp, _ := send("", stream)
			Expect(eventType).To(Equal(wantEvent))
			Expect(resp).To(responsesDefaultToolSettings())
			Expect(resp).To(HaveKeyWithValue("status", api.ResponsesStatusCompleted))
			Expect(resp).NotTo(HaveKey("incomplete_details"))
		},
		Entry("non-streamed", false, ""),
		Entry("streamed", true, api.ResponsesEventCompleted),
	)

	const function = `"name":"get_weather","description":"Look up weather","parameters":{"type":"object","properties":{}}`
	const flatTools = `[{"type":"function",` + function + `,"strict":false}]`
	const nestedTools = `[{"type":"function","function":{` + function + `,"strict":false}}]`
	const toolsWithoutStrict = `[{"type":"function",` + function + `}]`
	const toolsWithStrict = `[{"type":"function",` + function + `,"strict":true}]`
	const namedChoice = `{"type":"function","name":"get_weather"}`

	DescribeTable("serializes request tool settings in Responses format",
		func(stream bool, fields, wantChoice, wantTools string, parallel bool) {
			_, resp, envelopes := send(fields, stream)
			responses := []map[string]any{resp}
			if stream {
				for _, eventType := range []string{api.ResponsesEventCreated, api.ResponsesEventInProgress} {
					Expect(envelopes).To(HaveKey(eventType))
					responses = append(responses, envelopes[eventType])
				}
			}
			for _, envelope := range responses {
				Expect(envelope).To(HaveKeyWithValue("parallel_tool_calls", parallel))
				Expect(json.Marshal(envelope["tool_choice"])).To(MatchJSON(wantChoice))
				Expect(json.Marshal(envelope["tools"])).To(MatchJSON(wantTools))
			}
		},
		Entry("preserves an explicit false and a named function", false,
			`,"parallel_tool_calls":false,"tools":`+flatTools+`,"tool_choice":`+namedChoice, namedChoice, flatTools, false),
		Entry("flattens legacy tool and selection objects", true,
			`,"tools":`+nestedTools+`,"tool_choice":{"type":"function","function":{"name":"get_weather"}}`, namedChoice, flatTools, true),
		Entry("defaults to auto when tools are present", false, `,"tools":`+flatTools, `"auto"`, flatTools, true),
		Entry("preserves required with an omitted strict setting", true,
			`,"tools":`+toolsWithoutStrict+`,"tool_choice":"required"`, `"required"`, toolsWithoutStrict, true),
		Entry("preserves strict true", false, `,"tools":`+toolsWithStrict, `"auto"`, toolsWithStrict, true),
		Entry("keeps a flat allowed tool selection", true,
			`,"tools":`+flatTools+`,"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[`+namedChoice+`]}`,
			`{"type":"allowed_tools","mode":"auto","tools":[`+namedChoice+`]}`, flatTools, true),
		Entry("flattens a legacy allowed tool selection", false,
			`,"tools":`+flatTools+`,"tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","function":{"name":"get_weather"}}]}}`,
			`{"type":"allowed_tools","mode":"auto","tools":[`+namedChoice+`]}`, flatTools, true),
		Entry("keeps a flat custom tool selection", false,
			`,"tools":`+flatTools+`,"tool_choice":{"type":"custom","name":"get_weather"}`,
			`{"type":"custom","name":"get_weather"}`, flatTools, true),
		Entry("echoes a coercible string as false", false,
			`,"parallel_tool_calls":"false"`, `"none"`, `[]`, false),
		Entry("echoes a coercible string as false in lifecycle events", true,
			`,"parallel_tool_calls":"OFF"`, `"none"`, `[]`, false),
		Entry("echoes a numeric one as true", false,
			`,"parallel_tool_calls":1`, `"none"`, `[]`, true),
		Entry("echoes a numeric zero as false in lifecycle events", true,
			`,"parallel_tool_calls":0`, `"none"`, `[]`, false),
		Entry("preserves an explicit no-tool mode and defaults null parallel calls", false,
			`,"parallel_tool_calls":null,"tools":`+flatTools+`,"tool_choice":"none"`, `"none"`, flatTools, true),
	)

	DescribeTable("rejects invalid parallel_tool_calls",
		func(value string) {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			sim := newRunningSim(ctx)
			c := &Communication{logger: klog.Background(), transport: fakeTransport{}, runtime: &sim.Context, processor: sim}
			httpCtx := &fasthttp.RequestCtx{}
			httpCtx.Request.SetRequestURI("/v1/responses")
			httpCtx.Request.Header.SetContentType("application/json")
			httpCtx.Request.SetBodyString(fmt.Sprintf(`{"model":%q,"input":"hello","parallel_tool_calls":%s}`, common.TestModelName, value))
			c.HandleResponses(httpCtx)
			Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusBadRequest))
			Expect(string(httpCtx.Response.Body())).To(ContainSubstring("parallel_tool_calls"))
		},
		Entry("unknown string", `"maybe"`),
		Entry("numeric string outside the accepted spellings", `"0.0"`),
		Entry("integer outside 0 and 1", `2`),
		Entry("fraction", `0.5`),
		Entry("object", `{}`),
		Entry("array", `[]`),
	)
})

// abortRecorder records the context handleHTTP passes to HandleRequest, which
// is done once the request is aborted.
type abortRecorder struct {
	Processor
	ctx context.Context
}

func (p *abortRecorder) HandleRequest(ctx context.Context, req endpoint.Request) (int, bool,
	*common.Channel[*endpoint.ResponseInfo], *api.Error, bool) {
	p.ctx = ctx
	return p.Processor.HandleRequest(ctx, req)
}

func newCompletionsRequestCtx(body string) *fasthttp.RequestCtx {
	httpCtx := &fasthttp.RequestCtx{}
	httpCtx.Request.SetRequestURI("/v1/completions")
	httpCtx.Request.Header.SetContentType("application/json")
	httpCtx.Request.SetBodyString(body)
	return httpCtx
}

var _ = Describe("handleHTTP abort", func() {
	var (
		sim      *simulator.Simulator
		recorder *abortRecorder
		c        *Communication
	)

	BeforeEach(func() {
		sim = newRunningSim(context.Background())
		recorder = &abortRecorder{Processor: sim}
		c = New(klog.Background(), recorder, &sim.Context)
		c.transport = fakeTransport{}
	})

	// Exceeds the default context window, so its sub-request fails before
	// producing any content.
	tooLong := strings.Repeat("hi ", 1024)

	DescribeTable("aborts the request when the handler returns",
		func(body string, status int) {
			httpCtx := newCompletionsRequestCtx(body)
			c.HandleTextCompletions(httpCtx)

			Expect(httpCtx.Response.StatusCode()).To(Equal(status))
			Expect(recorder.ctx.Done()).To(BeClosed())
			Eventually(sim.OpenRequests).Should(BeZero())
		},
		Entry("for a request rejected before it is queued",
			`{"model":"unknown","prompt":"hi"}`, fasthttp.StatusNotFound),
		Entry("for a non-streamed response",
			fmt.Sprintf(`{"model":%q,"prompt":"hi"}`, common.TestModelName), fasthttp.StatusOK),
		Entry("for a non-streamed response whose sub-request fails",
			fmt.Sprintf(`{"model":%q,"prompt":["hi",%q]}`, common.TestModelName, tooLong), fasthttp.StatusBadRequest),
		Entry("for a streamed response that fails before its first chunk",
			fmt.Sprintf(`{"model":%q,"prompt":%q,"stream":true}`, common.TestModelName, tooLong), fasthttp.StatusBadRequest),
	)

	It("leaves a streamed response for its stream goroutine to abort", func() {
		httpCtx := newCompletionsRequestCtx(fmt.Sprintf(`{"model":%q,"prompt":"hi","stream":true}`, common.TestModelName))
		c.HandleTextCompletions(httpCtx)
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))

		// Nothing reads the body yet, so the stream goroutine is blocked on its first write.
		Consistently(recorder.ctx.Done(), "100ms").ShouldNot(BeClosed())

		_, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		Expect(recorder.ctx.Done()).To(BeClosed())
		Eventually(sim.OpenRequests).Should(BeZero())
	})
})

// vLLM reports text_offset in characters (Python's len), as the OpenAI API
// does, so a multi-byte UTF-8 character advances the offset by one, not by its
// byte length.
var _ = Describe("Text completions logprobs text_offset", func() {
	const prompt = "Café au lait in 東京 costs ¥500 🙂 today"

	// checkOffsets checks that every token's text_offset is the number of
	// characters of the text before it.
	checkOffsets := func(tokens []string, offsets []int) {
		Expect(strings.Join(tokens, "")).To(Equal(prompt))
		Expect(offsets).To(HaveLen(len(tokens)))
		text := ""
		for i, tok := range tokens {
			Expect(offsets[i]).To(Equal(utf8.RuneCountInString(text)), "text_offset of token %d (%q)", i, tok)
			text += tok
		}
	}

	DescribeTable("counts characters, not bytes",
		func(stream bool) {
			// The prompt has multi-byte characters, so a byte count would differ.
			Expect(utf8.RuneCountInString(prompt)).NotTo(Equal(len(prompt)))

			ctx := context.Background()
			sim := newRunningSim(ctx)

			req := &endpoint.TextCompletionsParsedRequest{}
			Expect(req.Unmarshal([]byte(fmt.Sprintf(`{"model":%q,"prompt":%q,"logprobs":1,"stream":%t}`,
				common.TestModelName, prompt, stream)))).To(Succeed())
			req.SetRequestID("text-offset")
			numChoices, isStream, respChan, topErr, _ := sim.HandleRequest(ctx, req)
			Expect(topErr).To(BeNil())
			Expect(isStream).To(Equal(stream))

			c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
			httpCtx := &fasthttp.RequestCtx{}
			builder := &textComplHTTPRespBuilder{transport: c.transport}

			var tokens []string
			var offsets []int
			if !stream {
				c.sendNonStream(httpCtx, *respChan, builder, numChoices)
				Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
				var resp api.TextCompletionsResponse
				Expect(json.Unmarshal(httpCtx.Response.Body(), &resp)).To(Succeed())
				Expect(resp.Choices).To(HaveLen(1))
				Expect(resp.Choices[0].Logprobs).NotTo(BeNil())
				tokens = resp.Choices[0].Logprobs.Tokens
				offsets = resp.Choices[0].Logprobs.TextOffset
			} else {
				first := <-respChan.Channel
				c.sendStream(httpCtx, *respChan, builder, numChoices, first, nil, func() {})
				body, err := io.ReadAll(httpCtx.Response.BodyStream())
				Expect(err).NotTo(HaveOccurred())
				for _, line := range strings.Split(string(body), "\n") {
					data, ok := strings.CutPrefix(line, "data: ")
					if !ok || data == "[DONE]" {
						continue
					}
					var chunk api.TextCompletionsResponse
					Expect(json.Unmarshal([]byte(data), &chunk)).To(Succeed())
					for _, choice := range chunk.Choices {
						if choice.Logprobs != nil {
							tokens = append(tokens, choice.Logprobs.Tokens...)
							offsets = append(offsets, choice.Logprobs.TextOffset...)
						}
					}
				}
			}
			checkOffsets(tokens, offsets)
		},
		Entry("non-streaming", false),
		Entry("streaming", true),
	)
})

type usageTestReqCtx struct {
	endpoint.RequestContext
	req endpoint.Request
}

func (r usageTestReqCtx) Request() endpoint.Request { return r.req }

type usageTestRespCtx struct {
	cachedPromptRespCtx
	reqCtx endpoint.RequestContext
}

func (r *usageTestRespCtx) RequestContext() endpoint.RequestContext { return r.reqCtx }
func (r *usageTestRespCtx) SendUsageData() bool                     { return true }
func (r *usageTestRespCtx) CreationTime() int64                     { return 1 }
func (r *usageTestRespCtx) TopLogprobs() *int                       { return nil }
func (r *usageTestRespCtx) ReturnTokenIDs() bool                    { return false }

var _ = Describe("Array prompt cached token usage aggregation", func() {
	makeChoiceCtx := func(reqID string, promptTokens, completionTokens int, cached *int) *usageTestRespCtx {
		req := &endpoint.TextCompletionsRequest{}
		req.SetRequestID(reqID)
		u := api.Usage{
			PromptTokens:     promptTokens,
			CompletionTokens: completionTokens,
			TotalTokens:      promptTokens + completionTokens,
		}
		if cached != nil {
			u.PromptTokensDetails = &api.PromptTokensDetails{CachedTokens: *cached}
		}
		return &usageTestRespCtx{
			cachedPromptRespCtx: cachedPromptRespCtx{usage: u},
			reqCtx:              usageTestReqCtx{req: req},
		}
	}

	intPtr := func(v int) *int { return &v }

	DescribeTable("aggregates cached_tokens once per unique prompt across JSON and SSE",
		func(prompts []struct {
			id           string
			promptTokens int
			cached       *int
		}, n int, wantPrompt, wantCompletion int, wantCached *int) {
			contexts := make([]endpoint.ResponseContext, 0, n*len(prompts))
			tokens := make([]api.Tokenized, 0, n*len(prompts))
			var firstDetails *api.PromptTokensDetails
			firstOrigCached := -1
			for _, p := range prompts {
				for range n {
					rc := makeChoiceCtx(p.id, p.promptTokens, 2, p.cached)
					if firstDetails == nil && rc.usage.PromptTokensDetails != nil {
						firstDetails = rc.usage.PromptTokensDetails
						firstOrigCached = firstDetails.CachedTokens
					}
					contexts = append(contexts, rc)
					tokens = append(tokens, api.Tokenized{Strings: []string{"a", "b"}})
				}
			}

			builder := &textComplHTTPRespBuilder{transport: fakeTransport{}}
			fullResp := builder.createResponse(contexts, tokens).(*api.TextCompletionsResponse)
			sseChunk := builder.createUsageChunk(contexts).(*jsonDataChunk)
			sseResp := sseChunk.data.(*api.TextCompletionsResponse)

			for _, usage := range []*api.Usage{fullResp.Usage, sseResp.Usage} {
				Expect(usage).NotTo(BeNil())
				Expect(usage.PromptTokens).To(Equal(wantPrompt))
				Expect(usage.CompletionTokens).To(Equal(wantCompletion))
				Expect(usage.TotalTokens).To(Equal(wantPrompt + wantCompletion))
				if wantCached == nil {
					Expect(usage.PromptTokensDetails).To(BeNil())
				} else {
					Expect(usage.PromptTokensDetails).NotTo(BeNil())
					Expect(usage.PromptTokensDetails.CachedTokens).To(Equal(*wantCached))
				}
			}
			if firstDetails != nil {
				Expect(firstDetails.CachedTokens).To(Equal(firstOrigCached), "must not mutate choice UsageData")
			}
		},
		Entry("cold then warm prompt",
			[]struct {
				id           string
				promptTokens int
				cached       *int
			}{
				{id: "req-a", promptTokens: 24, cached: intPtr(0)},
				{id: "req-b", promptTokens: 24, cached: intPtr(16)},
			}, 1, 48, 4, intPtr(16)),
		Entry("warm then cold prompt",
			[]struct {
				id           string
				promptTokens int
				cached       *int
			}{
				{id: "req-b", promptTokens: 24, cached: intPtr(16)},
				{id: "req-a", promptTokens: 24, cached: intPtr(0)},
			}, 1, 48, 4, intPtr(16)),
		Entry("two warm prompts",
			[]struct {
				id           string
				promptTokens int
				cached       *int
			}{
				{id: "req-a", promptTokens: 24, cached: intPtr(8)},
				{id: "req-b", promptTokens: 24, cached: intPtr(16)},
			}, 1, 48, 4, intPtr(24)),
		Entry("two warm prompts with n=2 counts each prompt once",
			[]struct {
				id           string
				promptTokens int
				cached       *int
			}{
				{id: "req-a", promptTokens: 24, cached: intPtr(8)},
				{id: "req-b", promptTokens: 24, cached: intPtr(16)},
			}, 2, 48, 8, intPtr(24)),
		Entry("nil then warm prompt details",
			[]struct {
				id           string
				promptTokens int
				cached       *int
			}{
				{id: "req-a", promptTokens: 24, cached: nil},
				{id: "req-b", promptTokens: 24, cached: intPtr(16)},
			}, 1, 48, 4, intPtr(16)),
		Entry("all nil prompt details preserves nil",
			[]struct {
				id           string
				promptTokens int
				cached       *int
			}{
				{id: "req-a", promptTokens: 24, cached: nil},
				{id: "req-b", promptTokens: 24, cached: nil},
			}, 1, 48, 4, nil),
	)
})

var _ = Describe("sendStream continuous usage stats", func() {
	type streamedChunk struct {
		Usage   *api.Usage `json:"usage"`
		Choices []struct {
			Index int    `json:"index"`
			Text  string `json:"text"`
			Delta *struct {
				Content string `json:"content"`
			} `json:"delta"`
		} `json:"choices"`
	}

	stream := func(body string, newReq func() endpoint.Request, builder responseBuilder) []streamedChunk {
		ctx := context.Background()
		sim := newRunningSim(ctx)

		req := newReq()
		Expect(req.Unmarshal([]byte(body))).To(Succeed())
		req.SetRequestID("continuous-usage")
		numChoices, isStream, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())
		Expect(isStream).To(BeTrue())
		first := <-respChan.Channel

		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}
		httpCtx := &fasthttp.RequestCtx{}
		c.sendStream(httpCtx, *respChan, builder, numChoices, first, nil, func() {})

		out, err := io.ReadAll(httpCtx.Response.BodyStream())
		Expect(err).NotTo(HaveOccurred())
		var chunks []streamedChunk
		for _, line := range strings.Split(string(out), "\n") {
			if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
				continue
			}
			var chunk streamedChunk
			Expect(json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk)).To(Succeed())
			chunks = append(chunks, chunk)
		}
		Expect(chunks).NotTo(BeEmpty())
		return chunks
	}

	const textBody = `{"model":%q,"prompt":"hello there my friend","n":2,"stream":true,` +
		`"stream_options":{"include_usage":true,"continuous_usage_stats":%t}}`
	const chatBody = `{"model":%q,"messages":[{"role":"user","content":"hello there my friend"}],"n":2,"stream":true,` +
		`"stream_options":{"include_usage":true,"continuous_usage_stats":%t}}`
	newTextReq := func() endpoint.Request { return &endpoint.TextCompletionsParsedRequest{} }
	newChatReq := func() endpoint.Request { return &endpoint.ChatCompletionsRequest{} }

	DescribeTable("puts the usage so far for its choice in every chunk",
		func(body string, newReq func() endpoint.Request, builder responseBuilder) {
			chunks := stream(fmt.Sprintf(body, common.TestModelName, true), newReq, builder)

			// The trailing usage chunk carries no choices and the aggregated usage.
			final := chunks[len(chunks)-1]
			Expect(final.Choices).To(BeEmpty())
			Expect(final.Usage).NotTo(BeNil())

			streamed := make([]int, 2)
			for _, chunk := range chunks[:len(chunks)-1] {
				Expect(chunk.Choices).To(HaveLen(1))
				Expect(chunk.Usage).NotTo(BeNil())
				choice := chunk.Choices[0]
				if choice.Text != "" || (choice.Delta != nil && choice.Delta.Content != "") {
					streamed[choice.Index]++
				}
				Expect(chunk.Usage.PromptTokens).To(Equal(final.Usage.PromptTokens))
				Expect(chunk.Usage.CompletionTokens).To(Equal(streamed[choice.Index]))
				Expect(chunk.Usage.TotalTokens).To(Equal(chunk.Usage.PromptTokens + chunk.Usage.CompletionTokens))
			}
			Expect(streamed[0]).To(BeNumerically(">", 0))
			Expect(streamed[0] + streamed[1]).To(Equal(final.Usage.CompletionTokens))
		},
		Entry("for text completions", textBody, newTextReq, &textComplHTTPRespBuilder{transport: fakeTransport{}}),
		Entry("for chat completions", chatBody, newChatReq, &chatComplHTTPRespBuilder{transport: fakeTransport{}}),
	)

	DescribeTable("leaves usage out of the chunks when continuous_usage_stats is false",
		func(body string, newReq func() endpoint.Request, builder responseBuilder) {
			chunks := stream(fmt.Sprintf(body, common.TestModelName, false), newReq, builder)
			for _, chunk := range chunks[:len(chunks)-1] {
				Expect(chunk.Usage).To(BeNil())
			}
			Expect(chunks[len(chunks)-1].Usage).NotTo(BeNil())
		},
		Entry("for text completions", textBody, newTextReq, &textComplHTTPRespBuilder{transport: fakeTransport{}}),
		Entry("for chat completions", chatBody, newChatReq, &chatComplHTTPRespBuilder{transport: fakeTransport{}}),
	)
})
