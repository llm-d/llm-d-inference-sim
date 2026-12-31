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

package tests

import (
	"context"
	"encoding/hex"
	"fmt"
	"io"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	coltracepb "go.opentelemetry.io/proto/otlp/collector/trace/v1"
	commonpb "go.opentelemetry.io/proto/otlp/common/v1"
	tracepb "go.opentelemetry.io/proto/otlp/trace/v1"
	"google.golang.org/grpc"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
)

const (
	callerTraceID = "4bf92f3577b34da6a3ce929d0e0e4736"
	callerSpanID  = "00f067aa0ba902b7"

	sampledTraceparent   = "00-" + callerTraceID + "-" + callerSpanID + "-01"
	unsampledTraceparent = "00-" + callerTraceID + "-" + callerSpanID + "-00"
)

// traceCollector is an OTLP/gRPC collector that keeps what it receives.
type traceCollector struct {
	coltracepb.UnimplementedTraceServiceServer
	address string

	mux   sync.Mutex
	spans []*tracepb.Span
}

func startTraceCollector() *traceCollector {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	Expect(err).NotTo(HaveOccurred())
	collector := &traceCollector{address: listener.Addr().String()}
	server := grpc.NewServer()
	coltracepb.RegisterTraceServiceServer(server, collector)
	go func() { _ = server.Serve(listener) }()
	DeferCleanup(server.Stop)
	return collector
}

func (c *traceCollector) Export(_ context.Context, req *coltracepb.ExportTraceServiceRequest) (*coltracepb.ExportTraceServiceResponse, error) {
	c.mux.Lock()
	defer c.mux.Unlock()
	for _, resourceSpans := range req.GetResourceSpans() {
		for _, scopeSpans := range resourceSpans.GetScopeSpans() {
			c.spans = append(c.spans, scopeSpans.GetSpans()...)
		}
	}
	return &coltracepb.ExportTraceServiceResponse{}, nil
}

func (c *traceCollector) received() []*tracepb.Span {
	c.mux.Lock()
	defer c.mux.Unlock()
	return slices.Clone(c.spans)
}

// quickExport exports spans soon after they end.
var quickExport = map[string]string{"OTEL_BSP_SCHEDULE_DELAY": "20"}

func tracedArgs(endpoint string, extra ...string) []string {
	return append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
		"--otlp-traces-endpoint", endpoint}, extra...)
}

// postTraced posts body to path and returns once the whole response is read.
func postTraced(client *http.Client, path, body string, headers map[string]string) {
	req, err := http.NewRequest(http.MethodPost, "http://localhost"+path, strings.NewReader(body))
	Expect(err).NotTo(HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	for key, value := range headers {
		req.Header.Set(key, value)
	}
	resp, err := client.Do(req)
	Expect(err).NotTo(HaveOccurred())
	defer func() { _ = resp.Body.Close() }()
	raw, err := io.ReadAll(resp.Body)
	Expect(err).NotTo(HaveOccurred())
	Expect(resp.StatusCode).To(Equal(http.StatusOK), "body: %s", raw)
}

func spanAttributes(span *tracepb.Span) map[string]any {
	attrs := make(map[string]any, len(span.GetAttributes()))
	for _, attr := range span.GetAttributes() {
		switch value := attr.GetValue().GetValue().(type) {
		case *commonpb.AnyValue_StringValue:
			attrs[attr.GetKey()] = value.StringValue
		case *commonpb.AnyValue_DoubleValue:
			attrs[attr.GetKey()] = value.DoubleValue
		case *commonpb.AnyValue_IntValue:
			attrs[attr.GetKey()] = value.IntValue
		}
	}
	return attrs
}

func latencyAttribute(attrs map[string]any, name string) float64 {
	Expect(attrs).To(HaveKey("gen_ai.latency." + name))
	return attrs["gen_ai.latency."+name].(float64)
}

var _ = Describe("Request tracing", withEngine(vllmEngine, func() {
	chatBody := func(extra string) string {
		return fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}]%s}`,
			common.TestModelName, testUserMessage, extra)
	}

	It("should export a span that joins the caller's trace", func() {
		collector := startTraceCollector()
		client, err := startServerWithArgsAndEnv(context.TODO(), "",
			tracedArgs("http://"+collector.address), quickExport)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(""), map[string]string{
			"traceparent": sampledTraceparent, "tracestate": "vendor=value"})

		Eventually(collector.received).Should(HaveLen(1))
		span := collector.received()[0]
		Expect(hex.EncodeToString(span.GetTraceId())).To(Equal(callerTraceID))
		Expect(hex.EncodeToString(span.GetParentSpanId())).To(Equal(callerSpanID))
		Expect(span.GetTraceState()).To(Equal("vendor=value"))
		attrs := spanAttributes(span)
		Expect(attrs).To(HaveKeyWithValue("gen_ai.usage.prompt_tokens", userMsgChatTokens))
		Expect(attrs).To(HaveKeyWithValue("gen_ai.usage.completion_tokens", userMsgTokens))
	})

	DescribeTable("should report the client's request ID on the span of every choice",
		func(path, body string, choices int) {
			collector := startTraceCollector()
			client, err := startServerWithArgsAndEnv(context.TODO(), "",
				tracedArgs(collector.address), quickExport)
			Expect(err).NotTo(HaveOccurred())

			postTraced(client, path, body, map[string]string{
				"traceparent": sampledTraceparent, communication.RequestIDHeader: "client-id"})

			Eventually(collector.received).Should(HaveLen(choices))
			for _, span := range collector.received() {
				Expect(spanAttributes(span)).To(HaveKeyWithValue("gen_ai.request.id", "client-id"))
				Expect(hex.EncodeToString(span.GetTraceId())).To(Equal(callerTraceID))
			}
		},
		Entry("chat completions", "/v1/chat/completions", chatBody(`,"n":2`), 2),
		Entry("text completions", "/v1/completions",
			fmt.Sprintf(`{"model":%q,"prompt":["one","two"],"n":2}`, common.TestModelName), 4),
		Entry("decisions", "/v1/decisions",
			fmt.Sprintf(`{"model":%q,"input":"ticket","questions":[
				{"type":"predicate","instructions":"first?"},{"type":"predicate","instructions":"second?"}]}`,
				common.TestModelName), 2),
	)

	It("should export the span of a request ID that is not valid UTF-8, and those next to it", func() {
		collector := startTraceCollector()
		sim, _, client, err := startServerHandle(context.TODO(), "", tracedArgs(collector.address),
			map[string]string{"OTEL_BSP_SCHEDULE_DELAY": "3600000"})
		Expect(err).NotTo(HaveOccurred())

		for _, id := range []string{"valid", "\xff-invalid"} {
			postTraced(client, "/v1/chat/completions", chatBody(""), map[string]string{communication.RequestIDHeader: id})
		}

		// Both spans are in the batch that is exported on shutdown.
		sim.Stop()
		ids := make([]any, 0, 2)
		for _, span := range collector.received() {
			ids = append(ids, spanAttributes(span)["gen_ai.request.id"])
		}
		Expect(ids).To(ConsistOf("valid", "\uFFFD-invalid"))
	})

	It("should split the end-to-end latency into queue, prefill and decode", func() {
		collector := startTraceCollector()
		client, err := startServerWithArgsAndEnv(context.TODO(), "",
			tracedArgs(collector.address, "--max-num-seqs", "1",
				"--time-to-first-token", "100ms", "--inter-token-latency", "20ms"), quickExport)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(`,"n":2`), nil)

		Eventually(collector.received).Should(HaveLen(2))
		queued := make([]float64, 0, 2)
		for _, span := range collector.received() {
			attrs := spanAttributes(span)
			queue, prefill, decode := latencyAttribute(attrs, "time_in_queue"), latencyAttribute(attrs, "time_in_model_prefill"),
				latencyAttribute(attrs, "time_in_model_decode")
			Expect(prefill).To(BeNumerically(">=", 0.1))
			Expect(decode).To(BeNumerically(">=", 0.02*float64(userMsgTokens-1)))
			Expect(latencyAttribute(attrs, "e2e")).To(BeNumerically("~", queue+prefill+decode, 0.05))
			spanSeconds := float64(span.GetEndTimeUnixNano()-span.GetStartTimeUnixNano()) / 1e9
			Expect(latencyAttribute(attrs, "e2e")).To(BeNumerically("~", spanSeconds, 0.05))
			queued = append(queued, queue)
		}
		Expect(slices.Min(queued)).To(BeZero())
		Expect(slices.Max(queued)).To(BeNumerically(">=", 0.1))
	})

	It("should leave out the first-token latencies of a cache_threshold finish", func() {
		collector := startTraceCollector()
		client, err := startServerWithArgsAndEnv(context.TODO(), "",
			tracedArgs(collector.address), quickExport)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(""),
			map[string]string{communication.CacheThresholdFinishReasonHeader: "true"})

		Eventually(collector.received).Should(HaveLen(1))
		attrs := spanAttributes(collector.received()[0])
		Expect(attrs).To(HaveKey("gen_ai.latency.e2e"))
		Expect(attrs).NotTo(Or(HaveKey("gen_ai.latency.time_to_first_token"),
			HaveKey("gen_ai.latency.time_in_model_prefill"), HaveKey("gen_ai.latency.time_in_model_decode")))
	})

	It("should start a new trace for a request without a trace context", func() {
		collector := startTraceCollector()
		_, comm, client, err := startServerHandle(context.TODO(), "",
			tracedArgs(collector.address), quickExport)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(""), nil)
		maxTokens := uint32(1)
		Expect(comm.Generate(&pb.GenerateRequest{
			RequestId:      "grpc-id",
			Input:          &pb.GenerateRequest_Tokenized{Tokenized: &pb.TokenizedInput{InputIds: []uint32{1, 2, 3}}},
			SamplingParams: &pb.SamplingParams{MaxTokens: &maxTokens},
		}, &mockGenerateServer{ctx: context.Background()})).To(Succeed())

		Eventually(collector.received).Should(HaveLen(2))
		for _, span := range collector.received() {
			Expect(span.GetParentSpanId()).To(BeEmpty())
		}
		Expect(spanAttributes(collector.received()[1])).To(HaveKeyWithValue("gen_ai.request.id", "grpc-id"))
	})

	DescribeTable("should leave unsampled requests out",
		func(env, headers map[string]string) {
			collector := startTraceCollector()
			sim, _, client, err := startServerHandle(context.TODO(), "",
				tracedArgs(collector.address), env)
			Expect(err).NotTo(HaveOccurred())

			postTraced(client, "/v1/chat/completions", chatBody(""), headers)

			sim.Stop()
			Expect(collector.received()).To(BeEmpty())
		},
		Entry("by the caller", nil, map[string]string{"traceparent": unsampledTraceparent}),
		Entry("by OTEL_TRACES_SAMPLER", map[string]string{"OTEL_TRACES_SAMPLER": "always_off"},
			map[string]string{"traceparent": sampledTraceparent}),
	)

	It("should export no span for an aborted request", func() {
		collector := startTraceCollector()
		client, err := startServerWithArgsAndEnv(context.TODO(), "",
			tracedArgs(collector.address, "--max-num-seqs", "1", "--inter-token-latency", "50ms"), quickExport)
		Expect(err).NotTo(HaveOccurred())

		ctx, cancel := context.WithCancel(context.Background())
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://localhost/v1/chat/completions",
			strings.NewReader(fmt.Sprintf(`{"model":%q,"stream":true,"messages":[{"role":"user","content":%q}]}`,
				common.TestModelName, strings.Repeat("word ", 200))))
		Expect(err).NotTo(HaveOccurred())
		resp, err := client.Do(req)
		Expect(err).NotTo(HaveOccurred())
		_, err = resp.Body.Read(make([]byte, 1))
		Expect(err).NotTo(HaveOccurred())
		cancel()
		_ = resp.Body.Close()

		// The only worker takes this request once it has dropped the aborted one.
		postTraced(client, "/v1/chat/completions", chatBody(""),
			map[string]string{communication.RequestIDHeader: "after-abort"})

		Eventually(collector.received).Should(HaveLen(1))
		Expect(spanAttributes(collector.received()[0])).To(HaveKeyWithValue("gen_ai.request.id", "after-abort"))
	})

	It("should export the pending spans when it stops", func() {
		collector := startTraceCollector()
		sim, _, client, err := startServerHandle(context.TODO(), "", tracedArgs(collector.address),
			map[string]string{"OTEL_BSP_SCHEDULE_DELAY": "3600000"})
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(""), nil)

		sim.Stop()
		Expect(collector.received()).To(HaveLen(1))
	})

	It("should not wait long for a collector that does not answer when it stops", func() {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		Expect(err).NotTo(HaveOccurred())
		DeferCleanup(listener.Close)
		sim, _, client, err := startServerHandle(context.TODO(), "",
			tracedArgs(listener.Addr().String()), quickExport)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(""), nil)

		stopped := make(chan struct{})
		go func() {
			sim.Stop()
			close(stopped)
		}()
		Eventually(stopped).WithTimeout(5 * time.Second).Should(BeClosed())
	})
}))

var _ = Describe("SGLang request tracing", withEngine("sglang", func() {
	chatBody := func(extra string) string {
		return fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}]%s}`,
			common.TestModelName, testUserMessage, extra)
	}

	It("should export a span that joins the caller's trace", func() {
		collector := startTraceCollector()
		client, err := startServerWithArgsAndEnv(context.TODO(), "",
			tracedArgs("http://"+collector.address, "--enable-trace", "--enable-request-id-headers"), quickExport)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(""), map[string]string{
			"traceparent": sampledTraceparent, communication.RequestIDHeader: "0123456789"})

		Eventually(collector.received).Should(HaveLen(1))
		span := collector.received()[0]
		Expect(span.GetName()).To(Equal(" Req 01234567"))
		Expect(hex.EncodeToString(span.GetTraceId())).To(Equal(callerTraceID))
		Expect(hex.EncodeToString(span.GetParentSpanId())).To(Equal(callerSpanID))
		attrs := spanAttributes(span)
		Expect(attrs).To(HaveKeyWithValue("gen_ai.request.id", "0123456789"))
		Expect(attrs).To(HaveKeyWithValue("gen_ai.usage.input_tokens", userMsgChatTokens))
		Expect(attrs).To(HaveKeyWithValue("gen_ai.usage.output_tokens", userMsgTokens))
	})

	It("should count the time in the queue as prefill", func() {
		collector := startTraceCollector()
		client, err := startServerWithArgsAndEnv(context.TODO(), "",
			tracedArgs(collector.address, "--enable-trace", "--max-running-requests", "1",
				"--time-to-first-token", "100ms"), quickExport)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(`,"n":2`), nil)

		Eventually(collector.received).Should(HaveLen(2))
		prefills := make([]float64, 0, 2)
		for _, span := range collector.received() {
			attrs := spanAttributes(span)
			prefill := latencyAttribute(attrs, "time_in_model_prefill")
			Expect(prefill).To(BeNumerically("~", latencyAttribute(attrs, "time_to_first_token"), 0.05))
			Expect(latencyAttribute(attrs, "time_in_model_inference")).To(
				BeNumerically("~", latencyAttribute(attrs, "e2e"), 0.05))
			prefills = append(prefills, prefill)
		}
		Expect(slices.Max(prefills)).To(BeNumerically(">=", 0.15))
	})

	It("should export nothing without --enable-trace", func() {
		collector := startTraceCollector()
		sim, _, client, err := startServerHandle(context.TODO(), "", tracedArgs(collector.address), nil)
		Expect(err).NotTo(HaveOccurred())

		postTraced(client, "/v1/chat/completions", chatBody(""), nil)

		sim.Stop()
		Expect(collector.received()).To(BeEmpty())
	})
}))
