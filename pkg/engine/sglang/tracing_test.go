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

package sglang

import (
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
)

var _ = Describe("Request tracer", func() {
	// recordSpan returns the span that tracer exports for req.
	recordSpan := func(tracer tracing.RequestTracer, req *tracing.FinishedRequest) sdktrace.ReadOnlySpan {
		recorder := tracetest.NewSpanRecorder()
		tracer.(requestTracer).RegisterSpanProcessor(recorder)
		tracer.TraceRequest(req)
		Expect(recorder.Ended()).To(HaveLen(1))
		return recorder.Ended()[0]
	}

	It("should be nil without --enable-trace", func() {
		tracer, err := New().NewRequestTracer(common.Configuration{OTLPTracesEndpoint: "localhost:4317"})
		Expect(err).NotTo(HaveOccurred())
		Expect(tracer).To(BeNil())
	})

	It("should reject an endpoint without a host", func() {
		_, err := New().NewRequestTracer(common.Configuration{EnableTrace: true})
		Expect(err).To(MatchError(ContainSubstring("otlp-traces-endpoint")))
	})

	It("should export sglang's request span", func() {
		arrival := time.Now().Add(-6 * time.Second)
		span := recordSpan(requestTracer{sdktrace.NewTracerProvider()}, &tracing.FinishedRequest{
			ID:               "0123456789abcdef",
			Arrival:          arrival,
			PromptTokens:     7,
			CompletionTokens: 4,
			QueueTime:        1,
			TimeToFirstToken: 3,
			InferenceTime:    4.5,
			E2ELatency:       6,
		})

		Expect(span.Name()).To(Equal(" Req 01234567"))
		Expect(span.SpanKind()).To(Equal(trace.SpanKindInternal))
		Expect(span.StartTime()).To(BeTemporally("==", arrival))
		Expect(span.InstrumentationScope().Name).To(Equal("sglang server"))
		Expect(span.Attributes()).To(ConsistOf(
			attribute.String("gen_ai.provider.name", "sglang"),
			attribute.String("gen_ai.request.id", "0123456789abcdef"),
			attribute.Int("gen_ai.usage.input_tokens", 7),
			attribute.Int("gen_ai.usage.prompt_tokens", 7),
			attribute.Int("gen_ai.usage.output_tokens", 4),
			attribute.Int("gen_ai.usage.completion_tokens", 4),
			attribute.Float64("gen_ai.latency.time_to_first_token", 3),
			// The prefill and the inference include the second in the queue.
			attribute.Float64("gen_ai.latency.time_in_model_prefill", 2.5),
			attribute.Float64("gen_ai.latency.time_in_model_decode", 3),
			attribute.Float64("gen_ai.latency.time_in_model_inference", 5.5),
			attribute.Float64("gen_ai.latency.e2e", 6),
		))
	})

	DescribeTable("should name the span after the request ID",
		func(id, name string) {
			span := recordSpan(requestTracer{sdktrace.NewTracerProvider()}, &tracing.FinishedRequest{ID: id})
			Expect(span.Name()).To(Equal(name))
		},
		Entry("shorter than 8 characters", "abc", " Req abc"),
		Entry("with underscores", "a_worker_0123456789", " Req 01234567"),
		Entry("with multi-byte characters", "\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9", " Req \u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9\u00e9"),
	)

	DescribeTable("should resolve the service name",
		func(env, expected string) {
			GinkgoT().Setenv("OTEL_SERVICE_NAME", env)
			tracer, err := New().NewRequestTracer(common.Configuration{EnableTrace: true, OTLPTracesEndpoint: "localhost:4317"})
			Expect(err).NotTo(HaveOccurred())
			Expect(recordSpan(tracer, &tracing.FinishedRequest{}).Resource().Attributes()).To(
				ContainElement(attribute.String("service.name", expected)))
		},
		Entry("sglang by default", "", "sglang"),
		Entry("from OTEL_SERVICE_NAME", "decode", "decode"),
	)
})
