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

package vllm

import (
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
)

var _ = Describe("Request tracer", func() {
	It("should be nil without an endpoint", func() {
		tracer, err := New().NewRequestTracer(*defaultConfig())
		Expect(err).NotTo(HaveOccurred())
		Expect(tracer).To(BeNil())
	})

	It("should reject an endpoint without a host", func() {
		cfg := defaultConfig()
		cfg.OTLPTracesEndpoint = "http://"
		_, err := New().NewRequestTracer(*cfg)
		Expect(err).To(MatchError(ContainSubstring("otlp-traces-endpoint")))
	})

	It("should export vLLM's llm_request span", func() {
		arrival := time.Now().Add(-6 * time.Second)
		recorder := tracetest.NewSpanRecorder()
		provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))

		requestTracer{provider}.TraceRequest(&tracing.FinishedRequest{
			ID:               "req-1",
			Arrival:          arrival,
			PromptTokens:     7,
			CompletionTokens: 4,
			QueueTime:        1,
			TimeToFirstToken: 3,
			InferenceTime:    5,
			E2ELatency:       6,
		})

		Expect(recorder.Ended()).To(HaveLen(1))
		span := recorder.Ended()[0]
		Expect(span.Name()).To(Equal("llm_request"))
		Expect(span.SpanKind()).To(Equal(trace.SpanKindServer))
		Expect(span.StartTime()).To(BeTemporally("==", arrival))
		Expect(span.InstrumentationScope().Name).To(Equal("vllm.tracing.otel"))
		Expect(span.Attributes()).To(ConsistOf(
			attribute.String("gen_ai.request.id", "req-1"),
			attribute.Int("gen_ai.usage.prompt_tokens", 7),
			attribute.Int("gen_ai.usage.completion_tokens", 4),
			attribute.Float64("gen_ai.latency.time_in_queue", 1),
			attribute.Float64("gen_ai.latency.time_to_first_token", 3),
			attribute.Float64("gen_ai.latency.time_in_model_prefill", 2),
			attribute.Float64("gen_ai.latency.time_in_model_decode", 3),
			attribute.Float64("gen_ai.latency.time_in_model_inference", 5),
			attribute.Float64("gen_ai.latency.e2e", 6),
		))
	})
})
