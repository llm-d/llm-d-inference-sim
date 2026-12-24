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
	"context"
	"fmt"

	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
)

// Names of vLLM's request span (OutputProcessor.do_tracing, SpanAttributes).
const (
	tracerName      = "vllm.tracing.otel"
	requestSpanName = "llm_request"

	attrRequestID        = "gen_ai.request.id"
	attrPromptTokens     = "gen_ai.usage.prompt_tokens"
	attrCompletionTokens = "gen_ai.usage.completion_tokens"
	attrTimeInQueue      = "gen_ai.latency.time_in_queue"
	attrTimeToFirstToken = "gen_ai.latency.time_to_first_token"
	attrTimeInPrefill    = "gen_ai.latency.time_in_model_prefill"
	attrTimeInDecode     = "gen_ai.latency.time_in_model_decode"
	attrTimeInInference  = "gen_ai.latency.time_in_model_inference"
	attrE2ELatency       = "gen_ai.latency.e2e"
)

type requestTracer struct {
	*sdktrace.TracerProvider
}

// NewRequestTracer returns the tracer of vLLM's llm_request span, or nil without
// --otlp-traces-endpoint.
func (Engine) NewRequestTracer(cfg common.Configuration) (tracing.RequestTracer, error) {
	if cfg.OTLPTracesEndpoint == "" {
		return nil, nil
	}
	provider, err := tracing.NewTracerProvider(cfg.OTLPTracesEndpoint)
	if err != nil {
		return nil, fmt.Errorf("invalid otlp-traces-endpoint: %w", err)
	}
	return requestTracer{provider}, nil
}

func (t requestTracer) TraceRequest(req *tracing.FinishedRequest) {
	attrs := []attribute.KeyValue{
		attribute.String(attrRequestID, req.ID),
		attribute.Int(attrPromptTokens, req.PromptTokens),
		attribute.Int(attrCompletionTokens, req.CompletionTokens),
		attribute.Float64(attrTimeInQueue, req.QueueTime),
		attribute.Float64(attrTimeInInference, req.InferenceTime),
		attribute.Float64(attrE2ELatency, req.E2ELatency),
	}
	if req.TimeToFirstToken > 0 {
		decode := req.E2ELatency - req.TimeToFirstToken
		attrs = append(attrs,
			attribute.Float64(attrTimeToFirstToken, req.TimeToFirstToken),
			attribute.Float64(attrTimeInPrefill, req.InferenceTime-decode),
			attribute.Float64(attrTimeInDecode, decode))
	}
	_, span := t.Tracer(tracerName).Start(trace.ContextWithRemoteSpanContext(context.Background(), req.TraceContext),
		requestSpanName, trace.WithSpanKind(trace.SpanKindServer), trace.WithTimestamp(req.Arrival),
		trace.WithAttributes(attrs...))
	span.End()
}
