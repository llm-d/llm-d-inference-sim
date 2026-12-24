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

	attrTimeInQueue = "gen_ai.latency.time_in_queue"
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
	attrs := append(tracing.RequestAttributes(req, req.InferenceTime),
		attribute.Float64(attrTimeInQueue, req.QueueTime))
	tracing.ExportSpan(t.Tracer(tracerName), requestSpanName, trace.SpanKindServer, req, attrs)
}
