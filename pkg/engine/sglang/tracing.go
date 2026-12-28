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
	"cmp"
	"fmt"
	"os"
	"strings"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
)

// Names of sglang's request span (process_tracing_init, SpanAttributes in
// python/sglang/srt/observability/trace.py).
const (
	tracerName         = "sglang server"
	defaultServiceName = "sglang"

	attrProviderName = "gen_ai.provider.name"
	attrInputTokens  = "gen_ai.usage.input_tokens"
	attrOutputTokens = "gen_ai.usage.output_tokens"
)

type requestTracer struct {
	*sdktrace.TracerProvider
}

// NewRequestTracer returns the tracer of sglang's root span of a request, or nil
// without --enable-trace.
func (Engine) NewRequestTracer(cfg common.Configuration) (tracing.RequestTracer, error) {
	if !cfg.EnableTrace {
		return nil, nil
	}
	res, err := resource.Merge(resource.Default(), resource.NewSchemaless(
		attribute.String("service.name", cmp.Or(os.Getenv("OTEL_SERVICE_NAME"), defaultServiceName))))
	if err != nil {
		return nil, err
	}
	provider, err := tracing.NewTracerProvider(cfg.OTLPTracesEndpoint, sdktrace.WithResource(res))
	if err != nil {
		return nil, fmt.Errorf("invalid otlp-traces-endpoint: %w", err)
	}
	return requestTracer{provider}, nil
}

func (t requestTracer) TraceRequest(req *tracing.FinishedRequest) {
	// sglang counts the prefill and the inference from handing the request to its
	// scheduler, so they include the time in the queue.
	attrs := append(tracing.RequestAttributes(req, req.QueueTime+req.InferenceTime),
		attribute.String(attrProviderName, "sglang"),
		attribute.Int(attrInputTokens, req.PromptTokens),
		attribute.Int(attrOutputTokens, req.CompletionTokens))
	tracing.ExportSpan(t.Tracer(tracerName), requestSpanName(req.ID), trace.SpanKindInternal, req, attrs)
}

// requestSpanName names a request's span as sglang does (trace_req_start). The
// space in front is where sglang puts the role of a prefill or decode server.
func requestSpanName(id string) string {
	return fmt.Sprintf(" Req %.8s", id[strings.LastIndex(id, "_")+1:])
}
