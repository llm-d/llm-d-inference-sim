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

// Package tracing holds the engine-neutral parts of OpenTelemetry request
// tracing: reading the caller's trace context and exporting spans over OTLP.
// What a span is called and carries is the engine's (see engine.Engine).
package tracing

import (
	"context"
	"fmt"
	"net/url"
	"strings"
	"time"

	"github.com/valyala/fasthttp"
	"go.opentelemetry.io/otel/exporters/otlp/otlptrace/otlptracegrpc"
	"go.opentelemetry.io/otel/propagation"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/trace"
)

// FinishedRequest is what a RequestTracer reports of one request. Durations are
// in seconds.
type FinishedRequest struct {
	// ID is the request ID the client sees, shared by all choices, prompts and
	// questions of one request.
	ID string
	// TraceContext is the caller's, invalid when the request carried none.
	TraceContext     trace.SpanContext
	Arrival          time.Time
	PromptTokens     int
	CompletionTokens int
	QueueTime        float64
	// TimeToFirstToken counts from Arrival, 0 for a request that finished
	// without a first token.
	TimeToFirstToken float64
	InferenceTime    float64
	E2ELatency       float64
}

// RequestTracer exports a trace span for each finished request.
type RequestTracer interface {
	TraceRequest(req *FinishedRequest)
	// Shutdown exports the pending spans, until ctx is done.
	Shutdown(ctx context.Context) error
}

// ExtractContext returns the span context in header's W3C trace context fields,
// invalid when there is none.
func ExtractContext(header *fasthttp.RequestHeader) trace.SpanContext {
	propagator := propagation.TraceContext{}
	carrier := propagation.MapCarrier{}
	for _, field := range propagator.Fields() {
		carrier[field] = string(header.Peek(field))
	}
	return trace.SpanContextFromContext(propagator.Extract(context.Background(), carrier))
}

// NewTracerProvider returns a provider that exports spans to endpoint over
// OTLP/gRPC, with TLS only for an https endpoint. An endpoint without a scheme
// is taken as host:port.
func NewTracerProvider(endpoint string) (*sdktrace.TracerProvider, error) {
	if !strings.Contains(endpoint, "://") {
		endpoint = "http://" + endpoint
	}
	// WithEndpointURL only logs a URL it cannot parse and keeps its default endpoint.
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return nil, err
	}
	if parsed.Host == "" {
		return nil, fmt.Errorf("no host in %q", endpoint)
	}
	exporter, err := otlptracegrpc.New(context.Background(), otlptracegrpc.WithEndpointURL(endpoint))
	if err != nil {
		return nil, err
	}
	return sdktrace.NewTracerProvider(sdktrace.WithBatcher(exporter)), nil
}
