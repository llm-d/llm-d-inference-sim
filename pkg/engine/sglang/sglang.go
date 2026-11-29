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

// Package sglang implements the engine.Engine interface for the SGLang
// backend. It covers the engine-neutral surface (the OpenAI-compatible
// endpoints, the latency model, and dataset-backed response generation),
// SGLang's Prometheus metrics, real or fake, and the KV cache, whose events it
// publishes in SGLang's format. Of SGLang's own HTTP routes only /generate and
// /v1/systemone are implemented. Its LoRA adapters are not, and a configuration
// asking for them is rejected rather than silently ignored.
package sglang

import (
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
)

// Engine implements engine.Engine for the SGLang backend.
type Engine struct{}

// New returns the SGLang engine.
func New() Engine { return Engine{} }

// Name identifies this engine backend.
func (Engine) Name() string { return "sglang" }

// NewFakeMetrics returns a zero-valued SGLangFakeMetrics for runtime enable via
// POST /admin/config when the process was started without --fake-metrics.
func (Engine) NewFakeMetrics() common.FakeMetrics {
	return &SGLangFakeMetrics{}
}

// NewRequestTracer returns no tracer: sglang's request spans are not simulated.
func (Engine) NewRequestTracer(common.Configuration) (tracing.RequestTracer, error) {
	return nil, nil
}

// NewRequestValidator loads the schema and rules for the bundled SGLang version.
func (Engine) NewRequestValidator() (communication.RequestValidator, error) {
	return compileStrictRequestValidator(strictOpenAPI)
}
