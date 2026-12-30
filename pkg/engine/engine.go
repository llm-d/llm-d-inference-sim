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

// Package engine defines the seam between the simulator's generic core and the
// concrete engines it simulates (see pkg/engine/vllm and pkg/engine/sglang).
package engine

import (
	"context"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/spf13/pflag"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
)

// Engine supplies one backend's own defaults, CLI flags, configuration
// validation, and HTTP/gRPC transport surface. The transport method set is
// the embedded communication.Transport, whose definition is canonical there.
type Engine interface {
	communication.Transport

	// Name identifies the engine backend, e.g. "vllm".
	Name() string
	// ApplyDefaults fills in the default values of the configuration groups
	// the engine owns. Called on a freshly constructed Configuration, before
	// a config file is loaded and before BindFlags, so that a YAML value
	// overrides a default and a flag overrides both.
	ApplyDefaults(cfg *common.Configuration)
	// BindFlags registers the engine's own CLI flags on f and reconciles any
	// values that need parsing beyond what pflag can bind directly, including
	// its own engine-specific groups (e.g. lora) from rawYAML, the raw YAML
	// tree returned by Configuration.load (nil if no --config file was
	// given). The engine must delete each group it consumes from rawYAML:
	// whatever is left once this returns is reported as an unrecognized
	// configuration key. Must be called before f.Parse.
	BindFlags(f *pflag.FlagSet, cfg *common.Configuration, rawYAML map[string]any) error
	// ApplyEnv applies the engine's own environment-variable settings to cfg.
	// Called after the flags have been parsed and before validation; changed
	// reports whether a given flag was set on the command line, so that an
	// env var can act as a fallback rather than an override.
	ApplyEnv(cfg *common.Configuration, changed func(flag string) bool)
	// ValidateConfig checks the engine's own fields of cfg. Called after cfg's
	// common fields have already been validated.
	ValidateConfig(cfg *common.Configuration) error
	// QueueFullStatus is the HTTP status of a request rejected because the
	// waiting queue is full.
	QueueFullStatus() int
	// QueuesKVTransfer reports whether a request waits in the waiting queue,
	// rather than on a worker, while its KV blocks arrive from a remote prefill.
	QueuesKVTransfer() bool
	// NewMetricsAdapter builds the engine's own metrics adapter, registering
	// its collectors on registry. ctx must match the one passed to
	// metrics.NewMetricsBus.
	NewMetricsAdapter(ctx context.Context, registry *prometheus.Registry,
		logger logr.Logger, config common.Configuration) (metrics.MetricsAdapter, error)
	// NewKVEventEncoder builds the encoder that turns the block cache's
	// engine-independent events into this engine's KV-event wire format.
	NewKVEventEncoder(config common.Configuration) (kvcache.EventEncoder, error)
	// NewRequestTracer builds the tracer that exports this engine's span for
	// each finished request, or returns nil when config does not enable it.
	NewRequestTracer(config common.Configuration) (tracing.RequestTracer, error)
	// NewFakeMetrics returns a zero-valued FakeMetrics for this engine so
	// POST /admin/config can enable fake metrics at runtime when the process
	// was started without --fake-metrics. Engines that do not support fake
	// metrics return nil.
	NewFakeMetrics() common.FakeMetrics
	// EmbeddingInputLimit checks the engine's own parameters of a /v1/embeddings
	// request and returns the function applied to each of its inputs. That
	// function takes the token count of one input, and whether the input
	// arrived as text rather than as token ids, and returns how many leading
	// tokens the engine embeds, between 0 and the count, or its rejection of
	// the input.
	EmbeddingInputLimit(req *api.EmbeddingRequest, maxModelLen int) (func(tokenCount int, isText bool) (int, *api.Error), *api.Error)
}
