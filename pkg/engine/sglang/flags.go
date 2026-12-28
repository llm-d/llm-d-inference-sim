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
	"encoding/json"
	"errors"
	"fmt"

	"github.com/spf13/pflag"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// kvEventsConfig holds the fields of sglang's KVEventsConfig
// (python/sglang/srt/disaggregation/kv_events.py).
type kvEventsConfig struct {
	Publisher      string `json:"publisher"`
	Endpoint       string `json:"endpoint"`
	ReplayEndpoint string `json:"replay_endpoint"`
	BufferSteps    int    `json:"buffer_steps"`
	HWM            int    `json:"hwm"`
	MaxQueueSize   int    `json:"max_queue_size"`
	Topic          string `json:"topic"`
	// Bind is nil when it was not given: the endpoint then decides.
	Bind   *bool  `json:"bind"`
	Format string `json:"format"`
}

// newKVEventsConfig returns sglang's defaults, which publish nothing.
func newKVEventsConfig() *kvEventsConfig {
	return &kvEventsConfig{Publisher: "null", Endpoint: "tcp://*:5557", BufferSteps: 10000, Format: "default"}
}

// Apply implements common.KVEventsConfig.
func (c *kvEventsConfig) Apply(kv *common.KVCacheConfig) error {
	if c.Publisher != "zmq" && c.Publisher != "null" {
		return fmt.Errorf("publisher must be \"zmq\" or \"null\", got %q", c.Publisher)
	}
	if c.Format != "default" {
		return fmt.Errorf("format %q is not supported: events are sent in SGLang's default format", c.Format)
	}
	if c.BufferSteps < 1 {
		return errors.New("buffer_steps must be at least 1")
	}
	if c.Publisher == "null" {
		// An empty ZMQEndpoint turns the publisher off.
		kv.ZMQEndpoint = ""
		kv.KVEventsReplayEndpoint = ""
		return nil
	}
	if c.Endpoint == "" {
		return errors.New("endpoint must not be empty with the zmq publisher")
	}
	if binds := common.EndpointBinds(c.Endpoint); c.Bind != nil && *c.Bind != binds {
		mode := "dials"
		if binds {
			mode = "binds"
		}
		return fmt.Errorf("bind is %t, but the publisher %s %s: it binds only when the endpoint contains * or ::, or starts with ipc:// or inproc://",
			*c.Bind, mode, c.Endpoint)
	}
	kv.ZMQEndpoint = c.Endpoint
	kv.ZMQTopic = c.Topic
	kv.KVEventsReplayEndpoint = c.ReplayEndpoint
	kv.KVEventsReplayQueueSize = c.BufferSteps
	return nil
}

// BindFlags registers this engine's own CLI flags and builds the config groups
// whose wire format it owns. Must be called before f.Parse.
//
// What it registers is this engine's name for each of the three core fields the
// engines disagree on the name of, the KV-cache toggle with sglang's
// --page-size, the metrics toggle, which sglang spells --enable-metrics and
// defaults to off, the request tracing, the request header overrides, the fake-metrics flags, and
// the simulator's own --strict toggle. LoRA is not among them: its
// flags are spelled per engine, so this engine registers none until it has its
// own.
func (Engine) BindFlags(f *pflag.FlagSet, cfg *common.Configuration, rawYAML map[string]any) error {
	// fake-metrics takes multiple space-separated JSON strings, which pflag
	// cannot bind directly, so its value is pre-scanned from os.Args.
	fakeMetricsStrings := common.GetParamValueFromArgs("fake-metrics")
	// kv-events-config is pre-scanned as vLLM mode does it, though this engine
	// registers none of the flags it maps onto.
	kvEventsConfigValues := common.KVEventsConfigFromArgs()

	if err := claimYAMLKeys(cfg, rawYAML); err != nil {
		return err
	}
	if err := common.ApplyKVEventsConfig(&cfg.KVCache, kvEventsConfigValues, rawYAML, newKVEventsConfig()); err != nil {
		return err
	}

	if err := declareFields(f, cfg, rawYAML); err != nil {
		return err
	}

	// Registered after the config file has been read, so each flag's default is
	// the file's value and an explicit flag still overrides it.
	common.AddToggle(f, &cfg.KVCache.EnableKVCache,
		"enable-kvcache", "Enable KV cache simulation", "Disable KV cache simulation")
	f.IntVar(&cfg.KVCache.TokenBlockSize, "page-size", cfg.KVCache.TokenBlockSize,
		"Number of tokens in a KV-cache page, the block size of the simulated KV cache")
	common.AddToggle(f, &cfg.EnableMetrics,
		"enable-metrics", "Enable Prometheus metrics", "Disable Prometheus metrics")
	common.AddToggle(f, &cfg.StrictRequestValidation,
		"strict", "Validate requests against SGLang-compatible constraints", "Disable strict request validation")
	common.AddToggle(f, &cfg.EnableTrace,
		"enable-trace", "Enable exporting request trace spans", "Disable exporting request trace spans")
	f.StringVar(&cfg.OTLPTracesEndpoint, "otlp-traces-endpoint", cfg.OTLPTracesEndpoint,
		"OTLP/gRPC endpoint to export request trace spans to with --enable-trace")

	f.BoolVar(&cfg.EnableRequestHeaderOverrides, headerOverridesFlag, cfg.EnableRequestHeaderOverrides,
		"Let the x-override-routed-dp-rank header replace routed_dp_rank on /generate")

	if fakeMetricsStrings != nil {
		if len(fakeMetricsStrings) == 0 {
			return errors.New("--fake-metrics requires a JSON value")
		}
		// The flag replaces the whole struct, so a YAML-configured value is
		// superseded, not merged.
		if err := unmarshalFakeMetrics(cfg, fakeMetricsStrings[0]); err != nil {
			return err
		}
	}
	var fakeMetricsValues []string
	f.StringArrayVar(&fakeMetricsValues, "fake-metrics", nil,
		"A set of metrics to report to Prometheus instead of the real metrics")
	f.Lookup("fake-metrics").NoOptDefVal = " "
	f.Lookup("fake-metrics").DefValue = ""

	f.DurationVar(&cfg.FakeMetricsRefreshInterval, "fake-metrics-refresh-interval", cfg.FakeMetricsRefreshInterval,
		"Defines how often function-based fake metrics are recalculated, defaults to 100ms")

	// Declared only so it appears in --help; its value was pre-scanned above.
	var kvEventsConfig string
	f.StringVar(&kvEventsConfig, common.KVEventsConfigParam, "",
		"KV-cache event publisher settings as JSON, as SGLang's --kv-events-config; events are published only with \"publisher\": \"zmq\"")

	return nil
}

// unmarshalFakeMetrics parses the --fake-metrics flag's JSON string into
// cfg.FakeMetrics.
func unmarshalFakeMetrics(cfg *common.Configuration, fakeMetricsString string) error {
	var metrics *SGLangFakeMetrics
	if err := json.Unmarshal([]byte(fakeMetricsString), &metrics); err != nil {
		return err
	}
	if metrics == nil {
		// A JSON null decodes to a nil pointer, which would leave the
		// FakeMetrics interface non-nil while holding nothing to read.
		return nil
	}
	cfg.FakeMetrics = metrics
	return nil
}

// declareFields names the three core fields the engines disagree on the name
// of, under sglang's names: the field declarations in sglang's arg_groups/fields
// are context_length in model.py, and max_running_requests and
// max_queued_requests in schedule.py.
func declareFields(f *pflag.FlagSet, cfg *common.Configuration, rawYAML map[string]any) error {
	if err := common.DeclareConfigIntField(f, rawYAML, cfg, common.FieldContextWindow,
		&cfg.MaxModelLen, "context-length",
		"Model's context window, maximum number of tokens in a single request including input and output"); err != nil {
		return err
	}
	if err := common.DeclareConfigIntField(f, rawYAML, cfg, common.FieldConcurrency,
		&cfg.MaxNumSeqs, "max-running-requests",
		"Maximum number of inference requests that could be processed at the same time"); err != nil {
		return err
	}
	return common.DeclareConfigIntField(f, rawYAML, cfg, common.FieldQueueLength,
		&cfg.MaxWaitingQueueLength, "max-queued-requests",
		"Maximum length of inference requests waiting queue")
}

// claimBool reads key out of raw into out, leaving out at its current value for
// a valueless "key:" the way unmarshaling a null into a bool does, and claims
// the key either way.
func claimBool(raw map[string]any, key string, out *bool) error {
	v, ok := raw[key]
	if ok && v != nil {
		enabled, isBool := v.(bool)
		if !isBool {
			return fmt.Errorf("%s must be a boolean, got '%v'", key, v)
		}
		*out = enabled
	}
	delete(raw, key)
	return nil
}

// claimYAMLKeys reads this engine's own flat config-file keys out of a config
// file's raw tree: the booleans whose flags BindFlags registers, page-size,
// otlp-traces-endpoint, and the fake-metrics block. rawYAML is nil when no
// --config file was given; indexing and deleting a nil map are both no-ops.
//
// Only the flat enable-kvcache and page-size keys are claimed. A nested kvcache
// block carries the rest of the group, whose names this engine cannot commit to
// yet, so leaving the block unclaimed reports it, which is the honest outcome.
func claimYAMLKeys(cfg *common.Configuration, rawYAML map[string]any) error {
	if err := claimBool(rawYAML, "enable-kvcache", &cfg.KVCache.EnableKVCache); err != nil {
		return err
	}
	if err := claimBool(rawYAML, "enable-metrics", &cfg.EnableMetrics); err != nil {
		return err
	}
	if err := claimBool(rawYAML, "enable-trace", &cfg.EnableTrace); err != nil {
		return err
	}
	if err := common.UnmarshalYAMLKey(rawYAML, "otlp-traces-endpoint", &cfg.OTLPTracesEndpoint); err != nil {
		return err
	}
	delete(rawYAML, "otlp-traces-endpoint")

	if err := claimBool(rawYAML, headerOverridesFlag, &cfg.EnableRequestHeaderOverrides); err != nil {
		return err
	}

	if err := common.UnmarshalYAMLKey(rawYAML, "page-size", &cfg.KVCache.TokenBlockSize); err != nil {
		return err
	}
	delete(rawYAML, "page-size")

	// Unmarshaled into this engine's concrete type here, since encoding/yaml
	// cannot allocate one into the FakeMetrics interface itself. A present but
	// empty block carries a nil value and must leave fake metrics unset:
	// reporting fake metrics suppresses every real metric, so a block with
	// everything commented out must not turn them on.
	if v, ok := rawYAML["fake-metrics"]; ok && v != nil {
		fm := &SGLangFakeMetrics{}
		if err := common.UnmarshalYAMLKey(rawYAML, "fake-metrics", fm); err != nil {
			return err
		}
		cfg.FakeMetrics = fm
	}
	// Deleted outside the branch above: an empty block is a supported way to
	// leave fake metrics unset, so it is claimed even though nothing was read.
	delete(rawYAML, "fake-metrics")

	return nil
}
