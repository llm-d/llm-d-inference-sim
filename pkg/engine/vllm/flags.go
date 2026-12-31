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
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/spf13/pflag"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

const dummy = " "

// loraYAML mirrors the "lora" block of a YAML config file, in vLLM's own
// wire format: LoraModules is a list of JSON-encoded common.LoraModule
// strings, matching the --lora-modules CLI flag's format.
type loraYAML struct {
	MaxLoras    int      `yaml:"max-loras"`
	MaxCPULoras int      `yaml:"max-cpu-loras"`
	LoraModules []string `yaml:"lora-modules"`
}

// loraLegacyFlatKeys are the top-level YAML keys accepted in place of a
// nested "lora" block, for backward compatibility.
var loraLegacyFlatKeys = []string{"max-loras", "max-cpu-loras", "lora-modules"}

// kvCacheYAML mirrors the "kvcache" block of a YAML config file, in vLLM's
// own wire format. Its field sequence must match common.KVCacheConfig's so
// the two are convertible (struct tags are ignored for conversion, so this
// is only a tag change, not a copy).
type kvCacheYAML struct {
	EnableKVCache           bool          `yaml:"enable-kvcache"`
	KVCacheSize             int           `yaml:"kv-cache-size"`
	KVCacheDType            string        `yaml:"kv-cache-dtype"`
	TokenBlockSize          int           `yaml:"block-size"`
	HashSeed                string        `yaml:"hash-seed"`
	ZMQEndpoint             string        `yaml:"zmq-endpoint"`
	ZMQTopic                string        `yaml:"zmq-topic"`
	KVEventsReplayEndpoint  string        `yaml:"kv-events-replay-endpoint"`
	KVEventsReplayQueueSize int           `yaml:"kv-events-replay-queue-size"`
	EventBatchSize          int           `yaml:"event-batch-size"`
	UseVllmMapEventFormat   bool          `yaml:"use-vllm-map-event-format"`
	KVEventFlushInterval    time.Duration `yaml:"kv-event-flush-interval"`
	KVEventDelay            time.Duration `yaml:"kv-event-delay"`
	KVEventDropRate         float64       `yaml:"kv-event-drop-rate"`
}

// kvCacheLegacyFlatKeys are the top-level YAML keys accepted in place of a
// nested "kvcache" block, for backward compatibility.
var kvCacheLegacyFlatKeys = []string{
	"enable-kvcache", "kv-cache-size", "kv-cache-dtype", "block-size", "hash-seed",
	"zmq-endpoint", "zmq-topic", "kv-events-replay-endpoint", "kv-events-replay-queue-size",
	"event-batch-size", "use-vllm-map-event-format",
	"kv-event-flush-interval", "kv-event-delay", "kv-event-drop-rate",
}

// kvEventsConfig holds the fields of vLLM's KVEventsConfig
// (vllm/config/kv_events.py).
type kvEventsConfig struct {
	EnableKVCacheEvents bool   `json:"enable_kv_cache_events"`
	Publisher           string `json:"publisher"`
	Endpoint            string `json:"endpoint"`
	ReplayEndpoint      string `json:"replay_endpoint"`
	BufferSteps         int    `json:"buffer_steps"`
	HWM                 int    `json:"hwm"`
	MaxQueueSize        int    `json:"max_queue_size"`
	Topic               string `json:"topic"`
}

// newKVEventsConfig returns vLLM's defaults. An unset publisher means "zmq"
// when the events are enabled, and has no effect when they are not.
func newKVEventsConfig() *kvEventsConfig {
	return &kvEventsConfig{Publisher: "zmq", Endpoint: "tcp://*:5557", BufferSteps: 10000}
}

// Apply implements common.KVEventsConfig.
func (c *kvEventsConfig) Apply(kv *common.KVCacheConfig) error {
	if c.Publisher != "zmq" && c.Publisher != "null" {
		return fmt.Errorf("publisher must be \"zmq\" or \"null\", got %q", c.Publisher)
	}
	if c.BufferSteps < 1 {
		return errors.New("buffer_steps must be at least 1")
	}
	if !c.EnableKVCacheEvents || c.Publisher == "null" {
		// An empty ZMQEndpoint turns the publisher off.
		kv.ZMQEndpoint = ""
		kv.KVEventsReplayEndpoint = ""
		return nil
	}
	if c.Endpoint == "" {
		return errors.New("endpoint must not be empty with the zmq publisher")
	}
	kv.ZMQEndpoint = c.Endpoint
	kv.ZMQTopic = c.Topic
	kv.KVEventsReplayEndpoint = c.ReplayEndpoint
	kv.KVEventsReplayQueueSize = c.BufferSteps
	return nil
}

// deprecatedKVEventsKeys returns the settings kv-events-config replaces that the
// command line or the config file sets, in either layout of the file.
func deprecatedKVEventsKeys(rawYAML map[string]any) []string {
	kvcache, _ := rawYAML["kvcache"].(map[string]any)
	var keys []string
	for _, key := range []string{"zmq-endpoint", "zmq-topic", "kv-events-replay-endpoint", "kv-events-replay-queue-size"} {
		_, flat := rawYAML[key]
		_, nested := kvcache[key]
		if flat || nested || common.GetParamValueFromArgs(key) != nil {
			keys = append(keys, key)
		}
	}
	return keys
}

// BindFlags registers the vLLM-specific CLI flags on f and builds the config
// groups whose wire format this engine owns. The YAML is read before the flags
// that bind to it are registered, so each flag's pflag default reflects the
// config file and an explicit flag then overrides it. Must be called before
// f.Parse.
func (Engine) BindFlags(f *pflag.FlagSet, cfg *common.Configuration, rawYAML map[string]any) error {
	// lora-modules and fake-metrics take multiple space-separated JSON strings,
	// which pflag cannot bind directly, so their values are pre-scanned from
	// os.Args.
	loraModuleNames := common.GetParamValueFromArgs("lora-modules")
	fakeMetricsStrings := common.GetParamValueFromArgs("fake-metrics")
	// kv-events-config is pre-scanned too, so that it is applied before the
	// flags it maps onto are registered and an explicit one still overrides it.
	kvEventsConfigValues := common.KVEventsConfigFromArgs()

	if keys := deprecatedKVEventsKeys(rawYAML); keys != nil {
		cfg.Warnings = append(cfg.Warnings, "Deprecated settings in use: "+strings.Join(keys, ", ")+
			". Use "+common.KVEventsConfigParam+" instead.")
	}

	if err := unmarshalYAMLGroups(cfg, rawYAML); err != nil {
		return err
	}
	if err := common.UnmarshalYAMLKey(rawYAML, "enable-reasoning-parser", &cfg.EnableReasoningParser); err != nil {
		return err
	}
	delete(rawYAML, "enable-reasoning-parser")
	if err := common.ApplyKVEventsConfig(&cfg.KVCache, kvEventsConfigValues, rawYAML, newKVEventsConfig()); err != nil {
		return err
	}

	if err := common.UnmarshalYAMLKey(rawYAML, "max-num-queued-reqs", &cfg.MaxNumQueuedReqs); err != nil {
		return err
	}
	delete(rawYAML, "max-num-queued-reqs")

	registerFlags(f, cfg)

	if err := declareFields(f, cfg, rawYAML); err != nil {
		return err
	}

	if fakeMetricsStrings != nil {
		if len(fakeMetricsStrings) == 0 || fakeMetricsStrings[0] == "" {
			return errors.New("--fake-metrics requires a JSON value")
		}
		// The flag replaces the whole struct (its JSON "loras" key maps straight
		// onto LoraMetrics), so a YAML-configured value is superseded, not merged.
		if err := unmarshalFakeMetrics(cfg, fakeMetricsStrings[0]); err != nil {
			return err
		}
	}

	if loraModuleNames != nil {
		if err := unmarshalLoras(cfg, loraModuleNames); err != nil {
			return err
		}
	}

	return nil
}

// declareFields names the three core fields the engines disagree on the name
// of, under vLLM's names: max_model_len and max_num_seqs are EngineArgs fields
// in vllm/engine/arg_utils.py, while a limit of the waiting queue alone has no
// vLLM counterpart and carries the simulator's own name.
func declareFields(f *pflag.FlagSet, cfg *common.Configuration, rawYAML map[string]any) error {
	if err := common.DeclareConfigIntField(f, rawYAML, cfg, common.FieldContextWindow,
		&cfg.MaxModelLen, "max-model-len",
		"Model's context window, maximum number of tokens in a single request including input and output"); err != nil {
		return err
	}
	if err := common.DeclareConfigIntField(f, rawYAML, cfg, common.FieldConcurrency,
		&cfg.MaxNumSeqs, "max-num-seqs",
		"Maximum number of inference requests that could be processed at the same time"); err != nil {
		return err
	}
	return common.DeclareConfigIntField(f, rawYAML, cfg, common.FieldQueueLength,
		&cfg.MaxWaitingQueueLength, "max-waiting-queue-length",
		"Maximum length of inference requests waiting queue")
}

// registerFlags declares this engine's CLI flags on f, defaulting each to the
// value cfg already holds so a config file's setting survives an unset flag.
func registerFlags(f *pflag.FlagSet, cfg *common.Configuration) {
	common.AddToggle(f, &cfg.StrictRequestValidation,
		"strict", "Validate OpenAI completion requests against vLLM-compatible constraints", "Disable strict request validation")
	common.AddToggle(f, &cfg.EnableReasoningParser,
		"enable-reasoning-parser", "Include reasoning token details in chat completion usage", "Omit reasoning token details from chat completion usage")
	common.AddToggle(f, &cfg.EnablePromptTokenIDs,
		"enable-prompt-token-ids", "Use a chat completion's kv_transfer_params.prompt_token_ids as its prompt",
		"Render a chat completion's messages even when it carries kv_transfer_params.prompt_token_ids")
	f.IntVar(&cfg.Lora.MaxLoras, "max-loras", cfg.Lora.MaxLoras, "Maximum number of LoRAs in a single batch")
	f.IntVar(&cfg.Lora.MaxCPULoras, "max-cpu-loras", cfg.Lora.MaxCPULoras, "Maximum number of LoRAs to store in CPU memory")

	common.AddToggle(f, &cfg.KVCache.EnableKVCache,
		"enable-kvcache", "Enable KV cache simulation", "Disable KV cache simulation")
	f.IntVar(&cfg.KVCache.KVCacheSize, "kv-cache-size", cfg.KVCache.KVCacheSize, "Maximum number of token blocks in kv cache")
	f.StringVar(&cfg.KVCache.KVCacheDType, "kv-cache-dtype", cfg.KVCache.KVCacheDType, "KV cache dtype reported in vLLM-compatible metrics")
	f.Float64Var(&cfg.GlobalCacheHitThreshold, "global-cache-hit-threshold", cfg.GlobalCacheHitThreshold, "Default cache hit threshold [0, 1] for all requests. If a request specifies cache_hit_threshold, it takes precedence")
	f.IntVar(&cfg.KVCache.TokenBlockSize, "block-size", cfg.KVCache.TokenBlockSize, "Token block size for contiguous chunks of tokens, possible values: 8,16,32,64,128")
	f.StringVar(&cfg.KVCache.HashSeed, "hash-seed", cfg.KVCache.HashSeed,
		"Seed for hash generation (if omitted on the command line, "+pythonHashSeedEnv+" may set it; see docs)")
	f.StringVar(&cfg.KVCache.ZMQEndpoint, "zmq-endpoint", cfg.KVCache.ZMQEndpoint, "ZMQ address to publish events")
	f.StringVar(&cfg.KVCache.ZMQTopic, "zmq-topic", cfg.KVCache.ZMQTopic, "ZMQ topic to publish KV-cache events under (empty uses the default kv@<ip>:<port>@<model>)")
	f.StringVar(&cfg.KVCache.KVEventsReplayEndpoint, "kv-events-replay-endpoint", cfg.KVCache.KVEventsReplayEndpoint, "ZMQ ROUTER address to bind for receiving KV events replay requests (empty disables)")
	f.IntVar(&cfg.KVCache.KVEventsReplayQueueSize, "kv-events-replay-queue-size", cfg.KVCache.KVEventsReplayQueueSize, "Max number of event batches held in the replay queue; oldest dropped when full")
	f.IntVar(&cfg.KVCache.EventBatchSize, "event-batch-size", cfg.KVCache.EventBatchSize, "Maximum number of kv-cache events to be sent together")
	common.AddToggle(f, &cfg.KVCache.UseVllmMapEventFormat,
		"use-vllm-map-event-format", "Encode KV cache events as msgpack maps with named fields (vLLM PR #42892 format) instead of positional arrays", "Encode KV cache events as positional arrays")
	f.DurationVar(&cfg.KVCache.KVEventFlushInterval, "kv-event-flush-interval", cfg.KVCache.KVEventFlushInterval, "Maximum time to buffer KV-cache events before flushing a partial batch (0 flushes immediately per event)")
	f.DurationVar(&cfg.KVCache.KVEventDelay, "kv-event-delay", cfg.KVCache.KVEventDelay, "Fixed delay added before publishing each KV-cache event batch over ZMQ")
	f.Float64Var(&cfg.KVCache.KVEventDropRate, "kv-event-drop-rate", cfg.KVCache.KVEventDropRate, "Probability [0, 1] of skipping a live ZMQ PUB send for a KV-cache event batch while still advancing its sequence number (seeded by --seed)")

	f.Var(optionalInt{&cfg.MaxNumQueuedReqs}, "max-num-queued-reqs",
		"Maximum number of requests, waiting or running, at the same time; more are rejected with 503 (no limit if omitted)")
	common.AddToggle(f, &cfg.EnableSleepMode, "enable-sleep-mode", "Enable sleep mode", "Disable sleep mode")
	f.StringVar(&cfg.OTLPTracesEndpoint, "otlp-traces-endpoint", cfg.OTLPTracesEndpoint, "OTLP/gRPC endpoint to export request trace spans to (empty disables)")

	f.DurationVar(&cfg.FakeMetricsRefreshInterval, "fake-metrics-refresh-interval", cfg.FakeMetricsRefreshInterval,
		"Defines how often function-based fake metrics are recalculated, defaults to 100ms")

	common.AddToggle(f, &cfg.MMEncoderOnly,
		"mm-encoder-only", "Skip the language component of the model", "Don't skip the language component of the model")
	f.IntVar(&cfg.EncoderCacheSize, "encoder-cache-size", cfg.EncoderCacheSize,
		"Size of the simulated multimodal encoder cache in encoder embeddings, used with --mm-encoder-only (0 disables the cache)")

	// Accepted for vLLM command-line compatibility and ignored: nothing in the
	// simulator reads them back, so they bind to one throwaway sink per type
	// rather than to a Configuration field.
	var dummyString string
	var dummyBool bool
	var dummyInt int
	f.StringVar(&dummyString, "mm-processor-kwargs", "", "Arguments to be forwarded to the model's processor for multi-modal data, ignored")
	f.StringVar(&dummyString, "ec-transfer-config", "", "Configuration for distributed EC cache transfer, ignored")
	common.AddToggle(f, &dummyBool,
		"enforce-eager", "Always use eager-mode PyTorch, ignored", "Don't always use eager-mode PyTorch, ignored")
	common.AddToggle(f, &dummyBool,
		"enable-prefix-caching", "Enable prefix caching, ignored", "Disable prefix caching, ignored")
	f.StringVar(&dummyString, "collect-detailed-traces", "", "Modules to collect detailed traces for, ignored")
	f.IntVar(&dummyInt, "tensor-parallel-size", 0, "Number of tensor parallel replicas, ignored")

	// Declared only so they appear in --help; BindFlags pre-scans their values.
	var dummyMultiString multiString
	f.Var(&dummyMultiString, "lora-modules", "List of LoRA adapters (a list of space-separated JSON strings)")
	f.Lookup("lora-modules").NoOptDefVal = dummy
	f.Lookup("lora-modules").DefValue = ""
	f.Var(&dummyMultiString, "fake-metrics", "A set of metrics to report to Prometheus instead of the real metrics")
	f.Lookup("fake-metrics").NoOptDefVal = dummy
	f.Lookup("fake-metrics").DefValue = ""
	f.StringVar(&dummyString, common.KVEventsConfigParam, "",
		"KV-cache event publisher settings as JSON, as vLLM's --kv-events-config: endpoint, topic, replay_endpoint "+
			"and buffer_steps set zmq-endpoint, zmq-topic, kv-events-replay-endpoint and kv-events-replay-queue-size")
}

// unmarshalYAMLGroups builds the config groups whose YAML wire format this
// engine owns (lora, kvcache, fake-metrics) from a config file's raw tree,
// folding each group's legacy flat layout into its nested block first. rawYAML
// is nil when no --config file was given.
//
// Each group is deleted from rawYAML once read. That is how this engine claims
// it: the parser rejects every key still in the tree once BindFlags returns,
// since nothing else will ever look at it.
func unmarshalYAMLGroups(cfg *common.Configuration, rawYAML map[string]any) error {
	if rawYAML == nil {
		return nil
	}

	if err := common.FoldLegacyKeys(rawYAML, "lora", loraLegacyFlatKeys); err != nil {
		return err
	}
	// Seeded from the current values so keys the block omits keep their
	// defaults, while an explicit zero still comes through to be rejected by
	// ValidateConfig rather than silently ignored.
	ly := loraYAML{MaxLoras: cfg.Lora.MaxLoras, MaxCPULoras: cfg.Lora.MaxCPULoras}
	if err := common.UnmarshalYAMLKey(rawYAML, "lora", &ly); err != nil {
		return err
	}
	cfg.Lora.MaxLoras = ly.MaxLoras
	cfg.Lora.MaxCPULoras = ly.MaxCPULoras
	if err := unmarshalLoras(cfg, ly.LoraModules); err != nil {
		return err
	}
	delete(rawYAML, "lora")

	if err := common.FoldLegacyKeys(rawYAML, "kvcache", kvCacheLegacyFlatKeys); err != nil {
		return err
	}
	kv := kvCacheYAML(cfg.KVCache)
	if err := common.UnmarshalYAMLKey(rawYAML, "kvcache", &kv); err != nil {
		return err
	}
	cfg.KVCache = common.KVCacheConfig(kv)
	delete(rawYAML, "kvcache")

	// Unmarshaled into vLLM's concrete type here, since encoding/yaml cannot
	// allocate one into the FakeMetrics interface itself. There is no legacy
	// flat layout to fold. A present but empty block carries a nil value and
	// must leave fake metrics unset: reporting fake metrics suppresses every
	// real metric.
	if v, ok := rawYAML["fake-metrics"]; ok && v != nil {
		fm := &VLLMFakeMetrics{}
		if err := common.UnmarshalYAMLKey(rawYAML, "fake-metrics", fm); err != nil {
			return err
		}
		if err := unmarshalLoraFakeMetrics(fm); err != nil {
			return err
		}
		cfg.FakeMetrics = fm
	}
	// Deleted outside the branch above: an empty block is a supported way to
	// leave fake metrics unset, so it is claimed even though nothing was read.
	delete(rawYAML, "fake-metrics")

	// Settings with no group of their own, whose flags this engine registers
	// and whose behavior it implements: sleep mode needs this engine's dev-mode
	// env var and its /sleep routes, the encoder-only mode is vLLM's spelling
	// for skipping the language component, forwarded prompt ids are a vLLM
	// kv_transfer_params field, and the exported trace span is vLLM's.
	if err := claimBool(rawYAML, "enable-sleep-mode", &cfg.EnableSleepMode); err != nil {
		return err
	}
	if err := claimBool(rawYAML, "mm-encoder-only", &cfg.MMEncoderOnly); err != nil {
		return err
	}
	if err := claimBool(rawYAML, "enable-prompt-token-ids", &cfg.EnablePromptTokenIDs); err != nil {
		return err
	}
	if err := common.UnmarshalYAMLKey(rawYAML, "otlp-traces-endpoint", &cfg.OTLPTracesEndpoint); err != nil {
		return err
	}
	delete(rawYAML, "otlp-traces-endpoint")
	if err := common.UnmarshalYAMLKey(rawYAML, "encoder-cache-size", &cfg.EncoderCacheSize); err != nil {
		return err
	}
	delete(rawYAML, "encoder-cache-size")

	return nil
}

// claimBool reads one top-level boolean key of raw into out and claims it. A
// key that is absent, or present with no value, leaves out as it was.
func claimBool(raw map[string]any, key string, out *bool) error {
	if err := common.UnmarshalYAMLKey(raw, key, out); err != nil {
		return err
	}
	delete(raw, key)
	return nil
}

// optionalInt is the flag value of an integer that is nil unless it is set.
type optionalInt struct {
	value **int
}

func (o optionalInt) String() string {
	if o.value == nil || *o.value == nil {
		return ""
	}
	return strconv.Itoa(**o.value)
}

func (o optionalInt) Set(s string) error {
	n, err := strconv.Atoi(s)
	if err != nil {
		return err
	}
	*o.value = &n
	return nil
}

func (optionalInt) Type() string { return "int" }

// multiString registers a flag that takes multiple space-separated JSON
// strings, so it appears in --help; the values themselves are pre-scanned
// from os.Args via common.GetParamValueFromArgs.
type multiString struct {
	values []string
}

func (l *multiString) String() string {
	return ""
}

func (l *multiString) Set(val string) error {
	l.values = append(l.values, val)
	return nil
}

func (l *multiString) Type() string {
	return "strings"
}

// unmarshalLoras reconciles loraModuleNames (raw JSON strings, from a YAML
// config file's "lora" block or the --lora-modules flag) into cfg.Lora.LoraModules.
func unmarshalLoras(cfg *common.Configuration, loraModuleNames []string) error {
	cfg.Lora.LoraModules = make([]common.LoraModule, 0)
	for _, jsonStr := range loraModuleNames {
		var lora common.LoraModule
		if err := json.Unmarshal([]byte(jsonStr), &lora); err != nil {
			return err
		}
		cfg.Lora.LoraModules = append(cfg.Lora.LoraModules, lora)
	}
	return nil
}

// unmarshalFakeMetrics parses the --fake-metrics flag's JSON string into cfg.FakeMetrics.
func unmarshalFakeMetrics(cfg *common.Configuration, fakeMetricsString string) error {
	var metrics *VLLMFakeMetrics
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

// unmarshalLoraFakeMetrics reconciles fm.LorasString (raw JSON strings, from
// a YAML config file) into fm.LoraMetrics.
func unmarshalLoraFakeMetrics(fm *VLLMFakeMetrics) error {
	if fm.LorasString == nil {
		return nil
	}
	fm.LoraMetrics = make([]common.LorasMetrics, 0)
	for _, jsonStr := range fm.LorasString {
		var lora common.LorasMetrics
		if err := json.Unmarshal([]byte(jsonStr), &lora); err != nil {
			return err
		}
		fm.LoraMetrics = append(fm.LoraMetrics, lora)
	}
	return nil
}
