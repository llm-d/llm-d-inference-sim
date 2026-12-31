/*
Copyright 2025 The llm-d-inference-sim Authors.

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

package common

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"reflect"
	"slices"
	"sort"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/spf13/pflag"
	"gopkg.in/yaml.v3"
)

const (
	ModeRandom = "random"
	ModeEcho   = "echo"

	// Failure type constants
	FailureTypeRateLimit      = "rate_limit"
	FailureTypeInvalidAPIKey  = "invalid_api_key"
	FailureTypeContextLength  = "context_length"
	FailureTypeServerError    = "server_error"
	FailureTypeInvalidRequest = "invalid_request"
	FailureTypeModelNotFound  = "model_not_found"

	// Policies for a decode request whose KV lease has run out
	KVLeaseExpiredPolicyFail    = "fail"
	KVLeaseExpiredPolicyCorrupt = "corrupt"

	// Mid-stream failure type constants
	StreamFailureTypeAbort      = "abort"
	StreamFailureTypeDisconnect = "disconnect"
	StreamFailureTypeErrorEvent = "error_event"
	StreamFailureTypeStall      = "stall"

	StopFinishReason           = "stop"
	LengthFinishReason         = "length"
	ToolsFinishReason          = "tool_calls"
	RemoteDecodeFinishReason   = "remote_decode"
	CacheThresholdFinishReason = "cache_threshold"
	AbortFinishReason          = "abort"

	ChatCmplToolIDPrefix = "chatcmpl-tool-"
	MessagesToolIDPrefix = "toolu_"

	podIPEnv = "POD_IP"

	DefaultLatencyCalculator        = ""
	ConstantLatencyCalculator       = "constant"
	PerPromptTokenLatencyCalculator = "per-token"

	DefaultDSTableName = "llmd"

	// DefaultEngineName is the engine backend simulated when none is requested.
	DefaultEngineName = "vllm"

	// DefaultPort is the port the simulator listens on when none is configured.
	DefaultPort = 8000
)

var (
	// ValidStreamFailureTypes lists the mid-stream failure types, sorted so that
	// a seeded run draws the same sequence of types.
	ValidStreamFailureTypes = []string{
		StreamFailureTypeAbort, StreamFailureTypeDisconnect, StreamFailureTypeErrorEvent, StreamFailureTypeStall,
	}

	RequiredFinishReasons = []string{
		StopFinishReason,
		LengthFinishReason,
		ToolsFinishReason,
		RemoteDecodeFinishReason,
		CacheThresholdFinishReason,
		AbortFinishReason,
	}

	ValidFinishReasons = map[string]struct{}{
		StopFinishReason:           {},
		LengthFinishReason:         {},
		ToolsFinishReason:          {},
		RemoteDecodeFinishReason:   {},
		CacheThresholdFinishReason: {},
		AbortFinishReason:          {},
	}
)

// FakeMetrics is implemented by each engine's own fake-metrics configuration,
// since the set of fields an engine can fake mirrors that engine's own real
// metrics. Configuration.FakeMetrics holds this interface; the concrete
// implementations live with their engine (vLLM's is in
// pkg/engine/vllm/fakemetrics). The engine-neutral value primitives those
// implementations are built from (FakeMetricWithFunction, FunctionInfo,
// LorasMetrics) stay in this package.
type FakeMetrics interface {
	// Validate checks the fake-metrics configuration. Called by the active
	// engine's ValidateConfig.
	Validate() error
	// New returns a fresh, zero-valued instance of the same concrete type.
	// encoding/json cannot allocate a concrete type into a bare interface
	// field on its own, so Configuration.Copy and Configuration.Update use
	// New to pre-seed the target's FakeMetrics field before unmarshaling.
	New() FakeMetrics
}

type Configuration struct {
	// Model defines the current base model name
	Model string `yaml:"model" json:"model"`
	// EngineName is the inference engine backend being simulated. Resolved and
	// checked against the set of registered engines before this Configuration
	// is built (see ResolveEngineName and engine.Select).
	EngineName string `yaml:"engine" json:"engine"`
	// Mode defines the simulator response generation mode, valid values: echo, random
	Mode string `yaml:"mode" json:"mode"`

	// IP defines on which IP the simulator runs, loaded from env
	IP string
	// Port defines on which port the simulator runs
	Port int `yaml:"port" json:"port"`
	// StreamInterval is the number of tokens sent per streamed chunk after the first token
	StreamInterval int `yaml:"stream-interval" json:"stream-interval"`

	// DisplayModelName defines the model name that will be shown in API responses
	// If ServedModelNames are not set, it defaults to the value of Model
	DisplayModelName string
	// ServedModelNames is one or many model names exposed by the API
	ServedModelNames []string `yaml:"served-model-name" json:"served-model-name"`

	// The three settings below are the ones the engines disagree on the name of.
	// The core keeps the field, its default and its validation, and the active
	// engine declares all three (see DeclareConfigIntField), which is what names
	// them: yaml:"-" keeps the generic loader in load() from claiming any one
	// engine's key, there is no core flag, and the json key is a placeholder
	// that fieldNames replaces with the engine's name for external display.

	// MaxNumSeqs is maximum number of sequences per iteration (the maximum
	// number of inference requests that could be processed at the same time)
	MaxNumSeqs int `yaml:"-" json:"max-concurrent-requests"`
	// MaxWaitingQueueLength defines maximum size of waiting requests queue
	MaxWaitingQueueLength int `yaml:"-" json:"max-queue-length"`
	// MaxModelLen is the model's context window, the maximum number of tokens
	// in a single request including input and output. Default value is 1024.
	MaxModelLen int `yaml:"-" json:"context-window"`

	// fieldNames records the name the active engine gave each of the three
	// fields above, keyed by the field's json key, so that /admin/config and the
	// startup log report them the way the running engine names them. Unexported,
	// so it is neither loaded from a config file nor reported as a field of its
	// own; Copy carries it by hand for that reason.
	fieldNames map[string]string

	// Lora groups the LoRA adapter settings. Constructed entirely by the active
	// engine (see Engine.ApplyDefaults and Engine.BindFlags), since both the
	// defaults and the CLI/YAML wire format for LoRA adapters are
	// engine-specific; yaml:"-" stops the generic loader in load() from
	// claiming the "lora" key and descending into a struct whose fields no
	// longer carry the wire format's yaml tags.
	Lora LoraConfig `yaml:"-" json:"lora"`

	// PodNameSpace specifies the Kubernetes namespace in which the simulator pod is running.
	// Useful for multi-namespace deployments and resource scoping.
	// Set by env variable POD_NAMESPACE
	PodNameSpace string
	// PodName specifies the name of the pod running the simulator instance.
	// Used for identification in Kubernetes environments.
	// Set by env variable POD_NAME
	PodName string
	// DevMode enables the engine's development-only features, which is what
	// gates sleep mode. Set by the active engine from its own environment
	// variable (see Engine.ApplyEnv); an engine whose equivalent endpoints are
	// always available sets it unconditionally.
	DevMode bool

	// Latencies groups the request-latency simulation parameters. YAML and JSON
	// both nest it under "latencies"; both a YAML config file (via load's
	// foldLegacyKeys) and a POST /admin/config body (via Update's
	// foldFlatLatencies) still accept the legacy flat top-level keys too,
	// folded into "latencies" before unmarshalling into a Configuration.
	Latencies LatenciesConfig `yaml:"latencies" json:"latencies"`
	// LatencyCalculator is the name of the latency calculator to use in the simulation of the response latencies.
	// The default calculation is based on the current load of the simulator and on the configured latency
	// parameters, e.g., time-to-first-token and prefill-time-per-token. It is a top-level flag, not part of
	// LatenciesConfig, since it selects a calculation strategy rather than a latency value.
	LatencyCalculator string `yaml:"latency-calculator" json:"latency-calculator" admin:"configurable" rebuild:"latency"`

	// Seed defines random seed for operations
	Seed int64 `yaml:"seed" json:"seed"`

	// ToolCalls groups the tool-call generation parameters.
	ToolCalls ToolCallConfig `yaml:"tool-calls" json:"tool-calls"`

	// GlobalCacheHitThreshold is the default cache hit threshold (0-1] for all requests.
	// If a request specifies cache_hit_threshold, it takes precedence over this global value.
	GlobalCacheHitThreshold float64 `yaml:"global-cache-hit-threshold" json:"global-cache-hit-threshold"`

	// KVLeaseDuration is how long the KV blocks of a prefill stay readable by a
	// decode request, 0 means without limit
	KVLeaseDuration time.Duration `yaml:"kv-lease-duration" json:"kv-lease-duration"`
	// KVLeaseExpiredPolicy is what a decode request gets when it arrives after
	// the lease in its kv_transfer_params has run out: "fail" or "corrupt"
	KVLeaseExpiredPolicy string `yaml:"kv-lease-expired-policy" json:"kv-lease-expired-policy"`

	// KVCache groups KV-cache sizing, hashing, and ZMQ event settings. KV-cache
	// transfer latencies and the global cache-hit threshold are configured
	// separately. Constructed entirely by the active engine (see
	// Engine.ApplyDefaults and Engine.BindFlags); yaml:"-" stops the generic
	// loader in load() from claiming the "kvcache" key and descending into a
	// struct whose fields no longer carry the wire format's yaml tags.
	KVCache KVCacheConfig `yaml:"-" json:"kvcache"`

	// FakeMetrics is a set of metrics to send to Prometheus instead of the real data.
	// Its wire format is engine-owned (see pkg/engine/vllm), not common's, so it
	// is excluded from the generic YAML unmarshal in load() (yaml:"-").
	FakeMetrics FakeMetrics `yaml:"-" json:"fake-metrics" admin:"configurable"`
	// FakeMetricsRefreshInterval defines how often function-based fake metrics are recalculated, defaults to 100ms
	FakeMetricsRefreshInterval time.Duration `yaml:"fake-metrics-refresh-interval" json:"fake-metrics-refresh-interval"`

	// FailureInjectionRate is the probability (0-100) of injecting failures
	FailureInjectionRate int `yaml:"failure-injection-rate" json:"failure-injection-rate" admin:"configurable"`
	// FailureTypes is a list of specific failure types to inject (empty means all types)
	FailureTypes []string `yaml:"failure-types" json:"failure-types" admin:"configurable"`
	// StreamFailureInjectionRate is the probability (0-100) that a streamed chat
	// or text completion fails mid-stream
	StreamFailureInjectionRate int `yaml:"stream-failure-injection-rate" json:"stream-failure-injection-rate" admin:"configurable"`
	// StreamFailureTypes is a list of mid-stream failure types to inject (empty means all types)
	StreamFailureTypes []string `yaml:"stream-failure-types" json:"stream-failure-types" admin:"configurable"`
	// StreamFailureAfterTokens is the number of tokens a choice streams before it fails
	StreamFailureAfterTokens int `yaml:"stream-failure-after-tokens" json:"stream-failure-after-tokens" admin:"configurable"`
	// StreamFailureAfterTokensMax, when not 0, makes the number of tokens a choice
	// streams before it fails a random value from StreamFailureAfterTokens to it
	StreamFailureAfterTokensMax int `yaml:"stream-failure-after-tokens-max" json:"stream-failure-after-tokens-max" admin:"configurable"`

	// DPSize is data parallel size - a number of ranks to run, minimum is 1, maximum is 8, default is 1
	DPSize int `yaml:"data-parallel-size" json:"data-parallel-size"`
	// Rank specifies the rank of this instance. Only used when running Data Parallel
	// ranks as separate processes. If set, data-parallel-size is ignored
	Rank int `yaml:"data-parallel-rank" json:"data-parallel-rank"`
	// DPSinglePort serves all data-parallel-size ranks on port. The engine
	// reads the rank of each request from it (see Transport.DataParallelRank).
	DPSinglePort bool `yaml:"data-parallel-single-port" json:"data-parallel-single-port"`

	// SSL groups the HTTPS certificate settings.
	SSL SSLConfig `yaml:"ssl" json:"ssl"`

	// Dataset groups the response-dataset source settings.
	Dataset DatasetConfig `yaml:"dataset" json:"dataset"`

	// RenderURL is the URL of the tokenizer render service. When set, the
	// simulator uses a HuggingFace tokenizer served over HTTP. When empty,
	// the simulator uses the in-process simulated tokenizer.
	RenderURL string `yaml:"render-url" json:"render-url"`
	// RenderTimeout is the timeout for tokenizer render requests
	RenderTimeout time.Duration `yaml:"render-timeout" json:"render-timeout"`
	// MMRenderTimeout is the timeout for multi-modal tokenizer render requests
	MMRenderTimeout time.Duration `yaml:"mm-render-timeout" json:"mm-render-timeout"`

	// EnableLegacyRender disables the /v1/responses/render and
	// /v1/messages/render endpoints, matching vLLM versions that predate them.
	EnableLegacyRender bool `yaml:"enable-legacy-render" json:"enable-legacy-render"`

	// StartupDuration defines how long /health/ready returns 503 to simulate GPU model loading.
	// After this duration from startup, /health/ready returns 200. Default is 0 (immediately ready).
	StartupDuration time.Duration `yaml:"startup-duration" json:"startup-duration"`

	// EnableSleepMode enables sleep mode. Both the flag and the routes it serves
	// are engine-specific, so the key is engine-owned (yaml:"-") rather than read
	// by the generic loader in load(): an engine that has no such flag must
	// report the key instead of applying a setting it cannot act on.
	EnableSleepMode bool `yaml:"-" json:"enable-sleep-mode"`

	// EnableMetrics serves the Prometheus /metrics route. Engine-owned
	// (yaml:"-"), like EnableSleepMode: the engines disagree on whether the
	// route is opt-in at all, so each supplies its own default and only the one
	// that spells a flag for it claims the key. Not admin-configurable: the
	// route is bound once at startup.
	EnableMetrics bool `yaml:"-" json:"enable-metrics"`

	// EnableRequestHeaderOverrides lets x-override-* request headers replace
	// fields of the request body. Engine-owned (yaml:"-"), like EnableSleepMode.
	EnableRequestHeaderOverrides bool `yaml:"-" json:"enable-request-header-overrides"`

	// EnableRequestIDHeaders enables including X-Request-Id header in responses
	EnableRequestIDHeaders bool `yaml:"enable-request-id-headers" json:"enable-request-id-headers"`

	// LogHTTP logs full HTTP request and response details (method, URI, headers, bodies where buffered, status) for each request.
	LogHTTP bool `yaml:"log-http" json:"log-http"`
	// StrictRequestValidation enables vLLM-compatible validation for OpenAI completion requests.
	StrictRequestValidation bool `yaml:"strict" json:"strict"`

	// ReasoningPercentage reserves this share of chat completion tokens for reasoning output.
	// A zero value preserves the ordinary content-only behavior. The
	// X-Reasoning-Percentage request header overrides it for a single request,
	// and POST /admin/config can change it at runtime.
	ReasoningPercentage int `yaml:"reasoning-percentage" json:"reasoning-percentage" admin:"configurable"`
	// EnableReasoningParser controls vLLM-style completion token details.
	// ReasoningPercentage controls the emitted split independently.
	EnableReasoningParser bool `yaml:"-" json:"enable-reasoning-parser"`
	// EnablePromptTokenIDs is vLLM's --enable-prompt-token-ids.
	EnablePromptTokenIDs bool `yaml:"-" json:"enable-prompt-token-ids"`

	// OTLPTracesEndpoint is where request trace spans are exported, under vLLM
	// empty for no tracing. Engine-owned (yaml:"-"), like EnableSleepMode.
	OTLPTracesEndpoint string `yaml:"-" json:"otlp-traces-endpoint"`
	// EnableTrace is SGLang's --enable-trace, without which it exports no spans
	// to OTLPTracesEndpoint.
	EnableTrace bool `yaml:"-" json:"enable-trace"`

	// DefaultEmbeddingDimensions is the default size of embedding vectors when the request does not specify dimensions.
	// Used by the /v1/embeddings endpoint. Default is 384.
	DefaultEmbeddingDimensions int `yaml:"default-embedding-dimensions" json:"default-embedding-dimensions"`

	// MaxNSequences is the largest n (completions per request) a request may ask for. Default is 128.
	MaxNSequences int `yaml:"max-n-sequences" json:"max-n-sequences" admin:"configurable"`
	// MaxImagesPerRequest is the largest n a /v1/images/generations request may ask for. Default is 10.
	MaxImagesPerRequest int `yaml:"max-images-per-request" json:"max-images-per-request" admin:"configurable"`
	// MaxCompletionPrompts is the largest number of prompts a /v1/completions request may carry. Default is 128.
	MaxCompletionPrompts int `yaml:"max-completion-prompts" json:"max-completion-prompts" admin:"configurable"`
	// MaxEmbeddingDimensions is the largest dimensions a /v1/embeddings request may ask for. Default is 65536.
	MaxEmbeddingDimensions int `yaml:"max-embedding-dimensions" json:"max-embedding-dimensions" admin:"configurable"`
	// MaxLogprobs is the largest number of logprobs a request may ask for (top_logprobs, or logprobs on
	// /v1/completions). Default is 20, as vLLM's --max-logprobs.
	MaxLogprobs int `yaml:"max-logprobs" json:"max-logprobs" admin:"configurable"`

	// MMEncoderOnly defines whether to skip the language component of the model.
	// Engine-owned (yaml:"-"), like EnableSleepMode: the setting changes the
	// served endpoints and the response path, so an engine that does not spell it
	// must report the key rather than honor it.
	MMEncoderOnly bool `yaml:"-" json:"mm-encoder-only"`

	// EncoderCacheSize is the size of the encoder cache in encoder embeddings,
	// used in encoder-only mode. Default is 0, no cache. Engine-owned (yaml:"-"),
	// like MMEncoderOnly.
	EncoderCacheSize int `yaml:"-" json:"encoder-cache-size"`

	// Omni enables omni mode: the simulator will emit a synthetic image chunk
	// after the token stream when the X-Send-Image request header is present,
	// or randomly based on ImageEmissionRate.
	Omni bool `yaml:"omni" json:"omni"`

	// ImageEmissionRate is the probability (0-100) of emitting a synthetic image
	// chunk per chat completion request when omni mode is enabled. 0 means never
	// emit via the rate mechanism, 100 means always emit. The X-Send-Image header
	// can still trigger emission independently.
	ImageEmissionRate int `yaml:"image-emission-rate" json:"image-emission-rate" admin:"configurable"`

	// MaxRequestBodySizeMB sets the maximum allowed request body size in megabytes for the HTTP server.
	// Default is 4 (matching the fasthttp built-in default). Must be between 1 and 512.
	MaxRequestBodySizeMB int `yaml:"max-request-body-size-mb" json:"max-request-body-size-mb"`

	// MaxRequestHeaderSizeKB sets the maximum allowed size in kilobytes of an HTTP request line plus its headers.
	// Default is 16, which fits the filtered metrics scrape of llm-d-router: its request line can be 8 KB.
	// Must be between 1 and 1024.
	MaxRequestHeaderSizeKB int `yaml:"max-request-header-size-kb" json:"max-request-header-size-kb"`

	// Warnings holds messages about the given settings, for the caller to log
	// at startup: the log verbosity is not set yet while they are read.
	Warnings []string `yaml:"-" json:"-"`
}

type LoraModule struct {
	// Name is the LoRA's name
	Name string `json:"name"`
	// Path is the LoRA's path
	Path string `json:"path"`
	// BaseModelName is the LoRA's base model
	BaseModelName string `json:"base_model_name"`
}

// LoraConfig groups the LoRA adapter settings. Its CLI/YAML wire format is
// engine-specific (see Engine.BindFlags); only this JSON shape, read by
// pkg/simulator and exposed via /admin/config, is common across engines.
type LoraConfig struct {
	// MaxLoras defines maximum number of loaded LoRAs
	MaxLoras int `json:"max-loras"`
	// MaxCPULoras defines maximum number of LoRAs to store in CPU memory
	MaxCPULoras int `json:"max-cpu-loras"`
	// LoraModules is a list of LoRA adapters
	LoraModules []LoraModule `json:"lora-modules"`
}

// KVCacheConfig groups the KV-cache sizing, hashing, and ZMQ event settings.
// Its CLI/YAML wire format is engine-specific (see Engine.BindFlags); only
// this JSON shape, read by pkg/kvcache and pkg/simulator, is common across
// engines. When EnableKVCache is false, every other field is reset to its
// zero value, since the rest of the struct is unused while the cache is
// disabled.
type KVCacheConfig struct {
	// EnableKVCache defines if kv cache feature will be enabled
	EnableKVCache bool `json:"enable-kvcache"`

	//  KVCacheSize is the maximum number of token blocks in kv cache, the default value is 1024
	KVCacheSize int `json:"kv-cache-size"`

	// KVCacheDType is the cache dtype reported in vLLM-compatible cache configuration metrics.
	KVCacheDType string `json:"kv-cache-dtype"`

	// TokenBlockSize is token block size for contiguous chunks of tokens, possible values: 8,16,32,64,128, defaults to 16
	TokenBlockSize int `json:"block-size"`

	// HashSeed is the seed for hash generation. Effective value follows configuration precedence in the docs (command-line --hash-seed, else PYTHONHASHSEED, else YAML, else default).
	HashSeed string `json:"hash-seed"`

	// ZMQEndpoint is the ZMQ address to publish events, the default value is tcp://localhost:5557
	ZMQEndpoint string `json:"zmq-endpoint"`

	// ZMQTopic overrides the ZMQ topic KV-cache events are published under.
	// Empty (default) keeps the llm-d convention built by
	// kvcache.CreateKVEventsTopic: kv@<ip>:<port>@<model>. When set, the value
	// replaces that topic verbatim, matching vLLM's static KVEventsConfig.topic
	// for consumers that subscribe to a fixed name.
	ZMQTopic string `json:"zmq-topic"`

	// KVEventsReplayEndpoint is the ZMQ ROUTER address to bind for receiving KV events replay requests.
	// Empty (default) disables the replay listener. Example: "tcp://*:5558"
	KVEventsReplayEndpoint string `json:"kv-events-replay-endpoint"`

	// KVEventsReplayQueueSize is the max number of event batches held in the replay queue; oldest dropped when full. Defaults to 1024.
	KVEventsReplayQueueSize int `json:"kv-events-replay-queue-size"`

	// EventBatchSize is the maximum number of kv-cache events to be sent together, defaults to 16
	EventBatchSize int `json:"event-batch-size"`

	// UseVllmMapEventFormat encodes KV cache events as msgpack maps with named fields (vLLM PR #42892 format)
	// instead of the legacy positional array format. Default is false (legacy array format).
	UseVllmMapEventFormat bool `json:"use-vllm-map-event-format"`

	// KVEventFlushInterval is the maximum time to buffer KV-cache events before
	// flushing a partial batch. 0 flushes immediately per event. Defaults to 1s.
	KVEventFlushInterval time.Duration `json:"kv-event-flush-interval"`

	// KVEventDelay adds a fixed delay before publishing each KV-cache event batch
	// over ZMQ. Defaults to 0s.
	KVEventDelay time.Duration `json:"kv-event-delay"`

	// KVEventDropRate is the probability [0, 1] of skipping a live ZMQ PUB send
	// for an event batch while still advancing its sequence number (seeded by --seed).
	// Defaults to 0.
	KVEventDropRate float64 `json:"kv-event-drop-rate"`
}

// ToolCallConfig groups the tool-call generation parameters.
type ToolCallConfig struct {
	// MaxToolCallIntegerParam defines the maximum possible value of integer parameters in a tool call,
	// optional, defaults to 100
	MaxToolCallIntegerParam int `yaml:"max-tool-call-integer-param" json:"max-tool-call-integer-param"`
	// MinToolCallIntegerParam defines the minimum possible value of integer parameters in a tool call,
	// optional, defaults to 0
	MinToolCallIntegerParam int `yaml:"min-tool-call-integer-param" json:"min-tool-call-integer-param"`
	// MaxToolCallNumberParam defines the maximum possible value of number (float) parameters in a tool call,
	// optional, defaults to 100
	MaxToolCallNumberParam float64 `yaml:"max-tool-call-number-param" json:"max-tool-call-number-param"`
	// MinToolCallNumberParam defines the minimum possible value of number (float) parameters in a tool call,
	// optional, defaults to 0
	MinToolCallNumberParam float64 `yaml:"min-tool-call-number-param" json:"min-tool-call-number-param"`

	// MaxToolCallArrayParamLength defines the maximum possible length of array parameters in a tool call,
	// optional, defaults to 5
	MaxToolCallArrayParamLength int `yaml:"max-tool-call-array-param-length" json:"max-tool-call-array-param-length"`
	// MinToolCallArrayParamLength defines the minimum possible length of array parameters in a tool call,
	// optional, defaults to 1
	MinToolCallArrayParamLength int `yaml:"min-tool-call-array-param-length" json:"min-tool-call-array-param-length"`

	// ToolCallNotRequiredParamProbability is the probability to add a parameter, that is not required,
	// in a tool call, optional, defaults to 50
	ToolCallNotRequiredParamProbability int `yaml:"tool-call-not-required-param-probability" json:"tool-call-not-required-param-probability"`
	// ObjectToolCallNotRequiredParamProbability is the probability to add a field, that is not required,
	// in an object in a tool call, optional, defaults to 50
	ObjectToolCallNotRequiredParamProbability int `yaml:"object-tool-call-not-required-field-probability" json:"object-tool-call-not-required-field-probability"`
	// SkipToolValidation disables the built-in meta-validation of incoming tool schemas.
	// Real vLLM forwards tool schemas to the model verbatim, so schemas using fields outside
	// the simulator's whitelist are rejected here but accepted upstream. Optional, defaults to false.
	SkipToolValidation bool `yaml:"skip-tool-validation" json:"skip-tool-validation"`
	// ToolCallExtraCallProbability is the probability (0-100) to make one additional tool call beyond the
	// minimum. Rolls repeat until a roll fails or len(availableTools) is reached, so the number of calls
	// follows a truncated geometric distribution that almost always equals the minimum but can reach
	// the total number of available tools. A value of 0 always produces the minimum number of calls;
	// a value of 100 always produces len(availableTools) calls. Optional, defaults to 45.
	ToolCallExtraCallProbability int `yaml:"tool-call-extra-call-probability" json:"tool-call-extra-call-probability"`
}

// SSLConfig groups the HTTPS certificate settings.
type SSLConfig struct {
	// SSLCertFile is the path to the SSL certificate file for HTTPS
	SSLCertFile string `yaml:"ssl-certfile" json:"ssl-certfile"`
	// SSLKeyFile is the path to the SSL private key file for HTTPS
	SSLKeyFile string `yaml:"ssl-keyfile" json:"ssl-keyfile"`
	// SelfSignedCerts enables automatic generation of self-signed certificates for HTTPS
	SelfSignedCerts bool `yaml:"self-signed-certs" json:"self-signed-certs"`
}

// Enabled returns true if SSL is enabled either via certificate files or self-signed certificates
func (s *SSLConfig) Enabled() bool {
	return (s.SSLCertFile != "" && s.SSLKeyFile != "") || s.SelfSignedCerts
}

// DatasetConfig groups the response-dataset source settings.
type DatasetConfig struct {
	// DatasetPath Optional local file path to the SQLite database file used for generating responses from a dataset.
	//   - If not set, hardcoded preset responses will be used.
	//   - If set but the file does not exist the `dataset-url` will be used to download the database to the path specified by `dataset-path`.
	//   - If the file exists but is currently occupied by another process, responses will be randomly generated from preset text (the same behavior as if the path were not set).
	//   - Responses are retrieved from the dataset by the hash of the conversation history, with a fallback to a random dataset response, constrained by the maximum output tokens and EoS token handling, if no matching history is found.
	//   - The SQLite database file must have the format that the dataset tool creates (docs/dataset_tool.md).
	DatasetPath string `yaml:"dataset-path" json:"dataset-path"`
	// DatasetURL Optional URL for downloading the SQLite database file used for response generation.
	//   - This parameter is only used if the `dataset-path` is also set and the file does not exist at that path.
	//   - If the file needs to be downloaded, it will be saved to the location specified by `dataset-path`.
	//   - If the file already exists at the `dataset-path`, it will not be downloaded again
	DatasetURL string `yaml:"dataset-url" json:"dataset-url"`
	// DatasetInMemory defines whether to load the entire dataset into memory for faster access.
	DatasetInMemory bool `yaml:"dataset-in-memory" json:"dataset-in-memory"`
	// DatasetValidateContent defines whether to parse the gen_tokens of every record at startup.
	DatasetValidateContent bool `yaml:"dataset-validate-content" json:"dataset-validate-content"`
	// DatasetTableName defines custom SQLite dataset table name
	DatasetTableName string `yaml:"dataset-table-name" json:"dataset-table-name"`
}

// LatenciesConfig groups the request-latency simulation parameters.
// NOTE: For all duration fields please use duration strings, e.g., "100ms", "1.5s"
type LatenciesConfig struct {
	// TimeToFirstToken time before the first token will be returned
	TimeToFirstToken time.Duration `yaml:"time-to-first-token" json:"time-to-first-token" admin:"configurable" rebuild:"latency"`
	// TimeToFirstTokenStdDev standard deviation for time before the first token will be returned
	// optional, default is 0, can't be more than 30% of TimeToFirstToken, will not
	// cause the actual time to first token to differ by more than 70% from TimeToFirstToken
	TimeToFirstTokenStdDev time.Duration `yaml:"time-to-first-token-std-dev" json:"time-to-first-token-std-dev" admin:"configurable" rebuild:"latency"`

	// InterTokenLatency time between generated tokens
	InterTokenLatency time.Duration `yaml:"inter-token-latency" json:"inter-token-latency" admin:"configurable" rebuild:"latency"`
	// InterTokenLatencyStdDev standard deviation for time between generated tokens
	// optional, default is 0, can't be more than 30% of InterTokenLatency, will not cause the actual
	// inter token latency to differ by more than 70% from InterTokenLatency
	InterTokenLatencyStdDev time.Duration `yaml:"inter-token-latency-std-dev" json:"inter-token-latency-std-dev" admin:"configurable" rebuild:"latency"`
	// KVCacheTransferLatency time to "transfer" kv-cache from another vLLM instance in case P/D is activated,
	KVCacheTransferLatency time.Duration `yaml:"kv-cache-transfer-latency" json:"kv-cache-transfer-latency" admin:"configurable" rebuild:"latency"`
	// KVCacheTransferLatencyStdDev standard deviation for time to "transfer" kv-cache from another
	// vLLM instance in case P/D is activated, can't be more than 30% of KVCacheTransferLatency, will not
	// cause the actual latency to differ by more than 70% from KVCacheTransferLatency
	KVCacheTransferLatencyStdDev time.Duration `yaml:"kv-cache-transfer-latency-std-dev" json:"kv-cache-transfer-latency-std-dev" admin:"configurable" rebuild:"latency"`

	// $Total Prefill Time = PrefillOverhead + n * PrefillTimePerToken$
	// the assumption is that n is less than k, where k is the number of prallelism units of GPU
	// PrefillOverhead time taken to prefill the context
	PrefillOverhead     time.Duration `yaml:"prefill-overhead" json:"prefill-overhead" admin:"configurable" rebuild:"latency"`
	PrefillTimePerToken time.Duration `yaml:"prefill-time-per-token" json:"prefill-time-per-token" admin:"configurable" rebuild:"latency"`
	// PrefillOverheadStdDev similar to TimeToFirstTokenStdDev
	PrefillTimeStdDev time.Duration `yaml:"prefill-time-std-dev" json:"prefill-time-std-dev" admin:"configurable" rebuild:"latency"`
	// $Total KV Cache Transfer Time = n * KVCacheTransferTimePerToken$
	// the assumption is that the cache blocks are all missed at the remote pod
	// KVCacheTransfer overhead time taken to transfer kv-cache from another vLLM instance in case P/D is activated
	KVCacheTransferTimePerToken time.Duration `yaml:"kv-cache-transfer-time-per-token" json:"kv-cache-transfer-time-per-token" admin:"configurable" rebuild:"latency"`
	// KVCacheTransferOverheadStdDev similar to TimeToFirstTokenStdDev
	KVCacheTransferTimeStdDev time.Duration `yaml:"kv-cache-transfer-time-std-dev" json:"kv-cache-transfer-time-std-dev" admin:"configurable" rebuild:"latency"`

	// TimeToGenerateImage is the simulated time to generate an image in omni mode.
	// When an image is going to be emitted in a chat completion, the simulator
	// sleeps for this duration before sending the image chunk.
	TimeToGenerateImage time.Duration `yaml:"time-to-generate-image" json:"time-to-generate-image" admin:"configurable" rebuild:"latency"`
	// TimeToGenerateImageStdDev standard deviation for time to generate an image.
	// Optional, default is 0, can't be more than 30% of TimeToGenerateImage.
	TimeToGenerateImageStdDev time.Duration `yaml:"time-to-generate-image-std-dev" json:"time-to-generate-image-std-dev" admin:"configurable" rebuild:"latency"`

	// EncodeTimePerToken is the time the multimodal encoder takes per embedding of
	// an item that is not in the encoder cache, used in encoder-only mode.
	EncodeTimePerToken time.Duration `yaml:"encode-time-per-token" json:"encode-time-per-token" admin:"configurable" rebuild:"latency"`

	// TimeFactorUnderLoad is a multiplicative factor that affects the overall time taken for requests when parallel
	// requests are being processed.
	// The value of this factor must be >= 1.0, with a default of 1.0.
	// - If this factor is 1.0, no extra time is added.
	// - When the factor is x (where x > 1.0) and there are MaxNumSeqs requests, the total time will be multiplied by x.
	// - The extra time then decreases multiplicatively to 1.0 when the number of requests is less than MaxNumSeqs.
	TimeFactorUnderLoad float64 `yaml:"time-factor-under-load" json:"time-factor-under-load" admin:"configurable" rebuild:"latency"`
}

// NewConfig returns a Configuration populated with the documented defaults of
// every field whose value is common across engines. The Lora and KVCache
// groups are left zero-valued: they are engine-owned, so their defaults come
// from the active engine's ApplyDefaults.
func NewConfig() *Configuration {
	return &Configuration{
		EngineName:            DefaultEngineName,
		IP:                    os.Getenv(podIPEnv),
		Port:                  DefaultPort,
		MaxNumSeqs:            5,
		StreamInterval:        1,
		MaxWaitingQueueLength: 1000,
		MaxModelLen:           1024,
		Mode:                  ModeRandom,
		Seed:                  time.Now().UnixNano(),
		Latencies:             LatenciesConfig{TimeFactorUnderLoad: 1.0},
		ToolCalls: ToolCallConfig{
			MaxToolCallIntegerParam:                   100,
			MaxToolCallNumberParam:                    100,
			MaxToolCallArrayParamLength:               5,
			MinToolCallArrayParamLength:               1,
			ToolCallNotRequiredParamProbability:       50,
			ObjectToolCallNotRequiredParamProbability: 50,
			ToolCallExtraCallProbability:              45,
		},
		KVLeaseExpiredPolicy:       KVLeaseExpiredPolicyFail,
		DPSize:                     1,
		Rank:                       -1,
		Dataset:                    DatasetConfig{DatasetTableName: DefaultDSTableName},
		DefaultEmbeddingDimensions: 384,
		MaxNSequences:              128,
		MaxImagesPerRequest:        10,
		MaxCompletionPrompts:       128,
		MaxEmbeddingDimensions:     65536,
		MaxLogprobs:                20,
		StreamFailureAfterTokens:   1,
		FakeMetricsRefreshInterval: 100 * time.Millisecond,
		MaxRequestBodySizeMB:       4,
		MaxRequestHeaderSizeKB:     16,
		RenderURL:                  "",
		RenderTimeout:              30 * time.Second,
		MMRenderTimeout:            60 * time.Second,
	}
}

// load reads configFile into c, folding and unmarshaling every group whose
// wire format is common across engines (latencies, tool-calls, dataset,
// ssl), plus top-level scalars. It returns the raw parsed YAML tree so the
// caller can pass it to the active engine's BindFlags, which folds and
// unmarshals its own engine-specific groups (e.g. lora, kvcache) from the
// same tree.
func (c *Configuration) load(configFile string) (map[string]any, error) {
	configBytes, err := os.ReadFile(configFile)
	if err != nil {
		return nil, fmt.Errorf("failed to read configuration file: %s", err)
	}

	var raw map[string]any
	if err := yaml.Unmarshal(configBytes, &raw); err != nil {
		return nil, fmt.Errorf("failed to unmarshal configuration: %s", err)
	}
	if err := FoldLegacyKeys(raw, "latencies", latenciesYAMLKeys); err != nil {
		return nil, err
	}
	if err := FoldLegacyKeys(raw, "tool-calls", toolCallYAMLKeys); err != nil {
		return nil, err
	}
	if err := FoldLegacyKeys(raw, "dataset", datasetYAMLKeys); err != nil {
		return nil, err
	}
	if err := FoldLegacyKeys(raw, "ssl", sslYAMLKeys); err != nil {
		return nil, err
	}

	mergedBytes, err := yaml.Marshal(raw)
	if err != nil {
		return nil, fmt.Errorf("failed to re-marshal configuration: %s", err)
	}

	if err := yaml.Unmarshal(mergedBytes, c); err != nil {
		return nil, fmt.Errorf("failed to unmarshal configuration: %s", err)
	}

	return raw, nil
}

// FoldLegacyKeys moves top-level keys in flatKeys (the flat layout used
// before a group of settings was nested under nestedKey) into the nested
// block in place, so config files using either layout load the same way. It
// returns an error if a config file mixes the two layouts, i.e. sets any of
// flatKeys at the top level while the nested block is also present. Exported
// so an engine can apply the same folding to its own engine-specific groups
// (e.g. lora) from the raw YAML tree returned by load().
func FoldLegacyKeys(raw map[string]any, nestedKey string, flatKeys []string) error {
	nested, _ := raw[nestedKey].(map[string]any)

	var setFlatKeys []string
	for _, key := range flatKeys {
		if _, ok := raw[key]; ok {
			setFlatKeys = append(setFlatKeys, key)
		}
	}
	if len(setFlatKeys) > 0 && len(nested) > 0 {
		return fmt.Errorf("%s settings mix the legacy flat layout (%s) with the nested %s block; use only one",
			nestedKey, strings.Join(setFlatKeys, ", "), nestedKey)
	}

	if nested == nil {
		nested = map[string]any{}
	}
	for _, key := range setFlatKeys {
		nested[key] = raw[key]
		delete(raw, key)
	}
	if len(nested) > 0 {
		raw[nestedKey] = nested
	}
	return nil
}

// UnmarshalYAMLKey re-marshals raw[key] back to YAML and unmarshals it into
// out, using out's own yaml tags. This lets an engine parse a nested block
// of the raw YAML tree returned by load() with its own wire format, without
// common needing to know that engine's tags. A no-op if key is absent.
func UnmarshalYAMLKey(raw map[string]any, key string, out any) error {
	v, ok := raw[key]
	if !ok {
		return nil
	}
	data, err := yaml.Marshal(v)
	if err != nil {
		return fmt.Errorf("failed to marshal %q: %w", key, err)
	}
	if err := yaml.Unmarshal(data, out); err != nil {
		return fmt.Errorf("failed to unmarshal %q: %w", key, err)
	}
	return nil
}

// rejectUnknownYAMLKeys reports the top-level keys of raw that nothing claimed.
// load() folds this package's legacy flat layouts into their nested blocks and
// the active engine's BindFlags deletes the groups it unmarshals, so a key
// still present here belongs to neither: it is either a typo, or a setting of
// a feature the chosen engine does not implement. Reporting it beats loading
// it as a silent no-op, which is what the non-strict unmarshal in load() would
// otherwise do.
func rejectUnknownYAMLKeys(raw map[string]any, engineName string) error {
	unknown := make([]string, 0, len(raw))
	for key := range raw {
		if !configYAMLKeySet[key] {
			unknown = append(unknown, key)
		}
	}
	if len(unknown) == 0 {
		return nil
	}
	sort.Strings(unknown)
	return fmt.Errorf("the '%s' engine does not recognize the following configuration key(s): %s",
		engineName, strings.Join(unknown, ", "))
}

// Placeholder keys of the three core fields the engines disagree on the name of,
// matching their json tags. An engine passes one to DeclareConfigIntField to say
// which field its flag names; none is a name any engine answers to.
const (
	FieldContextWindow = "context-window"
	FieldConcurrency   = "max-concurrent-requests"
	FieldQueueLength   = "max-queue-length"
)

// DeclareConfigIntField gives one of those fields the name this engine knows it
// by: it claims that name's config-file key out of raw, registers it as a flag,
// and records it so external display reports the field under it too. field is
// the placeholder key of the field out points to. Claiming before registering is
// what makes a config file the flag's default, so an unset flag keeps the file's
// value and an absent key keeps the core default. Must be called from
// Engine.BindFlags, before f.Parse.
func DeclareConfigIntField(f *pflag.FlagSet, raw map[string]any, cfg *Configuration,
	field string, out *int, name string, usage string) error {
	if err := UnmarshalYAMLKey(raw, name, out); err != nil {
		return err
	}
	delete(raw, name)

	f.IntVar(out, name, *out, usage)
	cfg.NameField(field, name)
	return nil
}

// NameField records the name this configuration calls the given field by, which
// is what external display reports it as. DeclareConfigIntField calls it, so an
// engine binding one of those fields some other way can still name it.
func (c *Configuration) NameField(field string, name string) {
	if c.fieldNames == nil {
		c.fieldNames = make(map[string]string)
	}
	c.fieldNames[field] = name
}

func (c *Configuration) validate() error {
	if c.Model == "" {
		return errors.New("model parameter is empty")
	}
	// Upstream vLLM behaviour: when --served-model-name is not provided,
	// it falls back to using the value of --model as the single public name
	// returned by the API and exposed in Prometheus metrics.
	if len(c.ServedModelNames) == 0 {
		c.ServedModelNames = []string{c.Model}
	}

	// set display model name
	c.DisplayModelName = c.ServedModelNames[0]

	if c.Mode != ModeEcho && c.Mode != ModeRandom {
		return fmt.Errorf("invalid mode '%s', valid values are 'random' and 'echo'", c.Mode)
	}
	if c.ReasoningPercentage < 0 || c.ReasoningPercentage > 100 {
		return fmt.Errorf("reasoning-percentage must be between 0 and 100, got %d", c.ReasoningPercentage)
	}
	if c.Port <= 0 || c.Port > 65535 {
		return fmt.Errorf("invalid port '%d'", c.Port)
	}
	if c.Latencies.InterTokenLatency < 0 {
		return errors.New("inter token latency cannot be negative")
	}
	if c.Latencies.InterTokenLatencyStdDev < 0 {
		return errors.New("inter token latency standard deviation cannot be negative")
	}
	if float32(c.Latencies.InterTokenLatencyStdDev) > 0.3*float32(c.Latencies.InterTokenLatency) {
		return errors.New("inter token latency standard deviation cannot be more than 30% of inter token latency")
	}
	if c.Latencies.TimeToFirstToken < 0 {
		return errors.New("time to first token cannot be negative")
	}
	if c.Latencies.TimeToFirstTokenStdDev < 0 {
		return errors.New("time to first token standard deviation cannot be negative")
	}
	if float32(c.Latencies.TimeToFirstTokenStdDev) > 0.3*float32(c.Latencies.TimeToFirstToken) {
		return errors.New("time to first token standard deviation cannot be more than 30% of time to first token")
	}

	if c.Latencies.KVCacheTransferLatency < 0 {
		return errors.New("kv-cache transfer time cannot be negative")
	}
	if c.Latencies.KVCacheTransferLatencyStdDev < 0 {
		return errors.New("kv-cache transfer time standard deviation cannot be negative")
	}
	if float32(c.Latencies.KVCacheTransferLatencyStdDev) > 0.3*float32(c.Latencies.KVCacheTransferLatency) {
		return errors.New("kv-cache transfer standard deviation cannot be more than 30% of kv-cache transfer")
	}
	if c.Latencies.KVCacheTransferTimePerToken < 0 {
		return errors.New("kv-cache transfer time per token cannot be negative")
	}
	if c.Latencies.KVCacheTransferTimeStdDev < 0 {
		return errors.New("kv-cache transfer time standard deviation cannot be negative")
	}
	// No upper-bound check on KVCacheTransferTimeStdDev for the same reason as
	// PrefillTimeStdDev: it is applied to the total transfer time
	// (n × kv-cache-transfer-time-per-token), which depends on the prompt
	// length n and is unknown at config time. Runtime clamping in
	// RandomNormDuration handles oversized std-devs.

	if c.KVLeaseDuration < 0 {
		return errors.New("kv-lease-duration cannot be negative")
	}
	if c.KVLeaseExpiredPolicy != KVLeaseExpiredPolicyFail && c.KVLeaseExpiredPolicy != KVLeaseExpiredPolicyCorrupt {
		return fmt.Errorf("invalid kv-lease-expired-policy '%s', valid values are 'fail' and 'corrupt'", c.KVLeaseExpiredPolicy)
	}

	if c.Latencies.TimeToGenerateImage < 0 {
		return errors.New("time to generate image cannot be negative")
	}
	if c.Latencies.TimeToGenerateImageStdDev < 0 {
		return errors.New("time to generate image standard deviation cannot be negative")
	}
	if float32(c.Latencies.TimeToGenerateImageStdDev) > 0.3*float32(c.Latencies.TimeToGenerateImage) {
		return errors.New("time to generate image standard deviation cannot be more than 30% of time to generate image")
	}

	if c.Latencies.EncodeTimePerToken < 0 {
		return errors.New("encode time per token cannot be negative")
	}

	if c.Latencies.PrefillOverhead < 0 {
		return errors.New("prefill overhead cannot be negative")
	}
	if c.Latencies.PrefillTimePerToken < 0 {
		return errors.New("prefill time per token cannot be negative")
	}
	if c.Latencies.PrefillTimeStdDev < 0 {
		return errors.New("prefill time standard deviation cannot be negative")
	}
	// No upper-bound check on PrefillTimeStdDev: it is applied to the total prefill time
	// (prefill-overhead + n × prefill-time-per-token), which depends on the prompt length n
	// and is unknown at config time. Sampled durations are clamped at runtime by
	// RandomNormDuration to [0.3, 1.7] × mean, so an oversized std-dev cannot produce
	// nonsensical values.

	if c.Latencies.TimeFactorUnderLoad < 1.0 {
		return errors.New("time factor under load cannot be less than 1.0")
	}

	if c.MaxModelLen < 1 {
		return errors.New("max model len cannot be less than 1")
	}

	if c.MaxNumSeqs < 1 {
		return errors.New("max num seqs cannot be less than 1")
	}

	if c.StreamInterval < 1 {
		return errors.New("stream interval cannot be less than 1")
	}

	if c.MaxWaitingQueueLength < 0 {
		return errors.New("max waiting queue size cannot be less than 0")
	}

	if c.ToolCalls.MaxToolCallIntegerParam < c.ToolCalls.MinToolCallIntegerParam {
		return errors.New("MaxToolCallIntegerParam cannot be less than MinToolCallIntegerParam")
	}
	if c.ToolCalls.MaxToolCallNumberParam < c.ToolCalls.MinToolCallNumberParam {
		return errors.New("MaxToolCallNumberParam cannot be less than MinToolCallNumberParam")
	}
	if c.ToolCalls.MaxToolCallArrayParamLength < c.ToolCalls.MinToolCallArrayParamLength {
		return errors.New("MaxToolCallArrayParamLength cannot be less than MinToolCallArrayParamLength")
	}
	if c.ToolCalls.MinToolCallArrayParamLength < 0 {
		return errors.New("MinToolCallArrayParamLength cannot be negative")
	}
	if c.ToolCalls.ToolCallNotRequiredParamProbability < 0 || c.ToolCalls.ToolCallNotRequiredParamProbability > 100 {
		return errors.New("ToolCallNotRequiredParamProbability should be between 0 and 100")
	}
	if c.ToolCalls.ObjectToolCallNotRequiredParamProbability < 0 || c.ToolCalls.ObjectToolCallNotRequiredParamProbability > 100 {
		return errors.New("ObjectToolCallNotRequiredParamProbability should be between 0 and 100")
	}
	if c.ToolCalls.ToolCallExtraCallProbability < 0 || c.ToolCalls.ToolCallExtraCallProbability > 100 {
		return errors.New("ToolCallExtraCallProbability should be between 0 and 100")
	}

	if c.FailureInjectionRate < 0 || c.FailureInjectionRate > 100 {
		return errors.New("failure injection rate should be between 0 and 100")
	}

	if c.ImageEmissionRate < 0 || c.ImageEmissionRate > 100 {
		return errors.New("image emission rate should be between 0 and 100")
	}

	validFailureTypes := map[string]bool{
		FailureTypeRateLimit:      true,
		FailureTypeInvalidAPIKey:  true,
		FailureTypeContextLength:  true,
		FailureTypeServerError:    true,
		FailureTypeInvalidRequest: true,
		FailureTypeModelNotFound:  true,
	}
	for _, ft := range c.FailureTypes {
		if !validFailureTypes[ft] {
			return fmt.Errorf("invalid failure type '%s', valid types are: %s, %s, %s, %s, %s, %s", ft,
				FailureTypeRateLimit, FailureTypeInvalidAPIKey, FailureTypeContextLength,
				FailureTypeServerError, FailureTypeInvalidRequest, FailureTypeModelNotFound)
		}
	}

	if c.StreamFailureInjectionRate < 0 || c.StreamFailureInjectionRate > 100 {
		return errors.New("stream failure injection rate should be between 0 and 100")
	}
	for _, ft := range c.StreamFailureTypes {
		if !slices.Contains(ValidStreamFailureTypes, ft) {
			return fmt.Errorf("invalid stream failure type '%s', valid types are: %s", ft,
				strings.Join(ValidStreamFailureTypes, ", "))
		}
	}
	if c.StreamFailureAfterTokens < 1 {
		return errors.New("stream failure after tokens should be at least 1")
	}
	if c.StreamFailureAfterTokensMax != 0 && c.StreamFailureAfterTokensMax < c.StreamFailureAfterTokens {
		return errors.New("stream failure after tokens max should be 0 or at least stream failure after tokens")
	}

	if c.DPSize < 1 || c.DPSize > 8 {
		return errors.New("data parallel size must be between 1 and 8")
	}

	if c.Rank > 7 {
		return errors.New("data parallel rank must be between 0 and 7")
	}

	// In data-parallel-size mode each rank after the first listens on port + rank,
	// so the highest port in use must stay within the valid TCP range.
	if c.Rank < 0 && !c.DPSinglePort && c.Port+c.DPSize-1 > 65535 {
		return fmt.Errorf("port '%d' is too high for data parallel size %d: the last rank would listen on port %d",
			c.Port, c.DPSize, c.Port+c.DPSize-1)
	}

	if (c.SSL.SSLCertFile == "") != (c.SSL.SSLKeyFile == "") {
		return errors.New("both ssl-certfile and ssl-keyfile must be provided together")
	}

	if c.SSL.SelfSignedCerts && (c.SSL.SSLCertFile != "" || c.SSL.SSLKeyFile != "") {
		return errors.New("cannot use both self-signed-certs and explicit ssl-certfile/ssl-keyfile")
	}

	if c.Dataset.DatasetPath == "" && c.Dataset.DatasetURL != "" {
		return errors.New("dataset-path is required when dataset-url is set")
	}

	if c.Mode == ModeEcho && (c.Dataset.DatasetPath != "" || c.Dataset.DatasetURL != "") {
		return errors.New("dataset cannot be defined in echo mode")
	}

	if c.LatencyCalculator != DefaultLatencyCalculator && c.LatencyCalculator != ConstantLatencyCalculator &&
		c.LatencyCalculator != PerPromptTokenLatencyCalculator {
		return fmt.Errorf("unknown latency-calculator %s, supported calculators are: %s and %s",
			c.LatencyCalculator, ConstantLatencyCalculator, PerPromptTokenLatencyCalculator)
	}

	if c.DefaultEmbeddingDimensions < 1 {
		return errors.New("default embedding dimensions must be at least 1")
	}

	if c.MaxNSequences < 1 {
		return errors.New("max n sequences must be at least 1")
	}

	if c.MaxImagesPerRequest < 1 {
		return errors.New("max images per request must be at least 1")
	}

	if c.MaxCompletionPrompts < 1 {
		return errors.New("max completion prompts must be at least 1")
	}

	if c.MaxEmbeddingDimensions < c.DefaultEmbeddingDimensions {
		return errors.New("max embedding dimensions must be at least the default embedding dimensions")
	}

	if c.MaxLogprobs < 0 {
		return errors.New("max logprobs must be at least 0")
	}

	if c.MaxRequestBodySizeMB < 1 || c.MaxRequestBodySizeMB > 512 {
		return fmt.Errorf("max-request-body-size-mb must be between 1 MB and 512 MB, got %d", c.MaxRequestBodySizeMB)
	}

	if c.MaxRequestHeaderSizeKB < 1 || c.MaxRequestHeaderSizeKB > 1024 {
		return fmt.Errorf("max-request-header-size-kb must be between 1 KB and 1024 KB, got %d", c.MaxRequestHeaderSizeKB)
	}

	return nil
}

// durationFields holds the JSON key names of all time.Duration fields in
// Configuration and LatenciesConfig.
// configurableFields maps each admin-configurable JSON field key to its rebuild tag
// (value of the rebuild struct tag, e.g. "latency"), or "" for fields with no rebuild tag.
// latenciesYAMLKeys, toolCallYAMLKeys, datasetYAMLKeys, and sslYAMLKeys hold the YAML
// key names of every field of LatenciesConfig, ToolCallConfig, DatasetConfig, and
// SSLConfig respectively. Since those names are identical to the fields' JSON key
// names, load() also reuses them to fold legacy flat top-level YAML keys into the
// nested "latencies"/"tool-calls"/"dataset"/"ssl" blocks, and Update's
// foldFlatLatencies reuses latenciesYAMLKeys the same way for the legacy flat
// POST /admin/config body shape. LoraConfig and KVCacheConfig have no such list
// here: their wire format is engine-owned (see pkg/engine/vllm), not common's.
// latenciesYAMLKeySet is the same set as latenciesYAMLKeys, for membership checks;
// unfoldNestedLatencies uses it to reject fields that are admin-configurable but not
// part of LatenciesConfig (e.g. latency-calculator) inside the nested "latencies" object.
// All are populated once at init via reflection so there is no static list to keep in
// sync with the structs.
var (
	durationFields      map[string]bool
	configurableFields  map[string]string
	latenciesYAMLKeys   []string
	latenciesYAMLKeySet map[string]bool
	toolCallYAMLKeys    []string
	datasetYAMLKeys     []string
	sslYAMLKeys         []string
	configYAMLKeySet    map[string]bool
)

func init() {
	durationFields = make(map[string]bool)
	configurableFields = make(map[string]string)
	// Configuration's Latencies and KVCache fields are named, non-anonymous
	// fields, so a field walk over Configuration does not descend into them;
	// their own admin-configurable and duration fields are collected via a
	// separate walk over LatenciesConfig.
	collectFieldMeta(reflect.TypeOf(Configuration{}))
	collectFieldMeta(reflect.TypeOf(LatenciesConfig{}))

	latenciesYAMLKeys = yamlKeysOf(reflect.TypeOf(LatenciesConfig{}))
	latenciesYAMLKeySet = make(map[string]bool, len(latenciesYAMLKeys))
	toolCallYAMLKeys = yamlKeysOf(reflect.TypeOf(ToolCallConfig{}))
	datasetYAMLKeys = yamlKeysOf(reflect.TypeOf(DatasetConfig{}))
	sslYAMLKeys = yamlKeysOf(reflect.TypeOf(SSLConfig{}))
	for _, key := range latenciesYAMLKeys {
		latenciesYAMLKeySet[key] = true
	}

	// The engine-owned groups are tagged yaml:"-", so they are absent from this
	// set by construction; the engine claims them by consuming them.
	configKeys := yamlKeysOf(reflect.TypeOf(Configuration{}))
	configYAMLKeySet = make(map[string]bool, len(configKeys))
	for _, key := range configKeys {
		configYAMLKeySet[key] = true
	}
}

// collectFieldMeta walks t's direct fields, adding each duration field's JSON
// key to durationFields and each admin-configurable field's JSON key (with
// its rebuild tag) to configurableFields.
func collectFieldMeta(t reflect.Type) {
	durationType := reflect.TypeOf(time.Duration(0))
	for i := range t.NumField() {
		f := t.Field(i)
		jsonKey := strings.SplitN(f.Tag.Get("json"), ",", 2)[0]
		if jsonKey == "" || jsonKey == "-" {
			continue
		}
		if f.Type == durationType {
			durationFields[jsonKey] = true
		}
		if f.Tag.Get("admin") == "configurable" {
			configurableFields[jsonKey] = f.Tag.Get("rebuild")
		}
	}
}

// yamlKeysOf returns the YAML key names of every direct field of t.
func yamlKeysOf(t reflect.Type) []string {
	var keys []string
	for i := range t.NumField() {
		f := t.Field(i)
		yamlKey := strings.SplitN(f.Tag.Get("yaml"), ",", 2)[0]
		if yamlKey == "" || yamlKey == "-" {
			continue
		}
		keys = append(keys, yamlKey)
	}
	return keys
}

// normalizeDurationStrings converts duration string values (e.g. "1s") in raw
// to nanosecond integers in-place, so subsequent json.Unmarshal into
// time.Duration fields works correctly. Non-string values are left unchanged.
func normalizeDurationStrings(raw map[string]json.RawMessage) error {
	for key, val := range raw {
		if !durationFields[key] || len(val) < 2 || val[0] != '"' {
			continue
		}
		var s string
		if err := json.Unmarshal(val, &s); err != nil {
			return fmt.Errorf("field %q: invalid duration string: %w", key, err)
		}
		d, err := time.ParseDuration(s)
		if err != nil {
			return fmt.Errorf("field %q: %w", key, err)
		}
		ns, err := json.Marshal(int64(d))
		if err != nil {
			return fmt.Errorf("field %q: failed to marshal nanoseconds: %w", key, err)
		}
		raw[key] = ns
	}
	return nil
}

// unfoldNestedLatencies expands an optional top-level "latencies" object in
// an admin-config JSON body into flat keys in place, so POST /admin/config
// accepts either shape, matching the flat/nested flexibility YAML config
// files already have via foldLegacyKeys. Every key inside the nested object
// must be one of LatenciesConfig's own fields: latency-calculator is a
// top-level-only field (see Configuration.LatencyCalculator) and is rejected
// here even though it is otherwise admin-configurable. It also returns an
// error if a field is set both at the top level and inside the nested
// "latencies" object.
func unfoldNestedLatencies(raw map[string]json.RawMessage) error {
	nestedRaw, ok := raw["latencies"]
	if !ok {
		return nil
	}

	var nested map[string]json.RawMessage
	if err := json.Unmarshal(nestedRaw, &nested); err != nil {
		return fmt.Errorf(`field "latencies": %w`, err)
	}

	var conflicts []string
	for key := range nested {
		if !latenciesYAMLKeySet[key] {
			return fmt.Errorf("field '%s' is not a latencies field", key)
		}
		if _, exists := raw[key]; exists {
			conflicts = append(conflicts, key)
		}
	}
	if len(conflicts) > 0 {
		return fmt.Errorf("latencies settings mix the flat layout (%s) with the nested latencies object; use only one",
			strings.Join(conflicts, ", "))
	}

	for key, val := range nested {
		raw[key] = val
	}
	delete(raw, "latencies")
	return nil
}

// foldFlatLatencies moves the legacy flat top-level latency keys in raw into
// a nested "latencies" object, the reverse of unfoldNestedLatencies. Update
// calls this after validating raw's keys against configurableFields (which
// uses the flat key names), so that the subsequent json.Unmarshal into a
// Configuration - whose Latencies field is nested under "latencies" -
// populates correctly regardless of which shape the caller originally sent.
func foldFlatLatencies(raw map[string]json.RawMessage) error {
	nested := make(map[string]json.RawMessage)
	for _, key := range latenciesYAMLKeys {
		if v, ok := raw[key]; ok {
			nested[key] = v
			delete(raw, key)
		}
	}
	if len(nested) == 0 {
		return nil
	}
	data, err := json.Marshal(nested)
	if err != nil {
		return fmt.Errorf("failed to marshal latencies: %w", err)
	}
	raw["latencies"] = data
	return nil
}

// Update validates a partial JSON update and returns:
//   - next: a deep copy of the receiver with the body's changes applied.
//     Ready to be atomically swapped in by the caller.
//   - update: a fresh Configuration populated only with the fields that
//     appeared in the body.
//   - latencyChanged: true if the body touched any latency-related field, so
//     the caller knows it must rebuild the latency calculator.
//
// "field absent" and "field set to null" both decode to a nil pointer or nil
// slice; explicit null no longer clears a metric. To clear a slice/map
// metric, send an empty value (`[]` or `{}`).
func (c *Configuration) Update(body []byte) (*Configuration, *Configuration, bool, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, nil, false, fmt.Errorf("failed to unmarshal payload: %w", err)
	}

	if err := unfoldNestedLatencies(raw); err != nil {
		return nil, nil, false, err
	}

	// convert any duration-string values (e.g. "1s") to nanosecond integers
	if err := normalizeDurationStrings(raw); err != nil {
		return nil, nil, false, err
	}

	latencyChanged := false
	for key := range raw {
		rebuildTag, isConfigurable := configurableFields[key]
		if !isConfigurable {
			return nil, nil, false, fmt.Errorf("field '%s' is not admin-configurable", key)
		}
		if rebuildTag == "latency" {
			latencyChanged = true
		}
	}

	// A "fake-metrics" partial only makes sense against an existing
	// FakeMetrics value: c.FakeMetrics is an engine-owned interface, so
	// without one already set there is no concrete type to unmarshal the
	// partial into (encoding/json cannot allocate one on its own), and the
	// partial would be silently dropped. Checked against raw rather than the
	// later unmarshaled update/next, which cannot distinguish the interface
	// staying nil because the body omitted the field from it staying nil
	// because there was no concrete type to allocate. An explicit null asks
	// for no change, so it stays a no-op rather than an error.
	//
	// Callers that want to enable fake metrics for the first time (no
	// --fake-metrics at startup) must seed c.FakeMetrics via
	// Engine.NewFakeMetrics before calling Update; see SimContext.ApplyConfigUpdate.
	bodyHasFakeMetrics, err := rawRequestsFakeMetrics(raw)
	if err != nil {
		return nil, nil, false, err
	}
	if bodyHasFakeMetrics && c.FakeMetrics == nil {
		return nil, nil, false, errors.New("the simulator is reporting real metrics; fake metrics cannot be updated")
	}

	if err := foldFlatLatencies(raw); err != nil {
		return nil, nil, false, err
	}
	// re-marshal after normalization and folding so subsequent Unmarshal calls
	// get integers and see Latencies nested under "latencies"
	body, err = json.Marshal(raw)
	if err != nil {
		return nil, nil, false, fmt.Errorf("failed to re-marshal normalized payload: %w", err)
	}

	// update is a fresh struct populated only with the body's fields; the
	// caller reads update.FakeMetrics to decide whether to apply Prometheus
	// side effects. It is pre-seeded from c's concrete type, which
	// json.Unmarshal cannot allocate into a bare interface field itself, only
	// when the body actually carries fake metrics -- otherwise update would
	// report a change the body never asked for.
	update := &Configuration{}
	if bodyHasFakeMetrics {
		update.FakeMetrics = c.FakeMetrics.New()
	}
	if err := json.Unmarshal(body, update); err != nil {
		return nil, nil, false, fmt.Errorf("failed to unmarshal payload: %w", err)
	}

	// next is a deep copy of c; unmarshalling body on top merges body fields
	// into next, including overlaying the fake-metrics partial onto next's
	// (deep-copied) FakeMetrics. validate() then sees the fully merged state.
	next, err := c.Copy()
	if err != nil {
		return nil, nil, false, fmt.Errorf("failed to copy configuration: %w", err)
	}
	if err := json.Unmarshal(body, next); err != nil {
		return nil, nil, false, fmt.Errorf("failed to unmarshal payload: %w", err)
	}
	if bodyHasFakeMetrics {
		if next.FakeMetrics, err = replaceFakeMetricsFields(c.FakeMetrics, raw["fake-metrics"]); err != nil {
			return nil, nil, false, err
		}
	}

	if err := next.validate(); err != nil {
		return nil, nil, false, err
	}
	return next, update, latencyChanged, nil
}

// replaceFakeMetricsFields returns a copy of current with each field partial
// names replaced as a whole, so a labeled metric keeps only the label values
// partial gives it. A field partial sets to null keeps its current value.
func replaceFakeMetricsFields(current FakeMetrics, partial json.RawMessage) (FakeMetrics, error) {
	data, err := json.Marshal(current)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal fake metrics: %w", err)
	}
	var fields, partialFields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, fmt.Errorf("failed to unmarshal fake metrics: %w", err)
	}
	if err := json.Unmarshal(partial, &partialFields); err != nil {
		return nil, fmt.Errorf("failed to unmarshal fake metrics payload: %w", err)
	}
	for name, value := range partialFields {
		if strings.TrimSpace(string(value)) != "null" {
			fields[name] = value
		}
	}
	if data, err = json.Marshal(fields); err != nil {
		return nil, fmt.Errorf("failed to marshal fake metrics: %w", err)
	}
	replaced := current.New()
	if err := json.Unmarshal(data, replaced); err != nil {
		return nil, fmt.Errorf("failed to unmarshal fake metrics: %w", err)
	}
	return replaced, nil
}

// BodyRequestsFakeMetrics reports whether body is a JSON object that includes
// a non-null "fake-metrics" field. Used by admin-config to decide whether to
// seed a concrete FakeMetrics before Configuration.Update.
func BodyRequestsFakeMetrics(body []byte) (bool, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(body, &raw); err != nil {
		return false, fmt.Errorf("failed to unmarshal payload: %w", err)
	}
	return rawRequestsFakeMetrics(raw)
}

func rawRequestsFakeMetrics(raw map[string]json.RawMessage) (bool, error) {
	rawFakeMetrics, ok := raw["fake-metrics"]
	if !ok {
		return false, nil
	}
	if strings.TrimSpace(string(rawFakeMetrics)) == "null" {
		return false, nil
	}
	return true, nil
}

// Copy returns a deep copy of c.
func (c *Configuration) Copy() (*Configuration, error) {
	var dst Configuration
	// Pre-seed FakeMetrics with a fresh instance of c's concrete type: the
	// json.Unmarshal below cannot allocate one into a bare interface field
	// itself.
	if c.FakeMetrics != nil {
		dst.FakeMetrics = c.FakeMetrics.New()
	}
	data, err := json.Marshal(c)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(data, &dst); err != nil {
		return nil, err
	}
	// Unexported, so the round trip above drops it. The copy must keep reporting
	// the engine-named fields under the engine's names.
	dst.fieldNames = maps.Clone(c.fieldNames)
	return &dst, nil
}

// cleanedMap returns the configuration as a JSON-friendly map with internal
// fields removed/renamed for external display (logs, /admin/config GET).
// Latencies' json tag already nests the latency fields under "latencies",
// the same way KVCacheConfig is nested under "kvcache".
func (c *Configuration) cleanedMap() (map[string]any, error) {
	cfgJSON, err := json.Marshal(c)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal configuration to JSON: %w", err)
	}

	var m map[string]any
	if err := json.Unmarshal(cfgJSON, &m); err != nil {
		return nil, fmt.Errorf("failed to unmarshal JSON to map: %w", err)
	}
	if c.DPSize > 1 {
		// in DP mode, the per-rank port is not meaningful externally
		delete(m, "port")
	}
	// The fields the engines disagree on the name of are reported under the
	// running engine's name for them, the same name their flag and config key
	// carry. A field no engine declared keeps its placeholder key.
	for field, name := range c.fieldNames {
		if value, ok := m[field]; ok {
			delete(m, field)
			m[name] = value
		}
	}
	formatDurationFields(m)
	if latencies, ok := m["latencies"].(map[string]any); ok {
		formatDurationFields(latencies)
	}
	return m, nil
}

// formatDurationFields rewrites, in place, every key in m that names a
// time.Duration field of Configuration from the nanosecond count
// json.Unmarshal produced (as a float64) into a Go duration string (e.g.
// "250ms"). Used for both the top-level map and the nested "latencies" map,
// since durationFields holds flat key names shared by both.
func formatDurationFields(m map[string]any) {
	for key := range durationFields {
		if v, ok := m[key]; ok {
			if ns, ok := v.(float64); ok {
				m[key] = time.Duration(int64(ns)).String()
			}
		}
	}
}

// MarshalCleaned returns the configuration as JSON suitable for external
// display (e.g. /admin/config GET), with internal fields removed.
func (c *Configuration) MarshalCleaned() ([]byte, error) {
	m, err := c.cleanedMap()
	if err != nil {
		return nil, err
	}
	return json.Marshal(m)
}

func (c *Configuration) Show(logger logr.Logger) error {
	m, err := c.cleanedMap()
	if err != nil {
		return err
	}
	cfgJSON, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal configuration to JSON: %w", err)
	}
	logger.V(logging.INFO).Info("Configuration:", "", string(cfgJSON))
	return nil
}
