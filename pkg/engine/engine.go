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

	"github.com/buaazp/fasthttprouter"
	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/spf13/pflag"
	"google.golang.org/grpc"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
)

// Engine supplies one backend's own defaults, CLI flags, configuration
// validation, and HTTP/gRPC transport surface.
type Engine interface {
	// Name identifies the engine backend, e.g. "vllm".
	Name() string
	// NewRequestValidator compiles the backend's strict request validator.
	NewRequestValidator() (communication.RequestValidator, error)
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
	// BindHTTP registers the engine's own HTTP routes on r, on top of the
	// common routes comm's own HTTP server already registers.
	BindHTTP(r *fasthttprouter.Router, comm *communication.Communication)
	// BindGRPC registers the engine's own gRPC service on server and reports
	// whether the engine has a gRPC surface at all. Communication does not
	// open a gRPC listener when it returns false.
	BindGRPC(server *grpc.Server, comm *communication.Communication) bool
	// ErrorBody returns the body of a non-streaming error response to a route of
	// the given family, framed the way this engine frames it.
	ErrorBody(err api.Error, route api.ErrorRoute) any
	// StreamErrorBody returns the body of a single error frame in a streaming
	// response, which an engine need not frame the way ErrorBody does.
	StreamErrorBody(err api.Error, route api.ErrorRoute) any
	// DecorateChatChoice adds any fields this engine puts on a chat-completion
	// choice beyond the OpenAI-compatible core, called once per choice -- for
	// the full response and for each streamed chunk alike. vLLM returns choice
	// unchanged.
	DecorateChatChoice(choice api.ChatRespChoice) api.ChatRespChoice
	// DecorateChatChunkChoice is DecorateChatChoice's streaming-chunk counterpart.
	DecorateChatChunkChoice(choice api.ChatRespChunkChoice) api.ChatRespChunkChoice
	// ChatToolCallsFinishReason returns the finish reason of a chat-completion
	// choice that ends in tool calls; named reports whether tool_choice named
	// the function to call.
	ChatToolCallsFinishReason(named bool) string
	// EmptyModelNotFound reports whether a request to a route of the given
	// family that sets "model" to the empty string gets the unknown-model 404
	// rather than the served model. A missing or null model is the served model.
	EmptyModelNotFound(route api.ErrorRoute) bool
	// QueueFullStatus is the HTTP status of a request rejected because the
	// waiting queue is full.
	QueueFullStatus() int
	// StreamErrorInBand reports whether a streaming request to a route of the
	// given family that fails with err before producing any content gets a 200
	// response carrying the error as a frame, rather than err's own status.
	StreamErrorInBand(err api.Error, route api.ErrorRoute) bool
	// DecorateTextChoice adds any fields this engine puts on a text-completion
	// choice; both the full response and streamed chunks reuse this one type.
	DecorateTextChoice(choice api.TextRespChoice) api.TextRespChoice
	// DecorateMessagesCountTokens adds any fields this engine puts on a
	// /v1/messages/count_tokens response beyond input_tokens.
	DecorateMessagesCountTokens(resp api.MessagesCountTokensResponse) api.MessagesCountTokensResponse
	// DecorateMessagesDeltaUsage adds any fields this engine puts on the usage
	// of a streamed message_delta event beyond output_tokens; full is the
	// request's complete Messages usage.
	DecorateMessagesDeltaUsage(usage api.MessagesStreamUsage, full api.MessagesUsage) api.MessagesStreamUsage
	// ReasoningFieldName names the field this engine emits an assistant
	// message's reasoning prefix under: vLLM spells it "reasoning", SGLang
	// "reasoning_content".
	ReasoningFieldName() string
	// ChatReasoningUsage reports whether the engine puts the reasoning-token
	// count in a chat-completion usage on its own.
	ChatReasoningUsage() bool
	// DecorateTokenizeResponse adds any fields this engine puts on a /tokenize
	// response beyond count, tokens and max_model_len; tokenStrs are the
	// prompt's token strings.
	DecorateTokenizeResponse(resp api.TokenizeResponse, req api.TokenizeRequest, tokenStrs []string) api.TokenizeResponse
	// NewMetricsAdapter builds the engine's own metrics adapter, registering
	// its collectors on registry. ctx must match the one passed to
	// metrics.NewMetricsBus.
	NewMetricsAdapter(ctx context.Context, registry *prometheus.Registry,
		logger logr.Logger, config common.Configuration) (metrics.MetricsAdapter, error)
	// NewKVEventEncoder builds the encoder that turns the block cache's
	// engine-independent events into this engine's KV-event wire format.
	NewKVEventEncoder(config common.Configuration) (kvcache.EventEncoder, error)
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
