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

// Contains structures and functions related to requests for all supported APIs
package api

import (
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
	"go.opentelemetry.io/otel/trace"
)

const (
	RoleAssistant               = "assistant"
	RoleUser                    = "user"
	inputItemMessage            = "message"
	inputItemFunctionCall       = "function_call"
	inputItemFunctionCallOutput = "function_call_output"
	ResponsesInputText          = "input_text"
	ResponsesInputImage         = "input_image"
	ResponsesInputAudio         = "input_audio"
	StartMessageSeparator       = "### "
	EndMessageSeparator         = "\n"
	nullString                  = "null"
	// ResponsesIncludeLogprobs is the include value that enables logprobs in the Responses API
	ResponsesIncludeLogprobs = "message.output_text.logprobs"
)

// Request defines an interface for request information retrieval
type Request interface {
	// GetRequestID returns the unique request id
	GetRequestID() string
	// SetRequestID sets the request id
	SetRequestID(id string)
	// TraceContext returns the caller's trace context, invalid when it sent none
	TraceContext() trace.SpanContext
	// SetTraceContext sets the caller's trace context
	SetTraceContext(traceContext trace.SpanContext)
	// IsStream returns boolean that defines is response should be streamed
	IsStream() bool
	// GetModel returns model name as defined in the request
	GetModel() string
	// GetDisplayedModel returns model name to be used in the processing
	// in case served model names were defined on the simulator load, and this request
	// contains one of aliases of the base model - the first alias is used as the model name
	// in all other cases - the model name is used as is from the request
	GetDisplayedModel() string
	// SetDisplayedModel sets the displayed model name for the request
	SetDisplayedModel(model string)
	// IsModelLoRA returns whether the displayed model is a LoRA adapter, as determined
	// once at admission time
	IsModelLoRA() bool
	// SetIsModelLoRA records whether the displayed model is a LoRA adapter
	SetIsModelLoRA(isModelLoRA bool)
	// GetLoraName returns the LoRA name or nil if model is the base model
	GetLoraName() *string
	GetLoraID() *int
	// GetCacheSalt returns the request's cache salt, or nil when none was sent
	GetCacheSalt() *string
	// SetModelLoraID sets the LoRA ID for the request, ID == 0 means the base model
	SetModelLoraID(id int)
	// IncludeUsage returns true if usage statistics should be include in the response
	IncludeUsage() bool
	// GetNumberOfCachedPromptTokens returns the number of tokens in the prompt that are
	// in the local KV Cache
	GetNumberOfCachedPromptTokens() int
	// SetNumberOfCachedPromptTokens sets the number of tokens in the prompt that are
	// in the local KV Cache
	SetNumberOfCachedPromptTokens(cachedPromptTokens int)
	// GetNumberOfCPUCachedPromptTokens returns how many of the cached prompt tokens are
	// in the CPU tier of the local KV Cache and not in GPU memory
	GetNumberOfCPUCachedPromptTokens() int
	// SetNumberOfCPUCachedPromptTokens sets how many of the cached prompt tokens are
	// in the CPU tier of the local KV Cache and not in GPU memory
	SetNumberOfCPUCachedPromptTokens(cpuCachedPromptTokens int)
	// GetTools returns tools to use (in chat completions)
	GetTools() []Tool
	// GetToolChoice returns tool choice (in chat completions)
	GetToolChoice() ToolChoice
	// GetMaxCompletionTokens returns the maximum completion tokens requested
	GetMaxCompletionTokens() *int64
	GetMinTokens() *int64
	// GetIgnoreEOS returns true if the end-of-sequence tokens will be ignored
	GetIgnoreEOS() bool
	// IsDoRemoteDecode() returns true if do_remote_decode field is true in the request,
	// when the field is true, the decode phase should be done on remote pod,
	// whereas prefill phase is done on local pod, thus this is a prefill request
	IsDoRemoteDecode() bool
	// IsDoRemotePrefill() returns true if do_remote_prefill field is true in the request,
	// when the field is true, the prefill phase should be done on remote pod,
	// whereas decode phase is done on local pod, thus this is a decode request
	IsDoRemotePrefill() bool
	// IsKVLeaseExpired returns true if this is a decode request and the lease on
	// its remote KV blocks has run out by the given time
	IsKVLeaseExpired(at time.Time) bool
	// ExtractMaxTokens extracts the max tokens from the request:
	// for chat completions - max_completion_tokens field is used
	// for text completions - max_tokens field is used
	ExtractMaxTokens() *int64
	// GetLogprobs returns nil if no logprobs needed, or pointer to number of logprob options to include
	GetLogprobs() *int
	// GetN returns the number of completion choices to generate, defaulting to 1
	GetN() int
	// GetReturnTokenIDs reports whether the response carries the prompt and output token ids
	GetReturnTokenIDs() bool
	// GetRawN returns the raw n pointer from the request, nil when the field was
	// omitted. Used by validation to reject explicit n <= 0 while still allowing
	// the absent case to default to 1.
	GetRawN() *int
	// GetCacheHitThreshold returns the cache hit threshold (0-1) or nil if not set
	GetCacheHitThreshold() *float64
	// TokenizedPrompt returns the tokenized prompt
	TokenizedPrompt() *Tokenized
	// SetTokenizedPrompt sets the tokenized prompt
	SetTokenizedPrompt(tokenized *Tokenized)
	// TokenizedPromptForEcho returns the tokenized response in echo mode
	TokenizedPromptForEcho() *Tokenized
	// SetTokenizedPromptForEcho sets the tokenized response in echo mode
	SetTokenizedPromptForEcho(tokenized *Tokenized)
	// MMFeatures returns the multimodal features
	MMFeatures() *RenderMMFeatures
	// SetMMFeatures sets the multimodal features
	SetMMFeatures(mmFeatures *RenderMMFeatures)

	// CacheThresholdFinishReason returns cacheThresholdFinishReason,  when true,
	// forces a cache_threshold finish reason
	CacheThresholdFinishReason() bool
	// SetCacheThresholdFinishReason sets cacheThresholdFinishReason
	SetCacheThresholdFinishReason(bool)
	// AcceptsStreamFailure reports whether a mid-stream failure can be injected
	// into the request when it is streamed. Only true for chat and text
	// completions.
	AcceptsStreamFailure() bool
	// SetSendImage records whether an image will be emitted with this response.
	// Only meaningful for chat completions in omni mode; no-op for all other request types.
	SetSendImage(bool)
	// SendImage reports whether an image will be emitted with this response.
	SendImage() bool
	// SetReasoningPercentageOverride records the reasoning share carried by the
	// X-Reasoning-Percentage header, which takes precedence over the configured
	// --reasoning-percentage for this request alone. Only meaningful for chat
	// completions; no-op for all other request types.
	SetReasoningPercentageOverride(*int)
	// ReasoningPercentageOverride returns the reasoning share this request
	// carries, or nil when it carries none.
	ReasoningPercentageOverride() *int
	// SetUsesForwardedPromptTokenIDs records whether the request uses
	// kv_transfer_params.prompt_token_ids as the prompt instead of rendering
	// it. Call it before Unmarshal, which reads the field only when it is used.
	// Requests that do not read the field ignore it.
	SetUsesForwardedPromptTokenIDs(bool)
	// SetStreamFailure records the mid-stream failure injected into this
	// request. Only meaningful for chat and text completions; no-op for all
	// other request types.
	SetStreamFailure(*StreamFailure)
	// StreamFailure returns the mid-stream failure injected into this request,
	// or nil when there is none.
	StreamFailure() *StreamFailure
}

// StreamFailure is a failure injected into a streamed response once a choice
// has streamed AfterTokens tokens.
type StreamFailure struct {
	// Type is the failure type, one of common.ValidStreamFailureTypes.
	Type string
	// AfterTokens is the number of tokens a choice streams before it fails.
	AfterTokens int
	// HeaderValue is the X-Stream-Failure value the failure came from, empty
	// for a failure drawn from the configuration.
	HeaderValue string
}

// baseRequest contains base completions request related information
type baseRequest struct {
	// RequestID is the unique id of this request
	RequestID string
	// traceContext is the caller's trace context
	traceContext trace.SpanContext
	// Model defines Model name to use for "inference",
	// could be base Model name or one of available LoRA adapters
	Model string `json:"model"`
	// DisplayedModel is the model name to be used in the request processing and in the response,
	// in case served model names were defined on the simulator load, and this request contains one of aliases of the base model - the first alias is used as the DisplayedModel name
	// in all other cases - the Model name is used as is from the request
	DisplayedModel string
	// isModelLoRA records whether DisplayedModel was a LoRA adapter at admission time
	isModelLoRA bool
	// ID of the LoRA adapter if the model is a LoRA, 0 if the model is the base model
	loraID int
	// Stream is a boolean value, defines whether response should be sent as a Stream
	Stream bool `json:"stream"`
	// KVParams kv transfer related fields
	KVParams *KVTransferParams `json:"kv_transfer_params,omitempty"`
	// CacheSalt scopes prefix-cache reuse to requests carrying the same salt, as in vLLM
	CacheSalt *string `json:"cache_salt,omitempty"`
	// The number of tokens in the prompt that are in the local KV Cache
	cachedPromptTokens int
	// The part of cachedPromptTokens that is in the CPU tier and not in GPU memory
	cpuCachedPromptTokens int
	// IgnoreEOS is a boolean value, true when the model should ignore end-of-sequence tokens
	IgnoreEOS bool `json:"ignore_eos"`
	// tokenizedPrompt is the tokenized prompt
	tokenizedPrompt *Tokenized
	// tokenizedPromptForEcho is the tokenized part of the prompt to be used in echo mode, exists only in echo mode
	tokenizedPromptForEcho *Tokenized
	// mmFeatures holds multimodal metadata produced by the tokenizer, exists only for multimodal requests
	mmFeatures *RenderMMFeatures
}

func (b *baseRequest) GetMinTokens() *int64 {
	return nil
}

// baseCompletionsRequest contains base completions request related information
type baseCompletionsRequest struct {
	baseRequest
	// StreamOptions defines streaming options in case Stream is set to true
	StreamOptions *StreamOptions `json:"stream_options,omitempty"`
	// CacheHitThreshold is a value between 0 and 1 that specifies the minimum cache hit rate required
	// to proceed with request processing. If the actual cache hit rate is below this threshold,
	// the request will return with cache_threshold finish reason.
	CacheHitThreshold *float64 `json:"cache_hit_threshold,omitempty"`
	// cacheThresholdFinishReason is a boolean value extracted from the request's HTTP header,
	//  when true, forces a cache_threshold finish reason
	cacheThresholdFinishReason bool
	// streamFailure is the mid-stream failure injected into this request, or nil.
	streamFailure *StreamFailure
	// N is the number of completion choices to generate for each prompt.
	// Optional and defaults to 1.
	N *int `json:"n,omitempty"`
	// ReturnTokenIDs adds the prompt and output token ids to the response: on completions on
	// every engine, on chat completions only under vLLM (see the ChatReturnTokenIDs transport hook)
	ReturnTokenIDs bool `json:"return_token_ids,omitempty"`
}

type KVTransferParams struct {
	// DoRemoteDecode boolean value, true when request's decode will be done on remote pod
	DoRemoteDecode bool `json:"do_remote_decode"`
	// DoRemotePrefill boolean value, true when request's prefill was done on remote pod
	DoRemotePrefill bool `json:"do_remote_prefill"`
	// RemoteEngineId is an identifier of the remote inference engine or backend to use for processing requests
	RemoteEngineId string `json:"remote_engine_id"`
	// RemoteBlockIds is a list of block identifiers to process remotely for distributed decoding
	RemoteBlockIds []string `json:"remote_block_ids"`
	// RemoteHost is a hostname or IP address of the remote server handling prefill
	RemoteHost string `json:"remote_host"`
	// RemotePort is a port of the remote server handling prefill
	RemotePort int `json:"remote_port"`
	// TPSize is the tensor parallelism size for KV cache transfer
	TPSize int `json:"tp_size" default:"1"`
	// RemoteBlocksExpiryUnixMs is when the lease on the remote blocks runs out, in
	// Unix milliseconds, 0 when they have no lease.
	RemoteBlocksExpiryUnixMs int64 `json:"remote_blocks_expiry_unix_ms,omitempty"`
}

// StreamOptions defines streaming options for streaming requests
type StreamOptions struct {
	// IncludeUsage is a boolean value, defines whether response contain usage statistics
	IncludeUsage bool `json:"include_usage"`
}

// PromptInput is a single prompt as it arrived on the wire. Exactly one of
// Text or Tokens is populated: Text for string-form prompts, Tokens for
// token-id-array-form prompts. /completions accepts both forms (and arrays of
// either), and downstream code branches on IsTokens to decide whether the
// prompt still needs to be tokenized.
type PromptInput struct {
	Text   string
	Tokens []uint32
}

// IsTokens reports whether this prompt is already tokenized.
func (p PromptInput) IsTokens() bool {
	return p.Tokens != nil
}

// Tokenized is the tokenized representation with numerical and string tokens
type Tokenized struct {
	Tokens  []uint32
	Strings []string
}

// Length returns the number of tokens of the Tokenized
func (t *Tokenized) Length() int {
	if len(t.Tokens) != 0 {
		return len(t.Tokens)
	}
	return len(t.Strings)
}

func (t *Tokenized) Trim(maxLen int) {
	if len(t.Tokens) > maxLen {
		t.Tokens = t.Tokens[:maxLen]
	}
	if len(t.Strings) > maxLen {
		t.Strings = t.Strings[:maxLen]
	}
}

func (t *Tokenized) Append(other Tokenized) {
	t.Strings = append(t.Strings, other.Strings...)
	t.Tokens = append(t.Tokens, other.Tokens...)
}

func (b *baseRequest) GetRequestID() string {
	return b.RequestID
}

func (b *baseRequest) SetRequestID(id string) {
	b.RequestID = id
}

func (b *baseRequest) TraceContext() trace.SpanContext {
	return b.traceContext
}

func (b *baseRequest) SetTraceContext(traceContext trace.SpanContext) {
	b.traceContext = traceContext
}

func (b *baseRequest) IsStream() bool {
	return b.Stream
}

func (b *baseRequest) GetModel() string {
	return b.Model
}

func (b *baseRequest) GetDisplayedModel() string {
	return b.DisplayedModel
}

func (b *baseRequest) SetDisplayedModel(model string) {
	b.DisplayedModel = model
}

func (b *baseRequest) IsModelLoRA() bool {
	return b.isModelLoRA
}

func (b *baseRequest) SetIsModelLoRA(isModelLoRA bool) {
	b.isModelLoRA = isModelLoRA
}

func (b *baseRequest) GetLoraName() *string {
	if b.loraID > 0 {
		name := b.Model
		return &name
	}
	return nil
}

func (b *baseRequest) GetLoraID() *int {
	if b.loraID > 0 {
		id := b.loraID
		return &id
	}
	return nil
}

func (b *baseRequest) GetCacheSalt() *string {
	if b.CacheSalt == nil || *b.CacheSalt == "" {
		return nil
	}
	return b.CacheSalt
}

func (b *baseRequest) SetModelLoraID(id int) {
	b.loraID = id
}

func (b *baseRequest) IncludeUsage() bool {
	return true
}

func (b *baseRequest) IsDoRemoteDecode() bool {
	return b.KVParams != nil && b.KVParams.DoRemoteDecode
}

func (b *baseRequest) IsDoRemotePrefill() bool {
	return b.KVParams != nil && b.KVParams.DoRemotePrefill
}

func (b *baseRequest) IsKVLeaseExpired(at time.Time) bool {
	return b.IsDoRemotePrefill() && b.KVParams.RemoteBlocksExpiryUnixMs != 0 &&
		at.UnixMilli() >= b.KVParams.RemoteBlocksExpiryUnixMs
}

// GetNumberOfCachedPromptTokens returns the number of tokens in the prompt that are
// in the local KV Cache
func (b *baseRequest) GetNumberOfCachedPromptTokens() int {
	return b.cachedPromptTokens
}

// GetIgnoreEOS returns the value of IgnoreEOS
func (b *baseRequest) GetIgnoreEOS() bool {
	return b.IgnoreEOS
}

// GetN returns 1 for non-completions requests that don't support the n parameter.
func (b *baseRequest) GetN() int {
	return 1
}

// GetRawN returns nil for non-completions requests that don't support the n parameter.
func (b *baseRequest) GetRawN() *int {
	return nil
}

// GetReturnTokenIDs returns false for requests that don't support return_token_ids.
func (b *baseRequest) GetReturnTokenIDs() bool {
	return false
}

// SetIgnoreEOS sets the value of IgnoreEOS
func (b *baseRequest) SetIgnoreEOS(ignoreEOS bool) {
	b.IgnoreEOS = ignoreEOS
}

// SetNumberOfCachedPromptTokens sets the number of tokens in the prompt that are
// in the local KV Cache
func (b *baseRequest) SetNumberOfCachedPromptTokens(cachedPromptTokens int) {
	b.cachedPromptTokens = cachedPromptTokens
}

// GetNumberOfCPUCachedPromptTokens returns how many of the cached prompt tokens are
// in the CPU tier of the local KV Cache and not in GPU memory
func (b *baseRequest) GetNumberOfCPUCachedPromptTokens() int {
	return b.cpuCachedPromptTokens
}

// SetNumberOfCPUCachedPromptTokens sets how many of the cached prompt tokens are
// in the CPU tier of the local KV Cache and not in GPU memory
func (b *baseRequest) SetNumberOfCPUCachedPromptTokens(cpuCachedPromptTokens int) {
	b.cpuCachedPromptTokens = cpuCachedPromptTokens
}

// GetCacheHitThreshold returns the cache hit threshold value
func (b *baseRequest) GetCacheHitThreshold() *float64 {
	return nil
}

// CacheThresholdFinishReason returns cacheThresholdFinishReason,  when true,
// forces a cache_threshold finish reason
func (b *baseRequest) CacheThresholdFinishReason() bool {
	return false
}

// SetCacheThresholdFinishReason sets cacheThresholdFinishReason
func (b *baseRequest) SetCacheThresholdFinishReason(value bool) {
}

// AcceptsStreamFailure returns false: a mid-stream failure is not injected
// into this request
func (b *baseRequest) AcceptsStreamFailure() bool {
	return false
}

func (b *baseRequest) SetStreamFailure(*StreamFailure) {}

func (b *baseRequest) StreamFailure() *StreamFailure { return nil }

// TokenizedPrompt returns the tokenized prompt
func (b *baseRequest) TokenizedPrompt() *Tokenized {
	return b.tokenizedPrompt
}

// SetTokenizedPrompt sets the tokenized prompt
func (b *baseRequest) SetTokenizedPrompt(tokenized *Tokenized) {
	b.tokenizedPrompt = tokenized
}

// TokenizedPromptForEcho returns the tokenized response in echo mode
func (b *baseRequest) TokenizedPromptForEcho() *Tokenized {
	return b.tokenizedPromptForEcho
}

// SetTokenizedPromptForEcho sets the tokenized response in echo mode
func (b *baseRequest) SetTokenizedPromptForEcho(tokenized *Tokenized) {
	b.tokenizedPromptForEcho = tokenized
}

// TokenizedPrompt returns the tokenized prompt
func (b *baseRequest) MMFeatures() *RenderMMFeatures {
	return b.mmFeatures
}

// SetMMFeatures sets the multimodal features
func (b *baseRequest) SetMMFeatures(mmFeatures *RenderMMFeatures) {
	b.mmFeatures = mmFeatures
}

func (b *baseRequest) SetSendImage(bool)                   {}
func (b *baseRequest) SendImage() bool                     { return false }
func (b *baseRequest) SetReasoningPercentageOverride(*int) {}
func (b *baseRequest) ReasoningPercentageOverride() *int   { return nil }
func (b *baseRequest) SetUsesForwardedPromptTokenIDs(bool) {}

func (b *baseCompletionsRequest) IncludeUsage() bool {
	return !b.Stream || (b.StreamOptions != nil && b.StreamOptions.IncludeUsage)
}

// GetN returns the number of completion choices to generate, defaulting to 1.
func (b *baseCompletionsRequest) GetN() int {
	if b.N == nil || *b.N <= 0 {
		return 1
	}
	return *b.N
}

// GetRawN returns the raw n pointer, nil when the field was omitted.
func (b *baseCompletionsRequest) GetRawN() *int {
	return b.N
}

// GetReturnTokenIDs returns the value of return_token_ids.
func (b *baseCompletionsRequest) GetReturnTokenIDs() bool {
	return b.ReturnTokenIDs
}

// GetCacheHitThreshold returns the cache hit threshold value
func (b *baseCompletionsRequest) GetCacheHitThreshold() *float64 {
	return b.CacheHitThreshold
}

// CacheThresholdFinishReason returns cacheThresholdFinishReason,  when true,
// forces a cache_threshold finish reason
func (b *baseCompletionsRequest) CacheThresholdFinishReason() bool {
	return b.cacheThresholdFinishReason
}

// SetCacheThresholdFinishReason sets cacheThresholdFinishReason
func (b *baseCompletionsRequest) SetCacheThresholdFinishReason(value bool) {
	b.cacheThresholdFinishReason = value
}

// AcceptsStreamFailure returns true: a streamed chat or text completion can
// fail mid-stream
func (b *baseCompletionsRequest) AcceptsStreamFailure() bool {
	return true
}

func (b *baseCompletionsRequest) SetStreamFailure(failure *StreamFailure) {
	b.streamFailure = failure
}

func (b *baseCompletionsRequest) StreamFailure() *StreamFailure {
	return b.streamFailure
}

// ChatCompletionsRequest defines structure of /chat/completions request
type ChatCompletionsRequest struct {
	baseCompletionsRequest
	// Messages list of request's Messages
	Messages []Message `json:"messages"`

	// The maximum number of tokens that can be generated in the chat
	// completions. This value can be used to control costs for text
	// generated via API.
	// This value is now deprecated in favor of max_completion_tokens
	// and is not compatible with o1 series models.
	MaxTokens *int64 `json:"max_tokens"`

	// An upper bound for the number of tokens that can be
	// generated for a completions, including visible output
	// tokens and reasoning tokens.
	MaxCompletionTokens *int64 `json:"max_completion_tokens"`

	MinTokens *int64 `json:"min_tokens"`

	// Tools is a list of tools the model may call.
	Tools []Tool `json:"tools,omitempty"`

	// ToolChoice controls which (if any) tool is called by the model.
	// It can be a string ("none", "auto", "required") or an object specifying the function.
	ToolChoice ToolChoice `json:"tool_choice,omitzero"`

	// ParallelToolCalls set to false limits the response to one tool call.
	// Read with UnmarshalParallelToolCalls.
	ParallelToolCalls *bool `json:"-"`

	// Logprobs controls whether log probabilities are included in the response
	Logprobs bool `json:"logprobs,omitempty"`

	// TopLogprobs controls how many alternative tokens to include in the logprobs
	TopLogprobs *int `json:"top_logprobs,omitempty"`

	// Modalities lists the output modalities the client wants. Supported values are
	// "text" and "audio". When "audio" is present the response includes message.audio
	// with base64-encoded audio and a transcript.
	Modalities []string `json:"modalities,omitempty"`
}

var _ Request = (*ChatCompletionsRequest)(nil)

// function defines a tool
type function struct {
	// Name is the function's name
	Name string `json:"name"`
	// Parameters are the parameters the function accepts
	Parameters map[string]any `json:"parameters,omitempty"`
	// Description is the function's description
	Description string `json:"description"`
}

// Tool defines a Tool to use in chat completions
type Tool struct {
	// Function describes the tool
	Function function `json:"function"`
	// Type defines the type of the tool, currently only functions are
	// supported
	Type string `json:"type"`
}

func (c *ChatCompletionsRequest) GetTools() []Tool {
	return c.Tools
}

func (c *ChatCompletionsRequest) GetToolChoice() ToolChoice {
	return c.ToolChoice
}

func (c *ChatCompletionsRequest) GetMaxCompletionTokens() *int64 {
	if c.MaxCompletionTokens != nil {
		return c.MaxCompletionTokens
	}
	return c.MaxTokens
}

func (c *ChatCompletionsRequest) GetMinTokens() *int64 {
	return c.MinTokens
}

// ExtractMaxTokens extracts the max tokens from the request
// for chat completions - max_completion_tokens field is used
func (req *ChatCompletionsRequest) ExtractMaxTokens() *int64 {
	return req.GetMaxCompletionTokens()
}

func (c *ChatCompletionsRequest) GetLogprobs() *int {
	if !c.Logprobs {
		return nil // No logprobs requested
	}
	if c.TopLogprobs != nil {
		return c.TopLogprobs // Return the top_logprobs value
	}
	// top_logprobs defaults to 0 in vLLM and SGLang: each token keeps its own
	// logprob and gets no alternatives.
	defaultVal := 0
	return &defaultVal
}

// v1/completions

// baseTextCompletionsRequest is the shared envelope for both forms of a
// /completions request: TextCompletionsParsedRequest (wire form, prompt may be
// a single string or an array) and TextCompletionsRequest (post-split
// processing form, single prompt). Only the Prompt field differs between the
// two; everything else lives here. The type is unexported because callers in
// other packages should hold a TextCompletionsParsedRequest or a
// TextCompletionsRequest and let the envelope details ride along by embedding.
type baseTextCompletionsRequest struct {
	baseCompletionsRequest

	// The maximum number of [tokens](/tokenizer) that can be generated in the
	// completions.
	//
	// The token count of your prompt plus `max_tokens` cannot exceed the
	// model's context length.
	MaxTokens *int64 `json:"max_tokens"`

	MinTokens *int64 `json:"min_tokens"`

	// Logprobs includes the log probabilities on the logprobs most likely
	// tokens, as well as the chosen tokens. For example, if logprobs is 5,
	// the API will return a list of the 5 most likely tokens. The API will
	// always return the logprob of the sampled token, so there may be up to
	// logprobs+1 elements in the response.
	Logprobs *int `json:"logprobs,omitempty"`

	// Echo makes each choice's text start with the prompt.
	Echo bool `json:"echo,omitempty"`
}

func (t *baseTextCompletionsRequest) GetMinTokens() *int64 {
	return t.MinTokens
}

// TextCompletionsParsedRequest is the wire form of a /completions request.
// On the wire `prompt` may be a single string or an array of strings; the
// custom UnmarshalJSON below normalizes both forms into Prompt, a plain
// string becomes a one-element slice. Used only between JSON unmarshalling
// and the simulator's split step; workers never see this type.
type TextCompletionsParsedRequest struct {
	baseTextCompletionsRequest
	// Prompt holds one or more prompts. Always non-empty for valid requests.
	Prompt []PromptInput `json:"prompt"`
}

// TextCompletionsRequest is the processing form of a /completions request:
// it always carries a single prompt.
type TextCompletionsRequest struct {
	baseTextCompletionsRequest
	// Prompt is the single prompt this request will generate against.
	Prompt PromptInput
	// ResponseID is the id of the request this prompt was split from. All the
	// prompts of one request report it as the response id.
	ResponseID string
}

// UnmarshalJSON accepts any of the four wire forms allowed for the `prompt`
// field: a string, an array of strings, an array of token ids, or an array
// of token-id arrays, and normalizes them into a []PromptInput.
func (t *TextCompletionsParsedRequest) UnmarshalJSON(data []byte) error {
	type alias struct {
		baseTextCompletionsRequest
		Prompt json.RawMessage `json:"prompt"`
	}
	var a alias
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	t.baseTextCompletionsRequest = a.baseTextCompletionsRequest

	if len(a.Prompt) == 0 || string(a.Prompt) == nullString {
		t.Prompt = nil
		return nil
	}

	// prompt is a string
	var str string
	if err := json.Unmarshal(a.Prompt, &str); err == nil {
		t.Prompt = []PromptInput{{Text: str}}
		return nil
	}
	// prompt is an array of strings
	var strs []string
	if err := json.Unmarshal(a.Prompt, &strs); err == nil {
		t.Prompt = make([]PromptInput, len(strs))
		for i, s := range strs {
			t.Prompt[i] = PromptInput{Text: s}
		}
		return nil
	}
	// prompt is an array of token ids
	var tokens []uint32
	if err := json.Unmarshal(a.Prompt, &tokens); err == nil {
		t.Prompt = []PromptInput{{Tokens: tokens}}
		return nil
	}
	// prompt is an array of arrays of token ids
	var tokenLists [][]uint32
	if err := json.Unmarshal(a.Prompt, &tokenLists); err != nil {
		return fmt.Errorf("prompt must be a string, an array of strings, an array of token ids, or an array of arrays of token ids: %w", err)
	}
	t.Prompt = make([]PromptInput, len(tokenLists))
	for i, ids := range tokenLists {
		t.Prompt[i] = PromptInput{Tokens: ids}
	}
	return nil
}

// MarshalJSON emits the prompt back in the wire form that mirrors the input
// shape preserved on each PromptInput: a single text prompt as a string, a
// single token-id prompt as a numeric array, multiple text prompts as an
// array of strings, and multiple token-id prompts as an array of numeric
// arrays. nil/empty Prompt is emitted as JSON null.
// Used in the tests.
func (t *TextCompletionsParsedRequest) MarshalJSON() ([]byte, error) {
	type alias struct {
		baseTextCompletionsRequest
		Prompt any `json:"prompt"`
	}
	a := alias{baseTextCompletionsRequest: t.baseTextCompletionsRequest}

	switch {
	case len(t.Prompt) == 0:
		a.Prompt = nil
	case len(t.Prompt) == 1:
		if t.Prompt[0].IsTokens() {
			a.Prompt = t.Prompt[0].Tokens
		} else {
			a.Prompt = t.Prompt[0].Text
		}
	default:
		// vLLM only accepts homogeneous prompt arrays: all strings or all
		// token-id arrays. Reject mixed inputs rather than silently dropping
		// the minority shape.
		firstIsTokens := t.Prompt[0].IsTokens()
		for i, p := range t.Prompt[1:] {
			if p.IsTokens() != firstIsTokens {
				return nil, fmt.Errorf("prompt array is not homogeneous: entry 0 and entry %d have different types", i+1)
			}
		}
		if firstIsTokens {
			arrs := make([][]uint32, len(t.Prompt))
			for i, p := range t.Prompt {
				arrs[i] = p.Tokens
			}
			a.Prompt = arrs
		} else {
			strs := make([]string, len(t.Prompt))
			for i, p := range t.Prompt {
				strs[i] = p.Text
			}
			a.Prompt = strs
		}
	}
	return json.Marshal(a)
}

// AsSingle returns a single-prompt TextCompletionsRequest for t.Prompt[index],
// sharing this request's envelope (model, lora, max_tokens, KV params, ...). The
// sub-request's RequestID is stamped as "<requestID>-<index>" so each sub
// carries a unique, deterministic id derived from the parent, while ResponseID
// keeps the parent's id for the response.
//
// This helper exists so the splitting logic, which lives in another package,
// can produce sub-requests without needing access to the unexported
// baseTextCompletionsRequest field.
func (t *TextCompletionsParsedRequest) AsSingle(index int) TextCompletionsRequest {
	sub := TextCompletionsRequest{
		baseTextCompletionsRequest: t.baseTextCompletionsRequest,
		Prompt:                     t.Prompt[index],
	}
	sub.RequestID = fmt.Sprintf("%s-%d", t.RequestID, index)
	sub.ResponseID = t.RequestID
	if sub.Prompt.IsTokens() {
		// prompt arrived already tokenized; pre-populate TokenizedPrompt so the
		// worker can skip the encode() round-trip. Strings is left nil and
		// rebuilt on demand by the request's tokenizedPromptForEcho.
		sub.tokenizedPrompt = &Tokenized{Tokens: sub.Prompt.Tokens}
	}
	return sub
}

var _ Request = (*TextCompletionsRequest)(nil)
var _ Request = (*TextCompletionsParsedRequest)(nil)

// Methods below are shared between TextCompletionsRequest and
// TextCompletionsParsedRequest via embedding of baseTextCompletionsRequest.

func (b *baseTextCompletionsRequest) GetTools() []Tool {
	return nil
}

func (b *baseTextCompletionsRequest) GetToolChoice() ToolChoice {
	return ToolChoice{}
}

// IsEchoOnly reports whether the client wants the prompt without a completion.
func (b *baseTextCompletionsRequest) IsEchoOnly() bool {
	return b.Echo && b.MaxTokens != nil && *b.MaxTokens == 0
}

func (b *baseTextCompletionsRequest) GetMaxCompletionTokens() *int64 {
	// vLLM validates echo-only requests with a one-token sampling budget.
	if b.IsEchoOnly() {
		return new(int64(1))
	}
	return b.MaxTokens
}

// ExtractMaxTokens extracts the max tokens from the request
// for text completions - max_tokens field is used.
func (b *baseTextCompletionsRequest) ExtractMaxTokens() *int64 {
	return b.MaxTokens
}

func (b *baseTextCompletionsRequest) GetLogprobs() *int {
	return b.Logprobs
}

// GenerationRequest defines structure of generation request
type GenerationRequest struct {
	baseRequest
	// Prompt defines request's content
	Prompt string

	// The maximum number of [tokens](/tokenizer) that can be generated in the
	// completions.
	//
	// The token count of your prompt plus `max_tokens` cannot exceed the model's
	// context length.
	MaxTokens *int64

	// MinTokens is the minimum number of tokens to generate before an
	// end-of-sequence token may end the completion.
	MinTokens *int64
}

var _ Request = (*GenerationRequest)(nil)

func (c *GenerationRequest) GetTools() []Tool {
	return nil
}

func (c *GenerationRequest) GetToolChoice() ToolChoice {
	return ToolChoice{}
}

func (c *GenerationRequest) GetMaxCompletionTokens() *int64 {
	return c.MaxTokens
}

// ExtractMaxTokens extracts the max tokens from the request
// for text completions - max_tokens field is used
func (req *GenerationRequest) ExtractMaxTokens() *int64 {
	return req.MaxTokens
}

func (c *GenerationRequest) GetMinTokens() *int64 {
	return c.MinTokens
}

func (t *GenerationRequest) GetLogprobs() *int {
	return nil
}

func NewGenerationRequest(requestID string, stream bool, model string, maxTokens *int64) *GenerationRequest {
	return &GenerationRequest{
		baseRequest: baseRequest{
			RequestID: requestID,
			Stream:    stream,
			Model:     model,
		},
		MaxTokens: maxTokens,
	}
}

// Responses

type ResponsesRequest struct {
	baseRequest
	Input              []InputItem `json:"input,omitempty"`
	Instructions       string      `json:"instructions,omitempty"`
	PreviousResponseID *string     `json:"previous_response_id,omitempty"`
	MaxOutputTokens    *int64      `json:"max_output_tokens,omitempty"`
	// Ignored for now, always text
	Text *TextSettings `json:"text,omitempty"`
	// Include specifies additional output data to include. Use "message.output_text.logprobs" to include logprobs.
	Include []string `json:"include,omitempty"`
	// TopLogprobs specifies the number of most likely tokens to return at each position with log probabilities.
	TopLogprobs *int `json:"top_logprobs,omitempty"`
	// Tools is a list of tools the model may call (Responses flat function schema, normalized to Tool).
	Tools []Tool `json:"tools,omitempty"`
	// ToolChoice controls which (if any) tool is called by the model.
	ToolChoice        ToolChoice `json:"tool_choice,omitzero"`
	ParallelToolCalls *bool      `json:"parallel_tool_calls,omitempty"`

	// Keep Responses-only wire metadata on this request, separate from the tools used for generation.
	responseTools []responses.FunctionToolParam
	// renderTools holds the tools in the Chat Completions shape vLLM gives the chat template.
	renderTools json.RawMessage
}

var _ Request = (*ResponsesRequest)(nil)

type TextSettings struct {
	Format *TextFormat `json:"format,omitempty"`
}

type TextFormat struct {
	Type       string          `json:"type"` // text, json_object, json_schema
	JsonSchema *JSONSchemaSpec `json:"json_schema,omitempty"`
}

type JSONSchemaSpec struct {
	Name   string         `json:"name"`
	Strict *bool          `json:"strict,omitempty"`
	Schema map[string]any `json:"schema"`
}

type InputItem interface {
	isInputItem()
	json.Unmarshaler
}

type InputMessage struct {
	Type    string         `json:"type"` // always "message"
	Role    string         `json:"role"` // user, system, developer
	Status  string         `json:"status,omitempty"`
	Content []InputContent `json:"content"`
}

func (InputMessage) isInputItem() {}

// InputFunctionCall is a prior model function_call item echoed in Responses input.
type InputFunctionCall struct {
	Type      string `json:"type"` // always "function_call"
	ID        string `json:"id,omitempty"`
	CallID    string `json:"call_id,omitempty"`
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments,omitempty"`
	Status    string `json:"status,omitempty"`
}

func (InputFunctionCall) isInputItem() {}

func (f *InputFunctionCall) UnmarshalJSON(data []byte) error {
	type alias InputFunctionCall
	var a alias
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	if a.Type != "" && a.Type != inputItemFunctionCall {
		return fmt.Errorf("unsupported input item type %q", a.Type)
	}
	a.Type = inputItemFunctionCall
	*f = InputFunctionCall(a)
	return nil
}

// InputFunctionCallOutput is a tool result item in Responses input.
type InputFunctionCallOutput struct {
	Type   string `json:"type"` // always "function_call_output"
	CallID string `json:"call_id,omitempty"`
	Output string `json:"output,omitempty"`
}

func (InputFunctionCallOutput) isInputItem() {}

func (f *InputFunctionCallOutput) UnmarshalJSON(data []byte) error {
	type alias InputFunctionCallOutput
	var a alias
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	if a.Type != "" && a.Type != inputItemFunctionCallOutput {
		return fmt.Errorf("unsupported input item type %q", a.Type)
	}
	a.Type = inputItemFunctionCallOutput
	*f = InputFunctionCallOutput(a)
	return nil
}

// HasFunctionCallOutput reports whether input contains any function_call_output item.
func HasFunctionCallOutput(input []InputItem) bool {
	for _, item := range input {
		if _, ok := item.(*InputFunctionCallOutput); ok {
			return true
		}
	}
	return false
}

func (m *InputMessage) UnmarshalJSON(data []byte) error {
	var raw struct {
		Type    string          `json:"type"`
		Role    string          `json:"role"`
		Status  string          `json:"status"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	if raw.Type != "" && raw.Type != inputItemMessage {
		return fmt.Errorf("unsupported input item type %q", raw.Type)
	}
	m.Type = inputItemMessage
	m.Role = raw.Role
	m.Status = raw.Status

	if len(raw.Content) == 0 || string(raw.Content) == nullString {
		return nil
	}
	// content can be a plain string or an array of InputContent objects
	var str string
	if err := json.Unmarshal(raw.Content, &str); err == nil {
		m.Content = []InputContent{{Type: ResponsesInputText, Text: str}}
		return nil
	}
	return json.Unmarshal(raw.Content, &m.Content)
}

func (m *InputMessage) PlainText(includeRole bool) string {
	var builder strings.Builder

	if includeRole {
		builder.WriteString(m.Role)
		builder.WriteString(": ")
	}

	var parts []string
	for _, c := range m.Content {
		switch c.Type {
		case ResponsesInputText:
			parts = append(parts, c.Text)
		case ResponsesInputImage:
			parts = append(parts, "image: "+c.ImageURL)
		case ResponsesInputAudio:
			parts = append(parts, "audio: "+c.AudioFormat)
		}
	}
	builder.WriteString(strings.Join(parts, "\n"))

	return builder.String()
}

type InputContent struct {
	Type     string `json:"type"` // input_text, input_image, input_audio
	Text     string `json:"text,omitempty"`
	ImageURL string `json:"image_url,omitempty"` // URL for input_image
	// Fields for input_audio
	AudioData   string `json:"data,omitempty"`   // base64-encoded audio data
	AudioFormat string `json:"format,omitempty"` // audio format (e.g. "wav", "mp3")
}

func (c *InputContent) UnmarshalJSON(data []byte) error {
	var raw struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		ImageURL string `json:"image_url"`
		// Audio fields
		Data   string `json:"data"`
		Format string `json:"format"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	switch raw.Type {
	case "", ResponsesInputText, ResponsesOutputText:
		c.Type = ResponsesInputText
		c.Text = raw.Text
	case ResponsesInputImage:
		c.Type = ResponsesInputImage
		c.ImageURL = raw.ImageURL
	case ResponsesInputAudio:
		c.Type = ResponsesInputAudio
		c.AudioData = raw.Data
		c.AudioFormat = raw.Format
	default:
		return fmt.Errorf("unsupported input content type %q", raw.Type)
	}
	return nil
}

// UnmarshalJSON handles:
// - a plain string: wrapped into a single user InputMessage
// - an array of input items: message, function_call, function_call_output
func (req *ResponsesRequest) UnmarshalJSON(data []byte) error {
	// Use an alias to unmarshal all fields except Input and tools normally.
	type alias struct {
		baseRequest
		Input              json.RawMessage `json:"input,omitempty"`
		Instructions       string          `json:"instructions,omitempty"`
		PreviousResponseID *string         `json:"previous_response_id,omitempty"`
		MaxOutputTokens    *int64          `json:"max_output_tokens,omitempty"`
		Text               *TextSettings   `json:"text,omitempty"`
		Include            []string        `json:"include,omitempty"`
		TopLogprobs        *int            `json:"top_logprobs,omitempty"`
		Tools              json.RawMessage `json:"tools,omitempty"`
		ToolChoice         ToolChoice      `json:"tool_choice,omitzero"`
		ParallelToolCalls  json.RawMessage `json:"parallel_tool_calls,omitempty"`
	}
	var a alias
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	parallelToolCalls, err := UnmarshalParallelToolCalls(a.ParallelToolCalls)
	if err != nil {
		return err
	}
	req.baseRequest = a.baseRequest
	req.Instructions = a.Instructions
	req.PreviousResponseID = a.PreviousResponseID
	req.MaxOutputTokens = a.MaxOutputTokens
	req.Text = a.Text
	req.Include = a.Include
	req.TopLogprobs = a.TopLogprobs
	req.ToolChoice = a.ToolChoice
	req.ParallelToolCalls = parallelToolCalls
	req.Tools = nil
	req.responseTools = nil
	req.renderTools = nil

	if len(a.Tools) > 0 && string(a.Tools) != nullString {
		tools, responseTools, err := unmarshalResponsesTools(a.Tools)
		if err != nil {
			return err
		}
		req.Tools = tools
		req.responseTools = responseTools
		if req.renderTools, err = responsesRenderTools(a.Tools); err != nil {
			return err
		}
	}

	if len(a.Input) == 0 || string(a.Input) == nullString {
		return errors.New("input is required")
	}

	// string input: wrap as a single user message
	var str string
	if err := json.Unmarshal(a.Input, &str); err == nil {
		if str == "" {
			return errors.New("input must not be empty")
		}
		req.Input = []InputItem{&InputMessage{
			Type:    inputItemMessage,
			Role:    RoleUser,
			Content: []InputContent{{Type: ResponsesInputText, Text: str}},
		}}
		return nil
	}

	// array input: dispatch each element by type
	var raw []json.RawMessage
	if err := json.Unmarshal(a.Input, &raw); err != nil {
		return fmt.Errorf("input must be a string or array: %w", err)
	}
	req.Input = make([]InputItem, 0, len(raw))
	for _, r := range raw {
		item, err := unmarshalInputItem(r)
		if err != nil {
			return err
		}
		req.Input = append(req.Input, item)
	}
	return nil
}

// UnmarshalParallelToolCalls reads parallel_tool_calls as a nullable Pydantic bool.
func UnmarshalParallelToolCalls(data json.RawMessage) (*bool, error) {
	if value, ok := PydanticBool(data); ok {
		return value, nil
	}
	return nil, errors.New("parallel_tool_calls must be a boolean")
}

// PydanticBool reads data as a nullable Pydantic bool, the type vLLM and
// SGLang give their boolean request fields: true and false, the strings
// Pydantic reads as them in any case, and the numbers 1 and 0. The value is nil
// when data is absent or null; ok is false when data is none of these.
func PydanticBool(data json.RawMessage) (value *bool, ok bool) {
	if len(data) == 0 || string(data) == nullString {
		return nil, true
	}

	var b bool
	if err := json.Unmarshal(data, &b); err == nil {
		return &b, true
	}

	var text string
	if err := json.Unmarshal(data, &text); err == nil {
		switch strings.ToLower(text) {
		case "0", "f", "false", "n", "no", "off":
			return &b, true
		case "1", "t", "true", "y", "yes", "on":
			b = true
			return &b, true
		}
	} else {
		var number float64
		if err := json.Unmarshal(data, &number); err == nil && (number == 0 || number == 1) {
			b = number == 1
			return &b, true
		}
	}

	return nil, false
}

// unmarshalInputItem dispatches a single Responses input array element by its type field.
func unmarshalInputItem(data []byte) (InputItem, error) {
	var typeDetector struct {
		Type string `json:"type"`
	}
	if err := json.Unmarshal(data, &typeDetector); err != nil {
		return nil, err
	}
	switch typeDetector.Type {
	case "", inputItemMessage:
		msg := &InputMessage{}
		if err := json.Unmarshal(data, msg); err != nil {
			return nil, err
		}
		return msg, nil
	case inputItemFunctionCall:
		fc := &InputFunctionCall{}
		if err := json.Unmarshal(data, fc); err != nil {
			return nil, err
		}
		return fc, nil
	case inputItemFunctionCallOutput:
		out := &InputFunctionCallOutput{}
		if err := json.Unmarshal(data, out); err != nil {
			return nil, err
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported input item type %q", typeDetector.Type)
	}
}

// unmarshalResponsesTools accepts flat or legacy nested functions and prepares both tool representations.
func unmarshalResponsesTools(data []byte) ([]Tool, []responses.FunctionToolParam, error) {
	var raw []json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, nil, fmt.Errorf("tools must be an array: %w", err)
	}
	type functionTool struct {
		function
		Strict json.RawMessage `json:"strict"`
	}
	tools := make([]Tool, 0, len(raw))
	responseTools := make([]responses.FunctionToolParam, 0, len(raw))
	for _, r := range raw {
		var nested struct {
			Type     string       `json:"type"`
			Function functionTool `json:"function"`
		}
		if err := json.Unmarshal(r, &nested); err != nil || nested.Function.Name == "" {
			var flat struct {
				Type string `json:"type"`
				functionTool
			}
			if err := json.Unmarshal(r, &flat); err != nil {
				return nil, nil, fmt.Errorf("invalid tool entry: %w", err)
			}
			nested.Type = flat.Type
			nested.Function = flat.functionTool
		}
		if nested.Type != "" && nested.Type != toolChoiceTypeFunction {
			return nil, nil, fmt.Errorf("unsupported tool type %q", nested.Type)
		}
		if nested.Function.Name == "" {
			return nil, nil, errors.New("tool name is required")
		}
		f := nested.Function.function
		tools = append(tools, Tool{Type: toolChoiceTypeFunction, Function: f})
		responseTool := newResponsesFunctionTool(f)
		if strict := string(nested.Function.Strict); strict == "true" || strict == "false" {
			responseTool.Strict = param.NewOpt(strict == "true")
		}
		responseTools = append(responseTools, responseTool)
	}
	return tools, responseTools, nil
}

// responsesRenderTools converts Responses function tools to the Chat Completions
// shape that vLLM renders the chat template with. parameters stays raw so that its
// keys keep their order in the rendered prompt.
func responsesRenderTools(data []byte) (json.RawMessage, error) {
	var raw []json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, err
	}
	type chatFunction struct {
		Name        string          `json:"name"`
		Description *string         `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
		Strict      json.RawMessage `json:"strict,omitempty"`
	}
	type chatTool struct {
		Type     string       `json:"type"`
		Function chatFunction `json:"function"`
	}
	tools := make([]chatTool, 0, len(raw))
	for _, r := range raw {
		var nested struct {
			Function *chatFunction `json:"function"`
		}
		var f chatFunction
		if err := json.Unmarshal(r, &nested); err == nil && nested.Function != nil && nested.Function.Name != "" {
			f = *nested.Function
		} else if err := json.Unmarshal(r, &f); err != nil {
			return nil, err
		}
		if string(f.Parameters) == nullString {
			f.Parameters = nil
		}
		if string(f.Strict) == nullString {
			f.Strict = nil
		}
		tools = append(tools, chatTool{Type: toolChoiceTypeFunction, Function: f})
	}
	return json.Marshal(tools)
}

// RenderTools returns the request's tools in the Chat Completions shape, or nil
// when it has none.
func (req *ResponsesRequest) RenderTools() json.RawMessage {
	return req.renderTools
}

func newResponsesFunctionTool(f function) responses.FunctionToolParam {
	tool := responses.FunctionToolParam{Name: f.Name, Parameters: f.Parameters}
	if f.Description != "" {
		tool.Description = param.NewOpt(f.Description)
	}
	return tool
}

func (req *ResponsesRequest) echoedTools() []responses.FunctionToolParam {
	if req.responseTools != nil {
		return req.responseTools
	}
	tools := make([]responses.FunctionToolParam, len(req.Tools))
	for i, tool := range req.Tools {
		tools[i] = newResponsesFunctionTool(tool.Function)
	}
	return tools
}

func (req *ResponsesRequest) GetTools() []Tool {
	return req.Tools
}

func (req *ResponsesRequest) GetToolChoice() ToolChoice {
	return req.ToolChoice
}

func (req *ResponsesRequest) GetMaxCompletionTokens() *int64 {
	return req.ExtractMaxTokens()
}

func (req *ResponsesRequest) GetLogprobs() *int {
	// include logprobs only if "message.output_text.logprobs" presents in the Include list
	if slices.Contains(req.Include, ResponsesIncludeLogprobs) {
		if req.TopLogprobs != nil {
			return req.TopLogprobs
		}
		zero := 0
		return &zero
	}
	return nil
}

func (req *ResponsesRequest) ExtractMaxTokens() *int64 {
	return req.MaxOutputTokens
}

// GenerateRequest defines structure of generate request
type GenerateRequest struct {
	baseRequest
	TokenIDs       []uint32              `json:"token_ids"`
	SamplingParams *SamplingParams       `json:"sampling_params"`
	Features       *EncodeMMFeatures     `json:"features"`
	ContentParts   []GenerateContentPart `json:"content_parts"`
	StreamOptions  *StreamOptions        `json:"stream_options,omitempty"`
	ReturnTokenIDs bool                  `json:"return_token_ids,omitempty"`
}

type GenerateContentPart struct {
	Type string `json:"type"`
	URL  string `json:"url"`
	UUID string `json:"uuid"`
}

func (g *GenerateRequest) IncludeUsage() bool {
	return !g.Stream || (g.StreamOptions != nil && g.StreamOptions.IncludeUsage)
}

type SamplingParams struct {
	MaxTokens *int64             `json:"max_tokens"`
	MinTokens *int64             `json:"min_tokens"`
	IgnoreEOS bool               `json:"ignore_eos"`
	ExtraArgs *SamplingExtraArgs `json:"extra_args"`
}

// SamplingExtraArgs holds extra fields nested inside sampling_params.extra_args.
// Real vLLM has a bug where kv_transfer_params is sometimes passed here instead of
// at the root of the request, so we accept it in either location.
type SamplingExtraArgs struct {
	KVTransferParams *KVTransferParams `json:"kv_transfer_params"`
}

type EncodeMMFeatures struct {
	MMHashes       map[string][]string            `json:"mm_hashes"`
	MMPlaceholders map[string][]RenderPlaceholder `json:"mm_placeholders"`
}

var _ Request = (*GenerateRequest)(nil)

func (g *GenerateRequest) GetTools() []Tool {
	return nil
}

func (g *GenerateRequest) GetToolChoice() ToolChoice {
	return ToolChoice{}
}

func (g *GenerateRequest) GetMaxCompletionTokens() *int64 {
	return g.SamplingParams.MaxTokens
}

func (g *GenerateRequest) ExtractMaxTokens() *int64 {
	return g.SamplingParams.MaxTokens
}

func (g *GenerateRequest) GetMinTokens() *int64 {
	if g.SamplingParams == nil {
		return nil
	}
	return g.SamplingParams.MinTokens
}

func (g *GenerateRequest) GetLogprobs() *int {
	return nil
}

func (g *GenerateRequest) GetReturnTokenIDs() bool {
	return g.ReturnTokenIDs
}

// Anthropic Messages API

// AnthropicImageSource is the source payload for an "image" content block.
type AnthropicImageSource struct {
	Type      string `json:"type"`                 // "base64" or "url"
	MediaType string `json:"media_type,omitempty"` // e.g. "image/jpeg", present for base64 sources
	Data      string `json:"data,omitempty"`       // base64-encoded bytes, present for base64 sources
	URL       string `json:"url,omitempty"`        // present for url sources
}

// imageBlock returns the chat completions form of the image; base64 sources become data URLs.
func (s *AnthropicImageSource) imageBlock() ChatComplContentBlock {
	url := s.URL
	if s.Type == "base64" {
		url = "data:" + s.MediaType + ";base64," + s.Data
	}
	return ChatComplContentBlock{Type: "image_url", ImageURL: &ChatComplURLBlock{Url: url}}
}

// AnthropicToolResultContent is the content field inside a "tool_result" block.
// It can be a plain string or an array of text and image blocks.
type AnthropicToolResultContent struct {
	Raw    string
	Blocks []AnthropicContentBlock
}

func (c *AnthropicToolResultContent) UnmarshalJSON(data []byte) error {
	var str string
	if err := json.Unmarshal(data, &str); err == nil {
		c.Raw = str
		return nil
	}
	var blocks []AnthropicContentBlock
	if err := json.Unmarshal(data, &blocks); err == nil {
		c.Blocks = blocks
		return nil
	}
	return errors.New("tool_result content format not supported")
}

// PlainText returns the concatenated plain text from the tool result.
func (c *AnthropicToolResultContent) PlainText() string {
	if c.Raw != "" {
		return c.Raw
	}
	var parts []string
	for _, b := range c.Blocks {
		if b.Type == ContentTypeText {
			parts = append(parts, b.Text)
		}
	}
	return strings.Join(parts, "\n")
}

// AnthropicContentBlock is a single content block in an Anthropic message.
// Fields are populated according to Type:
//   - "text":        Text
//   - "image":       Source
//   - "tool_use":    ID, Name, Input
//   - "tool_result": ToolUseID, Content
type AnthropicContentBlock struct {
	Type string `json:"type"`
	// text block
	Text string `json:"text,omitempty"`
	// image block
	Source *AnthropicImageSource `json:"source,omitempty"`
	// tool_use block
	ID    string         `json:"id,omitempty"`
	Name  string         `json:"name,omitempty"`
	Input map[string]any `json:"input,omitempty"`
	// tool_result block
	ToolUseID string                      `json:"tool_use_id,omitempty"`
	Content   *AnthropicToolResultContent `json:"content,omitempty"`
}

// AnthropicMessageContent holds the content of an Anthropic message.
// It can be a plain string or an array of content blocks.
type AnthropicMessageContent struct {
	Raw    string
	Blocks []AnthropicContentBlock
}

func (c *AnthropicMessageContent) UnmarshalJSON(data []byte) error {
	var str string
	if err := json.Unmarshal(data, &str); err == nil {
		c.Raw = str
		return nil
	}
	var blocks []AnthropicContentBlock
	if err := json.Unmarshal(data, &blocks); err == nil {
		c.Blocks = blocks
		return nil
	}
	return errors.New("content format not supported")
}

func (c AnthropicMessageContent) MarshalJSON() ([]byte, error) {
	if c.Raw != "" {
		return json.Marshal(c.Raw)
	}
	if c.Blocks != nil {
		return json.Marshal(c.Blocks)
	}
	return json.Marshal("")
}

// PlainText returns the concatenated text from all text blocks.
func (c *AnthropicMessageContent) PlainText() string {
	if c.Raw != "" {
		return c.Raw
	}
	var parts []string
	for _, block := range c.Blocks {
		if block.Type == ContentTypeText {
			parts = append(parts, block.Text)
		}
	}
	return strings.Join(parts, "\n")
}

// AnthropicMessage is a single message in the Anthropic Messages API.
type AnthropicMessage struct {
	// Role is "user", "assistant" or "system"
	Role    string                  `json:"role"`
	Content AnthropicMessageContent `json:"content"`
}

// PlainText returns the plain text representation of the message.
func (m *AnthropicMessage) PlainText(includeRole bool) string {
	var builder strings.Builder
	if includeRole {
		builder.WriteString(m.Role)
		builder.WriteString(": ")
	}
	builder.WriteString(m.Content.PlainText())
	return builder.String()
}

// AnthropicTool defines a tool in the Anthropic Messages API format.
type AnthropicTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"input_schema"`
}

// AnthropicToolChoice controls which tool the model calls.
// Type is "auto" (default), "any" (force a tool call), or "tool" (specific tool via Name).
type AnthropicToolChoice struct {
	Type string `json:"type"`
	Name string `json:"name,omitempty"` // only for type "tool"
	// DisableParallelToolUse limits the response to one tool call
	DisableParallelToolUse bool `json:"-"`
}

// UnmarshalJSON reads disable_parallel_tool_use as a nullable Pydantic bool.
func (t *AnthropicToolChoice) UnmarshalJSON(data []byte) error {
	type alias AnthropicToolChoice
	raw := struct {
		alias
		DisableParallelToolUse json.RawMessage `json:"disable_parallel_tool_use"`
	}{}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	disable, ok := PydanticBool(raw.DisableParallelToolUse)
	if !ok {
		return errors.New("tool_choice.disable_parallel_tool_use must be a boolean")
	}
	*t = AnthropicToolChoice(raw.alias)
	t.DisableParallelToolUse = disable != nil && *disable
	return nil
}

// MessagesRequest defines the structure of an Anthropic /v1/messages request.
type MessagesRequest struct {
	baseRequest
	// Messages is the list of input messages (required)
	Messages []AnthropicMessage `json:"messages"`
	// System is the optional system prompt: a string or an array of text blocks
	System AnthropicMessageContent `json:"system,omitempty"`
	// MaxTokens is the maximum number of output tokens (required by the API)
	MaxTokens *int64 `json:"max_tokens"`
	// Tools is the list of tools available to the model
	Tools []AnthropicTool `json:"tools,omitempty"`
	// ToolChoice controls which tool (if any) is called
	ToolChoice *AnthropicToolChoice `json:"tool_choice,omitempty"`
}

var _ Request = (*MessagesRequest)(nil)

func (m *MessagesRequest) GetTools() []Tool {
	return nil
}

func (m *MessagesRequest) GetToolChoice() ToolChoice {
	return ToolChoice{}
}

func (m *MessagesRequest) GetMaxCompletionTokens() *int64 {
	return m.MaxTokens
}

func (m *MessagesRequest) ExtractMaxTokens() *int64 {
	return m.MaxTokens
}

func (m *MessagesRequest) GetLogprobs() *int {
	return nil
}

// anthropicBillingHeaderPrefix starts the system text block in which Claude Code
// sends a per-request hash. vLLM drops that block so the hash does not defeat
// prefix caching.
const anthropicBillingHeaderPrefix = "x-anthropic-billing-header"

func (m *MessagesRequest) systemText() string {
	if m.System.Raw != "" {
		return m.System.Raw
	}
	return systemBlocksText(m.System.Blocks)
}

func inlineSystemText(c AnthropicMessageContent) string {
	if c.Raw != "" {
		if strings.HasPrefix(c.Raw, anthropicBillingHeaderPrefix) {
			return ""
		}
		return c.Raw
	}
	return systemBlocksText(c.Blocks)
}

func systemBlocksText(blocks []AnthropicContentBlock) string {
	var b strings.Builder
	for _, block := range blocks {
		if block.Type == ContentTypeText && !strings.HasPrefix(block.Text, anthropicBillingHeaderPrefix) {
			b.WriteString(block.Text)
		}
	}
	return b.String()
}

// toolResultMessages converts a "tool_result" block. A tool message carries text only,
// so the images follow it in a user message, as in vLLM.
func toolResultMessages(block AnthropicContentBlock) []Message {
	msg := Message{Role: "tool", ToolCallID: block.ToolUseID}
	if block.Content == nil {
		return []Message{msg}
	}
	msg.Content = ChatComplContent{Raw: block.Content.PlainText()}

	var images []ChatComplContentBlock
	for _, b := range block.Content.Blocks {
		if b.Type != "image" || b.Source == nil {
			continue
		}
		if image := b.Source.imageBlock(); image.ImageURL.Url != "" {
			images = append(images, image)
		}
	}
	if len(images) == 0 {
		return []Message{msg}
	}
	return []Message{msg, {Role: RoleUser, Content: ChatComplContent{Structured: images}}}
}

// ToChatCompletionsRequest converts this Anthropic Messages request to an
// equivalent ChatCompletionsRequest for processing by the existing pipeline.
//
// Mapping rules:
//   - system prompt -> leading Message{Role: "system"}; text blocks are joined
//     without a separator and billing header blocks are dropped, as vLLM does
//   - "system" message -> Message{Role: "system"} with its text joined the same
//     way; a billing header is dropped in string form too
//   - "text" block  -> ChatComplContentBlock{Type: "text"}
//   - "image" block -> ChatComplContentBlock{Type: "image_url"} (base64 sources become data URLs)
//   - "tool_use" block (assistant) -> Message.ToolCalls entry
//   - "tool_result" block (user) -> separate Message{Role: "tool", ToolCallID: ...}, followed by
//     a user message with its images; both precede the message's other blocks, as in vLLM
//   - AnthropicTool -> Tool with function.parameters = input_schema
func (m *MessagesRequest) ToChatCompletionsRequest() *ChatCompletionsRequest {
	msgs := make([]Message, 0, len(m.Messages)+1)
	if system := m.systemText(); system != "" {
		msgs = append(msgs, Message{
			Role:    "system",
			Content: ChatComplContent{Raw: system},
		})
	}

	for _, am := range m.Messages {
		if am.Role == "system" {
			if text := inlineSystemText(am.Content); text != "" {
				msgs = append(msgs, Message{
					Role:    "system",
					Content: ChatComplContent{Raw: text},
				})
			}
			continue
		}

		// String-form content: emit directly.
		if am.Content.Raw != "" {
			msgs = append(msgs, Message{
				Role:    am.Role,
				Content: ChatComplContent{Raw: am.Content.Raw},
			})
			continue
		}

		var contentBlocks []ChatComplContentBlock
		var toolCalls []ToolCall
		var toolResults []Message

		for _, b := range am.Content.Blocks {
			switch b.Type {
			case ContentTypeText:
				contentBlocks = append(contentBlocks, ChatComplContentBlock{
					Type: ContentTypeText,
					Text: b.Text,
				})
			case "image":
				if b.Source != nil {
					contentBlocks = append(contentBlocks, b.Source.imageBlock())
				}
			case ContentTypeToolUse:
				var args []byte
				if b.Input != nil {
					args, _ = json.Marshal(b.Input)
				}
				if len(args) == 0 {
					args = []byte("{}")
				}
				name := b.Name
				toolCalls = append(toolCalls, ToolCall{
					ID:   b.ID,
					Type: "function",
					Function: FunctionCall{
						Name:      &name,
						Arguments: string(args),
					},
				})
			case "tool_result":
				toolResults = append(toolResults, toolResultMessages(b)...)
			default:
				// unknown block types (e.g. "document", "thinking") are skipped to
				// allow forward compatibility with new Anthropic block types
			}
		}

		if am.Role == RoleUser {
			msgs = append(msgs, toolResults...)
			toolResults = nil
		}

		// Emit the message itself when it carries content or tool calls.
		if len(contentBlocks) > 0 || len(toolCalls) > 0 {
			msg := Message{Role: am.Role, ToolCalls: toolCalls}
			if len(contentBlocks) > 0 {
				msg.Content = ChatComplContent{Structured: contentBlocks}
			}
			msgs = append(msgs, msg)
		}
		msgs = append(msgs, toolResults...)
	}

	// Convert Anthropic tools to OpenAI format (input_schema -> parameters).
	var tools []Tool
	if len(m.Tools) > 0 {
		tools = make([]Tool, 0, len(m.Tools))
	}
	for _, at := range m.Tools {
		tools = append(tools, Tool{
			Type: "function",
			Function: function{
				Name:        at.Name,
				Description: at.Description,
				Parameters:  at.InputSchema,
			},
		})
	}

	var toolChoice ToolChoice
	var parallelToolCalls *bool
	if m.ToolChoice != nil {
		parallelToolCalls = new(!m.ToolChoice.DisableParallelToolUse)
		switch m.ToolChoice.Type {
		case "any":
			toolChoice = NewToolChoiceRequired()
		case "none":
			toolChoice = NewToolChoiceNone()
		case "tool":
			if m.ToolChoice.Name != "" {
				toolChoice = NewToolChoiceFunction(m.ToolChoice.Name)
			}
		}
	}

	return &ChatCompletionsRequest{
		baseCompletionsRequest: baseCompletionsRequest{
			baseRequest: m.baseRequest,
		},
		Messages:            msgs,
		MaxCompletionTokens: m.MaxTokens,
		Tools:               tools,
		ToolChoice:          toolChoice,
		ParallelToolCalls:   parallelToolCalls,
	}
}

// ResponseMaxLen returns the maximum response length for req: max_tokens (or
// max_completion_tokens), capped by the room left in the context window
// (maxModelLen minus the prompt tokens), or that room when the request sets no maximum.
// The boolean reports whether the request set a maximum.
func ResponseMaxLen(req Request, maxModelLen int) (int, bool) {
	remaining := maxModelLen - req.TokenizedPrompt().Length()
	maxTokens := req.GetMaxCompletionTokens()

	if maxTokens != nil {
		if int(*maxTokens) < remaining {
			return int(*maxTokens), true
		}
		return remaining, true
	}

	return remaining, false
}
