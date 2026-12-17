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

package endpoint

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	"github.com/valyala/fasthttp"
)

type requestBuilder interface {
	Unmarshal(data []byte) error
	Validate(toolsValidator *ToolsValidator) *api.Error
	BuildRequestContext(runtime Runtime, channel common.Channel[*ResponseInfo], choiceIdx int, doneFn func()) RequestContext
	AsString() string
	createResponseContext(reqCtx RequestContext, displayModel string, responseTokens *api.Tokenized,
		finishReason *string, usageData *api.Usage, sendUsageData bool, logprobs *int,
		toolCalls []api.ToolCall, mmEncoderOnlyMode bool, runtime Runtime) ResponseContext
	// Split returns one or more processing-form Requests, each carrying a single
	// prompt with a unique RequestID. For request types whose wire form is always
	// a single prompt (chat, generation, responses, post-split text completions),
	// the implementation is trivial: return the receiver wrapped in a one-element
	// slice. Only TextCompletionsParsedRequest does real work here.
	Split() []Request
}

// RenderableRequest is implemented by the request types reachable from the
// /v1/{chat/,}completions/render, /v1/responses/render, /v1/messages/render,
// and /v1/messages/count_tokens endpoints (ChatCompletionsRenderRequest,
// TextCompletionsParsedRequest, ResponsesRenderRequest, and MessagesRequest).
// It lets the HTTP layer parse + render
// without going through the worker pipeline.
type RenderableRequest interface {
	Request
	// ValidateBody checks that the unmarshalled body matches the endpoint's
	// expected shape.
	ValidateBody() *api.Error
	// Render tokenizes the request and returns the tokens (one slice per
	// prompt; chat completions always returns a single slice) and any
	// mm_features produced by the tokenizer. mmPayload is passed to
	// Tokenizer.RenderMessages.
	Render(t tokenizer.Tokenizer, mmPayload string) ([][]uint32, *api.RenderMMFeatures, error)
}

// RenderedValidator is a RenderableRequest with checks that need the rendered
// tokens.
type RenderedValidator interface {
	ValidateRendered(tokens [][]uint32, maxModelLen int) *api.Error
}

type Request interface {
	requestBuilder
	api.Request
}

// RequestContext is a request as it moves through worker processing.
type RequestContext interface {
	Request() Request
	StartProcessingTime() time.Time
	tokenize() *api.Error
	kvCacheOnRequestStart(minHitRate float64) (stats metrics.PrefixCacheQueried, started bool, serverError *api.Error)
	KVCacheOnTokenGenerated(outputTokens []uint32)
	KVCacheOnRequestEnd()
	createToolCalls() ([]api.ToolCall, int, string, error)
	createStructuredOutput() (*api.Tokenized, string, error)
	HandleRequest() (ResponseContext, *api.Error)
	// Started reports whether HandleRequest got past the checks that reject a
	// request before it runs, and so recorded it as started.
	Started() bool
	// MarkQueued records that the request went through the waiting queue.
	MarkQueued()
	// Queued reports whether the request went through the waiting queue, and
	// so holds a LoRA waiting reference to release when it runs or is dropped.
	Queued() bool
	// SetQueueTime records the seconds the request spent in the waiting queue.
	SetQueueTime(seconds float64)
	// QueueTime returns the seconds the request spent in the waiting queue, 0
	// for a request a free worker took right away.
	QueueTime() float64
	ResponseChannel() common.Channel[*ResponseInfo]
	tokenizedPromptForEcho() (*api.Tokenized, error)
	encode() ([]uint32, []string, *api.RenderMMFeatures, error)
	ChoiceIndex() int
	SignalDone()
}

type baseRequestContext struct {
	RequestContext
	runtime         Runtime
	logger          logr.Logger
	startProcessing time.Time
	respChannel     common.Channel[*ResponseInfo]
	idx             int
	doneFn          func()
	started         bool
	queued          bool
	queueTime       float64
	// kvCacheKey tells this context apart in the KV cache from others with the
	// same request ID, which clients choose and may repeat.
	kvCacheKey string
}

func newBaseRequestContext(runtime Runtime, channel common.Channel[*ResponseInfo], choiceIdx int, doneFn func()) baseRequestContext {
	return baseRequestContext{
		runtime:         runtime,
		logger:          runtime.Logger(),
		startProcessing: time.Now(),
		respChannel:     channel,
		idx:             choiceIdx,
		doneFn:          doneFn,
		kvCacheKey:      uuid.NewString(),
	}
}

func (b *baseRequestContext) ResponseChannel() common.Channel[*ResponseInfo] {
	return b.respChannel
}

func (b *baseRequestContext) ChoiceIndex() int {
	return b.idx
}

func (b *baseRequestContext) SignalDone() {
	if b.doneFn != nil {
		b.doneFn()
	}
}

func (b *baseRequestContext) StartProcessingTime() time.Time {
	return b.startProcessing
}

func (b *baseRequestContext) Started() bool {
	return b.started
}

func (b *baseRequestContext) MarkQueued() {
	b.queued = true
}

func (b *baseRequestContext) Queued() bool {
	return b.queued
}

func (b *baseRequestContext) SetQueueTime(seconds float64) {
	b.queueTime = seconds
}

func (b *baseRequestContext) QueueTime() float64 {
	return b.queueTime
}

// start records the request as started, once it passed the checks that reject
// it before it runs.
func (b *baseRequestContext) start() {
	b.runtime.RequestStarted(b.Request(), b.queued)
	b.started = true
}

// RenderBadRequest returns the render service's error for a request it rejected
// with 400, since vLLM gives the client that same answer. Any other render failure
// points at the render setup, so the caller reports it as a server error.
func RenderBadRequest(err error) *api.Error {
	var statusErr *tokenizer.RenderStatusError
	if !errors.As(err, &statusErr) || statusErr.StatusCode != fasthttp.StatusBadRequest {
		return nil
	}
	var resp api.ErrorResponse
	if json.Unmarshal(statusErr.Body, &resp) != nil {
		return nil
	}
	apiErr := api.NewError(resp.Error.Message, fasthttp.StatusBadRequest, resp.Error.Param)
	return &apiErr
}

func (b *baseRequestContext) tokenize() *api.Error {
	req := b.Request()
	maxModelLen := b.runtime.Config().MaxModelLen

	// vLLM checks the truncation size before it tokenizes the prompt
	truncateTo := req.GetTruncatePromptTokens()
	if truncateTo != nil && *truncateTo > int64(maxModelLen) {
		param := "truncate_prompt_tokens"
		serverErr := api.NewError(fmt.Sprintf("truncate_prompt_tokens=%d cannot be greater than max_model_len = %d. "+
			"Please request a smaller truncation size. (parameter=truncate_prompt_tokens, value=%d)",
			*truncateTo, maxModelLen, *truncateTo), fasthttp.StatusBadRequest, &param)
		return &serverErr
	}

	if tokens := req.TokenizedPrompt(); tokens == nil {
		// the prompt is still not tokenized - tokenize now
		tokens, textTokens, mmFeatures, err := b.encode()
		if err != nil {
			if badRequest := RenderBadRequest(err); badRequest != nil {
				return badRequest
			}
			b.logger.Error(err, "failed to tokenize")
			serverErr := api.NewError("Failed to tokenize, "+err.Error(), fasthttp.StatusInternalServerError, nil)
			return &serverErr
		}

		req.SetTokenizedPrompt(&api.Tokenized{
			Tokens:  tokens,
			Strings: textTokens,
		})

		req.SetMMFeatures(mmFeatures)
	}

	if truncateTo != nil {
		if err := truncatePrompt(req, int(*truncateTo), maxModelLen); err != nil {
			return err
		}
	}

	if b.runtime.Config().Mode == common.ModeEcho {
		// in echo mode need to calculate which part of input will be sent back,
		// e.g. in /chat/completions we send back only the last message's content
		echoTokenized, err := b.tokenizedPromptForEcho()
		if err != nil {
			b.logger.Error(err, "failed to tokenize prompt part for echo mode")
			serverErr := api.NewError("Failed to tokenize prompt part for echo mode, "+err.Error(), fasthttp.StatusInternalServerError, nil)
			return &serverErr
		}

		req.SetTokenizedPromptForEcho(echoTokenized)
	}

	return nil
}

// truncatePrompt applies truncate_prompt_tokens to the tokenized prompt as vLLM
// does: -1 keeps max_model_len - 1 tokens, and the last tokens are kept unless
// truncation_side is "right". A multimodal item must be kept whole, and its
// placeholder moves with the cut.
func truncatePrompt(req api.Request, truncateTo int, maxModelLen int) *api.Error {
	keep := truncateTo
	if keep < 0 {
		keep = maxModelLen - 1
	}
	prompt := req.TokenizedPrompt()
	length := prompt.Length()
	if keep >= length {
		return nil
	}
	if keep == 0 {
		serverErr := api.NewError("The decoder prompt cannot be empty", fasthttp.StatusBadRequest, nil)
		return &serverErr
	}
	start := 0
	if req.GetTruncationSide() != "right" {
		start = length - keep
	}
	end := start + keep

	if features := req.MMFeatures(); features != nil && len(features.MMPlaceholders) > 0 {
		placeholders := make(map[string][]api.RenderPlaceholder, len(features.MMPlaceholders))
		for _, modality := range slices.Sorted(maps.Keys(features.MMPlaceholders)) {
			for _, p := range features.MMPlaceholders[modality] {
				if p.Offset < start || p.Offset+p.Length > end {
					param := "truncate_prompt_tokens"
					serverErr := api.NewError(fmt.Sprintf("truncate_prompt_tokens=%d would split or drop a(n) %s item, "+
						"which spans tokens %d to %d of the %d-token prompt. Multimodal placeholders expand after "+
						"truncation is applied, so the limit must leave every multimodal item intact. Please raise "+
						"truncate_prompt_tokens or shorten the multimodal input. (parameter=truncate_prompt_tokens, value=%d)",
						truncateTo, modality, p.Offset, p.Offset+p.Length, length, truncateTo),
						fasthttp.StatusBadRequest, &param)
					return &serverErr
				}
				placeholders[modality] = append(placeholders[modality],
					api.RenderPlaceholder{Offset: p.Offset - start, Length: p.Length})
			}
		}
		shifted := *features
		shifted.MMPlaceholders = placeholders
		req.SetMMFeatures(&shifted)
	}

	truncated := &api.Tokenized{}
	if len(prompt.Tokens) > 0 {
		truncated.Tokens = prompt.Tokens[start:end]
	}
	if len(prompt.Strings) > 0 {
		truncated.Strings = prompt.Strings[start:end]
	}
	req.SetTokenizedPrompt(truncated)
	return nil
}

// validate context window and other token-count-dependent request constraints,
// which can only be checked once the prompt is tokenized
func (b *baseRequestContext) validateTokenizedRequest() (string, int) {
	req := b.Request()
	return validatePromptLength(req, getNumberOfPromptTokens(req), b.runtime.Config().MaxModelLen)
}

func validatePromptLength(req api.Request, promptTokens int, maxModelLen int) (string, int) {
	if !common.ValidateContextWindow(promptTokens, maxModelLen) {
		message := fmt.Sprintf("This model's maximum context length is %d tokens. However, you requested %d tokens in the messages. Please reduce the length of the messages",
			maxModelLen, promptTokens)
		return message, fasthttp.StatusBadRequest
	}

	effectiveMaxTokens := maxModelLen - promptTokens
	if maxTokens := req.GetMaxCompletionTokens(); maxTokens != nil && int(*maxTokens) < effectiveMaxTokens {
		effectiveMaxTokens = int(*maxTokens)
	}
	if minTokens := req.GetMinTokens(); minTokens != nil && *minTokens > int64(effectiveMaxTokens) {
		message := fmt.Sprintf("min_tokens must be less than or equal to max_tokens=%d, got %d.",
			effectiveMaxTokens, *minTokens)
		return message, fasthttp.StatusBadRequest
	}

	return "", fasthttp.StatusOK
}

func (reqCtx *baseRequestContext) HandleRequest() (ResponseContext, *api.Error) {
	req := reqCtx.Request()
	dispModel := req.GetDisplayedModel()

	if err := reqCtx.tokenize(); err != nil {
		return nil, err
	}

	if errMsg, errCode := reqCtx.validateTokenizedRequest(); errMsg != "" {
		oaiServerError := api.NewError(errMsg, errCode, nil)
		return nil, &oaiServerError
	}

	reqCtx.start()

	// A request below its cache hit threshold is not added to the KV cache, so it
	// does not raise the hit rate of the other choices of its prompt.
	prefixCacheStats, inKVCache, oaiServerError := reqCtx.kvCacheOnRequestStart(reqCtx.cacheHitThreshold(req))
	if oaiServerError != nil {
		return nil, oaiServerError
	}

	var finishReason string
	// The cache threshold finish reason header forces a cache_threshold finish reason
	if req.CacheThresholdFinishReason() || !inKVCache {
		finishReason = common.CacheThresholdFinishReason

		numOfInputTokens := getNumberOfPromptTokens(req)
		usageData := api.Usage{
			PromptTokens:     numOfInputTokens,
			CompletionTokens: 0,
			TotalTokens:      numOfInputTokens,
		}
		var logprobs *int
		if !req.IsStream() {
			logprobs = req.GetLogprobs()
		}
		sendUsageData := !req.IsStream() || req.IncludeUsage()
		respCtx := req.createResponseContext(reqCtx, dispModel, &api.Tokenized{},
			&finishReason, &usageData, sendUsageData, logprobs, nil, reqCtx.runtime.Config().MMEncoderOnly,
			reqCtx.runtime)
		return respCtx, nil
	}

	var responseTokens *api.Tokenized
	toolCalls, completionTokens, finishReason, err := reqCtx.createToolCalls()
	if limit, _ := api.ResponseMaxLen(req, reqCtx.runtime.Config().MaxModelLen); completionTokens > limit {
		toolCalls = truncateToolCalls(toolCalls, limit)
		completionTokens, finishReason = limit, common.LengthFinishReason
	}
	if toolCalls == nil && err == nil {
		// Either no tool calls were defined, or we randomly chose not to create tool calls,
		// so we generate a response text.
		responseTokens, finishReason, err = reqCtx.createStructuredOutput()
		if responseTokens == nil && err == nil {
			responseTokens, finishReason, err = reqCtx.runtime.GetResponseTokens(req)
		}
		if err == nil {
			completionTokens += responseTokens.Length()
		}
	}
	if err != nil {
		prefix := "failed to create response for " + req.AsString() + " "
		reqCtx.logger.Error(err, prefix)
		oaiServerError := api.NewError(prefix+err.Error(), fasthttp.StatusInternalServerError, nil)
		return nil, &oaiServerError
	}

	numOfInputTokens := getNumberOfPromptTokens(req)
	usageData := api.Usage{
		PromptTokens:     numOfInputTokens,
		CompletionTokens: completionTokens,
		TotalTokens:      numOfInputTokens + completionTokens,
		PromptTokensDetails: &api.PromptTokensDetails{
			CachedTokens: prefixCacheStats.CachedPromptTokens,
		},
	}

	// Extract logprob data from request (unified approach)
	var logprobs *int
	if toolCalls == nil {
		logprobs = req.GetLogprobs()
	}

	sendUsageData := true
	if req.IsStream() {
		sendUsageData = req.IncludeUsage()
	} else if req.IsDoRemoteDecode() {
		// in case this is prefill pod processing, return special finish reason
		finishReason = common.RemoteDecodeFinishReason
	}

	respCtx := req.createResponseContext(reqCtx, dispModel, responseTokens, &finishReason,
		&usageData, sendUsageData, logprobs, toolCalls, reqCtx.runtime.Config().MMEncoderOnly, reqCtx.runtime)

	return respCtx, nil
}

// cacheHitThreshold returns the minimum fraction of req's prompt that must be in
// the KV cache: the request's cache_hit_threshold, or the global one when the
// request has none. 0 means no threshold.
func (reqCtx *baseRequestContext) cacheHitThreshold(req api.Request) float64 {
	if reqThreshold := req.GetCacheHitThreshold(); reqThreshold != nil && *reqThreshold >= 0 && *reqThreshold <= 1 {
		return *reqThreshold
	}
	return reqCtx.runtime.Config().GlobalCacheHitThreshold
}

// kvCacheRequest keys a sub-request in the KV cache by its choice: the n
// choices of one request share its request ID but hold their blocks separately.
type kvCacheRequest struct {
	api.Request
	id string
}

func (r kvCacheRequest) GetRequestID() string { return r.id }

func (reqCtx *baseRequestContext) kvCacheID() string {
	return fmt.Sprintf("%s-%d-%s", reqCtx.Request().GetRequestID(), reqCtx.idx, reqCtx.kvCacheKey)
}

func (reqCtx *baseRequestContext) kvCacheOnRequestStart(minHitRate float64) (stat metrics.PrefixCacheQueried,
	started bool, oaiServerError *api.Error) {
	return reqCtx.runtime.KVCacheOnRequestStart(kvCacheRequest{Request: reqCtx.Request(), id: reqCtx.kvCacheID()},
		minHitRate)
}

func (reqCtx *baseRequestContext) KVCacheOnTokenGenerated(outputTokens []uint32) {
	reqCtx.runtime.KVCacheOnTokenGenerated(kvCacheRequest{Request: reqCtx.Request(), id: reqCtx.kvCacheID()}, outputTokens)
}

func (reqCtx *baseRequestContext) KVCacheOnRequestEnd() {
	reqCtx.runtime.KVCacheOnRequestEnd(reqCtx.kvCacheID())
}
