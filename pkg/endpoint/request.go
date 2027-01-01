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
	"slices"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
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
	kvLeaseDuration() time.Duration
	kvCacheOnRequestStart(minHitRate float64) (stats metrics.PrefixCacheQueried, started bool, serverError *api.Error)
	KVCacheOnTokenGenerated(outputTokens []uint32)
	KVCacheOnRequestEnd()
	createToolCalls() ([]api.ToolCall, int, string, error)
	createStructuredOutput() (*api.Tokenized, string, error)
	// HandleRequest runs the request. It returns both a response context and an
	// error for a request that fails after its response has started.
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
	// SetTimeToFirstToken records the seconds from StartProcessingTime to the
	// first token.
	SetTimeToFirstToken(seconds float64)
	// TimeToFirstToken returns the seconds from StartProcessingTime to the first
	// token, 0 for a request that has not produced one.
	TimeToFirstToken() float64
	// RemotePrefillTokens tokenizes the prompt and returns the number of tokens
	// whose KV blocks a remote prefill transfers to this instance. It returns
	// false for a request without a remote prefill, and for one known to end
	// without reading the blocks.
	RemotePrefillTokens() (int, bool)
	// SetKVTransferTime records how long the request waits in the queue for its
	// KV blocks before a worker may take it.
	SetKVTransferTime(d time.Duration)
	// KVTransferTime returns the time set by SetKVTransferTime, 0 by default.
	KVTransferTime() time.Duration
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
	ttft            float64
	kvTransferTime  time.Duration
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

func (b *baseRequestContext) kvLeaseDuration() time.Duration {
	return b.runtime.Config().KVLeaseDuration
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

func (b *baseRequestContext) SetTimeToFirstToken(seconds float64) {
	b.ttft = seconds
}

func (b *baseRequestContext) TimeToFirstToken() float64 {
	return b.ttft
}

func (b *baseRequestContext) SetKVTransferTime(d time.Duration) {
	b.kvTransferTime = d
}

func (b *baseRequestContext) KVTransferTime() time.Duration {
	return b.kvTransferTime
}

func (b *baseRequestContext) RemotePrefillTokens() (int, bool) {
	req := b.Request()
	if !req.IsDoRemotePrefill() || req.CacheThresholdFinishReason() {
		return 0, false
	}
	if b.runtime.Config().KVLeaseExpiredPolicy == common.KVLeaseExpiredPolicyFail &&
		req.IsKVLeaseExpired(b.StartProcessingTime()) {
		return 0, false
	}
	// HandleRequest runs the same steps and answers with their error.
	if b.tokenizePrompt() != nil || b.checkPromptLength() != nil {
		return 0, false
	}
	return getNumberOfPromptTokens(req), true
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

// tokenizePrompt tokenizes the prompt unless that is already done.
func (b *baseRequestContext) tokenizePrompt() *api.Error {
	req := b.Request()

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

	return nil
}

func (b *baseRequestContext) tokenize() *api.Error {
	if err := b.tokenizePrompt(); err != nil {
		return err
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

		b.Request().SetTokenizedPromptForEcho(echoTokenized)
	}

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

// forwardedPromptLengthChecker is implemented by requests that answer a
// forwarded prompt that does not fit max-model-len with errors of their own,
// rather than with the check every request gets once it is tokenized.
type forwardedPromptLengthChecker interface {
	checkForwardedPromptLength(maxModelLen int) *api.Error
}

// checkPromptLength returns the error of a request whose tokenized prompt does
// not fit max-model-len or leaves no room for min_tokens.
func (b *baseRequestContext) checkPromptLength() *api.Error {
	if forwarded, ok := b.Request().(forwardedPromptLengthChecker); ok {
		if err := forwarded.checkForwardedPromptLength(b.runtime.Config().MaxModelLen); err != nil {
			return err
		}
	}

	if errMsg, errCode := b.validateTokenizedRequest(); errMsg != "" {
		oaiServerError := api.NewError(errMsg, errCode, nil)
		return &oaiServerError
	}
	return nil
}

func (reqCtx *baseRequestContext) HandleRequest() (ResponseContext, *api.Error) {
	req := reqCtx.Request()
	dispModel := req.GetDisplayedModel()

	if err := reqCtx.tokenize(); err != nil {
		return nil, err
	}

	if err := reqCtx.checkPromptLength(); err != nil {
		return nil, err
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
	// The lease is checked against the arrival time, so time in the waiting queue
	// does not count, KV transfer included: vLLM's decode renews the lease until
	// the transfer completes.
	leaseExpired := req.IsKVLeaseExpired(reqCtx.StartProcessingTime())
	policy := reqCtx.runtime.Config().KVLeaseExpiredPolicy
	if leaseExpired {
		reqCtx.logger.V(logging.DEBUG).Info("KV lease ran out before the decode request arrived",
			"id", req.GetRequestID(), "policy", policy)
	}
	if err == nil && leaseExpired && policy == common.KVLeaseExpiredPolicyCorrupt {
		toolCalls = nil
		if finishReason == common.ToolsFinishReason {
			finishReason = common.StopFinishReason
		}
		responseTokens, err = reqCtx.corruptedTokens(completionTokens)
	}
	if err != nil {
		prefix := "failed to create response for " + req.AsString() + " "
		reqCtx.logger.Error(err, prefix)
		status := fasthttp.StatusInternalServerError
		if errors.Is(err, errUnsatisfiableBounds) {
			status = fasthttp.StatusBadRequest
		}
		oaiError := api.NewError(prefix+err.Error(), status, nil)
		return nil, &oaiError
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
	applyStreamAbort(req, respCtx)

	if leaseExpired && policy == common.KVLeaseExpiredPolicyFail {
		// A decode whose lease ran out fails with an internal server error.
		oaiServerError := api.NewError("Internal server error", fasthttp.StatusInternalServerError, nil)
		return respCtx, &oaiServerError
	}
	return respCtx, nil
}

// corruptedTokens returns n tokens of "!", which stand for the output of a model
// that decodes from KV blocks of other requests.
func (reqCtx *baseRequestContext) corruptedTokens(n int) (*api.Tokenized, error) {
	tokens, strs, err := reqCtx.runtime.GetTokenizer().RenderOutputText("!")
	if err != nil {
		return nil, err
	}
	return &api.Tokenized{Tokens: slices.Repeat(tokens[:1], n), Strings: slices.Repeat(strs[:1], n)}, nil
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
