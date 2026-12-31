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

package communication

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"strconv"
	"strings"
	"time"

	"github.com/buaazp/fasthttprouter"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	"github.com/valyala/fasthttp"
	"github.com/valyala/fasthttp/fasthttpadaptor"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

const (
	PodHeader                        = "x-inference-pod"
	PortHeader                       = "x-inference-port"
	NamespaceHeader                  = "x-inference-namespace"
	RequestIDHeader                  = "X-Request-Id"
	CacheThresholdFinishReasonHeader = "X-Cache-Threshold-Finish-Reason"
	XReturnErrorHeader               = "X-Return-Error"
	XSendImageHeader                 = "X-Send-Image"
	XReasoningPercentageHeader       = "X-Reasoning-Percentage"

	maxHTTPLogBodyBytes = 512 * 1024
)

func (c *Communication) newListener() (net.Listener, error) {
	listener, err := net.Listen("tcp4", fmt.Sprintf(":%d", c.runtime.Config().Port))
	if err != nil {
		return nil, err
	}
	return listener, nil
}

// The routes of the two API families that frame an error their own way, rather
// than the way the engine frames one generally.
const (
	messagesRoute  = "/v1/messages"
	responsesRoute = "/v1/responses"

	messagesRenderRoute = messagesRoute + "/render"
)

// nativeRouteKey is the user value that marks a request on a route of the
// engine's own API, whose path only the engine knows.
type nativeRouteKey struct{}

// chatCompletionsRoute is the only route whose responses carry a reasoning
// prefix, so it is also the only one that reads X-Reasoning-Percentage.
const chatCompletionsRoute = "/v1/chat/completions"

// startHTTPServer builds and starts the HTTP server, returning the server instance and an error channel.
// It does not handle shutdown — callers are responsible for calling server.Shutdown().
// transport adds the active engine's own routes on top of the common ones registered here.
func (c *Communication) startHTTPServer(ctx context.Context, listener net.Listener, transport Transport) (*fasthttp.Server, <-chan error, error) {
	// Held for the lifetime of the server: error bodies are framed by the engine.
	c.transport = transport

	var handler fasthttp.RequestHandler
	if c.ranks != nil {
		handler = c.rankDispatcher(transport)
	} else {
		handler = c.routes(transport)
	}
	if c.runtime.Config().LogHTTP {
		handler = c.logHTTPMiddleware(handler)
	}
	return c.serveHTTP(ctx, listener, handler)
}

// routes returns the handler of c's own routes, with transport's added.
func (c *Communication) routes(transport Transport) fasthttp.RequestHandler {
	c.transport = transport

	r := fasthttprouter.New()

	// support completion APIs
	r.POST(chatCompletionsRoute, c.HandleChatCompletions)
	r.POST("/v1/completions", c.HandleTextCompletions)
	r.POST(responsesRoute, c.HandleResponses)
	r.POST(messagesRoute, c.HandleMessages)
	r.POST(messagesRoute+"/count_tokens", c.HandleMessagesCountTokens)
	if !c.runtime.Config().MMEncoderOnly {
		r.POST("/v1/embeddings", c.HandleEmbeddings)
	}
	// multimodal output APIs (vllm-omni compatible)
	r.POST("/v1/audio/speech", c.HandleAudioSpeech)
	r.POST("/v1/images/generations", c.HandleImagesGenerations)
	// supports /models API
	r.GET("/v1/models", c.HandleModels)
	// supports /metrics prometheus API
	if promRegistry := c.processor.MetricsRegistry(); promRegistry != nil {
		r.GET("/metrics", fasthttpadaptor.NewFastHTTPHandler(promhttp.HandlerFor(promRegistry, promhttp.HandlerOpts{})))
	}
	// supports standard Kubernetes health and readiness checks
	r.GET("/health", c.HandleHealth)
	r.GET("/health/ready", c.HandleHealthReady)
	r.POST("/tokenize", c.HandleTokenize)
	r.GET("/admin/config", c.HandleGetAdminConfig)
	r.POST("/admin/config", c.HandlePostAdminConfig)

	transport.BindHTTP(r, c)
	return r.Handler
}

func (c *Communication) serveHTTP(ctx context.Context, listener net.Listener,
	handler fasthttp.RequestHandler) (*fasthttp.Server, <-chan error, error) {
	server := &fasthttp.Server{
		ErrorHandler:       c.HandleError,
		Handler:            handler,
		Logger:             c,
		MaxRequestBodySize: c.runtime.Config().MaxRequestBodySizeMB * 1024 * 1024,
	}

	if err := c.configureSSL(ctx, server); err != nil {
		return nil, nil, err
	}

	errCh := make(chan error, 1)
	go func() {
		if c.runtime.Config().SSL.Enabled() {
			c.logger.V(logging.INFO).Info("Server starting", "protocol", "HTTPS", "port", c.runtime.Config().Port)
			errCh <- server.ServeTLS(listener, "", "")
		} else {
			c.logger.V(logging.INFO).Info("Server starting", "protocol", "HTTP", "port", c.runtime.Config().Port)
			errCh <- server.Serve(listener)
		}
	}()

	return server, errCh, nil
}

// getRequestID retrieves the request ID from the X-Request-Id header, if the engine or
// --enable-request-id-headers has it read, or generates a new one
func (c *Communication) getRequestID(ctx *fasthttp.RequestCtx) string {
	if c.runtime.Config().EnableRequestIDHeaders || c.transport.ReadsRequestIDHeader(errorRoute(ctx)) {
		requestID := string(ctx.Request.Header.Peek(RequestIDHeader))
		if requestID != "" {
			return requestID
		}
	}
	return c.runtime.GetRandom().GenerateUUIDString()
}

// HandleChatCompletions http handler for /v1/chat/completions
func (c *Communication) HandleChatCompletions(ctx *fasthttp.RequestCtx) {
	cfg := c.runtime.Config()
	c.handleHTTP(&endpoint.ChatCompletionsRequest{}, &chatComplHTTPRespBuilder{
		transport: c.transport, includeReasoningUsage: c.transport.ChatReasoningUsage() || cfg.EnableReasoningParser,
	}, ctx)
}

// HandleTextCompletions http handler for /v1/completions
func (c *Communication) HandleTextCompletions(ctx *fasthttp.RequestCtx) {
	c.handleHTTP(&endpoint.TextCompletionsParsedRequest{}, &textComplHTTPRespBuilder{transport: c.transport}, ctx)
}

// HandleResponses http handler for /v1/responses
func (c *Communication) HandleResponses(ctx *fasthttp.RequestCtx) {
	c.handleHTTP(&endpoint.ResponsesRequest{}, &responsesHTTPRespBuilder{transport: c.transport}, ctx)
}

// HandleMessages http handler for /v1/messages (Anthropic Messages API)
func (c *Communication) HandleMessages(ctx *fasthttp.RequestCtx) {
	c.handleHTTP(&endpoint.MessagesRequest{}, &messagesHTTPRespBuilder{transport: c.transport}, ctx)
}

// HandleGenerate http handler for /inference/v1/generate
func (c *Communication) HandleGenerate(ctx *fasthttp.RequestCtx) {
	c.handleHTTP(&endpoint.GenerateRequest{}, &generateHTTPRespBuilder{}, ctx)
}

// HandleSingleOutputRequest handles a request to a generation route of the
// engine's own API that returns one output. output builds the response body, or
// the body of each event of a stream: it gets the tokens generated since the
// last event, nil if there are none, and the finish reason once there is one.
// Errors are framed as api.ErrorRouteNative.
func (c *Communication) HandleSingleOutputRequest(req endpoint.Request,
	output func(endpoint.ResponseContext, *api.Tokenized, *string) any, ctx *fasthttp.RequestCtx) {
	ctx.SetUserValue(nativeRouteKey{}, true)
	c.handleHTTP(req, &singleOutputHTTPRespBuilder{output: output}, ctx)
}

// DecisionHandler shares request execution while the engine owns the response format.
func (c *Communication) DecisionHandler(newProtocol func() endpoint.DecisionProtocol,
	parseError func(*fasthttp.RequestCtx, error) bool,
) fasthttp.RequestHandler {
	return func(ctx *fasthttp.RequestCtx) {
		req := &endpoint.DecisionRequest{Protocol: newProtocol(), DefaultModel: c.Config().DisplayModelName}
		c.handleHTTP(req, &decisionHTTPRespBuilder{request: req, parseError: parseError}, ctx)
	}
}

// HandleChatCompletionsRender http handler for /v1/chat/completions/render
func (c *Communication) HandleChatCompletionsRender(ctx *fasthttp.RequestCtx) {
	c.handleRender(&endpoint.ChatCompletionsRenderRequest{}, &chatComplHTTPRespBuilder{}, false, true, ctx)
}

// HandleTextCompletionsRender http handler for /v1/completions/render
func (c *Communication) HandleTextCompletionsRender(ctx *fasthttp.RequestCtx) {
	c.handleRender(&endpoint.TextCompletionsParsedRequest{}, &textComplHTTPRespBuilder{}, false, true, ctx)
}

// HandleResponsesRender http handler for /v1/responses/render
func (c *Communication) HandleResponsesRender(ctx *fasthttp.RequestCtx) {
	c.handleRender(&endpoint.ResponsesRenderRequest{}, &responsesHTTPRespBuilder{}, false, true, ctx)
}

// HandleMessagesRender http handler for /v1/messages/render
func (c *Communication) HandleMessagesRender(ctx *fasthttp.RequestCtx) {
	c.handleRender(&endpoint.MessagesRenderRequest{}, &messagesHTTPRespBuilder{}, true, true, ctx)
}

// HandleMessagesCountTokens http handler for /v1/messages/count_tokens
func (c *Communication) HandleMessagesCountTokens(ctx *fasthttp.RequestCtx) {
	c.handleRender(&endpoint.MessagesCountTokensRequest{}, &messagesCountTokensHTTPRespBuilder{messagesHTTPRespBuilder{transport: c.transport}}, true, false, ctx)
}

// handleRender parses and renders a request without generating a response.
// acceptLoRA lets the request name a loaded LoRA adapter as its model, as vLLM
// does on the Messages API; the other render endpoints accept base models only.
// acceptMMPayload is false for /v1/messages/count_tokens, whose vLLM request has no mm_payload.
func (c *Communication) handleRender(req endpoint.RenderableRequest, respBuilder responseBuilder,
	acceptLoRA, acceptMMPayload bool, ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Render request received", "endpoint", string(ctx.Path()))
	var mmPayload api.RenderMMPayload
	if err := errors.Join(req.Unmarshal(ctx.Request.Body()), json.Unmarshal(ctx.Request.Body(), &mmPayload)); err != nil {
		c.logger.Error(err, "failed to read and parse render request body")
		errToSend := api.NewError("Failed to read and parse request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if err := req.ValidateBody(); err != nil {
		c.sendError(ctx, err, false)
		return
	}
	resolvedMMPayload := ""
	if acceptMMPayload {
		var mmPayloadErr *api.Error
		if resolvedMMPayload, mmPayloadErr = mmPayload.Resolve(); mmPayloadErr != nil {
			c.sendError(ctx, mmPayloadErr, false)
			return
		}
	}
	// an empty model means the served model; the Messages routes reject it in ValidateBody
	var modelErr *api.Error
	if model := req.GetModel(); model != "" {
		if acceptLoRA {
			modelErr = c.runtime.ValidateModel(model)
		} else {
			modelErr = c.runtime.ValidateBaseModel(model, "render")
		}
	}
	if modelErr != nil {
		c.sendError(ctx, modelErr, false)
		return
	}
	tokens, features, err := req.Render(c.runtime.GetTokenizer(), resolvedMMPayload)
	if err != nil {
		if badRequest := endpoint.RenderBadRequest(err); badRequest != nil {
			c.sendError(ctx, badRequest, false)
			return
		}
		c.logger.Error(err, "render failed")
		errToSend := api.NewError("Render failed, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if validator, ok := req.(endpoint.RenderedValidator); ok {
		if err := validator.ValidateRendered(tokens, c.runtime.Config().MaxModelLen); err != nil {
			c.sendError(ctx, err, false)
			return
		}
	}
	respBody, err := json.Marshal(respBuilder.createRenderResponse(tokens, features))
	if err != nil {
		c.logger.Error(err, "render response marshal failed")
		errToSend := api.NewError("Render failed, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	c.addResponseHeaders(ctx, c.getRequestID(ctx))
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(respBody)
}

// HandleChatCompletionsDerender http handler for /v1/chat/completions/derender
func (c *Communication) HandleChatCompletionsDerender(ctx *fasthttp.RequestCtx) {
	c.handleDerender(&endpoint.DerenderChatRequest{}, ctx)
}

// HandleTextCompletionsDerender http handler for /v1/completions/derender
func (c *Communication) HandleTextCompletionsDerender(ctx *fasthttp.RequestCtx) {
	c.handleDerender(&endpoint.DerenderCompletionRequest{}, ctx)
}

func (c *Communication) handleDerender(req endpoint.DerenderableRequest, ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Derender request received", "endpoint", string(ctx.Path()))
	if err := req.Unmarshal(ctx.Request.Body()); err != nil {
		c.logger.Error(err, "failed to read and parse derender request body")
		errToSend := api.NewError("Failed to read and parse request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if err := req.ValidateBody(); err != nil {
		c.sendError(ctx, err, false)
		return
	}
	// an empty model means the served model, matching vLLM
	if model := req.GetModel(); model != "" {
		if err := c.runtime.ValidateBaseModel(model, "derender"); err != nil {
			c.sendError(ctx, err, false)
			return
		}
	}
	resp, apiErr := req.Derender(c.runtime.GetTokenizer(), c.runtime.Config().DisplayModelName, c.logger)
	if apiErr != nil {
		c.logger.Error(errors.New(apiErr.Message), "derender failed")
		c.sendError(ctx, apiErr, false)
		return
	}
	respBody, err := json.Marshal(resp)
	if err != nil {
		c.logger.Error(err, "derender response marshal failed")
		errToSend := api.NewError("Derender failed, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	c.addResponseHeaders(ctx, c.getRequestID(ctx))
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(respBody)
}

// addResponseHeaders adds optional pod/port/namespace/request-id headers to the response for testing/debugging.
func (c *Communication) addResponseHeaders(ctx *fasthttp.RequestCtx, requestID string) {
	cfg := c.runtime.Config()
	if cfg.PodName != "" {
		ctx.Response.Header.Add(PodHeader, cfg.PodName)
		ctx.Response.Header.Add(PortHeader, strconv.Itoa(cfg.Port))
	}
	if cfg.PodNameSpace != "" {
		ctx.Response.Header.Add(NamespaceHeader, cfg.PodNameSpace)
	}
	if cfg.EnableRequestIDHeaders {
		ctx.Response.Header.Add(RequestIDHeader, requestID)
	}
	if cfg.DPSinglePort {
		ctx.Response.Header.Add(ServedDataParallelRankHeader, strconv.Itoa(cfg.Rank))
	}
}

func (c *Communication) handleHTTP(req endpoint.Request, respBuilder responseBuilder, ctx *fasthttp.RequestCtx) {
	if c.stopping.Load() {
		errToSend := api.NewError("server is shutting down", fasthttp.StatusServiceUnavailable, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	path := string(ctx.Path())
	if c.runtime.Config().StrictRequestValidation && c.strictValidator != nil &&
		(path == "/v1/chat/completions" || path == "/v1/completions") {
		if err := validateStrictHeaders(&ctx.Request.Header); err != nil {
			c.sendError(ctx, err, false)
			return
		}
		if err := c.strictValidator.Validate(ctx.Request.Body(), path); err != nil {
			c.sendError(ctx, err, false)
			return
		}
	}

	req.SetUsesForwardedPromptTokenIDs(c.transport.ForwardedPromptTokenIDs(c.runtime.Config()))
	if err := req.Unmarshal(ctx.Request.Body()); err != nil {
		if decision, ok := respBuilder.(*decisionHTTPRespBuilder); ok &&
			decision.parseError != nil && decision.parseError(ctx, err) {
			return
		}
		c.logger.Error(err, "failed to read and parse request body")
		errToSend := api.NewError("Failed to read and parse request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	requestID := c.getRequestID(ctx)
	req.SetRequestID(requestID)
	req.SetTraceContext(tracing.ExtractContext(&ctx.Request.Header))

	// Check for X-Return-Error header - deterministic error trigger
	if errCodeStr := string(ctx.Request.Header.Peek(XReturnErrorHeader)); errCodeStr != "" {
		code, err := strconv.Atoi(errCodeStr)
		if err != nil {
			errToSend := api.NewError(
				fmt.Sprintf("Invalid X-Return-Error header value %q: must be an integer", errCodeStr),
				fasthttp.StatusBadRequest, nil)
			c.sendError(ctx, &errToSend, false)
			return
		}
		errToSend := api.NewError(
			fmt.Sprintf("Simulated error triggered by X-Return-Error header (code %d)", code),
			code, nil)
		c.sendError(ctx, &errToSend, true)
		return
	}

	// Check for cache threshold finish reason header - this forces a cache_threshold finish reason
	headerValue := string(ctx.Request.Header.Peek(CacheThresholdFinishReasonHeader))
	if parsedValue, err := strconv.ParseBool(headerValue); err == nil {
		req.SetCacheThresholdFinishReason(parsedValue)
	}

	headerOverride, _ := strconv.ParseBool(string(ctx.Request.Header.Peek(XSendImageHeader)))
	req.SetSendImage(c.runtime.ShouldSendImage(headerOverride))

	// X-Reasoning-Percentage overrides --reasoning-percentage for this request
	// alone. It is read only on the chat completions route, the only one whose
	// responses carry a reasoning prefix.
	if path == chatCompletionsRoute {
		if value := string(ctx.Request.Header.Peek(XReasoningPercentageHeader)); value != "" {
			pct, err := strconv.Atoi(value)
			if err != nil || pct < 0 || pct > 100 {
				errToSend := api.NewError(
					fmt.Sprintf("Invalid %s header value %q: must be an integer between 0 and 100",
						XReasoningPercentageHeader, value),
					fasthttp.StatusBadRequest, nil)
				c.sendError(ctx, &errToSend, false)
				return
			}
			req.SetReasoningPercentageOverride(&pct)
		}
	}

	// fasthttp's RequestCtx is done only at shutdown, so abortCtx is cancelled
	// when this handler returns, unless sendStream took the response over.
	abortCtx, abort := context.WithCancel(context.Background())
	handedOff := false
	defer func() {
		if !handedOff {
			abort()
			releaseStreamFailure(req.StreamFailure())
		}
	}()
	if value := string(ctx.Request.Header.Peek(XStreamFailureHeader)); value != "" && req.IsStream() &&
		req.AcceptsStreamFailure() {
		if errToSend := applyStreamFailureHeader(req, value); errToSend != nil {
			c.sendError(ctx, errToSend, false)
			return
		}
	}
	if req.GetModel() == "" && c.transport.EmptyModelNotFound(errorRoute(ctx)) && setsEmptyModel(ctx.Request.Body()) {
		errToSend := api.NewError("The model `` does not exist.", fasthttp.StatusNotFound, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if text, ok := req.(*endpoint.TextCompletionsParsedRequest); ok && text.IsEchoOnly() && !c.transport.AcceptsEchoOnly() {
		errToSend := api.NewError(common.InvalidMaxTokensErrMsg, fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	numChoices, isStream, channel, err, errInjected := c.processor.HandleRequest(abortCtx, req)
	if err != nil {
		if route := errorRoute(ctx); !errInjected && req.IsStream() &&
			c.transport.StreamErrorInBand(*err, route) {
			c.sendErrorStream(ctx, route, respBuilder, err)
			return
		}
		c.sendError(ctx, err, errInjected)
		return
	}

	c.logger.V(logging.DEBUG).Info("Received", "new HTTP", req.AsString())

	c.addResponseHeaders(ctx, req.GetRequestID())

	if isStream {
		handedOff = c.handleStream(ctx, *channel, respBuilder, numChoices, req.StreamFailure(), abort)
	} else {
		ctx.SetStatusCode(fasthttp.StatusOK)
		ctx.SetContentType("application/json")
		c.sendNonStream(ctx, *channel, respBuilder, numChoices)
	}
}

// handleStream peeks the first response before committing to a streamed
// reply. Once ctx.Response.SetBodyStream is called, fasthttp writes the
// status line and headers before any body byte is read from the stream, so
// the status code can no longer change afterwards. Peeking lets a request
// that fails before producing any content (e.g. queue full, or a validation
// error caught only once processing starts) still be reported with its real
// HTTP status instead of being forced into a 200 SSE error frame, unless the
// engine sends that error in band. It reports whether it handed the response
// to sendStream.
func (c *Communication) handleStream(ctx *fasthttp.RequestCtx, channel common.Channel[*endpoint.ResponseInfo],
	respBuilder responseBuilder, numChoices int, failure *api.StreamFailure, abort context.CancelFunc) bool {
	first := <-channel.Channel
	if first != nil && first.Err != nil {
		releaseStreamFailure(failure)
		if !c.transport.StreamErrorInBand(*first.Err, errorRoute(ctx)) {
			c.sendError(ctx, first.Err, false)
			return false
		}
		// The request has failed: stop its other sub-requests without waiting
		// for the client to read the error frame.
		abort()
	}

	ctx.SetStatusCode(fasthttp.StatusOK)
	ctx.SetContentType("text/event-stream")

	c.sendStream(ctx, channel, respBuilder, numChoices, first, failure, abort)
	return true
}

func (c *Communication) sendNonStream(ctx *fasthttp.RequestCtx, channel common.Channel[*endpoint.ResponseInfo],
	respBuilder responseBuilder, numChoices int) {
	tokens := make([]api.Tokenized, numChoices)
	for i := range tokens {
		tokens[i] = api.Tokenized{
			Tokens:  make([]uint32, 0),
			Strings: make([]string, 0),
		}
	}
	respCtxPerChoice := make([]endpoint.ResponseContext, numChoices)
	for response := range channel.Channel {
		if response.Err != nil {
			// Fail-fast: abort the whole request.
			c.sendError(ctx, response.Err, false)
			return
		}
		if response.Tokens != nil {
			tokens[response.ChoiceIdx].Append(*response.Tokens)
		}
		if respCtxPerChoice[response.ChoiceIdx] == nil {
			respCtxPerChoice[response.ChoiceIdx] = response.RespCtx
		}
	}

	for choiceIdx, rc := range respCtxPerChoice {
		if rc == nil {
			err := api.NewError(fmt.Sprintf("Response body creation failed: no tokens for choice index: %d", choiceIdx),
				fasthttp.StatusInternalServerError, nil)
			c.sendError(ctx, &err, false)
			return
		}
	}

	resp := respBuilder.createResponse(respCtxPerChoice, tokens)
	data, err := json.Marshal(resp)
	if err != nil {
		err := api.NewError("Response body creation failed, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &err, false)
		return
	}
	ctx.Response.SetBody(data)
}

// sendStreamErrorAndDone writes a single error SSE frame followed by the
// stream's terminator, if it has one, to the streaming writer. Both are framed
// by respBuilder, since the endpoint decides whether the frame is named and
// whether the stream ends with a marker at all. Errors from the write are
// ignored -- the client pipe may already be gone.
func (c *Communication) sendStreamErrorAndDone(route api.ErrorRoute, w *bufio.Writer,
	respBuilder responseBuilder, err *api.Error) {
	_ = c.sendChunk(w, respBuilder.createErrorChunk(c.transport.StreamErrorBody(*err, route)))
	if done := respBuilder.createDoneChunk(); done != nil {
		_ = c.sendChunk(w, done)
	}
}

// sendErrorStream answers a streaming request that failed before it was queued
// with a stream of the error alone.
func (c *Communication) sendErrorStream(ctx *fasthttp.RequestCtx, route api.ErrorRoute, respBuilder responseBuilder,
	err *api.Error) {
	c.logger.Error(nil, err.Message)
	ctx.SetStatusCode(fasthttp.StatusOK)
	ctx.SetContentType("text/event-stream")
	c.sendStreamErrorAndDone(route, bufio.NewWriter(ctx.Response.BodyWriter()), respBuilder, err)
}

// errorBody returns the body of an error response to the request in ctx. The
// Messages and Responses APIs each frame an error their own way whatever the
// engine, so the route selects the family and the engine fills it in.
func (c *Communication) errorBody(ctx *fasthttp.RequestCtx, err api.Error) any {
	return c.transport.ErrorBody(err, errorRoute(ctx))
}

// errorRoute reports which family of routes ctx belongs to, for the purpose of
// framing an error. Paths are matched by prefix, so the sub-routes of an API family are
// framed like the family (e.g. /v1/messages/count_tokens), except for
// /v1/messages/render, which vLLM serves from the render router that frames
// errors like the other render endpoints.
func errorRoute(ctx *fasthttp.RequestCtx) api.ErrorRoute {
	path := string(ctx.Path())
	switch {
	case ctx.UserValue(nativeRouteKey{}) != nil:
		return api.ErrorRouteNative
	case path == messagesRenderRoute:
		return api.ErrorRouteDefault
	case strings.HasPrefix(path, messagesRoute):
		return api.ErrorRouteMessages
	case strings.HasPrefix(path, responsesRoute):
		return api.ErrorRouteResponses
	default:
		return api.ErrorRouteDefault
	}
}

// setsEmptyModel reports whether body sets "model" to the empty string, as
// opposed to leaving it out or setting it to null.
func setsEmptyModel(body []byte) bool {
	var m struct {
		Model *string `json:"model"`
	}
	return json.Unmarshal(body, &m) == nil && m.Model != nil && *m.Model == ""
}

// streamState holds per-choice streaming state, sized once at the start of
// the stream from the known number of choices, plus stream-global flags
// tracking whether the first response and the initial chunk have been seen.
type streamState struct {
	first            bool
	initialSent      bool
	firstTokens      []bool
	lastToolCall     []*api.ToolCall
	toolCallIndex    []int
	respCtxPerChoice []endpoint.ResponseContext
	// streamedTokens counts the tokens each choice has streamed.
	streamedTokens []int
	// continuousUsage is true when the request asked for usage in every chunk
	continuousUsage bool
}

// newStreamState allocates per-choice slices for numChoices choices. The
// firstTokens slice starts true for every choice (no token has been emitted
// yet); the rest start at their zero values.
func newStreamState(numChoices int) streamState {
	firstTokens := make([]bool, numChoices)
	for i := range firstTokens {
		firstTokens[i] = true
	}
	return streamState{
		first:            true,
		firstTokens:      firstTokens,
		lastToolCall:     make([]*api.ToolCall, numChoices),
		toolCallIndex:    make([]int, numChoices),
		respCtxPerChoice: make([]endpoint.ResponseContext, numChoices),
		streamedTokens:   make([]int, numChoices),
	}
}

// withUsage attaches the usage accumulated so far for the given choice to a
// streamed chunk when the request set stream_options.continuous_usage_stats,
// as vLLM does. Other chunks are returned unchanged.
func (s *streamState) withUsage(chunk sseChunk, choiceIdx int) sseChunk {
	if !s.continuousUsage || chunk == nil || s.respCtxPerChoice[choiceIdx] == nil {
		return chunk
	}
	dataChunk, ok := chunk.(*jsonDataChunk)
	if !ok {
		return chunk
	}
	promptTokens := s.respCtxPerChoice[choiceIdx].UsageData().PromptTokens
	usage := &api.Usage{
		PromptTokens:     promptTokens,
		CompletionTokens: s.streamedTokens[choiceIdx],
		TotalTokens:      promptTokens + s.streamedTokens[choiceIdx],
	}
	switch data := dataChunk.data.(type) {
	case *api.ChatCompletionsRespChunk:
		data.Usage = usage
	case *api.TextCompletionsResponse:
		data.Usage = usage
	case *api.GenerateStreamResponse:
		data.Usage = usage
	}
	return chunk
}

// sendOrFail writes chunk to w, logging a chunk-send failure on err. A nil
// chunk is a no-op. Returns true on success; the caller should return when it
// sees false.
func (c *Communication) sendOrFail(w *bufio.Writer, chunk sseChunk, failMsg string) bool {
	if chunk == nil {
		return true
	}
	if err := c.sendChunk(w, chunk); err != nil {
		c.chunkSendFailed(failMsg, err)
		return false
	}
	return true
}

// sendStream writes the response from a goroutine that outlives the handler.
// Once the handler returns, fasthttp owns ctx and may recycle it for another
// request, so the goroutine must not use ctx. The goroutine calls abort once it
// stops writing. A failure other than an abort cuts the stream off once a
// choice has streamed its AfterTokens tokens.
func (c *Communication) sendStream(ctx *fasthttp.RequestCtx, channel common.Channel[*endpoint.ResponseInfo],
	respBuilder responseBuilder, numChoices int, first *endpoint.ResponseInfo, failure *api.StreamFailure,
	abort context.CancelFunc) {
	pr, pw := io.Pipe()
	route := errorRoute(ctx)
	failAt := 0
	var shutdown <-chan struct{}
	if failure != nil && failure.Type != common.StreamFailureTypeAbort {
		failAt = failure.AfterTokens
		if failure.Type == common.StreamFailureTypeStall {
			// Done is the server's own channel, closed when it shuts down, so it
			// stays valid after ctx is recycled.
			shutdown = ctx.Done()
		}
	}

	go func() {
		w := bufio.NewWriter(pw)
		var respCtx endpoint.ResponseContext
		state := newStreamState(numChoices)
		var closeErr error

		defer func() {
			abort()
			w.Flush()                   //nolint:errcheck
			pw.CloseWithError(closeErr) //nolint:errcheck
		}()

		for {
			var response *endpoint.ResponseInfo
			if first != nil {
				response, first = first, nil
			} else {
				r, ok := <-channel.Channel
				if !ok {
					break
				}
				response = r
			}

			if response.Err != nil {
				// Fail-fast: previously streamed chunks remain sent; emit a single error
				// frame, end the stream, and stop reading from the other prompts.
				c.sendStreamErrorAndDone(route, w, respBuilder, response.Err)
				return
			}
			// Set respCtx once from the first response seen across all choices.
			if state.first {
				respCtx = response.RespCtx
				respCtx.SetCreationTime(time.Now().Unix())
				state.continuousUsage = respCtx.RequestContext().Request().IncludeContinuousUsage()
				state.first = false
			}

			choiceIdx := response.ChoiceIdx
			// Capture per-choice respCtx so the final usage chunk can aggregate
			// across all sub-requests and send separate finish reason for each choice.
			if state.respCtxPerChoice[choiceIdx] == nil {
				// All choices in a stream must carry the same creation timestamp,
				// including the context used to construct the final usage chunk.
				response.RespCtx.SetCreationTime(respCtx.CreationTime())
				state.respCtxPerChoice[choiceIdx] = response.RespCtx
			}
			// Every choice emits a Created status as its first message. Emit the initial
			// chunk once globally and skip the response — Created has no tokens.
			if response.Status == endpoint.ResponseStatusCreated {
				if !state.initialSent {
					if !c.sendOrFail(w, respBuilder.createInitialChunk(respCtx), "Sending first stream chunk failed") {
						return
					}
					state.initialSent = true
				}
				continue
			}

			if !c.emitResponseChunks(route, w, respBuilder, response, respCtx, &state, response.Status == endpoint.ResponseEndOfTokens) {
				return
			}
			if failAt != 0 && response.Tokens != nil && state.streamedTokens[choiceIdx] >= failAt {
				closeErr = c.failStream(failure.Type, route, w, respBuilder, abort, shutdown)
				return
			}
		}

		for choiceIdx, rc := range state.respCtxPerChoice {
			if rc == nil {
				err := api.NewError(fmt.Sprintf("Response body creation failed: no tokens for choice index: %d", choiceIdx),
					fasthttp.StatusInternalServerError, nil)
				c.logger.Error(nil, err.Message)
				c.sendStreamErrorAndDone(route, w, respBuilder, &err)
				return
			}
		}

		if respCtx.SendImage() {
			for i := range state.respCtxPerChoice {
				if !c.sendOrFail(w, respBuilder.createImageChunk(respCtx, i), "Sending image chunk failed") {
					return
				}
			}
		}

		c.finalizeStream(w, respBuilder, &state, respCtx)
	}()

	ctx.Response.SetBodyStream(pr, -1)
}

// emitResponseChunks handles a single non-error, non-Created response. Returns
// false when the caller should return (a send failed and was already logged).
func (c *Communication) emitResponseChunks(route api.ErrorRoute, w *bufio.Writer, respBuilder responseBuilder,
	response *endpoint.ResponseInfo, respCtx endpoint.ResponseContext, state *streamState, lastTokensChunk bool) bool {
	choiceIdx := response.ChoiceIdx

	if response.Tokens != nil {
		// In chat completion the first chunk contains the role.
		if state.firstTokens[choiceIdx] {
			if !c.sendOrFail(w, state.withUsage(respBuilder.createFirstChunk(respCtx, choiceIdx), choiceIdx),
				"Sending first stream chunk failed") {
				return false
			}
			state.firstTokens[choiceIdx] = false
		}
		state.streamedTokens[choiceIdx] += response.Tokens.Length()
		if response.ToolCall != nil {
			if state.lastToolCall[choiceIdx] != response.ToolCall {
				state.toolCallIndex[choiceIdx] = 0
			} else {
				state.toolCallIndex[choiceIdx]++
			}
			// Choices can end with different finish reasons, so pass this choice's own.
			if err := c.sendStreamedTools(respCtx, response.RespCtx.FinishReason(), respBuilder, w, response.Tokens, response.ToolCall,
				state.toolCallIndex[choiceIdx], choiceIdx, lastTokensChunk, state); err != nil {
				c.chunkSendFailed("Sending tools chunk failed", err)
				return false
			}
			state.lastToolCall[choiceIdx] = response.ToolCall
			return true
		}

		var finishReason *string
		if lastTokensChunk && respBuilder.sendFinishReasonWithTokens() {
			finishReason = respCtx.FinishReason()
		}
		// Each choice has its own reasoning budget because it can generate a
		// different number of tokens.
		// The chunk is built from this choice's own context: choices of one request can differ in their prompt.
		return c.sendOrFail(w, state.withUsage(respBuilder.createChunk(response.RespCtx, response.Tokens, nil, "", finishReason, choiceIdx), choiceIdx),
			"Sending stream chunk failed")
	}

	// Choices can end with different finish reasons, so check this choice's own.
	if finishReason := response.RespCtx.FinishReason(); finishReason != nil && *finishReason == common.CacheThresholdFinishReason {
		// A cache_threshold response skips Created and the first token. These streams
		// need opening events before finalizeStream closes the empty output.
		if route == api.ErrorRouteMessages || route == api.ErrorRouteResponses {
			return c.sendOrFail(w, respBuilder.createInitialChunk(respCtx), "Sending initial stream chunk failed") &&
				c.sendOrFail(w, respBuilder.createFirstChunk(respCtx, choiceIdx), "Sending first stream chunk failed")
		}
		// No tokens to stream but we still need to emit a finish chunk for cache_threshold.
		// Build it from this choice's own context, whose prompt may differ from the first choice's.
		return c.sendOrFail(w, state.withUsage(respBuilder.createChunk(response.RespCtx, nil, nil, "", finishReason, choiceIdx), choiceIdx),
			"Sending finish chunk failed")
	}

	// An empty response arrives as one part without tokens, so it opens and finishes its choice.
	if endpoint.RespIsEmpty(response.RespCtx) {
		if respBuilder.sendFinishReasonWithTokens() {
			return c.sendOrFail(w, respBuilder.createChunk(response.RespCtx, nil, nil, "", response.RespCtx.FinishReason(), choiceIdx),
				"Sending finish chunk failed")
		}
		return c.sendOrFail(w, respBuilder.createFirstChunk(respCtx, choiceIdx), "Sending first stream chunk failed")
	}

	errToSend := api.NewError("unexpected response part in streaming", fasthttp.StatusInternalServerError, nil)
	c.sendStreamErrorAndDone(route, w, respBuilder, &errToSend)
	return false
}

// finalizeStream emits the post-loop SSE frames: a last chunk per choice (if the
// builder wants one for the finish reason), the usage chunk, and [DONE].
func (c *Communication) finalizeStream(w *bufio.Writer, respBuilder responseBuilder,
	state *streamState, respContext endpoint.ResponseContext) {
	for i, rc := range state.respCtxPerChoice {
		if !c.sendOrFail(w, state.withUsage(respBuilder.createLastChunk(respContext, *rc.FinishReason(), i), i),
			"Sending last stream chunk failed") {
			return
		}
	}
	if !c.sendOrFail(w, respBuilder.createUsageChunk(state.respCtxPerChoice), "Sending usage chunk failed") {
		return
	}
	c.sendOrFail(w, respBuilder.createDoneChunk(), "Sending [DONE] chunk failed")
}

// chunkSendFailed logs a failed write to the stream. The client has already
// received the status line, so nothing more can be reported to it.
func (c *Communication) chunkSendFailed(msg string, err error) {
	c.logger.Error(err, msg)
}

func (c *Communication) sendStreamedTools(respCtx endpoint.ResponseContext, finishReason *string, respBuilder responseBuilder,
	w *bufio.Writer, tokens *api.Tokenized, tc *api.ToolCall, index int, choiceIdx int, lastTokensChunk bool, state *streamState) error {
	tokensStr := strings.Join(tokens.Strings, "")

	toolChunkInsert := api.NewToolCallStreamDelta(tc, tokensStr, index == 0)

	var finishReasonToSend *string
	if lastTokensChunk && finishReason != nil && (*finishReason == common.ToolsFinishReason ||
		*finishReason == common.CacheThresholdFinishReason) {
		finishReasonToSend = finishReason
	}
	return c.sendChunk(w, state.withUsage(respBuilder.createChunk(respCtx, tokens, toolChunkInsert, "", finishReasonToSend, choiceIdx), choiceIdx))
}

func (c *Communication) sendChunk(w *bufio.Writer, chunk sseChunk) error {
	b, err := chunk.SSEBytes()
	if err != nil {
		return err
	}
	if _, err = w.Write(b); err != nil {
		return err
	}
	return w.Flush()
}

func (c *Communication) sendError(ctx *fasthttp.RequestCtx, err *api.Error, isInjected bool) {
	if isInjected {
		c.logger.V(logging.TRACE).Info("Injecting failure", "type", err.Type, "message", err.Message)
	} else {
		c.logger.Error(nil, err.Message)
	}

	data, jsonErr := json.Marshal(c.errorBody(ctx, *err))
	if jsonErr != nil {
		ctx.SetStatusCode(fasthttp.StatusInternalServerError)
		ctx.SetContentType("application/json")
		ctx.SetBodyString(`{"error":{"message":"internal error","type":"server_error","param":null,"code":"500"}}`)
	} else {
		ctx.SetContentType("application/json")
		ctx.SetStatusCode(err.Code)
		ctx.SetBody(data)
	}
}

// readTokenizeRequest reads and parses data from the body of the given request
func (c *Communication) readTokenizeRequest(ctx *fasthttp.RequestCtx) (*api.TokenizeRequest, error) {
	var tokenizeReq api.TokenizeRequest
	if err := json.Unmarshal(ctx.Request.Body(), &tokenizeReq); err != nil {
		c.logger.Error(err, "failed to unmarshal tokenize request body")
		return nil, err
	}

	return &tokenizeReq, nil
}

// HandleEmbeddings http handler for /v1/embeddings (OpenAI-compatible).
// Supports input: string, []string, []number (token ids), [][]number; encoding_format: "float" or "base64".
func (c *Communication) HandleEmbeddings(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Embeddings request received")
	var req api.EmbeddingRequest
	if err := json.Unmarshal(ctx.Request.Body(), &req); err != nil {
		c.logger.Error(err, "failed to unmarshal embeddings request body")
		errToSend := api.NewError("Failed to read and parse request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	// an empty model means the served model, matching vLLM
	if req.Model != "" {
		if err := c.runtime.ValidateModel(req.Model); err != nil {
			c.sendError(ctx, err, false)
			return
		}
	}

	resp, err := c.runtime.CreateEmbeddings(&req)
	if err != nil {
		c.sendError(ctx, err, false)
		return
	}

	out, jsonErr := json.Marshal(resp)
	if jsonErr != nil {
		c.logger.Error(jsonErr, "failed to marshal embeddings response")
		errToSend := api.NewError("Response body creation failed, "+jsonErr.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	c.addResponseHeaders(ctx, c.getRequestID(ctx))
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(out)
}

// HandleTokenize http handler for /tokenize
func (c *Communication) HandleTokenize(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Tokenize request received")
	req, err := c.readTokenizeRequest(ctx)
	if err != nil {
		c.logger.Error(err, "failed to read and parse tokenize request body")
		errToSend := api.NewError("Failed to read and parse tokenize request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	// Check that the request has exactly one input to tokenize
	if req.Prompt != nil && req.Messages != nil {
		err := api.NewError("both prompt and messages fields in tokenize request",
			fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &err, false)
		return
	}
	if req.Prompt == nil && req.Messages == nil {
		err := api.NewError("tokenize request must have either prompt or messages",
			fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &err, false)
		return
	}
	// an empty model means the served model, matching vLLM
	if req.Model != "" {
		if err := c.runtime.ValidateModel(req.Model); err != nil {
			c.sendError(ctx, err, false)
			return
		}
	}

	tokens, tokenStrs, err := c.runtime.GetTokenizer().Tokenize(*req)
	if err != nil {
		if badRequest := endpoint.RenderBadRequest(err); badRequest != nil {
			c.sendError(ctx, badRequest, false)
			return
		}
		c.logger.Error(err, "failed to tokenize")
		errToSend := api.NewError("Failed to tokenize, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	// vLLM and SGLang send empty lists, not null
	if tokens == nil {
		tokens = []uint32{}
	}
	if tokenStrs == nil {
		tokenStrs = []string{}
	}
	resp := api.TokenizeResponse{
		Count:       len(tokens),
		Tokens:      tokens,
		MaxModelLen: c.runtime.Config().MaxModelLen,
	}
	resp = c.transport.DecorateTokenizeResponse(resp, *req, tokenStrs)
	data, err := json.Marshal(resp)
	if err != nil {
		errToSend := api.NewError("Response body creation failed, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(data)
}

// HandleDetokenize http handler for POST /detokenize
func (c *Communication) HandleDetokenize(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Detokenize request received")
	var req api.DetokenizeRequest
	if err := json.Unmarshal(ctx.Request.Body(), &req); err != nil {
		c.logger.Error(err, "failed to read and parse detokenize request body")
		errToSend := api.NewError("Failed to read and parse detokenize request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if req.Tokens == nil {
		errToSend := api.NewError("detokenize request must have a tokens field", fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	// an empty model means the served model, matching vLLM and /tokenize
	if req.Model != "" {
		if err := c.runtime.ValidateModel(req.Model); err != nil {
			c.sendError(ctx, err, false)
			return
		}
	}

	text, err := c.runtime.GetTokenizer().Detokenize(*req.Tokens)
	if err != nil {
		if badRequest := endpoint.RenderBadRequest(err); badRequest != nil {
			c.sendError(ctx, badRequest, false)
			return
		}
		c.logger.Error(err, "failed to detokenize")
		errToSend := api.NewError("Failed to detokenize, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	data, err := json.Marshal(api.DetokenizeResponse{Prompt: text})
	if err != nil {
		errToSend := api.NewError("Response body creation failed, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(data)
}

func (c *Communication) HandleLoadLora(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.DEBUG).Info("Load lora request received")
	var message string
	for _, rank := range c.served() {
		msg, err := rank.processor.LoadLoraAdaptor(ctx.Request.Body())
		if err != nil {
			c.sendError(ctx, err, false)
			return
		}
		message = msg
	}
	ctx.Response.SetBodyString(message)
}

func (c *Communication) HandleUnloadLora(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.DEBUG).Info("Unload lora request received")
	var message string
	for _, rank := range c.served() {
		msg, err := rank.processor.UnloadLoraAdaptor(ctx.Request.Body())
		if err != nil {
			c.sendError(ctx, err, false)
			return
		}
		message = msg
	}
	ctx.Response.SetBodyString(message)
}

// HandleModels handles /v1/models request according the data stored in the simulator
func (c *Communication) HandleModels(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("/models request received")
	modelsResp := c.runtime.CreateModelsResponse()

	data, err := json.Marshal(modelsResp)
	if err != nil {
		c.logger.Error(err, "failed to marshal models response")
		errToSend := api.NewError("Failed to marshal models response, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(data)
}

// HandleError answers a request the server failed to read. fasthttp sends 200
// with an empty body unless this sets a status.
func (c *Communication) HandleError(ctx *fasthttp.RequestCtx, err error) {
	c.logger.Error(err, "simulator server error")

	code := fasthttp.StatusBadRequest
	var headersTooLarge *fasthttp.ErrSmallBuffer
	switch {
	case errors.As(err, &headersTooLarge):
		code = fasthttp.StatusRequestHeaderFieldsTooLarge
	case errors.Is(err, fasthttp.ErrBodyTooLarge):
		code = fasthttp.StatusRequestEntityTooLarge
	}
	errToSend := api.NewError(fasthttp.StatusMessage(code), code, nil)
	c.sendError(ctx, &errToSend, false)
}

// HandleHealth http handler for /health
func (c *Communication) HandleHealth(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Health request received")
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
}

// HandleHealth http handler for /health/ready
func (c *Communication) HandleHealthReady(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Health ready request received")
	ctx.Response.Header.SetContentType("application/json")
	if d := c.runtime.Config().StartupDuration; d > 0 && time.Since(c.startTime) < d {
		ctx.Response.Header.SetStatusCode(fasthttp.StatusServiceUnavailable)
		return
	}
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
}

// HandleMooncakeQuery emulates vLLM's Mooncake bootstrap endpoint (/query) served on
// the prefill pod. The routing sidecar calls it to resolve the remote engine id used
// for KV transfer, receiving a dp_rank -> {engine_id} map. The engine ids are
// placeholders generated once per simulator lifetime; a real vLLM prefill pod reports
// the ids of its running KV engines.
func (c *Communication) HandleMooncakeQuery(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("/query request received")

	data, err := json.Marshal(c.runtime.MooncakeEngineMap())
	if err != nil {
		c.logger.Error(err, "failed to marshal mooncake query response")
		errToSend := api.NewError("Failed to marshal mooncake query response, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(data)
}

// HandleIsSleeping handles /is_sleeping request according
func (c *Communication) HandleIsSleeping(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("/is_sleeping request received")

	sleeping := true
	for _, rank := range c.served() {
		sleeping = sleeping && rank.runtime.IsSleeping()
	}
	data, err := json.Marshal(map[string]bool{"is_sleeping": sleeping})
	if err != nil {
		c.logger.Error(err, "failed to marshal isSleeping response")
		errToSend := api.NewError("Failed to marshal isSleeping response, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(data)
}

// HandleSleep http handler for /sleep
func (c *Communication) HandleSleep(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.INFO).Info("Sleep request received")
	slept := false
	for _, rank := range c.served() {
		slept = rank.runtime.Sleep() || slept
	}
	if !slept {
		c.logger.V(logging.INFO).Info("Sleep request received, skipped since simulator not in dev mode or sleep support is not enabled")
		ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
		return
	}

	// 1 is vLLM's default sleep level
	level := 1
	if l, err := ctx.QueryArgs().GetUint("level"); err == nil {
		level = l
	}
	c.sendSleepModeResponse(ctx, sleepResponse{Status: "sleeping", Level: level})
}

// HandleWakeUp http handler for /wake_up
func (c *Communication) HandleWakeUp(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.INFO).Info("Wake up request received")

	values := ctx.QueryArgs().PeekMulti("tags")
	tags := make([]string, 0, len(values))
	for _, tag := range values {
		tags = append(tags, string(tag))
	}

	awake := true
	for _, rank := range c.served() {
		awake = rank.runtime.WakeUp(tags) && awake
	}
	resp := wakeUpResponse{Status: "sleeping"}
	if awake {
		resp.Status = "awake"
	}
	// vLLM reports null, not an empty list, when no tag is named
	if len(tags) > 0 {
		resp.Tags = tags
	}
	c.sendSleepModeResponse(ctx, resp)
}

// sleepResponse and wakeUpResponse are the bodies vLLM answers /sleep and
// /wake_up with, their fields in vLLM's order.
type sleepResponse struct {
	Status string `json:"status"`
	Level  int    `json:"level"`
}

type wakeUpResponse struct {
	Status string   `json:"status"`
	Tags   []string `json:"tags"`
}

func (c *Communication) sendSleepModeResponse(ctx *fasthttp.RequestCtx, resp any) {
	data, err := json.Marshal(resp)
	if err != nil {
		c.logger.Error(err, "failed to marshal sleep mode response")
		errToSend := api.NewError("Failed to marshal sleep mode response, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(data)
}

func formatRequestHeaders(h *fasthttp.RequestHeader) string {
	var b strings.Builder
	for key, value := range h.All() {
		b.Write(key)
		b.WriteString(": ")
		b.Write(value)
		b.WriteByte('\n')
	}
	return b.String()
}

func formatResponseHeaders(h *fasthttp.ResponseHeader) string {
	var b strings.Builder
	for key, value := range h.All() {
		b.Write(key)
		b.WriteString(": ")
		b.Write(value)
		b.WriteByte('\n')
	}
	return b.String()
}

func truncateBodyForLog(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	if len(body) <= maxHTTPLogBodyBytes {
		return string(body)
	}
	return string(body[:maxHTTPLogBodyBytes]) + fmt.Sprintf(" ... [truncated, total %d bytes]", len(body))
}

// bodyForLog gunzips a gzip-encoded body so the log shows the payload rather
// than compressed bytes. A body that fails to decode is logged as received.
func bodyForLog(body, encoding []byte) string {
	if bytes.EqualFold(encoding, []byte("gzip")) {
		if decoded, err := gunzipForLog(body); err == nil {
			body = decoded
		}
	}
	return truncateBodyForLog(body)
}

// gunzipForLog reads at most maxHTTPLogBodyBytes+1 decoded bytes, enough for
// truncateBodyForLog to keep the cap and mark the truncation.
func gunzipForLog(body []byte) ([]byte, error) {
	r, err := gzip.NewReader(bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer r.Close() //nolint:errcheck
	return io.ReadAll(io.LimitReader(r, maxHTTPLogBodyBytes+1))
}

func (c *Communication) logHTTPMiddleware(next fasthttp.RequestHandler) fasthttp.RequestHandler {
	return func(ctx *fasthttp.RequestCtx) {
		c.logHTTPRequest(ctx)
		next(ctx)
		c.logHTTPResponse(ctx)
	}
}

func (c *Communication) logHTTPRequest(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.INFO).Info("HTTP request",
		"method", string(ctx.Method()),
		"requestURI", string(ctx.RequestURI()),
		"remoteAddr", ctx.RemoteAddr().String(),
		"headers", formatRequestHeaders(&ctx.Request.Header),
		"body", bodyForLog(ctx.Request.Body(), ctx.Request.Header.ContentEncoding()),
	)
}

func (c *Communication) logHTTPResponse(ctx *fasthttp.RequestCtx) {
	resp := &ctx.Response
	if resp.BodyStream() != nil {
		c.logger.V(logging.INFO).Info("HTTP response",
			"statusCode", resp.StatusCode(),
			"headers", formatResponseHeaders(&resp.Header),
			"body", "<streamed response body not logged>",
		)
		return
	}
	c.logger.V(logging.INFO).Info("HTTP response",
		"statusCode", resp.StatusCode(),
		"headers", formatResponseHeaders(&resp.Header),
		"body", bodyForLog(resp.Body(), resp.Header.ContentEncoding()),
	)
}

// HandleAudioSpeech handles POST /v1/audio/speech (OpenAI-compatible TTS).
// The simulator returns a minimal silent WAV payload; no real synthesis is performed.
// When stream=true it emits two SSE events: speech.audio.delta then speech.audio.done.
func (c *Communication) HandleAudioSpeech(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Audio speech request received")
	var req api.AudioSpeechRequest
	if err := json.Unmarshal(ctx.Request.Body(), &req); err != nil {
		c.logger.Error(err, "failed to unmarshal audio speech request body")
		errToSend := api.NewError("Failed to read and parse request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if req.Input == "" {
		errToSend := api.NewError("input is required", fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	c.addResponseHeaders(ctx, c.getRequestID(ctx))

	// stream_format="audio" streams raw audio bytes instead of SSE events,
	// regardless of the stream flag.
	if req.StreamFormat == "audio" {
		c.sendAudioSpeechBytes(ctx)
		return
	}

	if req.Stream {
		ctx.Response.Header.SetContentType("text/event-stream")
		ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)

		delta, _ := json.Marshal(api.AudioSpeechStreamDeltaEvent{
			Type:  "speech.audio.delta",
			Audio: api.SyntheticWAVData,
		})
		done, _ := json.Marshal(api.AudioSpeechStreamDoneEvent{
			Type: "speech.audio.done",
			Usage: &api.AudioSpeechUsage{
				InputTokens:  len([]rune(req.Input)),
				OutputTokens: 1,
				TotalTokens:  len([]rune(req.Input)) + 1,
			},
		})
		body := api.SSEDataPrefix + string(delta) + "\n\n" +
			api.SSEDataPrefix + string(done) + "\n\n" +
			api.SSEDataPrefix + api.SSEDoneMarker + "\n\n"
		ctx.Response.SetBodyString(body)
		return
	}

	c.sendAudioSpeechBytes(ctx)
}

// sendAudioSpeechBytes writes the synthetic WAV payload as the raw response body.
// It serves both the non-streaming response and stream_format="audio" raw byte streaming,
// which carry the same bytes on the wire.
func (c *Communication) sendAudioSpeechBytes(ctx *fasthttp.RequestCtx) {
	wavBytes, err := base64.StdEncoding.DecodeString(api.SyntheticWAVData)
	if err != nil {
		c.logger.Error(err, "failed to decode synthetic WAV data")
		errToSend := api.NewError("internal error", fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	ctx.Response.Header.SetContentType("audio/wav")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(wavBytes)
}

// isValidImageSize reports whether size follows the OpenAI WIDTHxHEIGHT convention
// (e.g. "1024x1024"), with both dimensions being positive integers.
func isValidImageSize(size string) bool {
	width, height, found := strings.Cut(size, "x")
	if !found {
		return false
	}
	w, err := strconv.Atoi(width)
	if err != nil || w <= 0 {
		return false
	}
	h, err := strconv.Atoi(height)
	if err != nil || h <= 0 {
		return false
	}
	return true
}

// HandleImagesGenerations handles POST /v1/images/generations (OpenAI DALL-E compatible).
// The simulator returns the existing 1×1 transparent PNG synthetic image as b64_json.
func (c *Communication) HandleImagesGenerations(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Images generations request received")
	var req api.ImagesGenerationsRequest
	if err := json.Unmarshal(ctx.Request.Body(), &req); err != nil {
		c.logger.Error(err, "failed to unmarshal images generations request body")
		errToSend := api.NewError("Failed to read and parse request body, "+err.Error(), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if req.Prompt == "" {
		errToSend := api.NewError("prompt is required", fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	// an empty model means the served model, matching vLLM
	if model := req.Model; model != "" {
		if err := c.runtime.ValidateBaseModel(model, "images generations"); err != nil {
			c.sendError(ctx, err, false)
			return
		}
	}
	if req.ResponseFormat != "" && req.ResponseFormat != "b64_json" {
		errToSend := api.NewError("response_format must be b64_json", fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	if req.Size != "" && !isValidImageSize(req.Size) {
		errToSend := api.NewError("size must be in WIDTHxHEIGHT format, e.g. 1024x1024",
			fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}

	n := req.N
	if n <= 0 {
		n = 1
	}
	if maxImages := c.runtime.Config().MaxImagesPerRequest; n > maxImages {
		errToSend := api.NewError(fmt.Sprintf("n must be at most %d, got %d", maxImages, n), fasthttp.StatusBadRequest, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	data := make([]api.ImageData, n)
	for i := range data {
		data[i] = api.ImageData{B64JSON: syntheticImageData}
	}
	size := req.Size
	if size == "" {
		size = "1x1"
	}
	outFmt := req.OutputFormat
	if outFmt == "" {
		outFmt = "png"
	}
	resp := api.ImagesGenerationsResponse{
		Created:      ctx.Time().Unix(),
		Data:         data,
		OutputFormat: outFmt,
		Size:         size,
	}
	out, err := json.Marshal(resp)
	if err != nil {
		c.logger.Error(err, "failed to marshal images generations response")
		errToSend := api.NewError("Response body creation failed, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	c.addResponseHeaders(ctx, c.getRequestID(ctx))
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(out)
}

// HandleGetAdminConfig http handler for GET /admin/config — returns the full configuration.
func (c *Communication) HandleGetAdminConfig(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.TRACE).Info("Get admin config request received")
	c.writeAdminConfigResponse(ctx)
}

// HandlePostAdminConfig http handler for POST /admin/config — updates the
// admin-configurable subset of fields.
func (c *Communication) HandlePostAdminConfig(ctx *fasthttp.RequestCtx) {
	c.logger.V(logging.INFO).Info("Update admin config request received")

	for _, rank := range c.served() {
		if err := rank.runtime.ApplyConfigUpdate(ctx.Request.Body()); err != nil {
			errToSend := api.NewError(err.Error(), fasthttp.StatusBadRequest, nil)
			c.sendError(ctx, &errToSend, false)
			return
		}
	}
	c.writeAdminConfigResponse(ctx)
}

func (c *Communication) writeAdminConfigResponse(ctx *fasthttp.RequestCtx) {
	data, err := c.runtime.Config().MarshalCleaned()
	if err != nil {
		c.logger.Error(err, "failed to marshal admin config response")
		errToSend := api.NewError("Failed to marshal admin config response, "+err.Error(), fasthttp.StatusInternalServerError, nil)
		c.sendError(ctx, &errToSend, false)
		return
	}
	ctx.Response.Header.SetContentType("application/json")
	ctx.Response.Header.SetStatusCode(fasthttp.StatusOK)
	ctx.Response.SetBody(data)
}
