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
	"mime"

	"github.com/buaazp/fasthttprouter"
	"github.com/valyala/fasthttp"
	"google.golang.org/grpc"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
)

// matchedStopNull is the literal JSON null sglang reports in matched_stop
// until stop-sequence matching is simulated: no request can match a stop
// condition today, since none is implemented.
var matchedStopNull = json.RawMessage("null")

// objectError is the value of the "object" field of an sglang error body.
const objectError = "error"

// BindHTTP registers the sglang-specific HTTP routes on r, on top of the common
// routes comm's own HTTP server already registers. sglang's other native routes
// (/get_model_info, /get_server_info, /flush_cache, /ready) are not
// simulated. Readiness is therefore probed at the core's /health/ready,
// not at sglang's /ready.
func (Engine) BindHTTP(r *fasthttprouter.Router, comm *communication.Communication) {
	r.POST(generateRoute, handleGenerate(comm))
	handle := comm.DecisionHandler(newSystemOneProtocol, writeSystemOneParseError)
	r.POST("/v1/systemone", func(ctx *fasthttp.RequestCtx) {
		mediaType, _, err := mime.ParseMediaType(string(ctx.Request.Header.ContentType()))
		if err != nil || mediaType != "application/json" {
			writeSystemOneParseError(ctx, &SGLangSystemOneSchemaError{
				Type: "value_error", Loc: []any{"header", "content-type"},
				Msg: "Unsupported Media Type: Only 'application/json' is allowed",
			})
			return
		}
		handle(ctx)
	})
	decisions := comm.DecisionHandler(newDecisionsProtocol, nil)
	r.POST("/v1/decisions", func(ctx *fasthttp.RequestCtx) {
		mediaType, _, err := mime.ParseMediaType(string(ctx.Request.Header.ContentType()))
		if err != nil || mediaType != "application/json" {
			apiErr := api.NewError("Unsupported Media Type: Only 'application/json' is allowed",
				fasthttp.StatusBadRequest, nil)
			body, _ := json.Marshal(Engine{}.ErrorBody(apiErr, api.ErrorRouteDefault))
			ctx.SetStatusCode(fasthttp.StatusBadRequest)
			ctx.SetContentType("application/json")
			ctx.SetBody(body)
			return
		}
		decisions(ctx)
	})
}

func writeSystemOneParseError(ctx *fasthttp.RequestCtx, err error) bool {
	var schemaErr *SGLangSystemOneSchemaError
	if !errors.As(err, &schemaErr) {
		return false
	}
	body, _ := json.Marshal(struct {
		Detail []*SGLangSystemOneSchemaError `json:"detail"`
	}{Detail: []*SGLangSystemOneSchemaError{schemaErr}})
	ctx.SetStatusCode(fasthttp.StatusUnprocessableEntity)
	ctx.SetContentType("application/json")
	ctx.SetBody(body)
	return true
}

// BindGRPC reports that this engine has no gRPC surface: sglang has no
// equivalent of vLLM's gRPC engine service, so no gRPC listener is opened and
// the port serves HTTP alone.
func (Engine) BindGRPC(*grpc.Server, *communication.Communication) bool { return false }

// errorBody is sglang's error object: the same fields vLLM puts inside its
// "error" envelope, plus the "object" tag that names them an error.
type errorBody struct {
	Object string `json:"object"`
	api.Error
}

// wrappedErrorBody nests an error under an "error" key, the way sglang frames a
// streaming error frame and everything it answers on the Responses API.
type wrappedErrorBody[T any] struct {
	Error T `json:"error"`
}

// responsesErrorType is the error type sglang reports on the Responses API,
// whatever the status: its errors there are built by one helper that spells the
// type this way and does not vary it.
const responsesErrorType = "invalid_request_error"

// The types sglang gives a 503 on the OpenAI-shaped routes: the status code in a
// whole-response body, the status name in a streaming frame.
const (
	unavailableErrorType       = "503"
	unavailableStreamErrorType = "SERVICE_UNAVAILABLE"
)

// ErrorBody frames err the way sglang does on a route of this family. No two
// families agree: the OpenAI-shaped routes put the error's fields at the top
// level, the Responses API nests them under an "error" key and spells every type
// the same way, the Messages API answers in the Anthropic envelope, and
// /generate is framed by generateErrorBody.
func (Engine) ErrorBody(err api.Error, route api.ErrorRoute) any {
	switch route {
	case api.ErrorRouteMessages:
		return messagesErrorBody(err)
	case api.ErrorRouteResponses:
		err.Type = responsesErrorType
		return wrappedErrorBody[api.Error]{Error: err}
	case api.ErrorRouteNative:
		return generateErrorBody(err)
	default:
		if err.Code == fasthttp.StatusServiceUnavailable {
			err.Type = unavailableErrorType
		}
		return errorBody{Object: objectError, Error: err}
	}
}

// StreamErrorBody frames a streaming error frame, which sglang wraps under an
// "error" key on the routes whose whole-response bodies it does not wrap. The
// Responses API keeps the error's own type here, unlike the whole-response body
// above, and the Messages API frames a frame the way it frames a body.
func (Engine) StreamErrorBody(err api.Error, route api.ErrorRoute) any {
	switch route {
	case api.ErrorRouteMessages:
		return messagesErrorBody(err)
	case api.ErrorRouteResponses:
		return wrappedErrorBody[api.Error]{Error: err}
	case api.ErrorRouteNative:
		return generateStreamErrorBody(err)
	default:
		if err.Code == fasthttp.StatusServiceUnavailable {
			err.Type = unavailableStreamErrorType
		}
		return wrappedErrorBody[errorBody]{Error: errorBody{Object: objectError, Error: err}}
	}
}

// messagesErrorTypes maps an HTTP status to the error type sglang reports for it
// on /v1/messages. The vocabulary is Anthropic's own, so that a client parsing
// the response into its typed error classes recognizes it; a status that is not
// listed is reported as a plain API error.
var messagesErrorTypes = map[int]string{
	fasthttp.StatusBadRequest:            "invalid_request_error",
	fasthttp.StatusUnauthorized:          "authentication_error",
	fasthttp.StatusForbidden:             "permission_error",
	fasthttp.StatusNotFound:              "not_found_error",
	fasthttp.StatusRequestTimeout:        "request_timeout_error",
	fasthttp.StatusRequestEntityTooLarge: "request_too_large",
	fasthttp.StatusUnprocessableEntity:   "invalid_request_error",
	fasthttp.StatusTooManyRequests:       "rate_limit_error",
	fasthttp.StatusServiceUnavailable:    "overloaded_error",
}

// messagesAPIError is the error type of a status the map above does not name.
const messagesAPIError = "api_error"

// messagesServerErrorMessage replaces the message of a server error, which
// sglang never lets through on this route.
const messagesServerErrorMessage = "Internal server error"

// DecorateChatChoice sets matched_stop to null: sglang reports it on every
// chat-completion choice, but no request can match a stop condition today,
// since stop-sequence matching is not simulated. It also keeps the index on
// each tool call, which sglang sends on non-streamed tool calls.
func (Engine) DecorateChatChoice(choice api.ChatRespChoice) api.ChatRespChoice {
	choice.MatchedStop = matchedStopNull
	return api.KeepToolCallIndexes(choice)
}

// DecorateChatChunkChoice is DecorateChatChoice's streaming-chunk counterpart.
func (Engine) DecorateChatChunkChoice(choice api.ChatRespChunkChoice) api.ChatRespChunkChoice {
	choice.MatchedStop = matchedStopNull
	return choice
}

func (Engine) AcceptsEchoOnly() bool { return false }

// EmptyModelNotFound is true for the Responses API, whose model check in
// sglang skips only a missing or null model.
func (Engine) EmptyModelNotFound(route api.ErrorRoute) bool {
	return route == api.ErrorRouteResponses
}

// ReadsRequestIDHeader is false: sglang does not read X-Request-Id.
func (Engine) ReadsRequestIDHeader(api.ErrorRoute) bool { return false }

// QueueFullStatus is 503, the status sglang's scheduler aborts a request with
// when --max-queued-requests is reached.
func (Engine) QueueFullStatus() int { return fasthttp.StatusServiceUnavailable }

// QueuesKVTransfer is false: sglang keeps a transferring request in a queue of
// its own, which neither num_queue_reqs nor --max-queued-requests counts.
func (Engine) QueuesKVTransfer() bool { return false }

// StreamErrorInBand is true for a 503 on the chat and text completion routes:
// sglang answers a streaming request its scheduler aborted with a 200 whose
// only frame is the error. /generate also answers a request it rejects for its
// content that way.
func (Engine) StreamErrorInBand(err api.Error, route api.ErrorRoute) bool {
	if route == api.ErrorRouteNative {
		return err.Code == fasthttp.StatusBadRequest || err.Code == fasthttp.StatusServiceUnavailable
	}
	return route == api.ErrorRouteDefault && err.Code == fasthttp.StatusServiceUnavailable
}

// ChatToolCallsFinishReason is tool_calls whether or not tool_choice names
// the function: sglang treats a named tool_choice like required.
func (Engine) ChatToolCallsFinishReason(bool) string { return common.ToolsFinishReason }

// ChatToolCallsEmptyString is true: sglang never sends null content in a chat
// completion that is not streamed.
func (Engine) ChatToolCallsEmptyString(bool) bool { return true }

// KeepsCutNamedToolCall is false: sglang parses a call to the function named in
// tool_choice out of a JSON list, as for required, which a cut leaves unclosed.
func (Engine) KeepsCutNamedToolCall() bool { return false }

// DecorateTextChoice sets matched_stop to null, the same way DecorateChatChoice
// does for chat completions.
func (Engine) DecorateTextChoice(choice api.TextRespChoice) api.TextRespChoice {
	choice.MatchedStop = matchedStopNull
	return choice
}

// DecorateMessagesCountTokens adds no fields: sglang answers input_tokens alone.
func (Engine) DecorateMessagesCountTokens(resp api.MessagesCountTokensResponse) api.MessagesCountTokensResponse {
	return resp
}

// DecorateMessagesDeltaUsage adds no fields: sglang's message_delta usage has
// output_tokens alone.
func (Engine) DecorateMessagesDeltaUsage(usage api.MessagesStreamUsage, _ api.MessagesUsage) api.MessagesStreamUsage {
	return usage
}

// DecorateTokenizeResponse adds no fields: sglang's /tokenize has no
// return_token_strs.
func (Engine) DecorateTokenizeResponse(resp api.TokenizeResponse, _ api.TokenizeRequest, _ []string) api.TokenizeResponse {
	return resp
}

// ReasoningFieldName reports "reasoning_content", the field sglang emits an
// assistant message's reasoning prefix under.
func (Engine) ReasoningFieldName() string { return api.ReasoningContentField }

// DataParallelRankLabel reports "dp_rank", the label sglang puts the
// data-parallel rank of each series under.
func (Engine) DataParallelRankLabel() string { return "dp_rank" }

// DataParallelRankRoutes lists the routes on which sglang reads a rank.
func (Engine) DataParallelRankRoutes() []string {
	return []string{"/v1/chat/completions", "/v1/completions", "/v1/responses", generateRoute}
}

// DataParallelRank reads the rank header on the OpenAI routes. /generate does
// not read that header.
func (Engine) DataParallelRank(route string, req *fasthttp.Request, cfg *common.Configuration) (*int, *api.Error) {
	if route == generateRoute {
		return generateDataParallelRank(req, cfg), nil
	}
	return communication.RankFromHeader(req, cfg.DPSize)
}

// ChatReasoningUsage is true: sglang puts the reasoning-token count in every
// chat-completion usage.
func (Engine) ChatReasoningUsage() bool { return true }

// ChatReturnTokenIDs is false: sglang's chat completions return token ids in a
// different layout from vLLM's, which the simulator does not model.
func (Engine) ChatReturnTokenIDs() bool { return false }

// ForwardedPromptTokenIDs is false: sglang's chat completions have no
// kv_transfer_params, so they always render the messages.
func (Engine) ForwardedPromptTokenIDs(*common.Configuration) bool { return false }

// messagesErrorBody puts the error in the Anthropic envelope, with the type
// mapped to Anthropic's vocabulary and a server error's message replaced.
func messagesErrorBody(err api.Error) any {
	errorType, named := messagesErrorTypes[err.Code]
	if !named {
		errorType = messagesAPIError
	}
	message := err.Message
	if err.Code >= fasthttp.StatusInternalServerError {
		message = messagesServerErrorMessage
	}
	return api.NewMessagesErrorResponse(errorType, message)
}
