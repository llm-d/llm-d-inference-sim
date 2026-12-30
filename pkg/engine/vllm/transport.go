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
	"github.com/buaazp/fasthttprouter"
	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"github.com/valyala/fasthttp"
	"google.golang.org/grpc"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
)

// BindHTTP registers the vLLM-specific HTTP routes on r, on top of the
// common routes comm's own HTTP server already registers.
func (Engine) BindHTTP(r *fasthttprouter.Router, comm *communication.Communication) {
	r.POST("/v1/systemone", comm.DecisionHandler(NewSystemOneProtocol, nil))
	r.POST("/v1/decisions", comm.DecisionHandler(NewDecisionsProtocol, nil))
	r.POST("/inference/v1/generate", comm.HandleGenerate)
	r.POST("/v1/chat/completions/render", comm.HandleChatCompletionsRender)
	r.POST("/v1/completions/render", comm.HandleTextCompletionsRender)
	// vLLM versions that predate the Responses and Messages render endpoints do not serve them
	if !comm.Config().EnableLegacyRender {
		r.POST("/v1/responses/render", comm.HandleResponsesRender)
		r.POST("/v1/messages/render", comm.HandleMessagesRender)
	}
	r.POST("/v1/chat/completions/derender", comm.HandleChatCompletionsDerender)
	r.POST("/v1/completions/derender", comm.HandleTextCompletionsDerender)
	r.POST("/v1/load_lora_adapter", comm.HandleLoadLora)
	r.POST("/v1/unload_lora_adapter", comm.HandleUnloadLora)
	r.POST("/detokenize", comm.HandleDetokenize)
	// emulates vLLM's Mooncake bootstrap endpoint on the prefill pod; the routing sidecar queries it to resolve remote engine ids
	r.GET("/query", comm.HandleMooncakeQuery)
	r.POST("/sleep", comm.HandleSleep)
	r.POST("/wake_up", comm.HandleWakeUp)
	r.GET("/is_sleeping", comm.HandleIsSleeping)
}

// BindGRPC registers comm as the vLLM gRPC engine service on server.
func (Engine) BindGRPC(server *grpc.Server, comm *communication.Communication) bool {
	pb.RegisterVllmEngineServer(server, comm)
	vllmpb.RegisterInferenceServer(server, communication.NewInferenceServer(comm))
	return true
}

// ErrorBody frames err the way vLLM does: wrapped under an "error" key as the
// OpenAI API specifies, on every route but the Messages API's. There vLLM
// answers in the Anthropic envelope, with the error type translated from the
// status code into Anthropic's vocabulary.
func (Engine) ErrorBody(err api.Error, route api.ErrorRoute) any {
	if route == api.ErrorRouteMessages {
		return api.NewMessagesErrorResponse(messagesErrorType(err.Code), err.Message)
	}
	return api.ErrorResponse{Error: err}
}

// messagesErrorTypes is vLLM's status-to-type table for the Messages API
// (translate_error_type in vllm/entrypoints/anthropic/protocol.py).
var messagesErrorTypes = map[int]string{
	fasthttp.StatusBadRequest:            "invalid_request_error",
	fasthttp.StatusUnauthorized:          "authentication_error",
	fasthttp.StatusForbidden:             "permission_error",
	fasthttp.StatusNotFound:              "not_found_error",
	fasthttp.StatusRequestEntityTooLarge: "request_too_large",
	fasthttp.StatusTooManyRequests:       "rate_limit_error",
	fasthttp.StatusServiceUnavailable:    "overloaded_error",
}

// messagesErrorType is the Messages API error type vLLM reports for a status:
// the table's entry, else api_error for a server error and invalid_request_error
// for any other status.
func messagesErrorType(code int) string {
	if t, ok := messagesErrorTypes[code]; ok {
		return t
	}
	if code >= fasthttp.StatusInternalServerError {
		return "api_error"
	}
	return "invalid_request_error"
}

// StreamErrorBody frames a streaming error frame the same way ErrorBody does:
// vLLM sends one shape in both cases.
func (e Engine) StreamErrorBody(err api.Error, route api.ErrorRoute) any {
	return e.ErrorBody(err, route)
}

// DecorateChatChoice adds no fields: vLLM has no equivalent of sglang's
// matched_stop.
func (Engine) DecorateChatChoice(choice api.ChatRespChoice) api.ChatRespChoice { return choice }

// ReasoningFieldName reports "reasoning", the field vLLM emits an assistant
// message's reasoning prefix under. vLLM does not also emit the deprecated
// "reasoning_content" alongside it.
func (Engine) ReasoningFieldName() string { return api.ReasoningField }

// DataParallelRankLabel reports "engine", the label vLLM puts the engine
// index of each series under.
func (Engine) DataParallelRankLabel() string { return "engine" }

// LoadMetrics lists the metrics of vLLM's Rust frontend, without the two that
// need --enable-logging-iteration-details.
func (Engine) LoadMetrics() []communication.LoadMetric {
	return []communication.LoadMetric{
		{Name: "num_requests_running", Gauge: VLLMReqRunningMetricName},
		{Name: "num_requests_waiting", Gauge: VLLMReqWaitingMetricName},
		{Name: "kv_cache_usage_perc", Gauge: VLLMKVCacheUsageMetricName, Ratio: true},
	}
}

// DataParallelRankRoutes lists the routes on which vLLM's Rust frontend reads
// the rank header: generation, decisions and render.
func (Engine) DataParallelRankRoutes() []string {
	return []string{
		"/v1/chat/completions",
		"/v1/completions",
		"/v1/responses",
		"/v1/messages",
		"/v1/messages/count_tokens",
		"/v1/decisions",
		"/v1/systemone",
		"/inference/v1/generate",
		"/v1/chat/completions/render",
		"/v1/completions/render",
		"/v1/responses/render",
		"/v1/messages/render",
	}
}

// DataParallelRank reads the rank header, whatever the route.
func (Engine) DataParallelRank(_ string, req *fasthttp.Request, cfg *common.Configuration) (*int, *api.Error) {
	return communication.RankFromHeader(req, cfg.DPSize)
}

// ChatReasoningUsage is false: vLLM puts the reasoning-token count in a
// chat-completion usage only under --enable-reasoning-parser.
func (Engine) ChatReasoningUsage() bool { return false }

// ChatReturnTokenIDs is true: vLLM's chat completions honor return_token_ids,
// with the prompt ids at the top level and the output ids on each choice.
func (Engine) ChatReturnTokenIDs() bool { return true }

// ForwardedPromptTokenIDs follows --enable-prompt-token-ids: with it, vLLM
// uses a chat completion's kv_transfer_params.prompt_token_ids as the prompt,
// without rendering the messages.
func (Engine) ForwardedPromptTokenIDs(cfg *common.Configuration) bool {
	return cfg.EnablePromptTokenIDs
}

// DecorateChatChunkChoice adds no fields: vLLM has no equivalent of sglang's
// matched_stop.
func (Engine) DecorateChatChunkChoice(choice api.ChatRespChunkChoice) api.ChatRespChunkChoice {
	return choice
}

func (Engine) AcceptsEchoOnly() bool { return true }

// EmptyModelNotFound is false: vLLM serves an empty model as the served model.
func (Engine) EmptyModelNotFound(api.ErrorRoute) bool { return false }

// ReadsRequestIDHeader is false only for the Responses API, whose ID vLLM takes
// from the request_id body field.
func (Engine) ReadsRequestIDHeader(route api.ErrorRoute) bool {
	return route != api.ErrorRouteResponses
}

// QueueFullStatus is 429. vLLM has no waiting-queue limit, so the status is the
// simulator's own.
func (Engine) QueueFullStatus() int { return fasthttp.StatusTooManyRequests }

// QueuesKVTransfer is true: vLLM's scheduler counts a request in
// WAITING_FOR_REMOTE_KVS as waiting, and it takes no running slot.
func (Engine) QueuesKVTransfer() bool { return true }

// StreamErrorInBand is false: a streaming request that fails before producing
// content gets the error's own status.
func (Engine) StreamErrorInBand(api.Error, api.ErrorRoute) bool { return false }

// ChatToolCallsFinishReason is stop for a call to the function named in
// tool_choice, as in vLLM's resolve_finish_reason, and tool_calls otherwise.
func (Engine) ChatToolCallsFinishReason(named bool) string {
	if named {
		return common.StopFinishReason
	}
	return common.ToolsFinishReason
}

// KeepsCutNamedToolCall is true: vLLM's Parser._extract_tool_calls takes the text
// generated for the function named in tool_choice as its arguments, unparsed.
func (Engine) KeepsCutNamedToolCall() bool { return true }

// DecorateTextChoice adds no fields: vLLM has no equivalent of sglang's
// matched_stop.
func (Engine) DecorateTextChoice(choice api.TextRespChoice) api.TextRespChoice { return choice }

// DecorateMessagesCountTokens adds context_management, which vLLM reports with
// the same count as input_tokens.
func (Engine) DecorateMessagesCountTokens(resp api.MessagesCountTokensResponse) api.MessagesCountTokensResponse {
	resp.ContextManagement = &api.MessagesContextManagement{OriginalInputTokens: resp.InputTokens}
	return resp
}

// DecorateMessagesDeltaUsage adds the input fields: vLLM sends the full usage
// in message_delta.
func (Engine) DecorateMessagesDeltaUsage(usage api.MessagesStreamUsage, full api.MessagesUsage) api.MessagesStreamUsage {
	usage.InputTokens = &full.InputTokens
	usage.CacheCreationInputTokens = &full.CacheCreationInputTokens
	usage.CacheReadInputTokens = &full.CacheReadInputTokens
	return usage
}

// DecorateTokenizeResponse adds token_strs when the request sets
// return_token_strs, as vLLM does.
func (Engine) DecorateTokenizeResponse(resp api.TokenizeResponse, req api.TokenizeRequest, tokenStrs []string) api.TokenizeResponse {
	if req.ReturnTokenStrs {
		resp.TokenStrs = tokenStrs
	}
	return resp
}
