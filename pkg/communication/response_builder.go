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

package communication

import (
	"encoding/json"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// sseChunk knows how to format itself as SSE wire bytes.
type sseChunk interface {
	SSEBytes() ([]byte, error)
}

// jsonDataChunk formats its value as "data: <json>\n\n".
type jsonDataChunk struct{ data any }

func (j *jsonDataChunk) SSEBytes() ([]byte, error) {
	b, err := json.Marshal(j.data)
	if err != nil {
		return nil, err
	}
	return []byte(api.SSEDataPrefix + string(b) + "\n\n"), nil
}

// namedEventChunk formats its value as "event: <name>\ndata: <json>\n\n".
type namedEventChunk struct {
	names []string
	data  []any
}

func (e *namedEventChunk) SSEBytes() ([]byte, error) {
	var result strings.Builder
	for i, data := range e.data {
		b, err := json.Marshal(data)
		if err != nil {
			return nil, err
		}
		result.WriteString("event: ")
		result.WriteString(e.names[i])
		result.WriteString("\ndata: ")
		result.Write(b)
		result.WriteString("\n\n")
	}
	return []byte(result.String()), nil
}

// syntheticImageData is a base64-encoded 1×1 transparent PNG used as the
// synthetic image payload sent in the image chunk after the token stream.
const syntheticImageData = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

// syntheticWAVData is re-exported from api.SyntheticWAVData for use inside
// the communication package without introducing a cross-package import cycle.
const syntheticWAVData = api.SyntheticWAVData

// doneMarker emits the SSE stream terminator "data: [DONE]\n\n".
type doneMarker struct{}

func (*doneMarker) SSEBytes() ([]byte, error) {
	return []byte(api.SSEDataPrefix + api.SSEDoneMarker + "\n\n"), nil
}

// responseBuilder is the HTTP streaming builder interface.
type responseBuilder interface {
	createResponse(respCtxPerChoice []endpoint.ResponseContext, tokens []api.Tokenized) any
	createUsageChunk(respCtxPerChoice []endpoint.ResponseContext) sseChunk
	createChunk(respCtx endpoint.ResponseContext, tokens *api.Tokenized, tool *api.ToolCall,
		role string, finishReason *string, choiceIdx int) sseChunk
	createInitialChunk(respCtx endpoint.ResponseContext) sseChunk
	createFirstChunk(respCtx endpoint.ResponseContext, choiceIdx int) sseChunk
	createLastChunk(respCtx endpoint.ResponseContext, finishReason string, choiceIdx int) sseChunk
	createDoneChunk() sseChunk
	// createErrorChunk frames body as the stream's error event. The body itself
	// is built from the active engine's error format, not here.
	createErrorChunk(body any) sseChunk
	createRenderResponse(tokens [][]uint32, features *api.RenderMMFeatures) any
	// sendFinishReasonWithTokens returns true if the builder wants the finish
	// reason included in the last tokens chunk rather than a separate empty chunk.
	sendFinishReasonWithTokens() bool
	// createImageChunk returns a synthetic image SSE frame for the given choice
	// to be emitted after the token stream, or nil if this builder does not
	// support image chunks.
	createImageChunk(respCtx endpoint.ResponseContext, choiceIdx int) sseChunk
}

// aggregateUsage combines per-choice usages. Completion tokens are always
// summed across all choices. For prompt tokens, the aggregation depends on
// whether choices share the same prompt (n parameter — same request ID) or
// have different prompts (array-prompt text completions — different request
// IDs). When all choices share the same request ID, prompt tokens are counted
// once; otherwise they are summed.
// Callers must ensure every slot is populated — by the time we reach here, every
// non-error response has carried a non-nil RespCtx, so any nil slot is a bug and
// a nil deref here is the right signal.
func aggregateUsage(respCtxPerChoice []endpoint.ResponseContext) *api.Usage {
	if len(respCtxPerChoice) == 1 {
		return respCtxPerChoice[0].UsageData()
	}
	agg := &api.Usage{}
	// Track which request IDs we've already counted prompt tokens for.
	// With the n parameter, multiple choices share the same request ID and
	// prompt tokens should be counted once per unique ID. With array-prompt
	// text completions each prompt has a distinct ID, so prompt tokens are
	// summed across prompts. This handles the combined case (array + n)
	// correctly: prompt tokens are counted once per prompt, not once per choice.
	seenIDs := make(map[string]bool)
	for _, rc := range respCtxPerChoice {
		u := rc.UsageData()
		agg.CompletionTokens += u.CompletionTokens
		id := rc.RequestContext().Request().GetRequestID()
		if !seenIDs[id] {
			seenIDs[id] = true
			agg.PromptTokens += u.PromptTokens
			if details := u.PromptTokensDetails; details != nil {
				if agg.PromptTokensDetails == nil {
					agg.PromptTokensDetails = &api.PromptTokensDetails{}
				}
				agg.PromptTokensDetails.CachedTokens += details.CachedTokens
			}
		}
	}
	agg.TotalTokens = agg.PromptTokens + agg.CompletionTokens
	return agg
}

func aggregateChatUsage(respCtxPerChoice []endpoint.ResponseContext, includeReasoningUsage bool) *api.Usage {
	usage := aggregateUsage(respCtxPerChoice)
	if !includeReasoningUsage {
		return usage
	}
	details := &api.CompletionTokensDetails{}
	for _, rc := range respCtxPerChoice {
		count := rc.ReasoningTokenCount()
		if tokens := rc.ResponseTokens(); tokens != nil && count > len(tokens.Strings) {
			count = len(tokens.Strings)
		}
		details.ReasoningTokens += count
	}
	usage.CompletionTokensDetails = details
	return usage
}

// baseRespBuilder provides default no-op and nil implementations for the
// responseBuilder interface. Embed it in concrete builders to avoid repeating
// shared boilerplate; override only what differs.
type baseRespBuilder struct{}

// requestedPromptTokenIDs returns the prompt token ids to send, or nil unless the request set
// return_token_ids. Chat completions go through chatComplHTTPRespBuilder.promptTokenIDs instead.
func requestedPromptTokenIDs(respCtx endpoint.ResponseContext) []uint32 {
	req := respCtx.RequestContext().Request()
	if !req.GetReturnTokenIDs() || req.TokenizedPrompt() == nil {
		return nil
	}
	return req.TokenizedPrompt().Tokens
}

// requestedMMMetadata returns the prompt's multimodal placeholder ranges and hashes when
// return_token_ids is set and the prompt carries multimodal features.
func requestedMMMetadata(respCtx endpoint.ResponseContext) (map[string][]api.RenderPlaceholder, map[string][]string) {
	req := respCtx.RequestContext().Request()
	if !req.GetReturnTokenIDs() {
		return nil, nil
	}
	features := req.MMFeatures()
	if features == nil {
		return nil, nil
	}
	var placeholders map[string][]api.RenderPlaceholder
	if len(features.MMPlaceholders) > 0 {
		placeholders = features.MMPlaceholders
	}
	var hashes map[string][]string
	if len(features.MMHashes) > 0 {
		hashes = features.MMHashes
	}
	return placeholders, hashes
}

// requestedOutputTokenIDs returns tokens' ids to send, or nil unless the request set
// return_token_ids. Chat completions go through chatComplHTTPRespBuilder.outputTokenIDs instead.
func requestedOutputTokenIDs(respCtx endpoint.ResponseContext, tokens *api.Tokenized) []uint32 {
	if tokens == nil || !respCtx.RequestContext().Request().GetReturnTokenIDs() {
		return nil
	}
	return tokens.Tokens
}

func (*baseRespBuilder) createInitialChunk(_ endpoint.ResponseContext) sseChunk      { return nil }
func (*baseRespBuilder) createFirstChunk(_ endpoint.ResponseContext, _ int) sseChunk { return nil }
func (*baseRespBuilder) createDoneChunk() sseChunk                                   { return &doneMarker{} }
func (*baseRespBuilder) createErrorChunk(body any) sseChunk                          { return &jsonDataChunk{data: body} }
func (*baseRespBuilder) sendFinishReasonWithTokens() bool                            { return false }
func (*baseRespBuilder) createImageChunk(_ endpoint.ResponseContext, _ int) sseChunk { return nil }
func (*baseRespBuilder) createRenderResponse(_ [][]uint32, _ *api.RenderMMFeatures) any {
	panic("createRenderResponse not supported for this response builder")
}

type textComplHTTPRespBuilder struct {
	baseRespBuilder
	transport Transport
	// per-choice position and text offset of the next streamed token
	tokenPos   map[int]int
	textOffset map[int]int
	// choices whose prompt token ids were already streamed
	promptIDsSent map[int]bool
	// choices whose echoed prompt was already streamed
	echoed map[int]bool
}

// echoedPrompt returns the prompt that the request asks to prepend to the text of its choice, or an empty
// string if it does not ask for it. A prompt given as token ids is not echoed.
func echoedPrompt(respCtx endpoint.ResponseContext) string {
	req, ok := respCtx.RequestContext().Request().(*endpoint.TextCompletionsRequest)
	if !ok || !req.Echo || req.Prompt.IsTokens() {
		return ""
	}
	return req.Prompt.Text
}

func (respBuilder *textComplHTTPRespBuilder) createResponse(respCtxPerChoice []endpoint.ResponseContext,
	tokens []api.Tokenized) any {
	respCtx := respCtxPerChoice[0]
	baseResp := api.CreateBaseCompletionsResponse(
		time.Now().Unix(), respCtx.DisplayModel(), aggregateUsage(respCtxPerChoice), respCtx.RequestID(), respCtx.PrefillKVParams())

	choices := make([]api.TextRespChoice, len(tokens))
	for i, t := range tokens {
		choiceCtx := respCtxPerChoice[i]
		baseChoice := api.CreateBaseResponseChoice(i, choiceCtx.FinishReason())
		respText := echoedPrompt(choiceCtx) + strings.Join(t.Strings, "")
		choice := respBuilder.transport.DecorateTextChoice(api.CreateTextRespChoice(baseChoice, respText))
		choice.PromptTokenIDs = requestedPromptTokenIDs(choiceCtx)
		choice.TokenIDs = requestedOutputTokenIDs(choiceCtx, &t)

		// Generate logprobs if requested for text completion
		if choiceCtx.TopLogprobs() != nil {
			if logprobsData := common.GenerateTextLogprobs(t.Strings, *choiceCtx.TopLogprobs()); logprobsData != nil &&
				len(logprobsData.Tokens) > 0 {
				choice.Logprobs = logprobsData
			} else {
				// Set to nil if generation failed or tokens is empty
				choice.Logprobs = nil
			}
		} else {
			// Explicitly ensure logprobs is nil when not requested
			choice.Logprobs = nil
		}
		choices[i] = choice
	}

	baseResp.Object = api.TextCompletionObject
	return api.CreateTextCompletionsResponse(baseResp, choices)
}

func (respBuilder *textComplHTTPRespBuilder) createUsageChunk(respCtxPerChoice []endpoint.ResponseContext) sseChunk {
	respCtx := respCtxPerChoice[0]
	if !respCtx.SendUsageData() {
		return nil
	}
	baseChunk := api.CreateBaseCompletionsResponse(
		respCtx.CreationTime(), respCtx.DisplayModel(), aggregateUsage(respCtxPerChoice), respCtx.RequestID(), nil)
	baseChunk.Object = api.TextCompletionObject
	return &jsonDataChunk{data: api.CreateTextCompletionsResponse(baseChunk, []api.TextRespChoice{})}
}

// createChunk creates and returns a CompletionsRespChunk, a single chunk of streamed completion API response,
// for text completion.
func (respBuilder *textComplHTTPRespBuilder) createChunk(respCtx endpoint.ResponseContext, tokens *api.Tokenized,
	tool *api.ToolCall, role string, finishReason *string, choiceIdx int) sseChunk {

	baseChunk := api.CreateBaseCompletionsResponse(
		respCtx.CreationTime(), respCtx.DisplayModel(), nil, respCtx.RequestID(), nil)
	baseChunk.Object = api.TextCompletionObject

	var tokensStr string
	if tokens != nil {
		tokensStr = strings.Join(tokens.Strings, "")
		if !respBuilder.echoed[choiceIdx] {
			if respBuilder.echoed == nil {
				respBuilder.echoed = make(map[int]bool)
			}
			respBuilder.echoed[choiceIdx] = true
			tokensStr = echoedPrompt(respCtx) + tokensStr
		}
	}
	choice := respBuilder.transport.DecorateTextChoice(
		api.CreateTextRespChoice(api.CreateBaseResponseChoice(choiceIdx, finishReason), tokensStr))
	choice.TokenIDs = requestedOutputTokenIDs(respCtx, tokens)
	if ids := requestedPromptTokenIDs(respCtx); ids != nil && !respBuilder.promptIDsSent[choiceIdx] {
		if respBuilder.promptIDsSent == nil {
			respBuilder.promptIDsSent = make(map[int]bool)
		}
		choice.PromptTokenIDs = ids
		respBuilder.promptIDsSent[choiceIdx] = true
	}

	// Generate logprobs if requested and tokens is not empty
	if respCtx.TopLogprobs() != nil && tokens != nil && len(tokens.Strings) > 0 {
		if respBuilder.tokenPos == nil {
			respBuilder.tokenPos = make(map[int]int)
			respBuilder.textOffset = make(map[int]int)
		}
		logprobs := &api.TextLogprobs{}
		for _, tok := range tokens.Strings {
			if lp := common.GenerateSingleTokenTextLogprobs(tok, respBuilder.tokenPos[choiceIdx], *respCtx.TopLogprobs()); lp != nil {
				logprobs.Tokens = append(logprobs.Tokens, lp.Tokens[0])
				logprobs.TokenLogprobs = append(logprobs.TokenLogprobs, lp.TokenLogprobs[0])
				logprobs.TopLogprobs = append(logprobs.TopLogprobs, lp.TopLogprobs[0])
				logprobs.TextOffset = append(logprobs.TextOffset, respBuilder.textOffset[choiceIdx])
			}
			respBuilder.tokenPos[choiceIdx]++
			respBuilder.textOffset[choiceIdx] += utf8.RuneCountInString(tok)
		}
		if len(logprobs.Tokens) > 0 {
			choice.Logprobs = logprobs
		}
	}

	return &jsonDataChunk{data: api.CreateTextCompletionsResponse(baseChunk, []api.TextRespChoice{choice})}
}

func (respBuilder *textComplHTTPRespBuilder) createLastChunk(respCtx endpoint.ResponseContext, finishReason string, choiceIdx int) sseChunk {
	if finishReason == common.CacheThresholdFinishReason {
		return nil
	}
	return respBuilder.createChunk(respCtx, nil, nil, "", &finishReason, choiceIdx)
}

// createRenderResponse builds the wire payload for /v1/completions/render: an
// array with one RenderResponse per prompt, mirroring vLLM which always
// returns an array even for a single string prompt. features is unused — the
// text endpoint never carries multimodal features.
func (*textComplHTTPRespBuilder) createRenderResponse(tokens [][]uint32,
	_ *api.RenderMMFeatures) any {
	responses := make([]api.RenderResponse, len(tokens))
	for i, t := range tokens {
		responses[i] = api.RenderResponse{TokenIDs: t}
	}
	return responses
}

var _ responseBuilder = (*textComplHTTPRespBuilder)(nil)

type chatComplHTTPRespBuilder struct {
	baseRespBuilder
	transport             Transport
	includeReasoningUsage bool
	// tokenPos counts, per choice, the tokens already streamed in this response. The
	// reasoning budget needs that count and logprobs need the position of the next
	// token, which is the same number, so one always-advancing counter serves both.
	tokenPos map[int]int
	// choices whose prompt token ids were already streamed
	promptIDsSent map[int]bool
}

// promptTokenIDs returns the prompt token ids to send, or nil unless the request set
// return_token_ids and the engine returns token ids on chat completions.
func (respBuilder *chatComplHTTPRespBuilder) promptTokenIDs(respCtx endpoint.ResponseContext) []uint32 {
	if !respBuilder.transport.ChatReturnTokenIDs() {
		return nil
	}
	return requestedPromptTokenIDs(respCtx)
}

// firstChunkPromptTokenIDs returns the prompt token ids to stream in a chunk of choiceIdx, or nil
// unless promptTokenIDs has them and no earlier chunk of that choice carried them. The role chunk
// is usually a choice's first, but a choice that cache_threshold ends before any token has none.
func (respBuilder *chatComplHTTPRespBuilder) firstChunkPromptTokenIDs(respCtx endpoint.ResponseContext,
	choiceIdx int) []uint32 {
	ids := respBuilder.promptTokenIDs(respCtx)
	if ids == nil || respBuilder.promptIDsSent[choiceIdx] {
		return nil
	}
	if respBuilder.promptIDsSent == nil {
		respBuilder.promptIDsSent = make(map[int]bool)
	}
	respBuilder.promptIDsSent[choiceIdx] = true
	return ids
}

// outputTokenIDs returns tokens' ids to send, or nil unless the request set
// return_token_ids and the engine returns token ids on chat completions.
func (respBuilder *chatComplHTTPRespBuilder) outputTokenIDs(respCtx endpoint.ResponseContext,
	tokens *api.Tokenized) []uint32 {
	if !respBuilder.transport.ChatReturnTokenIDs() {
		return nil
	}
	return requestedOutputTokenIDs(respCtx, tokens)
}

func (respBuilder *chatComplHTTPRespBuilder) createResponse(respCtxPerChoice []endpoint.ResponseContext,
	tokens []api.Tokenized) any {
	respCtx := respCtxPerChoice[0]
	baseResp := api.CreateBaseCompletionsResponse(
		time.Now().Unix(), respCtx.DisplayModel(), aggregateChatUsage(respCtxPerChoice, respBuilder.includeReasoningUsage), respCtx.RequestID(), respCtx.PrefillKVParams())
	baseResp.Object = api.ChatCompletionObject

	choices := make([]api.ChatRespChoice, len(tokens))
	for i, t := range tokens {
		choiceCtx := respCtxPerChoice[i]
		baseChoice := api.CreateBaseResponseChoice(i, respBuilder.finishReason(choiceCtx, choiceCtx.FinishReason()))

		message := api.Message{Role: api.RoleAssistant}
		allTokens := t.Strings
		if count := choiceCtx.ReasoningTokenCount(); count > 0 {
			if count > len(t.Strings) {
				count = len(t.Strings)
			}
			reasoning := strings.Join(t.Strings[:count], "")
			message.SetReasoning(respBuilder.transport.ReasoningFieldName(), reasoning)
			t.Strings = t.Strings[count:]
		}
		sendImage := choiceCtx.SendImage()
		if choiceCtx.ToolCalls() != nil {
			message.ToolCalls = completeToolCalls(choiceCtx, respBuilder.transport.KeepsCutNamedToolCall())
			if sendImage {
				message.Content = api.ChatComplContent{Structured: []api.ChatComplContentBlock{
					{Type: "image_url", ImageURL: &api.ChatComplURLBlock{Url: "data:image/png;base64," + syntheticImageData}},
				}}
			}
		} else {
			respText := strings.Join(t.Strings, "")
			if sendImage {
				message.Content = api.ChatComplContent{Structured: []api.ChatComplContentBlock{
					{Type: "text", Text: respText},
					{Type: "image_url", ImageURL: &api.ChatComplURLBlock{Url: "data:image/png;base64," + syntheticImageData}},
				}}
			} else {
				message.Content = api.ChatComplContent{Raw: respText}
			}
			if choiceCtx.HasAudioOutput() {
				// The audio payload is synthetic and fixed-size; it does not consume
				// any of the max_completion_tokens budget, which governs respText only.
				message.Audio = buildSyntheticAudio(choiceCtx.RequestID(), respText)
			}
		}

		choice := respBuilder.transport.DecorateChatChoice(api.CreateChatRespChoice(baseChoice, message))
		choice.TokenIDs = respBuilder.outputTokenIDs(choiceCtx, &t)

		// Generate logprobs if requested. Positions run over the whole output, reasoning
		// included, so they stay aligned with the token indices the response reports.
		if choiceCtx.TopLogprobs() != nil && choiceCtx.ToolCalls() == nil {
			if logprobsData := common.GenerateChatLogprobs(allTokens, *choiceCtx.TopLogprobs()); logprobsData != nil &&
				len(logprobsData.Content) > 0 {
				choice.Logprobs = logprobsData
			}
		}
		choices[i] = choice
	}

	resp := api.CreateChatCompletionsResponse(baseResp, choices)
	resp.PromptTokenIDs = respBuilder.promptTokenIDs(respCtx)
	resp.ECTransferParams = respCtx.ECTransferParams()
	return resp
}

// completeToolCalls returns the tool calls of a response that is not streamed. vLLM and
// SGLang parse the calls out of the generated text once generation ends, and text that the
// token limit cut inside a call does not parse, so such a response has no tool calls. For
// tool_choice required the text is one JSON list of calls, which the limit leaves unclosed
// wherever it falls. keepsCutNamedCall keeps a cut call to the function tool_choice names,
// for an engine that does not parse it.
func completeToolCalls(respCtx endpoint.ResponseContext, keepsCutNamedCall bool) []api.ToolCall {
	toolCalls := respCtx.ToolCalls()
	toolChoice := respCtx.RequestContext().Request().GetToolChoice()
	if keepsCutNamedCall && toolChoice.GetFunction() != nil {
		return toolCalls
	}
	if finishReason := respCtx.FinishReason(); finishReason != nil && *finishReason == common.LengthFinishReason &&
		toolChoice.OfAuto.Or("") == "required" {
		return nil
	}
	if last := len(toolCalls) - 1; last >= 0 && !json.Valid([]byte(toolCalls[last].Function.Arguments)) {
		return nil
	}
	return toolCalls
}

// finishReason returns the finish reason the engine reports for finishReason,
// which differs from it only for a choice that ends in tool calls.
func (respBuilder *chatComplHTTPRespBuilder) finishReason(respCtx endpoint.ResponseContext, finishReason *string) *string {
	if finishReason == nil || *finishReason != common.ToolsFinishReason {
		return finishReason
	}
	named := respCtx.RequestContext().Request().GetToolChoice().OfFunctionToolChoice != nil
	reason := respBuilder.transport.ChatToolCallsFinishReason(named)
	return &reason
}

// buildSyntheticAudio constructs a ChatAudio value carrying the silent WAV payload.
// The audio ID is derived from the request ID so it is stable within a request.
func buildSyntheticAudio(requestID, transcript string) *api.ChatAudio {
	return &api.ChatAudio{
		ID:         "audio-" + requestID,
		Data:       syntheticWAVData,
		ExpiresAt:  time.Now().Unix() + 86400,
		Transcript: transcript,
	}
}

func (respBuilder *chatComplHTTPRespBuilder) createUsageChunk(respCtxPerChoice []endpoint.ResponseContext) sseChunk {
	respCtx := respCtxPerChoice[0]
	if !respCtx.SendUsageData() {
		return nil
	}
	baseChunk := api.CreateBaseCompletionsResponse(
		respCtx.CreationTime(), respCtx.DisplayModel(), aggregateChatUsage(respCtxPerChoice, respBuilder.includeReasoningUsage), respCtx.RequestID(), nil)
	baseChunk.Object = api.ChatCompletionChunkObject
	return &jsonDataChunk{data: api.CreateChatCompletionsResponse(baseChunk, []api.ChatRespChoice{})}
}

// createChunk creates and returns a CompletionsRespChunk, a single chunk of streamed completion
// API response, for chat completion. It sets either role, or token, or tool call info in the message.
// A configured reasoning share splits the batch at the reasoning/content boundary, emitting one SSE
// frame per half without changing usage.
func (respBuilder *chatComplHTTPRespBuilder) createChunk(respCtx endpoint.ResponseContext, tokens *api.Tokenized,
	tool *api.ToolCall, role string, finishReason *string, choiceIdx int) sseChunk {
	// Advance the counter before splitting, so both halves are numbered from where
	// the previous batch stopped. Tool-call chunks pass their argument tokens only for
	// return_token_ids; the counter feeds the reasoning split and logprobs, which tool
	// calls do not use, so they do not advance it.
	start := 0
	if tool == nil && tokens != nil && len(tokens.Strings) > 0 {
		if respBuilder.tokenPos == nil {
			respBuilder.tokenPos = make(map[int]int)
		}
		start = respBuilder.tokenPos[choiceIdx]
		respBuilder.tokenPos[choiceIdx] = start + len(tokens.Strings)
	}
	if tool == nil && tokens != nil && len(tokens.Strings) > 0 && respCtx.ReasoningTokenCount() > 0 {
		if remaining := respCtx.ReasoningTokenCount() - start; remaining > 0 {
			n := min(remaining, len(tokens.Strings))
			reasoning := respBuilder.createReasoningChunk(respCtx,
				&api.Tokenized{Tokens: tokens.Tokens[:n], Strings: tokens.Strings[:n]}, start, choiceIdx)
			if n == len(tokens.Strings) {
				return reasoning
			}
			rest := &api.Tokenized{Tokens: tokens.Tokens[n:], Strings: tokens.Strings[n:]}
			return &joinedSSEChunks{chunks: []sseChunk{
				reasoning,
				respBuilder.createContentChunk(respCtx, rest, tool, role, finishReason, start+n, choiceIdx),
			}}
		}
	}
	return respBuilder.createContentChunk(respCtx, tokens, tool, role, finishReason, start, choiceIdx)
}

// joinedSSEChunks preserves one SSE frame per reasoning or content transition.
type joinedSSEChunks struct{ chunks []sseChunk }

func (j *joinedSSEChunks) SSEBytes() ([]byte, error) {
	var result []byte
	for _, chunk := range j.chunks {
		data, err := chunk.SSEBytes()
		if err != nil {
			return nil, err
		}
		result = append(result, data...)
	}
	return result, nil
}

func (respBuilder *chatComplHTTPRespBuilder) createReasoningChunk(
	respCtx endpoint.ResponseContext, reasoningTokens *api.Tokenized, startPos, choiceIdx int) sseChunk {
	reasoning := strings.Join(reasoningTokens.Strings, "")
	base := api.CreateBaseCompletionsResponse(
		respCtx.CreationTime(), respCtx.DisplayModel(), nil, respCtx.RequestID(), nil)
	base.Object = api.ChatCompletionChunkObject
	var message api.Message
	message.SetReasoning(respBuilder.transport.ReasoningFieldName(), reasoning)
	choice := api.CreateChatRespChunkChoice(api.CreateBaseResponseChoice(choiceIdx, nil), message)
	// Reasoning tokens keep their per-token metadata: vLLM only drops logprobs for them when
	// the client suppresses reasoning, and the position counter has to advance across both
	// halves so content logprobs continue where reasoning left off.
	choice.Logprobs = respBuilder.createLogprobs(reasoningTokens.Strings, respCtx, startPos)
	choice.TokenIDs = respBuilder.outputTokenIDs(respCtx, reasoningTokens)
	return &jsonDataChunk{data: api.CreateChatCompletionsRespChunk(base,
		[]api.ChatRespChunkChoice{respBuilder.transport.DecorateChatChunkChoice(choice)})}
}

// createLogprobs builds the synthetic logprobs of one streamed chunk, numbering the tokens from
// startPos. Callers pass reasoning and content tokens alike, and the position they pass already
// accounts for everything emitted before this batch.
func (respBuilder *chatComplHTTPRespBuilder) createLogprobs(tokens []string,
	respCtx endpoint.ResponseContext, startPos int) *api.ChatLogprobs {
	if respCtx.TopLogprobs() == nil || len(tokens) == 0 {
		return nil
	}
	content := make([]api.LogprobsContent, 0, len(tokens))
	for i, tok := range tokens {
		if lp := common.GenerateSingleTokenChatLogprobs(tok, startPos+i, *respCtx.TopLogprobs()); lp != nil {
			content = append(content, *lp)
		}
	}
	if len(content) == 0 {
		return nil
	}
	return &api.ChatLogprobs{Content: content}
}

func (respBuilder *chatComplHTTPRespBuilder) createContentChunk(respCtx endpoint.ResponseContext, tokens *api.Tokenized,
	tool *api.ToolCall, role string, finishReason *string, startPos, choiceIdx int) sseChunk {
	baseChunk := api.CreateBaseCompletionsResponse(
		respCtx.CreationTime(), respCtx.DisplayModel(), nil, respCtx.RequestID(), nil)
	baseChunk.Object = api.ChatCompletionChunkObject
	chunk := api.CreateChatCompletionsRespChunk(baseChunk,
		[]api.ChatRespChunkChoice{
			respBuilder.transport.DecorateChatChunkChoice(api.CreateChatRespChunkChoice(
				api.CreateBaseResponseChoice(choiceIdx, respBuilder.finishReason(respCtx, finishReason)), api.Message{}))})

	if len(role) > 0 {
		chunk.Choices[0].Delta.Role = role
	}
	chunk.PromptTokenIDs = respBuilder.firstChunkPromptTokenIDs(respCtx, choiceIdx)
	chunk.Choices[0].TokenIDs = respBuilder.outputTokenIDs(respCtx, tokens)
	if tool != nil {
		chunk.Choices[0].Delta.ToolCalls = []api.ToolCall{*tool}
	} else if tokens != nil && len(tokens.Strings) > 0 {
		tokensStr := strings.Join(tokens.Strings, "")
		if respCtx.SendImage() {
			chunk.Choices[0].Delta.Content = api.ChatComplContent{Structured: []api.ChatComplContentBlock{
				{Type: "text", Text: tokensStr},
			}}
		} else {
			chunk.Choices[0].Delta.Content.Raw = tokensStr
		}

		// Generate logprobs if requested and token is not empty
		chunk.Choices[0].Logprobs = respBuilder.createLogprobs(tokens.Strings, respCtx, startPos)
	}

	return &jsonDataChunk{data: &chunk}
}

func (respBuilder *chatComplHTTPRespBuilder) createFirstChunk(respCtx endpoint.ResponseContext, choiceIdx int) sseChunk {
	return respBuilder.createChunk(respCtx, nil, nil, api.RoleAssistant, nil, choiceIdx)
}

func (respBuilder *chatComplHTTPRespBuilder) createLastChunk(respCtx endpoint.ResponseContext, finishReason string, choiceIdx int) sseChunk {
	if finishReason == common.ToolsFinishReason || finishReason == common.CacheThresholdFinishReason {
		return nil
	}
	return respBuilder.createChunk(respCtx, nil, nil, "", &finishReason, choiceIdx)
}

func (b *chatComplHTTPRespBuilder) createImageChunk(respCtx endpoint.ResponseContext, choiceIdx int) sseChunk {
	if respCtx == nil {
		return nil
	}
	base := api.CreateBaseCompletionsResponse(
		respCtx.CreationTime(), respCtx.DisplayModel(), nil, respCtx.RequestID(), nil)
	base.Object = api.ChatCompletionChunkObject
	return &jsonDataChunk{data: api.CreateImageModalityChunk(base, choiceIdx, syntheticImageData)}
}

// createRenderResponse builds the wire payload for /v1/chat/completions/render:
// a single RenderResponse object (not an array) carrying the tokens for the
// flattened prompt and any mm_features produced by the tokenizer.
func (*chatComplHTTPRespBuilder) createRenderResponse(tokens [][]uint32,
	features *api.RenderMMFeatures) any {
	return api.RenderResponse{TokenIDs: tokens[0], Features: features}
}

var _ responseBuilder = (*chatComplHTTPRespBuilder)(nil)

type generationGRPCRespBuilder struct{}

func (respBuilder *generationGRPCRespBuilder) createResponse(respCtxPerChoice []endpoint.ResponseContext,
	tokens []api.Tokenized) any {
	respCtx := respCtxPerChoice[0]

	var completionTokens uint32
	var outputIds []uint32
	if len(tokens) > 0 {
		completionTokens = uint32(respCtx.UsageData().CompletionTokens)
		outputIds = tokens[0].Tokens
	}

	return &pb.GenerateResponse{
		Response: &pb.GenerateResponse_Complete{
			Complete: &pb.GenerateComplete{
				OutputIds:        outputIds,
				PromptTokens:     uint32(respCtx.UsageData().PromptTokens),
				CompletionTokens: completionTokens,
				CachedTokens:     uint32(respCtx.NumberCachedPromptTokens()),
				FinishReason:     *respCtx.FinishReason(),
			},
		},
	}
}

func (respBuilder *generationGRPCRespBuilder) createChunk(respCtx endpoint.ResponseContext, tokens *api.Tokenized) any {
	return &pb.GenerateResponse{
		Response: &pb.GenerateResponse_Chunk{
			Chunk: &pb.GenerateStreamChunk{
				TokenIds:         tokens.Tokens,
				PromptTokens:     uint32(respCtx.UsageData().PromptTokens),
				CachedTokens:     uint32(respCtx.NumberCachedPromptTokens()),
				CompletionTokens: uint32(len(tokens.Tokens)),
			},
		},
	}
}

func (respBuilder *generationGRPCRespBuilder) createLastChunk(respCtx endpoint.ResponseContext) any {
	return respBuilder.createResponse([]endpoint.ResponseContext{respCtx}, nil)
}

type responsesHTTPRespBuilder struct {
	baseRespBuilder
	transport Transport
	// contains the accumulated text for the response,
	// used to populate the final chunk and usage chunk
	accumulated strings.Builder
	// number of tokens in the accumulated text, used for logprobs generation
	accumulatedTokens int
	// logprobs for the accumulated text
	accumulatedLogprobs []api.ResponsesLogprob

	// tool-call streaming state (set when ToolCalls() is non-empty)
	inToolMode      bool
	accumulatedArgs strings.Builder
	fcID            string
	callID          string
	toolName        string

	// sequenceNumber is the sequence_number of the next streamed event
	sequenceNumber int
}

func (respBuilder *responsesHTTPRespBuilder) nextSequenceNumber() int {
	n := respBuilder.sequenceNumber
	respBuilder.sequenceNumber++
	return n
}

// functionCallOutputItem builds a Responses function_call output item from an internal ToolCall.
// Internal ToolCall.ID uses the fc_ prefix; derive a matching call_ id for Praxis.
func functionCallOutputItem(tc api.ToolCall, status string) api.FunctionCallOutputItem {
	name := ""
	if tc.Function.Name != nil {
		name = *tc.Function.Name
	}
	fcID := tc.ID
	callID := strings.Replace(fcID, api.ResponsesFunctionCallIDPrefix, api.ResponsesCallIDPrefix, 1)
	if callID == fcID {
		callID = api.ResponsesCallIDPrefix + fcID
	}
	return api.FunctionCallOutputItem{
		Type:      api.ResponsesOutputFunctionCall,
		ID:        fcID,
		CallID:    callID,
		Name:      name,
		Arguments: tc.Function.Arguments,
		Status:    status,
	}
}

func responsesUsage(usage *api.Usage) *api.ResponsesUsage {
	result := &api.ResponsesUsage{
		InputTokens:  usage.PromptTokens,
		OutputTokens: usage.CompletionTokens,
		TotalTokens:  usage.TotalTokens,
	}
	if usage.PromptTokensDetails != nil {
		result.InputTokensDetails.CachedTokens = usage.PromptTokensDetails.CachedTokens
	}
	return result
}

func newResponsesResponse(respCtx endpoint.ResponseContext, createdAt int64, output []api.OutputItem,
	usage *api.ResponsesUsage, kvParams *api.KVTransferParams) *api.ResponsesResponse {
	resp := api.CreateResponsesResponse(respCtx.DisplayModel(), respCtx.RequestID(), createdAt,
		respCtx.Instructions(), output, usage, kvParams)
	if reqCtx := respCtx.RequestContext(); reqCtx != nil {
		if req, ok := reqCtx.Request().(*endpoint.ResponsesRequest); ok {
			resp.SetToolSettings(&req.ResponsesRequest)
		}
	}
	return resp
}

func (respBuilder *responsesHTTPRespBuilder) createResponse(respCtxPerChoice []endpoint.ResponseContext,
	tokens []api.Tokenized) any {
	respCtx := respCtxPerChoice[0]
	usage := respCtx.UsageData()
	status := outputItemStatus(respCtx.FinishReason())

	var output []api.OutputItem
	if toolCalls := respCtx.ToolCalls(); len(toolCalls) > 0 {
		output = make([]api.OutputItem, 0, len(toolCalls))
		for _, tc := range completeToolCalls(respCtx, respBuilder.transport.KeepsCutNamedToolCall()) {
			output = append(output, functionCallOutputItem(tc, status))
		}
	} else {
		text := strings.Join(tokens[0].Strings, "")
		outputContent := api.OutputContent{
			Type: api.ResponsesOutputText,
			Text: text,
		}
		if respCtx.TopLogprobs() != nil {
			logprobs := common.GenerateMessagesLogprobs(tokens[0].Strings, *respCtx.TopLogprobs())
			outputContent.Logprobs = &logprobs
		}
		output = []api.OutputItem{
			api.MessageOutput{
				Type:    api.ResponsesOutputMessage,
				ID:      api.ResponsesMessageIDPrefix + respCtx.RequestID(),
				Role:    api.RoleAssistant,
				Status:  status,
				Content: []api.OutputContent{outputContent},
			},
		}
	}

	resp := newResponsesResponse(respCtx, time.Now().Unix(), output, responsesUsage(usage), respCtx.PrefillKVParams())
	resp.ECTransferParams = respCtx.ECTransferParams()
	setIncompleteStatus(resp, respCtx.FinishReason())
	return resp
}

// outputItemStatus returns the status of the output item a response ends with,
// which the token limit leaves incomplete.
func outputItemStatus(finishReason *string) string {
	if finishReason != nil && *finishReason == common.LengthFinishReason {
		return api.ResponsesStatusIncomplete
	}
	return api.ResponsesStatusCompleted
}

// setIncompleteStatus marks a response cut off by the token limit as incomplete.
func setIncompleteStatus(resp *api.ResponsesResponse, finishReason *string) {
	if finishReason != nil && *finishReason == common.LengthFinishReason {
		resp.Status = api.ResponsesStatusIncomplete
		resp.IncompleteDetails = &api.ResponsesIncompleteDetails{Reason: api.ResponsesIncompleteMaxTokens}
	}
}

// createRenderResponse builds the wire payload for /v1/responses/render: a
// single RenderResponse object (not an array) carrying the tokens for the
// rendered prompt and any mm_features produced by the tokenizer.
func (*responsesHTTPRespBuilder) createRenderResponse(tokens [][]uint32,
	features *api.RenderMMFeatures) any {
	return api.RenderResponse{TokenIDs: tokens[0], Features: features}
}

func (respBuilder *responsesHTTPRespBuilder) createUsageChunk(respCtxPerChoice []endpoint.ResponseContext) sseChunk {
	respCtx := respCtxPerChoice[0]
	usage := aggregateUsage(respCtxPerChoice)
	status := outputItemStatus(respCtx.FinishReason())

	var output []api.OutputItem
	if respBuilder.inToolMode {
		output = []api.OutputItem{
			api.FunctionCallOutputItem{
				Type:      api.ResponsesOutputFunctionCall,
				ID:        respBuilder.fcID,
				CallID:    respBuilder.callID,
				Name:      respBuilder.toolName,
				Arguments: respBuilder.accumulatedArgs.String(),
				Status:    status,
			},
		}
	} else {
		text := respBuilder.accumulated.String()
		completedContent := api.OutputContent{Type: api.ResponsesOutputText, Text: text}
		if respCtx.TopLogprobs() != nil && len(respBuilder.accumulatedLogprobs) > 0 {
			logprobs := make([]api.ResponsesLogprob, len(respBuilder.accumulatedLogprobs))
			copy(logprobs, respBuilder.accumulatedLogprobs)
			completedContent.Logprobs = &logprobs
		}
		output = []api.OutputItem{
			api.MessageOutput{
				Type:    api.ResponsesOutputMessage,
				ID:      api.ResponsesMessageIDPrefix + respCtx.RequestID(),
				Role:    api.RoleAssistant,
				Status:  status,
				Content: []api.OutputContent{completedContent},
			},
		}
	}

	resp := newResponsesResponse(respCtx, respCtx.CreationTime(), output, responsesUsage(usage), respCtx.PrefillKVParams())
	resp.ECTransferParams = respCtx.ECTransferParams()
	setIncompleteStatus(resp, respCtx.FinishReason())
	eventType := api.ResponsesEventCompleted
	if resp.Status == api.ResponsesStatusIncomplete {
		eventType = api.ResponsesEventIncomplete
	}
	return &namedEventChunk{
		names: []string{eventType},
		data: []any{&api.ResponsesResponseEvent{
			Type:           eventType,
			SequenceNumber: respBuilder.nextSequenceNumber(),
			Response:       resp,
		}}}
}

func (respBuilder *responsesHTTPRespBuilder) createChunk(respCtx endpoint.ResponseContext,
	tokens *api.Tokenized, tool *api.ToolCall, role string, finishReason *string, choiceIdx int) sseChunk {
	if tool != nil {
		return respBuilder.createToolChunk(tool)
	}
	if tokens == nil || len(tokens.Strings) == 0 {
		return nil
	}
	delta := strings.Join(tokens.Strings, "")
	respBuilder.accumulated.WriteString(delta)

	itemID := api.ResponsesMessageIDPrefix + respCtx.RequestID()
	logprobs := []api.ResponsesLogprob{}
	deltaEvent := &api.ResponsesItemEvent{
		Type:           api.ResponsesEventTextDelta,
		SequenceNumber: respBuilder.nextSequenceNumber(),
		ContentIndex:   new(int),
		ItemID:         itemID,
		Delta:          delta,
		Logprobs:       &logprobs,
	}

	if respCtx.TopLogprobs() != nil {
		for _, tok := range tokens.Strings {
			lp := common.GenerateSingleTokenChatLogprobs(tok, respBuilder.accumulatedTokens, *respCtx.TopLogprobs())
			respBuilder.accumulatedTokens++
			if lp == nil {
				continue
			}
			entry := api.ResponsesLogprob{
				Token:       lp.Token,
				Logprob:     lp.Logprob,
				Bytes:       lp.Bytes,
				TopLogprobs: lp.TopLogprobs,
			}
			logprobs = append(logprobs, entry)
			respBuilder.accumulatedLogprobs = append(respBuilder.accumulatedLogprobs, entry)
		}
	} else {
		respBuilder.accumulatedTokens += len(tokens.Strings)
	}

	return &namedEventChunk{names: []string{api.ResponsesEventTextDelta}, data: []any{deltaEvent}}
}

// createToolChunk emits function_call streaming events for one argument token fragment.
// On the first fragment (tool.Function.Name != nil) it also emits output_item.added.
func (respBuilder *responsesHTTPRespBuilder) createToolChunk(tool *api.ToolCall) sseChunk {
	var names []string
	var data []any

	if tool.Function.Name != nil {
		item := functionCallOutputItem(*tool, api.ResponsesStatusInProgress)
		item.Arguments = ""
		respBuilder.fcID = item.ID
		respBuilder.callID = item.CallID
		respBuilder.toolName = item.Name
		outputItemAdded := api.ResponsesItemEvent{
			Type:           api.ResponsesEventOutputItemAdded,
			SequenceNumber: respBuilder.nextSequenceNumber(),
			Item:           item,
		}
		names = append(names, outputItemAdded.Type)
		data = append(data, outputItemAdded)
	}

	respBuilder.accumulatedArgs.WriteString(tool.Function.Arguments)
	deltaEvent := api.ResponsesItemEvent{
		Type:           api.ResponsesEventFunctionCallArgumentsDelta,
		SequenceNumber: respBuilder.nextSequenceNumber(),
		ItemID:         respBuilder.fcID,
		Delta:          tool.Function.Arguments,
	}
	names = append(names, deltaEvent.Type)
	data = append(data, deltaEvent)
	return &namedEventChunk{names: names, data: data}
}

func (respBuilder *responsesHTTPRespBuilder) createInitialChunk(respCtx endpoint.ResponseContext) sseChunk {
	resp := newResponsesResponse(respCtx, respCtx.CreationTime(), nil, nil, nil)
	resp.Status = api.ResponsesStatusInProgress
	created := api.ResponsesResponseEvent{Type: api.ResponsesEventCreated,
		SequenceNumber: respBuilder.nextSequenceNumber(), Response: resp}
	inProgress := api.ResponsesResponseEvent{Type: api.ResponsesEventInProgress,
		SequenceNumber: respBuilder.nextSequenceNumber(), Response: resp}

	return &namedEventChunk{
		names: []string{created.Type, inProgress.Type},
		data:  []any{created, inProgress},
	}
}

func (respBuilder *responsesHTTPRespBuilder) createFirstChunk(respCtx endpoint.ResponseContext, choiceIdx int) sseChunk {
	respBuilder.inToolMode = len(respCtx.ToolCalls()) > 0
	if respBuilder.inToolMode {
		// output_item.added for function_call is emitted in createToolChunk on the first arg token.
		return nil
	}

	itemID := api.ResponsesMessageIDPrefix + respCtx.RequestID()
	outputItemAdded := api.ResponsesItemEvent{
		Type:           api.ResponsesEventOutputItemAdded,
		SequenceNumber: respBuilder.nextSequenceNumber(),
		Item: api.MessageOutput{
			Type:    api.ResponsesOutputMessage,
			ID:      itemID,
			Role:    api.RoleAssistant,
			Status:  "in_progress",
			Content: []api.OutputContent{},
		},
	}
	part := api.OutputContent{Type: api.ResponsesOutputText, Text: ""}
	if respCtx.TopLogprobs() != nil {
		emptyLogprobs := []api.ResponsesLogprob{}
		part.Logprobs = &emptyLogprobs
	}
	contentPartAdded := api.ResponsesItemEvent{
		Type:           api.ResponsesEventContentPartAdded,
		SequenceNumber: respBuilder.nextSequenceNumber(),
		ContentIndex:   new(int),
		ItemID:         itemID,
		Part:           &part,
	}
	return &namedEventChunk{
		names: []string{outputItemAdded.Type, contentPartAdded.Type},
		data:  []any{outputItemAdded, contentPartAdded},
	}
}

func (respBuilder *responsesHTTPRespBuilder) createLastChunk(respCtx endpoint.ResponseContext, finishReason string, choiceIdx int) sseChunk {
	status := outputItemStatus(&finishReason)
	if respBuilder.inToolMode {
		args := respBuilder.accumulatedArgs.String()
		argsDone := api.ResponsesItemEvent{
			Type:           api.ResponsesEventFunctionCallArgumentsDone,
			SequenceNumber: respBuilder.nextSequenceNumber(),
			ItemID:         respBuilder.fcID,
			Name:           respBuilder.toolName,
			Arguments:      args,
		}
		outputItemDone := api.ResponsesItemEvent{
			Type:           api.ResponsesEventOutputItemDone,
			SequenceNumber: respBuilder.nextSequenceNumber(),
			Item: api.FunctionCallOutputItem{
				Type:      api.ResponsesOutputFunctionCall,
				ID:        respBuilder.fcID,
				CallID:    respBuilder.callID,
				Name:      respBuilder.toolName,
				Arguments: args,
				Status:    status,
			},
		}
		return &namedEventChunk{
			names: []string{argsDone.Type, outputItemDone.Type},
			data:  []any{argsDone, outputItemDone},
		}
	}

	itemID := api.ResponsesMessageIDPrefix + respCtx.RequestID()
	text := respBuilder.accumulated.String()

	emptyLogprobs := []api.ResponsesLogprob{}
	textDone := api.ResponsesItemEvent{
		Type:           api.ResponsesEventTextDone,
		SequenceNumber: respBuilder.nextSequenceNumber(),
		ContentIndex:   new(int),
		ItemID:         itemID,
		Text:           text,
		Logprobs:       &emptyLogprobs,
	}
	part := api.OutputContent{Type: api.ResponsesOutputText, Text: text}
	doneContent := api.OutputContent{Type: api.ResponsesOutputText, Text: text}
	if respCtx.TopLogprobs() != nil {
		// null signals that per-token logprobs were already streamed in delta events
		var nullLogprobs []api.ResponsesLogprob
		part.Logprobs = &nullLogprobs
		doneContent.Logprobs = &nullLogprobs
	}
	contentPartDone := api.ResponsesItemEvent{
		Type:           api.ResponsesEventContentPartDone,
		SequenceNumber: respBuilder.nextSequenceNumber(),
		ContentIndex:   new(int),
		ItemID:         itemID,
		Part:           &part,
	}
	outputItemDone := api.ResponsesItemEvent{
		Type:           api.ResponsesEventOutputItemDone,
		SequenceNumber: respBuilder.nextSequenceNumber(),
		Item: api.MessageOutput{
			Type:    api.ResponsesOutputMessage,
			ID:      itemID,
			Role:    api.RoleAssistant,
			Status:  status,
			Content: []api.OutputContent{doneContent},
		},
	}

	return &namedEventChunk{
		names: []string{textDone.Type, contentPartDone.Type, outputItemDone.Type},
		data:  []any{textDone, contentPartDone, outputItemDone},
	}
}

func (*responsesHTTPRespBuilder) createDoneChunk() sseChunk { return nil }

var _ responseBuilder = (*responsesHTTPRespBuilder)(nil)

type decisionHTTPRespBuilder struct {
	baseRespBuilder
	request    *endpoint.DecisionRequest
	parseError func(*fasthttp.RequestCtx, error) bool
}

func (b *decisionHTTPRespBuilder) createResponse(contexts []endpoint.ResponseContext, _ []api.Tokenized) any {
	// Each question has its own prompt and cache lookup, including identical questions.
	usage := &api.Usage{PromptTokensDetails: &api.PromptTokensDetails{}}
	for _, context := range contexts {
		u := context.UsageData()
		usage.PromptTokens += u.PromptTokens
		usage.CompletionTokens += u.CompletionTokens
		if u.PromptTokensDetails != nil {
			usage.PromptTokensDetails.CachedTokens += u.PromptTokensDetails.CachedTokens
		}
	}
	usage.TotalTokens = usage.PromptTokens + usage.CompletionTokens
	return b.request.Protocol.BuildResponse(b.request, contexts[0].DisplayModel(), api.OpenAIDecisionUsage{
		DecisionUsage:      api.DecisionUsage{InputTokens: usage.PromptTokens, OutputTokens: usage.CompletionTokens},
		InputTokensDetails: api.InputTokensDetails{CachedTokens: usage.PromptTokensDetails.CachedTokens},
		TotalTokens:        usage.TotalTokens,
	})
}

func (*decisionHTTPRespBuilder) createUsageChunk([]endpoint.ResponseContext) sseChunk { return nil }

func (*decisionHTTPRespBuilder) createChunk(endpoint.ResponseContext, *api.Tokenized, *api.ToolCall,
	string, *string, int) sseChunk {
	return nil
}

func (*decisionHTTPRespBuilder) createLastChunk(endpoint.ResponseContext, string, int) sseChunk {
	return nil
}

var _ responseBuilder = (*decisionHTTPRespBuilder)(nil)

type generateHTTPRespBuilder struct {
	baseRespBuilder
	promptIDsSent bool
}

func (respBuilder *generateHTTPRespBuilder) createResponse(respCtxPerChoice []endpoint.ResponseContext,
	tokens []api.Tokenized) any {
	respCtx := respCtxPerChoice[0]
	var tokenIDs []uint32
	if len(tokens) > 0 {
		tokenIDs = tokens[0].Tokens
	}
	mmPlaceholders, mmHashes := requestedMMMetadata(respCtx)
	choice := api.GenerateRespChoice{TokenIDs: tokenIDs}
	choice.Index = 0
	choice.FinishReason = respCtx.FinishReason()
	resp := &api.GenerateResponse{
		Created:          time.Now().Unix(),
		Usage:            aggregateUsage(respCtxPerChoice),
		Choices:          []api.GenerateRespChoice{choice},
		GenRequestID:     respCtx.RequestID(),
		PromptTokenIDs:   requestedPromptTokenIDs(respCtx),
		MMPlaceholders:   mmPlaceholders,
		MMHashes:         mmHashes,
		ECTransferParams: respCtx.ECTransferParams(),
	}
	resp.Model = respCtx.DisplayModel()
	resp.KVParams = respCtx.PrefillKVParams()
	return resp
}

func (respBuilder *generateHTTPRespBuilder) createUsageChunk(respCtxPerChoice []endpoint.ResponseContext) sseChunk {
	respCtx := respCtxPerChoice[0]
	if !respCtx.SendUsageData() {
		return nil
	}
	return &jsonDataChunk{data: &api.GenerateStreamResponse{
		RequestID: respCtx.RequestID(),
		Choices:   []api.GenerateRespChoice{},
		Usage:     aggregateUsage(respCtxPerChoice),
	}}
}

func (respBuilder *generateHTTPRespBuilder) createChunk(respCtx endpoint.ResponseContext,
	tokens *api.Tokenized, _ *api.ToolCall, _ string, finishReason *string, choiceIdx int) sseChunk {
	choice := api.GenerateRespChoice{}
	choice.Index = choiceIdx
	choice.FinishReason = finishReason
	if tokens != nil {
		choice.TokenIDs = tokens.Tokens
	}
	chunk := &api.GenerateStreamResponse{
		RequestID: respCtx.RequestID(),
		Choices:   []api.GenerateRespChoice{choice},
	}
	if !respBuilder.promptIDsSent {
		if ids := requestedPromptTokenIDs(respCtx); ids != nil {
			chunk.PromptTokenIDs = ids
			chunk.MMPlaceholders, chunk.MMHashes = requestedMMMetadata(respCtx)
			respBuilder.promptIDsSent = true
		}
	}
	return &jsonDataChunk{data: chunk}
}

func (respBuilder *generateHTTPRespBuilder) createLastChunk(respCtx endpoint.ResponseContext, finishReason string, choiceIdx int) sseChunk {
	return nil
}

func (*generateHTTPRespBuilder) sendFinishReasonWithTokens() bool { return true }

var _ responseBuilder = (*generateHTTPRespBuilder)(nil)

// sglangGenerateHTTPRespBuilder implements responseBuilder for SGLang's native /generate.
type sglangGenerateHTTPRespBuilder struct {
	baseRespBuilder
	// dpRank is the serving rank, nil without data parallelism
	dpRank *int
	// streamed is the output streamed so far, which every event repeats
	streamed api.Tokenized
}

func (b *sglangGenerateHTTPRespBuilder) output(respCtx endpoint.ResponseContext, tokens *api.Tokenized,
	finishReason *string) *api.SGLangGenerateResponse {
	outputIDs := tokens.Tokens
	if outputIDs == nil {
		outputIDs = []uint32{}
	}
	return &api.SGLangGenerateResponse{
		Text:      strings.Join(tokens.Strings, ""),
		OutputIDs: outputIDs,
		MetaInfo: api.SGLangGenerateMetaInfo{
			ID:               respCtx.RequestID(),
			FinishReason:     sglangFinishReason(finishReason, tokens.Length()),
			PromptTokens:     respCtx.UsageData().PromptTokens,
			CompletionTokens: tokens.Length(),
			CachedTokens:     respCtx.NumberCachedPromptTokens(),
			DPRank:           b.dpRank,
		},
	}
}

// sglangFinishReason returns finishReason as the object SGLang reports for an
// output of length tokens, or nil for an output that has not finished.
func sglangFinishReason(finishReason *string, length int) any {
	switch {
	case finishReason == nil:
		return nil
	case *finishReason == common.LengthFinishReason:
		return api.SGLangFinishLength{Type: *finishReason, Length: length}
	default:
		return api.SGLangFinishStop{Type: *finishReason}
	}
}

func (b *sglangGenerateHTTPRespBuilder) createResponse(respCtxPerChoice []endpoint.ResponseContext,
	tokens []api.Tokenized) any {
	return b.output(respCtxPerChoice[0], &tokens[0], respCtxPerChoice[0].FinishReason())
}

func (*sglangGenerateHTTPRespBuilder) createUsageChunk([]endpoint.ResponseContext) sseChunk {
	return nil
}

func (b *sglangGenerateHTTPRespBuilder) createChunk(respCtx endpoint.ResponseContext, tokens *api.Tokenized,
	_ *api.ToolCall, _ string, finishReason *string, _ int) sseChunk {
	if tokens != nil {
		b.streamed.Append(*tokens)
	}
	return &jsonDataChunk{data: b.output(respCtx, &b.streamed, finishReason)}
}

func (*sglangGenerateHTTPRespBuilder) createLastChunk(endpoint.ResponseContext, string, int) sseChunk {
	return nil
}

func (*sglangGenerateHTTPRespBuilder) sendFinishReasonWithTokens() bool { return true }

var _ responseBuilder = (*sglangGenerateHTTPRespBuilder)(nil)

// messagesHTTPRespBuilder implements responseBuilder for /v1/messages (Anthropic Messages API).
type messagesHTTPRespBuilder struct {
	baseRespBuilder
	transport         Transport
	contentBlockIndex int  // tracks which content block index we are on for streaming
	inToolMode        bool // true when streaming tool call arguments
}

func (b *messagesHTTPRespBuilder) stopReason(finishReason string) string {
	switch finishReason {
	case common.ToolsFinishReason:
		return api.MessagesStopReasonToolUse
	case common.LengthFinishReason, common.CacheThresholdFinishReason:
		return api.MessagesStopReasonMaxTokens
	default:
		return api.MessagesStopReasonEndTurn
	}
}

// messagesUsage splits the prompt as vLLM does: input_tokens excludes the prompt
// tokens read from the prefix cache, which are reported in cache_read_input_tokens.
func messagesUsage(respCtx endpoint.ResponseContext, outputTokens int) api.MessagesUsage {
	cached := respCtx.NumberCachedPromptTokens()
	return api.MessagesUsage{
		InputTokens:          respCtx.UsageData().PromptTokens - cached,
		CacheReadInputTokens: cached,
		OutputTokens:         outputTokens,
	}
}

func (b *messagesHTTPRespBuilder) createResponse(respCtxPerChoice []endpoint.ResponseContext,
	tokens []api.Tokenized) any {
	respCtx := respCtxPerChoice[0]
	usage := respCtx.UsageData()
	finishReason := ""
	if respCtx.FinishReason() != nil {
		finishReason = *respCtx.FinishReason()
	}

	var content []api.MessagesContentBlock
	if toolCalls := respCtx.ToolCalls(); len(toolCalls) > 0 {
		// vLLM fails to decode a cut tool_use input rather than returning it.
		for _, tc := range completeToolCalls(respCtx, false) {
			var input map[string]any
			if tc.Function.Arguments != "" {
				_ = json.Unmarshal([]byte(tc.Function.Arguments), &input)
			}
			if input == nil {
				input = map[string]any{}
			}
			name := ""
			if tc.Function.Name != nil {
				name = *tc.Function.Name
			}
			content = append(content, api.MessagesContentBlock{
				Type:  api.ContentTypeToolUse,
				ID:    tc.ID,
				Name:  name,
				Input: input,
			})
		}
		if content == nil {
			// vLLM answers a completion without content with one empty text block.
			content = []api.MessagesContentBlock{{Type: "text", Text: ""}}
		}
	} else {
		text := strings.Join(tokens[0].Strings, "")
		content = []api.MessagesContentBlock{{Type: "text", Text: text}}
	}

	resp := api.CreateMessagesResponse(
		respCtx.DisplayModel(),
		respCtx.RequestID(),
		b.stopReason(finishReason),
		content,
		messagesUsage(respCtx, usage.CompletionTokens),
		respCtx.PrefillKVParams(),
	)
	resp.ECTransferParams = respCtx.ECTransferParams()
	return resp
}

// createRenderResponse builds the wire payload for /v1/messages/render: a
// single RenderResponse object (not an array) carrying the tokens for the
// rendered prompt and any mm_features produced by the tokenizer.
func (*messagesHTTPRespBuilder) createRenderResponse(tokens [][]uint32,
	features *api.RenderMMFeatures) any {
	return api.RenderResponse{TokenIDs: tokens[0], Features: features}
}

func (b *messagesHTTPRespBuilder) createUsageChunk(_ []endpoint.ResponseContext) sseChunk {
	return nil // usage is delivered in the message_delta streaming event
}

func (b *messagesHTTPRespBuilder) createInitialChunk(respCtx endpoint.ResponseContext) sseChunk {
	msg := api.CreateMessagesStreamStartMessage(
		respCtx.DisplayModel(),
		respCtx.RequestID(),
		messagesUsage(respCtx, 0),
	)
	return &namedEventChunk{
		names: []string{api.MessagesEventMessageStart},
		data:  []any{api.MessagesMessageStartEvent{Type: api.MessagesEventMessageStart, Message: msg}},
	}
}

func (b *messagesHTTPRespBuilder) createFirstChunk(respCtx endpoint.ResponseContext, _ int) sseChunk {
	b.inToolMode = len(respCtx.ToolCalls()) > 0
	ping := api.MessagesPingEvent{Type: api.MessagesEventPing}

	if b.inToolMode {
		// content_block_start for tool blocks is emitted in createChunk when the
		// first argument token arrives (signalled by tool.Function.Name != nil).
		return &namedEventChunk{
			names: []string{api.MessagesEventPing},
			data:  []any{ping},
		}
	}

	blockStart := api.MessagesContentBlockStartEvent{
		Type:         api.MessagesEventContentBlockStart,
		Index:        0,
		ContentBlock: api.MessagesContentBlock{Type: "text", Text: ""},
	}
	return &namedEventChunk{
		names: []string{api.MessagesEventContentBlockStart, api.MessagesEventPing},
		data:  []any{blockStart, ping},
	}
}

func (b *messagesHTTPRespBuilder) createChunk(_ endpoint.ResponseContext, tokens *api.Tokenized,
	tool *api.ToolCall, _ string, _ *string, _ int) sseChunk {

	if tool != nil {
		var names []string
		var data []any

		// tool.Function.Name != nil on the first argument token of a new tool call.
		if tool.Function.Name != nil {
			// Stop the previous block if this is not the first tool call.
			if b.contentBlockIndex > 0 {
				stop := api.MessagesContentBlockStopEvent{
					Type:  api.MessagesEventContentBlockStop,
					Index: b.contentBlockIndex - 1,
				}
				names = append(names, stop.Type)
				data = append(data, stop)
			}
			blockStart := api.MessagesContentBlockStartEvent{
				Type:  api.MessagesEventContentBlockStart,
				Index: b.contentBlockIndex,
				ContentBlock: api.MessagesContentBlock{
					Type:  api.ContentTypeToolUse,
					ID:    tool.ID,
					Name:  *tool.Function.Name,
					Input: map[string]any{},
				},
			}
			names = append(names, blockStart.Type)
			data = append(data, blockStart)
			b.contentBlockIndex++
		}

		delta := api.MessagesContentBlockDeltaEvent{
			Type:  api.MessagesEventContentBlockDelta,
			Index: b.contentBlockIndex - 1,
			Delta: api.MessagesContentBlockDelta{
				Type:        "input_json_delta",
				PartialJSON: tool.Function.Arguments,
			},
		}
		names = append(names, delta.Type)
		data = append(data, delta)
		return &namedEventChunk{names: names, data: data}
	}

	if tokens == nil || len(tokens.Strings) == 0 {
		return nil
	}
	text := strings.Join(tokens.Strings, "")
	delta := api.MessagesContentBlockDeltaEvent{
		Type:  api.MessagesEventContentBlockDelta,
		Index: 0,
		Delta: api.MessagesContentBlockDelta{Type: "text_delta", Text: text},
	}
	return &namedEventChunk{
		names: []string{api.MessagesEventContentBlockDelta},
		data:  []any{delta},
	}
}

func (b *messagesHTTPRespBuilder) createLastChunk(respCtx endpoint.ResponseContext, finishReason string, _ int) sseChunk {
	blockIdx := 0
	if b.inToolMode && b.contentBlockIndex > 0 {
		blockIdx = b.contentBlockIndex - 1
	}
	sr := b.stopReason(finishReason)

	blockStop := api.MessagesContentBlockStopEvent{
		Type:  api.MessagesEventContentBlockStop,
		Index: blockIdx,
	}
	msgDelta := api.MessagesMessageDeltaEvent{
		Type:  api.MessagesEventMessageDelta,
		Delta: api.MessagesMessageDeltaPayload{StopReason: &sr, StopSequence: nil},
		Usage: b.transport.DecorateMessagesDeltaUsage(
			api.MessagesStreamUsage{OutputTokens: respCtx.UsageData().CompletionTokens},
			messagesUsage(respCtx, respCtx.UsageData().CompletionTokens)),
	}
	msgStop := api.MessagesMessageStopEvent{Type: api.MessagesEventMessageStop}

	return &namedEventChunk{
		names: []string{blockStop.Type, msgDelta.Type, msgStop.Type},
		data:  []any{blockStop, msgDelta, msgStop},
	}
}

func (*messagesHTTPRespBuilder) createDoneChunk() sseChunk { return nil }

// createErrorChunk names the frame, as the Messages API names every event of a
// stream. There is no terminator frame to follow it: createDoneChunk returns nil.
func (*messagesHTTPRespBuilder) createErrorChunk(body any) sseChunk {
	return &namedEventChunk{names: []string{api.MessagesEventError}, data: []any{body}}
}

var _ responseBuilder = (*messagesHTTPRespBuilder)(nil)

// messagesCountTokensHTTPRespBuilder serves /v1/messages/count_tokens through
// the render path, as vLLM counts the tokens of the rendered prompt.
type messagesCountTokensHTTPRespBuilder struct {
	messagesHTTPRespBuilder
}

func (b *messagesCountTokensHTTPRespBuilder) createRenderResponse(tokens [][]uint32,
	_ *api.RenderMMFeatures) any {
	return b.transport.DecorateMessagesCountTokens(api.MessagesCountTokensResponse{InputTokens: len(tokens[0])})
}

var _ responseBuilder = (*messagesCountTokensHTTPRespBuilder)(nil)
