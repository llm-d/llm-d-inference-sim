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

package endpoint

import (
	"encoding/json"

	"github.com/openai/openai-go/v3/packages/param"
	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// Implementation of request for /responses requests
type ResponsesRequest struct {
	api.ResponsesRequest
}

// reads and parses data from the body of the given request
func (r *ResponsesRequest) Unmarshal(data []byte) error {
	return json.Unmarshal(data, r)
}

func (r *ResponsesRequest) Validate(toolsValidator *ToolsValidator) *api.Error {
	if err := r.ValidateBody(); err != nil {
		return err
	}
	if err := validateResponsesToolChoice(r.Tools, r.ToolChoice); err != nil {
		return err
	}
	for _, tool := range r.Tools {
		toolJson, err := json.Marshal(tool.Function)
		if err != nil {
			serverErr := api.NewError("Failed to marshal request tools: "+err.Error(),
				fasthttp.StatusBadRequest, nil)
			return &serverErr
		}
		err = toolsValidator.validateTool(toolJson)
		if err != nil {
			serverErr := api.NewError("Tool validation failed: "+err.Error(),
				fasthttp.StatusBadRequest, nil)
			return &serverErr
		}
	}
	return validateRequest(r)
}

// validateResponsesToolChoice rejects a tool_choice of "required" without tools,
// and a named function that tools does not contain, with vLLM's messages for /v1/responses.
func validateResponsesToolChoice(tools []api.Tool, toolChoice api.ToolChoice) *api.Error {
	param := "tool_choice"
	if len(tools) == 0 && toolChoice.OfAuto.Or("") == toolChoiceRequired {
		err := api.NewError("Tool choice 'required' must be specified with 'tools' parameter.",
			fasthttp.StatusBadRequest, &param)
		return &err
	}
	function := toolChoice.GetFunction()
	if function == nil {
		return nil
	}
	for _, tool := range tools {
		if tool.Function.Name == function.Name {
			return nil
		}
	}
	err := api.NewError("Tool choice 'function' not found in 'tools' parameter.", fasthttp.StatusBadRequest, &param)
	return &err
}

func (r *ResponsesRequest) BuildRequestContext(runtime Runtime, channel common.Channel[*ResponseInfo],
	choiceIdx int, doneFn func()) RequestContext {
	reqCtx := &responsesReqCtx{
		baseRequestContext: newBaseRequestContext(runtime, channel, choiceIdx, doneFn),
		req:                r,
		toolIDPrefix:       api.ResponsesFunctionCallIDPrefix,
	}
	reqCtx.RequestContext = reqCtx
	return reqCtx
}

func (r *ResponsesRequest) AsString() string {
	return "responses create request (req id " + r.RequestID + ")"
}

func (r *ResponsesRequest) createResponseContext(reqCtx RequestContext, displayModel string,
	responseTokens *api.Tokenized, finishReason *string, usageData *api.Usage, sendUsageData bool,
	logprobs *int, toolCalls []api.ToolCall, mmEncoderOnlyMode bool, _ Runtime) ResponseContext {
	base := newBaseResponseContext(reqCtx, displayModel, responseTokens, finishReason, usageData, sendUsageData,
		logprobs, r.GetRequestID(), r.IsDoRemotePrefill(), r.IsDoRemoteDecode(), r.GetNumberOfCachedPromptTokens())

	var ecParams map[string]api.ECTransferParams
	if mmEncoderOnlyMode {
		if features := r.MMFeatures(); features != nil {
			ecParams = buildECTransferParams(features.MMHashes)
			base.mmItems = mmItems(features)
		}
	}

	return &responsesResponseCtx{
		baseResponseContext: base,
		toolsCalls:          toolCalls,
		ecTransferParams:    ecParams,
	}
}

// Split is a no-op: responses requests always carry a single prompt.
func (r *ResponsesRequest) Split() []Request {
	return []Request{r}
}

// ValidateBody checks that a responses body has a non-empty input.
func (r *ResponsesRequest) ValidateBody() *api.Error {
	if len(r.Input) == 0 {
		serverErr := api.NewError("input must not be empty", fasthttp.StatusBadRequest, nil)
		return &serverErr
	}
	return nil
}

var _ Request = (*ResponsesRequest)(nil)

// ResponsesRenderRequest is the request type for /v1/responses/render. It shares
// the /v1/responses schema; the render endpoint is stateless, so it additionally
// rejects previous_response_id, which a caller is expected to rehydrate into
// input before rendering. The stateless-boundary check stays on this type rather
// than on ResponsesRequest so it cannot leak into /v1/responses.
type ResponsesRenderRequest struct {
	ResponsesRequest
}

// ValidateBody enforces the stateless render boundary on top of the responses
// body shape check.
func (r *ResponsesRenderRequest) ValidateBody() *api.Error {
	if r.PreviousResponseID != nil {
		serverErr := api.NewError("previous_response_id is not supported on /v1/responses/render",
			fasthttp.StatusBadRequest, nil)
		return &serverErr
	}
	if err := r.ResponsesRequest.ValidateBody(); err != nil {
		return err
	}
	// vLLM's render route parses a full ResponsesRequest, so its tool_choice
	// check runs before rendering in either tokenizer mode.
	return validateResponsesToolChoice(r.Tools, r.ToolChoice)
}

// Render tokenizes the request for /v1/responses/render and returns the tokens
// (wrapped as a single-element slice for shape parity with the other render
// endpoints) and any mm_features. The prompt is built the same way as on the
// generation path, via buildResponsesMessages.
func (r *ResponsesRenderRequest) Render(tk tokenizer.Tokenizer, mmPayload string) ([][]uint32, *api.RenderMMFeatures, error) {
	tokens, _, features, err := tk.RenderMessages(buildResponsesMessages(r.Input, r.Instructions),
		api.RenderTools{Tools: r.RenderTools()}, mmPayload)
	if err != nil {
		return nil, nil, err
	}
	return [][]uint32{tokens}, features, nil
}

var _ RenderableRequest = (*ResponsesRenderRequest)(nil)

// Implementation of RequestContext for /responses requests
type responsesReqCtx struct {
	baseRequestContext
	req          *ResponsesRequest
	toolIDPrefix string
}

func (r *responsesReqCtx) Request() Request {
	return r.req
}

// convertInputToMessages converts ResponsesRequest Input to Messages for tokenization.
// function_call / function_call_output items are mapped to chat-style assistant/tool
// messages so they contribute to usage.input_tokens (and prefix/cache logic).
func convertInputToMessages(input []api.InputItem) []api.Message {
	messages := make([]api.Message, 0, len(input))
	for _, item := range input {
		switch v := item.(type) {
		case *api.InputMessage:
			msg := api.Message{
				Role: v.Role,
			}

			if len(v.Content) == 1 && v.Content[0].Type == api.ResponsesInputText {
				// Simple text content
				msg.Content.Raw = v.Content[0].Text
			} else {
				// Structured content (text, images, audio)
				blocks := make([]api.ChatComplContentBlock, 0, len(v.Content))
				for _, content := range v.Content {
					switch content.Type {
					case api.ResponsesInputText:
						blocks = append(blocks, api.ChatComplContentBlock{
							Type: "text",
							Text: content.Text,
						})
					case api.ResponsesInputImage:
						blocks = append(blocks, api.ChatComplContentBlock{
							Type:     "image_url",
							ImageURL: &api.ChatComplURLBlock{Url: content.ImageURL},
						})
					case api.ResponsesInputAudio:
						blocks = append(blocks, api.ChatComplContentBlock{
							Type:       "input_audio",
							InputAudio: &api.ChatComplInputAudioBlock{Data: content.AudioData, Format: content.AudioFormat},
						})
					}
				}
				msg.Content.Structured = blocks
			}

			messages = append(messages, msg)
		case *api.InputFunctionCall:
			name := v.Name
			tcID := v.ID
			if tcID == "" {
				tcID = v.CallID
			}
			messages = append(messages, api.Message{
				Role: api.RoleAssistant,
				ToolCalls: []api.ToolCall{{
					ID:   tcID,
					Type: "function",
					Function: api.FunctionCall{
						Name:      &name,
						Arguments: v.Arguments,
					},
				}},
			})
		case *api.InputFunctionCallOutput:
			messages = append(messages, api.Message{
				Role:       "tool",
				ToolCallID: v.CallID,
				Content:    api.ChatComplContent{Raw: v.Output},
			})
		}
	}
	return messages
}

// buildResponsesMessages converts the input items to chat messages, prepending
// the instructions as a system message. Shared by the worker-pipeline
// tokenization path (encode) and the stateless render path so both render the
// prompt identically.
func buildResponsesMessages(input []api.InputItem, instructions string) []api.Message {
	messages := convertInputToMessages(input)
	if instructions != "" {
		messages = append([]api.Message{{
			Role:    "system",
			Content: api.ChatComplContent{Raw: instructions},
		}}, messages...)
	}
	return messages
}

func (r *responsesReqCtx) encode() ([]uint32, []string, *api.RenderMMFeatures, error) {
	// As in vLLM, the tool definitions are part of the rendered prompt.
	return r.runtime.GetTokenizer().RenderMessages(buildResponsesMessages(r.req.Input, r.req.Instructions),
		api.RenderTools{Tools: r.req.RenderTools()}, "")
}

func (r *responsesReqCtx) createToolCalls() ([]api.ToolCall, int, string, error) {
	req := r.req
	if isToolChoiceNone(req.GetToolChoice()) || len(req.GetTools()) == 0 {
		return nil, 0, "", nil
	}
	// After tool results are present, finish with a normal message so Praxis can exit the loop.
	if api.HasFunctionCallOutput(req.Input) {
		return nil, 0, "", nil
	}

	toolChoice := req.GetToolChoice()
	// Deterministic first tool turn: treat omitted/auto as required unless a function is forced.
	// Do not upgrade allowed_tools/custom — those are unenforced and must keep auto-like min=0.
	if shouldForceRequiredToolChoice(toolChoice) {
		toolChoice = api.NewToolChoiceRequired()
	}

	toolCalls, completionTokens, err := createSingleToolCall(
		req.GetTools(), toolChoice, &r.runtime.Config().ToolCalls, r.runtime.GetRandom(), r.runtime.GetTokenizer(), r.toolIDPrefix)
	if err != nil {
		return nil, 0, "", err
	}
	if len(toolCalls) == 0 {
		return nil, 0, "", nil
	}
	return toolCalls, completionTokens, common.ToolsFinishReason, nil
}

func (*responsesReqCtx) createStructuredOutput() (*api.Tokenized, string, error) {
	return nil, "", nil
}

// shouldForceRequiredToolChoice reports whether Responses should rewrite tool_choice
// to required for a deterministic first tool turn.
func shouldForceRequiredToolChoice(toolChoice api.ToolChoice) bool {
	if toolChoice.OfAllowedTools != nil || toolChoice.OfCustomToolChoice != nil {
		return false
	}
	if toolChoice.GetFunction() != nil {
		return false
	}
	return param.IsOmitted(toolChoice.OfAuto) || toolChoice.OfAuto.Or("") == toolChoiceAuto
}

func (r *responsesReqCtx) tokenizedPromptForEcho() (*api.Tokenized, error) {
	// echo the text of the last input item, matching chat completion behavior for messages
	lastMsg := ""
	if len(r.req.Input) > 0 {
		switch last := r.req.Input[len(r.req.Input)-1].(type) {
		case *api.InputMessage:
			lastMsg = last.PlainText(false)
		case *api.InputFunctionCallOutput:
			lastMsg = last.Output
		case *api.InputFunctionCall:
			lastMsg = last.Name + "(" + last.Arguments + ")"
		}
	}
	tokens, strTokens, err := r.runtime.GetTokenizer().RenderOutputText(lastMsg)
	if err != nil {
		return nil, err
	}
	return &api.Tokenized{Tokens: tokens, Strings: strTokens}, nil
}

var _ RequestContext = (*responsesReqCtx)(nil)

// Implementation of ResponseContext for /responses requests
type responsesResponseCtx struct {
	baseResponseContext
	toolsCalls       []api.ToolCall
	ecTransferParams map[string]api.ECTransferParams
}

func (respCtx *responsesResponseCtx) Instructions() *string {
	if s := respCtx.reqCtx.Request().(*ResponsesRequest).Instructions; s != "" {
		return &s
	}
	return nil
}

func (respCtx *responsesResponseCtx) ToolCalls() []api.ToolCall {
	return respCtx.toolsCalls
}

func (respCtx *responsesResponseCtx) ECTransferParams() map[string]api.ECTransferParams {
	return respCtx.ecTransferParams
}

var _ ResponseContext = (*responsesResponseCtx)(nil)
