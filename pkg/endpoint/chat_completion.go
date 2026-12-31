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

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// Implementation of request for /chat/completions requests
type ChatCompletionsRequest struct {
	api.ChatCompletionsRequest
	willSendImage bool
	// AllowZeroMaxTokens permits max_tokens == 0 and max_completion_tokens == 0
	// (used by SGLang on /v1/chat/completions; negative values are still rejected).
	AllowZeroMaxTokens bool
	// renderTools holds the request's tools, tool_choice and chat template
	// options as received, for the render service.
	renderTools api.RenderTools
	// responseFormat holds the request's response_format as received.
	responseFormat json.RawMessage
	// reasoningPercentageOverride holds the X-Reasoning-Percentage header value,
	// which takes precedence over the configured --reasoning-percentage for this
	// request alone. nil when the header was absent.
	reasoningPercentageOverride *int
	// forwardedPrompt holds kv_transfer_params.prompt_token_ids as received,
	// and whether vLLM would ignore them for this request.
	forwardedPrompt forwardedPrompt
	// usesForwardedPromptTokenIDs records whether kv_transfer_params.prompt_token_ids
	// is used as the prompt, as vLLM does with --enable-prompt-token-ids.
	usesForwardedPromptTokenIDs bool
	// forwardedPromptTokenIDs is the prompt Validate accepted from
	// kv_transfer_params.prompt_token_ids, to be used instead of rendering the
	// messages. nil when the request does not use forwarded ids.
	forwardedPromptTokenIDs []uint32
}

func (c *ChatCompletionsRequest) SetUsesForwardedPromptTokenIDs(v bool) {
	c.usesForwardedPromptTokenIDs = v
}

// usesForwardedPrompt reports whether the prompt is the forwarded ids rather
// than the rendered messages.
func (c *ChatCompletionsRequest) usesForwardedPrompt() bool {
	return c.forwardedPromptTokenIDs != nil
}

// checkForwardedPromptLength returns the error vLLM gives a chat completion
// whose forwarded prompt does not fit max-model-len, or nil.
func (c *ChatCompletionsRequest) checkForwardedPromptLength(maxModelLen int) *api.Error {
	if !c.usesForwardedPrompt() {
		return nil
	}
	return forwardedPromptLengthError(len(c.forwardedPromptTokenIDs), maxModelLen)
}

func (c *ChatCompletionsRequest) SetSendImage(v bool) { c.willSendImage = v }
func (c *ChatCompletionsRequest) SendImage() bool     { return c.willSendImage }

func (c *ChatCompletionsRequest) SetReasoningPercentageOverride(pct *int) {
	c.reasoningPercentageOverride = pct
}

func (c *ChatCompletionsRequest) ReasoningPercentageOverride() *int {
	return c.reasoningPercentageOverride
}

// reasoningShare returns the share of this response's tokens reserved for
// reasoning: the request's own X-Reasoning-Percentage value when it carries one,
// and the configured --reasoning-percentage otherwise.
func (c *ChatCompletionsRequest) reasoningShare(configured int) int {
	if c.reasoningPercentageOverride != nil {
		return *c.reasoningPercentageOverride
	}
	return configured
}

// responseFormatAllowsReasoning permits a reasoning prefix for plain-text
// answers. The json_object, json_schema and structural_tag formats constrain
// the generated content, so the full output is kept in content.
func (c *ChatCompletionsRequest) responseFormatAllowsReasoning() bool {
	if c.responseFormat == nil {
		return true
	}
	var format responseFormat
	if err := json.Unmarshal(c.responseFormat, &format); err != nil {
		// A format that does not parse is rejected by validateResponseFormat
		// before this runs, so it cannot reach a response either way.
		return true
	}
	switch format.Type {
	case responseFormatJSONObject, responseFormatJSONSchema, responseFormatStructuralTag:
		return false
	default:
		return true
	}
}

// reads and parses data from the body of the given request
func (c *ChatCompletionsRequest) Unmarshal(data []byte) error {
	if err := json.Unmarshal(data, c); err != nil {
		return err
	}
	var raw struct {
		Tools                json.RawMessage `json:"tools"`
		ToolChoice           json.RawMessage `json:"tool_choice"`
		ParallelToolCalls    json.RawMessage `json:"parallel_tool_calls"`
		ResponseFormat       json.RawMessage `json:"response_format"`
		AddGenerationPrompt  json.RawMessage `json:"add_generation_prompt"`
		ContinueFinalMessage json.RawMessage `json:"continue_final_message"`
		AddSpecialTokens     json.RawMessage `json:"add_special_tokens"`
		Documents            json.RawMessage `json:"documents"`
		ChatTemplate         json.RawMessage `json:"chat_template"`
		ChatTemplateKwargs   json.RawMessage `json:"chat_template_kwargs"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	parallelToolCalls, err := api.UnmarshalParallelToolCalls(raw.ParallelToolCalls)
	if err != nil {
		return err
	}
	c.ParallelToolCalls = parallelToolCalls
	c.renderTools = api.RenderTools{
		Tools:                present(raw.Tools),
		ToolChoice:           present(raw.ToolChoice),
		AddGenerationPrompt:  present(raw.AddGenerationPrompt),
		ContinueFinalMessage: present(raw.ContinueFinalMessage),
		AddSpecialTokens:     present(raw.AddSpecialTokens),
		Documents:            present(raw.Documents),
		ChatTemplate:         present(raw.ChatTemplate),
		ChatTemplateKwargs:   present(raw.ChatTemplateKwargs),
	}
	c.responseFormat = present(raw.ResponseFormat)
	if c.usesForwardedPromptTokenIDs {
		c.forwardedPrompt = readForwardedPrompt(data)
	}
	return nil
}

// present returns v, or nil when the field was absent or JSON null.
func present(v json.RawMessage) json.RawMessage {
	if len(v) == 0 || string(v) == "null" {
		return nil
	}
	return v
}

// ValidateBody checks that a chat body has the required chat shape — at
// minimum, a non-empty messages array. Catches text-shaped bodies (which
// JSON-unmarshal cleanly into ChatCompletionsRequest with empty Messages
// because Go ignores unknown fields by default).
func (c *ChatCompletionsRequest) ValidateBody() *api.Error {
	if len(c.Messages) == 0 {
		serverErr := api.NewError("messages must not be empty", fasthttp.StatusBadRequest, nil)
		return &serverErr
	}
	return nil
}

// Render tokenizes the chat messages for /v1/chat/completions/render and
// returns the tokens (wrapped as a single-element slice for shape parity with
// /v1/completions/render) and any mm_features.
func (c *ChatCompletionsRequest) Render(tk tokenizer.Tokenizer, mmPayload string) ([][]uint32, *api.RenderMMFeatures, error) {
	tokens, _, features, err := tk.RenderMessages(c.Messages, c.renderTools, mmPayload)
	if err != nil {
		return nil, nil, err
	}
	return [][]uint32{tokens}, features, nil
}

func (c *ChatCompletionsRequest) Validate(toolsValidator *ToolsValidator) *api.Error {
	if err := c.validateBodyAndTools(toolsValidator); err != nil {
		return err
	}
	if err := c.validateToolChoice(); err != nil {
		return err
	}
	if err := validateNamedToolChoice(c.Tools, c.ToolChoice); err != nil {
		return err
	}
	if err := validateRequestParams(c, c.AllowZeroMaxTokens); err != nil {
		return err
	}
	// vLLM checks forwarded prompt ids when it builds the prompt, after it
	// validated the request body but before it checks the sampling params, so a
	// request with errors in both gets the sampling error here and the ids error
	// from vLLM.
	return c.acceptForwardedPromptTokenIDs()
}

// acceptForwardedPromptTokenIDs sets forwardedPromptTokenIDs when the engine
// uses kv_transfer_params.prompt_token_ids as the prompt and the request
// carries valid ones. Like vLLM, it does not check ids it ignores.
func (c *ChatCompletionsRequest) acceptForwardedPromptTokenIDs() *api.Error {
	if !c.usesForwardedPromptTokenIDs || c.forwardedPrompt.ids == nil || c.forwardedPrompt.ignored {
		return nil
	}
	ids, err := parseForwardedPromptTokenIDs(c.forwardedPrompt.ids)
	if err != nil {
		return err
	}
	c.forwardedPromptTokenIDs = ids
	return nil
}

// validateToolChoice applies the checks of vLLM's chat completions tool_choice
// that validateNamedToolChoice, which /v1/messages shares, does not.
func (c *ChatCompletionsRequest) validateToolChoice() *api.Error {
	// vLLM's chat completions tool_choice accepts only "none", "auto", "required"
	// or {"type":"function","function":{"name":"..."}}; the Responses API shapes
	// (custom, allowed_tools and the flat named function) have no "function" object
	otherShape := c.ToolChoice.OfCustomToolChoice != nil || c.ToolChoice.OfAllowedTools != nil ||
		c.ToolChoice.IsFlatFunction()
	choice := c.ToolChoice.OfAuto
	unknownString := choice.Valid() && choice.Value != toolChoiceNone && choice.Value != toolChoiceAuto &&
		choice.Value != toolChoiceRequired
	param := "tool_choice"
	if len(c.Tools) == 0 && (otherShape || unknownString || choice.Or("") == toolChoiceRequired) {
		err := api.NewError("When using `tool_choice`, `tools` must be set.", fasthttp.StatusBadRequest, &param)
		return &err
	}
	if unknownString {
		err := api.NewError("Invalid value for `tool_choice`: "+choice.Value+"! "+
			"Only named tools, \"none\", \"auto\" or \"required\" are supported.", fasthttp.StatusBadRequest, &param)
		return &err
	}
	if otherShape {
		param = "tool_choice.function"
		err := api.NewError("Invalid value for `function`: `None` in `tool_choice`! "+
			"Correct usage: `{\"type\": \"function\", \"function\": {\"name\": \"my_function\"}}`",
			fasthttp.StatusBadRequest, &param)
		return &err
	}
	return nil
}

// ChatCompletionsRenderRequest is the request type for /v1/chat/completions/render.
// vLLM parses its body as a chat completions request and builds its sampling
// params, so the tool_choice and sampling checks of generation apply here too.
type ChatCompletionsRenderRequest struct {
	ChatCompletionsRequest
}

// ValidateBody runs these checks before the request is rendered or sent to the
// render service, so both tokenizers give the same answer.
func (r *ChatCompletionsRenderRequest) ValidateBody() *api.Error {
	if err := r.ChatCompletionsRequest.ValidateBody(); err != nil {
		return err
	}
	if err := r.validateToolChoice(); err != nil {
		return err
	}
	if err := validateNamedToolChoice(r.Tools, r.ToolChoice); err != nil {
		return err
	}
	return validateSamplingParams(&r.ChatCompletionsRequest, false)
}

// ValidateRendered runs the checks of /v1/chat/completions that need the
// prompt length, which vLLM's render route makes once the prompt is rendered.
func (r *ChatCompletionsRenderRequest) ValidateRendered(tokens [][]uint32, maxModelLen int) *api.Error {
	if len(tokens) == 0 {
		return nil
	}
	if msg, code := validatePromptLength(&r.ChatCompletionsRequest, len(tokens[0]), maxModelLen); msg != "" {
		err := api.NewError(msg, code, nil)
		return &err
	}
	return nil
}

var _ RenderableRequest = (*ChatCompletionsRenderRequest)(nil)

// validate holds the checks /v1/messages shares with /v1/chat/completions.
func (c *ChatCompletionsRequest) validate(toolsValidator *ToolsValidator) *api.Error {
	if err := c.validateBodyAndTools(toolsValidator); err != nil {
		return err
	}
	if err := validateNamedToolChoice(c.Tools, c.ToolChoice); err != nil {
		return err
	}
	return validateRequestParams(c, c.AllowZeroMaxTokens)
}

func (c *ChatCompletionsRequest) validateBodyAndTools(toolsValidator *ToolsValidator) *api.Error {
	if err := c.ValidateBody(); err != nil {
		return err
	}
	for _, tool := range c.Tools {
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
	return validateResponseFormat(c.responseFormat, toolsValidator)
}

// validateNamedToolChoice applies vLLM's chat completions check on a named
// tool_choice. It is shared by every route that calls validate, including /v1/messages.
func validateNamedToolChoice(tools []api.Tool, toolChoice api.ToolChoice) *api.Error {
	function := toolChoice.GetFunction()
	if function == nil {
		return nil
	}
	param := "tool_choice"
	if len(tools) == 0 {
		err := api.NewError("When using `tool_choice`, `tools` must be set.", fasthttp.StatusBadRequest, &param)
		return &err
	}
	for _, tool := range tools {
		if tool.Function.Name == function.Name {
			return nil
		}
	}
	err := api.NewError("The tool `"+function.Name+"` specified in `tool_choice` does not match any of the specified `tools`",
		fasthttp.StatusBadRequest, &param)
	return &err
}

func (c *ChatCompletionsRequest) BuildRequestContext(runtime Runtime, channel common.Channel[*ResponseInfo],
	choiceIdx int, doneFn func()) RequestContext {
	reqCtx := &chatCompletionReqCtx{
		baseRequestContext: newBaseRequestContext(runtime, channel, choiceIdx, doneFn),
		req:                c,
		toolIDPrefix:       common.ChatCmplToolIDPrefix,
	}
	// wire chatCompletionReqCtx into embedded RequestContext interface
	reqCtx.RequestContext = reqCtx
	return reqCtx
}

func (c *ChatCompletionsRequest) AsString() string {
	return "chat completion request (req id " + c.RequestID + ")"
}

func (c *ChatCompletionsRequest) createResponseContext(reqCtx RequestContext, displayModel string,
	responseTokens *api.Tokenized, finishReason *string, usageData *api.Usage,
	sendUsageData bool, logprobs *int, toolCalls []api.ToolCall, mmEncoderOnlyMode bool, runtime Runtime) ResponseContext {
	base := newBaseResponseContext(reqCtx, displayModel, responseTokens, finishReason, usageData, sendUsageData,
		logprobs, c.GetRequestID(), c.IsDoRemotePrefill(), c.IsDoRemoteDecode(), c.GetNumberOfCachedPromptTokens())

	var ecParams map[string]api.ECTransferParams
	if mmEncoderOnlyMode {
		if features := c.MMFeatures(); features != nil {
			ecParams = buildECTransferParams(features.MMHashes)
			base.mmItems = mmItems(features)
		}
	}

	sendAudio := false
	for _, m := range c.Modalities {
		if m == "audio" {
			sendAudio = true
			break
		}
	}

	reasoningTokenCount := 0
	// The caller passes the runtime in: HandleRequest is promoted from
	// baseRequestContext, so the concrete context is not reachable from reqCtx here.
	if runtime != nil && responseTokens != nil && len(toolCalls) == 0 &&
		c.responseFormatAllowsReasoning() && !sendAudio && !c.SendImage() {
		reasoningTokenCount = len(responseTokens.Strings) *
			c.reasoningShare(runtime.Config().ReasoningPercentage) / 100
	}

	return &chatCompletionsResponseCtx{
		baseResponseContext: base,
		reasoningTokenCount: reasoningTokenCount,
		toolsCalls:          toolCalls,
		ecTransferParams:    ecParams,
		sendAudio:           sendAudio,
	}
}

func (c *chatCompletionReqCtx) tokenizedPromptForEcho() (*api.Tokenized, error) {
	lastMsg := ""
	if len(c.req.Messages) > 0 {
		// in echo mode return the last message without role
		lastMsg = c.req.Messages[len(c.req.Messages)-1].PlainText(false)
	}
	tokens, strTokens, err := c.runtime.GetTokenizer().RenderOutputText(lastMsg)
	if err != nil {
		return nil, err
	}
	return &api.Tokenized{Tokens: tokens, Strings: strTokens}, nil
}

// Split returns n copies of this request, one per completion choice. Each
// sub-request shares the same underlying ChatCompletionsRequest so tokenization
// and prompt data are computed once and reused. When n==1 (the default) this
// degenerates to the original single-element slice.
func (c *ChatCompletionsRequest) Split() []Request {
	n := c.GetN()
	out := make([]Request, n)
	for i := range n {
		cp := *c
		out[i] = &cp
	}
	return out
}

var _ Request = (*ChatCompletionsRequest)(nil)

// Implementation of RequestContext for /chat/completions requests
type chatCompletionReqCtx struct {
	baseRequestContext
	req          *ChatCompletionsRequest
	toolIDPrefix string
}

func (c *chatCompletionReqCtx) Request() Request {
	return c.req
}

func (c *chatCompletionReqCtx) encode() ([]uint32, []string, *api.RenderMMFeatures, error) {
	if c.req.usesForwardedPrompt() {
		// vLLM feeds forwarded ids to the engine as they are, without rendering
		// the messages through the chat template. --mode echo still echoes the
		// last message, as the ids have no text.
		return c.req.forwardedPromptTokenIDs, nil, nil, nil
	}
	return c.runtime.GetTokenizer().RenderMessages(c.req.Messages, c.req.renderTools, "")
}

func (c *chatCompletionReqCtx) createToolCalls() ([]api.ToolCall, int, string, error) {
	req := c.Request()
	tools, toolChoice := req.GetTools(), req.GetToolChoice()
	// vLLM reads an empty tools array as an omitted one, unless tool_choice names a tool.
	if len(tools) == 0 && toolChoice.GetFunction() == nil {
		tools = nil
	}
	if !isToolChoiceNone(toolChoice) && tools != nil {
		create := createToolCalls
		if parallel := c.req.ParallelToolCalls; parallel != nil && !*parallel {
			create = createSingleToolCall
		}
		toolCalls, completionTokens, err :=
			create(tools, toolChoice, &c.runtime.Config().ToolCalls, c.runtime.GetRandom(), c.runtime.GetTokenizer(), c.toolIDPrefix)
		finishReason := common.ToolsFinishReason
		return toolCalls, completionTokens, finishReason, err
	}
	return nil, 0, "", nil
}

var _ RequestContext = (*chatCompletionReqCtx)(nil)

// Implementation of ResponseContext for /chat/completions requests
type chatCompletionsResponseCtx struct {
	baseResponseContext
	// tool calls to be sent in the response
	toolsCalls []api.ToolCall
	// Number of generated tokens assigned to the reasoning prefix.
	reasoningTokenCount int
	// ecTransferParams holds simulated encoder-cache transfer params per mm hash
	ecTransferParams map[string]api.ECTransferParams
	// sendAudio is true when the client requested the "audio" output modality
	sendAudio bool
}

func (respCtx *chatCompletionsResponseCtx) ToolCalls() []api.ToolCall {
	return respCtx.toolsCalls
}

func (respCtx *chatCompletionsResponseCtx) ReasoningTokenCount() int {
	return respCtx.reasoningTokenCount
}

func (respCtx *chatCompletionsResponseCtx) ECTransferParams() map[string]api.ECTransferParams {
	return respCtx.ecTransferParams
}

func (respCtx *chatCompletionsResponseCtx) HasAudioOutput() bool {
	return respCtx.sendAudio
}

var _ ResponseContext = (*chatCompletionsResponseCtx)(nil)
