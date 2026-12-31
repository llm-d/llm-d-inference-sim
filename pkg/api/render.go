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

// Contains structures and functions related to requests for all supported APIs
package api

import (
	"encoding/json"

	"github.com/valyala/fasthttp"
)

type RenderRequest interface {
	Model() string
	Endpoint() string
	IsMultiModal() bool
}

func NewTextCompletionsRenderRequest(model, prompt string) TextCompletionsRenderRequest {
	return TextCompletionsRenderRequest{
		baseRenderRequest: baseRenderRequest{
			ModelName: model,
			endpoint:  "/v1/completions",
		},
		Prompt: prompt,
	}
}

// RenderTools carries a chat request's tools and tool_choice as the client
// sent them, for the render service. Both stay raw JSON: the chat template
// renders tool definitions into the prompt, and re-encoding them through the
// typed Tool would reorder parameter keys and drop fields it does not model.
// The remaining fields are the client's chat template options, kept raw so the
// render service applies its own defaults and validation to them. A nil field
// means the request did not set it.
type RenderTools struct {
	Tools      json.RawMessage
	ToolChoice json.RawMessage

	AddGenerationPrompt  json.RawMessage
	ContinueFinalMessage json.RawMessage
	AddSpecialTokens     json.RawMessage
	Documents            json.RawMessage
	ChatTemplate         json.RawMessage
	ChatTemplateKwargs   json.RawMessage
	ReasoningEffort      json.RawMessage
}

func NewChatCompletionsRenderRequest(model string, messages []Message, tools RenderTools, mmPayload string) ChatCompletionsRenderRequest {
	return ChatCompletionsRenderRequest{
		baseRenderRequest: baseRenderRequest{
			ModelName: model,
			endpoint:  "/v1/chat/completions",
		},
		Messages:   messages,
		Tools:      tools.Tools,
		ToolChoice: tools.ToolChoice,
		MMPayload:  mmPayload,

		AddGenerationPrompt:  tools.AddGenerationPrompt,
		ContinueFinalMessage: tools.ContinueFinalMessage,
		AddSpecialTokens:     tools.AddSpecialTokens,
		Documents:            tools.Documents,
		ChatTemplate:         tools.ChatTemplate,
		ChatTemplateKwargs:   tools.ChatTemplateKwargs,
		ReasoningEffort:      tools.ReasoningEffort,
	}
}

type baseRenderRequest struct {
	ModelName string `json:"model"`
	endpoint  string `json:"-"`
}

func (b *baseRenderRequest) Model() string {
	return b.ModelName
}

func (b *baseRenderRequest) Endpoint() string {
	return b.endpoint
}

func (b *baseRenderRequest) IsMultiModal() bool {
	return false
}

// TextCompletionsRenderRequest contains text completions render request related information
type TextCompletionsRenderRequest struct {
	baseRenderRequest

	// Prompt defines request's content
	Prompt string `json:"prompt"`
	// AddSpecialTokens set to false renders the prompt without special tokens such as BOS.
	AddSpecialTokens *bool `json:"add_special_tokens,omitempty"`
}

// ChatCompletionsRenderRequest contains chat completions render request related information
type ChatCompletionsRenderRequest struct {
	baseRenderRequest

	// Messages list of request's Messages
	Messages []Message `json:"messages"`

	// Tools and ToolChoice come from the client's request (see RenderTools).
	// ToolChoice is forwarded with its original meaning. vLLM validates it
	// against its tool-calling configuration and treats tools without one as
	// "auto"; depending on the model's template and the server's options, it
	// can also change what is rendered.
	Tools      json.RawMessage `json:"tools,omitempty"`
	ToolChoice json.RawMessage `json:"tool_choice,omitempty"`

	// MMPayload is the client's resolved mm_payload; empty when the client sent
	// neither mm_payload nor return_mm_kwargs.
	MMPayload string `json:"mm_payload,omitempty"`

	AddGenerationPrompt  json.RawMessage `json:"add_generation_prompt,omitempty"`
	ContinueFinalMessage json.RawMessage `json:"continue_final_message,omitempty"`
	AddSpecialTokens     json.RawMessage `json:"add_special_tokens,omitempty"`
	Documents            json.RawMessage `json:"documents,omitempty"`
	ChatTemplate         json.RawMessage `json:"chat_template,omitempty"`
	ChatTemplateKwargs   json.RawMessage `json:"chat_template_kwargs,omitempty"`
	ReasoningEffort      json.RawMessage `json:"reasoning_effort,omitempty"`
}

func (c *ChatCompletionsRenderRequest) IsMultiModal() bool {
	for _, msg := range c.Messages {
		for _, block := range msg.Content.Structured {
			if block.Type == "image_url" || block.Type == "video_url" || block.Type == "audio_url" {
				return true
			}
		}
	}
	return false
}

type RenderResponse struct {
	TokenIDs []uint32          `json:"token_ids"`
	Features *RenderMMFeatures `json:"features,omitempty"`
}

type RenderMMFeatures struct {
	MMHashes       map[string][]string            `json:"mm_hashes"`
	MMPlaceholders map[string][]RenderPlaceholder `json:"mm_placeholders"`
	KwargsData     map[string][]string            `json:"kwargs_data"`
	MMMetadata     map[string][]string            `json:"mm_metadata"`
}

type RenderMMPayload struct {
	MMPayload      json.RawMessage `json:"mm_payload"`
	ReturnMMKwargs json.RawMessage `json:"return_mm_kwargs"`
}

const (
	MMPayloadTensors = "tensors"
	MMPayloadNone    = "none"
)

// Resolve returns the mm_payload to render with, applying the return_mm_kwargs
// alias. It returns an empty string when the client sent neither field.
func (p *RenderMMPayload) Resolve() (string, *Error) {
	if p.MMPayload == nil {
		if p.ReturnMMKwargs == nil {
			return "", nil
		}
		var returnMMKwargs *bool
		if err := json.Unmarshal(p.ReturnMMKwargs, &returnMMKwargs); err != nil {
			serverErr := NewError("return_mm_kwargs must be a boolean", fasthttp.StatusBadRequest, nil)
			return "", &serverErr
		}
		if returnMMKwargs != nil && !*returnMMKwargs {
			return MMPayloadNone, nil
		}
		return "", nil
	}
	var mmPayload string
	if err := json.Unmarshal(p.MMPayload, &mmPayload); err != nil || (mmPayload != MMPayloadTensors && mmPayload != MMPayloadNone) {
		serverErr := NewError("mm_payload must be 'tensors' or 'none'", fasthttp.StatusBadRequest, nil)
		return "", &serverErr
	}
	return mmPayload, nil
}

type RenderPlaceholder struct {
	Offset int `json:"offset"`
	Length int `json:"length"`
}
