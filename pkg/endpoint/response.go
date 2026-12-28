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
	"sync"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

const (
	ResponseStatusCreated = "created"
	ResponseEndOfTokens   = "eot"
)

type ResponseInfo struct {
	Tokens    *api.Tokenized
	RespCtx   ResponseContext
	Err       *api.Error
	ToolCall  *api.ToolCall
	Status    string
	ChoiceIdx int
}

type ResponseContext interface {
	RequestContext() RequestContext
	RequestID() string
	UsageData() *api.Usage
	DisplayModel() string
	DoRemotePrefill() bool
	// PrefillKVParams returns the kv_transfer_params of a prefill response, whose
	// lease starts at the call, and nil when the request is not a prefill.
	PrefillKVParams() *api.KVTransferParams
	NumberCachedPromptTokens() int
	ResponseTokens() *api.Tokenized
	ReasoningTokenCount() int
	FinishReason() *string
	SendUsageData() bool
	ToolCalls() []api.ToolCall
	Instructions() *string
	CreationTime() int64
	SetCreationTime(int64)
	TopLogprobs() *int
	ECTransferParams() map[string]api.ECTransferParams
	// MMItems returns the request's multimodal items in prompt order, in
	// encoder-only mode only.
	MMItems() []MMItem
	SendImage() bool
	// HasAudioOutput reports whether this response should include audio in
	// the message (chat completions with modalities containing "audio").
	HasAudioOutput() bool
	setWG(*sync.WaitGroup)
	Done()
	// abortAfter ends the response after the first n tokens it streams, with
	// the abort finish reason, unless it streams fewer.
	abortAfter(n int)
}

type baseResponseContext struct {
	// the corresponding request
	reqCtx RequestContext
	// the ID of the request
	id string
	// creation time of the response
	created int64
	// indicates whether do_remote_prefill field is true in the request
	remotePrefill bool
	// indicates whether do_remote_decode field is true in the request
	remoteDecode bool
	// the number of prompt tokens that are in the local KV Cache
	nCachedPromptTokens int
	// tokenized content to be sent in the response
	respTokens *api.Tokenized
	// display model name returned to the client and used in metrics. It is either the first alias
	// from --served-model-name (for a base-model request) or the LoRA adapter name (for a LoRA request)
	displayModelName string
	// a pointer to a string that represents finish reason, can be nil or stop or length, ...
	finishReasonPtr *string
	// usage (tokens statistics) for this response
	usage *api.Usage
	// indicates whether to send usage data in this response
	sendUsage bool
	// number of logprob options to include or nil if no logprobs needed
	nLogprobs *int
	// multimodal items of the request, set in encoder-only mode
	mmItems []MMItem
	// wait group of this response
	wg *sync.WaitGroup
}

func newBaseResponseContext(reqCtx RequestContext, displayModel string, responseTokens *api.Tokenized,
	finishReason *string, usageData *api.Usage, sendUsageData bool, logprobs *int, id string,
	doRemotePrefill bool, doRemoteDecode bool, nCachedPromptTokens int) baseResponseContext {
	return baseResponseContext{
		reqCtx:              reqCtx,
		respTokens:          responseTokens,
		displayModelName:    displayModel,
		finishReasonPtr:     finishReason,
		usage:               usageData,
		sendUsage:           sendUsageData,
		nLogprobs:           logprobs,
		id:                  id,
		remotePrefill:       doRemotePrefill,
		remoteDecode:        doRemoteDecode,
		nCachedPromptTokens: nCachedPromptTokens,
	}
}

func (respCtx *baseResponseContext) RequestContext() RequestContext {
	return respCtx.reqCtx
}
func (respCtx *baseResponseContext) UsageData() *api.Usage {
	return respCtx.usage
}
func (respCtx *baseResponseContext) DisplayModel() string {
	return respCtx.displayModelName
}
func (respCtx *baseResponseContext) RequestID() string {
	return respCtx.id
}
func (respCtx *baseResponseContext) DoRemotePrefill() bool {
	return respCtx.remotePrefill
}
func (respCtx *baseResponseContext) PrefillKVParams() *api.KVTransferParams {
	if !respCtx.remoteDecode {
		return nil
	}
	return api.BuildPrefillKVTransferParams(respCtx.reqCtx.kvLeaseDuration())
}
func (respCtx *baseResponseContext) NumberCachedPromptTokens() int {
	return respCtx.nCachedPromptTokens
}
func (respCtx *baseResponseContext) ResponseTokens() *api.Tokenized {
	return respCtx.respTokens
}
func (respCtx *baseResponseContext) ReasoningTokenCount() int { return 0 }
func (respCtx *baseResponseContext) FinishReason() *string {
	return respCtx.finishReasonPtr
}
func (respCtx *baseResponseContext) SendUsageData() bool {
	return respCtx.sendUsage
}
func (respCtx *baseResponseContext) SetCreationTime(creationTime int64) {
	respCtx.created = creationTime
}
func (respCtx *baseResponseContext) CreationTime() int64 {
	return respCtx.created
}
func (respCtx *baseResponseContext) TopLogprobs() *int {
	return respCtx.nLogprobs
}

func (respCtx *baseResponseContext) Instructions() *string {
	return nil
}

func (respCtx *baseResponseContext) ECTransferParams() map[string]api.ECTransferParams {
	return nil
}

func (respCtx *baseResponseContext) MMItems() []MMItem {
	return respCtx.mmItems
}

func (b *baseResponseContext) Done() {
	b.wg.Done()
}
func (b *baseResponseContext) setWG(wg *sync.WaitGroup) {
	b.wg = wg
}
func (b *baseResponseContext) SendImage() bool {
	return b.reqCtx.Request().SendImage()
}
func (b *baseResponseContext) HasAudioOutput() bool { return false }

// RespIsEmpty reports whether respCtx carries no tokens and no tool calls.
func RespIsEmpty(respCtx ResponseContext) bool {
	tokens := respCtx.ResponseTokens()
	if tokens == nil {
		return len(respCtx.ToolCalls()) == 0
	}
	return len(tokens.Tokens) == 0
}
