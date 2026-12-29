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
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// generateResponse is the body of a /generate response, and of each event of a
// streamed one.
type generateResponse struct {
	Text      string           `json:"text"`
	OutputIDs []uint32         `json:"output_ids"`
	MetaInfo  generateMetaInfo `json:"meta_info"`
}

// generateMetaInfo is the subset of SGLang's meta_info that the simulator
// reports.
type generateMetaInfo struct {
	ID string `json:"id"`
	// FinishReason is null until the output is complete.
	FinishReason     any `json:"finish_reason"`
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	CachedTokens     int `json:"cached_tokens"`
	// DPRank is null without data parallelism.
	DPRank *int `json:"dp_rank"`
}

// finishStop is the finish reason of an output that ended on its own.
type finishStop struct {
	Type string `json:"type"`
	// Matched is the token id or string that ended the output. It is null, like
	// matched_stop on the completion routes.
	Matched any `json:"matched"`
}

// finishLength is the finish reason of an output cut at the token limit.
type finishLength struct {
	Type        string `json:"type"`
	Length      int    `json:"length"`
	IgnoredStop any    `json:"ignored_stop"`
}

// finishAbort is the finish reason of a request the scheduler aborted.
type finishAbort struct {
	Type       string  `json:"type"`
	Message    string  `json:"message"`
	StatusCode int     `json:"status_code"`
	ErrType    *string `json:"err_type"`
}

// generateOutput returns the function that builds the body of each event of one
// request, or its only body when it is not streamed. Every event repeats the
// output so far. dpRank is the serving rank, nil without data parallelism.
func generateOutput(dpRank *int) func(endpoint.ResponseContext, *api.Tokenized, *string) any {
	var output api.Tokenized
	return func(respCtx endpoint.ResponseContext, tokens *api.Tokenized, finishReason *string) any {
		if tokens != nil {
			output.Append(*tokens)
		}
		outputIDs := output.Tokens
		if outputIDs == nil {
			outputIDs = []uint32{}
		}
		return &generateResponse{
			Text:      strings.Join(output.Strings, ""),
			OutputIDs: outputIDs,
			MetaInfo: generateMetaInfo{
				ID:               respCtx.RequestID(),
				FinishReason:     generateFinishReason(finishReason, output.Length()),
				PromptTokens:     respCtx.UsageData().PromptTokens,
				CompletionTokens: output.Length(),
				CachedTokens:     respCtx.NumberCachedPromptTokens(),
				DPRank:           dpRank,
			},
		}
	}
}

// generateFinishReason returns finishReason as the object sglang reports for an
// output of length tokens, or nil for an output that has not finished.
func generateFinishReason(finishReason *string, length int) any {
	switch {
	case finishReason == nil:
		return nil
	case *finishReason == common.LengthFinishReason:
		return finishLength{Type: *finishReason, Length: length}
	default:
		return finishStop{Type: *finishReason}
	}
}
