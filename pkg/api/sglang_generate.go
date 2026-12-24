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

package api

// SGLangGenerateResponse is the body of a response of SGLang's native
// /generate, and of each event of a streamed one.
type SGLangGenerateResponse struct {
	Text      string                 `json:"text"`
	OutputIDs []uint32               `json:"output_ids"`
	MetaInfo  SGLangGenerateMetaInfo `json:"meta_info"`
}

// SGLangGenerateMetaInfo is the subset of SGLang's meta_info that the simulator
// reports.
type SGLangGenerateMetaInfo struct {
	ID string `json:"id"`
	// FinishReason is null until the output is complete.
	FinishReason     any `json:"finish_reason"`
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	CachedTokens     int `json:"cached_tokens"`
	// DPRank is null without data parallelism.
	DPRank *int `json:"dp_rank"`
}

// SGLangFinishStop is the finish reason of an output that ended on its own.
type SGLangFinishStop struct {
	Type string `json:"type"`
	// Matched is the token id or string that ended the output. It is null, like
	// matched_stop on the completion routes.
	Matched any `json:"matched"`
}

// SGLangFinishLength is the finish reason of an output cut at the token limit.
type SGLangFinishLength struct {
	Type        string `json:"type"`
	Length      int    `json:"length"`
	IgnoredStop any    `json:"ignored_stop"`
}

// SGLangFinishAbort is the finish reason of a request the scheduler aborted.
type SGLangFinishAbort struct {
	Type       string  `json:"type"`
	Message    string  `json:"message"`
	StatusCode int     `json:"status_code"`
	ErrType    *string `json:"err_type"`
}
