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

package api

// TokenizeRequest is a request to /tokenize endpoint.
// Should contain either a prompt or messages, not both.
type TokenizeRequest struct {
	// Model is the model for tokenization
	Model string `json:"model"`
	// Prompt is the text to tokenize; nil when the request has no prompt field
	Prompt *string `json:"prompt"`
	// Messages is an array of messages to tokenize
	Messages []Message `json:"messages"`
	// ReturnTokenStrs requests the token strings alongside the token ids
	ReturnTokenStrs bool `json:"return_token_strs"`
}

// TokenizeResponse is a response for tokenize request
type TokenizeResponse struct {
	// MaxModelLen is max model length as defined in the configuration
	MaxModelLen int `json:"max_model_len"`
	// Count is the number of returned tokens
	Count int `json:"count"`
	// Tokens are an array of tokens - the result of request tokenization
	Tokens []uint32 `json:"tokens"`
	// TokenStrs are the token strings, set by an engine that supports return_token_strs
	TokenStrs []string `json:"token_strs"`
}

// DetokenizeRequest is a request to POST /detokenize.
// Tokens is nil when the field is absent.
type DetokenizeRequest struct {
	// Model is the model to decode with. Empty means the served model.
	Model string `json:"model"`
	// Tokens are the token ids to decode.
	Tokens *[]uint32 `json:"tokens"`
}

// DetokenizeResponse is the body of a /detokenize response.
type DetokenizeResponse struct {
	// Prompt is the text decoded from Tokens.
	Prompt string `json:"prompt"`
}

// VersionResponse is the body of GET /version.
type VersionResponse struct {
	// Version is the vLLM version the simulator reports.
	Version string `json:"version"`
}
