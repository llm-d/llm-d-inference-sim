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
	"encoding/json"
	"fmt"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

// EmbeddingInputLimit applies truncate_prompt_tokens and then the context
// window check to each input, in vLLM's order. truncate_prompt_tokens keeps
// the leading tokens, -1 meaning as many as the window holds. Without it, an
// input longer than the window is rejected: an embedding has no output tokens,
// so maxModelLen tokens fit.
func (Engine) EmbeddingInputLimit(req *api.EmbeddingRequest, maxModelLen int) (func(int, bool) (int, *api.Error), *api.Error) {
	truncate, err := truncatePromptTokens(req.TruncatePromptTokens, maxModelLen)
	if err != nil {
		return nil, err
	}
	return func(tokenCount int, isText bool) (int, *api.Error) {
		kept := tokenCount
		if truncate != nil {
			kept = min(tokenCount, *truncate)
		}
		if kept == 0 {
			err := api.NewError("The decoder prompt cannot be empty", fasthttp.StatusBadRequest, nil)
			return 0, &err
		}
		if kept > maxModelLen {
			return 0, inputTooLong(kept, maxModelLen, isText)
		}
		return kept, nil
	}, nil
}

// truncatePromptTokens returns the number of tokens truncate_prompt_tokens
// keeps of each input, or nil when the request does not set it. Only a JSON
// integer of at least -1 is taken, where vLLM also coerces values such as
// "2" and 2.0. vLLM rejects the rest while it parses the body; the message
// for that case is the simulator's own.
func truncatePromptTokens(raw json.RawMessage, maxModelLen int) (*int, *api.Error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	const name = "truncate_prompt_tokens"
	var truncate int
	if json.Unmarshal(raw, &truncate) != nil || truncate < -1 {
		param := "body." + name
		err := api.NewError(name+" must be an integer of at least -1, got "+string(raw)+".", fasthttp.StatusBadRequest, &param)
		return nil, &err
	}
	if truncate > maxModelLen {
		param := name
		err := api.NewError(fmt.Sprintf("%s=%d cannot be greater than max_model_len = %d. Please request a smaller truncation size. (parameter=%s, value=%d)",
			name, truncate, maxModelLen, name, truncate), fasthttp.StatusBadRequest, &param)
		return nil, &err
	}
	if truncate == -1 {
		truncate = maxModelLen
	}
	return &truncate, nil
}

// inputTooLong returns vLLM's rejection of an input longer than the context
// window. vLLM stops tokenizing text one token past the window, so the count
// it reports for text is a lower bound.
func inputTooLong(tokenCount int, maxModelLen int, isText bool) *api.Error {
	if isText {
		tokenCount = maxModelLen + 1
	}
	qualifier := ""
	if tokenCount == maxModelLen+1 {
		qualifier = "at least "
	}
	param := "input_tokens"
	err := api.NewError(fmt.Sprintf("This model's maximum context length is %d tokens. However, your prompt contains %s%d input tokens, "+
		"which exceeds this limit even without any output tokens. Please reduce the length of the input prompt. (parameter=%s, value=%d)",
		maxModelLen, qualifier, tokenCount, param, tokenCount), fasthttp.StatusBadRequest, &param)
	return &err
}
