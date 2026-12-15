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
	"fmt"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

// SGLang keeps one token for the first output and five more out of the context
// length.
const reservedContextTokens = 6

// EmbeddingInputLimit rejects an input longer than SGLang's input limit.
// SGLang's embeddings request has no truncate_prompt_tokens, so that field is
// ignored whatever it holds.
func (Engine) EmbeddingInputLimit(_ *api.EmbeddingRequest, contextLen int) (func(int, bool) (int, *api.Error), *api.Error) {
	maxInputLen := contextLen - reservedContextTokens
	return func(tokenCount int, _ bool) (int, *api.Error) {
		if tokenCount <= maxInputLen {
			return tokenCount, nil
		}
		// SGLang reports the input limit, not the context length, as the maximum context length.
		err := api.NewError(fmt.Sprintf("Input length (%d tokens) exceeds the maximum allowed length (%d tokens). "+
			"This model's maximum context length is %d tokens on this server. "+
			"Use a shorter input or enable --allow-auto-truncate.", tokenCount, maxInputLen, maxInputLen),
			fasthttp.StatusBadRequest, nil)
		return 0, &err
	}, nil
}
