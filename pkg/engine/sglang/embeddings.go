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

import "github.com/llm-d/llm-d-inference-sim/pkg/api"

// EmbeddingInputLimit embeds every token of every input. SGLang's embeddings
// request has no truncate_prompt_tokens, so that field is ignored whatever it
// holds. docs/engine-backends.md lists the input length limit as a gap.
func (Engine) EmbeddingInputLimit(*api.EmbeddingRequest, int) (func(int, bool) (int, *api.Error), *api.Error) {
	return func(tokenCount int, _ bool) (int, *api.Error) { return tokenCount, nil }, nil
}
