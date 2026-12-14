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
	"testing"
)

func TestSGLangStrictValidator(t *testing.T) {
	v, err := New().NewRequestValidator()
	if err != nil {
		t.Fatal(err)
	}
	if v == nil {
		t.Fatal("expected non-nil SGLang RequestValidator")
	}

	for _, tc := range []struct{ name, path, body, message string }{
		{"chat valid", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, ""},
		{"chat missing messages", chatCompletionsPath, `{"model":"m"}`, "schema validation failed"},
		{"chat negative temperature", chatCompletionsPath, `{"model":"m","messages":[],"temperature":-1}`, "schema validation failed"},
		{"chat top_k zero rejected", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"top_k":0}`, "top_k must be -1 (disable) or at least 1"},
		{"chat top_k -1 allowed", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"top_k":-1}`, ""},
		{"chat repetition_penalty > 2", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"repetition_penalty":2.5}`, "repetition_penalty must be in (0, 2]"},
		{"chat zero max_tokens allowed", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":0}`, ""},
		{"chat zero max_completion_tokens allowed", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":0}`, ""},
		{"chat negative max_tokens", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":-1}`, "schema validation failed"},
		{"chat empty messages", chatCompletionsPath, `{"model":"m","messages":[]}`, "Messages cannot be empty."},
		{"chat required without tools", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}`, "Tools cannot be empty if tool choice is set to required."},
		{"chat named tool without tools", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[],"tool_choice":{"type":"function","function":{"name":"b"}}}`, "Tools cannot be empty if tool choice is set to a specific tool."},
		{"chat named tool not in tools", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"a"}}],"tool_choice":{"type":"function","function":{"name":"b"}}}`, "Tool 'b' not found in tools list."},
		{"chat named tool in system message tools", chatCompletionsPath, `{"model":"m","messages":[{"role":"system","content":"s","tools":[{"type":"function","function":{"name":"b"}}]},{"role":"user","content":"hi"}],"tool_choice":{"type":"function","function":{"name":"b"}}}`, ""},
		{"chat required with system message tools", chatCompletionsPath, `{"model":"m","messages":[{"role":"system","content":"s","tools":[{"type":"function","function":{"name":"b"}}]},{"role":"user","content":"hi"}],"tool_choice":"required"}`, ""},
		{"chat required ignores user message tools", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi","tools":[{"type":"function","function":{"name":"b"}}]}],"tool_choice":"required"}`, "Tools cannot be empty if tool choice is set to required."},
		{"chat json_schema without schema", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"x"}}}`, "schema_ is required for json_schema response format request."},
		{"chat json_schema with top-level schema", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","schema":{"type":"object"}}}`, ""},
		{"chat boolean reasoning_effort", chatCompletionsPath, `{"model":"m","messages":[],"reasoning_effort":true}`, "schema validation failed"},
		{"chat min_tokens > max_tokens", chatCompletionsPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"min_tokens":5}`, "min_new_tokens must be in [0, max_new_tokens(4)]"},
		{"completions valid", completionsPath, `{"model":"m","prompt":"hi"}`, ""},
		{"completions zero max_tokens", completionsPath, `{"model":"m","prompt":"hi","max_tokens":0}`, "max_tokens must be positive"},
		{"completions min_tokens above default max_tokens", completionsPath, `{"model":"m","prompt":"hi","min_tokens":20}`, "min_new_tokens must be in [0, max_new_tokens(16)], got 20."},
		{"completions top_p zero", completionsPath, `{"model":"m","prompt":"hi","top_p":0}`, "top_p must be in (0, 1]"},
		{"embeddings valid", embeddingsPath, `{"model":"m","input":"hi"}`, ""},
		{"embeddings missing input", embeddingsPath, `{"model":"m"}`, "schema validation failed"},
		{"tokenize valid prompt", tokenizePath, `{"model":"m","prompt":"hi"}`, ""},
		{"tokenize valid messages", tokenizePath, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, ""},
		{"tokenize both prompt and messages", tokenizePath, `{"model":"m","prompt":"hi","messages":[{"role":"user","content":"hi"}]}`, "Exactly one of 'prompt' or 'messages' must be provided."},
		{"tokenize neither prompt nor messages", tokenizePath, `{"model":"m"}`, "Exactly one of 'prompt' or 'messages' must be provided."},
		{"messages valid", messagesPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":16}`, ""},
		{"messages empty model", messagesPath, `{"model":"","messages":[{"role":"user","content":"hi"}],"max_tokens":16}`, "Model is required"},
		{"messages non-positive max_tokens", messagesPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":0}`, "max_tokens must be positive"},
		{"messages thinking budget too small", messagesPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"thinking":{"type":"enabled","budget_tokens":100}}`, "thinking.budget_tokens must be >= 1024"},
		{"messages thinking display with disabled", messagesPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"thinking":{"type":"disabled","display":"omitted"}}`, "thinking.display is not allowed when thinking.type is 'disabled'"},
		{"messages thinking budget with adaptive", messagesPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"thinking":{"type":"adaptive","budget_tokens":2048}}`, "thinking.budget_tokens is not allowed when thinking.type is 'adaptive'"},
		{"count_tokens valid", messagesCountTokensPath, `{"model":"m","messages":[{"role":"user","content":"hi"}]}`, ""},
		{"count_tokens empty model", messagesCountTokensPath, `{"model":"","messages":[{"role":"user","content":"hi"}]}`, ""},
		{"count_tokens thinking budget with disabled", messagesCountTokensPath, `{"model":"m","messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled","budget_tokens":2048}}`, "thinking.budget_tokens is not allowed when thinking.type is 'disabled'"},
		{"responses valid", responsesPath, `{"model":"m","input":"hi"}`, ""},
		{"responses function tool missing name", responsesPath, `{"model":"m","input":"hi","tools":[{"type":"function"}]}`, "Function tools must include a name."},
		{"invalid JSON", chatCompletionsPath, `{`, "Invalid JSON request body"},
		{"unknown path ignored", "/unknown/path", `{}`, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := v.Validate([]byte(tc.body), tc.path)
			if tc.message == "" {
				if got != nil {
					t.Fatal(got)
				}
				return
			}
			if got == nil || !strings.Contains(got.Message, tc.message) {
				t.Fatalf("want %q; got %v", tc.message, got)
			}
		})
	}
}
