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
	"encoding/json"
	"fmt"
	"math/big"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/valyala/fasthttp"
)

const (
	chatCompletionsPath     = "/v1/chat/completions"
	completionsPath         = "/v1/completions"
	embeddingsPath          = "/v1/embeddings"
	tokenizePath            = "/tokenize"
	messagesPath            = "/v1/messages"
	messagesCountTokensPath = "/v1/messages/count_tokens"
	responsesPath           = "/v1/responses"
)

func (v *strictRequestValidator) validateFields(fields map[string]json.RawMessage, path string) *api.Error {
	switch path {
	case embeddingsPath:
		return nil
	case tokenizePath:
		return validateTokenizeFields(fields)
	case messagesPath:
		return validateAnthropicFields(fields, true)
	case messagesCountTokensPath:
		return validateAnthropicFields(fields, false)
	case responsesPath:
		return validateResponsesFields(fields)
	case chatCompletionsPath, completionsPath:
		return validateSamplingAndCompletionFields(fields, path)
	default:
		return nil
	}
}

func validateSamplingAndCompletionFields(fields map[string]json.RawMessage, path string) *api.Error {
	if path == chatCompletionsPath {
		if isBoolLiteral(fields["reasoning_effort"]) {
			return badRequest("reasoning_effort must not be a boolean", nil)
		}
		if isBoolLiteral(fields["max_completion_tokens"]) {
			return badRequest("max_completion_tokens must not be a boolean", nil)
		}
	}
	if isBoolLiteral(fields["max_tokens"]) {
		return badRequest("max_tokens must not be a boolean", nil)
	}
	if path == chatCompletionsPath {
		if err := validateChatRequest(fields); err != nil {
			return err
		}
	}

	if n, ok := integerField(fields, "n"); ok && n.Cmp(big.NewInt(1)) < 0 {
		return badRequest(fmt.Sprintf("n must be an integer >= 1, got %d.", n), nil)
	}

	var bias map[string]json.RawMessage
	if json.Unmarshal(fields["logit_bias"], &bias) == nil {
		keys := make([]string, 0, len(bias))
		for key := range bias {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			parsed, ok := new(big.Int).SetString(strings.TrimSpace(key), 10)
			if !ok || parsed.Sign() < 0 {
				return badRequest(fmt.Sprintf("logit_bias must have non-negative integer keys, got %q", key), nil)
			}
		}
	}

	if value, ok := numberField(fields, "temperature"); ok && value < 0 {
		return badRequest(fmt.Sprintf("temperature must be a non-negative finite number, got %s.", formatFloat(value)), nil)
	}
	if value, ok := numberField(fields, "top_p"); ok && (value <= 0 || value > 1) {
		return badRequest(fmt.Sprintf("top_p must be in (0, 1], got %s.", formatFloat(value)), nil)
	}
	if value, ok := numberField(fields, "min_p"); ok && (value < 0 || value > 1) {
		return badRequest(fmt.Sprintf("min_p must be in [0, 1], got %s.", formatFloat(value)), nil)
	}
	if value, ok := integerField(fields, "top_k"); ok && value.Cmp(big.NewInt(-1)) != 0 && value.Cmp(big.NewInt(1)) < 0 {
		return badRequest(fmt.Sprintf("top_k must be -1 (disable) or at least 1, got %d.", value), nil)
	}
	if value, ok := numberField(fields, "frequency_penalty"); ok && (value < -2 || value > 2) {
		return badRequest(fmt.Sprintf("frequency_penalty must be in [-2, 2], got %s.", formatFloat(value)), nil)
	}
	if value, ok := numberField(fields, "presence_penalty"); ok && (value < -2 || value > 2) {
		return badRequest(fmt.Sprintf("presence_penalty must be in [-2, 2], got %s.", formatFloat(value)), nil)
	}
	if value, ok := numberField(fields, "repetition_penalty"); ok && (value <= 0 || value > 2) {
		return badRequest(fmt.Sprintf("repetition_penalty must be in (0, 2] (1.0 = no penalty), got %s.", formatFloat(value)), nil)
	}

	effectiveMax, hasEffectiveMax := integerField(fields, "max_tokens")
	if path == completionsPath {
		// CompletionRequest.max_tokens defaults to 16; chat has no default.
		if !hasEffectiveMax {
			effectiveMax, hasEffectiveMax = big.NewInt(16), true
		}
		if effectiveMax.Sign() <= 0 {
			return badRequest("max_tokens must be positive", nil)
		}
	}
	if maxComp, ok := integerField(fields, "max_completion_tokens"); ok && path == chatCompletionsPath {
		effectiveMax, hasEffectiveMax = maxComp, true
	}
	if minTokens, ok := integerField(fields, "min_tokens"); ok {
		if minTokens.Sign() < 0 {
			return badRequest(fmt.Sprintf("min_new_tokens must be in [0, max_new_tokens], got %d.", minTokens), nil)
		}
		if hasEffectiveMax && minTokens.Cmp(effectiveMax) > 0 {
			return badRequest(fmt.Sprintf("min_new_tokens must be in [0, max_new_tokens(%d)], got %d.", effectiveMax, minTokens), nil)
		}
	}
	return nil
}

func validateTokenizeFields(fields map[string]json.RawMessage) *api.Error {
	hasPrompt := nonNull(fields["prompt"])
	hasMessages := nonNull(fields["messages"])
	if hasPrompt == hasMessages {
		return badRequest("Exactly one of 'prompt' or 'messages' must be provided.", nil)
	}
	return nil
}

// validateChatRequest applies SGLang's chat serving checks on messages, tool_choice and
// response_format, which run before sampling validation.
func validateChatRequest(fields map[string]json.RawMessage) *api.Error {
	type tool struct {
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	var messages []struct {
		Role  string `json:"role"`
		Tools []tool `json:"tools"`
	}
	_ = json.Unmarshal(fields["messages"], &messages)
	if len(messages) == 0 {
		return badRequest("Messages cannot be empty.", nil)
	}

	var tools []tool
	_ = json.Unmarshal(fields["tools"], &tools)
	for _, message := range messages {
		if message.Role == "root" || message.Role == "system" || message.Role == "developer" {
			tools = append(tools, message.Tools...)
		}
	}
	if string(fields["tool_choice"]) == `"required"` && len(tools) == 0 {
		return badRequest("Tools cannot be empty if tool choice is set to required.", nil)
	}
	var choice tool
	if nonNull(fields["tool_choice"]) && json.Unmarshal(fields["tool_choice"], &choice) == nil {
		if len(tools) == 0 {
			return badRequest("Tools cannot be empty if tool choice is set to a specific tool.", nil)
		}
		if !slices.ContainsFunc(tools, func(t tool) bool { return t.Function.Name == choice.Function.Name }) {
			return badRequest(fmt.Sprintf("Tool '%s' not found in tools list.", choice.Function.Name), nil)
		}
	}

	// A top-level schema is used only when json_schema is absent.
	var format struct {
		Type       string          `json:"type"`
		Schema     json.RawMessage `json:"schema"`
		JSONSchema *struct {
			Schema json.RawMessage `json:"schema"`
		} `json:"json_schema"`
	}
	_ = json.Unmarshal(fields["response_format"], &format)
	if format.Type == "json_schema" {
		schema := format.Schema
		if format.JSONSchema != nil {
			schema = format.JSONSchema.Schema
		}
		if !nonNull(schema) {
			return badRequest("schema_ is required for json_schema response format request.", nil)
		}
	}
	return nil
}

func validateAnthropicFields(fields map[string]json.RawMessage, isMessages bool) *api.Error {
	if isMessages {
		if stringField(fields, "model") == "" {
			return badRequest("Model is required", nil)
		}
		if maxTokens, ok := integerField(fields, "max_tokens"); ok && maxTokens.Sign() <= 0 {
			return badRequest("max_tokens must be positive", nil)
		}
	}
	var thinking struct {
		Type         string  `json:"type"`
		BudgetTokens *int64  `json:"budget_tokens"`
		Display      *string `json:"display"`
	}
	if nonNull(fields["thinking"]) && json.Unmarshal(fields["thinking"], &thinking) == nil {
		switch {
		case thinking.Type == "enabled" && thinking.BudgetTokens != nil && *thinking.BudgetTokens < 1024:
			return badRequest(fmt.Sprintf("thinking.budget_tokens must be >= 1024 (got %d)", *thinking.BudgetTokens), nil)
		case thinking.Type != "enabled" && thinking.BudgetTokens != nil:
			return badRequest(fmt.Sprintf("thinking.budget_tokens is not allowed when thinking.type is '%s'", thinking.Type), nil)
		case thinking.Type == "disabled" && thinking.Display != nil:
			return badRequest("thinking.display is not allowed when thinking.type is 'disabled'", nil)
		}
	}
	return nil
}

func validateResponsesFields(fields map[string]json.RawMessage) *api.Error {
	var tools []struct {
		Type string `json:"type"`
		Name string `json:"name"`
	}
	if nonNull(fields["tools"]) && json.Unmarshal(fields["tools"], &tools) == nil {
		for _, tool := range tools {
			if tool.Type == "function" && tool.Name == "" {
				return badRequest("Function tools must include a name.", nil)
			}
		}
	}
	return nil
}

func badRequest(message string, param *string) *api.Error {
	err := api.NewError(message, fasthttp.StatusBadRequest, param)
	return &err
}

func nonNull(raw json.RawMessage) bool {
	return len(raw) != 0 && string(raw) != "null"
}

func isBoolLiteral(raw json.RawMessage) bool {
	s := string(raw)
	return s == "true" || s == "false"
}

func stringField(fields map[string]json.RawMessage, name string) string {
	var value string
	_ = json.Unmarshal(fields[name], &value)
	return value
}

func numberField(fields map[string]json.RawMessage, name string) (float64, bool) {
	raw := fields[name]
	if !nonNull(raw) {
		return 0, false
	}
	var number json.Number
	if err := json.Unmarshal(raw, &number); err != nil {
		return 0, false
	}
	value, err := number.Float64()
	return value, err == nil
}

func integerField(fields map[string]json.RawMessage, name string) (*big.Int, bool) {
	raw := fields[name]
	rational, ok := new(big.Rat).SetString(string(raw))
	if !ok || !rational.IsInt() {
		return new(big.Int), false
	}
	return rational.Num(), true
}

func formatFloat(value float64) string {
	formatted := strconv.FormatFloat(value, 'f', -1, 64)
	if !strings.ContainsAny(formatted, ".eE") {
		formatted += ".0"
	}
	return formatted
}
