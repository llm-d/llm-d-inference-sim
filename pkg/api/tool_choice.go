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

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"maps"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
)

// ToolChoice is a wrapper around ChatCompletionToolChoiceOptionUnionParam that
// provides custom JSON unmarshalling logic to correctly handle
// the union type.
type ToolChoice struct {
	openai.ChatCompletionToolChoiceOptionUnionParam
	// flatFunction is set when a named function came in the Responses API
	// shape, which chat completions rejects
	flatFunction bool
}

// IsFlatFunction reports whether a named function came in the Responses API
// shape {"type":"function","name":"..."} instead of the chat completions shape.
func (t ToolChoice) IsFlatFunction() bool {
	return t.flatFunction
}

// MarshalJSON forwards the marshalling process to the embedded
// ChatCompletionToolChoiceOptionUnionParam's MarshalJSON method,
// which is known to work correctly.
func (t ToolChoice) MarshalJSON() ([]byte, error) {
	return t.ChatCompletionToolChoiceOptionUnionParam.MarshalJSON()
}

// UnmarshalJSON provides custom logic to correctly deserialize the JSON data
// into the appropriate field of the embedded union type. It inspects the JSON
// structure to determine if it's a simple string or a complex object with a
// 'type' discriminator field.
func (t *ToolChoice) UnmarshalJSON(data []byte) error {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return errors.New("empty ToolChoice")
	}
	if bytes.Equal(trimmed, []byte("null")) {
		*t = ToolChoice{}
		return nil
	}

	// If the input is a simple string (e.g., "auto", "none", "required"),
	// unmarshal it into the OfAuto field.
	if trimmed[0] == '"' {
		var strValue string
		if err := json.Unmarshal(trimmed, &strValue); err != nil {
			return err
		}
		*t = ToolChoice{ChatCompletionToolChoiceOptionUnionParam: openai.ChatCompletionToolChoiceOptionUnionParam{
			OfAuto: param.NewOpt(strValue),
		}}
		return nil
	}

	// If the input is a JSON object, we need to determine its type.
	// We use a temporary struct to detect the 'type' field.
	var typeDetector struct {
		Type string `json:"type"`
	}

	// We only care about the type field, ignore other fields
	if err := json.Unmarshal(trimmed, &typeDetector); err != nil {
		return fmt.Errorf("failed to detect type for ToolChoice: %w", err)
	}

	// Based on the detected type, unmarshal the data into the correct struct.
	switch typeDetector.Type {
	case toolChoiceTypeFunction:
		// Responses API uses a flat shape {"type":"function","name":"..."}.
		// Chat completions uses {"type":"function","function":{"name":"..."}}.
		var flat struct {
			Type     string `json:"type"`
			Name     string `json:"name"`
			Function *struct {
				Name string `json:"name"`
			} `json:"function"`
		}
		if err := json.Unmarshal(trimmed, &flat); err != nil {
			return err
		}
		name := flat.Name
		if flat.Function != nil && flat.Function.Name != "" {
			name = flat.Function.Name
		}
		if name == "" {
			return errors.New("tool_choice function requires a name")
		}
		*t = NewToolChoiceFunction(name)
		t.flatFunction = flat.Function == nil
	case "custom":
		var customChoice openai.ChatCompletionNamedToolChoiceCustomParam
		if err := customChoice.UnmarshalJSON(trimmed); err != nil {
			return err
		}
		if customChoice.Custom.Name == "" {
			var flat openai.ChatCompletionNamedToolChoiceCustomCustomParam
			if err := flat.UnmarshalJSON(trimmed); err == nil {
				customChoice.Custom = flat
			}
		}
		*t = ToolChoice{ChatCompletionToolChoiceOptionUnionParam: openai.ChatCompletionToolChoiceOptionUnionParam{
			OfCustomToolChoice: &customChoice,
		}}
	case "allowed_tools":
		var allowedToolsChoice openai.ChatCompletionAllowedToolChoiceParam
		if err := allowedToolsChoice.UnmarshalJSON(trimmed); err != nil {
			return err
		}
		if allowedToolsChoice.AllowedTools.Mode == "" && allowedToolsChoice.AllowedTools.Tools == nil {
			var flat openai.ChatCompletionAllowedToolsParam
			if err := flat.UnmarshalJSON(trimmed); err == nil {
				allowedToolsChoice.AllowedTools = flat
			}
		}
		*t = ToolChoice{ChatCompletionToolChoiceOptionUnionParam: openai.ChatCompletionToolChoiceOptionUnionParam{
			OfAllowedTools: &allowedToolsChoice,
		}}
	default:
		return fmt.Errorf("unknown ToolChoice type: %s", typeDetector.Type)
	}

	return nil
}

func (t ToolChoice) responsesChoice(hasTools bool) responses.ResponseNewParamsToolChoiceUnion {
	if fn := t.GetFunction(); fn != nil {
		return responses.ResponseNewParamsToolChoiceUnion{
			OfFunctionTool: &responses.ToolChoiceFunctionParam{Name: fn.Name},
		}
	}
	if custom := t.OfCustomToolChoice; custom != nil && custom.Custom.Name != "" {
		return responses.ResponseNewParamsToolChoiceUnion{
			OfCustomTool: &responses.ToolChoiceCustomParam{Name: custom.Custom.Name},
		}
	}
	if allowed := t.OfAllowedTools; allowed != nil {
		settings := allowed.AllowedTools
		if settings.Mode == toolChoiceAutoValue || settings.Mode == toolChoiceRequiredValue {
			tools := make([]map[string]any, len(settings.Tools))
			for i, tool := range settings.Tools {
				tools[i] = tool
				nested, _ := tool["function"].(map[string]any)
				if name, ok := nested["name"].(string); tool["type"] == toolChoiceTypeFunction && ok && name != "" {
					tools[i] = maps.Clone(tool)
					delete(tools[i], "function")
					tools[i]["name"] = name
				}
			}
			return responses.ResponseNewParamsToolChoiceUnion{
				OfAllowedTools: &responses.ToolChoiceAllowedParam{
					Mode:  responses.ToolChoiceAllowedMode(settings.Mode),
					Tools: tools,
				},
			}
		}
	}
	mode := t.OfAuto.Or(toolChoiceAutoValue)
	if mode != toolChoiceNoneValue && mode != toolChoiceRequiredValue {
		mode = toolChoiceNoneValue
		if hasTools {
			mode = toolChoiceAutoValue
		}
	}
	return responses.ResponseNewParamsToolChoiceUnion{OfToolChoiceMode: param.NewOpt(responses.ToolChoiceOptions(mode))}
}

func NewToolChoiceAuto() ToolChoice {
	return ToolChoice{ChatCompletionToolChoiceOptionUnionParam: openai.ChatCompletionToolChoiceOptionUnionParam{
		OfAuto: param.NewOpt(toolChoiceAutoValue),
	}}
}

func NewToolChoiceRequired() ToolChoice {
	return ToolChoice{ChatCompletionToolChoiceOptionUnionParam: openai.ChatCompletionToolChoiceOptionUnionParam{
		OfAuto: param.NewOpt(toolChoiceRequiredValue),
	}}
}

func NewToolChoiceNone() ToolChoice {
	return ToolChoice{ChatCompletionToolChoiceOptionUnionParam: openai.ChatCompletionToolChoiceOptionUnionParam{
		OfAuto: param.NewOpt(toolChoiceNoneValue),
	}}
}

func NewToolChoiceFunction(name string) ToolChoice {
	return ToolChoice{ChatCompletionToolChoiceOptionUnionParam: openai.ChatCompletionToolChoiceOptionUnionParam{
		OfFunctionToolChoice: &openai.ChatCompletionNamedToolChoiceParam{
			Function: openai.ChatCompletionNamedToolChoiceFunctionParam{Name: name},
		},
	}}
}

const (
	toolChoiceAutoValue     = "auto"
	toolChoiceRequiredValue = "required"
	toolChoiceNoneValue     = "none"
	toolChoiceTypeFunction  = "function"
)
