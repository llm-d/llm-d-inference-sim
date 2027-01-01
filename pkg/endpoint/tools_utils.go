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
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/santhosh-tekuri/jsonschema/v5"
)

const (
	toolChoiceNone     = "none"
	toolChoiceAuto     = "auto"
	toolChoiceRequired = "required"
)

// paramTypeNull is the JSON Schema type keyword for a property whose only
// permitted value is null.
const paramTypeNull = "null"

var fakeStringArguments = []string{
	`testing`,
	`hello`,
	`Boston`,
	`sunny`,
	`temperature`,
	`cloudy`,
	`question`,
	`Yorick`,
	`silence`,
	`lifetime`,
}

// toolCallOverheadTokens is the number of tokens a tool call takes for its name, id and type.
const toolCallOverheadTokens = 3

func countTokensForToolCalls(toolCalls []api.ToolCall) int {
	numberOfTokens := 0
	for _, tc := range toolCalls {
		numberOfTokens += toolCallOverheadTokens + tc.Function.TokenizedArguments().Length()
	}
	return numberOfTokens
}

// truncateToolCalls cuts toolCalls at limit tokens, counted as countTokensForToolCalls does,
// the way generation stops at the token limit in the middle of a tool call. The call the
// limit falls in keeps the arguments generated up to there, at least their first token so
// that it is still streamed, and the calls after it are dropped.
func truncateToolCalls(toolCalls []api.ToolCall, limit int) []api.ToolCall {
	for i := range toolCalls {
		if limit <= 0 {
			return toolCalls[:i]
		}
		function := &toolCalls[i].Function
		args := function.TokenizedArguments()
		limit -= toolCallOverheadTokens + args.Length()
		if limit < 0 {
			kept := max(args.Length()+limit, 1)
			function.Arguments = strings.Join(args.Strings[:kept], "")
			function.SetTokenizedArguments(&api.Tokenized{Tokens: args.Tokens[:kept], Strings: args.Strings[:kept]})
			return toolCalls[:i+1]
		}
	}
	return toolCalls
}

// isToolChoiceNone checks if the tool_choice is set to "none".
func isToolChoiceNone(toolChoice api.ToolChoice) bool {
	if !param.IsOmitted(toolChoice.OfAuto) {
		val := toolChoice.OfAuto.Or("")
		return val == toolChoiceNone
	}
	return false
}

// ToolsValidator validates tool definitions against the tool-schema JSON Schema.
type ToolsValidator struct {
	schema *jsonschema.Schema
	// paramSchema is the part of schema that a tool's parameters must match.
	paramSchema *jsonschema.Schema
	// Skip reports whether tool schema validation is currently disabled. It is read on
	// every call so that a configuration swapped in at runtime takes effect immediately.
	// A nil Skip means validation is always performed.
	Skip func() bool
}

// NewToolsValidator compiles the tool-schema JSON Schema and returns a ToolsValidator.
func NewToolsValidator() (*ToolsValidator, error) {
	compiler := jsonschema.NewCompiler()
	if err := compiler.AddResource("schema.json", strings.NewReader(schema)); err != nil {
		return nil, err
	}
	sch, err := compiler.Compile("schema.json")
	if err != nil {
		return nil, err
	}
	paramSch, err := compiler.Compile("schema.json#/$defs/param_definition")
	if err != nil {
		return nil, err
	}
	return &ToolsValidator{schema: sch, paramSchema: paramSch}, nil
}

// validateParameters checks a JSON schema that createArgument will generate a value from.
// It ignores Skip: createArgument assumes a schema that passed this check.
func (v *ToolsValidator) validateParameters(schema any) error {
	return v.paramSchema.Validate(schema)
}

func (v *ToolsValidator) validateTool(tool []byte) error {
	if v.Skip != nil && v.Skip() {
		return nil
	}

	var value interface{}
	if err := json.Unmarshal(tool, &value); err != nil {
		return err
	}

	return v.schema.Validate(value)
}

// createToolCalls creates and returns tool calls based on the request's tool
// definitions and the tool_choice parameter.
//
// The [tool_choice](https://platform.openai.com/docs/guides/function-calling#tool-choice)
// parameter controls how the model responds to function calls.
//
// This function handles the following cases for tool_choice:
//   - "none": The model will not call any tools. In this scenario, this function
//     should ideally be bypassed, as no tool calls will be generated.
//   - "auto": This is the default behavior where the model autonomously decides
//     whether to generate a message or call one or more tools from the provided list.
//   - "required": The model is constrained to call one or more of the available tools.
//   - Forced Function: A specific tool can be forced by providing an object with the
//     structure `{"type": "function", "function": {"name": "my_function"}}`.
//     The model will be restricted to calling only that specified tool.
//
// This function currently does not handle the following `tool_choice` scenarios:
//   - Forced Custom Tool: If `tool_choice` is set to `{"type": "custom", "name": "my_custom"}`,
//     this function will not be able to enforce the calling of a custom tool, as custom
//     tool types are not yet supported.
//   - Allowed Tools Subset: The functionality to restrict the model's tool-calling
//     capabilities to a specific subset of the available tools has not been implemented.
//
// This function returns the generated tool calls, the number of completion
// tokens used, and an error if one occurs (e.g., if a specified tool is not found).
func createToolCalls(
	tools []api.Tool,
	toolChoice api.ToolChoice,
	config *common.ToolCallConfig,
	random *common.Random,
	tokenizer tokenizer.Tokenizer,
	idPrefix string,
) ([]api.ToolCall, int, error) {
	generateCalls := func(availableTools []api.Tool, minCalls int) ([]api.ToolCall, int, error) {
		if len(availableTools) == 0 {
			// If no tools are available to choose from, no calls can be made.
			return nil, 0, errors.New("no tools available to create tool calls")
		}

		numberOfCalls := minCalls
		maxCalls := len(availableTools)
		// Truncated geometric: start at minCalls and add one extra call with
		// probability ToolCallExtraCallProbability, repeating until a roll
		// fails or we reach maxCalls. The minimum is always possible and the
		// maximum is always reachable, but higher counts are increasingly rare.
		for numberOfCalls < maxCalls && random.RandomBool(config.ToolCallExtraCallProbability) {
			numberOfCalls++
		}

		if numberOfCalls == 0 {
			return nil, 0, nil
		}

		calls := make([]api.ToolCall, 0, numberOfCalls)
		for i := range numberOfCalls {
			// Randomly choose which tool to call. We may call the same tool more than once.
			index := 0
			if len(availableTools) > 1 {
				index = random.RandomInt(0, len(availableTools)-1)
			}
			chosenTool := availableTools[index]

			args, err := generateToolArguments(chosenTool, config, random)
			if err != nil {
				return nil, 0, err
			}
			argsJson, err := json.Marshal(args)
			if err != nil {
				return nil, 0, err
			}

			tokens, strs, err := tokenizer.RenderOutputText(string(argsJson))
			if err != nil {
				return nil, 0, err
			}
			tokenizedArgs := &api.Tokenized{Tokens: tokens, Strings: strs}

			call := api.ToolCall{
				Function: api.FunctionCall{
					Arguments: string(argsJson),
					Name:      &chosenTool.Function.Name,
				},
				ID:    idPrefix + random.RandomNumericString(10),
				Type:  "function",
				Index: i,
			}
			call.Function.SetTokenizedArguments(tokenizedArgs)
			calls = append(calls, call)
		}
		return calls, countTokensForToolCalls(calls), nil
	}

	// A specific function is forced.
	// Request validation rejects a named function that tools does not contain.
	if functionChoice := toolChoice.GetFunction(); functionChoice != nil {
		for i := range tools {
			if tools[i].Function.Name == functionChoice.Name {
				return generateCalls(tools[i:i+1], 1)
			}
		}
	}

	// Default behavior for "auto" or "required".
	// The model can choose from any of the provided tools.
	min := 0
	if !param.IsOmitted(toolChoice.OfAuto) && toolChoice.OfAuto.Or("") == toolChoiceRequired {
		min = 1
	}

	return generateCalls(tools, min)
}

// createSingleToolCall generates at most one tool call. Used for chat completions that
// disable parallel tool calls, and by the Responses API path where Praxis requires exactly
// one function_call per round.
func createSingleToolCall(
	tools []api.Tool,
	toolChoice api.ToolChoice,
	config *common.ToolCallConfig,
	random *common.Random,
	tokenizer tokenizer.Tokenizer,
	idPrefix string,
) ([]api.ToolCall, int, error) {
	calls, tokens, err := createToolCalls(tools, toolChoice, config, random, tokenizer, idPrefix)
	if err != nil || len(calls) <= 1 {
		return calls, tokens, err
	}
	calls = calls[:1]
	return calls, countTokensForToolCalls(calls), nil
}

func generateToolArguments(tool api.Tool, config *common.ToolCallConfig, random *common.Random) (map[string]any, error) {
	arguments := make(map[string]any)
	properties, _ := tool.Function.Parameters["properties"].(map[string]any)

	required := getRequiredAsMap(tool.Function.Parameters)

	// Sorted so that a seeded run draws the same random value for each parameter.
	for _, param := range slices.Sorted(maps.Keys(properties)) {
		property := properties[param]
		_, paramIsRequired := required[param]
		if !paramIsRequired && !random.RandomBool(config.ToolCallNotRequiredParamProbability) {
			continue
		}
		arg, err := createArgument(property, config, random)
		if err != nil {
			return nil, err
		}
		arguments[param] = arg
	}

	return arguments, nil
}

func getRequiredAsMap(property map[string]any) map[string]struct{} {
	required := make(map[string]struct{})
	requiredParams, ok := property["required"]
	if ok {
		requiredArray, _ := requiredParams.([]any)
		for _, requiredParam := range requiredArray {
			param, _ := requiredParam.(string)
			required[param] = struct{}{}
		}
	}
	return required
}

// resolveParamType normalizes the JSON Schema type keyword, which may be a single
// string, a union of strings, or absent, into the one type the generator handles.
// A union resolves to its first non-null member, matching the value a model would
// most likely produce for an optional field.
func resolveParamType(paramType any) any {
	switch typeValue := paramType.(type) {
	case nil:
		return "string"
	case []any:
		for _, member := range typeValue {
			if name, ok := member.(string); ok && name != paramTypeNull {
				return name
			}
		}
		return paramTypeNull
	default:
		return paramType
	}
}

func createArgument(property any, config *common.ToolCallConfig, random *common.Random) (any, error) {
	propertyMap, _ := property.(map[string]any)
	paramType := resolveParamType(propertyMap["type"])

	// If there is an enum, choose from it
	enum, ok := propertyMap["enum"]
	if ok {
		enumArray, ok := enum.([]any)
		if ok && len(enumArray) > 0 {
			index := random.RandomInt(0, len(enumArray)-1)
			return enumArray[index], nil
		}
	}

	switch paramType {
	case "string":
		return getStringArgument(random), nil
	case "integer":
		low, high, err := integerRange(propertyMap, config.MinToolCallIntegerParam, config.MaxToolCallIntegerParam)
		if err != nil {
			return nil, err
		}
		return random.RandomInt(low, high), nil
	case "number":
		low, high, err := numberRange(propertyMap, config.MinToolCallNumberParam, config.MaxToolCallNumberParam)
		if err != nil {
			return nil, err
		}
		return random.RandomFloat(low, high), nil
	case "boolean":
		return random.FlipCoin(), nil
	case paramTypeNull:
		return nil, nil
	case "array":
		// A schema may omit items; there is no element shape to generate from.
		itemsMap, ok := propertyMap["items"].(map[string]any)
		if !ok {
			return []any{}, nil
		}
		minItems := config.MinToolCallArrayParamLength
		maxItems := config.MaxToolCallArrayParamLength
		minValue, hasMin := propertyMap["minItems"]
		if hasMin {
			minItems = int(minValue.(float64))
		}
		maxValue, hasMax := propertyMap["maxItems"]
		if hasMax {
			maxItems = int(maxValue.(float64))
		}
		if minItems < 0 || maxItems < 0 {
			return nil, fmt.Errorf("minItems (%d) and maxItems (%d) must not be negative", minItems, maxItems)
		}
		// A bound the schema leaves out comes from the configuration and must
		// not contradict the one the schema sets.
		if hasMin && !hasMax && maxItems < minItems {
			maxItems = minItems
		}
		if hasMax && !hasMin && minItems > maxItems {
			minItems = maxItems
		}
		if minItems > maxItems {
			return nil, fmt.Errorf("minItems (%d) is greater than maxItems(%d)", minItems, maxItems)
		}
		numberOfElements := random.RandomInt(minItems, maxItems)
		array := make([]any, numberOfElements)
		for i := range numberOfElements {
			elem, err := createArgument(itemsMap, config, random)
			if err != nil {
				return nil, err
			}
			array[i] = elem
		}
		return array, nil
	case "object":
		required := getRequiredAsMap(propertyMap)
		// A schema may omit properties; there are no fields to generate.
		objectProperties, ok := propertyMap["properties"].(map[string]any)
		if !ok {
			return map[string]any{}, nil
		}
		object := make(map[string]interface{})
		// Sorted so that a seeded run draws the same random value for each field.
		for _, fieldName := range slices.Sorted(maps.Keys(objectProperties)) {
			fieldProperties := objectProperties[fieldName]
			_, fieldIsRequired := required[fieldName]
			if !fieldIsRequired && !random.RandomBool(config.ObjectToolCallNotRequiredParamProbability) {
				continue
			}
			fieldValue, err := createArgument(fieldProperties, config, random)
			if err != nil {
				return nil, err
			}
			object[fieldName] = fieldValue
		}
		return object, nil
	default:
		return nil, fmt.Errorf("tool parameters of type %s are not supported", paramType)
	}
}

// errUnsatisfiableBounds reports a schema whose numeric bounds leave no value to generate.
var errUnsatisfiableBounds = errors.New("no value is within the schema's bounds")

// integerRange returns the inclusive range to draw an integer from. low and high are the
// configured bounds, which the schema overrides.
func integerRange(schema map[string]any, low, high int) (int, int, error) {
	schemaLow, lowExists := integerBound(schemaBound(schema, "minimum", "exclusiveMinimum", 1), 1)
	schemaHigh, highExists := integerBound(schemaBound(schema, "maximum", "exclusiveMaximum", -1), -1)
	low, high = overrideRange(low, high, schemaLow, schemaHigh)
	if !lowExists || !highExists || low > high {
		return 0, 0, fmt.Errorf("integer: %w", errUnsatisfiableBounds)
	}
	// RandomInt computes high - low + 1, which must not overflow. A range that wide has low <= 0
	// and high >= -1, so halves rounded down stay inside it.
	for high-low < 0 || high-low == math.MaxInt {
		low, high = low>>1, high>>1
	}
	return low, high, nil
}

// numberRange is integerRange for a float64.
func numberRange(schema map[string]any, low, high float64) (float64, float64, error) {
	low, high = overrideRange(low, high,
		floatBound(schemaBound(schema, "minimum", "exclusiveMinimum", 1), 1),
		floatBound(schemaBound(schema, "maximum", "exclusiveMaximum", -1), -1))
	// An exclusive bound at the end of the float64 range leaves only an infinity.
	if low > high || math.IsInf(low, 1) || math.IsInf(high, -1) {
		return 0, 0, fmt.Errorf("number: %w", errUnsatisfiableBounds)
	}
	if math.IsInf(high-low, 1) {
		low, high = low/2, high/2
	}
	return low, high, nil
}

// overrideRange replaces the configured bounds with the ones the schema sets. As for arrays, a
// configured bound must not contradict the one the schema sets.
func overrideRange[T int | float64](low, high T, schemaLow, schemaHigh *T) (T, T) {
	if schemaLow != nil {
		low = *schemaLow
		high = max(high, low)
	}
	if schemaHigh != nil {
		high = *schemaHigh
		if schemaLow == nil {
			low = min(low, high)
		}
	}
	return low, high
}

type numericBound struct {
	value  float64
	strict bool
}

// schemaBound returns the bound that the two keywords set together, or nil. inward is 1 for a
// lower bound and -1 for an upper bound.
// shortcut: JSON numbers are decoded as float64, so an integer bound beyond 2^53 is rounded;
// decode schemas with json.Number if that matters.
func schemaBound(schema map[string]any, keyword, exclusiveKeyword string, inward float64) *numericBound {
	var bound *numericBound
	if value, ok := schema[keyword].(float64); ok {
		// OpenAPI 3.0 has a boolean here, which makes the other keyword strict.
		strict, _ := schema[exclusiveKeyword].(bool)
		bound = &numericBound{value, strict}
	}
	if value, ok := schema[exclusiveKeyword].(float64); ok && (bound == nil || inward*value >= inward*bound.value) {
		bound = &numericBound{value, true}
	}
	return bound
}

// integerBound returns the integer closest to the bound that satisfies it, or nil without a
// bound. It returns false when the bound is out of reach for an int.
func integerBound(bound *numericBound, inward int) (*int, bool) {
	if bound == nil {
		return nil, true
	}
	// An int holds -2^63 but not 2^63.
	if bound.value >= math.MaxInt {
		limit := math.MaxInt
		return &limit, inward < 0
	}
	if bound.value < math.MinInt || bound.value == math.MinInt && bound.strict && inward < 0 {
		limit := math.MinInt
		return &limit, inward > 0
	}
	closest := int(bound.value)
	distance := (float64(closest) - bound.value) * float64(inward)
	if distance < 0 || bound.strict && distance == 0 {
		closest += inward
	}
	return &closest, true
}

// floatBound returns the float64 closest to the bound that satisfies it, or nil without a bound.
func floatBound(bound *numericBound, inward int) *float64 {
	if bound == nil {
		return nil
	}
	closest := bound.value
	if bound.strict {
		closest = math.Nextafter(closest, math.Inf(inward))
	}
	return &closest
}

func getStringArgument(random *common.Random) string {
	index := random.RandomInt(0, len(fakeStringArguments)-1)
	return fakeStringArguments[index]
}

const schema = `{
  "type": "object",
  "properties": {
    "name": {
      "type": "string",
      "description": "The name of the function"
    },
    "description": {
      "type": "string",
      "description": "A description of what the function does"
    },
    "parameters": {
      "$ref": "#/$defs/param_definition",
      "description": "A JSON schema that defines the function's parameters"
    }
  },
  "required": [
    "name",
    "description",
    "parameters"
  ],
  "additionalProperties": false,
  "$defs": {
    "param_definition": {
      "type": "object",
      "properties": {
        "type": {
          "type": "string",
          "enum": [
            "object",
            "array",
            "string",
            "number",
            "integer",
            "boolean",
            "null"
          ]
        },
        "description": {
          "type": "string"
        },
        "enum": {
          "type": "array",
          "items": {
            "type": [
              "string",
              "number",
              "integer",
              "boolean"
            ]
          }
        },
        "properties": {
          "type": "object",
          "additionalProperties": {
            "$ref": "#/$defs/param_definition"
          }
        },
        "items": {
          "anyOf": [
            {
              "$ref": "#/$defs/param_definition"
            },
            {
              "type": "array",
              "items": {
                "$ref": "#/$defs/param_definition"
              }
            }
          ]
        },
        "required": {
          "type": "array",
          "items": {
            "type": "string"
          }
        },
        "additionalProperties": {
          "type": "boolean"
        },
        "minItems": {
          "type": "integer",
          "minimum": 0
        },
        "maxItems": {
          "type": "integer",
          "minimum": 0
        },
        "default": {
          "description": "A default value for the parameter"
        },
        "minimum": {
          "type": "number"
        },
        "maximum": {
          "type": "number"
        },
        "exclusiveMinimum": {
          "type": [
            "number",
            "boolean"
          ]
        },
        "exclusiveMaximum": {
          "type": [
            "number",
            "boolean"
          ]
        },
        "minLength": {
          "type": "integer",
          "minimum": 0
        },
        "maxLength": {
          "type": "integer",
          "minimum": 0
        },
        "pattern": {
          "type": "string"
        },
        "format": {
          "type": "string"
        },
        "title": {
          "type": "string"
        }
      },
      "required": [
        "type"
      ],
      "additionalProperties": false,
      "allOf": [
        {
          "if": {
            "properties": {
              "type": {
                "const": "string"
              }
            }
          },
          "then": {
            "properties": {
              "enum": {
                "type": "array",
                "items": {
                  "type": "string"
                }
              }
            }
          }
        },
        {
          "if": {
            "properties": {
              "type": {
                "const": "number"
              }
            }
          },
          "then": {
            "properties": {
              "enum": {
                "type": "array",
                "items": {
                  "type": "number"
                }
              }
            }
          }
        },
        {
          "if": {
            "properties": {
              "type": {
                "const": "integer"
              }
            }
          },
          "then": {
            "properties": {
              "enum": {
                "type": "array",
                "items": {
                  "type": "integer"
                }
              }
            }
          }
        },
        {
          "if": {
            "properties": {
              "type": {
                "const": "boolean"
              }
            }
          },
          "then": {
            "properties": {
              "enum": {
                "type": "array",
                "items": {
                  "type": "boolean"
                }
              }
            }
          }
        },
        {
          "if": {
            "anyOf": [
              {
                "properties": {
                  "type": {
                    "const": "null"
                  }
                }
              },
              {
                "properties": {
                  "type": {
                    "const": "object"
                  }
                }
              },
              {
                "properties": {
                  "type": {
                    "const": "array"
                  }
                }
              }
            ]
          },
          "then": {
            "not": {
              "required": [
                "enum"
              ]
            }
          }
        },
        {
          "if": {
            "properties": {
              "type": {
                "const": "array"
              }
            }
          },
          "then": {
            "required": [
              "items"
            ]
          }
        },
        {
          "if": {
            "properties": {
              "type": {
                "const": "object"
              }
            }
          },
          "then": {
            "required": [
              "properties"
            ]
          }
        }
      ]
    }
  }
}`
