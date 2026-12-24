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

package tests

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/packages/respjson"
)

const (
	functionNameGetWeather     = "get_weather"
	functionNameGetTemperature = "get_temperature"
)

var tools = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        functionNameGetWeather,
				Description: openai.String("Get weather at the given location"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"location": map[string]string{
							"type": "string",
						},
					},
					"required": []string{"location"},
				},
			},
		},
	},
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        functionNameGetTemperature,
				Description: openai.String("Get temperature at the given location"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"city": map[string]string{
							"type": "string",
						},
						"unit": map[string]interface{}{
							"type": "string",
							"enum": []string{"C", "F"},
						},
					},
					"required": []string{"city", "unit"},
				},
			},
		},
	},
}

var invalidTools = [][]openai.ChatCompletionToolUnionParam{
	{
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Function: openai.FunctionDefinitionParam{
					Name:        functionNameGetWeather,
					Description: openai.String("Get weather at the given location"),
					Parameters: openai.FunctionParameters{
						"type": "object",
						"properties": map[string]interface{}{
							"location": map[string]string{
								"type": "string",
							},
						},
						"required": []string{"location"},
					},
				},
			},
		},
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Function: openai.FunctionDefinitionParam{
					Name:        functionNameGetTemperature,
					Description: openai.String("Get temperature at the given location"),
					Parameters: openai.FunctionParameters{
						"type": "object",
						"properties": map[string]interface{}{
							"city": map[string]string{
								"type": "string",
							},
							"unit": map[string]interface{}{
								"type": "string",
								"enum": []int{5, 6},
							},
						},
						"required": []string{"city", "unit"},
					},
				},
			},
		},
	},

	{
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Function: openai.FunctionDefinitionParam{
					Name:        functionNameGetWeather,
					Description: openai.String("Get weather at the given location"),
					Parameters: openai.FunctionParameters{
						"type": "object",
						"properties": map[string]interface{}{
							"location": map[string]string{
								"type": "stringstring",
							},
						},
						"required": []string{"location"},
					},
				},
			},
		},
	},

	{
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Function: openai.FunctionDefinitionParam{
					Name:        functionNameGetWeather,
					Description: openai.String("Get weather at the given location"),
				},
			},
		},
	},
}

var toolWithArray = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        "multiply_numbers",
				Description: openai.String("Multiply an array of numbers"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"numbers": map[string]interface{}{
							"type":        "array",
							"items":       map[string]string{"type": "number"},
							"description": "List of numbers to multiply",
						},
					},
					"required": []string{"numbers"},
				},
			},
		},
	},
}

var toolWith3DArray = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        "process_tensor",
				Description: openai.String("Process a 3D tensor of strings"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"tensor": map[string]interface{}{
							"type":     "array",
							"minItems": 2,
							"items": map[string]any{
								"type":     "array",
								"minItems": 0,
								"maxItems": 1,
								"items": map[string]any{
									"type":     "array",
									"items":    map[string]string{"type": "string"},
									"maxItems": 3,
								},
							},
							"description": "List of strings",
						},
					},
					"required": []string{"tensor"},
				},
			},
		},
	},
}

var toolWithWrongMinMax = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        "multiply_numbers",
				Description: openai.String("Multiply an array of numbers"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"numbers": map[string]interface{}{
							"type":        "array",
							"items":       map[string]string{"type": "number"},
							"description": "List of numbers to multiply",
							"minItems":    3,
							"maxItems":    1,
						},
					},
					"required": []string{"numbers"},
				},
			},
		},
	},
}

var toolWithObjects = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        "process_order",
				Description: openai.String("Process a customer order"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"order_info": map[string]interface{}{
							"type": "object",
							"properties": map[string]interface{}{
								"item": map[string]interface{}{
									"type": "string",
								},
								"quantity": map[string]string{
									"type": "integer",
								},
								"address": map[string]interface{}{
									"type": "object",
									"properties": map[string]interface{}{
										"street": map[string]interface{}{
											"type": "string",
										},
										"number": map[string]interface{}{
											"type": "integer",
										},
										"home": map[string]interface{}{
											"type": "boolean",
										},
									},
									"required": []string{"street", "number", "home"},
								},
							},
							"required": []string{"item", "quantity", "address"},
						},
						"name": map[string]interface{}{
							"type": "string",
						},
					},
					"required": []string{"order_info", "name"},
				},
			},
		},
	},
}

var toolWithObjectAndArray = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        "submit_survey",
				Description: openai.String("Submit a survey with user information."),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"user_info": map[string]interface{}{
							"type": "object",
							"properties": map[string]interface{}{
								"name": map[string]interface{}{
									"type":        "string",
									"description": "The user's name",
								},
								"age": map[string]string{
									"type":        "integer",
									"description": "The user's age",
								},
								"hobbies": map[string]interface{}{
									"type":        "array",
									"items":       map[string]string{"type": "string"},
									"description": "A list of the user's hobbies",
								},
							},
							"required": []string{"name", "age", "hobbies"},
						},
					},
					"required": []string{"user_info"},
				},
			},
		},
	},
}

var toolWithoutRequiredParams = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name:        functionNameGetTemperature,
				Description: openai.String("Get temperature at the given location"),
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"city": map[string]string{
							"type": "string",
						},
						"country": map[string]string{
							"type": "string",
						},
						"unit": map[string]interface{}{
							"type": "string",
							"enum": []string{"C", "F"},
						},
					},
				},
			},
		},
	},
}

var toolWithObjectWithoutRequiredParams = []openai.ChatCompletionToolUnionParam{
	{
		OfFunction: &openai.ChatCompletionFunctionToolParam{
			Function: openai.FunctionDefinitionParam{
				Name: "process_order",
				Parameters: openai.FunctionParameters{
					"type": "object",
					"properties": map[string]interface{}{
						"order_info": map[string]interface{}{
							"type": "object",
							"properties": map[string]interface{}{
								"item": map[string]interface{}{
									"type": "string",
								},
								"quantity": map[string]string{
									"type": "integer",
								},
								"address": map[string]interface{}{
									"type": "string",
								},
							},
						},
					},
					"required": []string{"order_info"},
				},
			},
		},
	},
}

// boundedNumbersSchema sets bounds outside the default 0 to 100 range of generated numbers.
var boundedNumbersSchema = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"count": map[string]any{"type": "integer", "minimum": 200, "maximum": 201},
		"ratio": map[string]any{"type": "number", "exclusiveMinimum": -0.6, "exclusiveMaximum": -0.5},
		"levels": map[string]any{
			"type":  "array",
			"items": map[string]any{"type": "integer", "exclusiveMinimum": 300, "exclusiveMaximum": 302},
		},
	},
	"required": []any{"count", "ratio", "levels"},
}

// expectBoundedNumbers checks JSON generated from boundedNumbersSchema.
func expectBoundedNumbers(content string) {
	GinkgoHelper()
	var values struct {
		Count  int     `json:"count"`
		Ratio  float64 `json:"ratio"`
		Levels []int   `json:"levels"`
	}
	Expect(json.Unmarshal([]byte(content), &values)).To(Succeed(), content)
	Expect(values.Count).To(And(BeNumerically(">=", 200), BeNumerically("<=", 201)), content)
	Expect(values.Ratio).To(And(BeNumerically(">", -0.6), BeNumerically("<", -0.5)), content)
	Expect(values.Levels).NotTo(BeEmpty(), content)
	Expect(values.Levels).To(HaveEach(301), content)
}

var _ = Describe("Simulator for request with tools", Ordered, forEachEngine(func() {
	var (
		userMsgTokens int64
		ctx           context.Context
		model         string
	)

	BeforeAll(func() {
		ctx = context.TODO()
		model = common.TestModelName
		userMsgTokens = getChatPromptTokensCountForTestModel(testUserMessage)
	})

	DescribeTable("streaming finish reason with several tool calls",
		func(args []string) {
			args = append([]string{"cmd", "--model", model, "--mode", common.ModeRandom,
				"--tool-call-extra-call-probability", "100"}, args...)
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, true)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = tools

			stream := openaiclient.Chat.Completions.NewStreaming(ctx, params)
			defer func() {
				Expect(stream.Close()).To(Succeed())
			}()
			toolArgs := make(map[int64]string)
			finishReasons := 0
			lastToolChunkIdx, finishReasonChunkIdx := -1, -1
			for chunkIdx := 0; stream.Next(); chunkIdx++ {
				for _, choice := range stream.Current().Choices {
					for _, tc := range choice.Delta.ToolCalls {
						toolArgs[tc.Index] += tc.Function.Arguments
						lastToolChunkIdx = chunkIdx
					}
					if choice.FinishReason != "" {
						Expect(choice.FinishReason).To(Equal(common.ToolsFinishReason))
						finishReasons++
						finishReasonChunkIdx = chunkIdx
					}
				}
			}
			Expect(stream.Err()).NotTo(HaveOccurred())
			Expect(toolArgs).To(HaveLen(len(tools)))
			for _, a := range toolArgs {
				Expect(json.Valid([]byte(a))).To(BeTrue(), a)
			}
			Expect(finishReasons).To(Equal(1))
			Expect(finishReasonChunkIdx).To(Equal(lastToolChunkIdx))
		},
		Entry("default interval", []string{}),
		Entry("interval 3", []string{"--stream-interval", "3"}),
	)

	DescribeTable("streaming",
		func(mode string) {
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, true)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = tools

			stream := openaiclient.Chat.Completions.NewStreaming(ctx, params)
			defer func() {
				err := stream.Close()
				Expect(err).NotTo(HaveOccurred())
			}()
			args := make(map[string][]string)
			role := ""
			var chunk openai.ChatCompletionChunk
			numberOfChunksWithUsage := 0
			lastIndex := -1
			var functionName string
			for stream.Next() {
				chunk = stream.Current()
				for _, choice := range chunk.Choices {
					if choice.Delta.Role != "" {
						role = choice.Delta.Role
					} else if choice.FinishReason == "" || choice.FinishReason == common.ToolsFinishReason {
						toolCalls := choice.Delta.ToolCalls
						Expect(toolCalls).To(HaveLen(1))
						tc := toolCalls[0]
						Expect(tc.Index).To(Or(BeNumerically("==", lastIndex), BeNumerically("==", lastIndex+1)))
						if tc.Index > int64(lastIndex) {
							Expect(tc.Function.Name).To(Or(Equal(functionNameGetWeather), Equal(functionNameGetTemperature)))
							Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
							Expect(tc.Type).To(Equal("function"))
							lastIndex++
							args[tc.Function.Name] = []string{tc.Function.Arguments}
							functionName = tc.Function.Name
						} else {
							Expect(tc.Function.JSON.Name.Raw()).To(Equal(respjson.Omitted))
							Expect(tc.JSON.ID.Raw()).To(Equal(respjson.Omitted))
							Expect(tc.JSON.Type.Raw()).To(Equal(respjson.Omitted))
							args[functionName] = append(args[functionName], tc.Function.Arguments)
						}
					}
				}
				if chunk.Usage.CompletionTokens != 0 || chunk.Usage.PromptTokens != 0 || chunk.Usage.TotalTokens != 0 {
					numberOfChunksWithUsage++
				}
				Expect(string(chunk.Object)).To(Equal(api.ChatCompletionChunkObject))
			}

			Expect(numberOfChunksWithUsage).To(Equal(1))
			Expect(chunk.Usage.PromptTokens).To(Equal(userMsgTokens))
			Expect(chunk.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(chunk.Usage.TotalTokens).To(Equal(chunk.Usage.PromptTokens + chunk.Usage.CompletionTokens))

			Expect(role).Should(Equal("assistant"))

			for functionName, callArgs := range args {
				joinedArgs := strings.Join(callArgs, "")
				argsMap := make(map[string]string)
				err := json.Unmarshal([]byte(joinedArgs), &argsMap)
				Expect(err).NotTo(HaveOccurred())

				if functionName == functionNameGetWeather {
					Expect(joinedArgs).To(ContainSubstring("location"))
				} else {
					Expect(joinedArgs).To(ContainSubstring("city"))
					Expect(joinedArgs).To(ContainSubstring("unit"))
					Expect(argsMap["unit"]).To(Or(Equal("C"), Equal("F")))
				}
			}
		},
		func(mode string) string {
			return "mode: " + mode
		},
		// Call several times because the tools and arguments are chosen randomly
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
	)

	DescribeTable("no streaming",
		func(mode string) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = tools

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			Expect(resp.Usage.PromptTokens).To(Equal(userMsgTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			content := resp.Choices[0].Message.Content
			Expect(content).Should(BeEmpty())

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).ToNot(BeEmpty())
			for _, tc := range toolCalls {
				Expect(tc.Function.Name).To(Or(Equal(functionNameGetWeather), Equal(functionNameGetTemperature)))
				Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
				Expect(tc.Type).To(Equal("function"))
				args := make(map[string]string)
				err := json.Unmarshal([]byte(tc.Function.Arguments), &args)
				Expect(err).NotTo(HaveOccurred())

				if tc.Function.Name == functionNameGetWeather {
					Expect(tc.Function.Arguments).To(ContainSubstring("location"))
				} else {
					Expect(tc.Function.Arguments).To(ContainSubstring("city"))
					Expect(tc.Function.Arguments).To(ContainSubstring("unit"))
					Expect(args["unit"]).To(Or(Equal("C"), Equal("F")))
				}
			}
		},
		func(mode string) string {
			return "mode: " + mode
		},
		// Call several times because the tools and arguments are chosen randomly
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
	)

	DescribeTable("no streaming, a specific tool",
		func(mode string, specificTool string) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ToolChoiceOptionFunctionToolChoice(openai.ChatCompletionNamedToolChoiceFunctionParam{
				Name: specificTool,
			})
			params.Tools = tools

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			Expect(resp.Usage.PromptTokens).To(Equal(userMsgTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			content := resp.Choices[0].Message.Content
			Expect(content).Should(BeEmpty())

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).ToNot(BeEmpty())
			for _, tc := range toolCalls {
				Expect(tc.Function.Name).To(Equal(specificTool))
				Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
				Expect(tc.Type).To(Equal("function"))
				args := make(map[string]string)
				err := json.Unmarshal([]byte(tc.Function.Arguments), &args)
				Expect(err).NotTo(HaveOccurred())

				if tc.Function.Name == functionNameGetWeather {
					Expect(tc.Function.Arguments).To(ContainSubstring("location"))
				} else {
					Expect(tc.Function.Arguments).To(ContainSubstring("city"))
					Expect(tc.Function.Arguments).To(ContainSubstring("unit"))
					Expect(args["unit"]).To(Or(Equal("C"), Equal("F")))
				}
			}
		},
		func(mode string, specificTool string) string {
			return "mode: " + mode + ", specificTool: " + specificTool
		},
		// Call several times because the tools and arguments are chosen randomly
		Entry(nil, common.ModeRandom, functionNameGetWeather),
		Entry(nil, common.ModeRandom, functionNameGetTemperature),
		Entry(nil, common.ModeRandom, functionNameGetWeather),
		Entry(nil, common.ModeRandom, functionNameGetTemperature),
	)

	DescribeTable("finish reason of a call to a specific tool",
		func(stream bool) {
			ctx := context.TODO()
			client, err := startServer(ctx, common.ModeRandom)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, stream)
			params.ToolChoice = openai.ToolChoiceOptionFunctionToolChoice(openai.ChatCompletionNamedToolChoiceFunctionParam{
				Name: functionNameGetWeather,
			})
			params.Tools = tools

			// vLLM ends a call to a named tool with stop; sglang with tool_calls.
			expected := common.StopFinishReason
			if currentEngine == "sglang" {
				expected = common.ToolsFinishReason
			}

			if !stream {
				resp, err := openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Choices).To(HaveLen(1))
				Expect(resp.Choices[0].Message.ToolCalls).NotTo(BeEmpty())
				Expect(resp.Choices[0].FinishReason).To(Equal(expected))
				return
			}

			s := openaiclient.Chat.Completions.NewStreaming(ctx, params)
			defer func() {
				Expect(s.Close()).To(Succeed())
			}()
			var finishReasons []string
			toolCallChunks := 0
			for s.Next() {
				for _, choice := range s.Current().Choices {
					toolCallChunks += len(choice.Delta.ToolCalls)
					if choice.FinishReason != "" {
						finishReasons = append(finishReasons, choice.FinishReason)
					}
				}
			}
			Expect(s.Err()).NotTo(HaveOccurred())
			Expect(toolCallChunks).To(BeNumerically(">", 0))
			Expect(finishReasons).To(Equal([]string{expected}))
		},
		Entry("no streaming", false),
		Entry("streaming", true),
	)

	DescribeTable("check validator",
		func(mode string) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient := openai.NewClient(
				option.WithBaseURL(baseURL),
				option.WithHTTPClient(client))

			for _, invalidTool := range invalidTools {
				params := openai.ChatCompletionNewParams{
					Messages:   []openai.ChatCompletionMessageParamUnion{openai.UserMessage(testUserMessage)},
					Model:      model,
					ToolChoice: openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")},
					Tools:      invalidTool,
				}

				_, err := openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).To(HaveOccurred())
			}
		},
		func(mode string) string {
			return "mode: " + mode
		},
		Entry(nil, common.ModeRandom),
	)

	// A well-formed JSON Schema that the built-in validator rejects only because
	// "$comment" is outside its whitelist. Real vLLM forwards such schemas verbatim.
	unwhitelistedTool := []openai.ChatCompletionToolUnionParam{
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Function: openai.FunctionDefinitionParam{
					Name:        functionNameGetWeather,
					Description: openai.String("Get weather at the given location"),
					Parameters: openai.FunctionParameters{
						"type":     "object",
						"$comment": "Weather query",
						"properties": map[string]interface{}{
							"location": map[string]string{
								"type": "string",
							},
						},
						"required": []string{"location"},
					},
				},
			},
		},
	}

	newToolParams := func() openai.ChatCompletionNewParams {
		return openai.ChatCompletionNewParams{
			Messages:   []openai.ChatCompletionMessageParamUnion{openai.UserMessage(testUserMessage)},
			Model:      model,
			ToolChoice: openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")},
			Tools:      unwhitelistedTool,
		}
	}

	It("should reject a schema with non-whitelisted fields by default", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client))

		_, err = openaiclient.Chat.Completions.New(ctx, newToolParams())
		Expect(err).To(HaveOccurred())
	})

	It("should accept a schema with non-whitelisted fields when skip-tool-validation is set", func() {
		ctx := context.TODO()
		client, err := startServerWithArgs(ctx, []string{
			"cmd", "--model", model, "--mode", common.ModeRandom,
			"--skip-tool-validation",
		})
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client))

		resp, err := openaiclient.Chat.Completions.New(ctx, newToolParams())
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.Choices).To(HaveLen(1))
		Expect(resp.Choices[0].Message.ToolCalls).ToNot(BeEmpty())
	})

	It("keeps numeric arguments within the bounds the schema sets", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
		params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
		params.Tools = []openai.ChatCompletionToolUnionParam{
			openai.ChatCompletionFunctionTool(openai.FunctionDefinitionParam{
				Name:        "record_reading",
				Description: openai.String("Record a reading"),
				Parameters:  boundedNumbersSchema,
			}),
		}

		resp, err := openaiclient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.Choices).To(HaveLen(1))
		Expect(resp.Choices[0].Message.ToolCalls).To(HaveLen(1))
		expectBoundedNumbers(resp.Choices[0].Message.ToolCalls[0].Function.Arguments)
	})

	DescribeTable("rejects bounds that no number satisfies with 400 and keeps serving",
		func(fields string) {
			client, err := startServer(context.TODO(), common.ModeRandom)
			Expect(err).NotTo(HaveOccurred())

			post := func(schema string) (int, string) {
				body := `{"model":"` + model + `","messages":[{"role":"user","content":"hi"}],` +
					fmt.Sprintf(fields, schema) + `}`
				resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(body))
				Expect(err).NotTo(HaveOccurred())
				respBody, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Body.Close()).To(Succeed())
				return resp.StatusCode, string(respBody)
			}
			schema := `{"type":"object","properties":{"count":{"type":"integer","minimum":3,"maximum":%d}},"required":["count"]}`
			status, body := post(fmt.Sprintf(schema, 1))
			Expect(status).To(Equal(http.StatusBadRequest))
			Expect(body).To(ContainSubstring("no value is within the schema's bounds"))
			status, body = post(fmt.Sprintf(schema, 3))
			Expect(status).To(Equal(http.StatusOK), body)
		},
		Entry("tool arguments",
			`"tool_choice":"required","tools":[{"type":"function","function":{"name":"record","parameters":%s}}]`),
		Entry("response_format",
			`"response_format":{"type":"json_schema","json_schema":{"name":"record","schema":%s}}`),
	)

	DescribeTable("array parameter, no streaming",
		func(mode string, minLength int, maxLength int, min float64, max float64) {
			ctx := context.TODO()
			serverArgs := []string{"cmd", "--model", model, "--mode", mode,
				"--min-tool-call-array-param-length", strconv.Itoa(minLength),
				"--max-tool-call-array-param-length", strconv.Itoa(maxLength),
				"--min-tool-call-number-param", fmt.Sprint(min),
				"--max-tool-call-number-param", fmt.Sprint(max),
			}
			client, err := startServerWithArgs(ctx, serverArgs)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = toolWithArray

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			Expect(resp.Usage.PromptTokens).To(Equal(userMsgTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			content := resp.Choices[0].Message.Content
			Expect(content).Should(BeEmpty())

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).To(HaveLen(1))
			tc := toolCalls[0]
			Expect(tc.Function.Name).To(Equal("multiply_numbers"))
			Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
			Expect(tc.Type).To(Equal("function"))
			args := make(map[string][]float64)
			err = json.Unmarshal([]byte(tc.Function.Arguments), &args)
			Expect(err).NotTo(HaveOccurred())
			Expect(args["numbers"]).ToNot(BeEmpty())
			Expect(len(args["numbers"])).To(BeNumerically(">=", minLength))
			Expect(len(args["numbers"])).To(BeNumerically("<=", maxLength))
			for _, number := range args["numbers"] {
				Expect(number).To(BeNumerically(">=", min))
				Expect(number).To(BeNumerically("<=", max))
			}
		},
		func(mode string, minLength int, maxLength int, min float64, max float64) string {
			return fmt.Sprintf("mode: %s, min array length: %d, max array length: %d, min number: %f max number %f ",
				mode, minLength, maxLength, min, max)
		},
		Entry(nil, common.ModeRandom, 3, 7, -100.2, -5.75),
		Entry(nil, common.ModeRandom, 2, 10, 0.0, 34.5),
		Entry(nil, common.ModeRandom, 2, 2, -100.0, 100.0),
		Entry(nil, common.ModeRandom, 4, 5, 222.222, 333.333),
	)

	DescribeTable("3D array parameter, no streaming",
		func(mode string) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = toolWith3DArray

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			Expect(resp.Usage.PromptTokens).To(Equal(userMsgTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			content := resp.Choices[0].Message.Content
			Expect(content).Should(BeEmpty())

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).To(HaveLen(1))
			tc := toolCalls[0]
			Expect(tc.Function.Name).To(Equal("process_tensor"))
			Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
			Expect(tc.Type).To(Equal("function"))

			args := make(map[string][][][]string)
			err = json.Unmarshal([]byte(tc.Function.Arguments), &args)
			Expect(err).NotTo(HaveOccurred())
			Expect(args["tensor"]).ToNot(BeEmpty())
			tensor := args["tensor"]
			Expect(len(tensor)).To(BeNumerically(">=", 2))
			Expect(len(tensor)).To(BeNumerically("<=", 5)) // Default configuration
			for _, elem := range tensor {
				Expect(len(elem)).To(Or(Equal(0), Equal(1)))
				for _, inner := range elem {
					Expect(len(inner)).To(Or(Equal(1), Equal(2), Equal(3)))
				}
			}
		},
		func(mode string) string {
			return "mode: " + mode
		},
		// Call several times because the tools and arguments are chosen randomly
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
		Entry(nil, common.ModeRandom),
	)

	DescribeTable("array parameter with wrong min and max items, no streaming",
		func(mode string) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = toolWithWrongMinMax

			_, err = openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).To(HaveOccurred())
		},
		func(mode string) string {
			return "mode: " + mode
		},
		Entry(nil, common.ModeRandom),
	)

	DescribeTable("objects, no streaming",
		func(mode string) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = toolWithObjects

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			Expect(resp.Usage.PromptTokens).To(Equal(userMsgTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			content := resp.Choices[0].Message.Content
			Expect(content).Should(BeEmpty())

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).To(HaveLen(1))
			tc := toolCalls[0]
			Expect(tc.Function.Name).To(Equal("process_order"))
			Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
			Expect(tc.Type).To(Equal("function"))

			args := make(map[string]any)
			err = json.Unmarshal([]byte(tc.Function.Arguments), &args)
			Expect(err).NotTo(HaveOccurred())
			Expect(args["name"]).ToNot(BeEmpty())
			Expect(args["order_info"]).ToNot(BeEmpty())
			orderInfo, ok := args["order_info"].(map[string]any)
			Expect(ok).To(BeTrue())
			Expect(orderInfo["item"]).ToNot(BeEmpty())
			Expect(orderInfo).To(HaveKey("quantity"))
			Expect(orderInfo["address"]).ToNot(BeEmpty())
			address, ok := orderInfo["address"].(map[string]any)
			Expect(ok).To(BeTrue())
			Expect(address["street"]).ToNot(BeEmpty())
			_, ok = address["street"].(string)
			Expect(ok).To(BeTrue())
			_, ok = address["number"].(float64)
			Expect(ok).To(BeTrue())
			_, ok = address["home"].(bool)
			Expect(ok).To(BeTrue())
		},
		func(mode string) string {
			return "mode: " + mode
		},
		Entry(nil, common.ModeRandom),
	)

	DescribeTable("objects with array field, no streaming",
		func(mode string) {
			ctx := context.TODO()
			client, err := startServer(ctx, mode)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = toolWithObjectAndArray

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			Expect(resp.Usage.PromptTokens).To(Equal(userMsgTokens))
			Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 0))
			Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens + resp.Usage.CompletionTokens))

			content := resp.Choices[0].Message.Content
			Expect(content).Should(BeEmpty())

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).To(HaveLen(1))
			tc := toolCalls[0]
			Expect(tc.Function.Name).To(Equal("submit_survey"))
			Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
			Expect(tc.Type).To(Equal("function"))

			args := make(map[string]any)
			err = json.Unmarshal([]byte(tc.Function.Arguments), &args)
			Expect(err).NotTo(HaveOccurred())
			Expect(args["user_info"]).ToNot(BeEmpty())

			userInfo, ok := args["user_info"].(map[string]any)
			Expect(ok).To(BeTrue())
			Expect(userInfo).To(HaveKey("age"))
			Expect(userInfo["name"]).ToNot(BeEmpty())
			Expect(userInfo["hobbies"]).ToNot(BeEmpty())
			_, ok = userInfo["hobbies"].([]any)
			Expect(ok).To(BeTrue())
		},
		func(mode string) string {
			return "mode: " + mode
		},
		Entry(nil, common.ModeRandom),
	)

	DescribeTable("tool without required params",
		func(probability int, numberOfParams int, stream bool) {
			ctx := context.TODO()
			serverArgs := []string{"cmd", "--model", model, "--mode", common.ModeRandom,
				"--tool-call-not-required-param-probability", strconv.Itoa(probability),
			}
			client, err := startServerWithArgs(ctx, serverArgs)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, stream)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = toolWithoutRequiredParams

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).To(HaveLen(1))
			tc := toolCalls[0]
			Expect(tc.Function.Name).To(Equal(functionNameGetTemperature))
			Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
			Expect(tc.Type).To(Equal("function"))
			args := make(map[string]string)
			err = json.Unmarshal([]byte(tc.Function.Arguments), &args)
			Expect(err).NotTo(HaveOccurred())
			Expect(args).To(HaveLen(numberOfParams))
		},
		func(probability int, numberOfParams int, stream bool) string {
			return fmt.Sprintf("probability: %d, stream: %t", probability, stream)
		},
		Entry(nil, 0, 0, false),
		Entry(nil, 0, 0, true),
		Entry(nil, 100, 3, false),
		Entry(nil, 100, 3, true),
	)

	DescribeTable("tool with object with not required params",
		func(probability int, numberOfParams int, min int, max int) {
			ctx := context.TODO()
			serverArgs := []string{"cmd", "--model", model, "--mode", common.ModeRandom,
				"--object-tool-call-not-required-field-probability", strconv.Itoa(probability),
				"--min-tool-call-integer-param", strconv.Itoa(min),
				"--max-tool-call-integer-param", strconv.Itoa(max),
			}
			client, err := startServerWithArgs(ctx, serverArgs)
			Expect(err).NotTo(HaveOccurred())

			openaiclient, params := getOpenAIClientAndChatParams(client, model, testUserMessage, false)
			params.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{OfAuto: param.NewOpt("required")}
			params.Tools = toolWithObjectWithoutRequiredParams

			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			toolCalls := resp.Choices[0].Message.ToolCalls
			Expect(toolCalls).To(HaveLen(1))
			tc := toolCalls[0]
			Expect(tc.Function.Name).To(Equal("process_order"))
			Expect(tc.ID).To(HavePrefix(common.ChatCmplToolIDPrefix))
			Expect(tc.Type).To(Equal("function"))

			args := make(map[string]any)
			err = json.Unmarshal([]byte(tc.Function.Arguments), &args)
			Expect(err).NotTo(HaveOccurred())
			Expect(args["order_info"]).ToNot(BeNil())
			orderInfo, ok := args["order_info"].(map[string]any)
			Expect(ok).To(BeTrue())
			Expect(orderInfo).To(HaveLen(numberOfParams))
			if numberOfParams > 0 {
				Expect(orderInfo).To(HaveKey("quantity"))
				quantityFloat, ok := orderInfo["quantity"].(float64)
				Expect(ok).To(BeTrue())
				quantity := int(quantityFloat)
				Expect(quantity).To(BeNumerically(">=", min))
				Expect(quantity).To(BeNumerically("<=", max))
			}
		},
		func(probability int, numberOfParams int, min int, max int) string {
			return fmt.Sprintf("probability: %d min: %d, max %d", probability, min, max)
		},
		Entry(nil, 0, 0, 0, 0),
		Entry(nil, 100, 3, 0, 0),
		Entry(nil, 100, 3, 5, 150),
		Entry(nil, 100, 3, 150, 2500),
	)
}))
