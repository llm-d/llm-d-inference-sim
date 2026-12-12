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

package tests

import (
	"bufio"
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
)

var _ = Describe("Tool calls and the token limit", forEachEngine(func() {
	// The only tool takes no parameters, so every call has the arguments "{}" and
	// the same number of tokens.
	const (
		fullArguments = "{}"
		chatTools     = `"tool_choice":"required","tools":[{"type":"function","function":{"name":"get_time",` +
			`"parameters":{"type":"object","properties":{}}}}]`
		messagesTools  = `"tool_choice":{"type":"any"},"tools":[{"name":"get_time","input_schema":{"type":"object","properties":{}}}]`
		responsesTools = `"tool_choice":"required","tools":[{"type":"function","name":"get_time",` +
			`"parameters":{"type":"object","properties":{}}}]`
	)

	type chatUsage struct {
		PromptTokens     int `json:"prompt_tokens"`
		CompletionTokens int `json:"completion_tokens"`
	}
	type chatToolCall struct {
		Function struct {
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	type chatResponse struct {
		Usage   *chatUsage `json:"usage"`
		Choices []struct {
			FinishReason *string `json:"finish_reason"`
			Message      struct {
				ToolCalls []chatToolCall `json:"tool_calls"`
			} `json:"message"`
			Delta struct {
				ToolCalls []chatToolCall `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}

	post := func(client *http.Client, path string, body string) []byte {
		resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		data, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK), "response body: %s", string(data))
		return data
	}

	chatBody := func(fields string) string {
		return fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],%s%s}`,
			common.TestModelName, testUserMessage, chatTools, fields)
	}

	postChat := func(client *http.Client, fields string) chatResponse {
		var resp chatResponse
		Expect(json.Unmarshal(post(client, "/v1/chat/completions", chatBody(fields)), &resp)).To(Succeed())
		return resp
	}

	// toolCallTokens returns the completion tokens of the tool call when no limit cuts it.
	toolCallTokens := func(client *http.Client) int {
		resp := postChat(client, "")
		Expect(resp.Choices).To(HaveLen(1))
		Expect(resp.Choices[0].FinishReason).To(HaveValue(Equal(common.ToolsFinishReason)))
		Expect(resp.Choices[0].Message.ToolCalls).To(HaveLen(1))
		Expect(resp.Choices[0].Message.ToolCalls[0].Function.Arguments).To(Equal(fullArguments))
		Expect(resp.Usage.CompletionTokens).To(BeNumerically(">", 1))
		return resp.Usage.CompletionTokens
	}

	It("ends a chat completion at max_tokens without the tool call that was cut", func() {
		client, err := startServer(context.TODO(), common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())
		limit := toolCallTokens(client) - 1

		for _, field := range []string{"max_tokens", "max_completion_tokens"} {
			resp := postChat(client, fmt.Sprintf(`,%q:%d`, field, limit))
			Expect(resp.Choices).To(HaveLen(1))
			Expect(resp.Choices[0].FinishReason).To(HaveValue(Equal(common.LengthFinishReason)), field)
			Expect(resp.Choices[0].Message.ToolCalls).To(BeEmpty(), field)
			Expect(resp.Usage.CompletionTokens).To(Equal(limit), field)
		}

		resp := postChat(client, fmt.Sprintf(`,"max_tokens":%d`, limit+1))
		Expect(resp.Choices[0].FinishReason).To(HaveValue(Equal(common.ToolsFinishReason)))
		Expect(resp.Choices[0].Message.ToolCalls).To(HaveLen(1))
		Expect(resp.Usage.CompletionTokens).To(Equal(limit + 1))
	})

	It("returns no tool calls when max_tokens cuts the second of two", func() {
		client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName,
			"--mode", common.ModeRandom, "--tool-call-extra-call-probability", "100"})
		Expect(err).NotTo(HaveOccurred())
		twoTools := `,"tools":[{"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{}}}},` +
			`{"type":"function","function":{"name":"get_date","parameters":{"type":"object","properties":{}}}}]`
		full := postChat(client, twoTools)
		Expect(full.Choices[0].Message.ToolCalls).To(HaveLen(2))
		limit := full.Usage.CompletionTokens - 1

		resp := postChat(client, fmt.Sprintf(`%s,"max_tokens":%d`, twoTools, limit))
		Expect(resp.Choices[0].FinishReason).To(HaveValue(Equal(common.LengthFinishReason)))
		Expect(resp.Choices[0].Message.ToolCalls).To(BeEmpty())
		Expect(resp.Usage.CompletionTokens).To(Equal(limit))
	})

	It("ends a chat completion at the context window", func() {
		client, err := startServer(context.TODO(), common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())
		unlimited := postChat(client, "")
		window := unlimited.Usage.PromptTokens + unlimited.Usage.CompletionTokens - 1

		client, err = startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName,
			"--mode", common.ModeRandom, engineFlag(common.FieldContextWindow), strconv.Itoa(window)})
		Expect(err).NotTo(HaveOccurred())
		resp := postChat(client, "")
		Expect(resp.Choices[0].FinishReason).To(HaveValue(Equal(common.LengthFinishReason)))
		Expect(resp.Usage.PromptTokens + resp.Usage.CompletionTokens).To(Equal(window))
	})

	It("stops streaming a chat completion's tool call at max_tokens", func() {
		client, err := startServer(context.TODO(), common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())
		limit := toolCallTokens(client) - 1

		body := chatBody(fmt.Sprintf(`,"max_tokens":%d,"stream":true,"stream_options":{"include_usage":true}`, limit))
		resp, err := client.Post(baseURL+"/chat/completions", "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		var arguments strings.Builder
		var finishReasons []string
		var usage *chatUsage
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
				continue
			}
			var chunk chatResponse
			Expect(json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk)).To(Succeed())
			if chunk.Usage != nil {
				usage = chunk.Usage
			}
			for _, choice := range chunk.Choices {
				for _, toolCall := range choice.Delta.ToolCalls {
					arguments.WriteString(toolCall.Function.Arguments)
				}
				if choice.FinishReason != nil {
					finishReasons = append(finishReasons, *choice.FinishReason)
				}
			}
		}
		Expect(scanner.Err()).NotTo(HaveOccurred())

		Expect(arguments.String()).NotTo(BeEmpty())
		Expect(arguments.String()).NotTo(Equal(fullArguments))
		Expect(fullArguments).To(HavePrefix(arguments.String()))
		Expect(finishReasons).To(Equal([]string{common.LengthFinishReason}))
		Expect(usage).NotTo(BeNil())
		Expect(usage.CompletionTokens).To(Equal(limit))
	})

	It("ends a message at max_tokens without the tool use that was cut", func() {
		client, err := startServer(context.TODO(), common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())
		limit := toolCallTokens(client) - 1
		body := fmt.Sprintf(`{"model":%q,"max_tokens":%d,"messages":[{"role":"user","content":%q}],%s`,
			common.TestModelName, limit, testUserMessage, messagesTools)

		resp := sendMessagesRequest(client, body+"}")
		Expect(resp.StopReason).To(HaveValue(Equal(api.MessagesStopReasonMaxTokens)))
		Expect(resp.Usage.OutputTokens).To(Equal(limit))
		Expect(resp.Content).To(Equal([]api.MessagesContentBlock{{Type: "text", Text: ""}}))

		events := readMessagesSSEStream(client, body+`,"stream":true}`)
		var partialJSON strings.Builder
		var delta *api.MessagesMessageDeltaEvent
		for _, event := range events {
			switch event.EventType {
			case api.MessagesEventContentBlockDelta:
				var blockDelta api.MessagesContentBlockDeltaEvent
				Expect(json.Unmarshal(event.Data, &blockDelta)).To(Succeed())
				partialJSON.WriteString(blockDelta.Delta.PartialJSON)
			case api.MessagesEventMessageDelta:
				delta = &api.MessagesMessageDeltaEvent{}
				Expect(json.Unmarshal(event.Data, delta)).To(Succeed())
			}
		}
		Expect(partialJSON.String()).NotTo(BeEmpty())
		Expect(partialJSON.String()).NotTo(Equal(fullArguments))
		Expect(fullArguments).To(HavePrefix(partialJSON.String()))
		Expect(delta).NotTo(BeNil())
		Expect(delta.Delta.StopReason).To(HaveValue(Equal(api.MessagesStopReasonMaxTokens)))
		Expect(delta.Usage.OutputTokens).To(Equal(limit))
	})

	It("ends a response at max_output_tokens without the function call that was cut", func() {
		client, err := startServer(context.TODO(), common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())
		limit := toolCallTokens(client) - 1
		body := fmt.Sprintf(`{"model":%q,"input":%q,"max_output_tokens":%d,%s}`,
			common.TestModelName, testUserMessage, limit, responsesTools)

		var resp struct {
			Status string            `json:"status"`
			Output []json.RawMessage `json:"output"`
			Usage  struct {
				OutputTokens int `json:"output_tokens"`
			} `json:"usage"`
		}
		Expect(json.Unmarshal(post(client, "/v1/responses", body), &resp)).To(Succeed())
		Expect(resp.Status).To(Equal(api.ResponsesStatusIncomplete))
		Expect(resp.Output).To(BeEmpty())
		Expect(resp.Usage.OutputTokens).To(Equal(limit))
	})
}))
