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
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// vLLM uses the kv_transfer_params.prompt_token_ids of a chat completion or a
// Messages request as the prompt instead of rendering the messages; llm-d-async sends them to resume a
// cut-off generation from the exact tokens it had.
var _ = Describe("kv_transfer_params.prompt_token_ids", func() {
	const textMessages = `[{"role": "user", "content": "This text is unrelated to the forwarded ids and longer than them"}]`

	// chat posts a chat completion with the given messages and, unless kv is
	// empty, kv_transfer_params; extra is appended to the body as more fields.
	chat := func(client *http.Client, messages string, kv string, extra string) (int, []byte) {
		body := fmt.Sprintf(`{"model": "%s", "max_tokens": 2, "messages": %s`, common.TestModelName, messages)
		if kv != "" {
			body += `, "kv_transfer_params": ` + kv
		}
		body += extra + "}"
		resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		data, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		return resp.StatusCode, data
	}

	// messages posts a Messages request with the given messages and
	// kv_transfer_params to path; extra is appended to the body as more fields.
	messages := func(client *http.Client, path string, messages string, kv string, extra string) (int, []byte) {
		return postMessagesRoute(client, path, fmt.Sprintf(`{"model": "%s", "max_tokens": 2, "messages": %s, `+
			`"kv_transfer_params": %s%s}`, common.TestModelName, messages, kv, extra))
	}

	// inputTokensOf returns the input_tokens of a /v1/messages response.
	inputTokensOf := func(status int, data []byte) int {
		Expect(status).To(Equal(http.StatusOK), string(data))
		var resp api.MessagesResponse
		Expect(json.Unmarshal(data, &resp)).To(Succeed())
		return resp.Usage.InputTokens
	}

	usageOf := func(status int, data []byte) api.Usage {
		Expect(status).To(Equal(http.StatusOK), string(data))
		var resp api.ChatCompletionsResponse
		Expect(json.Unmarshal(data, &resp)).To(Succeed())
		Expect(resp.Usage).NotTo(BeNil())
		return *resp.Usage
	}

	startServer := func(extraArgs ...string) *http.Client {
		args := append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}, extraArgs...)
		client, err := startServerWithArgs(context.TODO(), args)
		Expect(err).NotTo(HaveOccurred())
		return client
	}

	expectMessagesRendered := func(client *http.Client) {
		rendered := inputTokensOf(messages(client, "/v1/messages", textMessages, `null`, ""))
		Expect(rendered).NotTo(Equal(5))
		for _, ids := range []string{`[11, 12, 13, 14, 15]`, `[-1]`, `5`} {
			Expect(inputTokensOf(messages(client, "/v1/messages", textMessages, `{"prompt_token_ids": `+ids+`}`, ""))).
				To(Equal(rendered))
		}
	}

	Context("on vllm with --enable-prompt-token-ids", withEngine(vllmEngine, func() {
		startEnabled := func(extraArgs ...string) *http.Client {
			return startServer(append([]string{"--enable-prompt-token-ids"}, extraArgs...)...)
		}

		It("should use the forwarded ids as the prompt", func() {
			client := startEnabled()
			rendered := usageOf(chat(client, textMessages, "", ""))
			Expect(rendered.PromptTokens).NotTo(Equal(5))

			usage := usageOf(chat(client, textMessages, `{"prompt_token_ids": [11, 12, 13, 14, 15]}`, ""))
			Expect(usage.PromptTokens).To(Equal(5))
			Expect(usage.TotalTokens).To(Equal(5 + usage.CompletionTokens))
		})

		It("should use them next to the other kv_transfer_params fields", func() {
			client := startEnabled()
			usage := usageOf(chat(client, textMessages,
				`{"do_remote_decode": false, "prompt_token_ids": [11, 12, 13], "remote_host": null}`, ""))
			Expect(usage.PromptTokens).To(Equal(3))
		})

		It("should count them in a streamed usage", func() {
			client := startEnabled()
			status, data := chat(client, textMessages, `{"prompt_token_ids": [11, 12, 13, 14, 15, 16, 17]}`,
				`, "stream": true, "stream_options": {"include_usage": true}`)
			Expect(status).To(Equal(http.StatusOK))
			var usage *api.Usage
			for _, line := range strings.Split(string(data), "\n") {
				payload, ok := strings.CutPrefix(line, "data: ")
				if !ok || payload == "[DONE]" {
					continue
				}
				var chunk api.ChatCompletionsRespChunk
				Expect(json.Unmarshal([]byte(payload), &chunk)).To(Succeed())
				if chunk.Usage != nil {
					usage = chunk.Usage
				}
			}
			Expect(usage).NotTo(BeNil())
			Expect(usage.PromptTokens).To(Equal(7))
		})

		It("should return the forwarded ids as prompt_token_ids, ready to resume from", func() {
			client := startEnabled()
			status, data := chat(client, textMessages, `{"prompt_token_ids": [11, 12, 13, 14, 15]}`,
				`, "return_token_ids": true`)
			Expect(status).To(Equal(http.StatusOK), string(data))
			var resp api.ChatCompletionsResponse
			Expect(json.Unmarshal(data, &resp)).To(Succeed())
			Expect(resp.PromptTokenIDs).To(Equal([]uint32{11, 12, 13, 14, 15}))
			generated := resp.Choices[0].TokenIDs
			Expect(generated).To(HaveLen(resp.Usage.CompletionTokens))

			// A resumed request sends the prompt ids and the generated ones back as its prompt.
			resumed, err := json.Marshal(append(append([]uint32{}, resp.PromptTokenIDs...), generated...))
			Expect(err).NotTo(HaveOccurred())
			usage := usageOf(chat(client, textMessages, `{"prompt_token_ids": `+string(resumed)+`}`, ""))
			Expect(usage.PromptTokens).To(Equal(5 + len(generated)))
		})

		It("should render the messages when the ids are null", func() {
			client := startEnabled()
			rendered := usageOf(chat(client, textMessages, "", ""))
			usage := usageOf(chat(client, textMessages, `{"prompt_token_ids": null}`, ""))
			Expect(usage.PromptTokens).To(Equal(rendered.PromptTokens))
		})

		It("should ignore the ids, valid or not, when the messages carry media", func() {
			client := startEnabled()
			messages := `[{"role": "user", "content": [{"type": "text", "text": "describe"},` +
				`{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]`
			rendered := usageOf(chat(client, messages, "", ""))
			Expect(usageOf(chat(client, messages, `{"prompt_token_ids": [11, 12]}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
			Expect(usageOf(chat(client, messages, `{"prompt_token_ids": []}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
		})

		It("should read only the exact prompt_token_ids key, as vLLM does", func() {
			client := startEnabled()
			rendered := usageOf(chat(client, textMessages, "", ""))
			Expect(usageOf(chat(client, textMessages, `{"PROMPT_TOKEN_IDS": [11, 12]}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
		})

		DescribeTable("should ignore the ids, valid or not, when the request asks for the rendered prompt",
			func(field string) {
				client := startEnabled()
				rendered := usageOf(chat(client, textMessages, "", ""))
				Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": [11, 12]}`, field)).PromptTokens).
					To(Equal(rendered.PromptTokens))
				Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": []}`, field)).PromptTokens).
					To(Equal(rendered.PromptTokens))
			},
			Entry("echo", `, "echo": true`),
			Entry("echo as a Pydantic string", `, "echo": "true"`),
			Entry("return_prompt_text", `, "return_prompt_text": true`),
		)

		It("should use the ids when echo and return_prompt_text are false", func() {
			client := startEnabled()
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": [11, 12]}`,
				`, "echo": false, "return_prompt_text": false`)).PromptTokens).To(Equal(2))
		})

		DescribeTable("should reject malformed ids with vLLM's error",
			func(ids string) {
				client := startEnabled()
				status, data := chat(client, textMessages, `{"prompt_token_ids": `+ids+`}`, "")
				Expect(status).To(Equal(http.StatusBadRequest))
				apiErr := apiErrorFromBody(data)
				Expect(apiErr.Message).To(Equal("`kv_transfer_params['prompt_token_ids']` must be a non-empty list " +
					"of non-negative integers. (parameter=kv_transfer_params.prompt_token_ids)"))
				Expect(apiErr.Param).To(HaveValue(Equal("kv_transfer_params.prompt_token_ids")))
			},
			Entry("an empty list", `[]`),
			Entry("a negative id", `[-1]`),
			Entry("a string", `["a"]`),
			Entry("a boolean", `[true]`),
			Entry("a number", `5`),
		)

		It("should reject an id too large for a token id", func() {
			client := startEnabled()
			status, data := chat(client, textMessages, `{"prompt_token_ids": [1, 10000000000]}`, "")
			Expect(status).To(Equal(http.StatusBadRequest))
			Expect(apiErrorFromBody(data).Message).To(Equal(
				"Token id 10000000000 is out of vocabulary (parameter=kv_transfer_params.prompt_token_ids)"))
		})

		It("should reject a forwarded prompt longer than max-model-len with vLLM's error", func() {
			client := startEnabled("--max-model-len", "10")
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": [1, 2, 3, 4, 5, 6, 7]}`, "")).PromptTokens).
				To(Equal(7))

			// ids returns a forwarded prompt of n ids.
			ids := func(n int) string {
				list := make([]string, n)
				for i := range list {
					list[i] = strconv.Itoa(i + 1)
				}
				return `{"prompt_token_ids": [` + strings.Join(list, ",") + `]}`
			}
			status, data := chat(client, textMessages, ids(11), "")
			Expect(status).To(Equal(http.StatusBadRequest))
			apiErr := apiErrorFromBody(data)
			Expect(apiErr.Message).To(Equal("Input length (11) exceeds model's maximum context length (10)."))
			Expect(apiErr.Param).To(BeNil())

			// A prompt that fills max-model-len leaves no room for output.
			status, data = chat(client, textMessages, ids(10), "")
			Expect(status).To(Equal(http.StatusBadRequest))
			apiErr = apiErrorFromBody(data)
			Expect(apiErr.Message).To(Equal("max_tokens must be at least 1, got 0. (parameter=max_tokens, value=0)"))
			Expect(apiErr.Param).To(HaveValue(Equal("max_tokens")))
		})

		It("should hit the KV cache blocks a resumed prompt shares with the first attempt", func() {
			const blockSize = 8
			client, err := startServerWithArgsAndEnv(context.TODO(), "", []string{"cmd", "--model", common.TestModelName,
				"--enable-kvcache", "--block-size", strconv.Itoa(blockSize), "--zmq-endpoint", "",
				"--enable-prompt-token-ids"},
				map[string]string{"POD_IP": "localhost"})
			Expect(err).NotTo(HaveOccurred())

			first := `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]`
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": `+first+`}`, "")).PromptTokens).To(Equal(18))

			// The resumed prompt is the first one plus the tokens generated before
			// the cut. Its messages differ from the first request's, so a cache hit
			// can only come from the ids.
			resumed := `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 501, 502, 503]`
			otherMessages := `[{"role": "user", "content": "Completely different words that share no prefix"}]`
			usage := usageOf(chat(client, otherMessages, `{"prompt_token_ids": `+resumed+`}`, ""))
			Expect(usage.PromptTokens).To(Equal(21))
			Expect(usage.PromptTokensDetails).NotTo(BeNil())
			Expect(usage.PromptTokensDetails.CachedTokens).To(Equal(16))
		})

		It("should use them as the prompt of a Messages request", func() {
			client := startEnabled()
			rendered := inputTokensOf(messages(client, "/v1/messages", textMessages, `null`, ""))
			Expect(rendered).NotTo(Equal(5))
			const ids = `{"prompt_token_ids": [11, 12, 13, 14, 15]}`
			Expect(inputTokensOf(messages(client, "/v1/messages", textMessages, ids, ""))).To(Equal(5))

			By("still using them with echo and return_prompt_text, which a Messages request does not have")
			Expect(inputTokensOf(messages(client, "/v1/messages", textMessages, ids,
				`, "echo": true, "return_prompt_text": true`))).To(Equal(5))

			By("not reading them on count_tokens")
			status, data := messages(client, "/v1/messages/count_tokens", textMessages, ids, "")
			Expect(status).To(Equal(http.StatusOK), string(data))
			var count api.MessagesCountTokensResponse
			Expect(json.Unmarshal(data, &count)).To(Succeed())
			Expect(count.InputTokens).To(Equal(rendered))
		})

		It("should count them in a streamed Messages usage", func() {
			client := startEnabled()
			events := readMessagesSSEStream(client, fmt.Sprintf(`{"model": "%s", "max_tokens": 2, "stream": true, `+
				`"messages": %s, "kv_transfer_params": {"prompt_token_ids": [11, 12, 13]}}`, common.TestModelName, textMessages))
			Expect(events).NotTo(BeEmpty())
			Expect(events[0].EventType).To(Equal("message_start"))
			var start struct {
				Message api.MessagesResponse `json:"message"`
			}
			Expect(json.Unmarshal(events[0].Data, &start)).To(Succeed())
			Expect(start.Message.Usage.InputTokens).To(Equal(3))
		})

		It("should ignore the ids, valid or not, when a Messages request carries an image", func() {
			client := startEnabled()
			image := `{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}`
			for _, content := range []string{
				`[{"type": "text", "text": "describe"}, ` + image + `]`,
				`[{"type": "tool_result", "tool_use_id": "t", "content": [` + image + `]}]`,
			} {
				withImage := `[{"role": "user", "content": ` + content + `}]`
				rendered := inputTokensOf(messages(client, "/v1/messages", withImage, `null`, ""))
				for _, ids := range []string{`[11, 12]`, `[]`} {
					Expect(inputTokensOf(messages(client, "/v1/messages", withImage, `{"prompt_token_ids": `+ids+`}`, ""))).
						To(Equal(rendered))
				}
			}
		})

		It("should reject a Messages request's ids with the same errors as a chat completion's", func() {
			client := startEnabled("--max-model-len", "10")
			for _, ids := range []string{`[]`, `[-1]`, `["a"]`, `5`, `[10000000000]`,
				`[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]`, `[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]`} {
				kv := `{"prompt_token_ids": ` + ids + `}`
				status, data := chat(client, textMessages, kv, "")
				Expect(status).To(Equal(http.StatusBadRequest), ids)
				expected := apiErrorFromBody(data).Message

				status, data = messages(client, "/v1/messages", textMessages, kv, "")
				Expect(status).To(Equal(http.StatusBadRequest), ids)
				var body struct {
					Error struct {
						Message string `json:"message"`
					} `json:"error"`
				}
				Expect(json.Unmarshal(data, &body)).To(Succeed())
				Expect(body.Error.Message).To(Equal(expected))
			}
		})

		It("should leave text completions unchanged, as vLLM does", func() {
			client := startEnabled()
			body := fmt.Sprintf(`{"model": "%s", "max_tokens": 2, "prompt": [1, 2, 3], "kv_transfer_params": `+
				`{"prompt_token_ids": [11, 12, 13, 14, 15]}}`, common.TestModelName)
			resp, err := client.Post("http://localhost/v1/completions", "application/json", strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			var textResp api.TextCompletionsResponse
			Expect(json.NewDecoder(resp.Body).Decode(&textResp)).To(Succeed())
			Expect(textResp.Usage).NotTo(BeNil())
			Expect(textResp.Usage.PromptTokens).To(Equal(3))
		})
	}))

	Context("on vllm without --enable-prompt-token-ids", withEngine(vllmEngine, func() {
		It("should render the messages and not check the ids, as vLLM does by default", func() {
			client := startServer()
			rendered := usageOf(chat(client, textMessages, "", ""))
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": [11, 12, 13, 14, 15]}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": [-1]}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": 5}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
		})

		It("should render a Messages request and not check the ids", func() {
			expectMessagesRendered(startServer())
		})

		It("should return the rendered prompt ids with return_token_ids", func() {
			client := startServer()
			status, data := chat(client, textMessages, `{"prompt_token_ids": [11, 12, 13, 14, 15]}`,
				`, "return_token_ids": true`)
			Expect(status).To(Equal(http.StatusOK), string(data))
			var resp api.ChatCompletionsResponse
			Expect(json.Unmarshal(data, &resp)).To(Succeed())
			Expect(resp.PromptTokenIDs).To(HaveLen(resp.Usage.PromptTokens))
			Expect(resp.PromptTokenIDs).NotTo(Equal([]uint32{11, 12, 13, 14, 15}))
		})
	}))

	Context("on sglang", withEngine("sglang", func() {
		It("should render the messages and ignore the ids, which sglang does not have", func() {
			client := startServer()
			rendered := usageOf(chat(client, textMessages, "", ""))
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": [11, 12, 13, 14, 15]}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
			Expect(usageOf(chat(client, textMessages, `{"prompt_token_ids": [-1]}`, "")).PromptTokens).
				To(Equal(rendered.PromptTokens))
		})

		It("should render a Messages request and ignore the ids", func() {
			expectMessagesRendered(startServer())
		})
	}))
})
