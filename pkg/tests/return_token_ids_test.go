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
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

const tokenIDsPrompt = "The quick brown fox jumps over the lazy dog"

// tokenIDsResponse holds the token-id fields vLLM adds when return_token_ids is set,
// in both their chat (top-level prompt ids) and completions (per-choice prompt ids) placements.
type tokenIDsResponse struct {
	PromptTokenIDs *[]uint32 `json:"prompt_token_ids"`
	Choices        []struct {
		Index          int       `json:"index"`
		PromptTokenIDs *[]uint32 `json:"prompt_token_ids"`
		TokenIDs       *[]uint32 `json:"token_ids"`
		FinishReason   *string   `json:"finish_reason"`
		Delta          struct {
			Role      string `json:"role"`
			ToolCalls []struct {
				ID string `json:"id"`
			} `json:"tool_calls"`
		} `json:"delta"`
	} `json:"choices"`
	Usage *api.Usage `json:"usage"`
}

func postJSON(client *http.Client, path, body string) *http.Response {
	resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(body))
	Expect(err).NotTo(HaveOccurred())
	if resp.StatusCode != http.StatusOK {
		data, _ := io.ReadAll(resp.Body)
		Fail(fmt.Sprintf("POST %s returned %d: %s", path, resp.StatusCode, data))
	}
	return resp
}

func readTokenIDsResponse(client *http.Client, path, body string) tokenIDsResponse {
	resp := postJSON(client, path, body)
	defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
	data, err := io.ReadAll(resp.Body)
	Expect(err).NotTo(HaveOccurred())
	var out tokenIDsResponse
	Expect(json.Unmarshal(data, &out)).To(Succeed())
	return out
}

func readTokenIDsStream(client *http.Client, path, body string) []tokenIDsResponse {
	return decodeTokenIDsStream(postJSON(client, path, body))
}

func decodeTokenIDsStream(resp *http.Response) []tokenIDsResponse {
	defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
	var chunks []tokenIDsResponse
	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
			continue
		}
		var chunk tokenIDsResponse
		Expect(json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &chunk)).To(Succeed())
		chunks = append(chunks, chunk)
	}
	Expect(scanner.Err()).NotTo(HaveOccurred())
	return chunks
}

func tokenize(client *http.Client, body string) []uint32 {
	resp := postJSON(client, "/tokenize", body)
	defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
	data, err := io.ReadAll(resp.Body)
	Expect(err).NotTo(HaveOccurred())
	var out api.TokenizeResponse
	Expect(json.Unmarshal(data, &out)).To(Succeed())
	return out.Tokens
}

// streamedTokenIDs concatenates the output token ids of every chunk of the first choice.
func streamedTokenIDs(chunks []tokenIDsResponse) []uint32 {
	ids := []uint32{}
	for _, chunk := range chunks {
		for _, choice := range chunk.Choices {
			if choice.Index == 0 && choice.TokenIDs != nil {
				ids = append(ids, *choice.TokenIDs...)
			}
		}
	}
	return ids
}

var _ = Describe("return_token_ids", withEngine("vllm", func() {
	var client *http.Client

	chatMessages := fmt.Sprintf(`[{"role":"user","content":%q}]`, tokenIDsPrompt)
	chatBody := func(extra string) string {
		return fmt.Sprintf(`{"model":%q,"messages":%s%s}`, common.QwenModelName, chatMessages, extra)
	}
	textBody := func(extra string) string {
		return fmt.Sprintf(`{"model":%q,"prompt":%q%s}`, common.QwenModelName, tokenIDsPrompt, extra)
	}

	BeforeEach(func() {
		var err error
		client, err = startServerWithArgs(context.TODO(),
			[]string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeEcho})
		Expect(err).NotTo(HaveOccurred())
	})

	It("omits token ids unless return_token_ids is set", func() {
		chat := readTokenIDsResponse(client, "/v1/chat/completions", chatBody(""))
		Expect(chat.PromptTokenIDs).To(BeNil())
		Expect(chat.Choices[0].TokenIDs).To(BeNil())

		text := readTokenIDsResponse(client, "/v1/completions", textBody(""))
		Expect(text.Choices[0].PromptTokenIDs).To(BeNil())
		Expect(text.Choices[0].TokenIDs).To(BeNil())

		chunks := append(readTokenIDsStream(client, "/v1/chat/completions", chatBody(`,"stream":true`)),
			readTokenIDsStream(client, "/v1/completions", textBody(`,"stream":true`))...)
		for _, chunk := range chunks {
			Expect(chunk.PromptTokenIDs).To(BeNil())
			for _, choice := range chunk.Choices {
				Expect(choice.PromptTokenIDs).To(BeNil())
				Expect(choice.TokenIDs).To(BeNil())
			}
		}
	})

	It("returns prompt and output token ids in a chat completion", func() {
		resp := readTokenIDsResponse(client, "/v1/chat/completions", chatBody(`,"return_token_ids":true`))
		Expect(resp.PromptTokenIDs).NotTo(BeNil())
		Expect(*resp.PromptTokenIDs).To(Equal(tokenize(client,
			fmt.Sprintf(`{"model":%q,"messages":%s}`, common.QwenModelName, chatMessages))))
		Expect(*resp.PromptTokenIDs).To(HaveLen(resp.Usage.PromptTokens))
		Expect(resp.Choices[0].TokenIDs).NotTo(BeNil())
		Expect(*resp.Choices[0].TokenIDs).To(HaveLen(resp.Usage.CompletionTokens))
	})

	It("returns prompt and output token ids per choice in a text completion", func() {
		resp := readTokenIDsResponse(client, "/v1/completions", textBody(`,"return_token_ids":true`))
		Expect(resp.PromptTokenIDs).To(BeNil())
		Expect(resp.Choices[0].PromptTokenIDs).NotTo(BeNil())
		Expect(*resp.Choices[0].PromptTokenIDs).To(Equal(tokenize(client,
			fmt.Sprintf(`{"model":%q,"prompt":%q}`, common.QwenModelName, tokenIDsPrompt))))
		Expect(resp.Choices[0].TokenIDs).NotTo(BeNil())
		Expect(*resp.Choices[0].TokenIDs).To(HaveLen(resp.Usage.CompletionTokens))
	})

	It("streams chat prompt ids once at the top level and output ids per chunk", func() {
		want := readTokenIDsResponse(client, "/v1/chat/completions", chatBody(`,"return_token_ids":true`))
		chunks := readTokenIDsStream(client, "/v1/chat/completions", chatBody(`,"return_token_ids":true,"stream":true`))

		Expect(chunks[0].PromptTokenIDs).NotTo(BeNil())
		Expect(*chunks[0].PromptTokenIDs).To(Equal(*want.PromptTokenIDs))
		for _, chunk := range chunks[1:] {
			Expect(chunk.PromptTokenIDs).To(BeNil())
		}
		Expect(streamedTokenIDs(chunks)).To(Equal(*want.Choices[0].TokenIDs))
	})

	It("streams chat prompt ids in the first chunk of each choice", func() {
		want := readTokenIDsResponse(client, "/v1/chat/completions", chatBody(`,"return_token_ids":true`))
		chunks := readTokenIDsStream(client, "/v1/chat/completions",
			chatBody(`,"return_token_ids":true,"stream":true,"n":2`))

		seen := map[int]bool{}
		withPromptIDs := map[int]int{}
		for _, chunk := range chunks {
			for _, choice := range chunk.Choices {
				if !seen[choice.Index] {
					seen[choice.Index] = true
					Expect(chunk.PromptTokenIDs).NotTo(BeNil())
					Expect(*chunk.PromptTokenIDs).To(Equal(*want.PromptTokenIDs))
				}
				if chunk.PromptTokenIDs != nil {
					withPromptIDs[choice.Index]++
				}
			}
		}
		Expect(withPromptIDs).To(Equal(map[int]int{0: 1, 1: 1}))
	})

	It("streams chat prompt ids for choices the cache hit threshold ends", func() {
		want := readTokenIDsResponse(client, "/v1/chat/completions", chatBody(`,"return_token_ids":true`))
		resp := postChatCompletions(client, chatBody(`,"return_token_ids":true,"stream":true,"n":2`),
			map[string]string{communication.CacheThresholdFinishReasonHeader: "true"})
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		chunks := decodeTokenIDsStream(resp)

		withPromptIDs := map[int]int{}
		finishReasons := map[int]string{}
		for _, chunk := range chunks {
			for _, choice := range chunk.Choices {
				// The choices end before any token, so no role chunk is sent.
				Expect(choice.Delta.Role).To(BeEmpty())
				if choice.FinishReason != nil {
					finishReasons[choice.Index] = *choice.FinishReason
				}
				if chunk.PromptTokenIDs != nil {
					withPromptIDs[choice.Index]++
					Expect(*chunk.PromptTokenIDs).To(Equal(*want.PromptTokenIDs))
				}
			}
		}
		Expect(finishReasons).To(Equal(map[int]string{
			0: common.CacheThresholdFinishReason, 1: common.CacheThresholdFinishReason}))
		Expect(withPromptIDs).To(Equal(map[int]int{0: 1, 1: 1}))
	})

	It("streams text prompt ids once in the choice and output ids per chunk", func() {
		want := readTokenIDsResponse(client, "/v1/completions", textBody(`,"return_token_ids":true`))
		chunks := readTokenIDsStream(client, "/v1/completions", textBody(`,"return_token_ids":true,"stream":true`))

		var withPromptIDs int
		for i, chunk := range chunks {
			Expect(chunk.PromptTokenIDs).To(BeNil())
			for _, choice := range chunk.Choices {
				if choice.PromptTokenIDs != nil {
					withPromptIDs++
					Expect(i).To(Equal(0))
					Expect(*choice.PromptTokenIDs).To(Equal(*want.Choices[0].PromptTokenIDs))
				}
			}
		}
		Expect(withPromptIDs).To(Equal(1))
		Expect(streamedTokenIDs(chunks)).To(Equal(*want.Choices[0].TokenIDs))
	})
}))

var _ = Describe("return_token_ids with reasoning and tools", withEngine("vllm", func() {
	It("streams the token ids of reasoning and content chunks", func() {
		client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.QwenModelName,
			"--mode", common.ModeEcho, "--reasoning-percentage", "50", "--enable-reasoning-parser"})
		Expect(err).NotTo(HaveOccurred())
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"return_token_ids":true`,
			common.QwenModelName, tokenIDsPrompt)

		want := readTokenIDsResponse(client, "/v1/chat/completions", body+`}`)
		chunks := readTokenIDsStream(client, "/v1/chat/completions", body+`,"stream":true}`)

		Expect(want.Choices[0].TokenIDs).NotTo(BeNil())
		Expect(*want.Choices[0].TokenIDs).To(HaveLen(want.Usage.CompletionTokens))
		Expect(streamedTokenIDs(chunks)).To(Equal(*want.Choices[0].TokenIDs))
	})

	It("streams the token ids of tool-call arguments", func() {
		client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName,
			"--mode", common.ModeRandom})
		Expect(err).NotTo(HaveOccurred())
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"weather?"}],`+
			`"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",`+
			`"properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required",`+
			`"return_token_ids":true,"stream":true,"stream_options":{"include_usage":true}}`, common.TestModelName)

		chunks := readTokenIDsStream(client, "/v1/chat/completions", body)
		usage := chunks[len(chunks)-1].Usage
		Expect(usage).NotTo(BeNil())
		calls := 0
		for _, chunk := range chunks {
			for _, choice := range chunk.Choices {
				for _, tc := range choice.Delta.ToolCalls {
					if tc.ID != "" {
						calls++
					}
				}
			}
		}
		Expect(calls).To(BeNumerically(">", 0))
		// Usage counts three tokens per call for its name, id and type, which have no token ids.
		Expect(streamedTokenIDs(chunks)).To(HaveLen(usage.CompletionTokens - 3*calls))
	})
}))

var _ = Describe("return_token_ids on sglang", withEngine("sglang", func() {
	var client *http.Client

	BeforeEach(func() {
		var err error
		client, err = startServerWithArgs(context.TODO(),
			[]string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeEcho})
		Expect(err).NotTo(HaveOccurred())
	})

	It("leaves token ids off chat completions", func() {
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"return_token_ids":true`,
			common.QwenModelName, tokenIDsPrompt)

		resp := readTokenIDsResponse(client, "/v1/chat/completions", body+`}`)
		Expect(resp.PromptTokenIDs).To(BeNil())
		Expect(resp.Choices[0].TokenIDs).To(BeNil())

		for _, chunk := range readTokenIDsStream(client, "/v1/chat/completions", body+`,"stream":true}`) {
			Expect(chunk.PromptTokenIDs).To(BeNil())
			for _, choice := range chunk.Choices {
				Expect(choice.TokenIDs).To(BeNil())
			}
		}
	})

	It("returns prompt and output token ids per choice in a text completion", func() {
		body := fmt.Sprintf(`{"model":%q,"prompt":%q,"return_token_ids":true`, common.QwenModelName, tokenIDsPrompt)

		resp := readTokenIDsResponse(client, "/v1/completions", body+`}`)
		Expect(resp.Choices[0].PromptTokenIDs).NotTo(BeNil())
		Expect(*resp.Choices[0].PromptTokenIDs).To(HaveLen(resp.Usage.PromptTokens))
		Expect(resp.Choices[0].TokenIDs).NotTo(BeNil())
		Expect(*resp.Choices[0].TokenIDs).To(HaveLen(resp.Usage.CompletionTokens))

		chunks := readTokenIDsStream(client, "/v1/completions", body+`,"stream":true}`)
		Expect(streamedTokenIDs(chunks)).To(Equal(*resp.Choices[0].TokenIDs))
	})
}))

var _ = Describe("return_token_ids with several prompts", withEngine("vllm", func() {
	prompts := []string{tokenIDsPrompt, "Completely unrelated words go right here"}
	textBody := func(extra string) string {
		return fmt.Sprintf(`{"model":%q,"prompt":[%q,%q],"return_token_ids":true%s}`,
			common.QwenModelName, prompts[0], prompts[1], extra)
	}

	// expectOwnPromptIDs checks that each prompt's choice carries that prompt's ids, once.
	expectOwnPromptIDs := func(client *http.Client, chunks []tokenIDsResponse) {
		sent := map[int]int{}
		for _, chunk := range chunks {
			for _, choice := range chunk.Choices {
				if choice.PromptTokenIDs != nil {
					sent[choice.Index]++
					Expect(*choice.PromptTokenIDs).To(Equal(tokenize(client,
						fmt.Sprintf(`{"model":%q,"prompt":%q}`, common.QwenModelName, prompts[choice.Index]))))
				}
			}
		}
		Expect(sent).To(Equal(map[int]int{0: 1, 1: 1}))
	}

	It("sends each prompt its own prompt ids", func() {
		client, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeEcho})
		Expect(err).NotTo(HaveOccurred())

		expectOwnPromptIDs(client, []tokenIDsResponse{readTokenIDsResponse(client, "/v1/completions", textBody(""))})
		expectOwnPromptIDs(client, readTokenIDsStream(client, "/v1/completions", textBody(`,"stream":true`)))
	})

	It("sends each prompt its own prompt ids when the cache hit threshold ends the choices", func() {
		client, err := startServerWithArgsAndEnv(context.TODO(), common.ModeEcho,
			[]string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeEcho, "--enable-kvcache",
				"--kv-cache-size", "16", "--block-size", "8", "--global-cache-hit-threshold", "0.5"},
			map[string]string{"POD_IP": "localhost"})
		Expect(err).NotTo(HaveOccurred())

		chunks := readTokenIDsStream(client, "/v1/completions", textBody(`,"stream":true`))
		expectOwnPromptIDs(client, chunks)
	})
}))
