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
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// postEmbeddings sends a raw /v1/embeddings request, for the fields the OpenAI
// client's own types cannot carry.
func postEmbeddings(client *http.Client, body string) *api.EmbeddingResponse {
	resp, err := client.Post("http://localhost/v1/embeddings", "application/json", strings.NewReader(body))
	Expect(err).NotTo(HaveOccurred())
	defer resp.Body.Close() //nolint:errcheck

	data, err := io.ReadAll(resp.Body)
	Expect(err).NotTo(HaveOccurred())
	Expect(resp.StatusCode).To(Equal(http.StatusOK), "response body: %s", string(data))

	var embeddings api.EmbeddingResponse
	Expect(json.Unmarshal(data, &embeddings)).To(Succeed())
	return &embeddings
}

var _ = Describe("Simulator for /v1/embeddings", forEachEngine(func() {
	var ctx context.Context

	BeforeEach(func() {
		ctx = context.TODO()
	})

	It("returns one vector of the default width for a single input", func() {
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client),
			option.WithMaxRetries(0))

		resp, err := openaiclient.Embeddings.New(ctx, openai.EmbeddingNewParams{
			Input: openai.EmbeddingNewParamsInputUnion{OfString: param.NewOpt(testUserMessage)},
			Model: common.TestModelName,
		})
		Expect(err).NotTo(HaveOccurred())

		// The client types both fields as constants rather than strings.
		Expect(resp.Object).To(BeEquivalentTo("list"))
		Expect(resp.Model).To(Equal(common.TestModelName))
		Expect(resp.Data).To(HaveLen(1))
		Expect(resp.Data[0].Object).To(BeEquivalentTo("embedding"))
		Expect(resp.Data[0].Index).To(BeZero())
		Expect(resp.Data[0].Embedding).To(HaveLen(384))
		Expect(resp.Usage.PromptTokens).To(BeNumerically(">", 0))
		Expect(resp.Usage.TotalTokens).To(Equal(resp.Usage.PromptTokens))
	})

	It("returns one vector per input, indexed in request order", func() {
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		openaiclient := openai.NewClient(
			option.WithBaseURL(baseURL),
			option.WithHTTPClient(client),
			option.WithMaxRetries(0))

		resp, err := openaiclient.Embeddings.New(ctx, openai.EmbeddingNewParams{
			Input: openai.EmbeddingNewParamsInputUnion{
				OfArrayOfStrings: []string{"first input", "second input", "third input"},
			},
			Model: common.TestModelName,
		})
		Expect(err).NotTo(HaveOccurred())

		Expect(resp.Data).To(HaveLen(3))
		for i, item := range resp.Data {
			Expect(item.Index).To(BeNumerically("==", i))
			Expect(item.Embedding).To(HaveLen(384))
		}
	})

	It("honors the requested number of dimensions", func() {
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		embeddings := postEmbeddings(client, `{"model":"`+common.TestModelName+
			`","input":"`+testUserMessage+`","dimensions":8}`)

		Expect(embeddings.Data).To(HaveLen(1))
		vector, ok := embeddings.Data[0].Embedding.([]any)
		Expect(ok).To(BeTrue(), "embedding: %v", embeddings.Data[0].Embedding)
		Expect(vector).To(HaveLen(8))
	})

	It("returns a base64 vector when that encoding format is requested", func() {
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		embeddings := postEmbeddings(client, `{"model":"`+common.TestModelName+
			`","input":"`+testUserMessage+`","dimensions":8,"encoding_format":"base64"}`)

		Expect(embeddings.Data).To(HaveLen(1))
		encoded, ok := embeddings.Data[0].Embedding.(string)
		Expect(ok).To(BeTrue(), "embedding: %v", embeddings.Data[0].Embedding)
		decoded, err := base64.StdEncoding.DecodeString(encoded)
		Expect(err).NotTo(HaveOccurred())
		// Little-endian float32s, so four bytes per dimension.
		Expect(decoded).To(HaveLen(8 * 4))
	})

	It("accepts token ids as input", func() {
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		embeddings := postEmbeddings(client, `{"model":"`+common.TestModelName+
			`","input":[1037, 2024, 3899],"dimensions":8}`)

		Expect(embeddings.Data).To(HaveLen(1))
		Expect(embeddings.Usage.PromptTokens).To(BeNumerically(">", 0))
	})

	It("rejects an unknown model", func() {
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		resp, err := client.Post("http://localhost/v1/embeddings", "application/json",
			strings.NewReader(`{"model":"unknown-model","input":"`+testUserMessage+`"}`))
		Expect(err).NotTo(HaveOccurred())
		defer resp.Body.Close() //nolint:errcheck

		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusNotFound))
		Expect(string(body)).To(ContainSubstring("The model `unknown-model` does not exist."))
	})

	It("uses the base model when the request names none", func() {
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		embeddings := postEmbeddings(client, `{"input":"`+testUserMessage+`"}`)

		Expect(embeddings.Model).To(Equal(common.TestModelName))
	})

	DescribeTable("model validation with a served model name",
		func(reqBody string, expectedStatus int) {
			client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName,
				"--mode", common.ModeRandom, "--served-model-name", "alias"})
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Post("http://localhost/v1/embeddings", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer resp.Body.Close() //nolint:errcheck

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(expectedStatus), string(body))
		},
		Entry("accepts the served model name", `{"model":"alias","input":"`+testUserMessage+`"}`, http.StatusOK),
		Entry("accepts a request without a model", `{"input":"`+testUserMessage+`"}`, http.StatusOK),
		Entry("rejects an unknown model", `{"model":"unknown-model","input":"`+testUserMessage+`"}`, http.StatusNotFound),
	)
}))

// postEmbeddingsWithContextWindow starts a server with the given context
// window and posts a /v1/embeddings request made of the given body fields.
func postEmbeddingsWithContextWindow(ctx context.Context, window int, fields string) (int, []byte) {
	client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName,
		"--mode", common.ModeRandom, engineFlag(common.FieldContextWindow), strconv.Itoa(window)})
	Expect(err).NotTo(HaveOccurred())

	resp, err := client.Post("http://localhost/v1/embeddings", "application/json",
		strings.NewReader(`{"model":"`+common.TestModelName+`",`+fields+`}`))
	Expect(err).NotTo(HaveOccurred())
	defer resp.Body.Close() //nolint:errcheck

	body, err := io.ReadAll(resp.Body)
	Expect(err).NotTo(HaveOccurred())
	return resp.StatusCode, body
}

var _ = Describe("vLLM /v1/embeddings with a context window of 4 tokens", withEngine(vllmEngine, func() {
	var ctx context.Context

	BeforeEach(func() {
		ctx = context.TODO()
	})

	embed := func(fields string) api.EmbeddingResponse {
		status, body := postEmbeddingsWithContextWindow(ctx, 4, fields)
		Expect(status).To(Equal(http.StatusOK), "response body: %s", string(body))

		var embeddings api.EmbeddingResponse
		Expect(json.Unmarshal(body, &embeddings)).To(Succeed())
		return embeddings
	}

	DescribeTable("accepts inputs that fit, or that truncate_prompt_tokens cuts to fit",
		func(fields string, expectedPromptTokens int) {
			Expect(embed(fields).Usage.PromptTokens).To(Equal(expectedPromptTokens))
		},
		Entry("token ids at the limit", `"input":[1, 2, 3, 4]`, 4),
		Entry("text at the limit", `"input":"one two three four"`, 4),
		Entry("sequences that each fit", `"input":[[1, 2, 3], [4, 5, 6]]`, 6),
		Entry("token ids cut to the window", `"input":[1, 2, 3, 4, 5, 6],"truncate_prompt_tokens":-1`, 4),
		Entry("token ids cut to the window size", `"input":[1, 2, 3, 4, 5, 6],"truncate_prompt_tokens":4`, 4),
		Entry("token ids cut below the window", `"input":[1, 2, 3],"truncate_prompt_tokens":2`, 2),
		Entry("token ids shorter than the cut", `"input":[1, 2],"truncate_prompt_tokens":4`, 2),
		Entry("each sequence cut on its own", `"input":[[1, 2, 3], [4, 5, 6]],"truncate_prompt_tokens":2`, 4),
		Entry("text cut below the window", `"input":"one two three four five six","truncate_prompt_tokens":3`, 3),
	)

	It("embeds only the tokens truncate_prompt_tokens keeps", func() {
		truncated := embed(`"input":[1, 2, 3, 4, 5, 6],"truncate_prompt_tokens":4,"dimensions":8`)
		leading := embed(`"input":[1, 2, 3, 4],"dimensions":8`)
		toWindow := embed(`"input":[1, 2, 3, 4, 5, 6],"truncate_prompt_tokens":-1,"dimensions":8`)
		batch := embed(`"input":[[1, 2, 3, 4, 5, 6], [9, 8, 7]],"truncate_prompt_tokens":4,"dimensions":8`)
		second := embed(`"input":[9, 8, 7],"dimensions":8`)

		Expect(truncated.Data).To(HaveLen(1))
		Expect(truncated.Data[0].Embedding).To(Equal(leading.Data[0].Embedding))
		Expect(toWindow.Data[0].Embedding).To(Equal(leading.Data[0].Embedding))
		Expect(batch.Data).To(HaveLen(2))
		Expect(batch.Data[0].Embedding).To(Equal(leading.Data[0].Embedding))
		Expect(batch.Data[1].Embedding).To(Equal(second.Data[0].Embedding))
	})

	DescribeTable("rejects inputs over the limit",
		func(fields string, expectedCount string) {
			status, body := postEmbeddingsWithContextWindow(ctx, 4, fields)
			Expect(status).To(Equal(http.StatusBadRequest), "response body: %s", string(body))

			apiErr := apiErrorFromBody(body)
			Expect(apiErr.Message).To(Equal("This model's maximum context length is 4 tokens. However, your prompt contains " +
				expectedCount + " input tokens, which exceeds this limit even without any output tokens. " +
				"Please reduce the length of the input prompt. (parameter=input_tokens, value=" +
				strings.TrimPrefix(expectedCount, "at least ") + ")"))
			Expect(apiErr.Param).To(HaveValue(Equal("input_tokens")))
		},
		Entry("token ids one over the limit", `"input":[1, 2, 3, 4, 5]`, "at least 5"),
		Entry("token ids two over the limit", `"input":[1, 2, 3, 4, 5, 6]`, "6"),
		Entry("one of several token sequences over the limit", `"input":[[1, 2], [1, 2, 3, 4, 5, 6]]`, "6"),
		Entry("text over the limit", `"input":"one two three four five six seven eight nine ten"`, "at least 5"),
		Entry("one of several texts over the limit", `"input":["one two", "one two three four five six"]`, "at least 5"),
	)

	DescribeTable("rejects a truncate_prompt_tokens it cannot apply",
		func(fields string, expectedParam string, expectedMessage string) {
			status, body := postEmbeddingsWithContextWindow(ctx, 4, fields)
			Expect(status).To(Equal(http.StatusBadRequest), "response body: %s", string(body))

			apiErr := apiErrorFromBody(body)
			Expect(apiErr.Message).To(Equal(expectedMessage))
			if expectedParam == "" {
				Expect(apiErr.Param).To(BeNil())
			} else {
				Expect(apiErr.Param).To(HaveValue(Equal(expectedParam)))
			}
		},
		Entry("below -1", `"input":[1, 2],"truncate_prompt_tokens":-2`, "body.truncate_prompt_tokens",
			"truncate_prompt_tokens must be an integer of at least -1, got -2."),
		Entry("not an integer", `"input":[1, 2],"truncate_prompt_tokens":"abc"`, "body.truncate_prompt_tokens",
			`truncate_prompt_tokens must be an integer of at least -1, got "abc".`),
		Entry("above the limit", `"input":[1, 2],"truncate_prompt_tokens":5`, "truncate_prompt_tokens",
			"truncate_prompt_tokens=5 cannot be greater than max_model_len = 4. "+
				"Please request a smaller truncation size. (parameter=truncate_prompt_tokens, value=5)"),
		Entry("above the limit, before the inputs are looked at", `"input":["", "one"],"truncate_prompt_tokens":5`, "truncate_prompt_tokens",
			"truncate_prompt_tokens=5 cannot be greater than max_model_len = 4. "+
				"Please request a smaller truncation size. (parameter=truncate_prompt_tokens, value=5)"),
		Entry("zero, which leaves nothing to embed", `"input":[1, 2],"truncate_prompt_tokens":0`, "",
			"The decoder prompt cannot be empty"),
	)
}))

var _ = Describe("SGLang /v1/embeddings with a context length of 16 tokens", withEngine("sglang", func() {
	DescribeTable("accepts inputs of up to 10 tokens, whatever truncate_prompt_tokens holds",
		func(fields string, expectedPromptTokens int) {
			status, body := postEmbeddingsWithContextWindow(context.TODO(), 16, fields)
			Expect(status).To(Equal(http.StatusOK), "response body: %s", string(body))

			var embeddings api.EmbeddingResponse
			Expect(json.Unmarshal(body, &embeddings)).To(Succeed())
			Expect(embeddings.Usage.PromptTokens).To(Equal(expectedPromptTokens))
		},
		Entry("token ids at the limit", `"input":[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]`, 10),
		Entry("text at the limit", `"input":"one two three four five six seven eight nine ten"`, 10),
		Entry("sequences that each fit", `"input":[[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]`, 12),
		Entry("truncate_prompt_tokens inside the limit", `"input":[1, 2, 3],"truncate_prompt_tokens":2`, 3),
		Entry("truncate_prompt_tokens above the limit", `"input":[1, 2, 3],"truncate_prompt_tokens":99`, 3),
		Entry("truncate_prompt_tokens below -1", `"input":[1, 2, 3],"truncate_prompt_tokens":-2`, 3),
		Entry("truncate_prompt_tokens that is not an integer", `"input":[1, 2, 3],"truncate_prompt_tokens":"abc"`, 3),
	)

	DescribeTable("rejects inputs of more than 10 tokens",
		func(fields string, inputLength int) {
			status, body := postEmbeddingsWithContextWindow(context.TODO(), 16, fields)
			Expect(status).To(Equal(http.StatusBadRequest), "response body: %s", string(body))

			apiErr := apiErrorFromBody(body)
			Expect(apiErr.Message).To(Equal(fmt.Sprintf("Input length (%d tokens) exceeds the maximum allowed length "+
				"(10 tokens). This model's maximum context length is 10 tokens on this server. "+
				"Use a shorter input or enable --allow-auto-truncate.", inputLength)))
			Expect(apiErr.Type).To(Equal("BadRequestError"))
			Expect(apiErr.Param).To(BeNil())
		},
		Entry("token ids one over the limit", `"input":[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]`, 11),
		Entry("one of several token sequences over the limit",
			`"input":[[1, 2], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]]`, 12),
		Entry("text over the limit",
			`"input":"one two three four five six seven eight nine ten eleven twelve thirteen"`, 13),
		Entry("one of several texts over the limit",
			`"input":["one two", "one two three four five six seven eight nine ten eleven"]`, 11),
	)
}))
