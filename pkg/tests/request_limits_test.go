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
	"errors"
	"net/http"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = Describe("Request limits", forEachEngine(func() {
	It("enforces max-n-sequences after an /admin/config update", func() {
		ctx := context.Background()
		client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())

		openaiClient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)
		params.N = param.NewOpt(int64(2))
		_, err = openaiClient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())

		resp := postAdminConfig(client, `{"max-n-sequences":1}`)
		Expect(resp.Body.Close()).To(Succeed())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		_, err = openaiClient.Chat.Completions.New(ctx, params)
		Expect(err).To(HaveOccurred())
		var openaiError *openai.Error
		Expect(errors.As(err, &openaiError)).To(BeTrue())
		Expect(openaiError.StatusCode).To(Equal(http.StatusBadRequest))
	})

	It("enforces max-completion-prompts after an /admin/config update", func() {
		ctx := context.Background()
		client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())

		openaiClient, params := getOpenAIClientAndCompletionParams(client, common.TestModelName, testUserMessage, false)
		params.Prompt = openai.CompletionNewParamsPromptUnion{OfArrayOfStrings: []string{"first", "second"}}
		_, err = openaiClient.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())

		resp := postAdminConfig(client, `{"max-completion-prompts":1}`)
		Expect(resp.Body.Close()).To(Succeed())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		_, err = openaiClient.Completions.New(ctx, params)
		Expect(err).To(HaveOccurred())
		var openaiError *openai.Error
		Expect(errors.As(err, &openaiError)).To(BeTrue())
		Expect(openaiError.StatusCode).To(Equal(http.StatusBadRequest))
	})

	It("rejects top_logprobs above max-logprobs and keeps serving", func() {
		ctx := context.Background()
		client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName, "--max-logprobs", "5"})
		Expect(err).NotTo(HaveOccurred())

		openaiClient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, false)
		params.Logprobs = param.NewOpt(true)
		params.TopLogprobs = param.NewOpt(int64(5))
		_, err = openaiClient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())

		params.TopLogprobs = param.NewOpt(int64(1000000000000000000))
		_, err = openaiClient.Chat.Completions.New(ctx, params)
		Expect(err).To(HaveOccurred())
		var openaiError *openai.Error
		Expect(errors.As(err, &openaiError)).To(BeTrue())
		Expect(openaiError.StatusCode).To(Equal(http.StatusBadRequest))

		params.TopLogprobs = param.NewOpt(int64(5))
		_, err = openaiClient.Chat.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())
	})

	It("rejects logprobs above max-logprobs on /v1/completions and keeps serving", func() {
		ctx := context.Background()
		client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName, "--max-logprobs", "5"})
		Expect(err).NotTo(HaveOccurred())

		openaiClient, params := getOpenAIClientAndTextParams(client, common.TestModelName, testUserMessage, false)
		params.Logprobs = param.NewOpt(int64(5))
		_, err = openaiClient.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())

		params.Logprobs = param.NewOpt(int64(1000000000000000000))
		_, err = openaiClient.Completions.New(ctx, params)
		Expect(err).To(HaveOccurred())
		var openaiError *openai.Error
		Expect(errors.As(err, &openaiError)).To(BeTrue())
		Expect(openaiError.StatusCode).To(Equal(http.StatusBadRequest))

		params.Logprobs = param.NewOpt(int64(5))
		_, err = openaiClient.Completions.New(ctx, params)
		Expect(err).NotTo(HaveOccurred())
	})

	It("rejects max-logprobs below 0", func() {
		ctx := context.Background()
		client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())

		resp := postAdminConfig(client, `{"max-logprobs":-1}`)
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
	})

	It("rejects max-n-sequences below 1", func() {
		ctx := context.Background()
		client, err := startServerWithArgs(ctx, []string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())

		resp := postAdminConfig(client, `{"max-n-sequences":0}`)
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
	})
}))
