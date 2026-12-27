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
	"errors"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = Describe("LoRAs", withEngine(vllmEngine, func() {
	Context("LoRAs config and load", func() {
		It("Should config, load and unload LoRAs correctly", func() {
			ctx := context.TODO()
			client, err := startServerWithArgs(ctx,
				[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
					"--lora-modules", "{\"name\":\"lora3\",\"path\":\"/path/to/lora3\"}",
					"{\"name\":\"lora4\",\"path\":\"/path/to/lora4\"}"})
			Expect(err).NotTo(HaveOccurred())

			// Request to lora3
			openaiclient, params := getOpenAIClientAndChatParams(client, "lora3", testUserMessage, false)
			resp, err := openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).ToNot(HaveOccurred())

			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			msg := resp.Choices[0].Message.Content
			Expect(msg).Should(Equal(testUserMessage))

			// Unknown model, should return 404
			params.Model = "lora1"
			_, err = openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).To(HaveOccurred())
			var openaiError *openai.Error
			ok := errors.As(err, &openaiError)
			Expect(ok).To(BeTrue())
			Expect(openaiError.StatusCode).To(Equal(404))

			// Add lora1
			payload := map[string]string{
				"lora_name": "lora1",          // Name to register the adapter as
				"lora_path": "/path/to/lora1", // Local or remote path
			}

			loraParams, err := json.Marshal(payload)
			Expect(err).ToNot(HaveOccurred())

			options := option.WithHeader("Content-Type", "application/json")
			err = openaiclient.Post(ctx, "/load_lora_adapter", loraParams, nil, options)
			Expect(err).ToNot(HaveOccurred())

			// Should be four models: base model and three LoRAs
			var modelsResp api.ModelsResponse
			err = openaiclient.Get(ctx, "/models", nil, &modelsResp)
			Expect(err).ToNot(HaveOccurred())
			Expect(modelsResp).NotTo(BeNil())
			Expect(modelsResp.Data).To(HaveLen(4))

			// Root must reflect the LoRA's filesystem path, not its name.
			// lora3/lora4 come from --lora-modules; lora1 from /load_lora_adapter.
			expectedRoots := map[string]string{
				"lora1": "/path/to/lora1",
				"lora3": "/path/to/lora3",
				"lora4": "/path/to/lora4",
			}
			for _, model := range modelsResp.Data {
				if strings.HasPrefix(model.ID, "lora") {
					Expect(model.Parent).ToNot(BeNil())
					Expect(*model.Parent).To(Equal(common.TestModelName))
					Expect(model.Root).To(Equal(expectedRoots[model.ID]))
				} else {
					Expect(model.Parent).To(BeNil())
				}
			}

			// Request to lora1, should work now
			resp, err = openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).ToNot(HaveOccurred())

			Expect(resp.Choices).ShouldNot(BeEmpty())
			Expect(string(resp.Object)).To(Equal(api.ChatCompletionObject))

			msg = resp.Choices[0].Message.Content
			Expect(msg).Should(Equal(testUserMessage))

			// Unload lora3
			payload = map[string]string{
				"lora_name": "lora3",          // Name to register the adapter as
				"lora_path": "/path/to/lora3", // Local or remote path
			}

			loraParams, err = json.Marshal(payload)
			Expect(err).ToNot(HaveOccurred())
			options = option.WithHeader("Content-Type", "application/json")
			err = openaiclient.Post(ctx, "/unload_lora_adapter", loraParams, nil, options)
			Expect(err).ToNot(HaveOccurred())

			// We should now get an error now
			params.Model = "lora3"
			_, err = openaiclient.Chat.Completions.New(ctx, params)
			Expect(err).To(HaveOccurred())
			ok = errors.As(err, &openaiError)
			Expect(ok).To(BeTrue())
			Expect(openaiError.StatusCode).To(Equal(404))

			// Should be three models: base model and two LoRAs
			err = openaiclient.Get(ctx, "/models", nil, &modelsResp)
			Expect(err).ToNot(HaveOccurred())
			Expect(modelsResp).NotTo(BeNil())
			Expect(modelsResp.Data).To(HaveLen(3))
		})
	})

	Context("LoRA unloaded while in use", func() {
		var openaiclient openai.Client

		BeforeEach(func() {
			client, err := startServerWithArgs(context.TODO(),
				[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
					"--time-to-first-token", "500ms", "--max-num-seqs", "2", "--max-loras", "1",
					"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}",
					"{\"name\":\"lora2\",\"path\":\"/path/to/lora2\"}",
					"{\"name\":\"lora3\",\"path\":\"/path/to/lora3\"}"})
			Expect(err).NotTo(HaveOccurred())
			openaiclient = openai.NewClient(option.WithBaseURL(baseURL), option.WithHTTPClient(client))
		})

		It("Should free the slot of a LoRA unloaded while its request runs", func() {
			ctx := context.TODO()
			done := make(chan error, 1)
			go func() {
				_, err := openaiclient.Chat.Completions.New(ctx, paramsLora1)
				done <- err
			}()
			time.Sleep(100 * time.Millisecond)
			unloadLora(ctx, openaiclient, "lora1")
			Eventually(done, "2s").Should(Receive(BeNil()))

			reqCtx, cancel := context.WithTimeout(ctx, 3*time.Second)
			defer cancel()
			_, err := openaiclient.Chat.Completions.New(reqCtx, paramsLora2)
			Expect(err).NotTo(HaveOccurred())
		})

		It("Should keep max-loras for a queued request whose LoRA was unloaded", func() {
			ctx := context.TODO()
			var wg sync.WaitGroup
			var finishedLora1, finishedLora2, finishedLora3 time.Time
			send := func(params openai.ChatCompletionNewParams, finished *time.Time) {
				defer GinkgoRecover()
				defer wg.Done()
				_, err := openaiclient.Chat.Completions.New(ctx, params)
				Expect(err).NotTo(HaveOccurred())
				*finished = time.Now()
			}

			// the lora1 request holds the only slot, so the lora2 and lora3 requests wait
			wg.Add(3)
			go send(paramsLora1, &finishedLora1)
			time.Sleep(100 * time.Millisecond)
			go send(paramsLora2, &finishedLora2)
			time.Sleep(100 * time.Millisecond)
			unloadLora(ctx, openaiclient, "lora2")
			go send(paramsLora3, &finishedLora3)
			wg.Wait()

			// the lora3 request can start only after the lora2 request releases the slot
			Expect(finishedLora3.Sub(finishedLora2)).To(BeNumerically(">=", 400*time.Millisecond))
		})
	})

	DescribeTable("load and unload requests vLLM rejects",
		func(path string, reqBody string, expectedStatus int, expectedType string, expectedMessage string) {
			client, err := startServerWithArgs(context.TODO(),
				[]string{"cmd", "--model", common.TestModelName, "--served-model-name", common.TestModelName, "alias",
					"--mode", common.ModeRandom, "--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}"})
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(expectedStatus), string(body))
			var errResp api.ErrorResponse
			Expect(json.Unmarshal(body, &errResp)).To(Succeed())
			Expect(errResp.Error.Type).To(Equal(expectedType))
			Expect(errResp.Error.Message).To(Equal(expectedMessage))
			Expect(errResp.Error.Code).To(Equal(expectedStatus))

			var modelsResp api.ModelsResponse
			getResp, err := client.Get("http://localhost/v1/models")
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(getResp.Body.Close()).To(Succeed())
			}()
			Expect(json.NewDecoder(getResp.Body).Decode(&modelsResp)).To(Succeed())
			Expect(modelsResp.Data).To(HaveLen(3))
			Expect(modelsResp.Data[2].ID).To(Equal("lora1"))
			Expect(modelsResp.Data[2].Root).To(Equal("/path/to/lora1"))
			Expect(modelsResp.Data[2].MaxModelLen).To(BeNil())
		},
		Entry("unload, unknown adapter", "/v1/unload_lora_adapter",
			`{"lora_name":"unknown-lora"}`, http.StatusNotFound, "NotFoundError",
			"The lora adapter 'unknown-lora' cannot be found."),
		Entry("unload, no name", "/v1/unload_lora_adapter",
			`{}`, http.StatusBadRequest, "InvalidUserInput",
			"'lora_name' needs to be provided to unload a LoRA adapter."),
		Entry("load, served model name", "/v1/load_lora_adapter",
			`{"lora_name":"alias","lora_path":"/other/path"}`, http.StatusBadRequest, "InvalidUserInput",
			"The lora adapter 'alias' conflicts with a served base model."),
		Entry("load, no name", "/v1/load_lora_adapter",
			`{"lora_path":"/other/path"}`, http.StatusBadRequest, "InvalidUserInput",
			"Both 'lora_name' and 'lora_path' must be provided."),
		Entry("load, no path", "/v1/load_lora_adapter",
			`{"lora_name":"lora9"}`, http.StatusBadRequest, "InvalidUserInput",
			"Both 'lora_name' and 'lora_path' must be provided."),
		Entry("load, adapter already loaded", "/v1/load_lora_adapter",
			`{"lora_name":"lora1","lora_path":"/other/path"}`, http.StatusBadRequest, "InvalidUserInput",
			"The lora adapter 'lora1' has already been loaded. If you want to load the adapter in place, set 'load_inplace' to True."),
	)

	It("Should reload a loaded adapter in place", func() {
		client, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}"})
		Expect(err).NotTo(HaveOccurred())

		resp, err := client.Post("http://localhost/v1/load_lora_adapter", "application/json",
			strings.NewReader(`{"lora_name":"lora1","lora_path":"/other/path","load_inplace":true}`))
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.Body.Close()).To(Succeed())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		getResp, err := client.Get("http://localhost/v1/models")
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(getResp.Body.Close()).To(Succeed())
		}()
		var modelsResp api.ModelsResponse
		Expect(json.NewDecoder(getResp.Body).Decode(&modelsResp)).To(Succeed())
		Expect(modelsResp.Data).To(HaveLen(2))
		Expect(modelsResp.Data[1].ID).To(Equal("lora1"))
		Expect(modelsResp.Data[1].Root).To(Equal("/other/path"))
		Expect(modelsResp.Data[1].MaxModelLen).To(BeNil())
	})

	It("Should unload an adapter once and load it again", func() {
		client, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}"})
		Expect(err).NotTo(HaveOccurred())

		post := func(path string, reqBody string) int {
			resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Body.Close()).To(Succeed())
			return resp.StatusCode
		}

		Expect(post("/v1/unload_lora_adapter", `{"lora_name":"lora1"}`)).To(Equal(http.StatusOK))
		Expect(post("/v1/unload_lora_adapter", `{"lora_name":"lora1"}`)).To(Equal(http.StatusNotFound))
		Expect(post("/v1/load_lora_adapter",
			`{"lora_name":"lora1","lora_path":"/path/to/lora1"}`)).To(Equal(http.StatusOK))
		Expect(post("/tokenize", `{"prompt":"This is a test","model":"lora1"}`)).To(Equal(http.StatusOK))
	})

	It("Should answer a load and an unload with vLLM's success message", func() {
		client, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom})
		Expect(err).NotTo(HaveOccurred())

		post := func(path string, reqBody string) string {
			resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()
			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(http.StatusOK), string(body))
			return string(body)
		}

		Expect(post("/v1/load_lora_adapter", `{"lora_name":"lora1","lora_path":"/path/to/lora1"}`)).
			To(Equal("Success: LoRA adapter 'lora1' added successfully."))
		Expect(post("/v1/load_lora_adapter", `{"lora_name":"lora1","lora_path":"/other/path","load_inplace":true}`)).
			To(Equal("Success: LoRA adapter 'lora1' added successfully."))
		Expect(post("/v1/unload_lora_adapter", `{"lora_name":"lora1"}`)).
			To(Equal("Success: LoRA adapter 'lora1' removed successfully."))
	})

	DescribeTable("model validation with a LoRA adapter",
		func(path string, reqBody string, expectedStatus int) {
			client, err := startServerWithArgs(context.TODO(),
				[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
					"--lora-modules", "{\"name\":\"lora1\",\"path\":\"/path/to/lora1\"}"})
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(expectedStatus), string(body))
		},
		Entry("tokenize, LoRA adapter", "/tokenize",
			`{"prompt":"This is a test","model":"lora1"}`, http.StatusOK),
		Entry("tokenize, no model", "/tokenize",
			`{"prompt":"This is a test"}`, http.StatusOK),
		Entry("tokenize, unknown model", "/tokenize",
			`{"prompt":"This is a test","model":"unknown-model"}`, http.StatusNotFound),
		Entry("detokenize, LoRA adapter", "/detokenize",
			`{"tokens":[1],"model":"lora1"}`, http.StatusOK),
		Entry("detokenize, no model", "/detokenize",
			`{"tokens":[1]}`, http.StatusOK),
		Entry("detokenize, unknown model", "/detokenize",
			`{"tokens":[1],"model":"unknown-model"}`, http.StatusNotFound),
		Entry("embeddings, LoRA adapter", "/v1/embeddings",
			`{"input":"This is a test","model":"lora1"}`, http.StatusOK),
		Entry("embeddings, no model", "/v1/embeddings",
			`{"input":"This is a test"}`, http.StatusOK),
		Entry("embeddings, unknown model", "/v1/embeddings",
			`{"input":"This is a test","model":"unknown-model"}`, http.StatusNotFound),
	)
}))

func unloadLora(ctx context.Context, openaiclient openai.Client, name string) {
	body, err := json.Marshal(map[string]string{"lora_name": name})
	Expect(err).ToNot(HaveOccurred())
	err = openaiclient.Post(ctx, "/unload_lora_adapter", body, nil,
		option.WithHeader("Content-Type", "application/json"))
	Expect(err).ToNot(HaveOccurred())
}
