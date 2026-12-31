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
	"slices"
	"strconv"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("Simulator", withEngine(vllmEngine, func() {

	Context("generate API", func() {

		streamUsage := func(client *http.Client, body string) *api.Usage {
			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			reader := bufio.NewReader(resp.Body)
			for {
				line, err := reader.ReadString('\n')
				if err == io.EOF {
					return nil
				}
				Expect(err).NotTo(HaveOccurred())
				data := strings.TrimSpace(strings.TrimPrefix(line, api.SSEDataPrefix))
				if !strings.HasPrefix(line, api.SSEDataPrefix) || data == api.SSEDoneMarker {
					continue
				}
				var chunk api.GenerateStreamResponse
				Expect(json.Unmarshal([]byte(data), &chunk)).To(Succeed())
				if chunk.Usage != nil {
					return chunk.Usage
				}
			}
		}

		tokenIDsJSON := func(ids []uint32) string {
			b, err := json.Marshal(ids)
			Expect(err).NotTo(HaveOccurred())
			return string(b)
		}

		DescribeTable("Should return correct response to /inference/v1/generate",
			func(model string) {
				ctx := context.TODO()
				args := []string{"cmd", "--model", model, "--mode", common.ModeRandom}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				reqBody := fmt.Sprintf(`{
					"model": "%s",
					"token_ids": [1, 2, 3, 4],
					"sampling_params": {"max_tokens": 5}
				}`, model)
				resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					err := resp.Body.Close()
					Expect(err).NotTo(HaveOccurred())
				}()

				Expect(resp.StatusCode).To(Equal(http.StatusOK))

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())

				var generateResp api.GenerateResponse
				Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
				Expect(generateResp.GenRequestID).NotTo(BeEmpty())
				Expect(generateResp.Choices).To(HaveLen(1))
				Expect(generateResp.Choices[0].FinishReason).NotTo(BeNil())
				Expect(generateResp.Choices[0].TokenIDs).NotTo(BeEmpty())
				Expect(int64(len(generateResp.Choices[0].TokenIDs))).To(BeNumerically("<=", 5))
			},
			func(model string) string {
				return "model: " + model
			},
			Entry(nil, common.TestModelName),
			Entry(nil, common.QwenModelName),
		)

		DescribeTable("Should echo token_ids in echo mode",
			func(extraParams string, expectedLen int) {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				reqBody := fmt.Sprintf(`{
					"model": "%s",
					"token_ids": [1, 2, 3, 4, 5],
					%s
				}`, common.TestModelName, extraParams)
				resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					err := resp.Body.Close()
					Expect(err).NotTo(HaveOccurred())
				}()

				Expect(resp.StatusCode).To(Equal(http.StatusOK))

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())

				var generateResp api.GenerateResponse
				Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
				Expect(generateResp.Choices).To(HaveLen(1))
				Expect(*generateResp.Choices[0].FinishReason).To(Equal(common.LengthFinishReason))
				Expect(generateResp.Choices[0].TokenIDs).To(HaveLen(expectedLen))
				echoed := min(expectedLen, 5)
				Expect(generateResp.Choices[0].TokenIDs[:echoed]).To(Equal([]uint32{1, 2, 3, 4, 5}[:echoed]))
			},
			Entry("truncated to max_tokens",
				`"sampling_params": {"max_tokens": 2}`, 2),
			Entry("padded to max_tokens with ignore_eos",
				`"ignore_eos": true, "sampling_params": {"max_tokens": 10}`, 10),
		)

		DescribeTable("Should generate max_tokens when sampling_params ask for it",
			func(samplingParams string) {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				reqBody := fmt.Sprintf(`{
					"model": "%s",
					"token_ids": [1, 2, 3, 4],
					"sampling_params": %s
				}`, common.TestModelName, samplingParams)
				// a random length lands on max_tokens now and then, so a single response proves little
				for range 10 {
					resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
					Expect(err).NotTo(HaveOccurred())
					Expect(resp.StatusCode).To(Equal(http.StatusOK))
					body, err := io.ReadAll(resp.Body)
					Expect(err).NotTo(HaveOccurred())
					Expect(resp.Body.Close()).To(Succeed())

					var generateResp api.GenerateResponse
					Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
					Expect(generateResp.Choices).To(HaveLen(1))
					Expect(generateResp.Choices[0].TokenIDs).To(HaveLen(100))
					Expect(*generateResp.Choices[0].FinishReason).To(Equal(common.LengthFinishReason))
				}
			},
			Entry("ignore_eos", `{"max_tokens": 100, "ignore_eos": true}`),
			Entry("min_tokens", `{"max_tokens": 100, "min_tokens": 100}`),
		)

		DescribeTable("Should return sampling_params.n choices",
			func(stream bool) {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				reqBody := fmt.Sprintf(`{"model": "%s", "token_ids": [1, 2, 3], "stream": %t,
					"sampling_params": {"max_tokens": 3, "n": 3}}`, common.TestModelName, stream)
				resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
				Expect(resp.StatusCode).To(Equal(http.StatusOK))
				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())

				payloads := []string{string(body)}
				if stream {
					payloads = nil
					for line := range strings.SplitSeq(string(body), "\n") {
						if data, ok := strings.CutPrefix(line, "data: "); ok && data != "[DONE]" {
							payloads = append(payloads, data)
						}
					}
				}

				tokens := map[int][]uint32{}
				for _, payload := range payloads {
					var generateResp api.GenerateResponse
					Expect(json.Unmarshal([]byte(payload), &generateResp)).To(Succeed())
					for _, choice := range generateResp.Choices {
						tokens[choice.Index] = append(tokens[choice.Index], choice.TokenIDs...)
					}
				}
				Expect(tokens).To(Equal(map[int][]uint32{0: {1, 2, 3}, 1: {1, 2, 3}, 2: {1, 2, 3}}))
			},
			Entry("non-streamed", false),
			Entry("streamed", true),
		)

		DescribeTable("Should reject sampling_params.n out of range",
			func(n int, expectedErrMsg string) {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				reqBody := fmt.Sprintf(`{"model": "%s", "token_ids": [1, 2, 3], "sampling_params": {"n": %d}}`,
					common.TestModelName, n)
				resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
				Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(string(body)).To(ContainSubstring(expectedErrMsg))
			},
			Entry("zero", 0, "n must be at least 1"),
			Entry("above max-n-sequences", 100000, "n must be at most"),
		)

		DescribeTable("Should return 400 when required fields are missing",
			func(reqBody string, expectedErrMsg string) {
				ctx := context.TODO()
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
				client, err := startServerWithArgs(ctx, args)
				Expect(err).NotTo(HaveOccurred())

				resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					err := resp.Body.Close()
					Expect(err).NotTo(HaveOccurred())
				}()

				Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(string(body)).To(ContainSubstring(expectedErrMsg))
			},
			Entry("missing token_ids",
				fmt.Sprintf(`{"model": "%s", "sampling_params": {"max_tokens": 5}}`, common.TestModelName),
				"Missing input token_ids",
			),
			Entry("missing sampling_params",
				fmt.Sprintf(`{"model": "%s", "token_ids": [1, 2, 3]}`, common.TestModelName),
				"Missing sampling_params field",
			),
		)

		It("Should return ec_transfer_params in MMEncoderOnly mode when features are present", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mm-encoder-only"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 32000, 32000, 32000],
				"features": {
					"mm_hashes": {"image": ["abc123hash", "def456hash"]},
					"mm_placeholders": {"image": [{"offset": 1, "length": 3}]},
					"kwargs_data": {"image": ["<base64-encoded-pixel-tensor-1>"]}
				},
				"sampling_params": {"max_tokens": 1}
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var generateResp api.GenerateResponse
			Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
			Expect(generateResp.GenRequestID).NotTo(BeEmpty())
			Expect(generateResp.Choices).To(HaveLen(1))
			Expect(generateResp.ECTransferParams).To(HaveLen(2))
			Expect(generateResp.ECTransferParams).To(HaveKey("abc123hash"))
			Expect(generateResp.ECTransferParams).To(HaveKey("def456hash"))
			Expect(generateResp.ECTransferParams["abc123hash"].PeerPort).To(BeNumerically(">", 0))
			Expect(generateResp.ECTransferParams["abc123hash"].Metadata).To(Equal(map[string][]int64{"image_grid_thw": {1, 8, 8}}))
		})

		Describe("content_parts", func() {
			const imageA = "http://example.com/a.png"
			const imageB = "http://example.com/b.png"
			chatMessages := fmt.Sprintf(`[{"role":"user","content":[`+
				`{"type":"text","text":"compare these pictures in detail please"},`+
				`{"type":"image_url","image_url":{"url":"%s"}},`+
				`{"type":"image_url","image_url":{"url":"%s"}}]}]`, imageA, imageB)

			post := func(client *http.Client, path, body string) (int, []byte) {
				resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(body))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					Expect(resp.Body.Close()).To(Succeed())
				}()
				respBody, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				return resp.StatusCode, respBody
			}

			renderAndCollapse := func(client *http.Client, messages string) (api.RenderResponse, []uint32) {
				status, body := post(client, "/v1/chat/completions/render",
					fmt.Sprintf(`{"model":"%s","mm_payload":"none","messages":%s}`, common.TestModelName, messages))
				Expect(status).To(Equal(http.StatusOK))
				var rendered api.RenderResponse
				Expect(json.Unmarshal(body, &rendered)).To(Succeed())
				Expect(rendered.Features).NotTo(BeNil())
				var placeholders []api.RenderPlaceholder
				for _, spans := range rendered.Features.MMPlaceholders {
					placeholders = append(placeholders, spans...)
				}
				slices.SortFunc(placeholders, func(a, b api.RenderPlaceholder) int { return a.Offset - b.Offset })
				var collapsed []uint32
				pos := 0
				for _, p := range placeholders {
					expectUniformSpan(rendered.TokenIDs, p)
					collapsed = append(collapsed, rendered.TokenIDs[pos:p.Offset+1]...)
					pos = p.Offset + p.Length
				}
				return rendered, append(collapsed, rendered.TokenIDs[pos:]...)
			}

			contentParts := func(hashes []string) string {
				return fmt.Sprintf(`[{"type":"image_url","url":"%s","uuid":"%s"},{"type":"image_url","url":"%s","uuid":"%s"}]`,
					imageA, hashes[0], imageB, hashes[1])
			}

			prefillBody := func(collapsed []uint32, hashes []string) string {
				return fmt.Sprintf(`{
					"model": "%s",
					"token_ids": %s,
					"content_parts": %s,
					"sampling_params": {"max_tokens": 1},
					"stream": true,
					"stream_options": {"include_usage": true}
				}`, common.TestModelName, tokenIDsJSON(collapsed), contentParts(hashes))
			}

			It("returns ec_transfer_params keyed by content part uuid in MMEncoderOnly mode", func() {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName, "--mm-encoder-only"})
				Expect(err).NotTo(HaveOccurred())

				messages := fmt.Sprintf(`[{"role":"user","content":[`+
					`{"type":"text","text":"describe"},`+
					`{"type":"image_url","image_url":{"url":"%s"}},`+
					`{"type":"video_url","video_url":{"url":"http://example.com/v.mp4"}}]}]`, imageA)
				rendered, collapsed := renderAndCollapse(client, messages)
				imageHash := rendered.Features.MMHashes["image"][0]
				videoHash := rendered.Features.MMHashes["video"][0]

				status, body := post(client, "/inference/v1/generate", fmt.Sprintf(`{
					"model": "%s",
					"token_ids": %s,
					"content_parts": [
						{"type": "image_url", "url": "%s", "uuid": "%s"},
						{"type": "video_url", "url": "http://example.com/v.mp4", "uuid": "%s"}
					],
					"sampling_params": {"max_tokens": 1}
				}`, common.TestModelName, tokenIDsJSON(collapsed), imageA, imageHash, videoHash))
				Expect(status).To(Equal(http.StatusOK))

				var generateResp api.GenerateResponse
				Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
				Expect(generateResp.ECTransferParams).To(HaveLen(2))
				Expect(generateResp.ECTransferParams).To(HaveKey(imageHash))
				Expect(generateResp.ECTransferParams).To(HaveKey(videoHash))
				Expect(generateResp.ECTransferParams[imageHash].Metadata).To(Equal(map[string][]int64{"image_grid_thw": {1, 8, 8}}))
				Expect(generateResp.ECTransferParams[videoHash].Metadata).To(Equal(map[string][]int64{"video_grid_thw": {2, 8, 8}}))
			})

			It("rejects content parts that outnumber the collapsed placeholders", func() {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName})
				Expect(err).NotTo(HaveOccurred())

				_, collapsed := renderAndCollapse(client, chatMessages)
				status, body := post(client, "/inference/v1/generate", fmt.Sprintf(`{
					"model": "%s",
					"token_ids": %s,
					"content_parts": [
						{"type": "image_url", "url": "%s", "uuid": "img-a"},
						{"type": "image_url", "url": "%s", "uuid": "img-b"},
						{"type": "image_url", "url": "%s", "uuid": "img-c"}
					],
					"sampling_params": {"max_tokens": 1}
				}`, common.TestModelName, tokenIDsJSON(collapsed), imageA, imageB, imageB))
				Expect(status).To(Equal(http.StatusInternalServerError))
				Expect(string(body)).To(ContainSubstring("placeholder"))
			})

			It("rejects content_parts together with features", func() {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName})
				Expect(err).NotTo(HaveOccurred())

				status, body := post(client, "/inference/v1/generate", fmt.Sprintf(`{
					"model": "%s",
					"token_ids": [1, 2, 3],
					"content_parts": [{"type": "image_url", "url": "%s", "uuid": "img-a"}],
					"features": {"mm_hashes": {"image": ["img-a"]}},
					"sampling_params": {"max_tokens": 1}
				}`, common.TestModelName, imageA))
				Expect(status).To(Equal(http.StatusBadRequest))
				Expect(string(body)).To(ContainSubstring("content_parts and features are mutually exclusive"))
			})

			It("rejects content_parts with an unsupported type", func() {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName})
				Expect(err).NotTo(HaveOccurred())

				status, body := post(client, "/inference/v1/generate", fmt.Sprintf(`{
					"model": "%s",
					"token_ids": [1, 2, 3],
					"content_parts": [{"type": "input_audio", "url": "http://example.com/a.wav"}],
					"sampling_params": {"max_tokens": 1}
				}`, common.TestModelName))
				Expect(status).To(Equal(http.StatusBadRequest))
				Expect(string(body)).To(ContainSubstring("Unsupported content part type: input_audio"))
			})

			It("expands collapsed placeholders to the rendered prompt length", func() {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName})
				Expect(err).NotTo(HaveOccurred())

				rendered, collapsed := renderAndCollapse(client, chatMessages)
				Expect(len(collapsed)).To(BeNumerically("<", len(rendered.TokenIDs)))

				usage := streamUsage(client, prefillBody(collapsed, rendered.Features.MMHashes["image"]))
				Expect(usage).NotTo(BeNil())
				Expect(usage.PromptTokens).To(Equal(len(rendered.TokenIDs)))
			})

			It("hits the KV cache blocks a chat request over the same messages stored", func() {
				const blockSize = 8
				client, err := startServerWithArgsAndEnv(context.TODO(), "", []string{"cmd", "--model", common.TestModelName,
					"--enable-kvcache", "--block-size", strconv.Itoa(blockSize), "--zmq-endpoint", ""},
					map[string]string{"POD_IP": "localhost"})
				Expect(err).NotTo(HaveOccurred())

				rendered, collapsed := renderAndCollapse(client, chatMessages)

				status, _ := post(client, "/v1/chat/completions",
					fmt.Sprintf(`{"model":"%s","max_tokens":1,"messages":%s}`, common.TestModelName, chatMessages))
				Expect(status).To(Equal(http.StatusOK))

				usage := streamUsage(client, prefillBody(collapsed, rendered.Features.MMHashes["image"]))
				Expect(usage).NotTo(BeNil())
				Expect(usage.PromptTokensDetails).NotTo(BeNil())
				Expect(usage.PromptTokensDetails.CachedTokens).To(Equal((len(rendered.TokenIDs) - 1) / blockSize * blockSize))
			})
		})

		Describe("generated-token blocks", func() {
			getResponseTokens := func(resp *http.Response) []uint32 {
				defer func() {
					Expect(resp.Body.Close()).To(Succeed())
				}()
				Expect(resp.StatusCode).To(Equal(http.StatusOK))
				var genResp api.GenerateResponse
				Expect(json.NewDecoder(resp.Body).Decode(&genResp)).To(Succeed())
				Expect(genResp.Choices).To(HaveLen(1))
				return genResp.Choices[0].TokenIDs
			}

			It("caches blocks filled by output tokens", func() {
				const blockSize = 16
				client, err := startServerWithArgsAndEnv(context.TODO(), "", []string{"cmd", "--model", common.TestModelName,
					"--enable-kvcache", "--block-size", strconv.Itoa(blockSize), "--zmq-endpoint", ""},
					map[string]string{"POD_IP": "localhost"})
				Expect(err).NotTo(HaveOccurred())

				promptIDs := []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
				firstReqBody := fmt.Sprintf(`{
					"model": "%s",
					"token_ids": %s,
					"sampling_params": {"min_tokens": 32, "max_tokens": 32}
				}`, common.TestModelName, tokenIDsJSON(promptIDs))

				resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(firstReqBody))
				Expect(err).NotTo(HaveOccurred())

				generatedTokens := getResponseTokens(resp)
				Expect(generatedTokens).To(HaveLen(32))
				secondIDs := slices.Concat(promptIDs, generatedTokens)

				secondReqBody := fmt.Sprintf(`{
					"model": "%s",
					"token_ids": %s,
					"sampling_params": {"max_tokens": 1},
					"stream": true,
					"stream_options": {"include_usage": true}
				}`, common.TestModelName, tokenIDsJSON(secondIDs))

				usage := streamUsage(client, secondReqBody)
				Expect(usage).NotTo(BeNil())
				Expect(usage.PromptTokensDetails).NotTo(BeNil())
				Expect(usage.PromptTokensDetails.CachedTokens).To(Equal(32))
			})

			It("does not cache the block ending in the last output token", func() {
				const blockSize = 16
				client, err := startServerWithArgsAndEnv(context.TODO(), "", []string{"cmd", "--model", common.TestModelName,
					"--enable-kvcache", "--block-size", strconv.Itoa(blockSize), "--zmq-endpoint", ""},
					map[string]string{"POD_IP": "localhost"})
				Expect(err).NotTo(HaveOccurred())

				promptIDs := []uint32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
				firstReqBody := fmt.Sprintf(`{
					"model": "%s",
					"token_ids": %s,
					"sampling_params": {"min_tokens": 16, "max_tokens": 16}
				}`, common.TestModelName, tokenIDsJSON(promptIDs))

				resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(firstReqBody))
				Expect(err).NotTo(HaveOccurred())

				generatedTokens := getResponseTokens(resp)
				Expect(generatedTokens).To(HaveLen(16))
				secondIDs := slices.Concat(promptIDs, generatedTokens, []uint32{101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116})

				secondReqBody := fmt.Sprintf(`{
					"model": "%s",
					"token_ids": %s,
					"sampling_params": {"max_tokens": 1},
					"stream": true,
					"stream_options": {"include_usage": true}
				}`, common.TestModelName, tokenIDsJSON(secondIDs))

				usage := streamUsage(client, secondReqBody)
				Expect(usage).NotTo(BeNil())
				Expect(usage.PromptTokensDetails).NotTo(BeNil())
				Expect(usage.PromptTokensDetails.CachedTokens).To(Equal(16))
			})
		})

		It("Should not return ec_transfer_params when features are nil", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mm-encoder-only"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 1}
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var generateResp api.GenerateResponse
			Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
			Expect(generateResp.ECTransferParams).To(BeNil())
		})

		It("Should return kv_transfer_params when do_remote_decode is true", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 5},
				"kv_transfer_params": {"do_remote_decode": true}
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var generateResp api.GenerateResponse
			Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
			Expect(generateResp.KVParams).NotTo(BeNil())
			Expect(generateResp.KVParams.DoRemotePrefill).To(BeTrue())
			Expect(generateResp.KVParams.DoRemoteDecode).To(BeFalse())
			Expect(generateResp.KVParams.RemoteHost).NotTo(BeEmpty())
			Expect(generateResp.KVParams.RemotePort).To(BeNumerically(">", 0))
			Expect(generateResp.KVParams.RemoteBlockIds).NotTo(BeEmpty())
			Expect(generateResp.KVParams.RemoteEngineId).NotTo(BeEmpty())
		})

		It("Should not return kv_transfer_params when do_remote_decode is absent", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 5}
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var generateResp api.GenerateResponse
			Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
			Expect(generateResp.KVParams).To(BeNil())
		})

		It("Should return kv_transfer_params when do_remote_decode is true inside sampling_params.extra_args", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 5, "extra_args": {"kv_transfer_params": {"do_remote_decode": true}}}
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var generateResp api.GenerateResponse
			Expect(json.Unmarshal(body, &generateResp)).To(Succeed())
			Expect(generateResp.KVParams).NotTo(BeNil())
			Expect(generateResp.KVParams.DoRemotePrefill).To(BeTrue())
			Expect(generateResp.KVParams.DoRemoteDecode).To(BeFalse())
			Expect(generateResp.KVParams.RemoteHost).NotTo(BeEmpty())
			Expect(generateResp.KVParams.RemotePort).To(BeNumerically(">", 0))
			Expect(generateResp.KVParams.RemoteBlockIds).NotTo(BeEmpty())
			Expect(generateResp.KVParams.RemoteEngineId).NotTo(BeEmpty())
		})

		It("Should stream SSE chunks for /inference/v1/generate with stream=true", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 5},
				"stream": true
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			Expect(resp.Header.Get("Content-Type")).To(Equal("text/event-stream"))

			reader := bufio.NewReader(resp.Body)
			var tokenChunks []api.GenerateStreamResponse
			var finishChunk *api.GenerateStreamResponse
			var usageChunk *api.GenerateStreamResponse
			gotDone := false

			for {
				line, err := reader.ReadString('\n')
				if err == io.EOF {
					break
				}
				Expect(err).NotTo(HaveOccurred())

				if !strings.HasPrefix(line, api.SSEDataPrefix) {
					continue
				}
				data := strings.TrimSpace(strings.TrimPrefix(line, api.SSEDataPrefix))
				if data == api.SSEDoneMarker {
					gotDone = true
					break
				}

				var streamResp api.GenerateStreamResponse
				Expect(json.Unmarshal([]byte(data), &streamResp)).To(Succeed(), "failed to parse SSE chunk: %s", data)
				if len(streamResp.Choices) == 0 {
					Expect(streamResp.Usage).NotTo(BeNil(), "empty choices chunk must carry usage")
					usageChunk = &streamResp
					continue
				}
				choice := streamResp.Choices[0]
				if choice.TokenIDs != nil {
					tokenChunks = append(tokenChunks, streamResp)
				}
				if choice.FinishReason != nil {
					finishChunk = &streamResp
				}
			}

			Expect(tokenChunks).NotTo(BeEmpty(), "should have received at least one streaming chunk with token_ids")
			for _, tc := range tokenChunks {
				Expect(tc.RequestID).NotTo(BeEmpty())
				Expect(tc.Choices[0].TokenIDs).NotTo(BeEmpty())
			}

			Expect(finishChunk).NotTo(BeNil(), "should have received a chunk with finish_reason")
			Expect(finishChunk.RequestID).NotTo(BeEmpty())
			Expect(*finishChunk.Choices[0].FinishReason).NotTo(BeEmpty())
			Expect(finishChunk.Choices[0].TokenIDs).NotTo(BeNil(), "finish_reason must be in the last token chunk, not a separate empty chunk")
			Expect(finishChunk.Usage).To(BeNil(), "finish chunk should not carry usage")

			Expect(usageChunk).To(BeNil(), "should not receive usage chunk without stream_options.include_usage")

			Expect(gotDone).To(BeTrue(), "stream should end with [DONE]")
		})

		It("Should send length finish_reason in last token chunk for generate streaming", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			// max_tokens: 1 forces length finish reason
			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 1},
				"stream": true
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			reader := bufio.NewReader(resp.Body)
			var lastTokenChunk *api.GenerateStreamResponse
			gotDone := false

			for {
				line, err := reader.ReadString('\n')
				if err == io.EOF {
					break
				}
				Expect(err).NotTo(HaveOccurred())

				if !strings.HasPrefix(line, "data: ") {
					continue
				}
				data := strings.TrimSpace(strings.TrimPrefix(line, "data: "))
				if data == api.SSEDoneMarker {
					gotDone = true
					break
				}

				var streamResp api.GenerateStreamResponse
				Expect(json.Unmarshal([]byte(data), &streamResp)).To(Succeed(), "failed to parse SSE chunk: %s", data)
				if len(streamResp.Choices) == 0 {
					continue
				}
				choice := streamResp.Choices[0]
				if choice.TokenIDs != nil {
					lastTokenChunk = &streamResp
				}
				// finish_reason must never appear in a separate empty chunk
				if choice.FinishReason != nil {
					Expect(choice.TokenIDs).NotTo(BeNil(), "finish_reason must be carried by a token chunk, not a separate empty chunk")
				}
			}

			Expect(lastTokenChunk).NotTo(BeNil(), "should have received at least one token chunk")
			Expect(lastTokenChunk.Choices[0].FinishReason).NotTo(BeNil(), "last token chunk should carry finish_reason")
			Expect(*lastTokenChunk.Choices[0].FinishReason).To(Equal(common.LengthFinishReason))
			Expect(gotDone).To(BeTrue(), "stream should end with [DONE]")
		})

		It("Should include usage chunk when stream_options.include_usage is true", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"model": "%s",
				"token_ids": [1, 2, 3, 4],
				"sampling_params": {"max_tokens": 5},
				"stream": true,
				"stream_options": {"include_usage": true}
			}`, common.TestModelName)

			resp, err := client.Post("http://localhost/inference/v1/generate", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			reader := bufio.NewReader(resp.Body)
			var usageChunk *api.GenerateStreamResponse
			gotDone := false

			for {
				line, err := reader.ReadString('\n')
				if err == io.EOF {
					break
				}
				Expect(err).NotTo(HaveOccurred())

				if !strings.HasPrefix(line, api.SSEDataPrefix) {
					continue
				}
				data := strings.TrimSpace(strings.TrimPrefix(line, api.SSEDataPrefix))
				if data == api.SSEDoneMarker {
					gotDone = true
					break
				}

				var streamResp api.GenerateStreamResponse
				Expect(json.Unmarshal([]byte(data), &streamResp)).To(Succeed(), "failed to parse SSE chunk: %s", data)
				if len(streamResp.Choices) == 0 {
					Expect(streamResp.Usage).NotTo(BeNil(), "empty choices chunk must carry usage")
					usageChunk = &streamResp
					continue
				}
			}

			Expect(usageChunk).NotTo(BeNil(), "should have received a usage chunk with choices:[]")
			Expect(usageChunk.Choices).To(BeEmpty(), "usage chunk should have empty choices")
			Expect(usageChunk.Usage).NotTo(BeNil())
			Expect(usageChunk.Usage.PromptTokens).To(BeNumerically(">", 0))
			Expect(usageChunk.Usage.CompletionTokens).To(BeNumerically(">", 0))

			Expect(gotDone).To(BeTrue(), "stream should end with [DONE]")
		})
	})

}))
