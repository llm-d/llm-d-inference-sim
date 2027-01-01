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
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"github.com/valyala/fasthttp/fasthttputil"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine"
	"github.com/llm-d/llm-d-inference-sim/pkg/eventtest"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
	"github.com/llm-d/llm-d-inference-sim/pkg/simulator"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

var _ = Describe("Server", forEachEngine(func() {

	It("Should respond to /health", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		resp, err := client.Get("http://localhost/health")
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
	})

	It("Should respond to /health/ready", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		resp, err := client.Get("http://localhost/health/ready")
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
	})

	It("Should return 503 on /health/ready during startup-duration", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--startup-duration", "10s"}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		resp, err := client.Get("http://localhost/health/ready")
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusServiceUnavailable))
	})

	It("Should return 200 on /health/ready after startup-duration elapses", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--startup-duration", "100ms"}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		Eventually(func() int {
			resp, err := client.Get("http://localhost/health/ready")
			if err != nil {
				return 0
			}
			return resp.StatusCode
		}, 5*time.Second, 50*time.Millisecond).Should(Equal(http.StatusOK))
	})

	Context("tokenize", Ordered, func() {
		It("Should return correct response to /tokenize chat", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				engineFlag(common.FieldContextWindow), "2048"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
    			"messages": [{"role": "user", "content": "This is a test"}],
    			"model": "%s"
			}`, common.QwenModelName)
			resp, err := client.Post("http://localhost/tokenize", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			expectedTokens := 23
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var tokenizeResp api.TokenizeResponse
			err = json.Unmarshal(body, &tokenizeResp)
			Expect(err).NotTo(HaveOccurred())
			Expect(tokenizeResp.Count).To(Equal(expectedTokens))
			Expect(tokenizeResp.Tokens).To(HaveLen(expectedTokens))
			Expect(tokenizeResp.MaxModelLen).To(Equal(2048))
		})

		It("Should return correct response to /tokenize text", func() {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom,
				engineFlag(common.FieldContextWindow), "2048"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"prompt": "This is a test",
				"model": "%s"
			}`, common.QwenModelName)
			resp, err := client.Post("http://localhost/tokenize", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var tokenizeResp api.TokenizeResponse
			err = json.Unmarshal(body, &tokenizeResp)
			Expect(err).NotTo(HaveOccurred())
			Expect(tokenizeResp.Count).To(Equal(4))
			Expect(tokenizeResp.Tokens).To(HaveLen(4))
			Expect(tokenizeResp.MaxModelLen).To(Equal(2048))
		})

		It("Should return the render service's token strings for messages", func() {
			if currentEngine != vllmEngine {
				Skip("sglang's /tokenize has no return_token_strs")
			}
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			reqBody := fmt.Sprintf(`{
				"messages": [{"role": "user", "content": "This is a test"}],
				"model": "%s",
				"return_token_strs": true
			}`, common.QwenModelName)
			resp, err := client.Post("http://localhost/tokenize", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(http.StatusOK), string(body))

			var tokenizeResp api.TokenizeResponse
			Expect(json.Unmarshal(body, &tokenizeResp)).To(Succeed())
			Expect(tokenizeResp.Tokens).To(HaveLen(23))
			Expect(tokenizeResp.TokenStrs).To(HaveLen(23))
			Expect(tokenizeResp.TokenStrs[0]).To(Equal("<|im_start|>"))
			Expect(tokenizeResp.TokenStrs).To(ContainElements("This", "Ġis", "Ġa", "Ġtest"))
		})

		DescribeTable("return_token_strs",
			func(reqBody string, expectStrs bool) {
				client, err := startServer(context.TODO(), common.ModeRandom)
				Expect(err).NotTo(HaveOccurred())

				resp, err := client.Post("http://localhost/tokenize", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					Expect(resp.Body.Close()).To(Succeed())
				}()

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.StatusCode).To(Equal(http.StatusOK), string(body))

				var tokenizeResp struct {
					Count     int      `json:"count"`
					TokenStrs []string `json:"token_strs"`
				}
				Expect(json.Unmarshal(body, &tokenizeResp)).To(Succeed())
				// sglang's /tokenize has no return_token_strs
				if expectStrs && currentEngine == vllmEngine {
					Expect(tokenizeResp.TokenStrs).NotTo(BeNil())
					Expect(tokenizeResp.TokenStrs).To(HaveLen(tokenizeResp.Count))
				} else {
					Expect(tokenizeResp.TokenStrs).To(BeNil())
				}
			},
			Entry("returns token strings for a prompt",
				`{"prompt":"This is a test","return_token_strs":true}`, true),
			Entry("returns token strings for messages",
				`{"messages":[{"role":"user","content":"This is a test"}],"return_token_strs":true}`, true),
			Entry("returns empty token strings for an empty prompt",
				`{"prompt":"","return_token_strs":true}`, true),
			Entry("omits token strings by default",
				`{"prompt":"This is a test"}`, false),
			Entry("omits token strings for an empty prompt by default",
				`{"prompt":""}`, false),
			Entry("omits token strings when not requested",
				`{"prompt":"This is a test","return_token_strs":false}`, false),
		)

		It("Should return the prompt's token strings in order", func() {
			if currentEngine != vllmEngine {
				Skip("sglang's /tokenize has no return_token_strs")
			}
			client, err := startServer(context.TODO(), common.ModeRandom)
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Post("http://localhost/tokenize", "application/json",
				strings.NewReader(`{"prompt":"This is a test","return_token_strs":true}`))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())

			var tokenizeResp struct {
				TokenStrs []string `json:"token_strs"`
			}
			Expect(json.Unmarshal(body, &tokenizeResp)).To(Succeed())
			Expect(tokenizeResp.TokenStrs).To(Equal([]string{"This ", "is ", "a ", "test"}))
		})

		DescribeTable("input validation",
			func(reqBody string, expectedStatus int, expectedBody string) {
				client, err := startServer(context.TODO(), common.ModeRandom)
				Expect(err).NotTo(HaveOccurred())

				resp, err := client.Post("http://localhost/tokenize", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					Expect(resp.Body.Close()).To(Succeed())
				}()

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.StatusCode).To(Equal(expectedStatus), string(body))
				Expect(string(body)).To(ContainSubstring(expectedBody))
			},
			Entry("rejects a request without prompt or messages", `{}`,
				http.StatusBadRequest, "prompt or messages"),
			Entry("rejects a request with both prompt and messages",
				`{"prompt":"This is a test","messages":[{"role":"user","content":"This is a test"}]}`,
				http.StatusBadRequest, "both prompt and messages"),
			Entry("rejects an empty prompt with messages",
				`{"prompt":"","messages":[{"role":"user","content":"This is a test"}]}`,
				http.StatusBadRequest, "both prompt and messages"),
			Entry("tokenizes an empty prompt", `{"prompt":""}`,
				http.StatusOK, `"count":0,"tokens":[]`),
		)

		DescribeTable("model validation",
			func(reqBody string, expectedStatus int, expectedMsg string) {
				client, err := startServer(context.TODO(), common.ModeRandom)
				Expect(err).NotTo(HaveOccurred())

				resp, err := client.Post("http://localhost/tokenize", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					Expect(resp.Body.Close()).To(Succeed())
				}()

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.StatusCode).To(Equal(expectedStatus))
				Expect(string(body)).To(ContainSubstring(expectedMsg))
			},
			Entry("rejects an unknown model", `{"prompt":"This is a test","model":"unknown-model"}`,
				http.StatusNotFound, "The model `unknown-model` does not exist."),
			Entry("accepts a request without a model", `{"prompt":"This is a test"}`,
				http.StatusOK, `"count":`),
		)

		DescribeTable("model validation with a served model name",
			func(reqBody string, expectedStatus int) {
				args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
					"--served-model-name", "alias"}
				client, err := startServerWithArgs(context.TODO(), args)
				Expect(err).NotTo(HaveOccurred())

				resp, err := client.Post("http://localhost/tokenize", "application/json", strings.NewReader(reqBody))
				Expect(err).NotTo(HaveOccurred())
				defer func() {
					Expect(resp.Body.Close()).To(Succeed())
				}()

				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.StatusCode).To(Equal(expectedStatus), string(body))
			},
			Entry("accepts the served model name",
				`{"prompt":"This is a test","model":"alias"}`, http.StatusOK),
			Entry("accepts a request without a model",
				`{"prompt":"This is a test"}`, http.StatusOK),
			Entry("rejects an unknown model",
				`{"prompt":"This is a test","model":"unknown-model"}`, http.StatusNotFound),
		)
	})

	Context("SSL/HTTPS Configuration", func() {
		It("Should start HTTPS server with provided SSL certificates", func(ctx SpecContext) {
			tempDir := GinkgoT().TempDir()
			certFile, keyFile, err := communication.GenerateTempCerts(tempDir)
			Expect(err).NotTo(HaveOccurred())

			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--ssl-certfile", certFile, "--ssl-keyfile", keyFile}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Get("https://localhost/health")
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
		})

		It("Should start HTTPS server with self-signed certificates", func(ctx SpecContext) {
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--self-signed-certs"}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Get("https://localhost/health")
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
		})

		It("Should reload certificates when files are updated on disk", func(ctx SpecContext) {
			tempDir := GinkgoT().TempDir()
			certFile := filepath.Join(tempDir, "tls.crt")
			keyFile := filepath.Join(tempDir, "tls.key")

			certPEM1, keyPEM1, err := communication.CreateSelfSignedTLSCertificatePEM()
			Expect(err).NotTo(HaveOccurred())
			Expect(os.WriteFile(certFile, certPEM1, 0644)).To(Succeed())
			Expect(os.WriteFile(keyFile, keyPEM1, 0600)).To(Succeed())

			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
				"--ssl-certfile", certFile, "--ssl-keyfile", keyFile}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Get("https://localhost/health")
			Expect(err).NotTo(HaveOccurred())
			defer func() { _ = resp.Body.Close() }()
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			Expect(resp.TLS).NotTo(BeNil())
			oldSerial := resp.TLS.PeerCertificates[0].SerialNumber

			certPEM2, keyPEM2, err := communication.CreateSelfSignedTLSCertificatePEM()
			Expect(err).NotTo(HaveOccurred())

			// Write to temp files and rename atomically so the watcher never
			// sees a half-written cert/key pair.
			tmpCert := certFile + ".tmp"
			tmpKey := keyFile + ".tmp"
			Expect(os.WriteFile(tmpCert, certPEM2, 0644)).To(Succeed())
			Expect(os.WriteFile(tmpKey, keyPEM2, 0600)).To(Succeed())
			Expect(os.Rename(tmpKey, keyFile)).To(Succeed())
			Expect(os.Rename(tmpCert, certFile)).To(Succeed())

			// Poll until the reloader picks up the new cert (debounce is 250ms).
			Eventually(func(g Gomega) {
				client.CloseIdleConnections()
				r, err := client.Get("https://localhost/health")
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { _ = r.Body.Close() }()
				g.Expect(r.StatusCode).To(Equal(http.StatusOK))
				g.Expect(r.TLS).NotTo(BeNil())
				g.Expect(r.TLS.PeerCertificates[0].SerialNumber).NotTo(Equal(oldSerial))
			}).WithTimeout(5 * time.Second).WithPolling(250 * time.Millisecond).Should(Succeed())
		})

	})

	Context("request ID headers", func() {
		testRequestIDHeader := func(enableRequestID bool, endpoint, reqBody, inputRequestID string, expectRequestID *string, validateBody func([]byte)) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
			if enableRequestID {
				args = append(args, "--enable-request-id-headers")
			}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			req, err := http.NewRequest("POST", "http://localhost"+endpoint, strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			req.Header.Set(fasthttp.HeaderContentType, "application/json")
			if inputRequestID != "" {
				req.Header.Set(communication.RequestIDHeader, inputRequestID)
			}

			resp, err := client.Do(req)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()

			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			if expectRequestID != nil {
				actualRequestID := resp.Header.Get(communication.RequestIDHeader)
				if *expectRequestID != "" {
					// When a request ID is provided, it should be echoed back
					Expect(actualRequestID).To(Equal(*expectRequestID))
				} else {
					// When no request ID is provided, a UUID should be generated
					Expect(actualRequestID).NotTo(BeEmpty())
					Expect(len(actualRequestID)).To(BeNumerically(">", 30))
				}
			} else {
				// When request ID headers are disabled, the header should be empty
				Expect(resp.Header.Get(communication.RequestIDHeader)).To(BeEmpty())
			}

			if validateBody != nil {
				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				validateBody(body)
			}
		}

		DescribeTable("request ID behavior",
			testRequestIDHeader,
			Entry("includes X-Request-Id when enabled",
				true,
				"/v1/chat/completions",
				`{"messages": [{"role": "user", "content": "Hello"}], "model": "`+common.TestModelName+`", "max_tokens": 20}`,
				"test-request-id-123",
				ptr("test-request-id-123"),
				nil,
			),
			Entry("excludes X-Request-Id when disabled",
				false,
				"/v1/chat/completions",
				`{"messages": [{"role": "user", "content": "Hello"}], "model": "`+common.TestModelName+`", "max_tokens": 20}`,
				"test-request-id-456",
				nil,
				nil,
			),
			Entry("includes X-Request-Id in streaming response",
				true,
				"/v1/chat/completions",
				`{"messages": [{"role": "user", "content": "Hello"}], "model": "`+common.TestModelName+`", "max_tokens": 20, "stream": true}`,
				"test-streaming-789",
				ptr("test-streaming-789"),
				nil,
			),
			Entry("works with text completions endpoint",
				true,
				"/v1/completions",
				`{"prompt": "Hello world", "model": "`+common.TestModelName+`", "max_tokens": 5}`,
				"text-request-111",
				ptr("text-request-111"),
				nil,
			),
			Entry("generates UUID when no request ID provided",
				true,
				"/v1/chat/completions",
				`{"messages": [{"role": "user", "content": "Hello"}], "model": "`+common.TestModelName+`", "max_tokens": 20}`,
				"",
				ptr(""),
				nil,
			),
			Entry("uses request ID in response body ID field",
				true,
				"/v1/chat/completions",
				`{"messages": [{"role": "user", "content": "Hello"}], "model": "`+common.TestModelName+`", "max_tokens": 20}`,
				"body-test-999",
				ptr("body-test-999"),
				func(body []byte) {
					var resp map[string]any
					Expect(json.Unmarshal(body, &resp)).To(Succeed())
					Expect(resp["id"]).To(Equal("chatcmpl-body-test-999"))
				},
			),
			Entry("uses request ID in text completions response body ID field",
				true,
				"/v1/completions",
				`{"prompt": "Hello world", "model": "`+common.TestModelName+`", "max_tokens": 5}`,
				"body-test-998",
				ptr("body-test-998"),
				func(body []byte) {
					var resp map[string]any
					Expect(json.Unmarshal(body, &resp)).To(Succeed())
					Expect(resp["id"]).To(Equal("cmpl-body-test-998"))
				},
			),
			Entry("uses request ID in response body ID field without the response header on vLLM only",
				false,
				"/v1/chat/completions",
				`{"messages": [{"role": "user", "content": "Hello"}], "model": "`+common.TestModelName+`", "max_tokens": 20}`,
				"body-test-997",
				nil,
				func(body []byte) {
					var resp map[string]any
					Expect(json.Unmarshal(body, &resp)).To(Succeed())
					if currentEngine == vllmEngine {
						Expect(resp["id"]).To(Equal("chatcmpl-body-test-997"))
					} else {
						Expect(resp["id"]).NotTo(Equal("chatcmpl-body-test-997"))
					}
				},
			),
			Entry("generates the responses API ID when the header is disabled",
				false,
				"/v1/responses",
				`{"input": "Hello", "model": "`+common.TestModelName+`"}`,
				"body-test-996",
				nil,
				func(body []byte) {
					var resp map[string]any
					Expect(json.Unmarshal(body, &resp)).To(Succeed())
					Expect(resp["id"]).To(HavePrefix("resp_"))
					Expect(resp["id"]).NotTo(Equal("resp_body-test-996"))
				},
			),
		)

		send := func(client *http.Client, method, path, body string, headers map[string]string) *http.Response {
			req, err := http.NewRequest(method, "http://localhost"+path, strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			req.Header.Set(fasthttp.HeaderContentType, "application/json")
			for name, value := range headers {
				req.Header.Set(name, value)
			}
			resp, err := client.Do(req)
			Expect(err).NotTo(HaveOccurred())
			return resp
		}
		completion := `{"prompt": "Hello world", "model": "` + common.TestModelName + `", "max_tokens": 5}`

		DescribeTable("is on every response when enabled and on none when disabled",
			func(method, path, body string, headers map[string]string, status int, extraArgs ...string) {
				for _, enabled := range []bool{true, false} {
					args := append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
						fmt.Sprintf("--enable-request-id-headers=%t", enabled)}, extraArgs...)
					client, err := startServerWithArgs(context.TODO(), args)
					Expect(err).NotTo(HaveOccurred())

					for _, clientID := range []string{"client-id", ""} {
						sent := maps.Clone(headers)
						if clientID != "" {
							sent = map[string]string{communication.RequestIDHeader: clientID}
							maps.Copy(sent, headers)
						}
						resp := send(client, method, path, body, sent)
						Expect(resp.Body.Close()).To(Succeed())
						Expect(resp.StatusCode).To(Equal(status))

						ids := resp.Header.Values(communication.RequestIDHeader)
						switch {
						case !enabled:
							Expect(ids).To(BeEmpty())
						case clientID != "":
							Expect(ids).To(Equal([]string{clientID}))
						default:
							Expect(ids).To(HaveLen(1))
							Expect(uuid.Validate(ids[0])).To(Succeed())
						}
					}
				}
			},
			Entry("completion", "POST", "/v1/completions", completion, nil, http.StatusOK),
			Entry("health", "GET", "/health", "", nil, http.StatusOK),
			Entry("models", "GET", "/v1/models", "", nil, http.StatusOK),
			Entry("metrics", "GET", "/metrics", "", nil, http.StatusOK, "--engine", vllmEngine),
			Entry("tokenize", "POST", "/tokenize", `{"prompt": "Hello"}`, nil, http.StatusOK),
			Entry("unknown model", "POST", "/v1/completions", `{"prompt": "Hello", "model": "no-such-model"}`, nil,
				http.StatusNotFound),
			Entry("unknown model on a stream", "POST", "/v1/completions",
				`{"prompt": "Hello", "model": "no-such-model", "stream": true}`, nil, http.StatusNotFound),
			Entry("stream cut off midway", "POST", "/v1/completions",
				`{"prompt": "Hello world", "model": "`+common.TestModelName+`", "stream": true}`, nil, http.StatusOK,
				"--stream-failure-injection-rate", "100", "--stream-failure-types", common.StreamFailureTypeDisconnect,
				"--stream-failure-after-tokens", "1"),
			Entry("malformed JSON", "POST", "/v1/completions", `{`, nil, http.StatusBadRequest),
			Entry("injected failure", "POST", "/v1/completions", completion, nil, http.StatusTooManyRequests,
				"--failure-injection-rate", "100", "--failure-types", "rate_limit"),
			Entry("requested error", "POST", "/v1/completions", completion,
				map[string]string{communication.XReturnErrorHeader: "503"}, http.StatusServiceUnavailable),
			Entry("unknown path", "GET", "/no-such-path", "", nil, http.StatusNotFound),
			Entry("wrong method", "GET", "/v1/completions", "", nil, http.StatusMethodNotAllowed),
		)

		DescribeTable("is on the response to a request over the body limit",
			func(enabled bool) {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName,
					"--max-request-body-size-mb", "1", fmt.Sprintf("--enable-request-id-headers=%t", enabled)})
				Expect(err).NotTo(HaveOccurred())

				for _, clientID := range []string{"client-id", ""} {
					conn, err := client.Transport.(*http.Transport).DialContext(context.TODO(), "", "")
					Expect(err).NotTo(HaveOccurred())
					// the body is never sent: the server answers on its declared length
					_, err = fmt.Fprintf(conn, "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n%s: %s\r\nContent-Length: %d\r\n\r\n",
						communication.RequestIDHeader, clientID, 2*1024*1024)
					Expect(err).NotTo(HaveOccurred())
					resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
					Expect(err).NotTo(HaveOccurred())
					Expect(resp.Body.Close()).To(Succeed())
					Expect(resp.StatusCode).To(Equal(http.StatusRequestEntityTooLarge))
					Expect(conn.Close()).To(Succeed())

					ids := resp.Header.Values(communication.RequestIDHeader)
					switch {
					case !enabled:
						Expect(ids).To(BeEmpty())
					case clientID != "":
						Expect(ids).To(Equal([]string{clientID}))
					default:
						Expect(ids).To(HaveLen(1))
						Expect(uuid.Validate(ids[0])).To(Succeed())
					}
				}
			},
			Entry("when enabled", true),
			Entry("not when disabled", false),
		)

		DescribeTable("is generated on the error for headers the server cannot read",
			func(request string, status int) {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName,
					"--enable-request-id-headers"})
				Expect(err).NotTo(HaveOccurred())

				conn, err := client.Transport.(*http.Transport).DialContext(context.TODO(), "", "")
				Expect(err).NotTo(HaveOccurred())
				_, err = io.WriteString(conn, request)
				Expect(err).NotTo(HaveOccurred())
				resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Body.Close()).To(Succeed())
				Expect(conn.Close()).To(Succeed())
				Expect(resp.StatusCode).To(Equal(status))

				ids := resp.Header.Values(communication.RequestIDHeader)
				Expect(ids).To(HaveLen(1))
				Expect(uuid.Validate(ids[0])).To(Succeed())
			},
			Entry("too large", "GET /health?"+strings.Repeat("a", 1<<20)+" HTTP/1.1\r\nHost: localhost\r\n\r\n",
				http.StatusRequestHeaderFieldsTooLarge),
			Entry("malformed", "not a request\r\n\r\n", http.StatusBadRequest),
		)

		It("is on an error from the shared data-parallel port", func() {
			client, _, err := startSinglePortDataParallelServer(context.TODO(), []string{"cmd", "--engine", currentEngine,
				"--model", common.TestModelName, "--data-parallel-size", "3", "--data-parallel-single-port",
				"--enable-request-id-headers"})
			Expect(err).NotTo(HaveOccurred())

			resp := send(client, "POST", "/v1/completions", completion, map[string]string{
				communication.DataParallelRankHeader: "9",
				communication.RequestIDHeader:        "client-id",
			})
			Expect(resp.Body.Close()).To(Succeed())
			Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
			Expect(resp.Header.Values(communication.RequestIDHeader)).To(Equal([]string{"client-id"}))
		})

		It("sends an error the request's own ID and leaves the IDs of a seeded run unchanged", func() {
			start := func() *http.Client {
				client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName,
					"--mode", common.ModeEcho, "--seed", "100", "--enable-request-id-headers"})
				Expect(err).NotTo(HaveOccurred())
				return client
			}
			requestID := func(client *http.Client, method, path string, headers map[string]string, status int) string {
				resp := send(client, method, path, completion, headers)
				body, err := io.ReadAll(resp.Body)
				Expect(err).NotTo(HaveOccurred())
				Expect(resp.Body.Close()).To(Succeed())
				Expect(resp.StatusCode).To(Equal(status))
				id := resp.Header.Get(communication.RequestIDHeader)
				if method == "POST" && status == http.StatusOK {
					Expect(string(body)).To(ContainSubstring(`"id":"cmpl-` + id + `"`))
				}
				return id
			}

			client := start()
			first := requestID(client, "POST", "/v1/completions", nil, http.StatusOK)
			second := requestID(client, "POST", "/v1/completions", nil, http.StatusOK)

			client = start()
			ids := []string{"", first, second,
				requestID(client, "GET", "/health", nil, http.StatusOK),
				requestID(client, "GET", "/health", nil, http.StatusOK),
				requestID(client, "GET", "/no-such-path", nil, http.StatusNotFound),
			}
			Expect(slices.Compact(slices.Sorted(slices.Values(ids)))).To(HaveLen(len(ids)), "IDs repeat: %v", ids)
			Expect(requestID(client, "POST", "/v1/completions",
				map[string]string{communication.XReturnErrorHeader: "503"}, http.StatusServiceUnavailable)).To(Equal(first))
			Expect(requestID(client, "POST", "/v1/completions", nil, http.StatusOK)).To(Equal(second))
		})
	})

}))

func expectUniformSpan(tokenIDs []uint32, p api.RenderPlaceholder) {
	Expect(p.Offset).To(BeNumerically(">=", 0))
	Expect(p.Length).To(BeNumerically(">", 1))
	Expect(p.Offset + p.Length).To(BeNumerically("<=", len(tokenIDs)))
	for _, id := range tokenIDs[p.Offset : p.Offset+p.Length] {
		Expect(id).To(Equal(tokenIDs[p.Offset]), "placeholder %+v is not a uniform run of one token", p)
	}
}

func expectMMPayloadOmitted(body []byte) {
	var resp api.RenderResponse
	Expect(json.Unmarshal(body, &resp)).To(Succeed())
	Expect(resp.TokenIDs).NotTo(BeEmpty())
	Expect(resp.Features).NotTo(BeNil())
	Expect(resp.Features.MMHashes).To(HaveKey("image"))
	Expect(resp.Features.MMHashes["image"]).To(HaveLen(2))
	Expect(resp.Features.MMPlaceholders).To(HaveKey("image"))
	Expect(resp.Features.MMPlaceholders["image"]).To(HaveLen(2))
	for _, p := range resp.Features.MMPlaceholders["image"] {
		expectUniformSpan(resp.TokenIDs, p)
	}

	var raw struct {
		Features map[string]json.RawMessage `json:"features"`
	}
	Expect(json.Unmarshal(body, &raw)).To(Succeed())
	Expect(raw.Features).To(HaveKeyWithValue("kwargs_data", json.RawMessage("null")))
	Expect(raw.Features).To(HaveKeyWithValue("mm_metadata", json.RawMessage("null")))
}

// The render and derender endpoints are vLLM's: sglang serves none of them, so these specs name no other engine.
var _ = Describe("Server render endpoints", withEngine(vllmEngine, func() {
	post := func(client *http.Client, endpoint, reqBody string) (int, []byte) {
		resp, err := client.Post("http://localhost"+endpoint, "application/json", strings.NewReader(reqBody))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		return resp.StatusCode, body
	}

	DescribeTable("render endpoints",
		func(model, endpoint, reqBody string, assert func(body []byte)) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", model, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Post("http://localhost"+endpoint, "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				err := resp.Body.Close()
				Expect(err).NotTo(HaveOccurred())
			}()
			Expect(resp.StatusCode).To(Equal(http.StatusOK))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			assert(body)
		},
		Entry("simulate /v1/completions/render with a string prompt",
			common.TestModelName, "/v1/completions/render",
			fmt.Sprintf(`{"model":"%s","prompt":"hello world"}`, common.TestModelName),
			func(body []byte) {
				var arr []api.RenderResponse
				Expect(json.Unmarshal(body, &arr)).To(Succeed())
				Expect(arr).To(HaveLen(1))
				Expect(arr[0].TokenIDs).NotTo(BeEmpty())
				Expect(arr[0].Features).To(BeNil())
			}),
		Entry("simulate /v1/completions/render with an array prompt",
			common.TestModelName, "/v1/completions/render",
			fmt.Sprintf(`{"model":"%s","prompt":["hello","world"]}`, common.TestModelName),
			func(body []byte) {
				var arr []api.RenderResponse
				Expect(json.Unmarshal(body, &arr)).To(Succeed())
				Expect(arr).To(HaveLen(2))
				Expect(arr[0].TokenIDs).NotTo(BeEmpty())
				Expect(arr[0].Features).To(BeNil())
				Expect(arr[1].TokenIDs).NotTo(BeEmpty())
				Expect(arr[1].Features).To(BeNil())
			}),
		Entry("simulate /v1/completions/render with a token-id prompt copies tokens through",
			common.TestModelName, "/v1/completions/render",
			fmt.Sprintf(`{"model":"%s","prompt":[10,20,30]}`, common.TestModelName),
			func(body []byte) {
				var arr []api.RenderResponse
				Expect(json.Unmarshal(body, &arr)).To(Succeed())
				Expect(arr).To(HaveLen(1))
				Expect(arr[0].TokenIDs).To(Equal([]uint32{10, 20, 30}))
				Expect(arr[0].Features).To(BeNil())
			}),
		Entry("simulate /v1/completions/render with a token-id-array prompt copies tokens through",
			common.TestModelName, "/v1/completions/render",
			fmt.Sprintf(`{"model":"%s","prompt":[[1,2],[3,4,5]]}`, common.TestModelName),
			func(body []byte) {
				var arr []api.RenderResponse
				Expect(json.Unmarshal(body, &arr)).To(Succeed())
				Expect(arr).To(HaveLen(2))
				Expect(arr[0].TokenIDs).To(Equal([]uint32{1, 2}))
				Expect(arr[0].Features).To(BeNil())
				Expect(arr[1].TokenIDs).To(Equal([]uint32{3, 4, 5}))
				Expect(arr[1].Features).To(BeNil())
			}),
		Entry("simulate /v1/chat/completions/render with text-only messages",
			common.TestModelName, "/v1/chat/completions/render",
			fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"This is a test"}]}`, common.TestModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).To(BeNil())
			}),
		Entry("simulate /v1/chat/completions/render with image_url synthesizes mm features",
			common.TestModelName, "/v1/chat/completions/render",
			fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":[`+
				`{"type":"text","text":"describe this"},`+
				`{"type":"image_url","image_url":{"url":"http://example.com/a.png"}},`+
				`{"type":"image_url","image_url":{"url":"http://example.com/b.png"}}`+
				`]}]}`, common.TestModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).NotTo(BeNil())
				Expect(resp.Features.MMHashes).To(HaveKey("image"))
				Expect(resp.Features.MMHashes["image"]).To(HaveLen(2))
				Expect(resp.Features.MMPlaceholders).To(HaveKey("image"))
				Expect(resp.Features.MMPlaceholders["image"]).To(HaveLen(2))
				Expect(resp.Features.KwargsData).To(HaveKey("image"))
				Expect(resp.Features.KwargsData["image"]).To(HaveLen(2))
			}),
		Entry("simulate /v1/chat/completions/render with mm_payload none returns null kwargs_data and mm_metadata",
			common.TestModelName, "/v1/chat/completions/render",
			fmt.Sprintf(`{"model":"%s","mm_payload":"none","messages":[{"role":"user","content":[`+
				`{"type":"text","text":"describe this"},`+
				`{"type":"image_url","image_url":{"url":"http://example.com/a.png"}},`+
				`{"type":"image_url","image_url":{"url":"http://example.com/b.png"}}`+
				`]}]}`, common.TestModelName),
			expectMMPayloadOmitted),
		Entry("simulate /v1/chat/completions/render with return_mm_kwargs false returns null kwargs_data and mm_metadata",
			common.TestModelName, "/v1/chat/completions/render",
			fmt.Sprintf(`{"model":"%s","return_mm_kwargs":false,"messages":[{"role":"user","content":[`+
				`{"type":"text","text":"describe this"},`+
				`{"type":"image_url","image_url":{"url":"http://example.com/a.png"}},`+
				`{"type":"image_url","image_url":{"url":"http://example.com/b.png"}}`+
				`]}]}`, common.TestModelName),
			expectMMPayloadOmitted),
		Entry("simulate /v1/chat/completions/render with mm_payload tensors ignores return_mm_kwargs",
			common.TestModelName, "/v1/chat/completions/render",
			fmt.Sprintf(`{"model":"%s","mm_payload":"tensors","return_mm_kwargs":false,"messages":[{"role":"user","content":[`+
				`{"type":"text","text":"describe this"},`+
				`{"type":"image_url","image_url":{"url":"http://example.com/a.png"}}`+
				`]}]}`, common.TestModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.Features).NotTo(BeNil())
				Expect(resp.Features.KwargsData).To(HaveKey("image"))
				Expect(resp.Features.KwargsData["image"]).To(HaveLen(1))
			}),
		Entry("simulate /v1/responses/render with a string input",
			common.TestModelName, "/v1/responses/render",
			fmt.Sprintf(`{"model":"%s","input":"This is a test"}`, common.TestModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).To(BeNil())
			}),
		Entry("simulate /v1/responses/render with message input and instructions",
			common.TestModelName, "/v1/responses/render",
			fmt.Sprintf(`{"model":"%s","instructions":"Reply in French","input":[`+
				`{"type":"message","role":"user","content":[{"type":"input_text","text":"This is a test"}]},`+
				`{"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{\"city\":\"Paris\"}"},`+
				`{"type":"function_call_output","call_id":"call_1","output":"sunny, 22C"}`+
				`]}`, common.TestModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).To(BeNil())
			}),
		Entry("simulate /v1/responses/render with input_image synthesizes mm features",
			common.TestModelName, "/v1/responses/render",
			fmt.Sprintf(`{"model":"%s","input":[{"type":"message","role":"user","content":[`+
				`{"type":"input_text","text":"describe this"},`+
				`{"type":"input_image","image_url":"http://example.com/a.png"},`+
				`{"type":"input_image","image_url":"http://example.com/b.png"}`+
				`]}]}`, common.TestModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).NotTo(BeNil())
				Expect(resp.Features.MMHashes).To(HaveKey("image"))
				Expect(resp.Features.MMHashes["image"]).To(HaveLen(2))
				Expect(resp.Features.MMPlaceholders).To(HaveKey("image"))
				Expect(resp.Features.MMPlaceholders["image"]).To(HaveLen(2))
				Expect(resp.Features.KwargsData).To(HaveKey("image"))
				Expect(resp.Features.KwargsData["image"]).To(HaveLen(2))
			}),
		Entry("simulate /v1/responses/render with mm_payload none returns null kwargs_data and mm_metadata",
			common.TestModelName, "/v1/responses/render",
			fmt.Sprintf(`{"model":"%s","mm_payload":"none","input":[{"type":"message","role":"user","content":[`+
				`{"type":"input_text","text":"describe this"},`+
				`{"type":"input_image","image_url":"http://example.com/a.png"},`+
				`{"type":"input_image","image_url":"http://example.com/b.png"}`+
				`]}]}`, common.TestModelName),
			expectMMPayloadOmitted),
		Entry("proxy /v1/completions/render to the upstream renderer (HF model)",
			common.QwenModelName, "/v1/completions/render",
			fmt.Sprintf(`{"model":"%s","prompt":"This is a test"}`, common.QwenModelName),
			func(body []byte) {
				var arr []api.RenderResponse
				Expect(json.Unmarshal(body, &arr)).To(Succeed())
				Expect(arr).NotTo(BeEmpty())
				Expect(arr[0].TokenIDs).NotTo(BeEmpty())
				Expect(arr[0].Features).To(BeNil())
			}),
		Entry("proxy /v1/chat/completions/render to the upstream renderer (HF model)",
			common.QwenModelName, "/v1/chat/completions/render",
			fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"This is a test"}]}`, common.QwenModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).To(BeNil())
			}),
		Entry("proxy /v1/chat/completions/render with image_url returns mm features (HF model)",
			common.QwenModelName, "/v1/chat/completions/render",
			// Two minimal 1x1 RGB PNGs inlined as data URLs — keeps the test
			// hermetic (no outbound fetch) and small enough to embed.
			// Pixel values: [0,255,0,0] (red) and [0,0,0,255] (blue).
			fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":[`+
				`{"type":"text","text":"describe this"},`+
				`{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"}},`+
				`{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"}}`+
				`]}]}`, common.QwenModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).NotTo(BeNil())
				Expect(resp.Features.MMHashes).To(HaveKey("image"))
				Expect(resp.Features.MMHashes["image"]).To(HaveLen(2))
				Expect(resp.Features.MMPlaceholders).To(HaveKey("image"))
				Expect(resp.Features.MMPlaceholders["image"]).To(HaveLen(2))
				Expect(resp.Features.KwargsData).To(HaveKey("image"))
				Expect(resp.Features.KwargsData["image"]).To(HaveLen(2))
			}),
		Entry("proxy /v1/responses/render to the upstream renderer (HF model)",
			common.QwenModelName, "/v1/responses/render",
			fmt.Sprintf(`{"model":"%s","input":"This is a test"}`, common.QwenModelName),
			func(body []byte) {
				var resp api.RenderResponse
				Expect(json.Unmarshal(body, &resp)).To(Succeed())
				Expect(resp.TokenIDs).NotTo(BeEmpty())
				Expect(resp.Features).To(BeNil())
			}),
	)

	DescribeTable("responses render request validation",
		func(reqBody string, expectedStatus int, expectedMsg string) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom}
			client, err := startServerWithArgs(ctx, args)
			Expect(err).NotTo(HaveOccurred())

			resp, err := client.Post("http://localhost/v1/responses/render", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()
			Expect(resp.StatusCode).To(Equal(expectedStatus))

			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			Expect(string(body)).To(ContainSubstring(expectedMsg))
		},
		Entry("rejects an empty input",
			fmt.Sprintf(`{"model":"%s","input":[]}`, common.TestModelName),
			http.StatusBadRequest, "input must not be empty"),
		Entry("rejects an empty string input",
			fmt.Sprintf(`{"model":"%s","input":""}`, common.TestModelName),
			http.StatusBadRequest, "input must not be empty"),
		Entry("rejects previous_response_id",
			fmt.Sprintf(`{"model":"%s","input":"hi","previous_response_id":"resp_1"}`, common.TestModelName),
			http.StatusBadRequest, "previous_response_id"),
		Entry("rejects a non-string mm_payload",
			fmt.Sprintf(`{"model":"%s","input":"hi","mm_payload":1}`, common.TestModelName),
			http.StatusBadRequest, "mm_payload must be 'tensors' or 'none'"),
		Entry("rejects a null mm_payload",
			fmt.Sprintf(`{"model":"%s","input":"hi","mm_payload":null,"return_mm_kwargs":false}`, common.TestModelName),
			http.StatusBadRequest, "mm_payload must be 'tensors' or 'none'"),
		Entry("rejects an unknown mm_payload",
			fmt.Sprintf(`{"model":"%s","input":"hi","mm_payload":"all"}`, common.TestModelName),
			http.StatusBadRequest, "mm_payload must be 'tensors' or 'none'"),
		Entry("rejects a non-boolean return_mm_kwargs",
			fmt.Sprintf(`{"model":"%s","input":"hi","return_mm_kwargs":"banana"}`, common.TestModelName),
			http.StatusBadRequest, "return_mm_kwargs must be a boolean"),
	)

	It("/v1/responses/render and /v1/messages/render are disabled by --enable-legacy-render", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom,
			"--enable-legacy-render"}
		client, err := startServerWithArgs(ctx, args)
		Expect(err).NotTo(HaveOccurred())

		messagesBody := fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"hi"}]}`,
			common.TestModelName)
		for path, body := range map[string]string{
			"/v1/responses/render":        fmt.Sprintf(`{"model":"%s","input":"hi"}`, common.TestModelName),
			"/v1/messages/render":         messagesBody,
			"/v1/chat/completions/render": messagesBody,
			"/v1/messages/count_tokens":   messagesBody,
		} {
			resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(body))
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Body.Close()).To(Succeed())
			// only the responses and messages render routes are disabled
			expected := http.StatusOK
			if path == "/v1/responses/render" || path == "/v1/messages/render" {
				expected = http.StatusNotFound
			}
			Expect(resp.StatusCode).To(Equal(expected), "path %s", path)
		}
	})

	Describe("derender endpoints", func() {
		startSim := func(model string) *http.Client {
			client, err := startServerWithArgs(context.TODO(),
				[]string{"cmd", "--model", model, "--mode", common.ModeRandom})
			Expect(err).NotTo(HaveOccurred())
			return client
		}

		idsAsJSON := func(ids []uint32) string {
			data, err := json.Marshal(ids)
			Expect(err).NotTo(HaveOccurred())
			return string(data)
		}

		chatDerenderRoundTrip := func(model string) {
			client := startSim(model)
			status, body := post(client, "/v1/chat/completions/render",
				fmt.Sprintf(`{"model":"%s","messages":[{"role":"user","content":"This is a test"}]}`, model))
			Expect(status).To(Equal(http.StatusOK))
			var renderResp api.RenderResponse
			Expect(json.Unmarshal(body, &renderResp)).To(Succeed())
			Expect(renderResp.TokenIDs).NotTo(BeEmpty())

			status, body = post(client, "/v1/chat/completions/derender",
				fmt.Sprintf(`{"model":"%s","prompt_tokens":5,"generate_response":{"request_id":"req-42",`+
					`"choices":[{"index":0,"finish_reason":"stop","token_ids":%s}]}}`,
					model, idsAsJSON(renderResp.TokenIDs)))
			Expect(status).To(Equal(http.StatusOK))

			var resp api.ChatCompletionsResponse
			Expect(json.Unmarshal(body, &resp)).To(Succeed())
			Expect(resp.ID).To(Equal("req-42"))
			Expect(resp.Model).To(Equal(model))
			Expect(resp.Object).To(Equal(api.ChatCompletionObject))
			Expect(resp.Choices).To(HaveLen(1))
			Expect(resp.Choices[0].Message.Role).To(Equal(api.RoleAssistant))
			Expect(resp.Choices[0].Message.Content.Raw).To(ContainSubstring("This is a test"))
			Expect(*resp.Choices[0].FinishReason).To(Equal("stop"))
			Expect(resp.Usage.PromptTokens).To(Equal(5))
			Expect(resp.Usage.CompletionTokens).To(Equal(len(renderResp.TokenIDs)))
			Expect(resp.Usage.TotalTokens).To(Equal(5 + len(renderResp.TokenIDs)))
		}

		textDerenderRoundTrip := func(model string) {
			client := startSim(model)
			status, body := post(client, "/v1/completions/render",
				fmt.Sprintf(`{"model":"%s","prompt":["hello world","good day"]}`, model))
			Expect(status).To(Equal(http.StatusOK))
			var renderResps []api.RenderResponse
			Expect(json.Unmarshal(body, &renderResps)).To(Succeed())
			Expect(renderResps).To(HaveLen(2))

			status, body = post(client, "/v1/completions/derender",
				fmt.Sprintf(`{"model":"%s","prompt_tokens":[3,4],"generate_responses":[`+
					`{"request_id":"req-1","choices":[{"index":0,"finish_reason":"stop","token_ids":%s}]},`+
					`{"request_id":"req-2","choices":[{"index":0,"finish_reason":"length","token_ids":%s}]}]}`,
					model, idsAsJSON(renderResps[0].TokenIDs), idsAsJSON(renderResps[1].TokenIDs)))
			Expect(status).To(Equal(http.StatusOK))

			var resp api.TextCompletionsResponse
			Expect(json.Unmarshal(body, &resp)).To(Succeed())
			Expect(resp.ID).To(Equal("req-1"))
			Expect(resp.Model).To(Equal(model))
			Expect(resp.Object).To(Equal(api.TextCompletionObject))
			Expect(resp.Choices).To(HaveLen(2))
			Expect(resp.Choices[0].Index).To(Equal(0))
			Expect(resp.Choices[0].Text).To(Equal("hello world"))
			Expect(*resp.Choices[0].FinishReason).To(Equal("stop"))
			Expect(resp.Choices[1].Index).To(Equal(1))
			Expect(resp.Choices[1].Text).To(Equal("good day"))
			Expect(*resp.Choices[1].FinishReason).To(Equal("length"))
			totalTokens := len(renderResps[0].TokenIDs) + len(renderResps[1].TokenIDs)
			Expect(resp.Usage.PromptTokens).To(Equal(7))
			Expect(resp.Usage.CompletionTokens).To(Equal(totalTokens))
			Expect(resp.Usage.TotalTokens).To(Equal(7 + totalTokens))
		}

		It("simulate /v1/chat/completions/derender round-trips rendered tokens", func() {
			chatDerenderRoundTrip(common.TestModelName)
		})

		It("simulate /v1/completions/derender round-trips rendered tokens", func() {
			textDerenderRoundTrip(common.TestModelName)
		})

		It("simulate derender defaults to the served model when model is omitted", func() {
			client := startSim(common.TestModelName)
			status, body := post(client, "/v1/chat/completions/derender",
				`{"generate_response":{"request_id":"r","choices":[{"index":0,"token_ids":[1,2]}]}}`)
			Expect(status).To(Equal(http.StatusOK))
			var resp api.ChatCompletionsResponse
			Expect(json.Unmarshal(body, &resp)).To(Succeed())
			Expect(resp.Model).To(Equal(common.TestModelName))
		})

		It("proxy /v1/chat/completions/derender round-trips rendered tokens (HF model)", func() {
			chatDerenderRoundTrip(common.QwenModelName)
		})

		It("proxy /v1/completions/derender round-trips rendered tokens (HF model)", func() {
			textDerenderRoundTrip(common.QwenModelName)
		})

		DescribeTable("request validation",
			func(endpoint, reqBody string, expectedStatus int, expectedMsg string) {
				client := startSim(common.TestModelName)
				status, body := post(client, endpoint, reqBody)
				Expect(status).To(Equal(expectedStatus))
				Expect(string(body)).To(ContainSubstring(expectedMsg))
			},
			Entry("rejects streaming", "/v1/chat/completions/derender",
				`{"stream":true,"generate_response":{"choices":[{"index":0,"token_ids":[1]}]}}`,
				http.StatusBadRequest, "streaming derender is not supported"),
			Entry("rejects an unknown model", "/v1/chat/completions/derender",
				`{"model":"unknown-model","generate_response":{"choices":[{"index":0,"token_ids":[1]}]}}`,
				http.StatusNotFound, "does not exist"),
			Entry("rejects a missing generate_response", "/v1/chat/completions/derender",
				`{}`, http.StatusBadRequest, "generate_response is required"),
			Entry("rejects empty generate_responses", "/v1/completions/derender",
				`{"generate_responses":[]}`, http.StatusBadRequest, "generate_responses must not be empty"),
			Entry("rejects a prompt_tokens length mismatch", "/v1/completions/derender",
				`{"prompt_tokens":[1,2],"generate_responses":[{"choices":[{"index":0,"token_ids":[1]}]}]}`,
				http.StatusBadRequest, "prompt_tokens length (2) must equal generate_responses length (1)"),
			Entry("rejects empty token_ids", "/v1/completions/derender",
				`{"generate_responses":[{"choices":[{"index":0,"token_ids":[]}]}]}`,
				http.StatusBadRequest, "has empty or null token_ids"),
		)
	})

	const renderMessages = `"messages":[{"role":"user","content":"hi"}]`
	DescribeTable("model missing, null or empty",
		func(path, body string, wantStatus int) {
			client, err := startServerWithArgs(context.TODO(), []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho})
			Expect(err).NotTo(HaveOccurred())
			for _, model := range []string{"", `"model":null,`, `"model":"",`} {
				status, respBody := post(client, path, "{"+model+body+"}")
				Expect(status).To(Equal(wantStatus), "model %q: %s", model, respBody)
				if wantStatus == http.StatusBadRequest {
					Expect(string(respBody)).To(ContainSubstring("Model is required"))
				}
			}
		},
		Entry("is the served model on /v1/chat/completions/render", "/v1/chat/completions/render", renderMessages, http.StatusOK),
		Entry("is the served model on /v1/completions/render", "/v1/completions/render", `"prompt":"hi"`, http.StatusOK),
		Entry("is the served model on /v1/responses/render", "/v1/responses/render", `"input":"hi"`, http.StatusOK),
		Entry("is rejected on /v1/messages/render", "/v1/messages/render", renderMessages+`,"max_tokens":1`, http.StatusBadRequest),
	)
}))

// Sleep mode is vLLM's own: it owns the /sleep, /wake_up, and /is_sleeping
// routes, so these specs name no other engine.
var _ = Describe("Server sleep mode", Ordered, withEngine(vllmEngine, func() {
	It("Should respond to /is_sleeping", func() {
		ctx := context.TODO()
		client, err := startServer(ctx, common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		checkSimSleeping(client, false)
	})

	It("Should not enter sleep mode without the flag", func() {
		ctx := context.TODO()
		client, err := startServerWithEnv(ctx, common.ModeRandom, map[string]string{"VLLM_SERVER_DEV_MODE": "1"})
		Expect(err).NotTo(HaveOccurred())

		resp, err := client.Post("http://localhost/sleep", "", nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		checkSimSleeping(client, false)
	})

	It("Should not enter sleep mode without the env var", func() {
		ctx := context.TODO()
		client, err := startServerWithArgs(ctx,
			[]string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom, "--enable-sleep-mode"})
		Expect(err).NotTo(HaveOccurred())

		resp, err := client.Post("http://localhost/sleep", "", nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		checkSimSleeping(client, false)
	})

	It("Should enter sleep mode and wake up", func() {
		ctx := context.TODO()

		topic := kvcache.CreateKVEventsTopic("localhost", common.DefaultPort, common.QwenModelName)
		sub, endpoint := common.CreateSub(ctx, topic)

		client, err := startServerWithArgsAndEnv(ctx, common.ModeRandom,
			[]string{"cmd", "--model", common.QwenModelName, "--mode", common.ModeRandom, "--enable-sleep-mode",
				"--enable-kvcache", "--v", "5", "--port", strconv.Itoa(common.DefaultPort), "--zmq-endpoint", endpoint},
			map[string]string{"VLLM_SERVER_DEV_MODE": "1", "POD_IP": "localhost"})
		Expect(err).NotTo(HaveOccurred())

		//nolint
		defer sub.Close()

		var requests eventtest.Senders
		// Send a request, check that a kv event BlockStored was sent
		requests.Go(sub, func() {
			time.Sleep(200 * time.Millisecond)
			sendTextCompletionsRequest(ctx, client)
		})
		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		storedCount, _, _ := kvcache.CountKVEventBlocks(msg.Frames, topic, uint64(0))
		Expect(storedCount).To(Equal(1))

		// Sleep and check that AllBlocksCleared event was sent
		requests.Go(sub, func() {
			time.Sleep(200 * time.Millisecond)
			resp, err := client.Post("http://localhost/sleep", "", nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
		})
		msg, err = sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		_, _, allCleared := kvcache.CountKVEventBlocks(msg.Frames, topic, uint64(1))
		Expect(allCleared).To(BeTrue())

		checkSimSleeping(client, true)

		// Send a request
		requests.Go(sub, func() { sendTextCompletionsRequest(ctx, client) })

		resp, err := client.Post("http://localhost/wake_up", "", nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		checkSimSleeping(client, false)

		// Send a request, check that a kv event BlockStored was sent,
		// this checks that in sleep mode the kv cache was disabled.
		// The sequence number of the event is an addition check.
		requests.Go(sub, func() {
			time.Sleep(200 * time.Millisecond)
			sendTextCompletionsRequest(ctx, client)
		})
		msg, err = sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		storedCount, _, _ = kvcache.CountKVEventBlocks(msg.Frames, topic, uint64(2))
		Expect(storedCount).To(Equal(1))

		// Sleep again and wait for AllBlocksCleared
		requests.Go(sub, func() {
			time.Sleep(200 * time.Millisecond)
			resp, err := client.Post("http://localhost/sleep", "", nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
		})

		msg, err = sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		_, _, allCleared = kvcache.CountKVEventBlocks(msg.Frames, topic, uint64(3))
		Expect(allCleared).To(BeTrue())

		checkSimSleeping(client, true)

		// Wake up the weights only, kv cache shouldn't wake up yet
		resp, err = client.Post("http://localhost/wake_up?tags=weights", "", nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		checkSimSleeping(client, true)

		// Send a request
		requests.Go(sub, func() { sendTextCompletionsRequest(ctx, client) })

		// Now wake up the cache
		resp, err = client.Post("http://localhost/wake_up?tags=kv_cache", "", nil)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		checkSimSleeping(client, false)

		// Send a request, check that a kv event BlockStored was sent,
		// this checks that the kv cache was disabled after waking up with weights.
		// The sequence number of the event is an addition check.
		requests.Go(sub, func() {
			time.Sleep(200 * time.Millisecond)
			sendTextCompletionsRequest(ctx, client)
		})
		msg, err = sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		storedCount, _, _ = kvcache.CountKVEventBlocks(msg.Frames, topic, uint64(4))
		Expect(storedCount).To(Equal(1))
		requests.Wait()
	})

	It("Should stay asleep until every tag is woken up", func() {
		client, err := startServerWithArgsAndEnv(context.TODO(), common.ModeRandom,
			[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--enable-sleep-mode",
				"--enable-kvcache", "--kv-cache-size", "16", "--block-size", "8"},
			map[string]string{"VLLM_SERVER_DEV_MODE": "1", "POD_IP": "localhost"})
		Expect(err).NotTo(HaveOccurred())
		post := func(url string) {
			resp, err := client.Post(url, "", nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Body.Close()).To(Succeed())
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
		}

		post("http://localhost/sleep")
		post("http://localhost/wake_up?tags=weights")
		checkSimSleeping(client, true)
		post("http://localhost/wake_up?tags=kv_cache")
		checkSimSleeping(client, false)

		// Both tags in one call wake up the KV cache too
		post("http://localhost/sleep")
		post("http://localhost/wake_up?tags=weights&tags=kv_cache")
		checkSimSleeping(client, false)
		reqBody := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":%q}],"max_tokens":1}`,
			common.TestModelName, strings.Repeat(testUserMessage+" ", 4))
		for range 2 {
			resp, err := client.Post("http://localhost/v1/chat/completions", "application/json", strings.NewReader(reqBody))
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.Body.Close()).To(Succeed())
		}
		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(MatchRegexp(`vllm:prefix_cache_hits_total\{[^}]*\} [1-9]`))
		})
	})

	It("Should answer /sleep and /wake_up with vLLM's status bodies", func() {
		client, err := startServerWithArgsAndEnv(context.TODO(), common.ModeRandom,
			[]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--enable-sleep-mode"},
			map[string]string{"VLLM_SERVER_DEV_MODE": "1"})
		Expect(err).NotTo(HaveOccurred())
		post := func(url string) string {
			resp, err := client.Post(url, "", nil)
			Expect(err).NotTo(HaveOccurred())
			defer func() {
				Expect(resp.Body.Close()).To(Succeed())
			}()
			Expect(resp.StatusCode).To(Equal(http.StatusOK))
			Expect(resp.Header.Get("Content-Type")).To(Equal("application/json"))
			body, err := io.ReadAll(resp.Body)
			Expect(err).NotTo(HaveOccurred())
			return string(body)
		}

		Expect(post("http://localhost/sleep")).To(Equal(`{"status":"sleeping","level":1}`))
		Expect(post("http://localhost/sleep?level=2")).To(Equal(`{"status":"sleeping","level":2}`))
		Expect(post("http://localhost/wake_up?tags=weights")).To(Equal(`{"status":"sleeping","tags":["weights"]}`))
		Expect(post("http://localhost/wake_up?tags=weights")).To(Equal(`{"status":"sleeping","tags":["weights"]}`))
		Expect(post("http://localhost/wake_up?tags=kv_cache")).To(Equal(`{"status":"awake","tags":["kv_cache"]}`))
		Expect(post("http://localhost/wake_up?tags=kv_cache")).To(Equal(`{"status":"awake","tags":["kv_cache"]}`))
		Expect(post("http://localhost/wake_up")).To(Equal(`{"status":"awake","tags":null}`))
	})
}))

// This entry point exercises decision routing without the suite's HF renderer.
func TestDecisionAPI(t *testing.T) {
	systemOneBody := `{"model":"` + common.TestModelName + `","state":{"ticket":"billing"},"questions":{
		"team":{"type":"choice","criteria":{"billing":null,"shipping":null}},
		"urgent":{"type":"noul","instructions":"Is it urgent?"},
		"tone":{"type":"score","criteria":["calm","annoyed","furious"]}}}`
	decisionsBody := `{"model":"` + common.TestModelName + `","input":"ticket","questions":[
		{"name":"team","type":"choice","instructions":"Team?","choices":[{"value":false},{"value":"false"},{"value":"shipping"}]},
		{"type":"predicate","instructions":"Is it urgent?"},
		{"name":"tone","type":"score","instructions":"Tone?","levels":[{"label":"calm"},{"label":"annoyed"},{"label":"furious"}]}]}`
	for _, tc := range []struct {
		path, body, inputField string
	}{
		{"/v1/systemone", systemOneBody, "state"},
		{"/v1/decisions", decisionsBody, "input"},
	} {
		t.Run(vllmEngine+tc.path, func(t *testing.T) {
			g := NewWithT(t)
			sim, client := startDecisionTestServer(t, vllmEngine)
			post := func(body string) (*http.Response, []byte, map[string]any) {
				t.Helper()
				return postDecisionRequest(t, client, tc.path, body, nil)
			}

			start := time.Now()
			response, raw, body := postDecisionRequest(t, client, tc.path, tc.body,
				map[string]string{communication.RequestIDHeader: "decision-http-test"})
			g.Expect(response.StatusCode).To(Equal(http.StatusOK), "body: %v", body)
			g.Expect(response.Header.Get(communication.RequestIDHeader)).To(Equal("decision-http-test"))
			g.Expect(response.Header.Get("Content-Type")).To(Equal("application/json"))
			g.Expect(time.Since(start)).To(BeNumerically(">=", 60*time.Millisecond))
			g.Expect(body["model"]).To(Equal(common.TestModelName))
			usage := body["usage"].(map[string]any)
			g.Expect(usage["input_tokens"]).To(BeNumerically(">", 0))
			g.Expect(usage["output_tokens"]).To(Equal(float64(3)))
			if tc.path == "/v1/systemone" {
				g.Expect(body["id"]).To(Equal("decision-decision-http-test"))
				g.Expect(body["object"]).To(Equal("structured_decision"))
				g.Expect(body["created"]).To(BeNumerically(">", 0))
				g.Expect(body["diagnostics"]).To(HaveLen(3))
				g.Expect(body["diagnostics"]).To(HaveKeyWithValue("urgent", map[string]any{"label_mass": float64(1), "argmax_is_label": true}))
				g.Expect(body["answers"].(map[string]any)["urgent"]).To(HaveKeyWithValue("noul", 2.0/3.0))
				var envelope map[string]json.RawMessage
				g.Expect(json.Unmarshal(raw, &envelope)).To(Succeed())
				decoder := json.NewDecoder(bytes.NewReader(envelope["answers"]))
				token, err := decoder.Token()
				g.Expect(err).NotTo(HaveOccurred())
				g.Expect(token).To(Equal(json.Delim('{')))
				var keys []string
				for decoder.More() {
					key, err := decoder.Token()
					g.Expect(err).NotTo(HaveOccurred())
					keys = append(keys, key.(string))
					var answer json.RawMessage
					g.Expect(decoder.Decode(&answer)).To(Succeed())
				}
				g.Expect(keys).To(Equal([]string{"team", "urgent", "tone"}))
			} else {
				answers := body["answers"].([]any)
				g.Expect(answers).To(HaveLen(3))
				g.Expect(answers[0]).To(HaveKeyWithValue("choice", false))
				g.Expect(answers[1]).To(Equal(map[string]any{"type": "predicate", "name": nil, "probability": 1.0 / 3.0}))
				g.Expect(answers[2]).To(HaveKeyWithValue("type", "score"))
				g.Expect(answers[2]).To(HaveKeyWithValue("score", 2.0/3.0))
				g.Expect(answers[2]).To(HaveKeyWithValue("confidence", 0.5))
				g.Expect(usage["input_tokens_details"]).To(Equal(map[string]any{"cached_tokens": float64(0), "cache_write_tokens": float64(0)}))
				g.Expect(usage["output_tokens_details"]).To(Equal(map[string]any{"reasoning_tokens": float64(0)}))
				g.Expect(usage["total_tokens"]).To(Equal(usage["input_tokens"].(float64) + float64(3)))
			}
			repeatedResponse, _, repeated := post(tc.body)
			g.Expect(repeatedResponse.StatusCode).To(Equal(http.StatusOK))
			g.Expect(repeated["answers"]).To(Equal(body["answers"]))
			g.Expect(repeated["usage"]).To(Equal(usage))
			g.Eventually(sim.OpenRequests).WithTimeout(time.Second).Should(BeZero())

			response, _, _ = post(strings.Replace(tc.body, `"`+tc.inputField+`"`, `"`+strings.ToUpper(tc.inputField)+`"`, 1))
			g.Expect(response.StatusCode).To(Equal(http.StatusBadRequest))
			response, _, _ = post(strings.Replace(tc.body, common.TestModelName, "unknown-model", 1))
			g.Expect(response.StatusCode).To(Equal(http.StatusNotFound))
			response, _, invalid := post(`{}`)
			g.Expect(response.StatusCode).To(Equal(http.StatusBadRequest))
			g.Expect(invalid["error"].(map[string]any)["message"]).NotTo(BeEmpty())
			response, _, _ = postDecisionRequest(t, client, tc.path, tc.body, map[string]string{communication.XReturnErrorHeader: "503"})
			g.Expect(response.StatusCode).To(Equal(http.StatusServiceUnavailable))
			g.Expect(sim.OpenRequests()).To(BeZero())
		})
	}

	t.Run("request compatibility", func(t *testing.T) {
		sim, client := startDecisionTestServer(t, vllmEngine)
		for _, tc := range []struct {
			name, path, field, value string
			status                   int
		}{
			{"ignored body ID", "/v1/systemone", "request_id", `"client-id"`, http.StatusOK},
			{"ignored non-string body ID", "/v1/systemone", "request_id", `42`, http.StatusOK},
			{"ignored null priority", "/v1/systemone", "priority", `null`, http.StatusOK},
			{"ignored string priority", "/v1/systemone", "priority", `"unused"`, http.StatusOK},
			{"ignored fractional priority", "/v1/systemone", "priority", `1.5`, http.StatusOK},
			{"null enable thinking", "/v1/systemone", "chat_template_kwargs", `{"enable_thinking":null}`, http.StatusOK},
			{"zero enable thinking", "/v1/systemone", "chat_template_kwargs", `{"enable_thinking":0}`, http.StatusBadRequest},
			{"empty thinking object", "/v1/systemone", "chat_template_kwargs", `{"thinking":{}}`, http.StatusOK},
			{"zero thinking", "/v1/systemone", "chat_template_kwargs", `{"thinking":0}`, http.StatusOK},
			{"empty System One model", "/v1/systemone", "model", `""`, http.StatusOK},
			{"null System One model", "/v1/systemone", "model", `null`, http.StatusOK},
			{"empty Decisions model", "/v1/decisions", "model", `""`, http.StatusOK},
			{"null Decisions model", "/v1/decisions", "model", `null`, http.StatusBadRequest},
		} {
			t.Run(tc.name, func(t *testing.T) {
				g := NewWithT(t)
				body := decisionsBody
				if tc.path == "/v1/systemone" {
					body = systemOneBody
				}
				var request map[string]json.RawMessage
				g.Expect(json.Unmarshal([]byte(body), &request)).To(Succeed())
				request[tc.field] = json.RawMessage(tc.value)
				raw, err := json.Marshal(request)
				g.Expect(err).NotTo(HaveOccurred())
				resp, _, result := postDecisionRequest(t, client, tc.path, string(raw), nil)
				g.Expect(resp.StatusCode).To(Equal(tc.status), "body: %v", result)
				if tc.status == http.StatusOK {
					g.Expect(result["model"]).To(Equal(common.TestModelName))
					if tc.field == "request_id" {
						id := resp.Header.Get(communication.RequestIDHeader)
						g.Expect(id).NotTo(BeEmpty())
						g.Expect(result["id"]).To(Equal("decision-" + id))
					}
				}
				g.Eventually(sim.OpenRequests).WithTimeout(time.Second).Should(BeZero())
			})
		}
	})

	t.Run("System One uses shared request ID settings", func(t *testing.T) {
		g := NewWithT(t)
		_, client := startDecisionTestServer(t, vllmEngine, "--enable-request-id-headers=false")
		body := `{"request_id":"body-id","state":"x","questions":{"q":{"type":"noul"}}}`
		resp, _, result := postDecisionRequest(t, client, "/v1/systemone", body,
			map[string]string{communication.RequestIDHeader: "header-id"})
		g.Expect(resp.StatusCode).To(Equal(http.StatusOK))
		g.Expect(result["id"]).To(Equal("decision-header-id"))
		g.Expect(resp.Header).NotTo(HaveKey(communication.RequestIDHeader))
	})

	t.Run("sglang decision routes", func(t *testing.T) {
		g := NewWithT(t)
		sim, client := startDecisionTestServer(t, "sglang")
		for _, tc := range []struct {
			path   string
			status int
		}{
			{"/v1/systemone", http.StatusUnprocessableEntity},
			{"/v1/decisions", http.StatusBadRequest},
		} {
			resp, err := client.Post("http://localhost"+tc.path, "application/json", strings.NewReader(`{}`))
			g.Expect(err).NotTo(HaveOccurred())
			body, err := io.ReadAll(resp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			g.Expect(resp.Body.Close()).To(Succeed())
			g.Expect(resp.StatusCode).To(Equal(tc.status), "path: %s", tc.path)
			var result map[string]json.RawMessage
			g.Expect(json.Unmarshal(body, &result)).To(Succeed())
			if tc.path == "/v1/decisions" {
				g.Expect(string(result["object"])).To(Equal(`"error"`))
				g.Expect(string(result["code"])).To(Equal(`400`))
			} else {
				g.Expect(result["detail"]).NotTo(BeNil())
			}
		}
		g.Expect(sim.OpenRequests()).To(BeZero())
	})

	t.Run("sums cached tokens across warmed questions", func(t *testing.T) {
		g := NewWithT(t)
		t.Setenv("POD_IP", "127.0.0.1")
		sim, client := startDecisionTestServer(t, vllmEngine, "--enable-kvcache", "--block-size", "8", "--zmq-endpoint", "")
		body := `{"model":"` + common.TestModelName + `","input":"` + strings.Repeat("word ", 32) + `","questions":[
			{"type":"predicate","instructions":"first question"},{"type":"predicate","instructions":"second question"}]}`
		var parsed struct {
			Input     string            `json:"input"`
			Questions []json.RawMessage `json:"questions"`
		}
		g.Expect(json.Unmarshal([]byte(body), &parsed)).To(Succeed())
		expected := 0
		for _, question := range parsed.Questions {
			tokens, _, err := sim.Context.Tokenizer.RenderText(parsed.Input + "\n" + string(question))
			g.Expect(err).NotTo(HaveOccurred())
			expected += (len(tokens) - 1) / 8 * 8
		}
		g.Expect(expected).To(BeNumerically(">", 0))
		for i := range 3 {
			resp, raw, _ := postDecisionRequest(t, client, "/v1/decisions", body, nil)
			var response api.DecisionsResponse
			g.Expect(json.Unmarshal(raw, &response)).To(Succeed())
			g.Expect(resp.StatusCode).To(Equal(http.StatusOK))
			if i > 0 {
				g.Expect(response.Usage.InputTokensDetails.CachedTokens).To(Equal(expected))
			}
			g.Expect(response.Usage.OutputTokens).To(Equal(2))
			g.Expect(response.Usage.TotalTokens).To(Equal(response.Usage.InputTokens + 2))
			g.Eventually(sim.OpenRequests).WithTimeout(time.Second).Should(BeZero())
		}
	})

	t.Run("queue and running counts", func(t *testing.T) {
		g := NewWithT(t)
		sim, client := startDecisionTestServer(t, vllmEngine)
		g.Expect(sim.Context.ApplyConfigUpdate([]byte(`{"time-to-first-token":"100ms"}`))).To(Succeed())
		finished := make(chan error, 1)
		go func() {
			resp, err := client.Post("http://localhost/v1/systemone", "application/json", strings.NewReader(systemOneBody))
			if err == nil {
				_, err = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
			}
			finished <- err
		}()
		g.Eventually(sim.OpenRequests).WithTimeout(time.Second).WithPolling(time.Millisecond).Should(Equal(int64(3)))
		g.Eventually(finished).WithTimeout(3 * time.Second).Should(Receive(BeNil()))
		g.Eventually(sim.OpenRequests).WithTimeout(time.Second).Should(BeZero())
	})

	t.Run("queue rejection drains sibling questions", func(t *testing.T) {
		g := NewWithT(t)
		sim, client := startDecisionTestServer(t, vllmEngine, "--max-waiting-queue-length", "0")
		resp, _, _ := postDecisionRequest(t, client, "/v1/systemone", systemOneBody, nil)
		g.Expect(resp.StatusCode).To(Equal(http.StatusTooManyRequests))
		g.Eventually(sim.OpenRequests).WithTimeout(time.Second).Should(BeZero())
	})

	t.Run("large shared inputs reach queue admission without expansion limits", func(t *testing.T) {
		g := NewWithT(t)
		sim, client := startDecisionTestServer(t, vllmEngine, "--max-waiting-queue-length", "0")
		for _, tc := range []struct {
			path, inputField, question string
			count                      int
		}{
			{"/v1/systemone", "state", `{"type":"noul"}`, 64},
			{"/v1/decisions", "input", `{"type":"predicate","instructions":"q"}`, 200},
		} {
			questions := make([]json.RawMessage, tc.count)
			for i := range questions {
				questions[i] = json.RawMessage(tc.question)
			}
			body := map[string]any{
				"model":       common.TestModelName,
				tc.inputField: strings.Repeat("x", 3*1024*1024),
				"questions":   questions,
			}
			if tc.path == "/v1/systemone" {
				keyed := make(map[string]json.RawMessage, tc.count)
				for i, question := range questions {
					keyed[strconv.Itoa(i)] = question
				}
				body["questions"] = keyed
			}
			raw, err := json.Marshal(body)
			g.Expect(err).NotTo(HaveOccurred())
			g.Expect(len(raw)).To(BeNumerically("<", 4*1024*1024))
			resp, _, result := postDecisionRequest(t, client, tc.path, string(raw), nil)
			g.Expect(resp.StatusCode).To(Equal(http.StatusTooManyRequests), "%s: %v", tc.path, result)
			// The first sub-request is admitted straight to the free worker and
			// tokenizes the multi-MB shared input, which the race detector slows
			// from ~100ms to multiple seconds.
			g.Eventually(sim.OpenRequests).WithTimeout(15 * time.Second).Should(BeZero())
		}
	})
}

func postDecisionRequest(t *testing.T, client *http.Client, path, body string, headers map[string]string) (*http.Response, []byte, map[string]any) {
	t.Helper()
	g := NewWithT(t)
	req, err := http.NewRequest(http.MethodPost, "http://localhost"+path, strings.NewReader(body))
	g.Expect(err).NotTo(HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	for key, value := range headers {
		req.Header.Set(key, value)
	}
	resp, err := client.Do(req)
	g.Expect(err).NotTo(HaveOccurred())
	defer func() { g.Expect(resp.Body.Close()).To(Succeed()) }()
	raw, err := io.ReadAll(resp.Body)
	g.Expect(err).NotTo(HaveOccurred())
	var result map[string]any
	g.Expect(json.Unmarshal(raw, &result)).To(Succeed(), "body: %s", raw)
	return resp, raw, result
}

func TestTokenizeRenderError(t *testing.T) {
	// vLLM's answer for a prompt it rejects with 400, and the 403 it sends without --enable-scale-out
	const badRequest = `{"error":{"message":"bad input","type":"BadRequestError","param":"messages","code":400}}`
	const forbidden = `{"error":{"message":"Scale-out endpoints are disabled.","type":"PermissionDeniedError","param":null,"code":403}}`
	for _, tc := range []struct {
		name, body  string
		status      int
		wantStatus  int
		wantMessage string
	}{
		{"400 is returned as a 400", badRequest, http.StatusBadRequest, http.StatusBadRequest, "bad input"},
		{"403 is a server error", forbidden, http.StatusForbidden, http.StatusInternalServerError, "Failed to tokenize"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := NewWithT(t)
			renderPaths := make(chan string, 4)
			render := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/version" {
					_, _ = w.Write([]byte(`{"version":"0.34.0"}`))
					return
				}
				renderPaths <- r.URL.Path
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			t.Cleanup(render.Close)
			sim, client := startDecisionTestServer(t, vllmEngine)
			hft, err := tokenizer.NewHFTokenizer(context.Background(), klog.Background(), render.URL, common.TestModelName,
				time.Second, time.Second)
			g.Expect(err).NotTo(HaveOccurred())
			sim.Context.Tokenizer = hft

			resp, err := client.Post("http://localhost/tokenize", "application/json",
				strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]}`))
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { g.Expect(resp.Body.Close()).To(Succeed()) }()
			body, err := io.ReadAll(resp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			close(renderPaths)
			var paths []string
			for p := range renderPaths {
				paths = append(paths, p)
			}
			g.Expect(paths).To(Equal([]string{"/tokenize"}))
			g.Expect(resp.StatusCode).To(Equal(tc.wantStatus), string(body))
			g.Expect(string(body)).To(ContainSubstring(tc.wantMessage))
		})
	}
}

func TestRenderEndpointsRenderError(t *testing.T) {
	// vLLM's answer for a prompt it rejects with 400, and the 403 it sends without --enable-scale-out
	const badRequest = `{"error":{"message":"bad input","type":"BadRequestError","param":"messages","code":400}}`
	const forbidden = `{"error":{"message":"Scale-out endpoints are disabled.","type":"PermissionDeniedError","param":null,"code":403}}`
	model := `"model":"` + common.TestModelName + `",`
	messages := `"messages":[{"role":"user","content":"hi"}]`
	for _, ep := range []struct{ path, body string }{
		{"/v1/chat/completions/render", model + messages},
		{"/v1/completions/render", model + `"prompt":"hi"`},
		{"/v1/responses/render", model + `"input":"hi"`},
		{"/v1/messages/render", model + `"max_tokens":16,` + messages},
		{"/v1/messages/count_tokens", model + messages},
	} {
		for _, tc := range []struct {
			name, body  string
			status      int
			wantStatus  int
			wantMessage string
		}{
			{"400 is returned as a 400", badRequest, http.StatusBadRequest, http.StatusBadRequest, "bad input"},
			{"403 is a server error", forbidden, http.StatusForbidden, http.StatusInternalServerError, "Render failed"},
		} {
			t.Run(ep.path+" "+tc.name, func(t *testing.T) {
				g := NewWithT(t)
				render := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if r.URL.Path == "/version" {
						_, _ = w.Write([]byte(`{"version":"0.34.0"}`))
						return
					}
					w.WriteHeader(tc.status)
					_, _ = w.Write([]byte(tc.body))
				}))
				t.Cleanup(render.Close)
				sim, client := startDecisionTestServer(t, vllmEngine)
				hft, err := tokenizer.NewHFTokenizer(context.Background(), klog.Background(), render.URL, common.TestModelName,
					time.Second, time.Second)
				g.Expect(err).NotTo(HaveOccurred())
				sim.Context.Tokenizer = hft

				resp, err := client.Post("http://localhost"+ep.path, "application/json", strings.NewReader("{"+ep.body+"}"))
				g.Expect(err).NotTo(HaveOccurred())
				defer func() { g.Expect(resp.Body.Close()).To(Succeed()) }()
				body, err := io.ReadAll(resp.Body)
				g.Expect(err).NotTo(HaveOccurred())
				g.Expect(resp.StatusCode).To(Equal(tc.wantStatus), string(body))
				g.Expect(string(body)).To(ContainSubstring(tc.wantMessage))
				if tc.wantStatus != http.StatusBadRequest {
					return
				}
				if ep.path == "/v1/messages/count_tokens" {
					g.Expect(string(body)).To(ContainSubstring(`"type":"error"`))
				} else {
					g.Expect(string(body)).To(ContainSubstring(`"param":"messages"`))
				}
			})
		}
	}
}

func TestEmbeddingsRenderBadRequest(t *testing.T) {
	const badRequest = `{"error":{"message":"bad input","type":"BadRequestError","param":"prompt","code":400}}`
	g := NewWithT(t)
	renderPaths := make(chan string, 4)
	render := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/version" {
			_, _ = w.Write([]byte(`{"version":"0.34.0"}`))
			return
		}
		renderPaths <- r.URL.Path
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(badRequest))
	}))
	t.Cleanup(render.Close)
	sim, client := startDecisionTestServer(t, vllmEngine)
	hft, err := tokenizer.NewHFTokenizer(context.Background(), klog.Background(), render.URL, common.TestModelName,
		time.Second, time.Second)
	g.Expect(err).NotTo(HaveOccurred())
	sim.Context.Tokenizer = hft

	resp, err := client.Post("http://localhost/v1/embeddings", "application/json",
		strings.NewReader(`{"model":"`+common.TestModelName+`","input":"hi"}`))
	g.Expect(err).NotTo(HaveOccurred())
	defer func() { g.Expect(resp.Body.Close()).To(Succeed()) }()
	body, err := io.ReadAll(resp.Body)
	g.Expect(err).NotTo(HaveOccurred())
	close(renderPaths)
	var paths []string
	for p := range renderPaths {
		paths = append(paths, p)
	}
	g.Expect(paths).To(Equal([]string{"/tokenize"}))
	g.Expect(resp.StatusCode).To(Equal(http.StatusBadRequest), string(body))
	apiErr := apiErrorFromBody(body)
	g.Expect(apiErr.Message).To(Equal("bad input"))
	g.Expect(apiErr.Param).To(HaveValue(Equal("prompt")))
}

func TestEmbeddingsTextThroughRenderTokenize(t *testing.T) {
	const fullWindow = `{"error":{"message":"max_tokens must be at least 1, got 0. (parameter=max_tokens, value=0)",` +
		`"type":"BadRequestError","param":"max_tokens","code":400}}`
	const overWindow = `{"error":{"message":"This model's maximum context length is 4 tokens. However, your prompt ` +
		`contains at least 5 input tokens, which exceeds this limit even without any output tokens. ` +
		`Please reduce the length of the input prompt. (parameter=input_tokens, value=5)",` +
		`"type":"BadRequestError","param":"input_tokens","code":400}}`
	for _, tc := range []struct {
		name         string
		renderTokens []uint32
		fields       string
		wantStatus   int
		wantTokens   []uint32
		wantMessage  string
	}{
		{name: "text_at_the_window", renderTokens: []uint32{11, 12, 13, 14}, fields: `"input":"hi"`,
			wantStatus: http.StatusOK, wantTokens: []uint32{11, 12, 13, 14}},
		{name: "text_over_the_window", renderTokens: []uint32{11, 12, 13, 14, 15, 16}, fields: `"input":"hi"`,
			wantStatus: http.StatusBadRequest, wantMessage: "your prompt contains at least 5 input tokens"},
		{name: "text_over_the_window_truncated", renderTokens: []uint32{11, 12, 13, 14, 15, 16},
			fields: `"input":"hi","truncate_prompt_tokens":-1`, wantStatus: http.StatusOK, wantTokens: []uint32{11, 12, 13, 14}},
		{name: "text_truncated_below_the_window", renderTokens: []uint32{11, 12, 13, 14, 15, 16},
			fields: `"input":"hi","truncate_prompt_tokens":2`, wantStatus: http.StatusOK, wantTokens: []uint32{11, 12}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := NewWithT(t)
			tokenizeBodies := make(chan string, 4)
			render := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.URL.Path {
				case "/version":
					_, _ = w.Write([]byte(`{"version":"0.34.0"}`))
				case "/tokenize":
					body, _ := io.ReadAll(r.Body)
					tokenizeBodies <- string(body)
					tokens, _ := json.Marshal(tc.renderTokens)
					_, _ = fmt.Fprintf(w, `{"count":%d,"max_model_len":4,"tokens":%s}`, len(tc.renderTokens), tokens)
				default:
					w.WriteHeader(http.StatusBadRequest)
					if len(tc.renderTokens) == 4 {
						_, _ = w.Write([]byte(fullWindow))
					} else {
						_, _ = w.Write([]byte(overWindow))
					}
				}
			}))
			t.Cleanup(render.Close)
			sim, client := startDecisionTestServer(t, vllmEngine, "--max-model-len", "4")
			hft, err := tokenizer.NewHFTokenizer(context.Background(), klog.Background(), render.URL, common.TestModelName,
				time.Second, time.Second)
			g.Expect(err).NotTo(HaveOccurred())
			sim.Context.Tokenizer = hft

			resp, err := client.Post("http://localhost/v1/embeddings", "application/json",
				strings.NewReader(`{"model":"`+common.TestModelName+`","dimensions":8,`+tc.fields+`}`))
			g.Expect(err).NotTo(HaveOccurred())
			defer func() { g.Expect(resp.Body.Close()).To(Succeed()) }()
			body, err := io.ReadAll(resp.Body)
			g.Expect(err).NotTo(HaveOccurred())
			close(tokenizeBodies)
			var bodies []string
			for b := range tokenizeBodies {
				bodies = append(bodies, b)
			}
			g.Expect(bodies).To(HaveLen(1))
			g.Expect(bodies[0]).To(MatchJSON(`{"model":"` + common.TestModelName + `","prompt":"hi"}`))
			g.Expect(resp.StatusCode).To(Equal(tc.wantStatus), string(body))
			if tc.wantStatus != http.StatusOK {
				g.Expect(apiErrorFromBody(body).Message).To(ContainSubstring(tc.wantMessage))
				return
			}
			var embeddings struct {
				Data  []struct{ Embedding []float32 }
				Usage api.EmbeddingResponseUsage
			}
			g.Expect(json.Unmarshal(body, &embeddings)).To(Succeed())
			g.Expect(embeddings.Usage.PromptTokens).To(Equal(len(tc.wantTokens)))
			g.Expect(embeddings.Data).To(HaveLen(1))
			g.Expect(embeddings.Data[0].Embedding).To(Equal(common.BuildStubEmbedding(tc.wantTokens, 8)))
		})
	}
}

func startDecisionTestServer(t *testing.T, engineName string, extraArgs ...string) (*simulator.Simulator, *http.Client) {
	t.Helper()
	g := NewWithT(t)
	eng, err := engine.Select(engineName)
	g.Expect(err).NotTo(HaveOccurred())
	args := os.Args
	os.Args = append([]string{"cmd", "--engine", engineName, "--model", common.TestModelName, "--mode", common.ModeEcho,
		"--enable-request-id-headers"}, extraArgs...)
	cfg, err := common.ParseCommandParamsAndLoadConfig(eng)
	os.Args = args
	g.Expect(err).NotTo(HaveOccurred())
	cfg.MaxNumSeqs = 1
	cfg.Latencies.TimeToFirstToken = 20 * time.Millisecond
	ctx, cancel := context.WithCancel(context.Background())
	sim, err := simulator.New(klog.Background())
	g.Expect(err).NotTo(HaveOccurred())
	sim.Context.SetConfig(cfg)
	sim.Context.Engine = eng
	sim.Context.Tokenizer = tokenizer.NewSimpleTokenizer()
	g.Expect(sim.InitializeSim(ctx)).To(Succeed())
	listener := fasthttputil.NewInmemoryListener()
	comm := communication.New(klog.Background(), sim, &sim.Context)
	serverDone := make(chan error, 1)
	go func() { serverDone <- comm.StartHTTPServer(ctx, listener, eng) }()
	client := &http.Client{
		Timeout: 3 * time.Second,
		Transport: &http.Transport{DialContext: func(context.Context, string, string) (net.Conn, error) {
			return listener.Dial()
		}},
	}
	t.Cleanup(func() {
		client.CloseIdleConnections()
		g.Expect(listener.Close()).To(Succeed())
		g.Eventually(serverDone).WithTimeout(time.Second).Should(Receive(BeNil()))
		g.Eventually(sim.OpenRequests).WithTimeout(3 * time.Second).Should(BeZero())
		sim.Stop()
		cancel()
	})
	return sim, client
}

var _ = Describe("Request model", forEachEngine(func() {
	const messages = `"messages":[{"role":"user","content":"hi"}]`
	requests := []struct {
		path     string
		body     string
		hasModel bool
	}{
		{"/v1/completions", `"prompt":"hi","max_tokens":1`, true},
		{"/v1/chat/completions", messages + `,"max_tokens":1`, true},
		{"/v1/responses", `"input":"hi","max_output_tokens":16`, true},
		{"/inference/v1/generate", `"token_ids":[1,2,3],"sampling_params":{"max_tokens":1}`, false},
	}
	post := func(client *http.Client, path, body string) (int, []byte) {
		resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader("{"+body+"}"))
		Expect(err).NotTo(HaveOccurred())
		defer func() { Expect(resp.Body.Close()).To(Succeed()) }()
		respBody, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		return resp.StatusCode, respBody
	}
	serverArgs := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}

	DescribeTable("missing, null or empty is the served model",
		func(extraArgs []string, wantModel string) {
			if slices.Contains(extraArgs, "--strict") && currentEngine != vllmEngine {
				Skip("--strict is a vLLM flag")
			}
			client, err := startServerWithArgs(context.TODO(), append(serverArgs, extraArgs...))
			Expect(err).NotTo(HaveOccurred())
			for _, r := range requests {
				if r.path == "/inference/v1/generate" && currentEngine != vllmEngine {
					continue
				}
				// sglang answers 400 for a null model on these routes and does not
				// check the model name there, which the simulator does not match yet
				sglangUnmatched := currentEngine == "sglang" &&
					(r.path == "/v1/completions" || r.path == "/v1/chat/completions")
				for name, model := range map[string]string{"missing": "", "null": `"model":null,`, "empty": `"model":"",`} {
					if name == "null" && sglangUnmatched {
						continue
					}
					status, body := post(client, r.path, model+r.body)
					if name == "empty" && r.path == "/v1/responses" && currentEngine == "sglang" {
						Expect(status).To(Equal(http.StatusNotFound), "%s %s model: %s", r.path, name, body)
						continue
					}
					Expect(status).To(Equal(http.StatusOK), "%s %s model: %s", r.path, name, body)
					if !r.hasModel {
						continue
					}
					var resp struct {
						Model string `json:"model"`
					}
					Expect(json.Unmarshal(body, &resp)).To(Succeed())
					Expect(resp.Model).To(Equal(wantModel), "%s %s model", r.path, name)
				}
				if sglangUnmatched {
					continue
				}
				status, body := post(client, r.path, `"model":"unknown-model",`+r.body)
				Expect(status).To(Equal(http.StatusNotFound), "%s unknown model: %s", r.path, body)
				Expect(string(body)).To(ContainSubstring("The model `unknown-model` does not exist."))
			}
		},
		Entry("with default flags", nil, common.TestModelName),
		Entry("with --strict", []string{"--strict"}, common.TestModelName),
		Entry("with served model names", []string{"--served-model-name", "served-alias", "second-alias"}, "served-alias"),
	)

	It("is required by /v1/messages and /v1/messages/count_tokens", func() {
		client, err := startServerWithArgs(context.TODO(), serverArgs)
		Expect(err).NotTo(HaveOccurred())
		for _, path := range []string{"/v1/messages", "/v1/messages/count_tokens"} {
			for _, model := range []string{"", `"model":"",`} {
				status, body := post(client, path, model+messages+`,"max_tokens":1`)
				Expect(status).To(Equal(http.StatusBadRequest), "%s: %s", path, body)
				Expect(string(body)).To(ContainSubstring("Model is required"))
			}
		}
	})
}))

var _ = Describe("vLLM /detokenize", withEngine(vllmEngine, func() {
	postJSON := func(client *http.Client, path, body string) (int, []byte) {
		resp, err := client.Post("http://localhost"+path, "application/json", strings.NewReader(body))
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		respBody, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		return resp.StatusCode, respBody
	}

	It("round-trips a prompt through /tokenize and /detokenize", func() {
		client, err := startServer(context.TODO(), common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		status, body := postJSON(client, "/tokenize", `{"prompt":"Hello world"}`)
		Expect(status).To(Equal(http.StatusOK), string(body))
		var tokenizeResp api.TokenizeResponse
		Expect(json.Unmarshal(body, &tokenizeResp)).To(Succeed())
		Expect(tokenizeResp.Tokens).NotTo(BeEmpty())

		payload, err := json.Marshal(map[string]any{"tokens": tokenizeResp.Tokens})
		Expect(err).NotTo(HaveOccurred())
		status, body = postJSON(client, "/detokenize", string(payload))
		Expect(status).To(Equal(http.StatusOK), string(body))
		var detokenizeResp api.DetokenizeResponse
		Expect(json.Unmarshal(body, &detokenizeResp)).To(Succeed())
		Expect(detokenizeResp.Prompt).To(Equal("Hello world"))
	})

	It("renders ids this process has not produced as unknown tokens", func() {
		client, err := startServer(context.TODO(), common.ModeRandom)
		Expect(err).NotTo(HaveOccurred())

		status, body := postJSON(client, "/detokenize", `{"tokens":[9707,1879]}`)
		Expect(status).To(Equal(http.StatusOK), string(body))
		var detokenizeResp api.DetokenizeResponse
		Expect(json.Unmarshal(body, &detokenizeResp)).To(Succeed())
		Expect(detokenizeResp.Prompt).To(Equal("<unk_9707><unk_1879>"))
	})

	DescribeTable("input validation",
		func(reqBody string, expectedStatus int, expectedBody string) {
			client, err := startServer(context.TODO(), common.ModeRandom)
			Expect(err).NotTo(HaveOccurred())

			status, body := postJSON(client, "/detokenize", reqBody)
			Expect(status).To(Equal(expectedStatus), string(body))
			Expect(string(body)).To(ContainSubstring(expectedBody))
		},
		Entry("rejects a request without tokens", `{}`,
			http.StatusBadRequest, "tokens"),
		Entry("rejects null tokens", `{"tokens":null}`,
			http.StatusBadRequest, "tokens"),
		Entry("rejects a negative token id", `{"tokens":[-1]}`,
			http.StatusBadRequest, "Failed to read and parse detokenize request body"),
		Entry("rejects a token id that is not an integer", `{"tokens":[1.5]}`,
			http.StatusBadRequest, "Failed to read and parse detokenize request body"),
		Entry("decodes an empty token list", `{"tokens":[]}`,
			http.StatusOK, `"prompt":""`),
	)

	DescribeTable("model validation",
		func(reqBody string, expectedStatus int, expectedMsg string) {
			client, err := startServer(context.TODO(), common.ModeRandom)
			Expect(err).NotTo(HaveOccurred())

			status, body := postJSON(client, "/detokenize", reqBody)
			Expect(status).To(Equal(expectedStatus), string(body))
			Expect(string(body)).To(ContainSubstring(expectedMsg))
		},
		Entry("rejects an unknown model", `{"tokens":[1],"model":"unknown-model"}`,
			http.StatusNotFound, "The model `unknown-model` does not exist."),
		Entry("accepts a request without a model", `{"tokens":[1]}`,
			http.StatusOK, `"prompt":`),
	)
}))
