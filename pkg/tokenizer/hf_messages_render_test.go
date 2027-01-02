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

package tokenizer

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

var _ = Describe("HF tokenizer RenderAnthropicMessages", func() {
	const anthropicBody = `{"model":"lora-1","max_tokens":5,"system":"S",` +
		`"messages":[{"role":"user","content":"Hi there"},{"role":"system","content":"inline"}]}`

	var (
		srv     *httptest.Server
		paths   []string
		body    []byte
		status  int
		version string
		hft     *HFTokenizer
		req     AnthropicRequest
	)

	BeforeEach(func() {
		paths = nil
		status = http.StatusOK
		version = "0.34.0"
		req = AnthropicRequest{
			Body:     []byte(anthropicBody),
			Messages: []api.Message{{Role: "user", Content: api.ChatComplContent{Raw: "Hi there"}}},
		}
		srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/version" {
				_, _ = w.Write([]byte(`{"version":"` + version + `"}`))
				return
			}
			paths = append(paths, r.URL.Path)
			body, _ = io.ReadAll(r.Body)
			w.WriteHeader(status)
			if status != http.StatusOK {
				_, _ = w.Write([]byte(`{"error":{"message":"bad"}}`))
				return
			}
			switch r.URL.Path {
			case "/v1/messages/render":
				_, _ = w.Write([]byte(`{"token_ids":[8,9],"features":{"mm_hashes":{"image":["h"]}}}`))
			default:
				_, _ = w.Write([]byte(`{"token_ids":[5,6,7]}`))
			}
		}))
		DeferCleanup(srv.Close)
		var err error
		hft, err = NewHFTokenizer(context.Background(), klog.Background(), srv.URL, "base-model",
			5*time.Second, 5*time.Second)
		Expect(err).NotTo(HaveOccurred())
	})

	It("posts the client's body to /v1/messages/render with the base model", func() {
		tokens, strs, features, err := hft.RenderAnthropicMessages(req, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(paths).To(Equal([]string{"/v1/messages/render"}))
		Expect(body).To(MatchJSON(`{"model":"base-model","max_tokens":5,"system":"S",` +
			`"messages":[{"role":"user","content":"Hi there"},{"role":"system","content":"inline"}]}`))
		Expect(tokens).To(Equal([]uint32{8, 9}))
		Expect(strs).To(Equal([]string{"user", ": Hi there"}))
		Expect(features.MMHashes).To(Equal(map[string][]string{"image": {"h"}}))
	})

	It("sends a count_tokens body with only the fields vLLM's count_tokens reads", func() {
		req.CountTokens = true
		req.Body = []byte(`{"model":"m","max_tokens":10000000,"temperature":5,"stream":true,"system":"S",` +
			`"tools":[],"tool_choice":{"type":"auto"},"output_config":{},"chat_template_kwargs":{"k":1},` +
			`"messages":[{"role":"user","content":"Hi"}]}`)
		_, _, _, err := hft.RenderAnthropicMessages(req, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(body).To(MatchJSON(`{"model":"base-model","max_tokens":1,"system":"S",` +
			`"tools":[],"tool_choice":{"type":"auto"},"output_config":{},"chat_template_kwargs":{"k":1},` +
			`"messages":[{"role":"user","content":"Hi"}]}`))
	})

	DescribeTable("gives a count_tokens body a max_tokens above its thinking budget",
		func(thinking string, expectedThinking string, expectedMaxTokens string) {
			req.CountTokens = true
			req.Body = []byte(`{"model":"m","thinking":` + thinking + `,"messages":[]}`)
			_, _, _, err := hft.RenderAnthropicMessages(req, "")
			Expect(err).NotTo(HaveOccurred())
			Expect(body).To(MatchJSON(`{"model":"base-model","max_tokens":` + expectedMaxTokens +
				`,"thinking":` + expectedThinking + `,"messages":[]}`))
		},
		Entry("enabled", `{"type":"enabled","budget_tokens":32000,"display":"omitted"}`,
			`{"type":"enabled","budget_tokens":1024,"display":"omitted"}`, "1025"),
		Entry("enabled with a budget vLLM rejects", `{"type":"enabled","budget_tokens":500}`,
			`{"type":"enabled","budget_tokens":500}`, "1"),
		Entry("disabled", `{"type":"disabled"}`, `{"type":"disabled"}`, "1"),
	)

	DescribeTable("sends only the resolved mm_payload",
		func(clientFields string, mmPayload string, expected string) {
			req.Body = []byte(`{"model":"m","max_tokens":5,"messages":[]` + clientFields + `}`)
			_, _, _, err := hft.RenderAnthropicMessages(req, mmPayload)
			Expect(err).NotTo(HaveOccurred())
			Expect(body).To(MatchJSON(`{"model":"base-model","max_tokens":5,"messages":[]` + expected + `}`))
		},
		Entry("none resolved", ``, api.MMPayloadNone, `,"mm_payload":"none"`),
		Entry("client fields without a resolved value", `,"mm_payload":"none","return_mm_kwargs":false`, "", ``),
		Entry("client alias replaced by the resolved value", `,"return_mm_kwargs":false`, api.MMPayloadNone, `,"mm_payload":"none"`),
	)

	DescribeTable("leaves the forwarded prompt ids out",
		func(kv string, expected string) {
			req.Body = []byte(`{"model":"m","max_tokens":5,"messages":[],"kv_transfer_params":` + kv + `}`)
			_, _, _, err := hft.RenderAnthropicMessages(req, "")
			Expect(err).NotTo(HaveOccurred())
			Expect(body).To(MatchJSON(`{"model":"base-model","max_tokens":5,"messages":[],"kv_transfer_params":` +
				expected + `}`))
		},
		Entry("alone", `{"prompt_token_ids":[1,2]}`, `{}`),
		Entry("malformed", `{"prompt_token_ids":5}`, `{}`),
		Entry("next to other fields", `{"do_remote_decode":true,"prompt_token_ids":[1,2]}`, `{"do_remote_decode":true}`),
		Entry("absent", `{"do_remote_decode":true}`, `{"do_remote_decode":true}`),
		Entry("null kv_transfer_params", `null`, `null`),
	)

	It("returns the render service's error status", func() {
		status = http.StatusBadRequest
		_, _, _, err := hft.RenderAnthropicMessages(req, "")
		var statusErr *RenderStatusError
		Expect(errors.As(err, &statusErr)).To(BeTrue())
		Expect(statusErr.StatusCode).To(Equal(http.StatusBadRequest))
	})

	It("renders the chat conversion when the render service is older than v0.29.0", func() {
		version = "0.28.0"
		tokens, _, _, err := hft.RenderAnthropicMessages(req, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(paths).To(Equal([]string{"/v1/chat/completions/render"}))
		Expect(body).To(MatchJSON(`{"model":"base-model","messages":[{"role":"user","content":"Hi there"}]}`))
		Expect(tokens).To(Equal([]uint32{5, 6, 7}))
	})
})

var _ = Describe("Simple tokenizer RenderAnthropicMessages", func() {
	It("renders the chat conversion like RenderMessages", func() {
		st := NewSimpleTokenizer()
		messages := []api.Message{{Role: "user", Content: api.ChatComplContent{Raw: "This is a test"}}}
		tokens, strs, _, err := st.RenderAnthropicMessages(AnthropicRequest{Body: []byte(`{}`), Messages: messages}, "")
		Expect(err).NotTo(HaveOccurred())
		wantTokens, wantStrs, _, err := st.RenderMessages(messages, api.RenderTools{}, "")
		Expect(err).NotTo(HaveOccurred())
		Expect(tokens).To(Equal(wantTokens))
		Expect(strs).To(Equal(wantStrs))
	})
})
