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
	"io"
	"maps"
	"net/http"
	"strings"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

const (
	kvLeaseExpiryField = "remote_blocks_expiry_unix_ms"
	// A lease this short has run out by the time a decode request can carry it.
	expiredLease = "1ns"
	liveLease    = "1h"
)

// kvLeaseRoute is a route that returns and accepts kv_transfer_params.
type kvLeaseRoute struct {
	path string
	body map[string]any
}

var (
	kvLeaseChat = kvLeaseRoute{"/v1/chat/completions", map[string]any{
		"model": common.TestModelName, "messages": []map[string]any{{"role": "user", "content": testUserMessage}}}}
	kvLeaseText = kvLeaseRoute{"/v1/completions", map[string]any{
		"model": common.TestModelName, "prompt": testUserMessage}}
	kvLeaseResponses = kvLeaseRoute{"/v1/responses", map[string]any{
		"model": common.TestModelName, "input": testUserMessage}}
	kvLeaseMessages = kvLeaseRoute{"/v1/messages", map[string]any{
		"model": common.TestModelName, "max_tokens": 100,
		"messages": []map[string]any{{"role": "user", "content": testUserMessage}}}}
	kvLeaseGenerate = kvLeaseRoute{"/inference/v1/generate", map[string]any{
		"model": common.TestModelName, "token_ids": []int{1, 2, 3, 4}, "sampling_params": map[string]any{"max_tokens": 4}}}
)

func (r kvLeaseRoute) post(client *http.Client, stream bool, kvParams map[string]any) (int, string) {
	body := maps.Clone(r.body)
	if stream {
		body["stream"] = true
	}
	if kvParams != nil {
		body["kv_transfer_params"] = kvParams
	}
	data, err := json.Marshal(body)
	Expect(err).NotTo(HaveOccurred())
	resp, err := client.Post("http://localhost"+r.path, "application/json", strings.NewReader(string(data)))
	Expect(err).NotTo(HaveOccurred())
	defer resp.Body.Close() //nolint:errcheck
	respBody, err := io.ReadAll(resp.Body)
	Expect(err).NotTo(HaveOccurred())
	return resp.StatusCode, string(respBody)
}

// prefill returns the kv_transfer_params of a prefill response, decoded into a
// map as a router that forwards them does.
func (r kvLeaseRoute) prefill(client *http.Client) map[string]any {
	status, body := r.post(client, false, map[string]any{"do_remote_decode": true})
	Expect(status).To(Equal(http.StatusOK), body)
	var resp struct {
		KVParams map[string]any `json:"kv_transfer_params"`
	}
	Expect(json.Unmarshal([]byte(body), &resp)).To(Succeed())
	Expect(resp.KVParams).NotTo(BeEmpty())
	return resp.KVParams
}

// generated returns the generated text of body, or its token ids on
// /inference/v1/generate, which has no text.
func (r kvLeaseRoute) generated(stream bool, body string) string {
	var out strings.Builder
	collect := func(data string) {
		var chunk struct {
			Choices []struct {
				Text     string `json:"text"`
				TokenIDs []int  `json:"token_ids"`
				Message  struct {
					Content string `json:"content"`
				} `json:"message"`
				Delta struct {
					Content string `json:"content"`
				} `json:"delta"`
			} `json:"choices"`
			Output []struct {
				Content []struct {
					Text string `json:"text"`
				} `json:"content"`
			} `json:"output"`
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
			Type  string          `json:"type"`
			Delta json.RawMessage `json:"delta"`
		}
		Expect(json.Unmarshal([]byte(data), &chunk)).To(Succeed(), data)
		for _, c := range chunk.Choices {
			out.WriteString(c.Text + c.Message.Content + c.Delta.Content)
			if len(c.TokenIDs) > 0 {
				ids, err := json.Marshal(c.TokenIDs)
				Expect(err).NotTo(HaveOccurred())
				out.Write(ids)
			}
		}
		for _, o := range chunk.Output {
			for _, c := range o.Content {
				out.WriteString(c.Text)
			}
		}
		for _, c := range chunk.Content {
			out.WriteString(c.Text)
		}
		switch chunk.Type {
		case "response.output_text.delta":
			var delta string
			Expect(json.Unmarshal(chunk.Delta, &delta)).To(Succeed())
			out.WriteString(delta)
		case "content_block_delta":
			var delta struct {
				Text string `json:"text"`
			}
			Expect(json.Unmarshal(chunk.Delta, &delta)).To(Succeed())
			out.WriteString(delta.Text)
		}
	}
	if !stream {
		collect(body)
		return out.String()
	}
	for line := range strings.SplitSeq(body, "\n") {
		if data, ok := strings.CutPrefix(line, "data: "); ok && data != "[DONE]" {
			collect(data)
		}
	}
	return out.String()
}

var _ = Describe("KV lease", withEngine(vllmEngine, func() {
	startLeaseServer := func(extraArgs ...string) *http.Client {
		client, err := startServerWithArgs(context.Background(),
			append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}, extraArgs...))
		Expect(err).NotTo(HaveOccurred())
		return client
	}

	forEachRoute := func(description string, check func(route kvLeaseRoute, stream bool)) {
		routes := []kvLeaseRoute{kvLeaseChat, kvLeaseText, kvLeaseResponses, kvLeaseMessages, kvLeaseGenerate}
		args := make([]any, 0, 1+2*len(routes))
		args = append(args, check)
		for _, route := range routes {
			args = append(args, Entry(route.path, route, false), Entry(route.path+" streaming", route, true))
		}
		DescribeTable(description, args...)
	}

	DescribeTable("a prefill reports when its lease runs out",
		func(route kvLeaseRoute) {
			client := startLeaseServer("--kv-lease-duration", liveLease)
			before := time.Now()
			expiry, ok := route.prefill(client)[kvLeaseExpiryField].(float64)
			Expect(ok).To(BeTrue())
			Expect(time.UnixMilli(int64(expiry))).To(BeTemporally("~", before.Add(time.Hour), time.Minute))
		},
		Entry(kvLeaseChat.path, kvLeaseChat),
		Entry(kvLeaseText.path, kvLeaseText),
		Entry(kvLeaseResponses.path, kvLeaseResponses),
		Entry(kvLeaseMessages.path, kvLeaseMessages),
		Entry(kvLeaseGenerate.path, kvLeaseGenerate),
	)

	forEachRoute("without a lease the record has no expiry and is always usable", func(route kvLeaseRoute, stream bool) {
		client := startLeaseServer()
		params := route.prefill(client)
		Expect(params).NotTo(HaveKey(kvLeaseExpiryField))

		_, plain := route.post(client, stream, nil)
		status, body := route.post(client, stream, params)
		Expect(status).To(Equal(http.StatusOK), body)
		Expect(route.generated(stream, body)).To(Equal(route.generated(stream, plain)))
	})

	forEachRoute("a decode inside the lease is unaffected", func(route kvLeaseRoute, stream bool) {
		params := route.prefill(startLeaseServer("--kv-lease-duration", liveLease))
		decode := startLeaseServer("--kv-lease-expired-policy", common.KVLeaseExpiredPolicyCorrupt)

		_, plain := route.post(decode, stream, nil)
		status, body := route.post(decode, stream, params)
		Expect(status).To(Equal(http.StatusOK), body)
		Expect(route.generated(stream, plain)).NotTo(BeEmpty())
		Expect(route.generated(stream, body)).To(Equal(route.generated(stream, plain)))
	})

	forEachRoute("fail answers an expired decode with an internal error", func(route kvLeaseRoute, stream bool) {
		params := route.prefill(startLeaseServer("--kv-lease-duration", expiredLease))
		status, body := route.post(startLeaseServer(), stream, params)
		Expect(body).To(ContainSubstring(`"message":"Internal server error"`))
		if !stream {
			Expect(status).To(Equal(http.StatusInternalServerError))
			return
		}
		// The response has started when the request fails, so the error is in the stream.
		Expect(status).To(Equal(http.StatusOK))
		Expect(route.generated(stream, body)).To(BeEmpty())
	})

	forEachRoute("corrupt answers an expired decode with other tokens", func(route kvLeaseRoute, stream bool) {
		params := route.prefill(startLeaseServer("--kv-lease-duration", expiredLease))
		decode := startLeaseServer("--kv-lease-expired-policy", common.KVLeaseExpiredPolicyCorrupt)

		_, plain := route.post(decode, stream, nil)
		status, body := route.post(decode, stream, params)
		Expect(status).To(Equal(http.StatusOK), body)
		corrupted := route.generated(stream, body)
		Expect(corrupted).NotTo(BeEmpty())
		Expect(corrupted).NotTo(Equal(route.generated(stream, plain)))
		if route.path != kvLeaseGenerate.path {
			Expect(strings.Trim(corrupted, "!")).To(BeEmpty())
		}

		_, again := route.post(decode, stream, params)
		Expect(route.generated(stream, again)).To(Equal(corrupted))
	})

	It("ends an expired chat stream the way vLLM does", func() {
		params := kvLeaseChat.prefill(startLeaseServer("--kv-lease-duration", expiredLease))
		_, body := kvLeaseChat.post(startLeaseServer(), true, params)
		Expect(body).To(HaveSuffix(
			`data: {"error":{"message":"Internal server error","type":"InternalServerError","param":null,"code":500}}` +
				"\n\ndata: [DONE]\n\n"))
	})
}))
