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
	"fmt"
	"hash/fnv"
	"net/http"
	"strings"
	"sync"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = Describe("Encoder cache", withEngine(vllmEngine, func() {
	// An image has 16 placeholder tokens in the simulated layout.
	const encodeTime = 16 * 30 * time.Millisecond

	args := func(extra ...string) []string {
		return append([]string{"cmd", "--model", common.TestModelName, "--encode-time-per-token", "30ms"}, extra...)
	}
	send := func(client *http.Client, path, body string) time.Duration {
		start := time.Now()
		status, respBody := postMessagesRoute(client, path, body)
		Expect(status).To(Equal(http.StatusOK), string(respBody))
		return time.Since(start)
	}
	chat := func(n int, urls ...string) string {
		blocks := make([]string, len(urls))
		for i, url := range urls {
			blocks[i] = fmt.Sprintf(`{"type":"image_url","image_url":{"url":"%s"}}`, url)
		}
		return fmt.Sprintf(`{"model":"%s","max_tokens":1,"n":%d,"messages":[{"role":"user","content":[%s]}]}`,
			common.TestModelName, n, strings.Join(blocks, ","))
	}
	chatPath := "/v1/chat/completions"

	padToken := func() uint32 {
		h := fnv.New32a()
		_, _ = h.Write([]byte("<|image_pad|>"))
		return h.Sum32()
	}

	DescribeTable("delays a new image and not a repeated one",
		func(path string, body func(image string) string) {
			client, err := startServerWithArgs(context.TODO(), args("--mm-encoder-only", "--encoder-cache-size", "1024"))
			Expect(err).NotTo(HaveOccurred())

			Expect(send(client, path, body("a"))).To(BeNumerically(">=", encodeTime))
			Expect(send(client, path, body("a"))).To(BeNumerically("<", encodeTime/2))
			Expect(send(client, path, body("b"))).To(BeNumerically(">=", encodeTime))
		},
		Entry("chat completions", chatPath, func(image string) string { return chat(1, "http://"+image) }),
		Entry("messages", "/v1/messages", func(image string) string {
			return fmt.Sprintf(`{"model":"%s","max_tokens":1,"messages":[{"role":"user","content":[
				{"type":"image","source":{"type":"url","url":"http://%s"}}]}]}`, common.TestModelName, image)
		}),
		Entry("responses", "/v1/responses", func(image string) string {
			return fmt.Sprintf(`{"model":"%s","max_output_tokens":1,"input":[{"role":"user","content":[
				{"type":"input_image","image_url":"http://%s"}]}]}`, common.TestModelName, image)
		}),
		Entry("generate with features", "/inference/v1/generate", func(image string) string {
			return fmt.Sprintf(`{"model":"%s","token_ids":[1],"features":{"mm_hashes":{"image":["%s"]},
				"mm_placeholders":{"image":[{"offset":0,"length":16}]}},"sampling_params":{"max_tokens":1}}`,
				common.TestModelName, image)
		}),
		Entry("generate with content_parts", "/inference/v1/generate", func(image string) string {
			return fmt.Sprintf(`{"model":"%s","token_ids":[%d],"content_parts":[{"type":"image_url","url":"http://%s"}],
				"sampling_params":{"max_tokens":1}}`, common.TestModelName, padToken(), image)
		}),
	)

	It("takes an image's size from the placeholders of a generate request", func() {
		client, err := startServerWithArgs(context.TODO(), args("--mm-encoder-only", "--encoder-cache-size", "1024"))
		Expect(err).NotTo(HaveOccurred())
		body := fmt.Sprintf(`{"model":"%s","token_ids":[1],"features":{"mm_hashes":{"image":["a"]},
			"mm_placeholders":{"image":[{"offset":0,"length":32}]}},"sampling_params":{"max_tokens":1}}`, common.TestModelName)
		Expect(send(client, "/inference/v1/generate", body)).To(BeNumerically(">=", 2*encodeTime))
	})

	It("treats the same URL at another position as another image", func() {
		client, err := startServerWithArgs(context.TODO(), args("--mm-encoder-only", "--encoder-cache-size", "1024"))
		Expect(err).NotTo(HaveOccurred())
		Expect(send(client, chatPath, chat(1, "http://a", "http://b"))).To(BeNumerically(">=", 2*encodeTime))
		Expect(send(client, chatPath, chat(1, "http://a", "http://b"))).To(BeNumerically("<", encodeTime/2))
		Expect(send(client, chatPath, chat(1, "http://b"))).To(BeNumerically(">=", encodeTime))
	})

	It("encodes an image once for all choices of a request and for concurrent requests", func() {
		client, err := startServerWithArgs(context.TODO(), args("--mm-encoder-only", "--encoder-cache-size", "1024"))
		Expect(err).NotTo(HaveOccurred())
		Expect(send(client, chatPath, chat(3, "http://a"))).To(And(BeNumerically(">=", encodeTime), BeNumerically("<", 2*encodeTime)))

		var wg sync.WaitGroup
		elapsed := make([]time.Duration, 2)
		for i := range elapsed {
			wg.Go(func() {
				defer GinkgoRecover()
				time.Sleep(time.Duration(i) * encodeTime / 4)
				elapsed[i] = send(client, chatPath, chat(1, "http://b"))
			})
		}
		wg.Wait()
		Expect(elapsed[0]).To(BeNumerically(">=", encodeTime))
		Expect(elapsed[1]).To(And(BeNumerically(">=", encodeTime/2), BeNumerically("<", encodeTime)))
	})

	It("encodes every image without a cache, and picks up a new encode time", func() {
		client, err := startServerWithArgs(context.TODO(), args("--mm-encoder-only"))
		Expect(err).NotTo(HaveOccurred())
		Expect(send(client, chatPath, chat(1, "http://a"))).To(BeNumerically(">=", encodeTime))
		Expect(send(client, chatPath, chat(1, "http://a"))).To(BeNumerically(">=", encodeTime))

		resp := postAdminConfig(client, `{"latencies":{"encode-time-per-token":"0ms"}}`)
		Expect(resp.Body.Close()).To(Succeed())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		Expect(send(client, chatPath, chat(1, "http://a"))).To(BeNumerically("<", encodeTime/2))

		resp = postAdminConfig(client, `{"encoder-cache-size":1024}`)
		Expect(resp.Body.Close()).To(Succeed())
		Expect(resp.StatusCode).To(Equal(http.StatusBadRequest))
	})

	It("has no effect outside encoder-only mode", func() {
		client, err := startServerWithArgs(context.TODO(), args("--encoder-cache-size", "1024"))
		Expect(err).NotTo(HaveOccurred())
		Expect(send(client, chatPath, chat(1, "http://a"))).To(BeNumerically("<", encodeTime/2))
	})

	It("counts the encode time as prefill time", func() {
		client, err := startServerWithArgs(context.TODO(), args("--mm-encoder-only", "--encoder-cache-size", "1024"))
		Expect(err).NotTo(HaveOccurred())
		send(client, chatPath, chat(1, "http://a"))
		send(client, chatPath, chat(1, "http://a"))
		eventuallyMetrics(client, func(g Gomega, metricsData string) {
			sum := findFloatMetric(strings.Split(metricsData, "\n"),
				getCountMetricPrefix(common.TestModelName, "vllm:request_prefill_time_seconds_sum"))
			g.Expect(sum).NotTo(BeNil())
			g.Expect(*sum).To(BeNumerically("~", encodeTime.Seconds(), 0.001))
		})
	})

	It("keeps a cache per data-parallel rank", func() {
		clients, err := startDataParallelServers(context.TODO(),
			args("--mm-encoder-only", "--encoder-cache-size", "1024", "--data-parallel-size", "2"))
		Expect(err).NotTo(HaveOccurred())
		Expect(send(clients[0], chatPath, chat(1, "http://a"))).To(BeNumerically(">=", encodeTime))
		Expect(send(clients[0], chatPath, chat(1, "http://a"))).To(BeNumerically("<", encodeTime/2))
		Expect(send(clients[1], chatPath, chat(1, "http://a"))).To(BeNumerically(">=", encodeTime))
	})
}))
