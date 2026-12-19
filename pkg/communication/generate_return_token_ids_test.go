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

package communication

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// generateTokenIDsWire decodes /inference/v1/generate responses and stream chunks
// without depending on PromptTokenIDs, MMPlaceholders, or MMHashes fields on the api structs.
type generateTokenIDsWire struct {
	PromptTokenIDs *[]uint32                          `json:"prompt_token_ids"`
	MMPlaceholders map[string][]api.RenderPlaceholder `json:"mm_placeholders"`
	MMHashes       map[string][]string                `json:"mm_hashes"`
	Choices        []struct {
		Index        int       `json:"index"`
		FinishReason *string   `json:"finish_reason"`
		TokenIDs     *[]uint32 `json:"token_ids"`
	} `json:"choices"`
	Usage *api.Usage `json:"usage"`
}

type generateRawChunk struct {
	raw  map[string]json.RawMessage
	wire generateTokenIDsWire
}

func newGenerateRequestCtx(body string) *fasthttp.RequestCtx {
	httpCtx := &fasthttp.RequestCtx{}
	httpCtx.Request.SetRequestURI("/inference/v1/generate")
	httpCtx.Request.Header.SetContentType("application/json")
	httpCtx.Request.SetBodyString(body)
	return httpCtx
}

func decodeGenerateRaw(data []byte) generateRawChunk {
	var raw map[string]json.RawMessage
	Expect(json.Unmarshal(data, &raw)).To(Succeed())
	var wire generateTokenIDsWire
	Expect(json.Unmarshal(data, &wire)).To(Succeed())
	return generateRawChunk{raw: raw, wire: wire}
}

func readGenerateStreamChunks(httpCtx *fasthttp.RequestCtx) []generateRawChunk {
	Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
	Expect(string(httpCtx.Response.Header.ContentType())).To(Equal("text/event-stream"))
	body, err := io.ReadAll(httpCtx.Response.BodyStream())
	Expect(err).NotTo(HaveOccurred())

	var chunks []generateRawChunk
	doneCount := 0
	for _, line := range strings.Split(string(body), "\n") {
		if !strings.HasPrefix(line, api.SSEDataPrefix) {
			continue
		}
		Expect(doneCount).To(Equal(0), "unexpected SSE data frame after [DONE]: %s", line)
		payload := strings.TrimSpace(strings.TrimPrefix(line, api.SSEDataPrefix))
		if payload == api.SSEDoneMarker {
			doneCount++
			continue
		}
		chunks = append(chunks, decodeGenerateRaw([]byte(payload)))
	}
	Expect(doneCount).To(Equal(1))
	return chunks
}

func collectGenerateStreamTokenIDs(chunks []generateRawChunk) []uint32 {
	ids := []uint32{}
	for _, chunk := range chunks {
		for _, choice := range chunk.wire.Choices {
			if choice.TokenIDs != nil {
				ids = append(ids, *choice.TokenIDs...)
			}
		}
	}
	return ids
}

func expectNullMMMetadata(res generateRawChunk) {
	Expect(res.raw).To(HaveKeyWithValue("mm_placeholders", json.RawMessage("null")))
	Expect(res.raw).To(HaveKeyWithValue("mm_hashes", json.RawMessage("null")))
}

func expectNoMMKeys(chunk generateRawChunk) {
	Expect(chunk.raw).NotTo(HaveKey("mm_placeholders"))
	Expect(chunk.raw).NotTo(HaveKey("mm_hashes"))
	Expect(chunk.wire.MMPlaceholders).To(BeNil())
	Expect(chunk.wire.MMHashes).To(BeNil())
}

func collapseRenderedMedia(expanded []uint32, feats *api.RenderMMFeatures) []byte {
	var placeholders []api.RenderPlaceholder
	for _, spans := range feats.MMPlaceholders {
		placeholders = append(placeholders, spans...)
	}
	slices.SortFunc(placeholders, func(a, b api.RenderPlaceholder) int { return a.Offset - b.Offset })

	collapsed := make([]uint32, 0, len(expanded))
	pos := 0
	for _, p := range placeholders {
		collapsed = append(collapsed, expanded[pos:p.Offset+1]...)
		pos = p.Offset + p.Length
	}
	collapsed = append(collapsed, expanded[pos:]...)
	Expect(len(collapsed)).To(BeNumerically("<", len(expanded)))

	collapsedJSON, err := json.Marshal(collapsed)
	Expect(err).NotTo(HaveOccurred())
	return collapsedJSON
}

func renderCollapsedImage(c *Communication) (expanded []uint32, collapsedJSON []byte, imageURL string, feats *api.RenderMMFeatures) {
	imageURL = "http://example.com/a.png"
	msgs := []api.Message{{Role: api.RoleUser, Content: api.ChatComplContent{Structured: []api.ChatComplContentBlock{
		{Type: "text", Text: "describe"},
		{Type: "image_url", ImageURL: &api.ChatComplURLBlock{Url: imageURL}},
	}}}}
	var err error
	expanded, _, feats, err = c.runtime.GetTokenizer().RenderMessages(msgs, api.RenderTools{}, api.MMPayloadNone)
	Expect(err).NotTo(HaveOccurred())
	return expanded, collapseRenderedMedia(expanded, feats), imageURL, feats
}

var _ = Describe("generate return_token_ids", func() {
	var c *Communication

	BeforeEach(func() {
		runningSim := newRunningSim(context.Background())
		DeferCleanup(func() {
			Eventually(runningSim.OpenRequests).Should(BeZero())
			runningSim.Stop()
		})
		c = New(klog.Background(), runningSim, &runningSim.Context)
		c.transport = fakeTransport{}
	})

	It("returns prompt_token_ids and keeps choices token_ids when non-streaming with return_token_ids true", func() {
		body := fmt.Sprintf(`{"model":%q,"token_ids":[1,2,3,4,5],"sampling_params":{"max_tokens":3},"return_token_ids":true}`,
			common.TestModelName)
		httpCtx := newGenerateRequestCtx(body)
		c.HandleGenerate(httpCtx)

		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
		res := decodeGenerateRaw(httpCtx.Response.Body())
		Expect(res.raw).To(HaveKey("prompt_token_ids"))
		Expect(res.wire.PromptTokenIDs).NotTo(BeNil())
		Expect(*res.wire.PromptTokenIDs).To(Equal([]uint32{1, 2, 3, 4, 5}))
		expectNullMMMetadata(res)
		Expect(res.wire.Choices).To(HaveLen(1))
		Expect(res.wire.Choices[0].TokenIDs).NotTo(BeNil())
		Expect(*res.wire.Choices[0].TokenIDs).To(Equal([]uint32{1, 2, 3}))
	})

	DescribeTable("returns prompt_token_ids as null and keeps choices token_ids when non-streaming without return_token_ids",
		func(extra string) {
			body := fmt.Sprintf(`{"model":%q,"token_ids":[1,2,3,4,5],"sampling_params":{"max_tokens":3}%s}`,
				common.TestModelName, extra)
			httpCtx := newGenerateRequestCtx(body)
			c.HandleGenerate(httpCtx)

			Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
			res := decodeGenerateRaw(httpCtx.Response.Body())
			Expect(res.raw).To(HaveKey("prompt_token_ids"))
			Expect(string(res.raw["prompt_token_ids"])).To(Equal("null"))
			Expect(res.wire.PromptTokenIDs).To(BeNil())
			expectNullMMMetadata(res)
			Expect(res.wire.Choices).To(HaveLen(1))
			Expect(res.wire.Choices[0].TokenIDs).NotTo(BeNil())
			Expect(*res.wire.Choices[0].TokenIDs).To(Equal([]uint32{1, 2, 3}))
		},
		Entry("omitted", ""),
		Entry("false", `,"return_token_ids":false`),
	)

	It("streams prompt_token_ids only on the first chunk when return_token_ids is true", func() {
		body := fmt.Sprintf(`{"model":%q,"token_ids":[1,2,3,4,5],"sampling_params":{"max_tokens":3},"stream":true,"stream_options":{"include_usage":true},"return_token_ids":true}`,
			common.TestModelName)
		httpCtx := newGenerateRequestCtx(body)
		c.HandleGenerate(httpCtx)

		chunks := readGenerateStreamChunks(httpCtx)
		Expect(chunks).To(HaveLen(4))
		Expect(chunks[0].raw).To(HaveKey("prompt_token_ids"))
		Expect(chunks[0].wire.PromptTokenIDs).NotTo(BeNil())
		Expect(*chunks[0].wire.PromptTokenIDs).To(Equal([]uint32{1, 2, 3, 4, 5}))
		expectNoMMKeys(chunks[0])
		Expect(chunks[0].wire.Choices).To(HaveLen(1))
		Expect(chunks[0].wire.Choices[0].TokenIDs).NotTo(BeNil())
		Expect(*chunks[0].wire.Choices[0].TokenIDs).NotTo(BeEmpty())

		for _, chunk := range chunks[1:] {
			Expect(chunk.raw).NotTo(HaveKey("prompt_token_ids"))
			Expect(chunk.wire.PromptTokenIDs).To(BeNil())
			expectNoMMKeys(chunk)
		}
		Expect(chunks[len(chunks)-1].wire.Usage).NotTo(BeNil())
		Expect(collectGenerateStreamTokenIDs(chunks)).To(Equal([]uint32{1, 2, 3}))
	})

	DescribeTable("omits prompt_token_ids and mm metadata from every stream chunk without return_token_ids",
		func(extra string) {
			body := fmt.Sprintf(`{"model":%q,"token_ids":[1,2,3,4,5],"sampling_params":{"max_tokens":3},"stream":true%s}`,
				common.TestModelName, extra)
			httpCtx := newGenerateRequestCtx(body)
			c.HandleGenerate(httpCtx)

			chunks := readGenerateStreamChunks(httpCtx)
			Expect(chunks).To(HaveLen(3))
			for _, chunk := range chunks {
				Expect(chunk.raw).NotTo(HaveKey("prompt_token_ids"))
				Expect(chunk.wire.PromptTokenIDs).To(BeNil())
				expectNoMMKeys(chunk)
			}
			Expect(collectGenerateStreamTokenIDs(chunks)).To(Equal([]uint32{1, 2, 3}))
		},
		Entry("omitted", ""),
		Entry("false", `,"return_token_ids":false`),
	)

	It("includes prompt_token_ids and finish_reason on a single-chunk stream", func() {
		body := fmt.Sprintf(`{"model":%q,"token_ids":[1,2,3,4,5],"sampling_params":{"max_tokens":1},"stream":true,"return_token_ids":true}`,
			common.TestModelName)
		httpCtx := newGenerateRequestCtx(body)
		c.HandleGenerate(httpCtx)

		chunks := readGenerateStreamChunks(httpCtx)
		Expect(chunks).To(HaveLen(1))
		Expect(chunks[0].raw).To(HaveKey("prompt_token_ids"))
		Expect(chunks[0].wire.PromptTokenIDs).NotTo(BeNil())
		Expect(*chunks[0].wire.PromptTokenIDs).To(Equal([]uint32{1, 2, 3, 4, 5}))
		expectNoMMKeys(chunks[0])
		Expect(chunks[0].wire.Choices).To(HaveLen(1))
		Expect(chunks[0].wire.Choices[0].FinishReason).NotTo(BeNil())
		Expect(*chunks[0].wire.Choices[0].FinishReason).To(Equal(common.LengthFinishReason))
		Expect(chunks[0].wire.Choices[0].TokenIDs).NotTo(BeNil())
		Expect(*chunks[0].wire.Choices[0].TokenIDs).To(Equal([]uint32{1}))
	})

	It("returns expanded prompt_token_ids, mm_placeholders, and mm_hashes for content_parts when non-streaming with return_token_ids true", func() {
		expanded, collapsedJSON, imageURL, feats := renderCollapsedImage(c)
		imageHash := feats.MMHashes["image"][0]

		nonStreamBody := fmt.Sprintf(`{"model":%q,"token_ids":%s,"content_parts":[{"type":"image_url","url":%q,"uuid":%q}],"sampling_params":{"max_tokens":2},"return_token_ids":true}`,
			common.TestModelName, collapsedJSON, imageURL, imageHash)
		nonStreamCtx := newGenerateRequestCtx(nonStreamBody)
		c.HandleGenerate(nonStreamCtx)
		Expect(nonStreamCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
		res := decodeGenerateRaw(nonStreamCtx.Response.Body())
		Expect(res.raw).To(HaveKey("prompt_token_ids"))
		Expect(res.wire.PromptTokenIDs).NotTo(BeNil())
		Expect(*res.wire.PromptTokenIDs).To(Equal(expanded))
		Expect(res.raw).To(HaveKey("mm_placeholders"))
		Expect(res.wire.MMPlaceholders).To(Equal(feats.MMPlaceholders))
		Expect(res.raw).To(HaveKey("mm_hashes"))
		Expect(res.wire.MMHashes).To(Equal(feats.MMHashes))
	})

	It("returns prompt_token_ids and mm metadata as null for content_parts when non-streaming with return_token_ids false", func() {
		_, collapsedJSON, imageURL, feats := renderCollapsedImage(c)
		imageHash := feats.MMHashes["image"][0]

		nonStreamBody := fmt.Sprintf(`{"model":%q,"token_ids":%s,"content_parts":[{"type":"image_url","url":%q,"uuid":%q}],"sampling_params":{"max_tokens":2},"return_token_ids":false}`,
			common.TestModelName, collapsedJSON, imageURL, imageHash)
		nonStreamCtx := newGenerateRequestCtx(nonStreamBody)
		c.HandleGenerate(nonStreamCtx)
		Expect(nonStreamCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
		res := decodeGenerateRaw(nonStreamCtx.Response.Body())
		Expect(res.raw).To(HaveKey("prompt_token_ids"))
		Expect(string(res.raw["prompt_token_ids"])).To(Equal("null"))
		Expect(res.wire.PromptTokenIDs).To(BeNil())
		expectNullMMMetadata(res)
	})

	It("streams expanded prompt_token_ids, mm_placeholders, and mm_hashes only on the first chunk for content_parts", func() {
		expanded, collapsedJSON, imageURL, feats := renderCollapsedImage(c)
		imageHash := feats.MMHashes["image"][0]

		streamBody := fmt.Sprintf(`{"model":%q,"token_ids":%s,"content_parts":[{"type":"image_url","url":%q,"uuid":%q}],"sampling_params":{"max_tokens":3},"stream":true,"stream_options":{"include_usage":true},"return_token_ids":true}`,
			common.TestModelName, collapsedJSON, imageURL, imageHash)
		streamCtx := newGenerateRequestCtx(streamBody)
		c.HandleGenerate(streamCtx)
		chunks := readGenerateStreamChunks(streamCtx)
		Expect(chunks).To(HaveLen(4))
		Expect(chunks[0].raw).To(HaveKey("prompt_token_ids"))
		Expect(chunks[0].wire.PromptTokenIDs).NotTo(BeNil())
		Expect(*chunks[0].wire.PromptTokenIDs).To(Equal(expanded))
		Expect(chunks[0].raw).To(HaveKey("mm_placeholders"))
		Expect(chunks[0].wire.MMPlaceholders).To(Equal(feats.MMPlaceholders))
		Expect(chunks[0].raw).To(HaveKey("mm_hashes"))
		Expect(chunks[0].wire.MMHashes).To(Equal(feats.MMHashes))
		for _, chunk := range chunks[1:] {
			Expect(chunk.raw).NotTo(HaveKey("prompt_token_ids"))
			Expect(chunk.wire.PromptTokenIDs).To(BeNil())
			expectNoMMKeys(chunk)
		}
		Expect(chunks[len(chunks)-1].wire.Usage).NotTo(BeNil())
	})

	It("omits prompt_token_ids and mm metadata from every stream chunk for content_parts when return_token_ids is false", func() {
		_, collapsedJSON, imageURL, feats := renderCollapsedImage(c)
		imageHash := feats.MMHashes["image"][0]

		streamBody := fmt.Sprintf(`{"model":%q,"token_ids":%s,"content_parts":[{"type":"image_url","url":%q,"uuid":%q}],"sampling_params":{"max_tokens":3},"stream":true,"return_token_ids":false}`,
			common.TestModelName, collapsedJSON, imageURL, imageHash)
		streamCtx := newGenerateRequestCtx(streamBody)
		c.HandleGenerate(streamCtx)
		chunks := readGenerateStreamChunks(streamCtx)
		Expect(chunks).To(HaveLen(3))
		for _, chunk := range chunks {
			Expect(chunk.raw).NotTo(HaveKey("prompt_token_ids"))
			Expect(chunk.wire.PromptTokenIDs).To(BeNil())
			expectNoMMKeys(chunk)
		}
	})

	It("returns ordered mm_placeholders and mm_hashes for multiple content_parts when non-streaming and streaming", func() {
		const (
			imageA = "http://example.com/a.png"
			audioB = "http://example.com/b.wav"
			imageC = "http://example.com/c.png"
		)
		msgs := []api.Message{{Role: api.RoleUser, Content: api.ChatComplContent{Structured: []api.ChatComplContentBlock{
			{Type: "text", Text: "compare"},
			{Type: "image_url", ImageURL: &api.ChatComplURLBlock{Url: imageA}},
			{Type: "audio_url", AudioURL: &api.ChatComplURLBlock{Url: audioB}},
			{Type: "image_url", ImageURL: &api.ChatComplURLBlock{Url: imageC}},
		}}}}
		expanded, _, feats, err := c.runtime.GetTokenizer().RenderMessages(msgs, api.RenderTools{}, api.MMPayloadNone)
		Expect(err).NotTo(HaveOccurred())
		collapsedJSON := collapseRenderedMedia(expanded, feats)
		contentParts := fmt.Sprintf(
			`[{"type":"image_url","url":%q,"uuid":%q},{"type":"audio_url","url":%q,"uuid":%q},{"type":"image_url","url":%q,"uuid":%q}]`,
			imageA, feats.MMHashes["image"][0],
			audioB, feats.MMHashes["audio"][0],
			imageC, feats.MMHashes["image"][1],
		)

		nonStreamBody := fmt.Sprintf(`{"model":%q,"token_ids":%s,"content_parts":%s,"sampling_params":{"max_tokens":2},"return_token_ids":true}`,
			common.TestModelName, collapsedJSON, contentParts)
		nonStreamCtx := newGenerateRequestCtx(nonStreamBody)
		c.HandleGenerate(nonStreamCtx)
		Expect(nonStreamCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
		res := decodeGenerateRaw(nonStreamCtx.Response.Body())
		Expect(res.raw).To(HaveKey("prompt_token_ids"))
		Expect(res.wire.PromptTokenIDs).NotTo(BeNil())
		Expect(*res.wire.PromptTokenIDs).To(Equal(expanded))
		Expect(res.wire.MMPlaceholders).To(Equal(feats.MMPlaceholders))
		Expect(res.wire.MMPlaceholders["image"]).To(HaveLen(2))
		Expect(res.wire.MMPlaceholders["audio"]).To(HaveLen(1))
		Expect(res.wire.MMPlaceholders["image"][0].Offset + res.wire.MMPlaceholders["image"][0].Length).To(
			BeNumerically("<=", res.wire.MMPlaceholders["audio"][0].Offset))
		Expect(res.wire.MMPlaceholders["audio"][0].Offset + res.wire.MMPlaceholders["audio"][0].Length).To(
			BeNumerically("<=", res.wire.MMPlaceholders["image"][1].Offset))
		Expect(res.wire.MMHashes).To(Equal(feats.MMHashes))

		streamBody := fmt.Sprintf(`{"model":%q,"token_ids":%s,"content_parts":%s,"sampling_params":{"max_tokens":2},"stream":true,"return_token_ids":true}`,
			common.TestModelName, collapsedJSON, contentParts)
		streamCtx := newGenerateRequestCtx(streamBody)
		c.HandleGenerate(streamCtx)
		chunks := readGenerateStreamChunks(streamCtx)
		Expect(chunks).To(HaveLen(2))
		Expect(chunks[0].wire.PromptTokenIDs).NotTo(BeNil())
		Expect(*chunks[0].wire.PromptTokenIDs).To(Equal(expanded))
		Expect(chunks[0].wire.MMPlaceholders).To(Equal(feats.MMPlaceholders))
		Expect(chunks[0].wire.MMHashes).To(Equal(feats.MMHashes))
		Expect(chunks[1].raw).NotTo(HaveKey("prompt_token_ids"))
		Expect(chunks[1].wire.PromptTokenIDs).To(BeNil())
		expectNoMMKeys(chunks[1])
	})
})
