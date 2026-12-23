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

package endpoint

import (
	"encoding/json"
	"testing"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// forwardedPromptFormatMessage is vLLM 0.35's message, captured from a real response.
const forwardedPromptFormatMessage = "`kv_transfer_params['prompt_token_ids']` must be a non-empty list of " +
	"non-negative integers. (parameter=kv_transfer_params.prompt_token_ids)"

var _ = Describe("forwarded prompt token ids", func() {
	DescribeTable("should accept a non-empty list of non-negative integers",
		func(raw string, expected []uint32) {
			ids, err := parseForwardedPromptTokenIDs(json.RawMessage(raw))
			Expect(err).To(BeNil())
			Expect(ids).To(Equal(expected))
		},
		Entry("one id", `[7]`, []uint32{7}),
		Entry("several ids", `[151644, 872, 198]`, []uint32{151644, 872, 198}),
		Entry("zero and minus zero", `[0, -0]`, []uint32{0, 0}),
		Entry("the largest token id", `[4294967295]`, []uint32{4294967295}),
		Entry("minus zero between other ids", `[1, -0, 4294967295]`, []uint32{1, 0, 4294967295}),
	)

	DescribeTable("should reject anything else as vLLM does",
		func(raw string) {
			_, err := parseForwardedPromptTokenIDs(json.RawMessage(raw))
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(400))
			Expect(err.Message).To(Equal(forwardedPromptFormatMessage))
			Expect(err.Param).To(HaveValue(Equal("kv_transfer_params.prompt_token_ids")))
		},
		Entry("an empty list", `[]`),
		Entry("a negative id", `[1, -1]`),
		Entry("a negative id beyond 64 bits", `[-18446744073709551616]`),
		Entry("a string", `["a"]`),
		Entry("a boolean", `[true]`),
		Entry("null in the list", `[null]`),
		Entry("a float", `[1.0]`),
		Entry("a float after an id too large", `[4294967296, 1.0]`),
		Entry("an exponent", `[1e3]`),
		Entry("a nested list", `[[1]]`),
		Entry("a number", `5`),
		Entry("an object", `{"a": 1}`),
	)

	DescribeTable("should reject an id too large for a token id, naming the largest",
		func(raw string, largest string) {
			_, err := parseForwardedPromptTokenIDs(json.RawMessage(raw))
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(400))
			Expect(err.Message).To(Equal(
				"Token id " + largest + " is out of vocabulary (parameter=kv_transfer_params.prompt_token_ids)"))
			Expect(err.Param).To(HaveValue(Equal("kv_transfer_params.prompt_token_ids")))
		},
		Entry("several too large", `[1, 4294967296, 99999999999, 10000000000]`, "99999999999"),
		Entry("the smallest too large, then minus zero", `[4294967296, -0]`, "4294967296"),
		Entry("either side of 64 bits", `[18446744073709551616, 18446744073709551615]`, "18446744073709551616"),
	)

	It("should check the format of every id before the range", func() {
		_, err := parseForwardedPromptTokenIDs(json.RawMessage(`[4294967296, -1]`))
		Expect(err).NotTo(BeNil())
		Expect(err.Message).To(Equal(forwardedPromptFormatMessage))
	})

	Describe("reading a body", func() {
		read := func(fields string) forwardedPrompt {
			return readForwardedPrompt([]byte(`{"model": "m", "messages": [{"role": "user", "content": "hi"}]` + fields + `}`))
		}

		It("should read the ids as received", func() {
			Expect(read(`, "kv_transfer_params": {"do_remote_decode": false, "prompt_token_ids": [1, 2]}`)).
				To(Equal(forwardedPrompt{ids: json.RawMessage(`[1, 2]`)}))
		})

		It("should read a chat completion's ids only when they are used", func() {
			body := []byte(`{"model": "m", "messages": [{"role": "user", "content": "hi"}], ` +
				`"kv_transfer_params": {"prompt_token_ids": [1, 2]}}`)
			var unused ChatCompletionsRequest
			Expect(unused.Unmarshal(body)).To(Succeed())
			Expect(unused.forwardedPrompt.ids).To(BeNil())

			var used ChatCompletionsRequest
			used.SetUsesForwardedPromptTokenIDs(true)
			Expect(used.Unmarshal(body)).To(Succeed())
			Expect(used.forwardedPrompt.ids).To(Equal(json.RawMessage(`[1, 2]`)))
		})

		DescribeTable("should read no ids",
			func(fields string) {
				Expect(read(fields).ids).To(BeNil())
			},
			Entry("without kv_transfer_params", ``),
			Entry("with null kv_transfer_params", `, "kv_transfer_params": null`),
			Entry("with null ids", `, "kv_transfer_params": {"prompt_token_ids": null}`),
			// vLLM matches keys exactly, unlike encoding/json.
			Entry("with the key in another case", `, "kv_transfer_params": {"PROMPT_TOKEN_IDS": [1, 2]}`),
		)

		DescribeTable("should mark the ids ignored when the request asks for the rendered prompt",
			func(fields string, ignored bool) {
				Expect(read(`, "kv_transfer_params": {"prompt_token_ids": [1]}` + fields).ignored).To(Equal(ignored))
			},
			Entry("echo true", `, "echo": true`, true),
			Entry("echo 1, a Pydantic true", `, "echo": 1`, true),
			Entry("echo \"yes\", a Pydantic true", `, "echo": "yes"`, true),
			Entry("return_prompt_text true", `, "return_prompt_text": true`, true),
			Entry("echo false", `, "echo": false`, false),
			Entry("echo null", `, "echo": null`, false),
			Entry("echo in another case", `, "Echo": true`, false),
		)
	})

	DescribeTable("should tell media apart from text as vLLM does",
		func(parts string, expected bool) {
			messages := `[{"role": "system", "content": "be brief"}, {"role": "user", "content": ` + parts + `}]`
			Expect(hasNonTextContent(json.RawMessage(messages))).To(Equal(expected))
		},
		Entry("string content", `"hi"`, false),
		Entry("null content", `null`, false),
		Entry("text parts", `[{"type": "text", "text": "hi"}, {"type": "refusal", "refusal": "no"}]`, false),
		Entry("a part without a type", `[{"text": "hi"}]`, false),
		Entry("an image", `[{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "u"}}]`, true),
		Entry("an audio input", `[{"type": "input_audio", "input_audio": {"data": "d", "format": "wav"}}]`, true),
		Entry("image embeds", `[{"type": "image_embeds", "image_embeds": "abc"}]`, true),
		Entry("an unknown part type", `[{"type": "file"}]`, true),
		Entry("an empty type", `[{"type": "", "text": "hi"}]`, true),
		Entry("a null type", `[{"type": null, "text": "hi"}]`, true),
		Entry("a media key under a text type", `[{"type": "text", "text": "hi", "image_embeds": "abc"}]`, true),
		Entry("a null media key", `[{"type": "text", "text": "hi", "image_url": null}]`, true),
	)
})

func BenchmarkParseForwardedPromptTokenIDs(b *testing.B) {
	consecutive := func(first uint64) json.RawMessage {
		ids := make([]uint64, 4096)
		for i := range ids {
			ids[i] = first + uint64(i)
		}
		raw, err := json.Marshal(ids)
		if err != nil {
			b.Fatal(err)
		}
		return raw
	}
	valid := consecutive(100000)
	tooLarge := consecutive(4294967296)

	b.Run("valid", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			if _, err := parseForwardedPromptTokenIDs(valid); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("too_large", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			if _, err := parseForwardedPromptTokenIDs(tooLarge); err == nil {
				b.Fatal("expected an out of vocabulary error")
			}
		}
	})
}
