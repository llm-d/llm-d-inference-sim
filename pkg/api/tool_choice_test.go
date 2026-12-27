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

package api

import (
	"encoding/json"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("ToolChoice UnmarshalJSON", func() {
	It("treats JSON null as an unset tool_choice in ChatCompletionsRequest", func() {
		var req ChatCompletionsRequest
		body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":null}`)
		Expect(json.Unmarshal(body, &req)).To(Succeed())
		Expect(req.ToolChoice).To(Equal(ToolChoice{}))
	})

	It("treats JSON null as an unset tool_choice in ResponsesRequest", func() {
		var req ResponsesRequest
		body := []byte(`{"model":"m","input":"hi","tool_choice":null}`)
		Expect(json.Unmarshal(body, &req)).To(Succeed())
		Expect(req.ToolChoice).To(Equal(ToolChoice{}))
	})

	It("clears previous state when unmarshaling null or a new variant into a reused ToolChoice", func() {
		tc := NewToolChoiceFunction("get_weather")
		Expect(json.Unmarshal([]byte(`null`), &tc)).To(Succeed())
		Expect(tc).To(Equal(ToolChoice{}))

		tc = NewToolChoiceFunction("get_weather")
		Expect(json.Unmarshal([]byte(`"auto"`), &tc)).To(Succeed())
		Expect(tc.OfFunctionToolChoice).To(BeNil())
		Expect(tc.OfAuto.Value).To(Equal("auto"))

		for _, body := range []string{
			`{"type":"custom","custom":{"name":"grammar"}}`,
			`{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[{"type":"function","name":"get_weather"}]}}`,
		} {
			var fresh ToolChoice
			Expect(json.Unmarshal([]byte(body), &fresh)).To(Succeed())

			// Start from a flat Responses API function so flatFunction is set.
			var reused ToolChoice
			Expect(json.Unmarshal([]byte(`{"type":"function","name":"get_weather"}`), &reused)).To(Succeed())
			Expect(reused.IsFlatFunction()).To(BeTrue())

			Expect(json.Unmarshal([]byte(body), &reused)).To(Succeed())
			Expect(reused).To(Equal(fresh), body)
			Expect(reused.IsFlatFunction()).To(BeFalse(), body)
		}
	})

	It("handles leading whitespace and rejects empty input without panicking", func() {
		var tc ToolChoice
		Expect(tc.UnmarshalJSON([]byte(`  "none" `))).To(Succeed())
		Expect(tc.OfAuto.Value).To(Equal("none"))

		Expect(tc.UnmarshalJSON([]byte("  null "))).To(Succeed())
		Expect(tc).To(Equal(ToolChoice{}))

		Expect(tc.UnmarshalJSON([]byte(""))).To(HaveOccurred())
	})
})
