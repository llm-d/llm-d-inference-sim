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
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = Describe("X-Stream-Failure", func() {
	DescribeTable("should read a valid value",
		func(value string, want api.StreamFailure) {
			failure, err := parseStreamFailureHeader(value)
			Expect(err).NotTo(HaveOccurred())
			Expect(*failure).To(Equal(want))
		},
		Entry("type and token count", "disconnect;after=5",
			api.StreamFailure{Type: common.StreamFailureTypeDisconnect, AfterTokens: 5}),
		Entry("with an id", "stall;after=1;id=test-1",
			api.StreamFailure{Type: common.StreamFailureTypeStall, AfterTokens: 1}),
		Entry("parameters in any order, with spaces", " abort ; id=x ; after=2 ",
			api.StreamFailure{Type: common.StreamFailureTypeAbort, AfterTokens: 2}),
	)

	DescribeTable("should reject an invalid value",
		func(value string, message string) {
			_, err := parseStreamFailureHeader(value)
			Expect(err).To(MatchError(ContainSubstring(message)))
		},
		Entry("an unknown type", "drop;after=2", `unknown failure type "drop"`),
		Entry("the type of an existing failure", "rate_limit;after=2", `unknown failure type "rate_limit"`),
		Entry("no token count", "error_event", "missing after=<N>"),
		Entry("a token count that is not a number", "abort;after=x", `after must be a positive integer, got "x"`),
		Entry("a token count of 0", "abort;after=0", `after must be a positive integer, got "0"`),
		Entry("an unknown parameter", "abort;after=2;delay=1", `unknown parameter "delay"`),
	)

	It("should apply a value to the first request that carries it only", func() {
		first, second := &api.ChatCompletionsRequest{}, &api.ChatCompletionsRequest{}
		Expect(applyStreamFailureHeader(first, "abort;after=3;id=unit-once")).To(BeNil())
		Expect(applyStreamFailureHeader(second, "abort;after=3;id=unit-once")).To(BeNil())
		Expect(first.StreamFailure()).To(Equal(&api.StreamFailure{Type: common.StreamFailureTypeAbort, AfterTokens: 3}))
		Expect(second.StreamFailure()).To(BeNil())
	})

	It("should answer an invalid value with a 400", func() {
		err := applyStreamFailureHeader(&api.ChatCompletionsRequest{}, "abort")
		Expect(err).NotTo(BeNil())
		Expect(err.Code).To(Equal(400))
		Expect(err.Message).To(Equal(`Invalid X-Stream-Failure header value "abort": missing after=<N>`))
	})
})
