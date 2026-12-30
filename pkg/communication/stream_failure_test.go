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
		Expect(first.StreamFailure()).To(Equal(&api.StreamFailure{Type: common.StreamFailureTypeAbort, AfterTokens: 3,
			HeaderValue: "abort;after=3;id=unit-once"}))
		Expect(second.StreamFailure()).To(BeNil())
	})

	It("should give a released value to the next request that carries it", func() {
		first, second := &api.ChatCompletionsRequest{}, &api.ChatCompletionsRequest{}
		Expect(applyStreamFailureHeader(first, "abort;after=3;id=unit-release")).To(BeNil())
		releaseStreamFailure(first.StreamFailure())
		Expect(applyStreamFailureHeader(second, "abort;after=3;id=unit-release")).To(BeNil())
		Expect(second.StreamFailure()).NotTo(BeNil())
	})

	It("should not release anything for a failure drawn from the configuration", func() {
		Expect(applyStreamFailureHeader(&api.ChatCompletionsRequest{}, "abort;after=3;id=unit-drawn")).To(BeNil())
		releaseStreamFailure(&api.StreamFailure{Type: common.StreamFailureTypeAbort, AfterTokens: 3})
		releaseStreamFailure(nil)
		req := &api.ChatCompletionsRequest{}
		Expect(applyStreamFailureHeader(req, "abort;after=3;id=unit-drawn")).To(BeNil())
		Expect(req.StreamFailure()).To(BeNil())
	})

	It("should answer an invalid value with a 400", func() {
		err := applyStreamFailureHeader(&api.ChatCompletionsRequest{}, "abort")
		Expect(err).NotTo(BeNil())
		Expect(err.Code).To(Equal(400))
		Expect(err.Message).To(Equal(`Invalid X-Stream-Failure header value "abort": missing after=<N>`))
	})
})

var _ = Describe("streamFailureValues", func() {
	It("should take a value once until it is released", func() {
		values := newStreamFailureValues(4)
		Expect(values.take("a")).To(BeTrue())
		Expect(values.take("a")).To(BeFalse())
		values.release("a")
		Expect(values.take("a")).To(BeTrue())
		// Releasing a value no request holds changes nothing.
		values.release("b")
		Expect(values.take("a")).To(BeFalse())
	})

	It("should forget the oldest value once the limit is reached", func() {
		values := newStreamFailureValues(2)
		Expect(values.take("a")).To(BeTrue())
		Expect(values.take("b")).To(BeTrue())
		Expect(values.take("c")).To(BeTrue())
		Expect(values.values).To(Equal([]string{"b", "c"}))
		Expect(values.take("a")).To(BeTrue())
		Expect(values.take("c")).To(BeFalse())
		Expect(values.taken).To(HaveLen(2))
	})

	It("should keep the order of the other values when one is released", func() {
		values := newStreamFailureValues(3)
		for _, value := range []string{"a", "b", "c"} {
			Expect(values.take(value)).To(BeTrue())
		}
		values.release("b")
		Expect(values.take("d")).To(BeTrue())
		Expect(values.take("e")).To(BeTrue())
		Expect(values.values).To(Equal([]string{"c", "d", "e"}))
	})
})
