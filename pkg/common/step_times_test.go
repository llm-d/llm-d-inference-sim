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

package common

import (
	"encoding/json"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("StepTimes", func() {
	parse := func(text string) (StepTimes, error) {
		var times StepTimes
		err := times.UnmarshalText([]byte(text))
		return times, err
	}

	DescribeTable("interpolates between points and extends the last two",
		func(tokens int, want time.Duration) {
			times, err := parse("10=10ms, 20=30ms, 40=40ms")
			Expect(err).NotTo(HaveOccurred())
			Expect(times.At(tokens)).To(Equal(want))
		},
		Entry("below the first point", 1, 10*time.Millisecond),
		Entry("on a point", 20, 30*time.Millisecond),
		Entry("between two points", 15, 20*time.Millisecond),
		Entry("past the last point", 60, 50*time.Millisecond),
	)

	// Milliseconds per step of vLLM 0.34.0 with Qwen2.5-7B-Instruct on an RTX 4090,
	// from https://github.com/llm-d/llm-d-inference-sim/issues/1045: a prompt of
	// the given length arrives while requests with short prompts generate.
	It("gives the time of a step with many generating requests from its total tokens", func() {
		promptTokens := []int{0, 128, 256, 512, 1024, 1536}
		oneGenerating := []float64{15.9, 21.0, 30.2, 47.5, 88.3, 142.8}
		generating := map[int][]float64{
			16:  {16.2, 22.1, 31.9, 48.5, 86.5, 142.3},
			64:  {18.2, 23.9, 36.7, 56.3, 93.6, 138.6},
			128: {20.0, 31.0, 40.9, 63.1, 98.4, 159.2},
		}

		times := make(StepTimes, 0, len(oneGenerating))
		for i, ms := range oneGenerating {
			times = append(times, StepTime{Tokens: 1 + promptTokens[i], Time: time.Duration(ms * float64(time.Millisecond))})
		}
		for requests, steps := range generating {
			for i, ms := range steps {
				got := float64(times.At(requests+promptTokens[i])) / float64(time.Millisecond)
				Expect(got).To(BeNumerically("~", ms, 0.09*ms), "%d requests and %d prompt tokens", requests, promptTokens[i])
			}
		}
	})

	DescribeTable("rejects",
		func(text, message string) {
			_, err := parse(text)
			Expect(err).To(MatchError(ContainSubstring(message)))
		},
		Entry("a point without a time", "1,2=2ms", `"1" is not <tokens>=<duration>`),
		Entry("a point without a number of tokens", "one=1ms,2=2ms", `"one=1ms" is not <tokens>=<duration>`),
		Entry("no tokens", "0=1ms,2=2ms", "at least one token"),
		Entry("no time", "1=0s,2=2ms", "a positive duration"),
		Entry("points that are not in order", "2=2ms,1=1ms", "more tokens than the point before it"),
		Entry("a step that takes less time with more tokens", "1=2ms,2=1ms", "not take less time"),
		Entry("a single point", "1=1ms", "at least two points"),
	)

	It("keeps its value through JSON", func() {
		for _, text := range []string{"", "1=15.9ms,2048=190ms"} {
			times, err := parse(text)
			Expect(err).NotTo(HaveOccurred())
			data, err := json.Marshal(times)
			Expect(err).NotTo(HaveOccurred())
			Expect(string(data)).To(Equal(`"` + text + `"`))
			var got StepTimes
			Expect(json.Unmarshal(data, &got)).To(Succeed())
			Expect(got).To(Equal(times))
		}
	})
})
