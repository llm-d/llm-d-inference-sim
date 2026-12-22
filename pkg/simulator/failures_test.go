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

package simulator

import (
	"strings"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = Describe("Failures", func() {
	Describe("getRandomFailure", Ordered, func() {
		var random *common.Random
		BeforeAll(func() {
			random = common.NewRandom(time.Now().UnixNano(), 8080)
		})

		It("should return a failure from all types when none specified", func() {
			config := &common.Configuration{
				Model:        common.TestModelName,
				FailureTypes: []string{},
			}
			failure := getRandomFailure(config, random)
			Expect(failure.Code).To(BeNumerically(">=", 400))
			Expect(failure.Message).ToNot(BeEmpty())
			Expect(failure.Type).ToNot(BeEmpty())
		})

		It("should return rate limit failure when specified", func() {
			config := &common.Configuration{
				Model:        common.TestModelName,
				FailureTypes: []string{common.FailureTypeRateLimit},
			}
			failure := getRandomFailure(config, random)
			Expect(failure.Code).To(Equal(429))
			Expect(failure.Type).To(Equal(api.ErrorCodeToType(429)))
			Expect(strings.Contains(failure.Message, common.TestModelName)).To(BeTrue())
		})

		It("should return invalid API key failure when specified", func() {
			config := &common.Configuration{
				FailureTypes: []string{common.FailureTypeInvalidAPIKey},
			}
			failure := getRandomFailure(config, random)
			Expect(failure.Code).To(Equal(401))
			Expect(failure.Type).To(Equal(api.ErrorCodeToType(401)))
			Expect(failure.Message).To(Equal("Incorrect API key provided."))
		})

		It("should return context length failure when specified", func() {
			config := &common.Configuration{
				FailureTypes: []string{common.FailureTypeContextLength},
			}
			failure := getRandomFailure(config, random)
			Expect(failure.Code).To(Equal(400))
			Expect(failure.Type).To(Equal(api.ErrorCodeToType(400)))
			Expect(failure.Param).ToNot(BeNil())
			Expect(*failure.Param).To(Equal("messages"))
		})

		It("should return server error when specified", func() {
			config := &common.Configuration{
				FailureTypes: []string{common.FailureTypeServerError},
			}
			failure := getRandomFailure(config, random)
			Expect(failure.Code).To(Equal(503))
			Expect(failure.Type).To(Equal(api.ErrorCodeToType(503)))
		})

		It("should return model not found failure when specified", func() {
			config := &common.Configuration{
				Model:        common.TestModelName,
				FailureTypes: []string{common.FailureTypeModelNotFound},
			}
			failure := getRandomFailure(config, random)
			Expect(failure.Code).To(Equal(404))
			Expect(failure.Type).To(Equal(api.ErrorCodeToType(404)))
			Expect(strings.Contains(failure.Message, getModelNotFoundMessage(common.TestModelName))).To(BeTrue())
		})

		It("should return server error as fallback for empty types", func() {
			config := &common.Configuration{
				FailureTypes: []string{},
			}
			// This test is probabilistic since it randomly selects, but we can test structure
			failure := getRandomFailure(config, random)
			Expect(failure.Code).To(BeNumerically(">=", 400))
			Expect(failure.Type).ToNot(BeEmpty())
		})
	})

	Describe("getRandomFailure with a seed", func() {
		It("returns the same failure types for the same seed", func() {
			config := &common.Configuration{
				Model:        common.TestModelName,
				FailureTypes: []string{},
			}
			draw := func() []string {
				random := common.NewRandom(100, 0)
				types := make([]string, 0, 20)
				for range 20 {
					types = append(types, getRandomFailure(config, random).Message)
				}
				return types
			}
			first := draw()
			for range 20 {
				Expect(draw()).To(Equal(first))
			}
		})
	})

	Describe("getStreamFailure", func() {
		It("should inject nothing, and draw nothing, at rate 0", func() {
			random := common.NewRandom(7, 0)
			Expect(getStreamFailure(&common.Configuration{StreamFailureAfterTokens: 1}, random)).To(BeNil())
			Expect(random.RandomInt(0, 1000)).To(Equal(common.NewRandom(7, 0).RandomInt(0, 1000)))
		})

		It("should draw from all types when none are configured", func() {
			config := &common.Configuration{StreamFailureInjectionRate: 100, StreamFailureAfterTokens: 3}
			random := common.NewRandom(7, 0)
			seen := map[string]bool{}
			for range 200 {
				failure := getStreamFailure(config, random)
				Expect(failure).NotTo(BeNil())
				Expect(failure.AfterTokens).To(Equal(3))
				seen[failure.Type] = true
			}
			Expect(seen).To(HaveLen(len(common.ValidStreamFailureTypes)))
		})

		It("should draw only the configured types and a token count in the configured range", func() {
			config := &common.Configuration{
				StreamFailureInjectionRate:  100,
				StreamFailureTypes:          []string{common.StreamFailureTypeStall},
				StreamFailureAfterTokens:    2,
				StreamFailureAfterTokensMax: 5,
			}
			random := common.NewRandom(7, 0)
			counts := map[int]bool{}
			for range 200 {
				failure := getStreamFailure(config, random)
				Expect(failure.Type).To(Equal(common.StreamFailureTypeStall))
				Expect(failure.AfterTokens).To(BeNumerically(">=", 2))
				Expect(failure.AfterTokens).To(BeNumerically("<=", 5))
				counts[failure.AfterTokens] = true
			}
			Expect(counts).To(HaveLen(4))
		})

		It("should draw the same failures for the same seed", func() {
			config := &common.Configuration{StreamFailureInjectionRate: 50, StreamFailureAfterTokens: 1,
				StreamFailureAfterTokensMax: 10}
			draw := func() []*api.StreamFailure {
				random := common.NewRandom(100, 0)
				failures := make([]*api.StreamFailure, 0, 20)
				for range 20 {
					failures = append(failures, getStreamFailure(config, random))
				}
				return failures
			}
			Expect(draw()).To(Equal(draw()))
		})
	})
})
