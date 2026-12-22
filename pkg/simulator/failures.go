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
	"fmt"
	"maps"
	"slices"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

const (
	// Error message templates
	rateLimitMessageTemplate     = "Rate limit reached for %s in organization org-xxx on requests per min (RPM): Limit 3, Used 3, Requested 1."
	modelNotFoundMessageTemplate = "The model '%s-nonexistent' does not exist"
)

var predefinedFailures = map[string]api.Error{
	common.FailureTypeRateLimit:     api.NewError(rateLimitMessageTemplate, 429, nil),
	common.FailureTypeInvalidAPIKey: api.NewError("Incorrect API key provided.", 401, nil),
	common.FailureTypeContextLength: api.NewError(
		"This model's maximum context length is 4096 tokens. However, your messages resulted in 4500 tokens.",
		400, stringPtr("messages")),
	common.FailureTypeServerError: api.NewError(
		"The server is overloaded or not ready yet.", 503, nil),
	common.FailureTypeInvalidRequest: api.NewError(
		"Invalid request: missing required parameter 'model'.", 400, stringPtr("model")),
	common.FailureTypeModelNotFound: api.NewError(modelNotFoundMessageTemplate,
		404, stringPtr("model")),
}

// shouldInjectFailure determines whether to inject a failure based on configuration
func shouldInjectFailure(config *common.Configuration, random *common.Random) bool {
	if config.FailureInjectionRate == 0 {
		return false
	}

	return random.RandomInt(1, 100) <= config.FailureInjectionRate
}

// getRandomFailure returns a random failure from configured types or all types if none specified
func getRandomFailure(config *common.Configuration, random *common.Random) api.Error {
	var availableFailures []string
	if len(config.FailureTypes) == 0 {
		// Use all failure types if none specified, sorted so that a seeded run
		// draws the same sequence of types.
		availableFailures = slices.Sorted(maps.Keys(predefinedFailures))
	} else {
		availableFailures = config.FailureTypes
	}

	randomIndex := random.RandomInt(0, len(availableFailures)-1)
	randomType := availableFailures[randomIndex]

	// Customize message with current model name
	failure := predefinedFailures[randomType]
	if randomType == common.FailureTypeRateLimit && config.Model != "" {
		failure.Message = fmt.Sprintf(rateLimitMessageTemplate, config.Model)
	} else if randomType == common.FailureTypeModelNotFound && config.Model != "" {
		failure.Message = getModelNotFoundMessage(config.Model)
	}

	return failure
}

// getStreamFailure returns the mid-stream failure to inject into a streamed
// response, or nil: a draw against the stream failure rate, then a type and
// the number of tokens to stream first.
func getStreamFailure(config *common.Configuration, random *common.Random) *api.StreamFailure {
	if config.StreamFailureInjectionRate == 0 || random.RandomInt(1, 100) > config.StreamFailureInjectionRate {
		return nil
	}
	types := config.StreamFailureTypes
	if len(types) == 0 {
		types = common.ValidStreamFailureTypes
	}
	failure := api.StreamFailure{
		Type:        types[random.RandomInt(0, len(types)-1)],
		AfterTokens: config.StreamFailureAfterTokens,
	}
	if config.StreamFailureAfterTokensMax != 0 {
		failure.AfterTokens = random.RandomInt(config.StreamFailureAfterTokens, config.StreamFailureAfterTokensMax)
	}
	return &failure
}

func stringPtr(s string) *string {
	return &s
}

func getModelNotFoundMessage(model string) string {
	return fmt.Sprintf(modelNotFoundMessageTemplate, model)
}
