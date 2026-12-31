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

package endpoint

import (
	"fmt"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	"github.com/valyala/fasthttp"
)

func getNumberOfPromptTokens(req api.Request) int {
	return req.TokenizedPrompt().Length()
}

// ValidateN rejects an n above maxN. Split allocates one sub-request per n, so
// an unbounded value allocates without limit and can crash the process.
func ValidateN(req api.Request, maxN int) *api.Error {
	if n := req.GetRawN(); n != nil && *n > maxN {
		err := api.NewError(fmt.Sprintf("n must be at most %d, got %d.", maxN, *n), fasthttp.StatusBadRequest, nil)
		return &err
	}
	return nil
}

// ValidatePromptCount rejects a /v1/completions request carrying more than
// maxPrompts prompts. Split creates n sub-requests per prompt, so an unbounded
// prompt array allocates without limit, as an unbounded n does.
func ValidatePromptCount(req api.Request, maxPrompts int) *api.Error {
	t, ok := req.(*TextCompletionsParsedRequest)
	if !ok || len(t.Prompt) <= maxPrompts {
		return nil
	}
	param := "prompt"
	err := api.NewError(fmt.Sprintf("prompt list length %d exceeds the maximum allowed count of %d.",
		len(t.Prompt), maxPrompts), fasthttp.StatusBadRequest, &param)
	return &err
}

// ValidateLogprobs rejects a requested number of logprobs above maxLogprobs.
// The value sizes the per-token logprobs, so an unbounded value can crash the
// process or keep a worker busy without limit.
func ValidateLogprobs(req api.Request, maxLogprobs int) *api.Error {
	if logprobs := req.GetLogprobs(); logprobs != nil && *logprobs > maxLogprobs {
		err := api.NewError(fmt.Sprintf("Requested sample logprobs of %d, which is greater than max allowed: %d",
			*logprobs, maxLogprobs), fasthttp.StatusBadRequest, nil)
		return &err
	}
	return nil
}

func validateRequest(req api.Request) *api.Error {
	return validateRequestParams(req, false)
}

func validateRequestParams(req api.Request, allowZeroMaxTokens bool) *api.Error {
	if err := validateSamplingParams(req, allowZeroMaxTokens); err != nil {
		return err
	}

	if req.IsDoRemoteDecode() && req.IsStream() {
		err := api.NewError("Prefill does not support streaming", fasthttp.StatusBadRequest, nil)
		return &err
	}

	return nil
}

// validateSamplingParams holds the checks vLLM makes when it builds the sampling
// params, which its chat completions render route does as well.
func validateSamplingParams(req api.Request, allowZeroMaxTokens bool) *api.Error {
	if n := req.GetRawN(); n != nil && *n <= 0 {
		err := api.NewError("n must be at least 1", fasthttp.StatusBadRequest, nil)
		return &err
	}

	if maxTokens := req.GetMaxCompletionTokens(); maxTokens != nil && (*maxTokens < 0 || (!allowZeroMaxTokens && *maxTokens == 0)) {
		err := api.NewError(common.InvalidMaxTokensErrMsg, fasthttp.StatusBadRequest, nil)
		return &err
	}

	if minTokens := req.GetMinTokens(); minTokens != nil && *minTokens < 0 {
		err := api.NewError(fmt.Sprintf("min_tokens must be greater than or equal to 0, got %d.", *minTokens),
			fasthttp.StatusBadRequest, nil)
		return &err
	}

	return nil
}

// buildECTransferParams creates simulated ECTransferParams for each MM hash.
func buildECTransferParams(mmHashes map[string][]string) map[string]api.ECTransferParams {
	params := make(map[string]api.ECTransferParams)

	for modality, hashes := range mmHashes {
		for _, hash := range hashes {
			params[hash] = api.ECTransferParams{
				PeerHost:      "DUMMY",
				PeerPort:      1234,
				SizeBytes:     2359296,
				NixlAgentData: []byte("NIXL_METADATA_PLACEHOLDER"),
				Metadata:      tokenizer.MMItemMetadata(modality),
			}
		}
	}
	return params
}
