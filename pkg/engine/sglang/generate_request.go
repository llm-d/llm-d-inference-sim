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

package sglang

import (
	"encoding/json"
	"errors"
	"fmt"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// defaultMaxNewTokens is the output limit of a /generate request that
// leaves max_new_tokens out.
const defaultMaxNewTokens = 128

var errGenerateBatch = errors.New("batch requests are not simulated on /generate")

// generateRequest is a request to /generate. It runs as a
// text completion of its single prompt.
type generateRequest struct {
	endpoint.TextCompletionsRequest
	// ranks is the number of data-parallel ranks the server routes to.
	ranks int
	// rankOverride replaces the body's routed_dp_rank when it is not nil.
	rankOverride *int

	hasPrompt    bool
	routedDPRank *int
}

func (g *generateRequest) Unmarshal(data []byte) error {
	var body struct {
		Text           json.RawMessage `json:"text"`
		InputIDs       json.RawMessage `json:"input_ids"`
		Stream         bool            `json:"stream"`
		CacheSalt      *string         `json:"cache_salt"`
		RoutedDPRank   *int            `json:"routed_dp_rank"`
		SamplingParams struct {
			MaxNewTokens *int64 `json:"max_new_tokens"`
			MinNewTokens *int64 `json:"min_new_tokens"`
			N            *int   `json:"n"`
			IgnoreEOS    bool   `json:"ignore_eos"`
		} `json:"sampling_params"`
	}
	// Set before decoding, which keeps it for a missing max_new_tokens and
	// clears it for a null one, which sets no limit.
	maxNewTokens := int64(defaultMaxNewTokens)
	body.SamplingParams.MaxNewTokens = &maxNewTokens
	if err := json.Unmarshal(data, &body); err != nil {
		return err
	}

	if isJSONValue(body.Text) {
		var texts []string
		if json.Unmarshal(body.Text, &texts) == nil {
			return errGenerateBatch
		}
		if err := json.Unmarshal(body.Text, &g.Prompt.Text); err != nil {
			return fmt.Errorf("text: %w", err)
		}
		g.hasPrompt = true
	}
	if isJSONValue(body.InputIDs) {
		var batch [][]uint32
		if json.Unmarshal(body.InputIDs, &batch) == nil && len(batch) > 0 {
			return errGenerateBatch
		}
		if err := json.Unmarshal(body.InputIDs, &g.Prompt.Tokens); err != nil {
			return fmt.Errorf("input_ids: %w", err)
		}
		g.hasPrompt = true
	}

	g.Stream = body.Stream
	g.CacheSalt = body.CacheSalt
	g.MaxTokens = body.SamplingParams.MaxNewTokens
	g.MinTokens = body.SamplingParams.MinNewTokens
	g.N = body.SamplingParams.N
	g.IgnoreEOS = body.SamplingParams.IgnoreEOS
	g.routedDPRank = body.RoutedDPRank
	if g.rankOverride != nil {
		g.routedDPRank = g.rankOverride
	}
	return nil
}

// isJSONValue reports whether a field was sent with a value other than null.
func isJSONValue(raw json.RawMessage) bool {
	return len(raw) > 0 && string(raw) != "null"
}

func (g *generateRequest) Validate(toolsValidator *endpoint.ToolsValidator) *api.Error {
	message := ""
	switch {
	case !g.hasPrompt:
		message = "Either text, input_ids or input_embeds should be provided."
	case g.Prompt.IsTokens() && len(g.Prompt.Tokens) == 0:
		message = "input_ids cannot be empty."
	case g.GetN() > 1:
		message = "n > 1 is not simulated on /generate"
	case g.routedDPRank != nil && (*g.routedDPRank < 0 || *g.routedDPRank >= g.ranks):
		message = fmt.Sprintf("routed_dp_rank=%d out of range [0, %d)", *g.routedDPRank, g.ranks)
	default:
		return g.TextCompletionsRequest.Validate(toolsValidator)
	}
	err := api.NewError(message, fasthttp.StatusBadRequest, nil)
	return &err
}

// Split returns the text completion that workers run.
func (g *generateRequest) Split() []endpoint.Request {
	g.ResponseID = g.RequestID
	return []endpoint.Request{&g.TextCompletionsRequest}
}

func (g *generateRequest) AsString() string {
	return "SGLang generate request (req id " + g.RequestID + ")"
}

var _ endpoint.Request = (*generateRequest)(nil)
