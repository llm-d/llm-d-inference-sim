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
	"fmt"
	"strconv"
	"strings"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
)

// generateRoute is sglang's native generation route, which frames its errors its
// own way.
const generateRoute = "/generate"

// routedDPRankOverrideHeader replaces the routed_dp_rank of a /generate body
// when request header overrides are enabled.
const routedDPRankOverrideHeader = "x-override-routed-dp-rank"

// invalidRequestErrorType is the type of the error frame of a /generate stream.
const invalidRequestErrorType = "invalid_request_error"

// handleGenerate returns the handler of /generate.
func handleGenerate(comm *communication.Communication) fasthttp.RequestHandler {
	return func(ctx *fasthttp.RequestCtx) {
		cfg := comm.Config()
		override, err := routedDPRankOverride(&ctx.Request, cfg)
		if err != nil {
			body, _ := json.Marshal(statusErrorBody(api.NewError(err.Error(), fasthttp.StatusBadRequest, nil)))
			ctx.SetStatusCode(fasthttp.StatusBadRequest)
			ctx.SetContentType("application/json")
			ctx.SetBody(body)
			return
		}
		req := &generateRequest{ranks: 1, rankOverride: override}
		var dpRank *int
		if cfg.DPSinglePort && cfg.DPSize > 1 {
			req.ranks = cfg.DPSize
			dpRank = &cfg.Rank
		}
		comm.HandleSingleOutputRequest(req, generateOutput(dpRank), ctx)
	}
}

// routedDPRankOverride returns the rank in the override header, or nil when the
// header is missing or overrides are disabled.
func routedDPRankOverride(req *fasthttp.Request, cfg *common.Configuration) (*int, error) {
	if !cfg.EnableRequestHeaderOverrides {
		return nil, nil
	}
	// Peek cannot tell an empty header, which is an error, from a missing one.
	values := req.Header.PeekAll(routedDPRankOverrideHeader)
	if len(values) == 0 {
		return nil, nil
	}
	rank, err := strconv.Atoi(strings.TrimSpace(string(values[0])))
	if err != nil {
		return nil, fmt.Errorf("invalid %s header '%s': not an integer", routedDPRankOverrideHeader, values[0])
	}
	return &rank, nil
}

// generateDataParallelRank returns the rank a /generate request names. The
// handler rejects a malformed request or a rank out of range, so such a request
// goes to rank 0 rather than taking a turn.
func generateDataParallelRank(req *fasthttp.Request, cfg *common.Configuration) *int {
	rejected := 0
	var body struct {
		RoutedDPRank *int `json:"routed_dp_rank"`
	}
	if err := json.Unmarshal(req.Body(), &body); err != nil {
		return &rejected
	}
	rank, err := routedDPRankOverride(req, cfg)
	if err != nil {
		return &rejected
	}
	if rank == nil {
		rank = body.RoutedDPRank
	}
	if rank != nil && (*rank < 0 || *rank >= cfg.DPSize) {
		return &rejected
	}
	return rank
}

// statusErrorBody frames an error the way sglang does when a /generate request
// fails with an HTTP status rather than on its own content.
func statusErrorBody(err api.Error) any {
	err.Type = strconv.Itoa(err.Code)
	return errorBody{Object: objectError, Error: err}
}

// generateErrorBody frames an error on /generate: a request rejected for its
// content gets the message alone.
func generateErrorBody(err api.Error) any {
	if err.Code != fasthttp.StatusBadRequest {
		return statusErrorBody(err)
	}
	return wrappedErrorBody[generateError]{Error: generateError{Message: err.Message}}
}

type generateError struct {
	Message string `json:"message"`
}

type generateStreamError struct {
	Message   string `json:"message"`
	Type      string `json:"type"`
	Code      int    `json:"code"`
	Retryable bool   `json:"retryable"`
}

// generateStreamErrorBody frames an error event on /generate. A request the
// scheduler aborted gets an output event whose finish reason is the abort.
func generateStreamErrorBody(err api.Error) any {
	if err.Code == fasthttp.StatusServiceUnavailable {
		return abortedGenerateOutput{
			OutputIDs: []uint32{},
			MetaInfo: abortedGenerateMetaInfo{FinishReason: finishAbort{
				Type: "abort", Message: err.Message, StatusCode: err.Code,
			}},
		}
	}
	return wrappedErrorBody[generateStreamError]{Error: generateStreamError{
		Message: err.Message, Type: invalidRequestErrorType, Code: err.Code,
	}}
}

type abortedGenerateOutput struct {
	Text      string                  `json:"text"`
	OutputIDs []uint32                `json:"output_ids"`
	MetaInfo  abortedGenerateMetaInfo `json:"meta_info"`
}

// abortedGenerateMetaInfo has no id or token counts, which an error does not carry.
type abortedGenerateMetaInfo struct {
	FinishReason finishAbort `json:"finish_reason"`
}
