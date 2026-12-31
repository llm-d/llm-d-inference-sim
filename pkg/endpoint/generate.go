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

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	"github.com/valyala/fasthttp"
)

// Implementation of request for generate requests
type GenerateRequest struct {
	api.GenerateRequest
}

func (g *GenerateRequest) Unmarshal(data []byte) error {
	if err := json.Unmarshal(data, g); err != nil {
		return err
	}
	// Fall back to sampling_params.extra_args.kv_transfer_params when not provided at the root.
	// Real vLLM has a bug where the parameters land in extra_args; accept both locations.
	if g.KVParams == nil && g.SamplingParams != nil && g.SamplingParams.ExtraArgs != nil {
		g.KVParams = g.SamplingParams.ExtraArgs.KVTransferParams
	}
	// vLLM reads ignore_eos from sampling_params; the root field is accepted as well
	if g.SamplingParams != nil && g.SamplingParams.IgnoreEOS {
		g.IgnoreEOS = true
	}
	if len(g.ContentParts) == 0 {
		g.SetTokenizedPrompt(&api.Tokenized{Tokens: g.TokenIDs, Strings: []string{}})
	}
	return nil
}

func (g *GenerateRequest) Validate(toolsValidator *ToolsValidator) *api.Error {
	if g.TokenIDs == nil {
		err := api.NewError("Missing input token_ids", fasthttp.StatusBadRequest, nil)
		return &err
	}

	if g.SamplingParams == nil {
		err := api.NewError("Missing sampling_params field", fasthttp.StatusBadRequest, nil)
		return &err
	}

	if len(g.ContentParts) > 0 && g.Features != nil {
		err := api.NewError("content_parts and features are mutually exclusive", fasthttp.StatusBadRequest, nil)
		return &err
	}

	for _, part := range g.ContentParts {
		if !tokenizer.KnownContentPartType(part.Type) {
			err := api.NewError("Unsupported content part type: "+part.Type, fasthttp.StatusBadRequest, nil)
			return &err
		}
	}

	return validateRequest(g)
}

func (g *GenerateRequest) BuildRequestContext(runtime Runtime, channel common.Channel[*ResponseInfo],
	choiceIdx int, doneFn func()) RequestContext {
	reqCtx := &generateReqCtx{
		baseRequestContext: newBaseRequestContext(runtime, channel, choiceIdx, doneFn),
		req:                g,
	}
	// wire generateReqCtx into embedded RequestContext interface
	reqCtx.RequestContext = reqCtx

	return reqCtx
}

// Split returns one copy of the request per completion choice. A generate
// request carries a single prompt, so sampling_params.n is the number of copies.
func (g *GenerateRequest) Split() []Request {
	out := make([]Request, g.GetN())
	for i := range out {
		cp := *g
		out[i] = &cp
	}
	return out
}

func (g *GenerateRequest) AsString() string {
	return "generate request (req id " + g.RequestID + ")"
}

func (g *GenerateRequest) createResponseContext(reqCtx RequestContext, displayModel string,
	responseTokens *api.Tokenized, finishReason *string, usageData *api.Usage,
	sendUsageData bool, logprobs *int, toolCalls []api.ToolCall, mmEncoderOnlyMode bool, _ Runtime) ResponseContext {
	base := newBaseResponseContext(reqCtx, displayModel, responseTokens, finishReason, usageData, sendUsageData,
		logprobs, g.GetRequestID(), g.IsDoRemotePrefill(), g.IsDoRemoteDecode(), g.GetNumberOfCachedPromptTokens())

	var ecParams map[string]api.ECTransferParams
	if mmEncoderOnlyMode {
		if g.Features != nil {
			ecParams = buildECTransferParams(g.Features.MMHashes)
			base.mmItems = mmItems(&api.RenderMMFeatures{MMHashes: g.Features.MMHashes, MMPlaceholders: g.Features.MMPlaceholders})
		} else if hashes := tokenizer.ContentPartsMMHashes(g.ContentParts); hashes != nil {
			ecParams = buildECTransferParams(hashes)
			features := g.MMFeatures()
			if features == nil {
				features = &api.RenderMMFeatures{MMHashes: hashes}
			}
			base.mmItems = mmItems(features)
		}
	}

	return &generateResponseCtx{
		baseResponseContext: base,
		ecTransferParams:    ecParams,
	}
}

var _ Request = (*GenerateRequest)(nil)

// Implementation of RequestContext for generation requests
type generateReqCtx struct {
	baseRequestContext
	req *GenerateRequest
}

func (g *generateReqCtx) Request() Request {
	return g.req
}

func (g *generateReqCtx) tokenizedPromptForEcho() (*api.Tokenized, error) {
	return g.req.TokenizedPrompt(), nil
}

func (g *generateReqCtx) encode() ([]uint32, []string, *api.RenderMMFeatures, error) {
	if _, simulated := g.runtime.GetTokenizer().(*tokenizer.SimpleTokenizer); simulated {
		tokens, features, err := tokenizer.ExpandContentParts(g.req.TokenIDs, g.req.ContentParts)
		if err != nil {
			return nil, nil, nil, err
		}
		return tokens, []string{}, features, nil
	}
	return g.req.TokenIDs, []string{}, nil, nil
}

func (g *generateReqCtx) createToolCalls() ([]api.ToolCall, int, string, error) {
	return nil, 0, "", nil
}

func (*generateReqCtx) createStructuredOutput() (*api.Tokenized, string, error) {
	return nil, "", nil
}

var _ RequestContext = (*generateReqCtx)(nil)

// Implementation of ResponseContext for generation requests
type generateResponseCtx struct {
	baseResponseContext
	ecTransferParams map[string]api.ECTransferParams
}

func (respCtx *generateResponseCtx) ToolCalls() []api.ToolCall {
	return nil
}

func (respCtx *generateResponseCtx) ECTransferParams() map[string]api.ECTransferParams {
	return respCtx.ecTransferParams
}

var _ ResponseContext = (*generateResponseCtx)(nil)
