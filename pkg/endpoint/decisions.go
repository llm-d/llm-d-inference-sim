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
	"fmt"

	"github.com/google/uuid"
	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// DecisionProtocol belongs to one HTTP request. Split workers read the parsed
// state concurrently, indexed in the original question order.
type DecisionProtocol interface {
	Unmarshal(*DecisionRequest, []byte) error
	Validate() error
	QuestionCount() int
	PromptText(int) string
	BuildResponse(*DecisionRequest, string, api.OpenAIDecisionUsage) any
}

// decisionLabelIDsComputer is implemented by protocols that need candidate
// label token IDs from each split worker's tokenized prompt. It is optional so
// protocols without that wire field stay unchanged.
type decisionLabelIDsComputer interface {
	ComputeLabelIDs(tokenizer.Tokenizer, string, []uint32, int) ([]uint32, error)
}

// decisionWorkerResult holds the token IDs a split worker produced. Each worker
// writes only its own index, and BuildResponse reads the slice after all
// workers complete.
type decisionWorkerResult struct {
	promptTokenIDs []uint32
	labelTokenIDs  []uint32
}

// DecisionRequest splits questions into independent worker requests, as batched
// text completions split prompts. Scores do not depend on the response dataset.
type DecisionRequest struct {
	TextCompletionsRequest
	Protocol      DecisionProtocol
	DefaultModel  string
	questionIndex int
	workerResults []decisionWorkerResult
}

// WorkerResult returns the prompt and protocol label token IDs of the split
// worker at index i, in original question order.
func (d *DecisionRequest) WorkerResult(i int) (promptTokenIDs, labelTokenIDs []uint32) {
	if i < 0 || i >= len(d.workerResults) {
		return nil, nil
	}
	return d.workerResults[i].promptTokenIDs, d.workerResults[i].labelTokenIDs
}

func (d *DecisionRequest) Unmarshal(data []byte) error {
	return d.Protocol.Unmarshal(d, data)
}

func (d *DecisionRequest) Validate(_ *ToolsValidator) *api.Error {
	if err := d.Protocol.Validate(); err != nil {
		apiErr := api.NewError(err.Error(), fasthttp.StatusBadRequest, nil)
		return &apiErr
	}
	return nil
}

func (d *DecisionRequest) Split() []Request {
	out := make([]Request, d.Protocol.QuestionCount())
	requestID := uuid.NewString()
	d.workerResults = make([]decisionWorkerResult, len(out))
	for i := range out {
		cp := *d
		cp.SetRequestID(fmt.Sprintf("%s-%d", requestID, i))
		cp.ResponseID = d.GetRequestID()
		cp.questionIndex = i
		out[i] = &cp
	}
	return out
}

func (d *DecisionRequest) AsString() string {
	return "decision request (req id " + d.GetRequestID() + ")"
}

func (d *DecisionRequest) BuildRequestContext(runtime Runtime, channel common.Channel[*ResponseInfo],
	choiceIdx int, doneFn func()) RequestContext {
	rc := &decisionReqCtx{
		baseRequestContext: newBaseRequestContext(runtime, channel, choiceIdx, doneFn),
		req:                d,
	}
	rc.RequestContext = rc
	return rc
}

var _ Request = (*DecisionRequest)(nil)

type decisionReqCtx struct {
	baseRequestContext
	req *DecisionRequest
}

func (r *decisionReqCtx) Request() Request { return r.req }

func (r *decisionReqCtx) encode() ([]uint32, []string, *api.RenderMMFeatures, error) {
	tokens, _, err := r.runtime.GetTokenizer().RenderText(r.req.Protocol.PromptText(r.req.questionIndex))
	// Decision responses need token IDs for usage and cache lookups, not prompt text.
	return tokens, nil, nil, err
}

func (r *decisionReqCtx) tokenizedPromptForEcho() (*api.Tokenized, error) {
	return r.req.TokenizedPrompt(), nil
}

func (*decisionReqCtx) createToolCalls() ([]api.ToolCall, int, string, error) {
	return nil, 0, "", nil
}

func (*decisionReqCtx) createStructuredOutput() (*api.Tokenized, string, error) {
	return nil, "", nil
}

func (r *decisionReqCtx) HandleRequest() (ResponseContext, *api.Error) {
	if err := r.tokenize(); err != nil {
		return nil, err
	}
	result := &r.req.workerResults[r.req.questionIndex]
	result.promptTokenIDs = r.req.TokenizedPrompt().Tokens
	if computer, ok := r.req.Protocol.(decisionLabelIDsComputer); ok {
		ids, err := computer.ComputeLabelIDs(r.runtime.GetTokenizer(),
			r.req.Protocol.PromptText(r.req.questionIndex), r.req.TokenizedPrompt().Tokens, r.req.questionIndex)
		if err != nil {
			apiErr := api.NewError(err.Error(), fasthttp.StatusBadRequest, nil)
			return nil, &apiErr
		}
		result.labelTokenIDs = ids
	}
	inputTokens := r.req.TokenizedPrompt().Length()
	output := &api.Tokenized{Tokens: []uint32{0}}
	if inputTokens+output.Length() > r.runtime.Config().MaxModelLen {
		apiErr := api.NewError("decision prompt exceeds the model context length", fasthttp.StatusBadRequest, nil)
		return nil, &apiErr
	}
	r.start()
	stats, _, apiErr := r.kvCacheOnRequestStart(0)
	if apiErr != nil {
		return nil, apiErr
	}
	usage := &api.Usage{
		PromptTokens: inputTokens, CompletionTokens: output.Length(), TotalTokens: inputTokens + output.Length(),
		PromptTokensDetails: &api.PromptTokensDetails{CachedTokens: stats.CachedPromptTokens},
	}
	finish := common.StopFinishReason
	return r.req.createResponseContext(r, r.req.GetDisplayedModel(), output, &finish, usage, true, nil, nil, false,
		r.runtime), nil
}
