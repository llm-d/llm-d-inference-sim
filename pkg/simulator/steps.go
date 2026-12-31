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

package simulator

import (
	"slices"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// engineSteps models vLLM's engine steps while prompts are prefilled. A step has
// at most maxTokens tokens: one for each request that generates, the rest for the
// prompts in prefill in the order they were admitted. A waiting request is
// admitted when a step starts with tokens left for it.
//
// The zero value has no steps and admits every request. The processing goroutine
// owns it, workers only call simulatePrefill.
type engineSteps struct {
	maxTokens int
	times     common.StepTimes
	// joins receives the prompts of admitted requests from their workers.
	joins chan *prefill
	// prefills are the prompts in prefill, in the order they were admitted.
	prefills []*prefill
	// admitted is the worker of the request admitted last, until its prompt joins.
	// Only then is it known what the step has left for the next request.
	admitted *worker
	// open is true while waiting requests can still be admitted to the current step.
	open bool
	// start, tokens and end describe the current step. end is nil when no prompt
	// is in prefill.
	start  time.Time
	tokens int
	end    <-chan time.Time
}

// prefill is a prompt in prefill.
type prefill struct {
	reqCtx endpoint.RequestContext
	// tokens is the number of prompt tokens left, chunk how many of them are in
	// the current step.
	tokens, chunk int
	// done is closed when the step with the last tokens ends.
	done chan struct{}
}

func newEngineSteps(cfg *common.Configuration) engineSteps {
	// In encoder-only mode there is no prefill.
	if cfg.MaxNumBatchedTokens == 0 || cfg.MMEncoderOnly {
		return engineSteps{}
	}
	return engineSteps{
		maxTokens: cfg.MaxNumBatchedTokens,
		times:     cfg.StepTimes,
		joins:     make(chan *prefill, cfg.MaxNumSeqs),
	}
}

func (e *engineSteps) enabled() bool {
	return e.maxTokens > 0
}

// simulatePrefill waits until steps have computed the given number of prompt
// tokens of reqCtx. It returns false if the response is abandoned first.
func (e *engineSteps) simulatePrefill(reqCtx endpoint.RequestContext, tokens int) bool {
	p := &prefill{reqCtx: reqCtx, tokens: tokens, done: make(chan struct{})}
	e.joins <- p
	select {
	case <-p.done:
		return true
	case <-reqCtx.ResponseChannel().Done:
		return false
	}
}

// canAdmit reports whether a waiting request can be sent to a worker now.
func (e *engineSteps) canAdmit() bool {
	if !e.enabled() {
		return true
	}
	return e.admitted == nil && (e.end == nil || e.open && e.tokens < e.maxTokens)
}

// admit records that reqCtx is sent to w. A request that is prefilled remotely
// takes no prompt tokens, so it does not join.
func (e *engineSteps) admit(w *worker, reqCtx endpoint.RequestContext) {
	if !reqCtx.Request().IsDoRemotePrefill() {
		e.admitted = w
	}
}

// release records that the request of w ended, which it can do before it joins.
func (e *engineSteps) release(w *worker) {
	if e.admitted == w {
		e.admitted = nil
	}
}

// close ends the admission to the current step. A request that arrives later
// waits for the next one, as the step is already running.
func (e *engineSteps) close() {
	e.open = false
}

// join adds p to the current step, or to a new one if there is none. running is
// the number of requests the workers are processing.
func (e *engineSteps) join(p *prefill, running int) {
	if responseAbandoned(p.reqCtx) {
		return // its worker may already have another request
	}
	e.admitted = nil
	e.prefills = append(e.prefills, p)
	if e.end == nil {
		e.begin(time.Now(), running)
		return
	}
	e.schedule(p)
	e.setEnd()
}

// next ends the current step and starts the next one if prompts are left.
func (e *engineSteps) next(running int) {
	end := e.start.Add(e.times.At(e.tokens))
	e.prefills = slices.DeleteFunc(e.prefills, func(p *prefill) bool {
		p.tokens -= p.chunk
		if p.tokens == 0 {
			close(p.done)
			return true
		}
		return responseAbandoned(p.reqCtx)
	})
	e.end = nil
	if len(e.prefills) > 0 {
		e.begin(end, running)
	}
}

// begin starts a step with the requests that are already running.
func (e *engineSteps) begin(start time.Time, running int) {
	e.start = start
	e.open = true
	e.tokens = running - len(e.prefills)
	if e.admitted != nil {
		e.tokens--
	}
	for _, p := range e.prefills {
		e.schedule(p)
	}
	e.setEnd()
}

// schedule gives p its tokens in the current step.
func (e *engineSteps) schedule(p *prefill) {
	p.chunk = min(p.tokens, e.maxTokens-e.tokens)
	e.tokens += p.chunk
}

// setEnd sets when the current step ends from the tokens in it. A request that
// joins moves it, as if its tokens had been there from the start.
func (e *engineSteps) setEnd() {
	e.end = time.After(time.Until(e.start.Add(e.times.At(e.tokens))))
}
