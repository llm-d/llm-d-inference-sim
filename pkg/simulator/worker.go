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
	"context"
	"strings"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
)

// worker runs simulators requests
type worker struct {
	ctx    context.Context
	logger logr.Logger
	// worker's id
	id int
	// a channel for requests
	reqChan common.Channel[endpoint.RequestContext]
	// a channel to indicate that the worker finished processing a request
	finishedChan chan *requestCompleted
	// the request processor
	processor requestProcessor
}

func (w *worker) waitForRequests() {
	for {
		select {
		case <-w.ctx.Done():
			w.logger.V(logging.TRACE).Info("worker done", "id", w.id)
			return
		case reqCtx := <-w.reqChan.Channel:
			w.processor.processRequest(reqCtx)
			w.finishedChan <- &requestCompleted{worker: w, model: requestLora(reqCtx.Request())}
		}

	}
}

type requestProcessor interface {
	processRequest(reqCtx endpoint.RequestContext)
}

func (s *Simulator) processRequest(reqCtx endpoint.RequestContext) {
	req := reqCtx.Request()
	if responseAbandoned(reqCtx) {
		s.dropAbandoned(reqCtx)
		return
	}
	startTime := time.Now()
	reportFailed := func(ev metrics.RequestFailed) {
		ev.E2ELatency = time.Since(reqCtx.StartProcessingTime()).Seconds()
		ev.InferenceTime = time.Since(startTime).Seconds()
		ev.QueueTime = reqCtx.QueueTime()
		ev.IsStreaming = req.IsStream()
		common.WriteToChannel(s.Context.metricsBus.RequestFailed, ev, s.Context.logger)
	}
	respCtx, err := reqCtx.HandleRequest()
	if err != nil && !reqCtx.Started() {
		// Rejected before it ran, e.g. a prompt over the context window: vLLM rejects it
		// before the engine, so it is neither running nor observed as failed.
		common.WriteToChannel(reqCtx.ResponseChannel(),
			&endpoint.ResponseInfo{Err: err, ChoiceIdx: reqCtx.ChoiceIndex()}, s.Context.logger)
		// Only a request that waited in the queue holds a LoRA waiting reference to release.
		if req.IsModelLoRA() && reqCtx.Queued() {
			common.WriteToChannel(s.Context.metricsBus.LoRAChanged,
				metrics.LoRAChanged{Model: req.GetDisplayedModel(), State: metrics.LoRADropped, Queued: true},
				s.Context.logger)
		}
		reqCtx.SignalDone()
		return
	}
	defer s.onResponseProcessingFinished(reqCtx)
	if err != nil {
		if respCtx != nil {
			// The response has started, so a stream gets the error in band.
			common.WriteToChannel(reqCtx.ResponseChannel(),
				&endpoint.ResponseInfo{RespCtx: respCtx, Status: endpoint.ResponseStatusCreated, ChoiceIdx: reqCtx.ChoiceIndex()},
				s.Context.logger)
		}
		common.WriteToChannel(reqCtx.ResponseChannel(),
			&endpoint.ResponseInfo{RespCtx: respCtx, Err: err, ChoiceIdx: reqCtx.ChoiceIndex()},
			s.Context.logger)
		// api.Error is a struct wire type (not error interface); drop it here
		reportFailed(metrics.RequestFailed{
			PromptTokens: req.TokenizedPrompt().Length(),
		})
		return
	}

	generated, completed := s.simulateResponseProcessing(respCtx)
	if !completed {
		s.Context.logger.V(logging.DEBUG).Info("Aborted request, its response is no longer read",
			"id", req.GetRequestID())
		reportFailed(metrics.RequestFailed{
			PromptTokens:       respCtx.UsageData().PromptTokens,
			CachedPromptTokens: respCtx.NumberCachedPromptTokens(),
			GenerationTokens:   generated,
		})
		return
	}
	s.Context.logger.V(logging.DEBUG).Info("Finished processing request", "id", req.GetRequestID())

	finishReason := ""
	if respCtx.FinishReason() != nil {
		finishReason = *respCtx.FinishReason()
	}
	responseMaxLen, _ := api.ResponseMaxLen(req, s.Context.Config().MaxModelLen)
	maxTokens := int64(responseMaxLen)
	endTime := time.Now()
	e2eLatency := endTime.Sub(reqCtx.StartProcessingTime()).Seconds()
	inferenceTime := endTime.Sub(startTime).Seconds()
	// The first token of each tool call after the first has no event of its own.
	reported := generated - max(len(respCtx.ToolCalls())-1, 0)
	common.WriteToChannel(s.Context.metricsBus.RequestSucceeded,
		metrics.RequestSucceeded{
			PromptTokens:       respCtx.UsageData().PromptTokens,
			CachedPromptTokens: respCtx.NumberCachedPromptTokens(),
			CPUCachedTokens:    req.GetNumberOfCPUCachedPromptTokens(),
			DoRemotePrefill:    respCtx.DoRemotePrefill(),
			GenerationTokens:   respCtx.UsageData().CompletionTokens,
			UnreportedTokens:   max(respCtx.UsageData().CompletionTokens-reported, 0),
			GenTokensPerChoice: []int{respCtx.UsageData().CompletionTokens},
			MaxTokens:          &maxTokens,
			FinishReason:       finishReason,
			E2ELatency:         e2eLatency,
			InferenceTime:      inferenceTime,
			QueueTime:          reqCtx.QueueTime(),
			IsStreaming:        req.IsStream(),
		}, s.Context.logger)
	if s.Context.requestTracer != nil {
		s.Context.requestTracer.TraceRequest(&tracing.FinishedRequest{
			// A string that is not valid UTF-8 fails the export of its whole batch.
			ID:               strings.ToValidUTF8(respCtx.RequestID(), "\uFFFD"),
			TraceContext:     req.TraceContext(),
			Arrival:          reqCtx.StartProcessingTime(),
			PromptTokens:     respCtx.UsageData().PromptTokens,
			CompletionTokens: respCtx.UsageData().CompletionTokens,
			QueueTime:        reqCtx.QueueTime(),
			TimeToFirstToken: reqCtx.TimeToFirstToken(),
			InferenceTime:    inferenceTime,
			E2ELatency:       e2eLatency,
		})
	}
}

// dropAbandoned releases a request abandoned before it started, e.g. while
// queued, without running it.
func (s *Simulator) dropAbandoned(reqCtx endpoint.RequestContext) {
	req := reqCtx.Request()
	s.Context.logger.V(logging.DEBUG).Info("Dropped request, its response is no longer read",
		"id", req.GetRequestID())
	// Only a request that waited in the queue holds a LoRA waiting reference to release.
	if req.IsModelLoRA() && reqCtx.Queued() {
		common.WriteToChannel(s.Context.metricsBus.LoRAChanged,
			metrics.LoRAChanged{Model: req.GetDisplayedModel(), State: metrics.LoRADropped, Queued: true},
			s.Context.logger)
	}
	reqCtx.SignalDone()
}

// responseAbandoned reports whether reqCtx's response channel is done.
func responseAbandoned(reqCtx endpoint.RequestContext) bool {
	select {
	case <-reqCtx.ResponseChannel().Done:
		return true
	default:
		return false
	}
}

// getFreeWorker returns a free worker or nil if none are available (non-blocking)
func (s *Simulator) getFreeWorker() *worker {
	select {
	case w := <-s.freeWorkers:
		return w
	default:
		return nil
	}
}
