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
	"container/list"
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"

	"github.com/prometheus/client_golang/prometheus"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/dataset"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

type requestCompleted struct {
	worker *worker
	model  string
}

type waitingQueueItem struct {
	reqCtx      endpoint.RequestContext
	enqueueTime time.Time
	// notBefore is when the KV transfer of the request ends and a worker may
	// take it, the enqueue time for a request that waits for no transfer
	notBefore time.Time
}

type Simulator struct {
	Context SimContext
	// schema validator for tools parameters
	toolsValidator *endpoint.ToolsValidator
	// a channel for free workers
	freeWorkers chan *worker
	// a channel to indicate that a worker finished working on a request
	workerFinished chan *requestCompleted
	// waiting requests queue mutex
	queueLock sync.Mutex
	// bi-directional list of endpoint.RequestContext
	waitingQueue *list.List
	// the max capacity of the waiting requests queue
	queueCapacity int
	// a channel for incoming requests
	newRequests common.Channel[endpoint.RequestContext]
	// number of requests tokenized for their KV transfer time before they enter newRequests
	nPreparing atomic.Int64
	// number of unfinished requests, which MaxNumQueuedReqs limits. Ranks that
	// share a port share it.
	nUnfinished *atomic.Int64
	// drainCancel cancels the internal drain context once all open requests finish,
	// allowing internal goroutines (workers, metrics, kvcache) to stop cleanly
	drainCancel context.CancelFunc
}

// New creates a new Simulator instance with the given logger
func New(logger logr.Logger) (*Simulator, error) {
	toolsValidator, err := endpoint.NewToolsValidator()
	if err != nil {
		return nil, fmt.Errorf("failed to create tools validator: %s", err)
	}

	sim := &Simulator{
		toolsValidator: toolsValidator,
		Context: SimContext{
			logger: logger,
			loras: &lorasUsageInfo{
				loadedLoras: make(map[string]int),
			},
			kvcacheHelper: nil, // kvcache helper will be created only if required after reading configuration
		},
		waitingQueue: list.New(),
		nUnfinished:  &atomic.Int64{},
	}
	// The configuration is set after construction and may be swapped at runtime by admin
	// updates, so read it per call rather than capturing the flag here.
	sim.toolsValidator.Skip = func() bool {
		config := sim.Context.Config()
		return config != nil && config.ToolCalls.SkipToolValidation
	}

	return sim, nil
}

func Start(ctx context.Context, config *common.Configuration, logger logr.Logger,
	eng Engine) ([]*Simulator, error) {
	if config.MMEncoderOnly && config.Mode == common.ModeEcho {
		logger.V(logging.WARN).Info("MM encoder-only mode: ignoring echo mode")
	}

	if err := dataset.Init(ctx, config, logger); err != nil {
		logger.Error(err, "failed to initialize dataset")
		return nil, err
	}
	// Use context.Background() so the tokenizer's HTTP connection to the render
	// backend is not tied to the parent context. Workers run on drainCtx (cancelled
	// only after all requests drain) and must be able to call the tokenizer until
	// the very end, after the parent context has already been cancelled.
	tokenizer, err := tokenizer.New(context.Background(), config, logger)
	if err != nil {
		logger.Error(err, "failed to initialize tokenizer")
		return nil, err
	}

	// Create data-parallel-size simulators
	dpSize := config.DPSize
	// If the rank was set, we ignore the data parallel size
	if config.Rank >= 0 {
		dpSize = 1
	}

	sims := make([]*Simulator, dpSize)

	for dpRank := 0; dpRank < dpSize; dpRank++ {
		rankConfig, err := config.Copy()
		if err != nil {
			return nil, err
		}
		// Offset the serving port per rank only in --data-parallel-size mode
		// (all ranks share one pod IP, so they must differ by port). In
		// --data-parallel-rank mode each rank is a separate pod (distinct IP),
		// and in --data-parallel-single-port mode the ranks share one listener,
		// so the serving port stays at --port as started.
		if dpRank > 0 && !config.DPSinglePort {
			rankConfig.Port = config.Port + dpRank
		}
		// Ranks on one port would otherwise repeat each other's IDs and responses.
		if config.DPSinglePort {
			rankConfig.Seed = config.Seed + int64(dpRank)
		}
		// Offset ZMQ endpoints by the rank: dpRank when this process
		// hosts all ranks, or the externally-assigned rank when each rank runs in
		// its own process (config.Rank set).
		effectiveRank := dpRank
		if config.Rank >= 0 {
			effectiveRank = config.Rank
		}
		if effectiveRank > 0 {
			if config.KVCache.ZMQEndpoint != "" {
				rankConfig.KVCache.ZMQEndpoint = common.OffsetEndpointPort(config.KVCache.ZMQEndpoint, effectiveRank)
			}
			if config.KVCache.KVEventsReplayEndpoint != "" {
				rankConfig.KVCache.KVEventsReplayEndpoint = common.OffsetEndpointPort(config.KVCache.KVEventsReplayEndpoint, effectiveRank)
			}
		}
		// Store the effective rank in the per-rank config so downstream
		// components (e.g. KV event sender) can embed it in published batches.
		if config.Rank < 0 {
			rankConfig.Rank = dpRank
		}

		// Add the rank to the logger if dpSize > 1 or the rank was set,
		// i.e., don't add the rank if there is no data parallel
		loggerToUse := logger
		if config.Rank >= 0 {
			loggerToUse = klog.LoggerWithValues(logger, "rank", config.Rank)
		} else if dpSize != 1 {
			loggerToUse = klog.LoggerWithValues(logger, "rank", dpRank)
		}

		sim, err := New(loggerToUse)
		if err != nil {
			return nil, err
		}
		sim.Context.SetConfig(rankConfig)
		sim.Context.Engine = eng
		// use the same tokenizer in all ranks
		sim.Context.Tokenizer = tokenizer
		sims[dpRank] = sim
		if config.DPSinglePort {
			sim.nUnfinished = sims[0].nUnfinished
		}
	}

	for _, sim := range sims {
		if err := sim.InitializeSim(ctx); err != nil {
			return nil, err
		}
	}
	return sims, nil
}

func (s *Simulator) InitializeSim(ctx context.Context) error {
	// drainCtx lives until all open requests finish after ctx is cancelled.
	// It is passed to all internal goroutines so they keep running through drain.
	drainCtx, drainCancel := context.WithCancel(context.Background())
	s.drainCancel = drainCancel

	if err := s.Context.initialize(drainCtx); err != nil {
		drainCancel()
		return err
	}

	s.queueCapacity = s.Context.Config().MaxWaitingQueueLength

	// Extra MaxNumSeqs of headroom covers a benign race: freed workers aren't reflected in
	// freeWorkers until the single processing() goroutine catches up, so a finishing batch can
	// make new requests look momentarily over capacity. They just wait here briefly, not rejected.
	maxNumberOfRequests := s.Context.Config().MaxNumSeqs*2 + s.Context.Config().MaxWaitingQueueLength
	s.newRequests = common.Channel[endpoint.RequestContext]{
		Channel: make(chan endpoint.RequestContext, maxNumberOfRequests),
		Name:    "newRequests",
		Done:    drainCtx.Done(),
	}

	// run request processing workers
	s.freeWorkers = make(chan *worker, s.Context.Config().MaxNumSeqs)
	s.workerFinished = make(chan *requestCompleted, s.Context.Config().MaxNumSeqs)
	for i := 1; i <= s.Context.Config().MaxNumSeqs; i++ {
		worker := &worker{
			id:           i,
			ctx:          drainCtx,
			logger:       s.Context.logger,
			finishedChan: s.workerFinished,
			reqChan: common.Channel[endpoint.RequestContext]{
				Channel: make(chan endpoint.RequestContext, 1),
				Name:    "worker's reqChan",
				Done:    drainCtx.Done(),
			},
			processor: s,
		}
		go worker.waitForRequests()
		s.freeWorkers <- worker
	}

	go s.processing(drainCtx)
	return nil
}

// Stop cancels the internal drain context, causing all internal goroutines
// (workers, metrics, kvcache) to stop cleanly, then closes the metrics bus and
// exports the pending trace spans.
// It must be called by the communication layer after all open requests have
// been drained.
func (s *Simulator) Stop() {
	s.drainCancel()
	if s.Context.metricsBus != nil {
		if err := s.Context.metricsBus.Close(); err != nil {
			s.Context.logger.Error(err, "failed to close the metrics bus")
		}
	}
	if s.Context.requestTracer != nil {
		const exportTimeout = 2 * time.Second
		ctx, cancel := context.WithTimeout(context.Background(), exportTimeout)
		defer cancel()
		if err := s.Context.requestTracer.Shutdown(ctx); err != nil {
			s.Context.logger.Error(err, "failed to export the pending trace spans")
		}
	}
}

// MetricsRegistry returns the simulator's Prometheus registry, or nil when the
// active engine's configuration does not export metrics, which leaves the
// /metrics route unbound. No adapter or bus goroutines exist in that case.
func (s *Simulator) MetricsRegistry() *prometheus.Registry {
	if !s.Context.Config().EnableMetrics {
		return nil
	}
	return s.Context.prometheusRegistry
}

func (s *Simulator) processing(ctx context.Context) {
	s.Context.logger.V(logging.INFO).Info("Start processing routine")

	// transferTimer fires when the next KV transfer of a queued request ends.
	// nextTransferEnd is the time it is set to, zero while it is not set.
	transferTimer := time.NewTimer(0)
	transferTimer.Stop()
	defer transferTimer.Stop()
	var nextTransferEnd time.Time
	setTransferTimer := func(end time.Time) {
		nextTransferEnd = end
		transferTimer.Reset(time.Until(end))
	}

	for {
		select {
		case <-ctx.Done():
			s.Context.logger.V(logging.INFO).Info("Request processing done")
			return
		case completedReq := <-s.workerFinished:
			worker := completedReq.worker
			s.Context.logger.V(logging.TRACE).Info("Worker finished", "worker", worker.id)
			s.Context.decrementLora(completedReq.model)
			// there is a free worker - find a request for it and send this request for
			// processing with this worker
			s.findRequestAndSendToProcess(worker)
		case <-s.Context.loras.loraRemovable.Channel:
			// there is a LoRA that can be removed, go through available workers
			// and queued requests and find requests that can run now,
			// stop if there are no free workers, or no requests
			s.Context.logger.V(logging.TRACE).Info("LoRA can be removed")
			s.sendQueuedToFreeWorkers()
		case <-transferTimer.C:
			s.Context.logger.V(logging.TRACE).Info("KV transfer ended")
			// Read before the queue is searched, so that a transfer ending during
			// the search still gets the timer.
			now := time.Now()
			// No worker takes a request before its transfer ends, so an abandoned
			// one would hold its place in the queue until then.
			s.dropAbandonedFromQueue()
			s.sendQueuedToFreeWorkers()
			nextTransferEnd = time.Time{}
			if end, ok := s.firstTransferEndAfter(now); ok {
				setTransferTimer(end)
			}
		case reqCtx := <-s.newRequests.Channel:
			if transferTime := reqCtx.KVTransferTime(); transferTime > 0 {
				s.Context.logger.V(logging.TRACE).Info("KV transfer pending - sending the request to the waiting queue",
					"model", reqCtx.Request().GetModel(), "req id", reqCtx.Request().GetRequestID(), "transfer time", transferTime)
				s.addRequestToQueue(reqCtx)
				// Not before the end that the queue item got.
				end := time.Now().Add(transferTime)
				if nextTransferEnd.IsZero() || end.Before(nextTransferEnd) {
					setTransferTimer(end)
				}
				break
			}

			// A new request was received. Find a free worker, and check that the request can run LoRA wise.
			worker := s.getFreeWorker()
			if worker == nil {
				// use real model name for the logs
				s.Context.logger.V(logging.TRACE).Info("No free worker - sending the request to the waiting queue",
					"model", reqCtx.Request().GetModel(), "req id", reqCtx.Request().GetRequestID())
				// no free worker, add this request to the waiting queue
				s.addRequestToQueue(reqCtx)
				break
			}

			// check if lora usage allows the request to run
			if !s.Context.loadLora(requestLora(reqCtx.Request())) {
				// free the worker
				s.freeWorkers <- worker
				s.Context.logger.V(logging.TRACE).Info("LoRA cannot be loaded - sending the request to the waiting queue",
					"LoRA", reqCtx.Request().GetDisplayedModel(), "req id", reqCtx.Request().GetRequestID())
				// LoRA max reached, try to enqueue
				s.addRequestToQueue(reqCtx)
				break
			}

			s.Context.logger.V(logging.TRACE).Info("Sending the request to the processing channel", "model", reqCtx.Request().GetModel(),
				"req id", reqCtx.Request().GetRequestID(), "worker", worker.id)
			common.WriteToChannel(worker.reqChan, reqCtx, s.Context.logger)
		}
	}
}

// sendQueuedToFreeWorkers sends queued requests to free workers until there are
// no free workers, or no requests that can run
func (s *Simulator) sendQueuedToFreeWorkers() {
	for {
		// check if there is a free worker
		worker := s.getFreeWorker()
		if worker == nil {
			return
		}
		// check if there is a request that can run and send this request for
		// processing with this worker
		if !s.findRequestAndSendToProcess(worker) {
			// there are no requests to run (the queue is empty, maxLoras was reached,
			// or all wait for their KV transfer)
			return
		}
	}
}

func (s *Simulator) findRequestAndSendToProcess(worker *worker) bool {
	nextReq := s.dequeue()
	if nextReq != nil {
		// send this request for processing in this worker
		// use model defined in the request for the logs to present real model name in the logs
		s.Context.logger.V(logging.TRACE).Info("Sending request to processing", "model", nextReq.Request().GetModel(),
			"req", nextReq.Request().GetRequestID(), "worker", worker.id)
		common.WriteToChannel(worker.reqChan, nextReq, s.Context.logger)

		return true
	}

	// no waiting request, return worker to be free
	s.freeWorkers <- worker
	return false
}

func (s *Simulator) addRequestToQueue(reqCtx endpoint.RequestContext) {
	// Marked before enqueue: the queue lock orders this write before a worker
	// reads it after dequeue, and a rejected enqueue never reaches a worker.
	reqCtx.MarkQueued()
	if err := s.enqueue(reqCtx); err != nil {
		s.Context.logger.Error(err, "failed to enqueue request")
		err := api.NewError("Failed to enqueue request, "+err.Error(),
			s.Context.Engine.QueueFullStatus(), nil)
		common.WriteToChannel(reqCtx.ResponseChannel(),
			&endpoint.ResponseInfo{Err: &err, ChoiceIdx: reqCtx.ChoiceIndex()},
			s.Context.logger)
		reqCtx.SignalDone()
		return
	}
	dispModel := reqCtx.Request().GetDisplayedModel()
	common.WriteToChannel(s.Context.metricsBus.RequestQueued,
		metrics.RequestQueued{},
		s.Context.logger)
	if reqCtx.Request().IsModelLoRA() {
		common.WriteToChannel(s.Context.metricsBus.LoRAChanged,
			metrics.LoRAChanged{Model: dispModel, State: metrics.LoRAWaiting, Queued: true},
			s.Context.logger)
	}
}

// HandleRequest validates and enqueues req. On success it returns the number
// of sub-requests (== number of choices in the eventual response), whether the
// caller asked for a streamed response, and the channel that workers will
// publish per-choice results on. On failure it returns numChoices = 0 and a
// non-nil error; errInjected indicates whether the failure came from the
// failure-injection path so the caller can attribute it correctly.
func (s *Simulator) HandleRequest(ctx context.Context, req endpoint.Request) (numChoices int, isStream bool,
	channel *common.Channel[*endpoint.ResponseInfo], err *api.Error, errInjected bool) {
	// Check if we should inject a failure
	if shouldInjectFailure(s.Context.Config(), s.Context.Random) {
		failure := getRandomFailure(s.Context.Config(), s.Context.Random)
		return 0, false, nil, &failure, true
	}
	// A request the check above fails is never also failed mid-stream. One
	// that carries a mid-stream failure already got it from a request header.
	if req.IsStream() && req.StreamFailure() == nil && req.AcceptsStreamFailure() {
		req.SetStreamFailure(getStreamFailure(s.Context.Config(), s.Context.Random))
	}

	// the model defined in the request should be checked here; an empty model means the served model
	if model := req.GetModel(); model != "" {
		if serverErr := s.Context.ValidateModel(model); serverErr != nil {
			return 0, false, nil, serverErr, false
		}
	}

	// the model is valid, update the displayed model which will be different from the model mentioned in the request only in case of base model aliases
	// in this case the first alias is used, in all other cases the model from the request is used as the displayed model
	req.SetDisplayedModel(s.Context.getDisplayedModelName(req.GetModel()))
	// fixed once here so every later metrics touchpoint agrees, even if the LoRA is unloaded mid-flight
	req.SetIsModelLoRA(s.Context.isLora(req.GetDisplayedModel()))

	if serverErr := req.Validate(s.toolsValidator); serverErr != nil {
		return 0, false, nil, serverErr, false
	}
	if serverErr := endpoint.ValidateN(req, s.Context.Config().MaxNSequences); serverErr != nil {
		return 0, false, nil, serverErr, false
	}
	if serverErr := endpoint.ValidatePromptCount(req, s.Context.Config().MaxCompletionPrompts); serverErr != nil {
		return 0, false, nil, serverErr, false
	}
	if serverErr := endpoint.ValidateLogprobs(req, s.Context.Config().MaxLogprobs); serverErr != nil {
		return 0, false, nil, serverErr, false
	}

	// Single shared channel for all sub-requests; each stamps its ChoiceIdx on
	// responses and calls signalDone when finished. A watcher goroutine closes
	// the channel once all sub-requests have signalled completion. For most
	// request types split returns just the receiver; for example, the parsed text
	// completions form (which can carry an array of prompts) fans out, so this
	// must be sized off len(subReqs) (total sub-requests sharing the channel),
	// not req.GetN() (choices per prompt) -- those differ once there's more
	// than one prompt.
	subReqs := req.Split()
	if !s.admit(len(subReqs)) {
		// vLLM's QueueOverflowError.
		err := api.NewError("The engine is currently busy and cannot accept new requests. "+
			"Please try again later or on a different instance.", fasthttp.StatusServiceUnavailable, nil)
		err.Type = fasthttp.StatusMessage(fasthttp.StatusServiceUnavailable)
		return 0, false, nil, &err, false
	}
	respChan := &common.Channel[*endpoint.ResponseInfo]{
		Channel: make(chan *endpoint.ResponseInfo, s.Context.Config().MaxModelLen*len(subReqs)),
		Name:    "responseInfo-" + req.GetRequestID(),
		Done:    ctx.Done(),
	}
	var wg sync.WaitGroup
	wg.Add(len(subReqs))
	done := func() {
		s.nUnfinished.Add(-1)
		wg.Done()
	}
	for i, subReq := range subReqs {
		reqCtx := subReq.BuildRequestContext(&s.Context, *respChan, i, done)
		if err := s.submit(reqCtx); err != nil {
			s.Context.logger.Error(err, "failed to enqueue request")
			err := api.NewError("Failed to enqueue request, "+err.Error(),
				s.Context.Engine.QueueFullStatus(), nil)
			common.WriteToChannel(reqCtx.ResponseChannel(),
				&endpoint.ResponseInfo{Err: &err, ChoiceIdx: reqCtx.ChoiceIndex()},
				s.Context.logger)
			reqCtx.SignalDone()
		}
	}
	go func() {
		wg.Wait()
		close(respChan.Channel)
	}()

	return len(subReqs), req.IsStream(), respChan, nil, false
}

// admit counts n more unfinished requests. If they would exceed
// MaxNumQueuedReqs, it returns false and counts none.
func (s *Simulator) admit(n int) bool {
	limit := s.Context.Config().MaxNumQueuedReqs
	for {
		unfinished := s.nUnfinished.Load()
		if limit != nil && unfinished+int64(n) > int64(*limit) {
			return false
		}
		if s.nUnfinished.CompareAndSwap(unfinished, unfinished+int64(n)) {
			return true
		}
	}
}

// submit sends reqCtx to the processing loop. A request whose KV transfer waits
// in the queue is tokenized first, since the transfer time can depend on the
// prompt length.
func (s *Simulator) submit(reqCtx endpoint.RequestContext) error {
	if s.Context.Engine.QueuesKVTransfer() && reqCtx.Request().IsDoRemotePrefill() {
		s.nPreparing.Add(1)
		defer s.nPreparing.Add(-1)
		if tokens, ok := reqCtx.RemotePrefillTokens(); ok {
			reqCtx.SetKVTransferTime(s.Context.latencyCalc().GetKVTransferTime(tokens))
		}
	}
	return common.WriteToChannelWithError(s.newRequests, reqCtx)
}

func (s *Simulator) enqueue(req endpoint.RequestContext) error {
	s.queueLock.Lock()
	defer s.queueLock.Unlock()

	if s.waitingQueue.Len() >= s.queueCapacity {
		return errors.New("waiting requests queue is full")
	}
	now := time.Now()
	s.waitingQueue.PushBack(waitingQueueItem{reqCtx: req, enqueueTime: now, notBefore: now.Add(req.KVTransferTime())})
	return nil
}

// firstTransferEndAfter returns the earliest end after t of the KV transfers
// that queued requests wait for, and false if there is none.
func (s *Simulator) firstTransferEndAfter(t time.Time) (time.Time, bool) {
	s.queueLock.Lock()
	defer s.queueLock.Unlock()

	var first time.Time
	for elem := s.waitingQueue.Front(); elem != nil; elem = elem.Next() {
		item, ok := elem.Value.(waitingQueueItem)
		if ok && item.notBefore.After(t) && (first.IsZero() || item.notBefore.Before(first)) {
			first = item.notBefore
		}
	}
	return first, !first.IsZero()
}

// dropAbandonedFromQueue drops the queued requests whose response is no longer read.
func (s *Simulator) dropAbandonedFromQueue() {
	s.queueLock.Lock()
	defer s.queueLock.Unlock()

	for elem := s.waitingQueue.Front(); elem != nil; {
		next := elem.Next()
		if item, ok := elem.Value.(waitingQueueItem); ok && item.reqCtx != nil && responseAbandoned(item.reqCtx) {
			s.waitingQueue.Remove(elem)
			common.WriteToChannel(s.Context.metricsBus.RequestDequeued,
				metrics.RequestDequeued{}, s.Context.logger)
			s.dropAbandoned(item.reqCtx)
		}
		elem = next
	}
}

// go though the queue and find the first request that can be executed, while taking into consideration the max lora
// limitation and skipping requests that wait for their KV transfer
func (s *Simulator) dequeue() endpoint.RequestContext {
	s.queueLock.Lock()
	defer s.queueLock.Unlock()

	now := time.Now()

	// Find first request for a loaded LoRA
	for elem := s.waitingQueue.Front(); elem != nil; elem = elem.Next() {
		item, ok := elem.Value.(waitingQueueItem)
		if ok && item.reqCtx != nil && !item.notBefore.After(now) && s.Context.loraIsLoaded(requestLora(item.reqCtx.Request())) {
			s.waitingQueue.Remove(elem)
			s.Context.incrementLora(requestLora(item.reqCtx.Request()))
			item.reqCtx.SetQueueTime(time.Since(item.enqueueTime).Seconds())
			common.WriteToChannel(s.Context.metricsBus.RequestDequeued,
				metrics.RequestDequeued{}, s.Context.logger)
			return item.reqCtx
		}
	}

	// All the requests require a LoRA that is not loaded, check if we can load a LoRA
	for elem := s.waitingQueue.Front(); elem != nil; elem = elem.Next() {
		item, ok := elem.Value.(waitingQueueItem)
		if ok && item.reqCtx != nil && !item.notBefore.After(now) && s.Context.loadLora(requestLora(item.reqCtx.Request())) {
			s.waitingQueue.Remove(elem)
			item.reqCtx.SetQueueTime(time.Since(item.enqueueTime).Seconds())
			common.WriteToChannel(s.Context.metricsBus.RequestDequeued,
				metrics.RequestDequeued{}, s.Context.logger)
			return item.reqCtx
		}
	}

	return nil
}

// simulateResponseProcessing returns the number of tokens it generated, and false if
// the response was abandoned before it was fully generated.
func (s *Simulator) simulateResponseProcessing(respCtx endpoint.ResponseContext) (int, bool) {
	reqCtx := respCtx.RequestContext()
	choiceIdx := reqCtx.ChoiceIndex()
	generated := 0
	// Skip delays if finish reason is cache_threshold (immediate return)
	if respCtx.FinishReason() != nil && *respCtx.FinishReason() == common.CacheThresholdFinishReason {
		common.WriteToChannel(reqCtx.ResponseChannel(), &endpoint.ResponseInfo{RespCtx: respCtx, ChoiceIdx: choiceIdx},
			s.Context.logger)
	} else {
		done := reqCtx.ResponseChannel().Done
		if !s.Context.simulateTTFT(respCtx, done) {
			return generated, false
		}

		// Response started
		common.WriteToChannel(reqCtx.ResponseChannel(),
			&endpoint.ResponseInfo{RespCtx: respCtx, Status: endpoint.ResponseStatusCreated, ChoiceIdx: choiceIdx},
			s.Context.logger)

		nTokens := 0
		startDecode := time.Now()
		tokenDue := startDecode
		if endpoint.RespIsEmpty(respCtx) {
			part := &endpoint.ResponseInfo{RespCtx: respCtx, ChoiceIdx: choiceIdx}
			if text, ok := reqCtx.Request().(*endpoint.TextCompletionsRequest); ok && text.IsEchoOnly() {
				// Let the stream builder emit the prompt without any generated tokens.
				part.Tokens = respCtx.ResponseTokens()
			}
			common.WriteToChannel(reqCtx.ResponseChannel(), part, s.Context.logger)
		} else {
			interval := s.Context.Config().StreamInterval
			kvcacheEnabled := s.Context.Config().KVCache.EnableKVCache
			// failAt is the number of tokens after which the stream writer fails
			// the response, 0 for none. An abort failure is not the writer's: its
			// response already ends after that many tokens.
			failAt := 0
			if failure := reqCtx.Request().StreamFailure(); failure != nil && failure.Type != common.StreamFailureTypeAbort {
				failAt = failure.AfterTokens
			}
			buf := &api.Tokenized{Tokens: []uint32{}, Strings: []string{}}
			// The first token is sent alone, the rest are grouped into chunks of up to interval tokens.
			// A chunk never spans two tool calls, and ends at failAt tokens.
			flush := func(i, n int, toolCall *api.ToolCall, last bool) {
				if i != 0 && len(buf.Tokens) < interval && i != n-1 && generated != failAt {
					return
				}
				respInfo := endpoint.ResponseInfo{Tokens: buf, RespCtx: respCtx, ToolCall: toolCall, ChoiceIdx: choiceIdx}
				if last {
					respInfo.Status = endpoint.ResponseEndOfTokens
				}
				common.WriteToChannel(reqCtx.ResponseChannel(), &respInfo, s.Context.logger)
				buf = &api.Tokenized{Tokens: []uint32{}, Strings: []string{}}
			}
			if respCtx.ResponseTokens() != nil {
				n := len(respCtx.ResponseTokens().Tokens)
				for i, token := range respCtx.ResponseTokens().Tokens {
					if i != 0 {
						if !s.Context.simulateInterTokenLatency(&tokenDue, done) {
							return generated, false
						}
						nTokens++
					}

					buf.Tokens = append(buf.Tokens, token)
					if len(respCtx.ResponseTokens().Strings) != 0 {
						buf.Strings = append(buf.Strings, respCtx.ResponseTokens().Strings[i])
					}
					generated++

					if kvcacheEnabled {
						reqCtx.KVCacheOnTokenGenerated(respCtx.ResponseTokens().Tokens[:i])
					}
					flush(i, n, nil, i == n-1)
					if generated == failAt {
						return generated, false
					}
				}
			} else {
				toolCalls := respCtx.ToolCalls()
				var emitted []uint32
				for tcIdx, tc := range toolCalls {
					// Tool calls are only supported in HTTP at the moment, so we assume that we always
					// have string tokenized arguments
					args := tc.Function.TokenizedArguments()
					n := len(args.Tokens)
					for i, token := range args.Tokens {
						if i != 0 {
							if !s.Context.simulateInterTokenLatency(&tokenDue, done) {
								return generated, false
							}
							nTokens++
						}
						buf.Tokens = append(buf.Tokens, token)
						buf.Strings = append(buf.Strings, args.Strings[i])
						generated++

						if kvcacheEnabled {
							reqCtx.KVCacheOnTokenGenerated(emitted)
							emitted = append(emitted, token)
						}
						flush(i, n, &toolCalls[tcIdx], tcIdx == len(toolCalls)-1 && i == n-1)
						if generated == failAt {
							return generated, false
						}
					}
				}
			}
		}
		finishReason := ""
		if respCtx.FinishReason() != nil {
			finishReason = *respCtx.FinishReason()
		}
		common.WriteToChannel(s.Context.metricsBus.DecodeEnded,
			metrics.DecodeEnded{
				GenerationTokens: nTokens,
				DecodeDuration:   time.Since(startDecode).Seconds(),
				FinishReason:     finishReason,
				IsStreaming:      reqCtx.Request().IsStream(),
			},
			s.Context.logger)

		if reqCtx.Request().SendImage() && !s.Context.simulateImageGenerationLatency(done) {
			return generated, false
		}
	}
	return generated, true
}

// request processing finished
func (s *Simulator) onResponseProcessingFinished(reqCtx endpoint.RequestContext) {
	// decrement running requests count
	s.Context.nRunningReqs.Add(-1)

	if reqCtx.Request().IsModelLoRA() {
		common.WriteToChannel(s.Context.metricsBus.LoRAChanged,
			metrics.LoRAChanged{Model: reqCtx.Request().GetDisplayedModel(), State: metrics.LoRADone},
			s.Context.logger)
	}

	reqCtx.KVCacheOnRequestEnd()
	reqCtx.SignalDone()
}

// OpenRequests returns the number of requests currently in the system
// (tokenized for their KV transfer time + waiting in queue + being processed by workers).
func (s *Simulator) OpenRequests() int64 {
	preparing := s.nPreparing.Load()
	s.queueLock.Lock()
	waiting := s.waitingQueue.Len()
	s.queueLock.Unlock()
	running := cap(s.freeWorkers) - len(s.freeWorkers)
	return preparing + int64(waiting+running)
}
