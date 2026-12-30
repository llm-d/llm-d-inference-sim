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
	"errors"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/go-logr/logr"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/tracing"
	"github.com/llm-d/llm-d-inference-sim/pkg/dataset"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// The parts of the simulator that /sleep puts to sleep and /wake_up?tags= wakes.
const (
	sleepTagWeights = "weights"
	sleepTagKVCache = "kv_cache"
)

// LoRAs usage info for requests execution
type lorasUsageInfo struct {
	mux sync.RWMutex
	// lora adapter name -> reference count (number of currently running requests)
	loadedLoras map[string]int
	// loraIDs indices of loaded loras, element i holds the name of the lora at index i+1, empty means a free slot
	loraIDs []string
	// channel for "there is a LoRA that can be removed" event
	loraRemovable common.Channel[int]
	// maximum number of LoRAs that can be used simultaneously
	maxLoras int
}

type SimContext struct {
	// logger is used for information and errors logging
	logger logr.Logger
	// metricsBus is the event-driven metrics pipeline. Producers emit
	// BaseEvents onto its channels; the wired EngineMetricsAdapter drains
	// them and updates prometheusRegistry.
	metricsBus         *metrics.MetricsBus
	prometheusRegistry *prometheus.Registry
	// requestTracer is nil when tracing is off
	requestTracer tracing.RequestTracer
	// config holds the simulator's configuration as an atomic pointer so that
	// admin updates can swap it under concurrent readers. Access via Config()/SetConfig().
	config atomic.Pointer[common.Configuration]
	// adminMu serializes admin-config updates so two concurrent updates can't
	// each load-then-store with a stale value.
	adminMu sync.Mutex
	// loraAdaptors contains list of LoRA available adaptors
	loraAdaptors sync.Map
	// loras contains information about which LoRAs are in use
	loras *lorasUsageInfo
	// rand with a configurable seed to generate reproducible Random responses
	Random *common.Random
	// kv cache functionality
	kvcacheHelper *kvcache.KVCacheHelper
	// encoderCache holds the encoded multimodal items, nil outside encoder-only mode
	encoderCache *encoderCache
	// dataset is used for token generation in responses
	dataset dataset.Dataset
	// latencyCalculator calculates the delays in simulator's responses.
	// Held in an atomic.Pointer (via a holder struct) so admin-config updates
	// can swap in a fresh calculator without racing against the workers that
	// read it on every request. A holder is needed because the three
	// calculator types (default/constant/per-token) are different concrete
	// types implementing LatencyCalculator, which atomic.Value would reject.
	latencyCalculator atomic.Pointer[latencyCalcHolder]
	// Tokenizer used for request tokenization and in /tokenize
	Tokenizer tokenizer.Tokenizer
	// sleepingTags holds the sleeping parts of the simulator, "weights" and
	// "kv_cache" as in vLLM; it sleeps while any is left. Guarded by
	// sleepMutex rather than adminMu since it's read far more often
	// (/is_sleeping) than it's written.
	sleepingTags map[string]bool
	sleepMutex   sync.RWMutex
	// mooncakeEngines holds the per-rank engine ids served by /query, generated once so
	// they stay stable for the simulator's lifetime
	mooncakeEnginesOnce sync.Once
	mooncakeEngines     map[string]map[string]string
	// Engine is the active engine. It supplies the metrics adapter and lets
	// admin-config updates (ApplyConfigUpdate, below) re-validate the engine's
	// own configuration fields the same way the initial configuration does.
	// Required: initialize rejects a nil Engine.
	Engine Engine
	// nRunningReqs is the number of inference requests that are currently being processed.
	nRunningReqs atomic.Int64
	// steps models the engine steps with max-num-batched-tokens
	steps engineSteps
}

// Engine is the part of the active engine the simulator core calls: its
// configuration checks, its metrics, KV-event and trace-span formats, its
// queue-full status, where a KV transfer waits, and its embeddings input limit.
// Structurally satisfied by engine.Engine; declared here because pkg/simulator
// cannot import pkg/engine without closing an import cycle through
// pkg/communication's tests.
type Engine interface {
	ValidateConfig(cfg *common.Configuration) error
	NewMetricsAdapter(ctx context.Context, registry *prometheus.Registry,
		logger logr.Logger, config common.Configuration) (metrics.MetricsAdapter, error)
	NewKVEventEncoder(config common.Configuration) (kvcache.EventEncoder, error)
	// NewRequestTracer is documented on engine.Engine.
	NewRequestTracer(config common.Configuration) (tracing.RequestTracer, error)
	// NewFakeMetrics returns a zero-valued FakeMetrics for this engine so
	// POST /admin/config can enable fake metrics at runtime when the process
	// was started without --fake-metrics. Engines that do not support fake
	// metrics return nil.
	NewFakeMetrics() common.FakeMetrics
	// QueueFullStatus is the HTTP status of a request rejected because the
	// waiting queue is full.
	QueueFullStatus() int
	// QueuesKVTransfer is documented on engine.Engine.
	QueuesKVTransfer() bool
	// EmbeddingInputLimit is documented on engine.Engine.
	EmbeddingInputLimit(req *api.EmbeddingRequest, maxModelLen int) (func(tokenCount int, isText bool) (int, *api.Error), *api.Error)
}

type latencyCalcHolder struct {
	calc latencyCalculator
}

// latencyCalc returns the current latency calculator. Safe for concurrent
// reads while admin updates rebuild it.
func (s *SimContext) latencyCalc() latencyCalculator {
	return s.latencyCalculator.Load().calc
}

// rebuildLatencyCalculator constructs a calculator from the current config
// and atomically replaces the existing one. Called both at init and after
// each successful admin-config update.
func (s *SimContext) rebuildLatencyCalculator() {
	cfg := s.Config()
	var calc latencyCalculator
	switch cfg.LatencyCalculator {
	case common.DefaultLatencyCalculator:
		calc = newDefaultCalculator(&cfg.Latencies, cfg.MaxNumSeqs, s.Random)
	case common.ConstantLatencyCalculator:
		calc = newConstantCalculator(&cfg.Latencies, cfg.MaxNumSeqs, s.Random)
	case common.PerPromptTokenLatencyCalculator:
		calc = newPerTokenCalculator(&cfg.Latencies, cfg.MaxNumSeqs, s.Random)
	}
	s.latencyCalculator.Store(&latencyCalcHolder{calc: calc})
}

// Config returns the current configuration. Safe for concurrent reads while
// admin updates swap the pointer via SetConfig.
func (s *SimContext) Config() *common.Configuration {
	return s.config.Load()
}

// SetConfig atomically replaces the configuration pointer.
func (s *SimContext) SetConfig(c *common.Configuration) {
	s.config.Store(c)
}

// ApplyConfigUpdate validates the partial JSON body against the current
// configuration and atomically swaps in the resulting configuration. Updates
// are serialized so concurrent callers cannot lose each other's changes.
//
// A "fake-metrics" field in the body is forwarded to the metrics bus'
// fake-metrics controller after Configuration.Update has validated the merged
// result. The controller only enqueues the update, so the Prometheus side
// effect lands after this returns and cannot abort the config swap.
//
// When the process is still reporting real metrics (no --fake-metrics at
// startup), a non-null "fake-metrics" field switches the pod into fake mode
// using Engine.NewFakeMetrics as the concrete type to unmarshal into.
func (s *SimContext) ApplyConfigUpdate(body []byte) error {
	s.adminMu.Lock()
	defer s.adminMu.Unlock()

	cfg := s.Config()
	wantsFake, err := common.BodyRequestsFakeMetrics(body)
	if err != nil {
		return err
	}
	if wantsFake && cfg.FakeMetrics == nil {
		seed := s.Engine.NewFakeMetrics()
		if seed == nil {
			return errors.New("the simulator is reporting real metrics; fake metrics cannot be updated")
		}
		seeded, copyErr := cfg.Copy()
		if copyErr != nil {
			return fmt.Errorf("failed to copy configuration: %w", copyErr)
		}
		seeded.FakeMetrics = seed
		cfg = seeded
	}

	next, update, latencyChanged, err := cfg.Update(body)
	if err != nil {
		return err
	}
	if err := s.Engine.ValidateConfig(next); err != nil {
		return err
	}
	if update.FakeMetrics != nil {
		s.metricsBus.ApplyFakeMetricsUpdate(update.FakeMetrics)
	}
	s.SetConfig(next)
	// The calculator caches latency-related fields at construction time, so
	// rebuild it whenever any of those fields was updated.
	if latencyChanged {
		s.rebuildLatencyCalculator()
	}
	return nil
}

func (s *SimContext) initialize(ctx context.Context) error {
	s.Random = common.NewRandom(s.Config().Seed, s.Config().Port)

	s.rebuildLatencyCalculator()
	s.steps = newEngineSteps(s.Config())

	for _, lora := range s.Config().Lora.LoraModules {
		s.loraAdaptors.Store(lora.Name, lora.Path)
	}
	s.loras.maxLoras = s.Config().Lora.MaxLoras
	s.loras.loraIDs = make([]string, s.Config().Lora.MaxLoras)
	s.loras.loraRemovable = common.Channel[int]{
		Channel: make(chan int, s.Config().MaxNumSeqs),
		Name:    "loraRemovable",
		Done:    ctx.Done(),
	}

	s.prometheusRegistry = prometheus.NewRegistry()

	if s.Engine == nil {
		return errors.New("no engine set on the simulator context")
	}

	var err error
	if s.Config().EnableMetrics {
		s.metricsBus, err = metrics.NewMetricsBus(ctx, *s.Config(), s.prometheusRegistry, s.logger,
			s.Engine.NewMetricsAdapter)
		if err != nil {
			return err
		}
		if err := s.metricsBus.Start(ctx); err != nil {
			return err
		}
	} else {
		s.metricsBus = metrics.NewDisabledMetricsBus()
	}

	s.requestTracer, err = s.Engine.NewRequestTracer(*s.Config())
	if err != nil {
		return err
	}

	// KVCache doesn't support images at the moment, so in mm-encoder only mode
	// we don't start it.
	if s.Config().KVCache.EnableKVCache && !s.Config().MMEncoderOnly {
		encoder, err := s.Engine.NewKVEventEncoder(*s.Config())
		if err != nil {
			return err
		}
		s.kvcacheHelper, err = kvcache.NewKVCacheHelper(ctx, s.Config(), s.logger,
			s.Tokenizer, s.metricsBus, encoder)
		if err != nil {
			return err
		}

		go s.kvcacheHelper.Run(ctx)
	}

	if s.Config().MMEncoderOnly {
		s.encoderCache = newEncoderCache(s.Config().EncoderCacheSize)
	}

	err = s.initDataset(ctx)
	if err != nil {
		return fmt.Errorf("dataset initialization error: %w", err)
	}

	return nil
}

func (s *SimContext) initDataset(ctx context.Context) error {
	if s.Config().MMEncoderOnly {
		var err error
		s.dataset, err = dataset.NewMMEncoderOnlyDataset(s.logger, s.Tokenizer)
		if err != nil {
			return fmt.Errorf("failed to initialize dataset for mm-encoder-only mode: %w", err)
		}
		return nil
	}

	if s.Config().Mode == common.ModeEcho {
		echoDataset := &dataset.EchoDataset{}
		if err := echoDataset.Init(ctx, s.logger, s.Random, s.Config().MaxModelLen, s.Tokenizer); err != nil {
			return fmt.Errorf("failed to initialize echo dataset: %w", err)
		}
		s.dataset = echoDataset
		return nil
	}

	if s.Config().Dataset.DatasetPath == "" && s.Config().Dataset.DatasetURL == "" {
		// use predefined sentences as responses
		randDataset := &dataset.DefaultDataset{}
		err := randDataset.Init(ctx, s.logger, s.Random, s.Config().MaxModelLen, s.Tokenizer)
		if err != nil {
			return fmt.Errorf("failed to initialize random dataset: %w", err)
		}
		s.logger.V(logging.INFO).Info("No dataset path or URL provided, using random text for responses")
		s.dataset = randDataset
		return nil
	}

	// use dataset containing responses
	custDataset := &dataset.CustomDataset{}
	err := custDataset.Init(ctx, s.logger, s.Random, s.Config().Dataset.DatasetPath, s.Config().Dataset.DatasetTableName,
		s.Config().Dataset.DatasetInMemory, s.Config().Dataset.DatasetValidateContent, s.Config().MaxModelLen, s.Tokenizer)

	if err == nil {
		s.dataset = custDataset
		return nil
	}

	return err
}

// isLora returns true if the given model name is one of loaded LoRAs
func (s *SimContext) isLora(model string) bool {
	_, ok := s.loraAdaptors.Load(model)
	return ok
}

// getDisplayedModelName returns the model name that must appear in API
// responses.  LoRA adapters keep their explicit name, while all base-model
// requests are surfaced as the first alias from --served-model-name.
func (s *SimContext) getDisplayedModelName(reqModel string) string {
	if s.isLora(reqModel) {
		return reqModel
	}
	return s.Config().ServedModelNames[0]
}

// GetRandom returns the simulator's configured random source.
func (s *SimContext) GetRandom() *common.Random {
	return s.Random
}

// GetTokenizer returns the simulator's tokenizer.
func (s *SimContext) GetTokenizer() tokenizer.Tokenizer {
	return s.Tokenizer
}

// Logger returns the simulator's logger.
func (s *SimContext) Logger() logr.Logger {
	return s.logger
}

// Sleep transitions the simulator into sleep mode, discarding the KV cache
// and the encoder cache if enabled. It is a no-op, reporting false, unless
// sleep mode is enabled and the simulator is running in dev mode.
func (s *SimContext) Sleep() bool {
	cfg := s.Config()
	if !cfg.EnableSleepMode || !cfg.DevMode {
		return false
	}
	s.sleepMutex.Lock()
	defer s.sleepMutex.Unlock()
	s.sleepingTags = map[string]bool{sleepTagWeights: true, sleepTagKVCache: true}
	if cfg.KVCache.EnableKVCache {
		s.kvcacheHelper.Discard()
	}
	if s.encoderCache != nil {
		s.encoderCache.clear()
	}
	return true
}

// WakeUp wakes the sleeping parts named by tags, or all of them when tags is
// empty, and reports whether nothing is left sleeping. Like vLLM, a tag that
// is not sleeping makes the call a no-op.
func (s *SimContext) WakeUp(tags []string) bool {
	s.sleepMutex.Lock()
	defer s.sleepMutex.Unlock()
	if len(tags) == 0 {
		tags = slices.Collect(maps.Keys(s.sleepingTags))
	}
	for _, tag := range tags {
		if !s.sleepingTags[tag] {
			s.logger.V(logging.WARN).Info("Wake up ignored, tag is not sleeping", "tag", tag)
			return len(s.sleepingTags) == 0
		}
	}
	for _, tag := range tags {
		delete(s.sleepingTags, tag)
	}
	if s.Config().KVCache.EnableKVCache && slices.Contains(tags, sleepTagKVCache) {
		s.kvcacheHelper.Activate()
	}
	return len(s.sleepingTags) == 0
}

// IsSleeping reports whether the simulator is currently sleeping.
func (s *SimContext) IsSleeping() bool {
	s.sleepMutex.RLock()
	defer s.sleepMutex.RUnlock()
	return len(s.sleepingTags) > 0
}

// ShouldSendImage decides whether an Omni response should include an image.
// headerOverride, when true, forces an image regardless of the emission
// rate; otherwise the decision is a random roll gated by
// Configuration.ImageEmissionRate. Always false outside Omni mode.
func (s *SimContext) ShouldSendImage(headerOverride bool) bool {
	cfg := s.Config()
	if !cfg.Omni {
		return false
	}
	if headerOverride {
		return true
	}
	return cfg.ImageEmissionRate > 0 && s.Random.RandomInt(1, 100) <= cfg.ImageEmissionRate
}

// MooncakeEngineMap returns the dp_rank -> {engine_id} map served by /query,
// generating it once so the engine ids stay stable for the simulator's
// lifetime.
func (s *SimContext) MooncakeEngineMap() map[string]map[string]string {
	s.mooncakeEnginesOnce.Do(func() {
		dpSize := s.Config().DPSize
		engines := make(map[string]map[string]string, dpSize)
		for rank := 0; rank < dpSize; rank++ {
			engines[strconv.Itoa(rank)] = map[string]string{
				"engine_id": s.Random.GenerateUUIDString(),
			}
		}
		s.mooncakeEngines = engines
	})
	return s.mooncakeEngines
}

// RequestStarted records that req has begun processing: increments the
// running-request metric and, if req targets a LoRA, stamps its LoRA ID and
// marks the LoRA as running.
func (s *SimContext) RequestStarted(req api.Request, queued bool) {
	s.nRunningReqs.Add(1)
	common.WriteToChannel(s.metricsBus.RequestRunning, metrics.RequestRunning{}, s.logger)

	dispModel := req.GetDisplayedModel()
	if req.IsModelLoRA() {
		req.SetModelLoraID(s.GetLoraID(dispModel))
		common.WriteToChannel(s.metricsBus.LoRAChanged,
			metrics.LoRAChanged{Model: dispModel, State: metrics.LoRARunning, Queued: queued}, s.logger)
	}
}

// GetResponseTokens generates response tokens for req from the configured dataset.
func (s *SimContext) GetResponseTokens(req api.Request) (*api.Tokenized, string, error) {
	if text, ok := req.(*endpoint.TextCompletionsRequest); ok && text.IsEchoOnly() {
		// The HTTP response builder supplies the prompt for each choice.
		return &api.Tokenized{}, common.LengthFinishReason, nil
	}
	return s.dataset.GetResponseTokens(req)
}

// RandomResponses reports whether the dataset generates the predefined random text.
func (s *SimContext) RandomResponses() bool {
	_, ok := s.dataset.(*dataset.DefaultDataset)
	return ok
}

// KVCacheOnRequestStart records req's arrival in the KV cache, if enabled. A
// request with less than minHitRate of its prompt cached is not added to the
// cache, and started is false.
func (s *SimContext) KVCacheOnRequestStart(req api.Request, minHitRate float64) (metrics.PrefixCacheQueried, bool, *api.Error) {
	if !s.Config().KVCache.EnableKVCache {
		return metrics.PrefixCacheQueried{}, true, nil
	}
	stat, started, err := s.kvcacheHelper.OnRequestStart(req, minHitRate)
	if err != nil {
		serverError := api.NewError(err.Error(), fasthttp.StatusInternalServerError, nil)
		return metrics.PrefixCacheQueried{}, false, &serverError
	}
	return stat, started, nil
}

// KVCacheOnTokenGenerated caches the blocks completed by the request's prompt and
// outputTokens, the output tokens already fed back as input. The last emitted
// token is never fed back, so callers exclude it.
func (s *SimContext) KVCacheOnTokenGenerated(req api.Request, outputTokens []uint32) {
	if !s.Config().KVCache.EnableKVCache {
		return
	}
	err := s.kvcacheHelper.OnTokenGenerated(req, outputTokens)
	if err != nil {
		s.logger.Error(err, "kv cache failed to append generated blocks")
	}
}

// KVCacheOnRequestEnd records the request's completion in the KV cache, if enabled.
func (s *SimContext) KVCacheOnRequestEnd(requestID string) {
	if !s.Config().KVCache.EnableKVCache {
		return
	}
	if err := s.kvcacheHelper.OnRequestEnd(requestID); err != nil {
		s.logger.Error(err, "kv cache failed to process request end")
	}
}

// timeToFirstToken returns how long a worker waits for the first token. It
// includes the KV transfer of a remote prefill only if the request did not
// wait for it in the queue.
func (s *SimContext) timeToFirstToken(params *TTFTParams) time.Duration {
	if params.DoRemotePrefill && !s.Engine.QueuesKVTransfer() {
		return s.latencyCalc().GetKVTransferTime(params.PromptTokens)
	}
	return s.latencyCalc().GetTimeToFirstToken(params)
}

// simulateTTFT waits for the time to first token and returns false if done is
// closed first.
func (s *SimContext) simulateTTFT(respCtx endpoint.ResponseContext, done <-chan struct{}) bool {
	reqCtx := respCtx.RequestContext()
	if responseAbandoned(reqCtx) {
		return false
	}
	// time to first token delay
	params := TTFTParams{
		PromptTokens:       respCtx.UsageData().PromptTokens,
		CachedPromptTokens: respCtx.NumberCachedPromptTokens(),
		DoRemotePrefill:    respCtx.DoRemotePrefill(),
		RunningReqs:        s.nRunningReqs.Load(),
	}
	started := metrics.PrefillStarted{QueueTime: reqCtx.QueueTime()}
	if params.DoRemotePrefill {
		started.RemotePrefillTokens = params.PromptTokens - params.CachedPromptTokens
	}
	common.WriteToChannel(s.metricsBus.PrefillStarted, started, s.logger)
	var ttft time.Duration
	if s.steps.enabled() && !params.DoRemotePrefill && s.encoderCache == nil {
		start := time.Now()
		// a full cache hit still computes the last prompt token, for the first output token
		if !s.steps.simulatePrefill(reqCtx, max(params.PromptTokens-params.CachedPromptTokens, 1)) {
			return false
		}
		ttft = time.Since(start)
	} else {
		ttft = s.timeToFirstToken(&params) + s.encodeMMItems(respCtx.MMItems())
		if !sleepUnlessDone(ttft, done) {
			return false
		}
	}
	reqCtx.SetTimeToFirstToken(time.Since(reqCtx.StartProcessingTime()).Seconds())
	generationTokens := 1
	if endpoint.RespIsEmpty(respCtx) {
		generationTokens = 0
	}
	common.WriteToChannel(s.metricsBus.PrefillEnded,
		metrics.PrefillEnded{
			PromptTokens:       params.PromptTokens,
			CachedPromptTokens: params.CachedPromptTokens,
			DoRemotePrefill:    params.DoRemotePrefill,
			GenerationTokens:   generationTokens,
			PrefillDuration:    ttft.Seconds(),
			TimeToFirstToken:   reqCtx.TimeToFirstToken(),
			IsStreaming:        respCtx.RequestContext().Request().IsStream(),
		}, s.logger)
	return true
}

// encodeMMItems records a request's multimodal items in the encoder cache and
// returns how long the request waits until all of them are encoded.
func (s *SimContext) encodeMMItems(items []endpoint.MMItem) time.Duration {
	if s.encoderCache == nil {
		return 0
	}
	now := time.Now()
	return s.encoderCache.encode(items, now, s.latencyCalc().GetEncodeLatency).Sub(now)
}

// simulateImageGenerationLatency waits for the image generation latency and
// returns false if done is closed first.
func (s *SimContext) simulateImageGenerationLatency(done <-chan struct{}) bool {
	latency := s.latencyCalc().GetImageGenerationLatency()
	if latency <= 0 {
		return true
	}
	return sleepUnlessDone(latency, done)
}

// simulateInterTokenLatency moves due one inter-token latency later and waits until
// then, so that timer overshoot does not add up over a response. It returns false if
// done is closed first.
func (s *SimContext) simulateInterTokenLatency(due *time.Time, done <-chan struct{}) bool {
	perTokenLatency := s.latencyCalc().GetInterTokenLatency(&InterTokenParams{
		RunningReqs: s.nRunningReqs.Load()})
	*due = due.Add(perTokenLatency)
	if !sleepUnlessDone(time.Until(*due), done) {
		return false
	}
	common.WriteToChannel(s.metricsBus.TokenGenerated,
		metrics.TokenGenerated{InterTokenLatency: perTokenLatency.Seconds()}, s.logger)
	return true
}

// sleepUnlessDone waits for d and reports whether done stayed open. It checks
// done even when d <= 0, so loops without latency still stop. done may be nil.
func sleepUnlessDone(d time.Duration, done <-chan struct{}) bool {
	select {
	case <-done:
		return false
	default:
	}
	if d <= 0 {
		return true
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
		return true
	case <-done:
		return false
	}
}

// CreateModelsResponse creates and returns ModelResponse for the current state, returned array of models contains the base model + LoRA adapters if exist
func (s *SimContext) CreateModelsResponse() *api.ModelsResponse {
	modelsResp := api.ModelsResponse{Object: "list", Data: []api.ModelsResponseModelInfo{}}
	maxModelLen := s.Config().MaxModelLen

	// Advertise every public model alias
	for _, alias := range s.Config().ServedModelNames {
		modelsResp.Data = append(modelsResp.Data, api.ModelsResponseModelInfo{
			ID:          alias,
			Object:      api.ObjectModel,
			Created:     time.Now().Unix(),
			OwnedBy:     s.Config().EngineName,
			Root:        s.Config().Model,
			Parent:      nil,
			MaxModelLen: &maxModelLen,
		})
	}

	// add LoRA adapter's info
	parent := s.Config().ServedModelNames[0]
	for _, lora := range s.getLoras() {
		modelsResp.Data = append(modelsResp.Data, api.ModelsResponseModelInfo{
			ID:      lora,
			Object:  api.ObjectModel,
			Created: time.Now().Unix(),
			OwnedBy: s.Config().EngineName,
			Root:    s.getLoraPath(lora),
			Parent:  &parent,
		})
	}

	return &modelsResp
}

// CreateEmbeddings computes embedding vectors for req: token-id input is
// used directly, text input is tokenized via the configured tokenizer.
// Embeddings are stub vectors derived from the resulting tokens, encoded as
// base64 when req.EncodingFormat is "base64".
func (s *SimContext) CreateEmbeddings(req *api.EmbeddingRequest) (*api.EmbeddingResponse, *api.Error) {
	if req.Input.Len() == 0 {
		err := api.NewError("input is required and must be a non-empty string or array", fasthttp.StatusBadRequest, nil)
		return nil, &err
	}
	model := req.Model
	if model == "" {
		model = s.Config().ServedModelNames[0]
	}
	dim := s.Config().DefaultEmbeddingDimensions
	if req.Dimensions != nil {
		if *req.Dimensions < 1 {
			err := api.NewError("dimensions must be at least 1", fasthttp.StatusBadRequest, nil)
			return nil, &err
		}
		if maxDims := s.Config().MaxEmbeddingDimensions; *req.Dimensions > maxDims {
			err := api.NewError(fmt.Sprintf("dimensions must be at most %d, got %d", maxDims, *req.Dimensions), fasthttp.StatusBadRequest, nil)
			return nil, &err
		}
		dim = *req.Dimensions
	}
	inputLimit, apiErr := s.Engine.EmbeddingInputLimit(req, s.Config().MaxModelLen)
	if apiErr != nil {
		return nil, apiErr
	}
	useBase64 := req.EncodingFormat == "base64"

	var data []api.EmbeddingDataItem
	var totalTokens int

	if req.Input.IsTokenInput() {
		for i, tokIDs := range req.Input.TokenInputs() {
			keep, err := inputLimit(len(tokIDs), false)
			if err != nil {
				return nil, err
			}
			tokens := make([]uint32, keep)
			for j, id := range tokIDs[:keep] {
				if id < 0 {
					id = 0
				}
				tokens[j] = uint32(id)
			}
			totalTokens += len(tokens)
			data = append(data, newEmbeddingDataItem(i, tokens, dim, useBase64))
		}
	} else {
		for i, text := range req.Input.TextInputs() {
			if text == "" {
				err := api.NewError("input cannot be an empty string", fasthttp.StatusBadRequest, nil)
				return nil, &err
			}
			tokens, _, terr := s.Tokenizer.Tokenize(api.TokenizeRequest{Prompt: &text})
			if terr != nil {
				if badRequest := endpoint.RenderBadRequest(terr); badRequest != nil {
					return nil, badRequest
				}
				err := api.NewError("Failed to tokenize input, "+terr.Error(), fasthttp.StatusInternalServerError, nil)
				return nil, &err
			}
			keep, err := inputLimit(len(tokens), true)
			if err != nil {
				return nil, err
			}
			tokens = tokens[:keep]
			totalTokens += len(tokens)
			data = append(data, newEmbeddingDataItem(i, tokens, dim, useBase64))
		}
	}

	return &api.EmbeddingResponse{
		Object: "list",
		Data:   data,
		Model:  model,
		Usage: api.EmbeddingResponseUsage{
			PromptTokens: totalTokens,
			TotalTokens:  totalTokens,
		},
	}, nil
}

func newEmbeddingDataItem(index int, tokens []uint32, dim int, useBase64 bool) api.EmbeddingDataItem {
	embedding := common.BuildStubEmbedding(tokens, dim)
	item := api.EmbeddingDataItem{Object: "embedding", Index: index}
	if useBase64 {
		item.Embedding = api.EncodeEmbeddingBase64(embedding)
	} else {
		item.Embedding = embedding
	}
	return item
}
