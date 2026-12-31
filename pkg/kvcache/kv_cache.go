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
package kvcache

// contains all logic relevant to KV-cache support
import (
	"context"
	"errors"
	"fmt"
	"hash/fnv"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	"github.com/llm-d/llm-d-router/pkg/kvcache/kvblock"
)

type KVCacheHelper struct {
	tokenizer       tokenizer.Tokenizer
	tokensProcessor kvblock.TokenProcessor // turns tokens to kv block keys
	logger          logr.Logger
	blockCache      *blockCache
	blockSize       int
	cpuTier         bool // the cache has a CPU tier
	hashSeed        string
	metrics         *metrics.MetricsBus
}

func NewKVCacheHelper(ctx context.Context, config *common.Configuration, logger logr.Logger,
	tokenizer tokenizer.Tokenizer, metrics *metrics.MetricsBus, encoder EventEncoder) (*KVCacheHelper, error) {
	if config.IP == "" {
		return nil, errors.New("IP should be defined in the environment (POD_IP) for KV cache to work")
	}

	tokenProcConfig := kvblock.DefaultTokenProcessorConfig()
	tokenProcConfig.BlockSizeTokens = config.KVCache.TokenBlockSize
	if config.KVCache.HashSeed != "" {
		tokenProcConfig.HashSeed = config.KVCache.HashSeed
	}
	tokensProcessor, err := kvblock.NewChunkedTokenDatabase(tokenProcConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to create tokens processor: %w", err)
	}

	blockCache, err := newBlockCache(ctx, config, logger, metrics, encoder)
	if err != nil {
		return nil, fmt.Errorf("failed to create block cache: %w", err)
	}

	return &KVCacheHelper{
		tokenizer:       tokenizer,
		tokensProcessor: tokensProcessor,
		blockCache:      blockCache,
		logger:          logger,
		blockSize:       config.KVCache.TokenBlockSize,
		cpuTier:         config.KVCache.KVCacheCPUSize > 0,
		hashSeed:        tokenProcConfig.HashSeed,
		metrics:         metrics,
	}, nil
}

// Run starts the helper.
func (h *KVCacheHelper) Run(ctx context.Context) {
	if r := h.blockCache.eventSender.replayer; r != nil {
		if _, err := r.listen(ctx); err != nil {
			h.logger.Error(err, "KV events replayer failed to bind, replay will be unavailable")
		} else {
			go func() {
				if err := r.serve(ctx); err != nil {
					h.logger.Error(err, "KV events replayer stopped with error")
				}
			}()
		}
	}
	h.blockCache.start(ctx)
}

func (h *KVCacheHelper) Discard() {
	h.blockCache.discard()
}

func (h *KVCacheHelper) Activate() {
	h.blockCache.activate()
}

// OnRequestStart adds req to the cache and reports how much of its prompt was
// already cached. A request with less than minHitRate of its prompt cached is
// rejected before it allocates blocks: it is not added, and started is false.
func (h *KVCacheHelper) OnRequestStart(req api.Request, minHitRate float64) (stats metrics.PrefixCacheQueried,
	started bool, err error) {
	h.logger.V(logging.TRACE).Info("KV cache - process request")

	tokens := req.TokenizedPrompt().Tokens

	// compute per-block extra features from multimodal metadata (if present).
	var extraFeatures []*kvblock.BlockExtraFeatures
	mmFeatures := req.MMFeatures()

	if mmFeatures != nil {
		extraFeatures = kvblock.ComputeBlockExtraFeatures(
			mmFeatures.MMHashes, h.convertMMPlaceholders(mmFeatures.MMPlaceholders),
			h.blockSize, len(tokens))
	}

	// get block keys; a salted request starts its chain from a salt-specific
	// root, so only requests with the same salt share cached blocks
	parent := kvblock.EmptyBlockHash
	if salt := req.GetCacheSalt(); salt != nil {
		parent = h.saltedRootHash(req.GetDisplayedModel(), *salt)
	}
	blockKeys, err := h.tokensProcessor.TokensToKVBlockKeys(parent, tokens, req.GetDisplayedModel(), extraFeatures)
	if err != nil {
		return metrics.PrefixCacheQueried{}, false, fmt.Errorf("failed to convert tokens to block keys: %w", err)
	}
	h.logger.V(logging.TRACE).Info("Found tokens", "tokens", tokens, "block-keys", blockKeys)

	blockHashes := make([]uint64, len(blockKeys))
	blockTokens := make([][]uint32, len(blockKeys))
	for i, key := range blockKeys {
		blockHashes[i] = uint64(key)
		blockTokens[i] = tokens[i*h.blockSize : i*h.blockSize+h.blockSize]
	}

	// vLLM always recomputes the last prompt token to produce logits, and hits
	// are block-aligned, so a fully cached prompt whose length is a multiple of
	// the block size counts one block fewer than the blocks resident in the cache
	maxCachedTokens := max(0, len(tokens)-1) / h.blockSize * h.blockSize

	// A remote prefill sends every token that is not in GPU memory, so its
	// request loads nothing from the CPU tier.
	model := req.GetDisplayedModel()
	loadsFromCPU := h.cpuTier && !req.IsDoRemotePrefill()
	started = true
	nBlocksAlreadyInCache, nBlocksInCPU := 0, 0
	if minHitRate > 0 {
		nBlocksAlreadyInCache = h.blockCache.cachedBlocks(model, blockHashes)
		if loadsFromCPU {
			nBlocksInCPU = h.blockCache.offloadedBlocks(model, blockHashes[nBlocksAlreadyInCache:])
		}
		nBlocks := nBlocksAlreadyInCache + nBlocksInCPU
		started = hitRate(min(nBlocks*h.blockSize, maxCachedTokens), len(tokens)) >= minHitRate
	}
	if started {
		nBlocksAlreadyInCache, err = h.blockCache.startRequest(req, blockHashes, blockTokens)
		if err != nil {
			return metrics.PrefixCacheQueried{}, false, err
		}
		nBlocksInCPU = h.blockCache.offload(model, blockHashes, nBlocksAlreadyInCache)
		if !loadsFromCPU {
			nBlocksInCPU = 0
		}
	}

	gpuCachedTokens := min(nBlocksAlreadyInCache*h.blockSize, maxCachedTokens)
	cachedTokens := min((nBlocksAlreadyInCache+nBlocksInCPU)*h.blockSize, maxCachedTokens)
	req.SetNumberOfCachedPromptTokens(cachedTokens)
	req.SetNumberOfCPUCachedPromptTokens(cachedTokens - gpuCachedTokens)

	stats = metrics.PrefixCacheQueried{
		QueriedTokens:      len(tokens),
		CachedPromptTokens: cachedTokens,
		CPUCachedTokens:    cachedTokens - gpuCachedTokens,
	}
	if loadsFromCPU {
		stats.CPUQueriedTokens = len(tokens) - gpuCachedTokens
	}
	if h.metrics != nil {
		common.WriteToChannel(h.metrics.PrefixCacheQuery, stats, h.logger)
	}

	return stats, started, nil
}

// OnTokenGenerated caches the blocks completed by the request's prompt and
// outputTokens, the output tokens already fed back as input. The last emitted
// token is never fed back, so callers exclude it.
func (h *KVCacheHelper) OnTokenGenerated(req api.Request, outputTokens []uint32) error {
	prompt := req.TokenizedPrompt().Tokens
	numCached, lastHash, exists := h.blockCache.requestBlocks(req.GetRequestID())

	if !exists {
		return nil
	}

	numNewBlocks := (len(outputTokens)+len(prompt))/h.blockSize - numCached
	if numNewBlocks <= 0 {
		return nil
	}

	h.logger.V(logging.TRACE).Info("KV cache - appending new block", "request-id", req.GetRequestID())

	allTokens := make([]uint32, 0, len(prompt)+len(outputTokens))
	allTokens = append(allTokens, prompt...)
	allTokens = append(allTokens, outputTokens...)
	newTokens := allTokens[numCached*h.blockSize : (numCached+numNewBlocks)*h.blockSize]

	var extraFeatures []*kvblock.BlockExtraFeatures
	mmFeatures := req.MMFeatures()
	if mmFeatures != nil {
		extraFeatures = kvblock.ComputeBlockExtraFeatures(
			mmFeatures.MMHashes, h.convertMMPlaceholders(mmFeatures.MMPlaceholders),
			h.blockSize, (numCached+numNewBlocks)*h.blockSize)
		if extraFeatures != nil {
			extraFeatures = extraFeatures[numCached:]
		}
	}

	rootHash := kvblock.EmptyBlockHash
	if salt := req.GetCacheSalt(); salt != nil {
		rootHash = h.saltedRootHash(req.GetDisplayedModel(), *salt)
	}

	parent := rootHash
	if numCached > 0 {
		parent = kvblock.BlockHash(lastHash)
	}

	blockKeys, err := h.tokensProcessor.TokensToKVBlockKeys(parent, newTokens, req.GetDisplayedModel(), extraFeatures)
	if err != nil {
		return fmt.Errorf("failed to convert tokens to block keys: %w", err)
	}

	blockHashes := make([]uint64, len(blockKeys))
	blockTokens := make([][]uint32, len(blockKeys))
	for i, key := range blockKeys {
		blockHashes[i] = uint64(key)
		blockTokens[i] = newTokens[i*h.blockSize : (i+1)*h.blockSize]
	}

	var eventParent *uint64
	if numCached > 0 {
		eventParent = &lastHash
	}
	err = h.blockCache.appendBlocks(req, eventParent, numCached, blockHashes, blockTokens)
	if err != nil {
		return fmt.Errorf("failed to append block to cache: %w", err)
	}

	return nil
}

// hitRate is the fraction of a prompt of promptTokens tokens that is cached,
// or 0 for an empty prompt.
func hitRate(cachedTokens, promptTokens int) float64 {
	if promptTokens == 0 {
		return 0
	}
	return float64(cachedTokens) / float64(promptTokens)
}

func (h *KVCacheHelper) OnRequestEnd(requestID string) error {
	return h.blockCache.finishRequest(requestID)
}

// saltedRootHash is the chain root for a salted request. It covers the model,
// which the token processor only mixes in for an unsalted (empty) root.
func (h *KVCacheHelper) saltedRootHash(model, salt string) kvblock.BlockHash {
	hasher := fnv.New64a()
	for _, part := range []string{h.hashSeed, model, salt} {
		_, _ = hasher.Write([]byte(part))
		_, _ = hasher.Write([]byte{0})
	}
	root := hasher.Sum64()
	if kvblock.BlockHash(root) == kvblock.EmptyBlockHash {
		root++
	}
	return kvblock.BlockHash(root)
}

func (h *KVCacheHelper) convertMMPlaceholders(placeholders map[string][]api.RenderPlaceholder) map[string][]kvblock.PlaceholderRange {
	res := make(map[string][]kvblock.PlaceholderRange, len(placeholders))

	for k, prs := range placeholders {
		res[k] = make([]kvblock.PlaceholderRange, len(prs))
		for i, pr := range prs {
			res[k][i] = kvblock.PlaceholderRange{Offset: pr.Offset, Length: pr.Length}
		}
	}
	return res
}
