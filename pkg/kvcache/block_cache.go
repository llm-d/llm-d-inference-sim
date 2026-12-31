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

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"strconv"
	"strings"
	"sync"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
)

const (
	capacityError      = "the kv cache does not have sufficient capacity to store this request"
	topicNamePrefix    = "kv"
	topicNameSeparator = "@"
)

var errCapacity = errors.New(capacityError)

// Request defines the interface for requests that can be stored in the block cache
// contains sub-set of openai server api request fields that are relevant for the block cache
type Request interface {
	GetRequestID() string
	GetDisplayedModel() string
	GetLoraName() *string
	GetLoraID() *int
	GetCacheSalt() *string
	MMFeatures() *api.RenderMMFeatures
}

type blockKey struct {
	hash      uint64
	modelName string
}

// blockCache represents a thread-safe cache for blocks with eviction policy
type blockCache struct {
	mu              sync.RWMutex
	requestToBlocks map[string][]blockKey // request id -> array of it blocks (block hashes)
	usedBlocks      map[blockKey]int      // block hash -> reference count
	unused          *unusedBlocks         // blocks no running request uses, in eviction order
	blockToTokens   map[blockKey][]uint32 // block hash -> block tokens
	cpuTier         *cpuTier              // copies of prompt blocks in CPU memory
	maxBlocks       int                   // maximum number of blocks in the cache
	blockSize       int                   // tokens per block
	eventSender     *KVEventSender        // emits kv events
	eventChan       common.Channel[Event] // channel for asynchronous event processing
	metrics         *metrics.MetricsBus   // event-bus emitter for KV-cache-usage / prefix-cache stats
	logger          logr.Logger
	disabled        bool // indicated whether the cache is disabled
}

// newBlockCache creates a new blockCache with the specified maximum number of blocks
func newBlockCache(ctx context.Context, config *common.Configuration, logger logr.Logger,
	metrics *metrics.MetricsBus, encoder EventEncoder) (*blockCache, error) {
	if config.IP == "" {
		return nil, errors.New("IP should be defined in the environment (POD_IP)")
	}
	kvCfg := &config.KVCache

	eChan := common.Channel[Event]{
		Channel: make(chan Event, 10*(kvCfg.KVCacheSize+kvCfg.KVCacheCPUSize)),
		Name:    "block cache eventChan",
	}

	var publisher *common.Publisher
	var err error
	if kvCfg.ZMQEndpoint != "" {
		publisher, err = common.NewPublisher(ctx, kvCfg.ZMQEndpoint)
		if err != nil {
			return nil, err
		}
	}

	// A configured topic replaces the generated one verbatim; the same string
	// then feeds both the live publisher and the replayer below, so replayed
	// frames keep matching the live PUB stream.
	topic := kvCfg.ZMQTopic
	if topic == "" {
		topic = CreateKVEventsTopic(config.IP, config.Port, config.Model)
	}

	var replayer *kvEventsReplayer
	if kvCfg.KVEventsReplayEndpoint != "" {
		replayer = newKVEventsReplayer(kvCfg.KVEventsReplayEndpoint, topic, kvCfg.KVEventsReplayQueueSize, logger)
	}

	var dropRNG *common.Random
	if kvCfg.KVEventDropRate > 0 && kvCfg.KVEventDropRate < 1 {
		dropRNG = common.NewRandom(config.Seed, config.Port)
	}

	eventSender := NewKVEventSender(publisher, topic, eChan, kvCfg.EventBatchSize,
		kvCfg.KVEventFlushInterval, kvCfg.KVEventDelay, kvCfg.KVEventDropRate, dropRNG,
		encoder, config.Rank, logger, replayer)

	bCache := blockCache{
		requestToBlocks: make(map[string][]blockKey),
		usedBlocks:      make(map[blockKey]int),
		unused:          newUnusedBlocks(),
		blockToTokens:   make(map[blockKey][]uint32),
		cpuTier:         newCPUTier(kvCfg.KVCacheCPUSize),
		maxBlocks:       kvCfg.KVCacheSize,
		blockSize:       kvCfg.TokenBlockSize,
		eventChan:       eChan,
		metrics:         metrics,
		eventSender:     eventSender,
		logger:          logger,
	}

	return &bCache, nil
}

func (bc *blockCache) start(ctx context.Context) {
	bc.logger.V(logging.INFO).Info("Starting KV cache")
	err := bc.eventSender.Run(ctx)
	if err != nil {
		bc.logger.Error(err, "Sender stopped with error")
	}
}

func (bc *blockCache) discard() {
	bc.logger.V(logging.INFO).Info("Discarding KV cache")

	bc.mu.Lock()
	defer bc.mu.Unlock()

	bc.disabled = true

	bc.requestToBlocks = make(map[string][]blockKey)
	bc.usedBlocks = make(map[blockKey]int)
	bc.unused = newUnusedBlocks()
	bc.blockToTokens = make(map[blockKey][]uint32)
	bc.cpuTier = newCPUTier(bc.cpuTier.maxBlocks)

	common.WriteToChannel(bc.eventChan,
		Event{Action: ActionAllBlocksCleared},
		bc.logger)
	// finishRequest reports no usage for the requests that held these blocks.
	if bc.metrics != nil {
		common.WriteToChannel(bc.metrics.KVCacheUsage, metrics.KVCacheUsageChanged{}, bc.logger)
	}
}

func (bc *blockCache) activate() {
	bc.logger.V(logging.INFO).Info("Activating KV cache")

	bc.mu.Lock()
	defer bc.mu.Unlock()

	bc.disabled = false
}

// cachedBlocks returns how many of blockHashes are in the cache for modelName,
// without changing the cache.
func (bc *blockCache) cachedBlocks(modelName string, blockHashes []uint64) int {
	bc.mu.RLock()
	defer bc.mu.RUnlock()

	if bc.disabled {
		return 0
	}
	n := 0
	for _, blockHash := range blockHashes {
		bKey := blockKey{hash: blockHash, modelName: modelName}
		if _, exists := bc.usedBlocks[bKey]; exists {
			n++
		} else if bc.unused.contains(bKey) {
			n++
		}
	}
	return n
}

// offloadedBlocks returns how many of the leading blockHashes are in the CPU
// tier for modelName, without changing the tier.
func (bc *blockCache) offloadedBlocks(modelName string, blockHashes []uint64) int {
	bc.mu.RLock()
	defer bc.mu.RUnlock()

	return bc.cpuTier.hits(promptKeys(modelName, blockHashes))
}

// offload copies the blocks of a prompt to the CPU tier, except those already
// there. The GPU cache held the first numCached blocks, and offload returns how
// many of the blocks right after them the tier held.
func (bc *blockCache) offload(modelName string, blockHashes []uint64, numCached int) int {
	bc.mu.Lock()
	defer bc.mu.Unlock()

	if bc.disabled {
		return 0
	}
	prompt := promptKeys(modelName, blockHashes)
	hits := bc.cpuTier.hits(prompt[numCached:])
	stored, evicted := bc.cpuTier.store(prompt)
	if len(evicted) > 0 {
		hashes := make([]uint64, len(evicted))
		for i, block := range evicted {
			hashes[i] = block.hash
		}
		common.WriteToChannel(bc.eventChan, Event{Action: ActionRemove, Hashes: hashes, Medium: MediumCPU}, bc.logger)
	}
	// As in vLLM, each block has its own event, which names only its hash.
	for _, block := range stored {
		common.WriteToChannel(bc.eventChan,
			Event{Action: ActionStore, Hashes: []uint64{block.hash}, Tokens: []uint32{}, Medium: MediumCPU}, bc.logger)
	}
	return hits
}

func promptKeys(modelName string, blockHashes []uint64) []blockKey {
	keys := make([]blockKey, len(blockHashes))
	for i, blockHash := range blockHashes {
		keys[i] = blockKey{hash: blockHash, modelName: modelName}
	}
	return keys
}

// startRequest adds a request with its associated block hashes to the cache
// and returns the number of blocks that were already in the cache
func (bc *blockCache) startRequest(req Request, blockHashes []uint64, blockTokens [][]uint32) (int, error) {
	bc.mu.Lock()
	defer bc.mu.Unlock()

	if bc.disabled {
		bc.logger.V(logging.TRACE).Info("KV cache is disabled, request is not added to the kv cache")
		return 0, nil
	}

	if _, exists := bc.requestToBlocks[req.GetRequestID()]; exists {
		// request with the same id already exists
		return 0, fmt.Errorf("request already exists for id %s", req.GetRequestID())
	}

	numCached, err := bc.storeBlocks(req, nil, 0, blockHashes, blockTokens)
	if err != nil {
		return 0, err
	}

	// store the request mapping
	// store blockKeys and not only plain uint64
	bc.requestToBlocks[req.GetRequestID()] = make([]blockKey, len(blockHashes))
	for i, blockHash := range blockHashes {
		bKey := blockKey{hash: blockHash, modelName: req.GetDisplayedModel()}
		bc.requestToBlocks[req.GetRequestID()][i] = bKey
	}

	return numCached, nil
}

// requestBlocks returns the number of blocks associated with a request and the
// last block hash. If the request does not exist, returns false in the third
// return value
func (bc *blockCache) requestBlocks(requestID string) (count int, last uint64, exists bool) {
	bc.mu.RLock()
	defer bc.mu.RUnlock()
	blocks, requestExists := bc.requestToBlocks[requestID]
	if requestExists && len(blocks) > 0 {
		return len(blocks), blocks[len(blocks)-1].hash, true
	}
	return 0, 0, requestExists
}

// appendBlocks adds new blocks to the cache for a request, and updates the
// request's block list.
// numCached is the block count the caller read before computing the new
// blocks; if the request's blocks changed since, nothing is stored.
func (bc *blockCache) appendBlocks(req Request, parent *uint64, numCached int, blockHashes []uint64, blockTokens [][]uint32) error {
	bc.mu.Lock()
	defer bc.mu.Unlock()

	if bc.disabled {
		bc.logger.V(logging.TRACE).Info("KV cache is disabled, blocks are not added to the kv cache")
		return nil
	}

	blocks, requestExists := bc.requestToBlocks[req.GetRequestID()]
	if !requestExists || len(blocks) != numCached {
		return nil
	}

	_, err := bc.storeBlocks(req, parent, numCached, blockHashes, blockTokens)
	if err != nil {
		if errors.Is(err, errCapacity) {
			// the missing blocks are retried on the next token
			bc.logger.V(logging.DEBUG).Info("KV cache full, generated blocks not stored", "request-id", req.GetRequestID())
			return nil
		}
		return err
	}

	for _, blockHash := range blockHashes {
		bKey := blockKey{hash: blockHash, modelName: req.GetDisplayedModel()}
		bc.requestToBlocks[req.GetRequestID()] = append(bc.requestToBlocks[req.GetRequestID()], bKey)
	}

	return nil
}

// storeBlocks adds the given blocks to the cache and returns how many were
// already cached. parent is the hash of the block before them, or nil if they
// start the chain, and firstBlock is the first one's index in the request.
// The caller must hold bc.mu.
func (bc *blockCache) storeBlocks(req Request, parent *uint64, firstBlock int, blockHashes []uint64,
	blockTokens [][]uint32) (numCached int, err error) {
	if len(blockHashes) != len(blockTokens) {
		return 0, fmt.Errorf("invalid input parameters, %d block hashes, %d block tokens", len(blockHashes), len(blockTokens))
	}

	// divide list of blocks to three lists:
	// blockAlreadyInUse - blocks, which are already used by currently running request
	// blockToMoveToUsed - blocks, which were used in the past
	// blocksToAdd - new blocks
	// blocksToAdd holds new blocks paired with their original blockTokens index,
	// so that tokens can be written after the capacity check (avoiding orphaned
	// blockToTokens entries if the check returns an error).
	type newBlock struct {
		key      blockKey
		tokenIdx int
	}
	blocksToAdd := make([]newBlock, 0)
	blockToMoveToUsed := make([]blockKey, 0)
	blockAlreadyInUse := make([]blockKey, 0)

	// first step - ensure that there is enough space for all blocks
	// count number of new blocks + number of blocks that are in the unused blocks
	// don't update the data until we are sure that it's ok

	// lastCachedIdx is the position of the last block in blockHashes that was
	// already in the cache. Used below to set parent_block_hash on the store event.
	// Block hashes form a chained prefix sequence, so cached blocks always appear
	// as a contiguous leading prefix — the parent of the first new block is
	// always blockHashes[lastCachedIdx].
	lastCachedIdx := -1
	for i, blockHash := range blockHashes {
		bKey := blockKey{hash: blockHash, modelName: req.GetDisplayedModel()}
		if bc.unused.contains(bKey) {
			blockToMoveToUsed = append(blockToMoveToUsed, bKey)
			lastCachedIdx = i
		} else if _, exists := bc.usedBlocks[bKey]; !exists {
			// new block — record its index so tokens can be written after
			// the capacity check passes, preventing orphaned entries on error.
			blocksToAdd = append(blocksToAdd, newBlock{key: bKey, tokenIdx: i})
		} else {
			blockAlreadyInUse = append(blockAlreadyInUse, bKey)
			lastCachedIdx = i
		}
	}

	if len(bc.usedBlocks)+len(blocksToAdd)+len(blockToMoveToUsed) > bc.maxBlocks {
		return 0, errCapacity
	}

	// for blocks that are already in use - update the reference
	for _, block := range blockAlreadyInUse {
		bc.usedBlocks[block] += 1
	}

	// for block used in the past - move them to the used blocks collection
	for _, block := range blockToMoveToUsed {
		bc.usedBlocks[block] = 1
		bc.unused.remove(block)
	}

	// Evict the least recently freed unused block when the cache is full.
	hashes := []uint64{}
	tokens := []uint32{}
	mmItems := sortedMMItems(req.MMFeatures())
	var mmKeys [][]MMExtraKey

	for _, block := range blocksToAdd {
		if len(bc.usedBlocks)+bc.unused.len() == bc.maxBlocks {
			// cache is full but contains unused blocks (the capacity check above ensures it) -
			// evict one block
			evictHash, _ := bc.unused.evict()
			common.WriteToChannel(bc.eventChan,
				Event{Action: ActionRemove, Hashes: []uint64{evictHash.hash},
					Tokens: bc.blockToTokens[evictHash]},
				bc.logger)
			delete(bc.blockToTokens, evictHash)
		}

		// Commit tokens now that capacity is confirmed.
		bc.blockToTokens[block.key] = blockTokens[block.tokenIdx]

		// Add the new block
		bc.usedBlocks[block.key] = 1

		hashes = append(hashes, block.key.hash)
		tokens = append(tokens, bc.blockToTokens[block.key]...)
		if mmItems != nil {
			mmKeys = append(mmKeys, blockMMExtraKeys(mmItems, bc.blockSize, firstBlock+block.tokenIdx))
		}
	}

	if len(hashes) > 0 {
		// parent is the last already-cached block; nil when all blocks are new.
		var parentHash *uint64
		if lastCachedIdx >= 0 {
			ph := blockHashes[lastCachedIdx]
			parentHash = &ph
		} else {
			parentHash = parent
		}
		// The salt belongs to the request's first block only; a store event that
		// continues a cached prefix inherits it through the parent hash.
		var cacheSalt *string
		if parentHash == nil {
			cacheSalt = req.GetCacheSalt()
		}
		common.WriteToChannel(bc.eventChan,
			Event{
				Action:      ActionStore,
				Hashes:      hashes,
				Tokens:      tokens,
				ParentHash:  parentHash,
				LoraName:    req.GetLoraName(),
				LoraID:      req.GetLoraID(),
				CacheSalt:   cacheSalt,
				MMExtraKeys: mmKeys,
			}, bc.logger)
	}

	if bc.metrics != nil {
		perc := float64(len(bc.usedBlocks)) / float64(bc.maxBlocks)
		common.WriteToChannel(bc.metrics.KVCacheUsage, metrics.KVCacheUsageChanged{
			KVCacheUsagePerc: perc,
		}, bc.logger)
	}
	return len(blockAlreadyInUse) + len(blockToMoveToUsed), nil
}

// finishRequest processes the completion of a request, decreasing reference counts
func (bc *blockCache) finishRequest(requestID string) error {
	bc.mu.Lock()
	defer bc.mu.Unlock()

	if bc.disabled {
		bc.logger.V(logging.TRACE).Info("KV cache is disabled, request completion is not processed by the kv cache")
		return nil
	}

	// Get blocks associated with this request
	blockHashes, exists := bc.requestToBlocks[requestID]
	if !exists {
		return nil
	}

	// Decrease reference count for each block
	errBlocks := make([]blockKey, 0)
	freed := make([]blockKey, 0, len(blockHashes))
	for _, blockHash := range blockHashes {
		if refCount, exists := bc.usedBlocks[blockHash]; exists {
			if refCount > 1 {
				// this block is in use by another request, just update reference count
				bc.usedBlocks[blockHash] = refCount - 1
			} else {
				// this was the last block usage - move this block to unused
				delete(bc.usedBlocks, blockHash)
				freed = append(freed, blockHash)
			}
		} else {
			errBlocks = append(errBlocks, blockHash)
		}
	}
	bc.unused.add(freed)

	if bc.metrics != nil {
		perc := float64(len(bc.usedBlocks)) / float64(bc.maxBlocks)
		common.WriteToChannel(bc.metrics.KVCacheUsage, metrics.KVCacheUsageChanged{
			KVCacheUsagePerc: perc,
		}, bc.logger)
	}

	// Remove the request mapping
	delete(bc.requestToBlocks, requestID)

	if len(errBlocks) > 0 {
		var builder strings.Builder

		for i, b := range errBlocks {
			if i > 0 {
				builder.WriteString(", ")
			}
			fmt.Fprintf(&builder, "%d(%s)", b.hash, b.modelName)
		}
		return fmt.Errorf("not existing blocks %s for request %s", builder.String(), requestID)
	}

	return nil
}

// GetStats returns current cache statistics (for testing/debugging)
func (bc *blockCache) getStats() (int, int, int) {
	bc.mu.RLock()
	defer bc.mu.RUnlock()

	return len(bc.requestToBlocks), len(bc.usedBlocks) + bc.unused.len(), bc.unused.len()
}

// getBlockInfo returns reference count and if it's in the cache for a specific block (for testing)
// if block is in use by currently running requests the count will be positive, boolean is true
// if block is in the unused list - count is 0, boolean is true
// if block is not in both collections - count is 0, boolean is false
func (bc *blockCache) getBlockInfo(blockHash blockKey) (int, bool) {
	bc.mu.RLock()
	defer bc.mu.RUnlock()

	refCount, exists := bc.usedBlocks[blockHash]
	if exists {
		return refCount, true
	}
	if bc.unused.contains(blockHash) {
		return 0, true
	}

	return 0, false
}

// CreateKVEventsTopic builds the default ZMQ topic used to publish KV-cache
// events. KVCacheConfig.ZMQTopic replaces it verbatim when set.
//
// The format is: kv@<pod-ip>:<serving-port>@<model-name>
//
// The <ip>:<port> pair matches how the EPP prefix-cache scorer addresses pods
// (as <Address>:<Port>), so the block index can look up the pod that owns a
// cached block. The serving port is the port each simulator instance serves on
// (config.Port, offset per rank when one process hosts multiple ranks), so
// each data-parallel rank publishes on its own topic.
func CreateKVEventsTopic(ip string, port int, model string) string {
	return topicNamePrefix + topicNameSeparator + ip + ":" + strconv.Itoa(port) + topicNameSeparator + model
}

// mmItem is a multimodal item's identifier and its token range [offset, limit).
type mmItem struct {
	identifier    string
	offset, limit int
}

// sortedMMItems returns the request's multimodal items in placeholder order,
// or nil when it has none.
func sortedMMItems(features *api.RenderMMFeatures) []mmItem {
	if features == nil {
		return nil
	}
	var items []mmItem
	for modality, hashes := range features.MMHashes {
		placeholders := features.MMPlaceholders[modality]
		for i := 0; i < len(hashes) && i < len(placeholders); i++ {
			items = append(items, mmItem{hashes[i], placeholders[i].Offset, placeholders[i].Offset + placeholders[i].Length})
		}
	}
	sort.SliceStable(items, func(i, j int) bool { return items[i].offset < items[j].offset })
	return items
}

// blockMMExtraKeys returns the items that block overlaps, each with its offset
// relative to the block start, as vLLM lists them in the block's extra keys.
func blockMMExtraKeys(items []mmItem, blockSize, block int) []MMExtraKey {
	start, end := block*blockSize, (block+1)*blockSize
	var keys []MMExtraKey
	for _, item := range items {
		if item.offset < end && start < item.limit {
			keys = append(keys, MMExtraKey{Identifier: item.identifier, Offset: item.offset - start})
		}
	}
	return keys
}
