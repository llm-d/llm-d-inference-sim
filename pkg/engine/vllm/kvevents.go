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

package vllm

import (
	"cmp"
	"fmt"

	"github.com/llm-d/llm-d-router/pkg/kvevents"
	"github.com/vmihailenco/msgpack/v5"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/kvcache"
)

type msgpackBlockStoredEvent struct {
	//nolint:unused
	_msgpack        struct{} `msgpack:",as_array"`
	Tag             string
	BlockHashes     []any
	ParentBlockHash any
	TokenIds        []uint32
	BlockSize       int
	LoraID          *int    `msgpack:",omitempty"`
	Medium          *string `msgpack:",omitempty"`
	LoraName        *string `msgpack:",omitempty"`
	ExtraKeys       []any   `msgpack:",omitempty"`
}

type blockStoredEvent struct {
	kvcache.EventTag
	BlockHashes     []any    `msgpack:"block_hashes"`
	ParentBlockHash any      `msgpack:"parent_block_hash"`
	TokenIds        []uint32 `msgpack:"token_ids"`
	BlockSize       int      `msgpack:"block_size"`
	// No omitempty: vLLM declares lora_id and lora_name without a default.
	LoraID    *int    `msgpack:"lora_id"`
	Medium    *string `msgpack:"medium,omitempty"`
	LoraName  *string `msgpack:"lora_name"`
	ExtraKeys []any   `msgpack:"extra_keys,omitempty"`
	// Cache-spec metadata is reserved for forward compatibility.
	GroupIdx                 *int    `msgpack:"group_idx,omitempty"`
	KVCacheSpecKind          *string `msgpack:"kv_cache_spec_kind,omitempty"`
	KVCacheSpecSlidingWindow *int    `msgpack:"kv_cache_spec_sliding_window,omitempty"`
}

type msgpackBlockRemovedEvent struct {
	//nolint:unused
	_msgpack    struct{} `msgpack:",as_array"`
	Tag         string
	BlockHashes []any
	Medium      *string `msgpack:",omitempty"`
}

type blockRemovedEvent struct {
	kvcache.EventTag
	BlockHashes []any   `msgpack:"block_hashes"`
	Medium      *string `msgpack:"medium,omitempty"`
}

type msgpackAllBlocksClearedEvent struct {
	//nolint:unused
	_msgpack struct{} `msgpack:",as_array"`
	Tag      string
}

type allBlocksClearedEvent struct {
	kvcache.EventTag
}

// eventEncoder encodes KV-cache events in vLLM's wire format.
type eventEncoder struct {
	// mapFormat selects named-field maps (vLLM PR #42892) over positional arrays.
	mapFormat bool
	blockSize int
}

// NewKVEventEncoder returns the encoder for vLLM's KV-cache event format.
func (Engine) NewKVEventEncoder(cfg common.Configuration) (kvcache.EventEncoder, error) {
	return eventEncoder{
		mapFormat: cfg.KVCache.UseVllmMapEventFormat,
		blockSize: cfg.KVCache.TokenBlockSize,
	}, nil
}

// EncodeEvent marshals ev in vLLM's wire format.
//
// In the positional format a nil ParentHash is encoded as 0; in the map format
// it is encoded as msgpack nil, matching vLLM's ExternalBlockHash | None
// contract. VLLMAdapter maps nil back to 0 when parsing, so consumers see
// ParentHash == 0 for both formats when there is no cached parent.
func (e eventEncoder) EncodeEvent(ev kvcache.Event) ([]byte, error) {
	var event any

	switch ev.Action {
	case kvcache.ActionStore:
		medium := cmp.Or(ev.Medium, kvcache.MediumGPU)
		blockSize := e.blockSize
		if medium == kvcache.MediumCPU {
			// The CPU tier names only the hash of a block.
			blockSize = 0
		}
		if e.mapFormat {
			var parentBlockHash any
			if ev.ParentHash != nil {
				parentBlockHash = *ev.ParentHash
			}
			event = &blockStoredEvent{
				EventTag:        kvcache.EventTag{Tag: string(kvevents.EventTypeBlockStored)},
				BlockHashes:     convertUint64ToAnySlice(ev.Hashes),
				ParentBlockHash: parentBlockHash,
				TokenIds:        ev.Tokens,
				BlockSize:       blockSize,
				LoraID:          ev.LoraID,
				Medium:          &medium,
				LoraName:        ev.LoraName,
				ExtraKeys:       extraKeys(ev),
			}
			break
		}
		var parentBlockHash uint64
		if ev.ParentHash != nil {
			parentBlockHash = *ev.ParentHash
		}
		event = &msgpackBlockStoredEvent{
			Tag:             string(kvevents.EventTypeBlockStored),
			BlockHashes:     convertUint64ToAnySlice(ev.Hashes),
			ParentBlockHash: parentBlockHash,
			TokenIds:        ev.Tokens,
			BlockSize:       blockSize,
			LoraID:          ev.LoraID,
			Medium:          &medium,
			LoraName:        ev.LoraName,
			ExtraKeys:       extraKeys(ev),
		}

	case kvcache.ActionRemove:
		medium := cmp.Or(ev.Medium, kvcache.MediumGPU)
		if e.mapFormat {
			event = &blockRemovedEvent{
				EventTag:    kvcache.EventTag{Tag: string(kvevents.EventTypeBlockRemoved)},
				BlockHashes: convertUint64ToAnySlice(ev.Hashes),
				Medium:      &medium,
			}
			break
		}
		event = &msgpackBlockRemovedEvent{
			Tag:         string(kvevents.EventTypeBlockRemoved),
			BlockHashes: convertUint64ToAnySlice(ev.Hashes),
			Medium:      &medium,
		}

	case kvcache.ActionAllBlocksCleared:
		if e.mapFormat {
			event = &allBlocksClearedEvent{
				EventTag: kvcache.EventTag{Tag: string(kvevents.EventTypeAllBlocksCleared)},
			}
			break
		}
		event = &msgpackAllBlocksClearedEvent{
			Tag: string(kvevents.EventTypeAllBlocksCleared),
		}

	default:
		return nil, fmt.Errorf("invalid event action %d", ev.Action)
	}

	encoded, err := msgpack.Marshal(event)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal event: %w", err)
	}
	return encoded, nil
}

// extraKeys returns vLLM's per-block extra_keys for a store event: each
// block's (identifier, offset) multimodal pairs, then the cache salt on the
// first block. It returns nil when no block has any, so the field is omitted.
func extraKeys(ev kvcache.Event) []any {
	var keys []any
	for i := range ev.Hashes {
		var block []any
		if i < len(ev.MMExtraKeys) {
			for _, key := range ev.MMExtraKeys[i] {
				block = append(block, []any{key.Identifier, key.Offset})
			}
		}
		if i == 0 && ev.CacheSalt != nil {
			block = append(block, *ev.CacheSalt)
		}
		if block == nil {
			continue
		}
		if keys == nil {
			keys = make([]any, len(ev.Hashes))
		}
		keys[i] = block
	}
	return keys
}

func convertUint64ToAnySlice(input []uint64) []any {
	result := make([]any, len(input))
	for i, v := range input {
		result[i] = v
	}
	return result
}
