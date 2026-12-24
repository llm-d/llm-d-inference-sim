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
	"container/list"
	"sync"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// encoderCache simulates vLLM's cache of multimodal encoder outputs, shared by
// all running requests. vLLM evicts the entry released longest ago, and it
// releases an entry in the step that uses it, so the least recently used entry
// goes first here and no references are counted.
type encoderCache struct {
	mu sync.Mutex
	// capacity and used are in encoder embeddings
	capacity int
	used     int
	entries  map[string]*list.Element
	// lru holds the *encoderCacheEntry values, least recently used first
	lru list.List
}

type encoderCacheEntry struct {
	hash string
	size int
	// readyAt is when the encode that produced the entry ends
	readyAt time.Time
}

func newEncoderCache(capacity int) *encoderCache {
	return &encoderCache{capacity: capacity, entries: make(map[string]*list.Element)}
}

// encode looks up a request's items and returns the time at which all of them
// are ready. The missing ones are encoded together, starting at now, and that
// takes the latency of their total length.
func (c *encoderCache) encode(items []endpoint.MMItem, now time.Time,
	latency func(embeddings int) time.Duration) time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()

	readyAt := now
	missing := map[string]bool{}
	embeddings := 0
	var stored []*encoderCacheEntry
	for _, item := range items {
		if elem, ok := c.entries[item.Hash]; ok {
			c.lru.MoveToBack(elem)
			if entry := elem.Value.(*encoderCacheEntry); entry.readyAt.After(readyAt) {
				readyAt = entry.readyAt
			}
			continue
		}
		if !missing[item.Hash] {
			missing[item.Hash] = true
			embeddings += item.Length
		}
		if entry := c.store(item); entry != nil {
			stored = append(stored, entry)
		}
	}
	if embeddings == 0 {
		return readyAt
	}

	encoded := now.Add(latency(embeddings))
	for _, entry := range stored {
		entry.readyAt = encoded
	}
	if encoded.After(readyAt) {
		readyAt = encoded
	}
	return readyAt
}

// store adds an item, evicting entries until it fits. An item larger than the
// whole cache is not stored, and nil is returned. The caller must hold c.mu.
func (c *encoderCache) store(item endpoint.MMItem) *encoderCacheEntry {
	if item.Length > c.capacity {
		return nil
	}
	for c.used+item.Length > c.capacity {
		evicted := c.lru.Remove(c.lru.Front()).(*encoderCacheEntry)
		delete(c.entries, evicted.hash)
		c.used -= evicted.size
	}
	entry := &encoderCacheEntry{hash: item.Hash, size: item.Length}
	c.entries[item.Hash] = c.lru.PushBack(entry)
	c.used += item.Length
	return entry
}

func (c *encoderCache) clear() {
	c.mu.Lock()
	defer c.mu.Unlock()

	clear(c.entries)
	c.lru.Init()
	c.used = 0
}
