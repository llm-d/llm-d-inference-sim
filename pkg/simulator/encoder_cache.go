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

// encoderCache is a least-recently-used cache of encoded multimodal items,
// shared by all running requests. It counts no references: an entry can be
// evicted while a request still waits for its encode.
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
	embeddings := 0
	var missing []endpoint.MMItem
	seen := map[string]bool{}
	for _, item := range items {
		if elem, ok := c.entries[item.Hash]; ok {
			c.lru.MoveToBack(elem)
			if entry := elem.Value.(*encoderCacheEntry); entry.readyAt.After(readyAt) {
				readyAt = entry.readyAt
			}
			continue
		}
		if !seen[item.Hash] {
			seen[item.Hash] = true
			missing = append(missing, item)
			embeddings += item.Length
		}
	}
	if len(missing) == 0 {
		return readyAt
	}

	// Stored only after every lookup: storing evicts, and must not turn a hit
	// of the same request into a miss.
	encoded := now.Add(latency(embeddings))
	for _, item := range missing {
		c.store(item, encoded)
	}
	if encoded.After(readyAt) {
		readyAt = encoded
	}
	return readyAt
}

// store adds an item, evicting entries until it fits. An item larger than the
// whole cache is not stored. The caller must hold c.mu.
func (c *encoderCache) store(item endpoint.MMItem, readyAt time.Time) {
	if item.Length > c.capacity {
		return
	}
	for c.used+item.Length > c.capacity {
		evicted := c.lru.Remove(c.lru.Front()).(*encoderCacheEntry)
		delete(c.entries, evicted.hash)
		c.used -= evicted.size
	}
	entry := &encoderCacheEntry{hash: item.Hash, size: item.Length, readyAt: readyAt}
	c.entries[item.Hash] = c.lru.PushBack(entry)
	c.used += item.Length
}

func (c *encoderCache) clear() {
	c.mu.Lock()
	defer c.mu.Unlock()

	clear(c.entries)
	c.lru.Init()
	c.used = 0
}
