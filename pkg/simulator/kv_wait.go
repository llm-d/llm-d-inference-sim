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
	"sync"
)

// kvWaitQueue holds the requests that wait for KV-cache blocks, oldest first.
// Only the oldest one tries to allocate, so a later, smaller request cannot take
// the blocks it waits for: vLLM's scheduler also stops at the first waiting
// request it cannot allocate.
type kvWaitQueue struct {
	mu      sync.Mutex
	waiters []chan struct{}
}

func (q *kvWaitQueue) empty() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return len(q.waiters) == 0
}

// join adds a waiter and returns the channel that tells it to try to allocate.
// A waiter that is the oldest is told at once.
func (q *kvWaitQueue) join() chan struct{} {
	q.mu.Lock()
	defer q.mu.Unlock()
	turn := make(chan struct{}, 1)
	q.waiters = append(q.waiters, turn)
	if len(q.waiters) == 1 {
		turn <- struct{}{}
	}
	return turn
}

// leave removes a waiter. When the oldest leaves, the next one is told to try.
func (q *kvWaitQueue) leave(turn chan struct{}) {
	q.mu.Lock()
	defer q.mu.Unlock()
	i := slices.Index(q.waiters, turn)
	if i < 0 {
		return
	}
	q.waiters = slices.Delete(q.waiters, i, i+1)
	if i == 0 {
		q.tellOldest()
	}
}

// blocksFreed tells the oldest waiter to try again.
func (q *kvWaitQueue) blocksFreed() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.tellOldest()
}

// tellOldest is called with q.mu held.
func (q *kvWaitQueue) tellOldest() {
	if len(q.waiters) == 0 {
		return
	}
	select {
	case q.waiters[0] <- struct{}{}:
	default:
		// it has not read the previous notice yet
	}
}
