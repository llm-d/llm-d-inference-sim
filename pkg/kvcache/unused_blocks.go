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

package kvcache

import "container/list"

// unusedBlocks holds blocks that no running request uses, least recently freed
// first. blockCache guards it with its mutex.
type unusedBlocks struct {
	blocks map[blockKey]*list.Element
	queue  list.List
}

func newUnusedBlocks() *unusedBlocks {
	return &unusedBlocks{blocks: make(map[blockKey]*list.Element)}
}

func (u *unusedBlocks) len() int {
	return len(u.blocks)
}

func (u *unusedBlocks) contains(key blockKey) bool {
	_, exists := u.blocks[key]
	return exists
}

// add appends blocks freed by the last request using them. Reverse the request
// order so that the deepest block is evicted first when a chain is freed together.
func (u *unusedBlocks) add(keys []blockKey) {
	for i := len(keys) - 1; i >= 0; i-- {
		key := keys[i]
		u.remove(key)
		u.blocks[key] = u.queue.PushBack(key)
	}
}

// remove removes a block that is used again or evicted.
func (u *unusedBlocks) remove(key blockKey) bool {
	elem, exists := u.blocks[key]
	if !exists {
		return false
	}
	u.queue.Remove(elem)
	delete(u.blocks, key)
	return true
}

func (u *unusedBlocks) evict() (blockKey, bool) {
	elem := u.queue.Front()
	if elem == nil {
		return blockKey{}, false
	}
	key := elem.Value.(blockKey)
	u.remove(key)
	return key, true
}
