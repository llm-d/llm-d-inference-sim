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

// cpuTier holds copies of prompt blocks in CPU memory, least recently used
// first, like vLLM's OffloadingConnector with its default settings. blockCache
// guards it with its mutex. A tier of 0 blocks stores nothing.
type cpuTier struct {
	maxBlocks int
	blocks    *unusedBlocks
}

func newCPUTier(maxBlocks int) *cpuTier {
	return &cpuTier{maxBlocks: maxBlocks, blocks: newUnusedBlocks()}
}

// hits returns how many of the leading blocks the tier holds.
func (t *cpuTier) hits(blocks []blockKey) int {
	for i, block := range blocks {
		if !t.blocks.contains(block) {
			return i
		}
	}
	return len(blocks)
}

// store makes the blocks of a prompt the most recently used ones and copies
// those the tier lacks. Only the first maxBlocks blocks of a longer prompt are
// stored. It returns the copied blocks and the blocks evicted for them.
func (t *cpuTier) store(prompt []blockKey) (stored, evicted []blockKey) {
	prompt = prompt[:min(len(prompt), t.maxBlocks)]
	for _, block := range prompt {
		if !t.blocks.contains(block) {
			stored = append(stored, block)
		}
	}
	t.blocks.add(prompt)
	for t.blocks.len() > t.maxBlocks {
		block, _ := t.blocks.evict()
		evicted = append(evicted, block)
	}
	return stored, evicted
}
