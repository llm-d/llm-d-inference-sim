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

import (
	"fmt"
	"testing"
)

// BenchmarkUnusedBlockEvictModelCardinality isolates how eviction time changes
// as the number of distinct models/LoRAs grows while block count stays fixed.
func BenchmarkUnusedBlockEvictModelCardinality(b *testing.B) {
	const totalBlocks = 8192
	const evictCount = 512
	for _, modelCount := range []int{1, 4, 7, 32, 512} {
		b.Run(fmt.Sprintf("models_%d", modelCount), func(b *testing.B) {
			b.ReportAllocs()
			for iteration := 0; iteration < b.N; iteration++ {
				b.StopTimer()
				u := newUnusedBlocks()
				blocksPerModel := totalBlocks / modelCount
				remaining := totalBlocks % modelCount
				var nextHash uint64 = 1
				for modelIndex := 0; modelIndex < modelCount; modelIndex++ {
					model := fmt.Sprintf("model-%d", modelIndex)
					count := blocksPerModel
					if modelIndex < remaining {
						count++
					}
					blocks := make([]blockKey, count)
					for blockIndex := range blocks {
						blocks[blockIndex] = blockKey{
							hash:      nextHash,
							modelName: model,
						}
						nextHash++
					}
					u.add(blocks)
				}
				b.StartTimer()
				for evicted := 0; evicted < evictCount; evicted++ {
					if _, ok := u.evict(); !ok {
						b.Fatal("ran out of blocks during benchmark")
					}
				}
			}
		})
	}
}
