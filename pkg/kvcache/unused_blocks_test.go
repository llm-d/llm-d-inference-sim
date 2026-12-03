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
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

func expectConsistent(u *unusedBlocks) {
	seen := make(map[blockKey]struct{})
	for elem := u.queue.Front(); elem != nil; elem = elem.Next() {
		key := elem.Value.(blockKey)
		Expect(seen).NotTo(HaveKey(key))
		seen[key] = struct{}{}
		Expect(u.blocks[key]).To(BeIdenticalTo(elem))
	}
	Expect(u.queue.Len()).To(Equal(u.len()))
	Expect(seen).To(HaveLen(u.len()))
}

func keys(model string, hashes ...uint64) []blockKey {
	out := make([]blockKey, len(hashes))
	for i, h := range hashes {
		out[i] = blockKey{hash: h, modelName: model}
	}
	return out
}

var _ = Describe("unused blocks", func() {
	It("evicts across models in release order, deepest block first within each chain", func() {
		u := newUnusedBlocks()
		u.add(keys("base", 1, 2, 3))
		u.add(keys("lora1", 4, 5))
		u.add(keys("base", 6))
		u.add(keys("lora2", 7))
		expectConsistent(u)

		for _, want := range []blockKey{
			{hash: 3, modelName: "base"}, {hash: 2, modelName: "base"},
			{hash: 1, modelName: "base"}, {hash: 5, modelName: "lora1"},
			{hash: 4, modelName: "lora1"}, {hash: 6, modelName: "base"},
			{hash: 7, modelName: "lora2"},
		} {
			got, ok := u.evict()
			Expect(ok).To(BeTrue())
			Expect(got).To(Equal(want))
			expectConsistent(u)
		}
		Expect(u.len()).To(BeZero())
	})

	It("removes reused blocks without confusing identical hashes of different models", func() {
		u := newUnusedBlocks()
		u.add(keys("a", 1, 2))
		u.add(keys("b", 1))
		Expect(u.remove(blockKey{hash: 1, modelName: "b"})).To(BeTrue())
		Expect(u.remove(blockKey{hash: 1, modelName: "b"})).To(BeFalse())
		Expect(u.contains(blockKey{hash: 1, modelName: "a"})).To(BeTrue())
		Expect(u.len()).To(Equal(2))
		expectConsistent(u)
	})

	It("moves a reused and released block to the back across models", func() {
		u := newUnusedBlocks()
		a := blockKey{hash: 1, modelName: "a"}
		b := blockKey{hash: 2, modelName: "b"}
		u.add([]blockKey{a})
		u.add([]blockKey{b})
		Expect(u.remove(a)).To(BeTrue())
		u.add([]blockKey{a})
		// Adding an already unused key must not create another queue entry.
		u.add([]blockKey{a})
		expectConsistent(u)
		got, ok := u.evict()
		Expect(ok).To(BeTrue())
		Expect(got).To(Equal(b))
		got, ok = u.evict()
		Expect(ok).To(BeTrue())
		Expect(got).To(Equal(a))
		expectConsistent(u)
	})

	It("has nothing to evict when no block is unused", func() {
		u := newUnusedBlocks()
		u.add(nil)
		_, ok := u.evict()
		Expect(ok).To(BeFalse())
		expectConsistent(u)
	})
})
