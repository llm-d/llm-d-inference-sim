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

package endpoint

import (
	"cmp"
	"maps"
	"slices"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
)

// MMItem is a multimodal item as the encoder cache sees it.
type MMItem struct {
	// Hash is the item's mm_hash.
	Hash string
	// Length is the number of the item's placeholder tokens, at least 1.
	Length int
}

// mmItems returns the items of features in placeholder order, followed by those
// without a usable placeholder, by modality. The latter get the length of the
// simulated layout.
func mmItems(features *api.RenderMMFeatures) []MMItem {
	if features == nil {
		return nil
	}
	type placed struct {
		MMItem
		offset int
	}
	var located []placed
	var others []MMItem
	for _, modality := range slices.Sorted(maps.Keys(features.MMHashes)) {
		placeholders := features.MMPlaceholders[modality]
		for i, hash := range features.MMHashes[modality] {
			if i < len(placeholders) && placeholders[i].Length > 0 {
				located = append(located, placed{MMItem{hash, placeholders[i].Length}, placeholders[i].Offset})
			} else {
				others = append(others, MMItem{hash, tokenizer.MMItemLength(modality)})
			}
		}
	}
	slices.SortStableFunc(located, func(a, b placed) int { return cmp.Compare(a.offset, b.offset) })
	items := make([]MMItem, 0, len(located)+len(others))
	for _, item := range located {
		items = append(items, item.MMItem)
	}
	return append(items, others...)
}
