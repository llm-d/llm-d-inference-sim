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
	"encoding/json"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

var _ = Describe("mmItems", func() {
	It("lists the items in placeholder order across modalities", func() {
		Expect(mmItems(&api.RenderMMFeatures{
			MMHashes: map[string][]string{"image": {"i0", "i1"}, "audio": {"a0"}},
			MMPlaceholders: map[string][]api.RenderPlaceholder{
				"image": {{Offset: 40, Length: 300}, {Offset: 2, Length: 7}},
				"audio": {{Offset: 20, Length: 5}},
			},
		})).To(Equal([]MMItem{{Hash: "i1", Length: 7}, {Hash: "a0", Length: 5}, {Hash: "i0", Length: 300}}))
	})

	DescribeTable("gives an item without a usable placeholder the simulated length of its modality",
		func(placeholders map[string][]api.RenderPlaceholder) {
			Expect(mmItems(&api.RenderMMFeatures{
				MMHashes:       map[string][]string{"video": {"v0"}, "image": {"i0"}, "audio": {"a0"}},
				MMPlaceholders: placeholders,
			})).To(Equal([]MMItem{{Hash: "a0", Length: 16}, {Hash: "i0", Length: 16}, {Hash: "v0", Length: 32}}))
		},
		Entry("no placeholders", nil),
		Entry("fewer placeholders than hashes", map[string][]api.RenderPlaceholder{"image": {}}),
		Entry("a length that is not positive", map[string][]api.RenderPlaceholder{"image": {{Offset: 3, Length: -1}}}),
	)

	It("lists placed items before unplaced ones whichever modality comes first", func() {
		Expect(mmItems(&api.RenderMMFeatures{
			MMHashes:       map[string][]string{"audio": {"a0"}, "image": {"i0"}},
			MMPlaceholders: map[string][]api.RenderPlaceholder{"audio": {{Offset: 20, Length: 5}}},
		})).To(Equal([]MMItem{{Hash: "a0", Length: 5}, {Hash: "i0", Length: 16}}))
		Expect(mmItems(&api.RenderMMFeatures{
			MMHashes:       map[string][]string{"audio": {"a0"}, "image": {"i0"}},
			MMPlaceholders: map[string][]api.RenderPlaceholder{"image": {{Offset: 3, Length: 4}}},
		})).To(Equal([]MMItem{{Hash: "i0", Length: 4}, {Hash: "a0", Length: 16}}))
	})

	It("counts an item of an unknown modality as one embedding", func() {
		Expect(mmItems(&api.RenderMMFeatures{MMHashes: map[string][]string{"smell": {"s0"}}})).
			To(Equal([]MMItem{{Hash: "s0", Length: 1}}))
	})

	It("returns nothing without features", func() {
		Expect(mmItems(nil)).To(BeEmpty())
	})
})

var _ = Describe("MMItems of a generate request", func() {
	items := func(body string, encoderOnly bool) []MMItem {
		req := &GenerateRequest{}
		Expect(json.Unmarshal([]byte(body), &req.GenerateRequest)).To(Succeed())
		return req.createResponseContext(nil, "", nil, nil, nil, false, nil, nil, encoderOnly, nil).MMItems()
	}
	features := `{"token_ids":[1],"features":{"mm_hashes":{"image":["h0","h1"]},
		"mm_placeholders":{"image":[{"offset":9,"length":256},{"offset":1,"length":4}]}}}`

	It("takes hashes and lengths from features", func() {
		Expect(items(features, true)).To(Equal([]MMItem{{Hash: "h1", Length: 4}, {Hash: "h0", Length: 256}}))
	})

	It("takes the uuids of content_parts that were not rendered", func() {
		Expect(items(`{"token_ids":[1],"content_parts":[{"type":"image_url","url":"http://a","uuid":"u0"},
			{"type":"video_url","url":"http://b","uuid":"u1"}]}`, true)).
			To(Equal([]MMItem{{Hash: "u0", Length: 16}, {Hash: "u1", Length: 32}}))
	})

	It("has none outside encoder-only mode", func() {
		Expect(items(features, false)).To(BeEmpty())
	})
})
