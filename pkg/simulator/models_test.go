/*
Copyright 2025 The llm-d-inference-sim Authors.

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
	"encoding/json"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
)

func findByID(models []api.ModelsResponseModelInfo, id string) *api.ModelsResponseModelInfo {
	for i := range models {
		if models[i].ID == id {
			return &models[i]
		}
	}
	return nil
}

var _ = Describe("CreateModelsResponse", func() {
	It("should set root to actual model path, not alias", func() {
		s := &SimContext{}
		s.SetConfig(&common.Configuration{
			Model:            "Qwen/Qwen3-0.6B-Base",
			ServedModelNames: []string{"alias1", "alias2"},
			MaxModelLen:      32768,
		})

		resp := s.CreateModelsResponse()
		Expect(resp.Data).To(HaveLen(2))

		for _, model := range resp.Data {
			Expect(model.Root).To(Equal("Qwen/Qwen3-0.6B-Base"))
			Expect(model.MaxModelLen).To(HaveValue(Equal(32768)))
			Expect(model.Parent).To(BeNil())
		}
		Expect(resp.Data[0].ID).To(Equal("alias1"))
		Expect(resp.Data[1].ID).To(Equal("alias2"))
	})

	It("should report max_model_len for the base model and null for LoRA adapters", func() {
		s := &SimContext{}
		s.SetConfig(&common.Configuration{
			Model:            "Qwen/Qwen3-0.6B-Base",
			ServedModelNames: []string{"base-model"},
			MaxModelLen:      4096,
		})
		s.loraAdaptors.Store("lora1", true)
		s.loraAdaptors.Store("lora2", true)

		resp := s.CreateModelsResponse()
		Expect(resp.Data).To(HaveLen(3))

		base := resp.Data[0]
		Expect(base.ID).To(Equal("base-model"))
		Expect(base.Root).To(Equal("Qwen/Qwen3-0.6B-Base"))
		Expect(base.Parent).To(BeNil())
		Expect(base.MaxModelLen).To(HaveValue(Equal(4096)))

		for _, model := range resp.Data[1:] {
			Expect(model.Parent).ToNot(BeNil())
			Expect(*model.Parent).To(Equal("base-model"))
			Expect(model.MaxModelLen).To(BeNil())
		}

		// adapters must send an explicit null, not drop the key
		body, err := json.Marshal(resp)
		Expect(err).NotTo(HaveOccurred())
		var wire struct {
			Data []map[string]any `json:"data"`
		}
		Expect(json.Unmarshal(body, &wire)).To(Succeed())
		Expect(wire.Data).To(HaveLen(3))
		Expect(wire.Data[0]).To(HaveKeyWithValue("max_model_len", BeNumerically("==", 4096)))
		for _, card := range wire.Data[1:] {
			Expect(card).To(HaveKeyWithValue("max_model_len", BeNil()))
		}
	})

	It("should use model name as root when no aliases are set", func() {
		s := &SimContext{}
		s.SetConfig(&common.Configuration{
			Model:            "meta-llama/Llama-3-8B",
			ServedModelNames: []string{"meta-llama/Llama-3-8B"},
			MaxModelLen:      1024,
		})
		resp := s.CreateModelsResponse()
		Expect(resp.Data).To(HaveLen(1))
		Expect(resp.Data[0].ID).To(Equal("meta-llama/Llama-3-8B"))
		Expect(resp.Data[0].Root).To(Equal("meta-llama/Llama-3-8B"))
		Expect(resp.Data[0].MaxModelLen).To(HaveValue(Equal(1024)))
	})

	It("should set LoRA root to the adapter path when one is recorded", func() {
		s := &SimContext{}
		s.SetConfig(&common.Configuration{
			Model:            "Qwen/Qwen3-0.6B-Base",
			ServedModelNames: []string{"base-model"},
			MaxModelLen:      4096,
		})
		s.loraAdaptors.Store("lora-with-path", "/lora/path/adapter1")
		s.loraAdaptors.Store("lora-without-path", "")

		resp := s.CreateModelsResponse()
		Expect(resp.Data).To(HaveLen(3))

		withPath := findByID(resp.Data, "lora-with-path")
		Expect(withPath).ToNot(BeNil())
		Expect(withPath.Root).To(Equal("/lora/path/adapter1"))

		withoutPath := findByID(resp.Data, "lora-without-path")
		Expect(withoutPath).ToNot(BeNil())
		Expect(withoutPath.Root).To(Equal("lora-without-path"))
	})
})

var _ = Describe("CreateEmbeddings", func() {
	It("names the first served model when the request names none", func() {
		s := &SimContext{Engine: vllm.New()}
		s.SetConfig(&common.Configuration{
			Model:            "Qwen/Qwen3-0.6B-Base",
			ServedModelNames: []string{"alias1", "alias2"},
			MaxModelLen:      1024,
		})
		var req api.EmbeddingRequest
		Expect(json.Unmarshal([]byte(`{"input":[1,2,3]}`), &req)).To(Succeed())

		resp, err := s.CreateEmbeddings(&req)
		Expect(err).To(BeNil())
		Expect(resp.Model).To(Equal("alias1"))
	})
})
