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

package vllm

import (
	"os"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"gopkg.in/yaml.v3"
)

var _ = Describe("Helm chart", func() {
	It("has default latencies that the simulator can read", func() {
		contents, err := os.ReadFile("../../../helm/llm-d-inference-sim/values.yaml")
		Expect(err).NotTo(HaveOccurred())

		var values struct {
			Config struct {
				TimeToFirstToken       time.Duration `yaml:"timeToFirstToken"`
				InterTokenLatency      time.Duration `yaml:"interTokenLatency"`
				KVCacheTransferLatency time.Duration `yaml:"kvCacheTransferLatency"`
			} `yaml:"config"`
		}
		Expect(yaml.Unmarshal(contents, &values)).To(Succeed())
		Expect(values.Config.TimeToFirstToken).To(Equal(500 * time.Millisecond))
		Expect(values.Config.InterTokenLatency).To(Equal(50 * time.Millisecond))
		Expect(values.Config.KVCacheTransferLatency).To(Equal(50 * time.Millisecond))
	})
})
