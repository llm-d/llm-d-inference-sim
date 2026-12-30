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
	"context"
	"os"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"k8s.io/klog/v2"
)

var _ = Describe("Data-parallel ranks on a single port", func() {
	It("generate different response and tool call IDs", func() {
		oldArgs := os.Args
		defer func() { os.Args = oldArgs }()
		os.Args = []string{"cmd", "--model", common.TestModelName, "--seed", "100",
			"--data-parallel-size", "3", "--data-parallel-single-port"}

		engine := vllm.New()
		config, err := common.ParseCommandParamsAndLoadConfig(engine)
		Expect(err).NotTo(HaveOccurred())
		sims, err := Start(context.Background(), config, klog.Background(), engine)
		Expect(err).NotTo(HaveOccurred())

		responseIDs, toolCallIDs := map[string]int{}, map[string]int{}
		for rank, sim := range sims {
			DeferCleanup(sim.Stop)
			random := sim.Context.GetRandom()
			responseIDs[random.GenerateUUIDString()] = rank
			toolCallIDs[random.RandomNumericString(10)] = rank
		}
		Expect(responseIDs).To(HaveLen(3))
		Expect(toolCallIDs).To(HaveLen(3))

		// Rank 0 repeats the sequence of a server without data parallelism.
		Expect(responseIDs).To(HaveKeyWithValue(common.NewRandom(100, config.Port).GenerateUUIDString(), 0))
	})
})
