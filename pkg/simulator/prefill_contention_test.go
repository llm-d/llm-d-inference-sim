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
	"slices"
	"strings"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// startPrompt sends a completions request for prompt and processes it on its
// own goroutine. The returned channel is closed once it has been processed.
func startPrompt(sim *Simulator, id string, prompt string) chan struct{} {
	req := newTextCompletionsRequestWithChoices(id, 1)
	req.Prompt = []api.PromptInput{{Text: prompt}}
	_, _, _, topErr, _ := sim.HandleRequest(context.Background(), req)
	Expect(topErr).To(BeNil())
	reqCtx := <-sim.newRequests.Channel
	done := make(chan struct{})
	go func() {
		defer GinkgoRecover()
		defer close(done)
		sim.processRequest(reqCtx)
	}()
	return done
}

// nextPrefillDuration returns the simulated prefill time, in seconds, of the
// next request whose prefill ended.
func nextPrefillDuration(bus *metrics.MetricsBus) float64 {
	var ended metrics.PrefillEnded
	Expect(bus.PrefillEnded.Channel).To(Receive(&ended))
	return ended.PrefillDuration
}

var _ = Describe("Prefill contention", func() {
	// The simple tokenizer makes a token of each word. The warm prompt is in the
	// prefix cache after its first run; the cold one shares no block with it and
	// takes 1s to prefill.
	warmPrompt := strings.Repeat("warm ", 40)
	coldPrompt := strings.Repeat("cold ", 1000)

	DescribeTable("a warm request that starts while a cold prefill runs",
		func(flags []string, wait time.Duration, minExtra float64, maxExtra float64) {
			GinkgoT().Setenv("POD_IP", "localhost")
			args := make([]string, 0, 11+len(flags))
			args = append(args, "--max-model-len", "4096",
				"--enable-kvcache", "--kv-cache-size", "1024", "--block-size", "8",
				"--latency-calculator", "per-token", "--prefill-time-per-token", "1ms")
			args = append(args, flags...)
			sim := newHandleRequestTestSim(context.Background(), 1, args...)
			bus := useUnreadMetricsBus(sim)

			runAlone := func(id string) float64 {
				done := startPrompt(sim, id, warmPrompt)
				Eventually(done).Should(BeClosed())
				Expect(bus.PrefillStarted.Channel).To(Receive())
				return nextPrefillDuration(bus)
			}
			runAlone("warm-0")
			alone := runAlone("warm-1")

			coldDone := startPrompt(sim, "cold", coldPrompt)
			Eventually(bus.PrefillStarted.Channel).Should(Receive())
			time.Sleep(wait)
			warmDone := startPrompt(sim, "warm-2", warmPrompt)
			Eventually(warmDone).WithTimeout(5 * time.Second).Should(BeClosed())
			Eventually(coldDone).WithTimeout(5 * time.Second).Should(BeClosed())
			Expect(bus.PrefillStarted.Channel).To(Receive())
			durations := []float64{nextPrefillDuration(bus), nextPrefillDuration(bus)}
			slices.Sort(durations)
			beside, cold := durations[0], durations[1]
			Expect(cold).To(BeNumerically("~", 1.0, 1e-6))
			Expect(beside).To(BeNumerically(">=", alone+minExtra-1e-6))
			Expect(beside).To(BeNumerically("<=", alone+maxExtra+1e-6))

			Expect(runAlone("warm-3")).To(BeNumerically("~", alone, 1e-6))
		},
		Entry("with prefill-contention, also waits for what is left of the cold prompt",
			[]string{"--prefill-contention"}, 500*time.Millisecond, 0.3, 0.5),
		Entry("with prefill-contention and long-prefill-token-threshold, waits for at most the threshold of it",
			[]string{"--prefill-contention", "--long-prefill-token-threshold", "200"}, time.Duration(0), 0.2, 0.2),
		Entry("without prefill-contention, is as fast as alone",
			[]string{}, time.Duration(0), 0.0, 0.0),
		Entry("with only long-prefill-token-threshold, is as fast as alone",
			[]string{"--long-prefill-token-threshold", "200"}, time.Duration(0), 0.0, 0.0),
	)
})
