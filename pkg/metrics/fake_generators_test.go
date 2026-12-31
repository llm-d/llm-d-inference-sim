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

package metrics

import (
	"context"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

//nolint:unparam // period is intentionally parameterized for readability at call sites even though every current caller passes time.Second
func params(start, end float64, period time.Duration) *common.FunctionInfo {
	return &common.FunctionInfo{Start: start, End: end, Period: period}
}

var _ = Describe("Fake metric generators", func() {
	const tolerance = 1e-9

	Describe("Oscillate", func() {
		p := params(0, 10, time.Second)

		It("returns mid at t=0", func() {
			Expect(Oscillate(p, 0)).To(BeNumerically("~", 5, tolerance))
		})
		It("returns peak at t=period/4", func() {
			Expect(Oscillate(p, 250*time.Millisecond)).To(BeNumerically("~", 10, tolerance))
		})
		It("returns mid at t=period/2", func() {
			Expect(Oscillate(p, 500*time.Millisecond)).To(BeNumerically("~", 5, tolerance))
		})
	})

	Describe("Ramp", func() {
		p := params(0, 10, time.Second)

		It("returns Start at t=0", func() {
			Expect(Ramp(p, 0)).To(BeNumerically("~", 0, tolerance))
		})
		It("returns mid at t=period/2", func() {
			Expect(Ramp(p, 500*time.Millisecond)).To(BeNumerically("~", 5, tolerance))
		})
		It("returns End at t=period", func() {
			Expect(Ramp(p, time.Second)).To(BeNumerically("~", 10, tolerance))
		})
		It("stays at End past t=period", func() {
			Expect(Ramp(p, 3*time.Second)).To(BeNumerically("~", 10, tolerance))
		})
	})

	Describe("RampWithReset", func() {
		p := params(0, 10, time.Second)

		It("returns Start at t=0", func() {
			Expect(RampWithReset(p, 0)).To(BeNumerically("~", 0, tolerance))
		})
		It("returns mid at t=period/2", func() {
			Expect(RampWithReset(p, 500*time.Millisecond)).To(BeNumerically("~", 5, tolerance))
		})
		It("wraps to Start at t=period", func() {
			Expect(RampWithReset(p, time.Second)).To(BeNumerically("~", 0, tolerance))
		})
		It("wraps mid-way through the second period", func() {
			Expect(RampWithReset(p, 1500*time.Millisecond)).To(BeNumerically("~", 5, tolerance))
		})
	})

	Describe("Squarewave", func() {
		p := params(2, 8, time.Second)

		It("returns Start at t=0", func() {
			Expect(Squarewave(p, 0)).To(BeNumerically("~", 2, tolerance))
		})
		It("returns Start at t=period/4", func() {
			Expect(Squarewave(p, 250*time.Millisecond)).To(BeNumerically("~", 2, tolerance))
		})
		It("returns End at t=period/2", func() {
			Expect(Squarewave(p, 500*time.Millisecond)).To(BeNumerically("~", 8, tolerance))
		})
		It("returns End at t=3period/4", func() {
			Expect(Squarewave(p, 750*time.Millisecond)).To(BeNumerically("~", 8, tolerance))
		})
		It("wraps to Start at t=period", func() {
			Expect(Squarewave(p, time.Second)).To(BeNumerically("~", 2, tolerance))
		})
	})

	Describe("Dispatch", func() {
		p := params(0, 10, time.Second)
		at := 250 * time.Millisecond

		DescribeTable("resolves the correct generator by name",
			func(name string, want Generator) {
				got := Dispatch(name)
				Expect(got).NotTo(BeNil())
				// Compare by evaluated output at a sampling point rather than function
				// pointer identity, Go does not guarantee identity for named functions.
				Expect(got(p, at)).To(Equal(want(p, at)))
			},
			Entry("oscillate", common.OscillateFuncName, Generator(Oscillate)),
			Entry("ramp", common.RampFuncName, Generator(Ramp)),
			Entry("ramp with reset", common.RampWithResetFuncName, Generator(RampWithReset)),
			Entry("squarewave", common.SquarewaveFuncName, Generator(Squarewave)),
		)

		It("returns nil for an unknown name", func() {
			Expect(Dispatch("nope")).To(BeNil())
		})
	})
})

var _ = Describe("FakeGenerators", func() {
	var (
		gens   *FakeGenerators
		values chan float64
		update func(GaugeUpdate)
	)

	ramp := &common.FakeMetricWithFunction{
		IsFunction: true,
		Function:   &common.FunctionInfo{Name: common.RampFuncName, Start: 1.5, End: 9.5, Period: time.Hour},
	}
	// elapsedSeconds evaluates to the number of seconds since its own t=0.
	elapsedSeconds := &common.FakeMetricWithFunction{
		IsFunction: true,
		Function:   &common.FunctionInfo{Name: common.RampFuncName, Start: 0, End: 3600, Period: time.Hour},
	}
	fixed := &common.FakeMetricWithFunction{FixedValue: 4}

	BeforeEach(func() {
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		gens = NewFakeGenerators(ctx, 10*time.Millisecond)
		ch := make(chan float64, 1000)
		values = ch
		update = func(upd GaugeUpdate) {
			if upd.Add == nil && upd.Reset != nil {
				ch <- *upd.Reset
			}
		}
	})

	It("pushes a fixed value once and registers no generator", func() {
		gens.Start()
		gens.Apply(func(set *GeneratorSet) { set.Set("m", fixed, update, false) })

		Expect(values).To(Receive(Equal(float64(4))))
		Expect(gens.Running()).To(BeFalse())
	})

	It("pushes a function's value at t=0 and keeps refreshing it", func() {
		gens.Start()
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, update, false) })

		Expect(values).To(Receive(Equal(1.5)))
		Expect(gens.Running()).To(BeTrue())
		Eventually(values).Should(Receive(BeNumerically(">", 1.5)))
	})

	It("truncates a function's value when asked to round", func() {
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, update, true) })

		Expect(values).To(Receive(Equal(float64(1))))
	})

	It("keeps the ticker down until Start", func() {
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, update, false) })
		Expect(gens.Running()).To(BeFalse())

		gens.Start()
		Expect(gens.Running()).To(BeTrue())
	})

	It("stops the ticker when a fixed value replaces the last function", func() {
		gens.Start()
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, update, false) })
		Expect(gens.Running()).To(BeTrue())

		gens.Apply(func(set *GeneratorSet) { set.Set("m", fixed, update, false) })
		Expect(gens.Running()).To(BeFalse())
	})

	It("runs a function from its own t=0 when the ticker is already up", func() {
		gens.Start()
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, func(GaugeUpdate) {}, false) })
		time.Sleep(200 * time.Millisecond)

		replaced := time.Now()
		gens.Apply(func(set *GeneratorSet) { set.Set("m", elapsedSeconds, update, false) })

		Expect(values).To(Receive(BeZero()))
		var refreshed float64
		Eventually(values).Should(Receive(&refreshed))
		Expect(refreshed).To(BeNumerically("<=", time.Since(replaced).Seconds()))
	})

	It("does not evaluate a function before its t=0 when a refresh waits for the lock", func() {
		gens.Start()
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, func(GaugeUpdate) {}, false) })

		// Several refreshes fall due while the lock is held, then the function is registered.
		gens.mu.Lock()
		time.Sleep(100 * time.Millisecond)
		gens.set.now = time.Now()
		gens.set.Set("m", elapsedSeconds, update, false)
		gens.mu.Unlock()

		Expect(values).To(Receive(BeZero()))
		var refreshed float64
		Eventually(values).Should(Receive(&refreshed))
		Expect(refreshed).To(BeNumerically(">=", 0))
	})

	It("does not restart the ticker after Stop", func() {
		gens.Start()
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, update, false) })
		gens.Stop()
		Expect(gens.Running()).To(BeFalse())

		gens.Apply(func(set *GeneratorSet) { set.Set("m", fixed, update, false) })
		gens.Apply(func(set *GeneratorSet) { set.Set("m", ramp, update, false) })
		Expect(gens.Running()).To(BeFalse())
	})
})
