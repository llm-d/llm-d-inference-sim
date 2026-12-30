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

package communication

import (
	"context"
	"fmt"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// loadedProcessor serves requests like Processor, with metrics of its own.
type loadedProcessor struct {
	Processor
	registry *prometheus.Registry
}

func (p loadedProcessor) MetricsRegistry() *prometheus.Registry { return p.registry }

var _ = Describe("Load report header", func() {
	newRank := func(waiting, usage float64) *Communication {
		registry := prometheus.NewRegistry()
		for name, value := range map[string]float64{"test:waiting": waiting, "test:usage": usage, "test:other": 7} {
			gauge := prometheus.NewGaugeVec(prometheus.GaugeOpts{Name: name}, []string{"model_name"})
			gauge.WithLabelValues("m").Set(value)
			registry.MustRegister(gauge)
		}
		sim := newRunningSim(context.Background())
		c := New(klog.Background(), loadedProcessor{Processor: sim, registry: registry}, &sim.Context)
		c.transport = fakeTransport{}
		return c
	}
	request := func(fields, format string) *fasthttp.RequestCtx {
		ctx := newCompletionsRequestCtx(fmt.Sprintf(`{"model":%q,"prompt":"hi"%s}`, common.TestModelName, fields))
		if format != "" {
			ctx.Request.Header.Set(LoadReportFormatHeader, format)
		}
		return ctx
	}

	DescribeTable("is set on a completion that asks for it",
		func(format, want string) {
			ctx := request("", format)
			newRank(3, 0.25).HandleTextCompletions(ctx)
			Expect(ctx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))
			Expect(string(ctx.Response.Header.Peek(LoadReportHeader))).To(Equal(want))
		},
		Entry("as text", "TEXT", "TEXT named_metrics.waiting=3, named_metrics.usage=0.25"),
		Entry("as JSON", "json", `JSON {"named_metrics":{"waiting":3,"usage":0.25}}`),
		Entry("not without the request header", "", ""),
	)

	It("is left out of streams and errors", func() {
		c := newRank(3, 0.25)
		for _, fields := range []string{`,"stream":true`, `,"max_tokens":-1`} {
			ctx := request(fields, "TEXT")
			c.HandleTextCompletions(ctx)
			Expect(ctx.Response.Header.Peek(LoadReportHeader)).To(BeEmpty(), fields)
		}
	})

	It("rejects an unknown format", func() {
		ctx := request("", "xml")
		newRank(3, 0.25).HandleTextCompletions(ctx)
		Expect(ctx.Response.StatusCode()).To(Equal(fasthttp.StatusBadRequest))
		Expect(string(ctx.Response.Body())).To(ContainSubstring("expected TEXT or JSON"))
	})

	It("combines the ranks that share a port", func() {
		ranks := []*Communication{newRank(3, 0.25), newRank(1, 0.75)}
		for _, rank := range ranks {
			rank.siblings = ranks
			Expect(rank.loadReport("TEXT")).To(Equal("TEXT named_metrics.waiting=4, named_metrics.usage=0.5"))
		}
	})
})
