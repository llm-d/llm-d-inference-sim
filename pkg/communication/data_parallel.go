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
	"fmt"
	"sort"
	"strconv"
	"sync/atomic"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promhttp"
	dto "github.com/prometheus/client_model/go"
	"github.com/valyala/fasthttp"
	"github.com/valyala/fasthttp/fasthttpadaptor"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

const (
	// DataParallelRankHeader names the rank that serves a request when
	// several ranks share one port, as vLLM and sglang read it.
	DataParallelRankHeader = "x-data-parallel-rank"
	// ServedDataParallelRankHeader carries the rank that served an inference response
	// when several ranks share one port.
	ServedDataParallelRankHeader = "x-inference-dp-rank"
)

// RankFromHeader returns the rank that DataParallelRankHeader names, one of
// ranks, or nil without the header.
func RankFromHeader(req *fasthttp.Request, ranks int) (*int, *api.Error) {
	value := req.Header.Peek(DataParallelRankHeader)
	if len(value) == 0 {
		return nil, nil
	}
	rank, err := strconv.Atoi(string(value))
	if err != nil || rank < 0 || rank >= ranks {
		apiErr := api.NewError(fmt.Sprintf("%s %q is not a data-parallel rank in 0..%d",
			DataParallelRankHeader, value, ranks-1), fasthttp.StatusBadRequest, nil)
		return nil, &apiErr
	}
	return &rank, nil
}

// rankDispatcher sends a request on one of the engine's rank routes to the
// rank the engine reads from it, or to the ranks in turn when it names none.
// Every other request goes to rank 0, whose handlers apply state changes to
// every rank. /metrics returns the series of every rank, each labelled with its
// rank.
func (c *Communication) rankDispatcher(transport Transport) fasthttp.RequestHandler {
	rankRoutes := make(map[string]bool)
	for _, route := range transport.DataParallelRankRoutes() {
		rankRoutes[route] = true
	}
	handlers := make([]fasthttp.RequestHandler, len(c.ranks))
	var gatherers prometheus.Gatherers
	for i, rank := range c.ranks {
		rank.siblings = c.ranks
		handlers[i] = rank.routes(transport)
		if registry := rank.processor.MetricsRegistry(); registry != nil {
			gatherers = append(gatherers, rankLabelled(registry, transport.DataParallelRankLabel(), strconv.Itoa(i)))
		}
	}
	var metrics fasthttp.RequestHandler
	if len(gatherers) > 0 {
		metrics = fasthttpadaptor.NewFastHTTPHandler(promhttp.HandlerFor(gatherers, promhttp.HandlerOpts{}))
	}

	var next atomic.Uint64
	return func(ctx *fasthttp.RequestCtx) {
		if metrics != nil && ctx.IsGet() && string(ctx.Path()) == "/metrics" {
			metrics(ctx)
			return
		}
		route := string(ctx.Path())
		if !ctx.IsPost() || !rankRoutes[route] {
			handlers[0](ctx)
			return
		}
		rank, err := transport.DataParallelRank(route, &ctx.Request, c.runtime.Config())
		switch {
		case err != nil:
			c.sendError(ctx, err, false)
		case rank == nil:
			handlers[(next.Add(1)-1)%uint64(len(handlers))](ctx)
		default:
			handlers[*rank](ctx)
		}
	}
}

// rankLabelled adds the label name="rank" to every series g gathers.
func rankLabelled(g prometheus.Gatherer, name, rank string) prometheus.Gatherer {
	return prometheus.GathererFunc(func() ([]*dto.MetricFamily, error) {
		families, err := g.Gather()
		for _, family := range families {
			for _, metric := range family.Metric {
				metric.Label = append(metric.Label, &dto.LabelPair{Name: &name, Value: &rank})
				sort.Slice(metric.Label, func(i, j int) bool {
					return metric.Label[i].GetName() < metric.Label[j].GetName()
				})
			}
		}
		return families, err
	})
}
