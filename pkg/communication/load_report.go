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
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

const (
	// LoadReportFormatHeader asks for a load report on a completion that is not
	// streamed, and names its format: TEXT or JSON, in any case.
	LoadReportFormatHeader = "endpoint-load-metrics-format"
	// LoadReportHeader carries the report, an ORCA endpoint load report.
	LoadReportHeader = "endpoint-load-metrics"
)

// LoadMetric is one named metric of a load report.
type LoadMetric struct {
	// Name is the metric's name in the report.
	Name string
	// Gauge is the Prometheus gauge that holds its value.
	Gauge string
	// Ratio marks a value in [0, 1]. Data-parallel ranks are averaged for it,
	// and summed for a count.
	Ratio bool
}

// loadReportFormat returns the format that req asks for, or "" for no report.
func loadReportFormat(req *fasthttp.Request) (string, *api.Error) {
	value := string(req.Header.Peek(LoadReportFormatHeader))
	switch format := strings.ToUpper(value); format {
	case "", "TEXT", "JSON":
		return format, nil
	default:
		err := api.NewError(fmt.Sprintf("Invalid %s header %q: expected TEXT or JSON.", LoadReportFormatHeader, value),
			fasthttp.StatusBadRequest, nil)
		return "", &err
	}
}

// loadReport returns the value of LoadReportHeader in format, over every rank
// that shares c's port. It is empty when the engine reports no metrics.
func (c *Communication) loadReport(format string) string {
	metrics := c.transport.LoadMetrics()
	ranks := c.siblings
	if ranks == nil {
		ranks = []*Communication{c}
	}
	sums := make(map[string]float64)
	for _, rank := range ranks {
		registry := rank.processor.MetricsRegistry()
		if registry == nil {
			return ""
		}
		families, err := registry.Gather()
		if err != nil {
			c.logger.Error(err, "failed to gather the metrics of a load report")
			return ""
		}
		for _, family := range families {
			for _, metric := range family.Metric {
				sums[family.GetName()] += metric.GetGauge().GetValue()
			}
		}
	}

	names, values := make([]string, len(metrics)), make([]string, len(metrics))
	for i, metric := range metrics {
		value := sums[metric.Gauge]
		if metric.Ratio {
			value /= float64(len(ranks))
		}
		names[i], values[i] = metric.Name, strconv.FormatFloat(value, 'f', -1, 64)
	}
	fields := make([]string, len(metrics))
	if format == "TEXT" {
		for i := range fields {
			fields[i] = fmt.Sprintf("named_metrics.%s=%s", names[i], values[i])
		}
		return "TEXT " + strings.Join(fields, ", ")
	}
	for i := range fields {
		name, _ := json.Marshal(names[i])
		fields[i] = fmt.Sprintf("%s:%s", name, values[i])
	}
	return fmt.Sprintf(`JSON {"named_metrics":{%s}}`, strings.Join(fields, ","))
}
