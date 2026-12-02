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

package tests

import (
	"context"
	"fmt"
	"net/http"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/sglang"
)

var _ = Describe("sglang engine fake metrics", func() {
	var client *http.Client

	BeforeEach(func() {
		var err error
		client, err = startServerWithArgs(context.TODO(),
			[]string{"cmd", "--engine", "sglang", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--enable-metrics",
				"--fake-metrics",
				`{"running-requests":10,"queue-requests":30,"token-usage":0.5,` +
					`"cached-tokens":2000,"queried-tokens":8000,` +
					`"num-requests-total":{"streaming":412,"non-streaming":1038},` +
					`"total-prompt-tokens":{"non-streaming":80000},` +
					`"queue-time-buckets-values":[0,2,3],` +
					`"ttft-buckets-values":{"streaming":[5,3,2],"non-streaming":[0,0,1,4,10]}}`})
		Expect(err).NotTo(HaveOccurred())
	})

	It("Should report the configured values", func() {
		metricsData := sampleMetrics(client)

		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 10`,
			sglang.SGLangRunningReqsMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 30`,
			sglang.SGLangQueueReqsMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 0.5`,
			sglang.SGLangTokenUsageMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 0.25`,
			sglang.SGLangCacheHitRateMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="true",model_name="%s"} 412`,
			sglang.SGLangRequestsTotalMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="false",model_name="%s"} 1038`,
			sglang.SGLangRequestsTotalMetricName, common.TestModelName)))
	})

	// The absolute token counts are the configured fraction of the cache's
	// capacity, which --fake-metrics does not replace.
	It("Should derive the token counts from the usage fraction", func() {
		metricsData := sampleMetrics(client)

		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 16384`,
			sglang.SGLangMaxTotalNumTokensMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 8192`,
			sglang.SGLangUsedTokensMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 8192`,
			sglang.SGLangKVAvailableTokensMetricName, common.TestModelName)))
	})

	// A series the configuration does not name reports nothing rather than a
	// zero no setting asked for.
	It("Should leave an unnamed series absent", func() {
		metricsData := sampleMetrics(client)

		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="false",model_name="%s"} 80000`,
			sglang.SGLangPromptTokensTotalMetricName, common.TestModelName)))
		Expect(metricsData).NotTo(ContainSubstring(
			sglang.SGLangPromptTokensTotalMetricName + `{is_streaming="true"`))
		Expect(metricsData).NotTo(ContainSubstring(sglang.SGLangGenerationTokensTotalMetricName))
	})

	// Each sample is observed at its bucket's upper boundary, so the count and
	// sum follow from which buckets the configuration fills.
	It("Should report the configured histogram buckets", func() {
		metricsData := sampleMetrics(client)

		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{model_name="%s"} 5`,
			sglang.SGLangQueueTimeMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{is_streaming="true",model_name="%s"} 10`,
			sglang.SGLangTTFTMetricName, common.TestModelName)))
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{is_streaming="false",model_name="%s"} 15`,
			sglang.SGLangTTFTMetricName, common.TestModelName)))
		// Cumulative: 5 at le=0.1, then 5+3 at le=0.2.
		Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_bucket{is_streaming="true",model_name="%s",le="0.2"} 8`,
			sglang.SGLangTTFTMetricName, common.TestModelName)))
	})

	// Real and fake metrics are never reported together, so a served request
	// moves nothing, and a histogram the configuration never names stays absent.
	It("Should report nothing a served request produced", func() {
		message := "This is a test."
		openaiclient, params := getOpenAIClientAndTextParams(client, common.TestModelName, message, false)
		_, err := openaiclient.Completions.New(context.TODO(), params)
		Expect(err).NotTo(HaveOccurred())

		consistentlyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 10`,
				sglang.SGLangRunningReqsMetricName, common.TestModelName)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="false",model_name="%s"} 1038`,
				sglang.SGLangRequestsTotalMetricName, common.TestModelName)))
			g.Expect(metricsData).NotTo(ContainSubstring(sglang.SGLangE2EReqLatencyMetricName))
			g.Expect(metricsData).NotTo(ContainSubstring(sglang.SGLangInterTokenLatencyMetricName))
			// Configured, so present, but unmoved by the request: still 5 samples.
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{model_name="%s"} 5`,
				sglang.SGLangQueueTimeMetricName, common.TestModelName)))
		})
	})

	It("Should apply a partial update over /admin/config", func() {
		resp, err := postFakeMetricsUpdate(client, `{"queue-requests":7}`)
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		eventuallyThenConsistentlyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 7`,
				sglang.SGLangQueueReqsMetricName, common.TestModelName)))
			// Not named by the update, so unchanged.
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 10`,
				sglang.SGLangRunningReqsMetricName, common.TestModelName)))
		})
	})

	It("Should drop the other series of a stream-split metric", func() {
		resp, err := postFakeMetricsUpdate(client,
			`{"num-requests-total":{"streaming":500},"ttft-buckets-values":{"streaming":[1]}}`)
		Expect(err).NotTo(HaveOccurred())
		defer func() {
			Expect(resp.Body.Close()).To(Succeed())
		}()
		Expect(resp.StatusCode).To(Equal(http.StatusOK))

		eventuallyThenConsistentlyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{is_streaming="true",model_name="%s"} 500`,
				sglang.SGLangRequestsTotalMetricName, common.TestModelName)))
			g.Expect(metricsData).NotTo(ContainSubstring(sglang.SGLangRequestsTotalMetricName + `{is_streaming="false"`))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s_count{is_streaming="true",model_name="%s"} 1`,
				sglang.SGLangTTFTMetricName, common.TestModelName)))
			g.Expect(metricsData).NotTo(ContainSubstring(sglang.SGLangTTFTMetricName + `_count{is_streaming="false"`))
		})

		fakeMetrics := getFakeMetricsConfig(client)
		Expect(fakeMetrics["num-requests-total"]).To(MatchJSON(`{"streaming":500}`))
		Expect(fakeMetrics["ttft-buckets-values"]).To(MatchJSON(`{"streaming":[1]}`))
	})
})

var _ = Describe("sglang engine fake-metrics enable", func() {
	It("Should enable fake metrics via POST /admin/config without startup --fake-metrics", func() {
		client, err := startServerWithArgs(context.TODO(),
			[]string{"cmd", "--engine", "sglang", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--enable-metrics"})
		Expect(err).NotTo(HaveOccurred())

		resp, err := postFakeMetricsUpdate(client, `{"running-requests":20,"queue-requests":10,"token-usage":0.95}`)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		Expect(resp.Body.Close()).To(Succeed())

		eventuallyThenConsistentlyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 20`,
				sglang.SGLangRunningReqsMetricName, common.TestModelName)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 10`,
				sglang.SGLangQueueReqsMetricName, common.TestModelName)))
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 0.95`,
				sglang.SGLangTokenUsageMetricName, common.TestModelName)))
		})

		// Partial update still works after the cold enable.
		resp, err = postFakeMetricsUpdate(client, `{"queue-requests":7}`)
		Expect(err).NotTo(HaveOccurred())
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		Expect(resp.Body.Close()).To(Succeed())

		eventuallyThenConsistentlyMetrics(client, func(g Gomega, metricsData string) {
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 7`,
				sglang.SGLangQueueReqsMetricName, common.TestModelName)))
			// Not named by the update, so unchanged.
			g.Expect(metricsData).To(ContainSubstring(fmt.Sprintf(`%s{model_name="%s"} 20`,
				sglang.SGLangRunningReqsMetricName, common.TestModelName)))
		})
	})
})
