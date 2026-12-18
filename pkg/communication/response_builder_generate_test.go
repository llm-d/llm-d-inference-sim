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
	"encoding/json"
	"fmt"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

var _ = Describe("Generate HTTP response", func() {
	It("carries the usage, the model and the creation time when not streamed", func() {
		ctx := context.Background()
		sim := newRunningSim(ctx)
		c := &Communication{logger: klog.Background(), transport: fakeTransport{}}

		req := &endpoint.GenerateRequest{}
		Expect(req.Unmarshal([]byte(fmt.Sprintf(`{"model":%q,"token_ids":[1,2,3,4,5],"sampling_params":{"max_tokens":3}}`,
			common.TestModelName)))).To(Succeed())
		req.SetRequestID("generate-usage")
		numChoices, _, respChan, topErr, _ := sim.HandleRequest(ctx, req)
		Expect(topErr).To(BeNil())

		before := time.Now().Unix()
		httpCtx := &fasthttp.RequestCtx{}
		c.sendNonStream(httpCtx, *respChan, &generateHTTPRespBuilder{}, numChoices)
		Expect(httpCtx.Response.StatusCode()).To(Equal(fasthttp.StatusOK))

		var resp struct {
			Model   string     `json:"model"`
			Created int64      `json:"created"`
			Usage   *api.Usage `json:"usage"`
		}
		Expect(json.Unmarshal(httpCtx.Response.Body(), &resp)).To(Succeed())
		Expect(resp.Usage).To(Equal(&api.Usage{PromptTokens: 5, CompletionTokens: 3, TotalTokens: 8,
			PromptTokensDetails: &api.PromptTokensDetails{}}))
		Expect(resp.Model).To(Equal(common.TestModelName))
		Expect(resp.Created).To(BeNumerically(">=", before))
	})
})
