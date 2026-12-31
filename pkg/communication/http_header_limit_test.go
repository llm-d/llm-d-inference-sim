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
	"bufio"
	"context"
	"fmt"
	"io"
	"net/http"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/valyala/fasthttp/fasthttputil"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = DescribeTable("request header limit: a /metrics query of 8 KB",
	func(limitKB, expectedStatus int, expectedBody string) {
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		sim := newRunningSim(ctx)
		sim.Context.Config().EnableMetrics = true
		sim.Context.Config().MaxRequestHeaderSizeKB = limitKB
		sim.MetricsRegistry().MustRegister(prometheus.NewGauge(prometheus.GaugeOpts{Name: "test_gauge"}))
		listener := fasthttputil.NewInmemoryListener()
		DeferCleanup(listener.Close)
		go New(klog.Background(), sim, &sim.Context).StartHTTPServer(ctx, listener, fakeTransport{}) //nolint:errcheck

		conn, err := listener.Dial()
		Expect(err).NotTo(HaveOccurred())
		DeferCleanup(conn.Close)
		_, err = fmt.Fprintf(conn, "GET /metrics?name[]=test_gauge&name[]=%s HTTP/1.1\r\nHost: localhost\r\n\r\n",
			strings.Repeat("a", 8<<10))
		Expect(err).NotTo(HaveOccurred())

		resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
		Expect(err).NotTo(HaveOccurred())
		defer resp.Body.Close() //nolint:errcheck
		Expect(resp.StatusCode).To(Equal(expectedStatus))
		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		Expect(string(body)).To(ContainSubstring(expectedBody))
	},
	Entry("gets its metrics by default", common.NewConfig().MaxRequestHeaderSizeKB, http.StatusOK, "test_gauge 0"),
	Entry("gets a 431 when max-request-header-size-kb is 4", 4, http.StatusRequestHeaderFieldsTooLarge, "BadRequestError"),
)
