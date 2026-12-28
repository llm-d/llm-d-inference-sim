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
	"io"
	"net"
	"net/http"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/valyala/fasthttp/fasthttputil"
	"k8s.io/klog/v2"
)

var _ = Describe("request header limit", func() {
	It("answers a /metrics query of 8 KB", func() {
		ctx, cancel := context.WithCancel(context.Background())
		DeferCleanup(cancel)
		sim := newRunningSim(ctx)
		sim.Context.Config().EnableMetrics = true
		sim.MetricsRegistry().MustRegister(prometheus.NewGauge(prometheus.GaugeOpts{Name: "test_gauge"}))
		listener := fasthttputil.NewInmemoryListener()
		DeferCleanup(listener.Close)
		go New(klog.Background(), sim, &sim.Context).StartHTTPServer(ctx, listener, fakeTransport{}) //nolint:errcheck

		client := &http.Client{Transport: &http.Transport{
			DialContext: func(context.Context, string, string) (net.Conn, error) { return listener.Dial() },
		}}
		resp, err := client.Get("http://localhost/metrics?name[]=test_gauge&name[]=" + strings.Repeat("a", 8<<10))
		Expect(err).NotTo(HaveOccurred())
		defer resp.Body.Close() //nolint:errcheck
		Expect(resp.StatusCode).To(Equal(http.StatusOK))
		body, err := io.ReadAll(resp.Body)
		Expect(err).NotTo(HaveOccurred())
		Expect(string(body)).To(ContainSubstring("test_gauge 0"))
	})
})
