/*
Copyright 2025 The llm-d-inference-sim Authors.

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
	"encoding/json"
	"net/http"
	"os"
	"strings"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp/fasthttputil"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

var _ = Describe("Server", func() {

	Context("SSL/HTTPS Configuration", func() {
		It("Should parse SSL certificate configuration correctly", func() {
			tempDir := GinkgoT().TempDir()
			certFile, keyFile, err := GenerateTempCerts(tempDir)
			Expect(err).NotTo(HaveOccurred())

			oldArgs := os.Args
			defer func() {
				os.Args = oldArgs
			}()

			os.Args = []string{"cmd", "--model", common.TestModelName, "--ssl-certfile", certFile, "--ssl-keyfile", keyFile}
			config, err := common.ParseCommandParamsAndLoadConfig(common.NoopEngine{})
			Expect(err).NotTo(HaveOccurred())
			Expect(config.SSL.Enabled()).To(BeTrue())
			Expect(config.SSL.SSLCertFile).To(Equal(certFile))
			Expect(config.SSL.SSLKeyFile).To(Equal(keyFile))
		})

		It("Should parse self-signed certificate configuration correctly", func() {
			oldArgs := os.Args
			defer func() {
				os.Args = oldArgs
			}()

			os.Args = []string{"cmd", "--model", common.TestModelName, "--self-signed-certs"}
			config, err := common.ParseCommandParamsAndLoadConfig(common.NoopEngine{})
			Expect(err).NotTo(HaveOccurred())
			Expect(config.SSL.Enabled()).To(BeTrue())
			Expect(config.SSL.SelfSignedCerts).To(BeTrue())
		})

		It("Should create self-signed TLS certificate successfully", func() {
			cert, err := CreateSelfSignedTLSCertificate()
			Expect(err).NotTo(HaveOccurred())
			Expect(cert.Certificate).To(HaveLen(1))
			Expect(cert.PrivateKey).NotTo(BeNil())
		})

		It("Should validate SSL configuration - both cert and key required", func() {
			tempDir := GinkgoT().TempDir()

			oldArgs := os.Args
			defer func() {
				os.Args = oldArgs
			}()

			certFile, _, err := GenerateTempCerts(tempDir)
			Expect(err).NotTo(HaveOccurred())

			os.Args = []string{"cmd", "--model", common.TestModelName, "--ssl-certfile", certFile}
			_, err = common.ParseCommandParamsAndLoadConfig(common.NoopEngine{})
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("both ssl-certfile and ssl-keyfile must be provided together"))

			_, keyFile, err := GenerateTempCerts(tempDir)
			Expect(err).NotTo(HaveOccurred())

			os.Args = []string{"cmd", "--model", common.TestModelName, "--ssl-keyfile", keyFile}
			_, err = common.ParseCommandParamsAndLoadConfig(common.NoopEngine{})
			Expect(err).To(HaveOccurred())
			Expect(err.Error()).To(ContainSubstring("both ssl-certfile and ssl-keyfile must be provided together"))
		})
	})

	DescribeTable("Should answer a request it cannot read with an error",
		func(request string, expectedStatus int) {
			ctx, cancel := context.WithCancel(context.Background())
			DeferCleanup(cancel)
			sim := newRunningSim(ctx)
			listener := fasthttputil.NewInmemoryListener()
			DeferCleanup(listener.Close)
			go New(klog.Background(), sim, &sim.Context).StartHTTPServer(ctx, listener, fakeTransport{}) //nolint:errcheck

			conn, err := listener.Dial()
			Expect(err).NotTo(HaveOccurred())
			DeferCleanup(conn.Close)
			_, err = conn.Write([]byte(request))
			Expect(err).NotTo(HaveOccurred())

			resp, err := http.ReadResponse(bufio.NewReader(conn), nil)
			Expect(err).NotTo(HaveOccurred())
			defer resp.Body.Close() //nolint:errcheck
			Expect(resp.StatusCode).To(Equal(expectedStatus))
			var body api.ErrorResponse
			Expect(json.NewDecoder(resp.Body).Decode(&body)).To(Succeed())
			Expect(body.Error.Code).To(Equal(expectedStatus))
			Expect(body.Error.Type).To(Equal("BadRequestError"))
		},
		Entry("headers larger than the read buffer",
			"GET /metrics?"+strings.Repeat("a", 1<<20)+" HTTP/1.1\r\nHost: localhost\r\n\r\n", http.StatusRequestHeaderFieldsTooLarge),
		Entry("body larger than max-request-body-size-mb",
			"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5242880\r\n\r\n", http.StatusRequestEntityTooLarge),
		Entry("not HTTP", "garbage\r\n\r\n", http.StatusBadRequest),
	)
})
