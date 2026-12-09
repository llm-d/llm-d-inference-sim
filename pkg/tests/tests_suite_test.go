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

package tests

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"testing"

	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	testcontainers "github.com/testcontainers/testcontainers-go"
	"k8s.io/klog/v2"
)

var (
	tokenizerMngr *tokenizer.TokenizerManager
	// hostImagesURL is the base URL from which the render container can fetch
	// files under test/images.
	hostImagesURL string
	imagesServer  *http.Server
)

func TestSimulator(t *testing.T) {
	if testing.Short() {
		t.Skip("requires Docker for the render and image containers")
	}
	RegisterFailHandler(Fail)
	RunSpecs(t, "Tests Suite")
}

var _ = BeforeSuite(func() {
	tokenizerMngr = tokenizer.NewTokenizerManager()

	// The render container fetches image URLs itself, so an image hosted
	// outside the test run makes the tests depend on that host. Serve the test
	// images from this process on every interface instead; the container
	// reaches them through testcontainers' host alias (see startRenderContainer).
	listener, err := net.Listen("tcp", "0.0.0.0:0")
	Expect(err).ShouldNot(HaveOccurred())
	imagesServer = &http.Server{Handler: http.FileServer(http.Dir("../../test/images"))}
	go func() {
		_ = imagesServer.Serve(listener)
	}()
	tcpAddr, ok := listener.Addr().(*net.TCPAddr)
	Expect(ok).To(BeTrue())
	hostImagesURL = fmt.Sprintf("http://%s:%d", testcontainers.HostInternal, tcpAddr.Port)

	err = tokenizerMngr.Init(context.Background(), klog.Background())
	Expect(err).ShouldNot(HaveOccurred())
})

var _ = AfterSuite(func() {
	tokenizerMngr.Clean()
	if imagesServer != nil {
		Expect(imagesServer.Close()).To(Succeed())
	}
})
