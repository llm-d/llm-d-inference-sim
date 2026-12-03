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

package tokenizer

import (
	"context"
	"testing"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"k8s.io/klog/v2"
)

var tokenizerMngr *TokenizerManager

func TestTokenizer(t *testing.T) {
	if testing.Short() {
		t.Skip("requires Docker to start the vLLM render container")
	}
	RegisterFailHandler(Fail)
	RunSpecs(t, "Tokenizer Suite")
}

var _ = BeforeSuite(func() {
	tokenizerMngr = NewTokenizerManager()
	err := tokenizerMngr.Init(context.Background(), klog.Background())
	Expect(err).ShouldNot(HaveOccurred())
})

var _ = AfterSuite(func() {
	tokenizerMngr.Clean()
})
