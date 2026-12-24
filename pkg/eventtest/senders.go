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

// Package eventtest helps specs that receive KV events. Only tests import it,
// because it links ginkgo.
package eventtest

import (
	"sync"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
)

// Senders runs the functions that cause KV events while a spec waits for the
// events. Call Wait before the spec ends: it stops what the functions use, which
// would fail one that is still running.
type Senders struct {
	wg sync.WaitGroup
}

// Go runs send in a goroutine. If send fails, sub is closed, so that a spec
// waiting for an event from it fails instead of blocking.
func (s *Senders) Go(sub zmq4.Socket, send func()) {
	s.wg.Go(func() {
		succeeded := false
		defer func() {
			if !succeeded {
				_ = sub.Close()
			}
		}()
		defer ginkgo.GinkgoRecover()
		send()
		succeeded = true
	})
}

// Wait waits for every function passed to Go.
func (s *Senders) Wait() {
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.wg.Wait()
	}()
	gomega.Eventually(done, 10*time.Second).Should(gomega.BeClosed())
}
