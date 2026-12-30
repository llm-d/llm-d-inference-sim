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
	"io"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// sseKeepAliveComment is the frame vLLM sends on an idle stream. SSE clients
// skip comments.
const sseKeepAliveComment = ": keep-alive\n\n"

// streamWriter records when a stream last sent bytes.
type streamWriter struct {
	io.Writer
	lastWrite time.Time
}

func (w *streamWriter) Write(p []byte) (int, error) {
	n, err := w.Writer.Write(p)
	w.lastWrite = time.Now()
	return n, err
}

// receive returns the next response of the stream, or false once there is none
// left. While it waits it sends a keep-alive comment each time the stream has
// been idle for keepAlive, unless that is 0.
func (w *streamWriter) receive(responses <-chan *endpoint.ResponseInfo, keepAlive time.Duration) (*endpoint.ResponseInfo, bool, error) {
	if keepAlive == 0 {
		response, ok := <-responses
		return response, ok, nil
	}
	timer := time.NewTimer(time.Until(w.lastWrite.Add(keepAlive)))
	defer timer.Stop()
	for {
		select {
		case response, ok := <-responses:
			return response, ok, nil
		case <-timer.C:
			if _, err := io.WriteString(w, sseKeepAliveComment); err != nil {
				return nil, false, err
			}
			timer.Reset(keepAlive)
		}
	}
}
