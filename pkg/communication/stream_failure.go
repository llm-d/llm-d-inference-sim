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
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// XStreamFailureHeader makes a streamed chat or text completion fail
// mid-stream: "<type>;after=<N>", with an optional ";id=<text>" that only tells
// one value from another. Each value fails only the first accepted request
// that carries it.
const XStreamFailureHeader = "X-Stream-Failure"

// maxStreamFailureValues is the number of X-Stream-Failure values remembered.
// Once it is reached, a new value pushes out the oldest one, which fails a
// request again if it comes back.
const maxStreamFailureValues = 1024

// streamFailureValues holds the X-Stream-Failure values that requests have
// taken, oldest first, up to a limit.
type streamFailureValues struct {
	mu     sync.Mutex
	limit  int
	values []string
	taken  map[string]struct{}
}

func newStreamFailureValues(limit int) *streamFailureValues {
	return &streamFailureValues{limit: limit, taken: make(map[string]struct{})}
}

// take records value and reports whether no request holds it already.
func (v *streamFailureValues) take(value string) bool {
	v.mu.Lock()
	defer v.mu.Unlock()
	if _, ok := v.taken[value]; ok {
		return false
	}
	if len(v.values) == v.limit {
		delete(v.taken, v.values[0])
		v.values = v.values[1:]
	}
	v.values = append(v.values, value)
	v.taken[value] = struct{}{}
	return true
}

// release forgets value, so that the next request carrying it takes it.
func (v *streamFailureValues) release(value string) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if _, ok := v.taken[value]; !ok {
		return
	}
	delete(v.taken, value)
	v.values = slices.DeleteFunc(v.values, func(s string) bool { return s == value })
}

// seenStreamFailures is shared by every server in the process, so a retry with
// the same value goes through whichever rank or port receives it.
var seenStreamFailures = newStreamFailureValues(maxStreamFailureValues)

// errStreamFailureDisconnect closes the pipe of a stream that an injected
// failure cuts off, which makes fasthttp drop the connection instead of ending
// the response.
var errStreamFailureDisconnect = errors.New("injected mid-stream disconnect")

// parseStreamFailureHeader reads an X-Stream-Failure value.
func parseStreamFailureHeader(value string) (*api.StreamFailure, error) {
	parts := strings.Split(value, ";")
	failure := api.StreamFailure{Type: strings.TrimSpace(parts[0])}
	if !slices.Contains(common.ValidStreamFailureTypes, failure.Type) {
		return nil, fmt.Errorf("unknown failure type %q, valid types are: %s", failure.Type,
			strings.Join(common.ValidStreamFailureTypes, ", "))
	}
	for _, part := range parts[1:] {
		key, val, _ := strings.Cut(strings.TrimSpace(part), "=")
		switch key {
		case "after":
			n, err := strconv.Atoi(val)
			if err != nil || n < 1 {
				return nil, fmt.Errorf("after must be a positive integer, got %q", val)
			}
			failure.AfterTokens = n
		case "id":
		default:
			return nil, fmt.Errorf("unknown parameter %q, valid parameters are after and id", key)
		}
	}
	if failure.AfterTokens == 0 {
		return nil, errors.New("missing after=<N>")
	}
	return &failure, nil
}

// applyStreamFailureHeader sets the mid-stream failure that an X-Stream-Failure
// value asks for on req, unless another request holds the same value.
func applyStreamFailureHeader(req api.Request, value string) *api.Error {
	failure, err := parseStreamFailureHeader(value)
	if err != nil {
		errToSend := api.NewError(fmt.Sprintf("Invalid %s header value %q: %s", XStreamFailureHeader, value, err),
			fasthttp.StatusBadRequest, nil)
		return &errToSend
	}
	if seenStreamFailures.take(value) {
		failure.HeaderValue = value
		req.SetStreamFailure(failure)
	}
	return nil
}

// releaseStreamFailure gives back the X-Stream-Failure value that failure came
// from, if any, for a request rejected before its stream started, so that a
// retry carrying the value is still cut.
func releaseStreamFailure(failure *api.StreamFailure) {
	if failure != nil && failure.HeaderValue != "" {
		seenStreamFailures.release(failure.HeaderValue)
	}
}

// failStream ends a stream with an injected failure of the given type. It
// returns the error to close the stream's pipe with, nil to end the response.
func (c *Communication) failStream(failureType string, route api.ErrorRoute, w *bufio.Writer,
	respBuilder responseBuilder, abort context.CancelFunc, shutdown <-chan struct{}) error {
	switch failureType {
	case common.StreamFailureTypeErrorEvent:
		// The frame vLLM streams for a request that ends with an internal error.
		err := api.NewError("Internal server error", fasthttp.StatusInternalServerError, nil)
		c.sendStreamErrorAndDone(route, w, respBuilder, &err)
		return nil
	case common.StreamFailureTypeStall:
		// The writer cannot see the client leave, so the stall lasts until the
		// server shuts down. The other choices are stopped first, since the
		// abort deferred by the writer only runs once it returns.
		abort()
		<-shutdown
	}
	return errStreamFailureDisconnect
}
