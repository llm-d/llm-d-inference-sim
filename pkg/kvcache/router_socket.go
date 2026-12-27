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
package kvcache

import (
	"context"
	"net"
	"time"

	"github.com/go-logr/logr"
	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
)

// recvErrorBackoff bounds how fast we retry socket.Recv() after a
// non-context error, so a persistent receive failure can't busy-spin the
// loop or flood the log.
const recvErrorBackoff = 100 * time.Millisecond

// routerSocket is a ZMQ ROUTER socket that answers the requests of REQ
// sockets.
type routerSocket struct {
	endpoint string
	logger   logr.Logger // named after the service
	socket   zmq4.Socket // set by listen; nil until then
}

// listen creates and binds the ROUTER socket, returning the resolved address.
// This matters when endpoint uses a wildcard port (e.g. "tcp://127.0.0.1:0"):
// the caller can only learn the OS-assigned port after Listen succeeds, which
// is why binding is split out from serving rather than happening inside it.
// The socket is kept open until serveRequests returns; call serveRequests
// exactly once after a successful listen.
func (r *routerSocket) listen(ctx context.Context) (net.Addr, error) {
	socket := zmq4.NewRouter(ctx)
	if err := socket.Listen(r.endpoint); err != nil {
		_ = socket.Close()
		return nil, err
	}
	r.socket = socket

	addr := socket.Addr()
	r.logger.V(logging.INFO).Info("Listening", "endpoint", addr.String())
	return addr, nil
}

// serveRequests passes each request on the socket bound by listen to handle,
// until ctx is cancelled. A request arrives as [identity, empty-delimiter,
// request] (REQ/ROUTER pair); a reply goes back to the same identity.
func (r *routerSocket) serveRequests(ctx context.Context, handle func(identity, request []byte)) error {
	defer r.socket.Close() //nolint:errcheck

	for {
		msg, err := r.socket.Recv()
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			r.logger.Error(err, "Receive error")
			select {
			case <-ctx.Done():
				return nil
			case <-time.After(recvErrorBackoff):
			}
			continue
		}

		// ROUTER + REQ framing: [identity, empty-delimiter, payload]
		if len(msg.Frames) != 3 {
			r.logger.V(logging.DEBUG).Info("Unexpected frame count, ignoring", "frames", len(msg.Frames))
			continue
		}

		// msg.Frames[1] is the empty delimiter inserted by the REQ socket.
		handle(msg.Frames[0], msg.Frames[2])
	}
}
