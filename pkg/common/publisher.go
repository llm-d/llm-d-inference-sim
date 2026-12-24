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

package common

import (
	"context"
	"encoding/binary"
	"fmt"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/vmihailenco/msgpack/v5"
	"k8s.io/klog/v2"
	"sigs.k8s.io/controller-runtime/pkg/log"
)

// EndpointBinds reports whether a publisher on endpoint binds rather than
// dials: it binds when endpoint contains "*" or "::", and on ipc:// and
// inproc:// addresses, and dials any other address, 0.0.0.0 included.
func EndpointBinds(endpoint string) bool {
	return strings.Contains(endpoint, "*") || strings.Contains(endpoint, "::") ||
		strings.HasPrefix(endpoint, "inproc://") || strings.HasPrefix(endpoint, "ipc://")
}

// ParseEndpointPort splits a ZMQ endpoint string (e.g. "tcp://127.0.0.1:5557")
// into the prefix up to and including the last colon, and the trailing port
// number. ok is false if there is no trailing ":<port>".
func ParseEndpointPort(endpoint string) (prefix string, port int, ok bool) {
	lastColon := strings.LastIndex(endpoint, ":")
	if lastColon < 0 {
		return "", 0, false
	}
	port, err := strconv.Atoi(endpoint[lastColon+1:])
	if err != nil {
		return "", 0, false
	}
	return endpoint[:lastColon+1], port, true
}

// OffsetEndpointPort adds the given offset to the port in a ZMQ endpoint
// string (e.g. "tcp://127.0.0.1:5557"). Returns the original
// endpoint unchanged if parsing fails.
func OffsetEndpointPort(endpoint string, offset int) string {
	prefix, port, ok := ParseEndpointPort(endpoint)
	if !ok {
		return endpoint
	}
	return prefix + strconv.Itoa(port+offset)
}

// EncodeSeq encodes a sequence number as an 8-byte big-endian slice, the
// wire format used for the seq frame in both the live PUB stream and KV
// events replay.
func EncodeSeq(seq uint64) []byte {
	b := make([]byte, 8)
	binary.BigEndian.PutUint64(b, seq)
	return b
}

// Publisher sends events to a ZMQ endpoint.
// Mode is auto-detected from the endpoint string:
//   - "tcp://*:<port>" -> bind (server mode, like vLLM's default)
//   - "tcp://<ip>:<port>" -> dial (client mode)
//
// Heuristic mirrors vLLM's ZmqEventPublisher._socket_setup:
// https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/distributed/kv_events.py#L385
// Bind when the endpoint contains a wildcard (*, ::, ipc://, inproc://),
// otherwise dial (connect).
type Publisher struct {
	socket   zmq4.Socket
	endpoint string
	seqNum   uint64
}

// NewPublisher creates a new ZMQ publisher.
// endpoint is the ZMQ address:
//   - "tcp://*:<port>": binds (server mode, like vLLM's default)
//   - "tcp://<ip>:<port>": dials (client mode)
func NewPublisher(ctx context.Context, endpoint string) (*Publisher, error) {
	socket := zmq4.NewPub(ctx,
		// -1 means try forever
		zmq4.WithDialerMaxRetries(-1),
		// reconnect if server restarts; dial mode only, because a bound socket would
		// dial its own endpoint on every lost connection and can deadlock
		zmq4.WithAutomaticReconnect(!EndpointBinds(endpoint)),
		// wait 1s between attempts
		zmq4.WithDialerRetry(time.Second),
	)

	if EndpointBinds(endpoint) {
		log.FromContext(ctx).Info("ZMQ publisher binding", "endpoint", endpoint)
		if err := socket.Listen(endpoint); err != nil {
			return nil, fmt.Errorf("failed to bind ZMQ publisher: %w", err)
		}
		log.FromContext(ctx).Info("ZMQ publisher bound", "endpoint", endpoint)
	} else {
		go func() {
			log.FromContext(ctx).Info("ZMQ publisher dialing", "endpoint", endpoint)
			err := socket.Dial(endpoint)
			if err != nil {
				// Context cancellation during shutdown is expected — don't treat it as an error.
				if ctx.Err() != nil {
					return
				}
				log.FromContext(ctx).Error(err, "ZMQ dialer exited", "endpoint", endpoint)
			} else {
				log.FromContext(ctx).Info("ZMQ dialer connected", "endpoint", endpoint)
			}
		}()
	}

	return &Publisher{
		socket:   socket,
		endpoint: endpoint,
		// seqNum starts at -1 (as uint64 max) so the first PublishEvent call
		// wraps to 0, matching vLLM's 0-based itertools.count() sequence.
		seqNum: ^uint64(0),
	}, nil
}

// PrepareEvent marshals batch and assigns the next monotonically increasing
// sequence number without sending over ZMQ. Callers can pass the result to
// SendEvent, or drop the live send while keeping the sequence advance.
func (p *Publisher) PrepareEvent(batch interface{}) (uint64, []byte, error) {
	payload, err := msgpack.Marshal(batch)
	if err != nil {
		return 0, nil, fmt.Errorf("failed to marshal event batch: %w", err)
	}

	seq := atomic.AddUint64(&p.seqNum, 1)
	return seq, payload, nil
}

// SendEvent sends a prepared [topic, seq, payload] message over ZMQ.
func (p *Publisher) SendEvent(ctx context.Context, topic string, seq uint64, payload []byte) error {
	logger := klog.FromContext(ctx).V(0)

	msg := zmq4.NewMsgFrom([]byte(topic), EncodeSeq(seq), payload)

	if err := p.socket.Send(msg); err != nil {
		return fmt.Errorf("failed to send message to topic %s: %w", topic, err)
	}

	logger.V(logging.TRACE).Info("Published event batch", "topic", topic, "seq", seq)
	return nil
}

// PublishEvent marshals batch, assigns the next sequence number, and sends
// [topic, seq, payload] over ZMQ. Returns the assigned sequence number and
// the marshaled payload so callers can store it without re-encoding.
func (p *Publisher) PublishEvent(ctx context.Context, topic string, batch interface{}) (uint64, []byte, error) {
	seq, payload, err := p.PrepareEvent(batch)
	if err != nil {
		return 0, nil, err
	}

	if err = p.SendEvent(ctx, topic, seq, payload); err != nil {
		return 0, nil, err
	}

	return seq, payload, nil
}

// Close closes the publisher and cleans up resources.
func (p *Publisher) Close() error {
	if p.socket != nil {
		return p.socket.Close()
	}
	return nil
}
