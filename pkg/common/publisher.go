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
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"weak"

	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/go-zeromq/zmq4/transport"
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

const (
	pubTCPTransport = "llmd-pub-tcp"
	pubIPCTransport = "llmd-pub-ipc"
)

var registerPubTransportsOnce sync.Once

type pubTrackerKey struct{}

// pubTracker tracks the listener and accepted connections of one bound PUB
// socket so Close can interrupt blocked writes and release the endpoint before
// zmq4's socket.Close tries to acquire sck.mu.
//
// Connections are stored as weak pointers with runtime.AddCleanup so failed
// ZMTP compatibility checks that never trigger a Read/Write error do not pin
// connections or FDs in memory.
type pubTracker struct {
	mu        sync.Mutex
	closed    bool
	socketCtx context.Context
	listener  *trackedListener
	nextID    uint64
	conns     map[uint64]weak.Pointer[trackedConn]
}

func newPubTracker() *pubTracker {
	return &pubTracker{conns: make(map[uint64]weak.Pointer[trackedConn])}
}

func (t *pubTracker) setSocketCtx(ctx context.Context) {
	t.mu.Lock()
	t.socketCtx = ctx
	t.mu.Unlock()
}

func (t *pubTracker) socketContext() context.Context {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.socketCtx
}

func (t *pubTracker) setListener(ln *trackedListener) {
	t.mu.Lock()
	closed := t.closed
	if !closed {
		t.listener = ln
	}
	t.mu.Unlock()
	if closed {
		_ = ln.Close()
	}
}

func (t *pubTracker) clearListener(ln *trackedListener) {
	t.mu.Lock()
	if t.listener == ln {
		t.listener = nil
	}
	t.mu.Unlock()
}

func (t *pubTracker) addConn(c *trackedConn) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return false
	}
	t.nextID++
	id := t.nextID
	c.id = id
	t.conns[id] = weak.Make(c)
	c.cleanup = runtime.AddCleanup(c, t.removeConnID, id)
	return true
}

func (t *pubTracker) removeConnID(id uint64) {
	t.mu.Lock()
	delete(t.conns, id)
	t.mu.Unlock()
}

func (t *pubTracker) connCount() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.conns)
}

func stripNetErrClosed(err error) error {
	filtered, _ := stripNetErrClosedRec(err)
	return filtered
}

func stripNetErrClosedRec(err error) (error, bool) {
	if err == nil {
		return nil, false
	}
	if multi, ok := err.(interface{ Unwrap() []error }); ok {
		children := multi.Unwrap()
		kept := make([]error, 0, len(children))
		changed := false
		for _, child := range children {
			filtered, childChanged := stripNetErrClosedRec(child)
			if childChanged || (child != nil && filtered == nil) {
				changed = true
			}
			if filtered != nil {
				kept = append(kept, filtered)
			}
		}
		if !changed {
			return err, false
		}
		switch len(kept) {
		case 0:
			return nil, true
		case 1:
			return kept[0], true
		default:
			return errors.Join(kept...), true
		}
	}
	if single, ok := err.(interface{ Unwrap() error }); ok {
		if inner := single.Unwrap(); inner != nil {
			filtered, changed := stripNetErrClosedRec(inner)
			if filtered == nil {
				return nil, true
			}
			if !changed {
				return err, false
			}
			return filtered, true
		}
	}
	if errors.Is(err, net.ErrClosed) {
		return nil, true
	}
	return err, false
}

func (t *pubTracker) interrupt() error {
	t.mu.Lock()
	t.closed = true
	ln := t.listener
	t.listener = nil
	conns := make([]*trackedConn, 0, len(t.conns))
	for _, wp := range t.conns {
		if c := wp.Value(); c != nil {
			conns = append(conns, c)
		}
	}
	t.conns = nil
	t.mu.Unlock()

	var errs []error
	if ln != nil {
		if err := stripNetErrClosed(ln.Close()); err != nil {
			errs = append(errs, err)
		}
	}
	for _, c := range conns {
		if err := stripNetErrClosed(c.Close()); err != nil {
			errs = append(errs, err)
		}
	}
	if len(errs) == 1 {
		return errs[0]
	}
	return errors.Join(errs...)
}

// resolveBoundIPCSocket resolves the real filesystem path and FileInfo for a
// newly bound non-Linux "@" Unix socket without lexically collapsing ".."
// across parent symlinks. Returns ("", nil) if the socket path or identity
// cannot be verified.
func resolveBoundIPCSocket(addr string) (string, os.FileInfo) {
	idx := strings.LastIndexByte(addr, '/')
	var rawParent, baseName string
	switch {
	case idx < 0:
		rawParent = "."
		baseName = addr
	case idx == 0:
		rawParent = "/"
		baseName = addr[1:]
	default:
		rawParent = addr[:idx]
		baseName = addr[idx+1:]
	}
	if baseName == "" || baseName == "." || baseName == ".." {
		return "", nil
	}
	evalParent, err := filepath.EvalSymlinks(rawParent)
	if err != nil {
		return "", nil
	}
	absParent, err := filepath.Abs(evalParent)
	if err != nil {
		return "", nil
	}
	realPath := filepath.Join(absParent, baseName)
	boundInfo, err := os.Lstat(realPath)
	if err != nil || boundInfo.Mode()&os.ModeSocket == 0 {
		return "", nil
	}
	addrInfo, err := os.Lstat(addr)
	if err != nil || !os.SameFile(addrInfo, boundInfo) {
		return "", nil
	}
	return realPath, boundInfo
}

type managedTransport struct {
	base  transport.Transport
	isIPC bool
}

func (t managedTransport) Dial(ctx context.Context, dialer transport.Dialer, addr string) (net.Conn, error) {
	return t.base.Dial(ctx, dialer, addr)
}

func (t managedTransport) Listen(ctx context.Context, addr string) (net.Listener, error) {
	tracker, _ := ctx.Value(pubTrackerKey{}).(*pubTracker)
	if tracker != nil {
		tracker.setSocketCtx(ctx)
	}
	ln, err := t.base.Listen(ctx, addr)
	if err != nil {
		return nil, err
	}
	// On non-Linux systems net.UnixListener.Close skips unlinking paths that
	// start with "@", and the custom ipc transport bypasses zmq4's os.Remove.
	// Record the symlink-resolved path and FileInfo after Listen succeeds so
	// Close unlinks only the socket created here without touching Linux abstract
	// sockets.
	var (
		unlinkPath string
		unlinkInfo os.FileInfo
	)
	if t.isIPC && runtime.GOOS != "linux" && strings.HasPrefix(addr, "@") {
		unlinkPath, unlinkInfo = resolveBoundIPCSocket(addr)
	}
	tl := &trackedListener{
		Listener:   ln,
		tracker:    tracker,
		unlinkPath: unlinkPath,
		unlinkInfo: unlinkInfo,
	}
	if tracker != nil {
		tracker.setListener(tl)
	}
	return tl, nil
}

func (t managedTransport) Addr(ep string) (string, error) {
	return t.base.Addr(ep)
}

type trackedListener struct {
	net.Listener
	tracker    *pubTracker
	unlinkPath string
	unlinkInfo os.FileInfo
	closeOnce  sync.Once
	closeErr   error
}

func (l *trackedListener) Accept() (net.Conn, error) {
	c, err := l.Listener.Accept()
	if err != nil {
		return nil, err
	}
	if l.tracker == nil {
		return c, nil
	}
	tc := &trackedConn{Conn: c, tracker: l.tracker}
	if !l.tracker.addConn(tc) {
		_ = c.Close()
		return nil, net.ErrClosed
	}
	return tc, nil
}

func (l *trackedListener) Close() error {
	l.closeOnce.Do(func() {
		if l.tracker != nil {
			l.tracker.clearListener(l)
		}
		closeErr := l.Listener.Close()
		var removeErr error
		if l.unlinkPath != "" && l.unlinkInfo != nil {
			curInfo, statErr := os.Lstat(l.unlinkPath)
			switch {
			case statErr != nil:
				if !errors.Is(statErr, os.ErrNotExist) {
					removeErr = statErr
				}
			case curInfo.Mode()&os.ModeSocket != 0 && os.SameFile(curInfo, l.unlinkInfo):
				if err := os.Remove(l.unlinkPath); err != nil && !errors.Is(err, os.ErrNotExist) {
					removeErr = err
				}
			}
		}
		l.closeErr = errors.Join(closeErr, removeErr)
	})
	return l.closeErr
}

type trackedConn struct {
	net.Conn
	tracker   *pubTracker
	id        uint64
	cleanup   runtime.Cleanup
	closeOnce sync.Once
	closeErr  error
}

func isTimeoutError(err error) bool {
	var netErr net.Error
	return errors.As(err, &netErr) && netErr.Timeout()
}

func (c *trackedConn) Read(b []byte) (int, error) {
	n, err := c.Conn.Read(b)
	if err != nil && !isTimeoutError(err) {
		// zmq4 v0.17.0 does not close accepted connections when Open fails, so
		// release the FD and tracker entry immediately on non-timeout errors.
		_ = c.Close()
	}
	return n, err
}

func (c *trackedConn) Write(b []byte) (int, error) {
	n, err := c.Conn.Write(b)
	if err != nil && !isTimeoutError(err) {
		_ = c.Close()
	}
	return n, err
}

func (c *trackedConn) Close() error {
	c.closeOnce.Do(func() {
		c.cleanup.Stop()
		if c.tracker != nil {
			c.tracker.removeConnID(c.id)
		}
		c.closeErr = c.Conn.Close()
	})
	return c.closeErr
}

func ensureManagedTransports() {
	registerPubTransportsOnce.Do(func() {
		if err := zmq4.RegisterTransport(pubTCPTransport, managedTransport{base: transport.New("tcp")}); err != nil {
			panic(fmt.Errorf("failed to register %s transport: %w", pubTCPTransport, err))
		}
		if err := zmq4.RegisterTransport(pubIPCTransport, managedTransport{base: transport.New("unix"), isIPC: true}); err != nil {
			panic(fmt.Errorf("failed to register %s transport: %w", pubIPCTransport, err))
		}
	})
}

func managedListenEndpoint(endpoint string) string {
	if rest, ok := strings.CutPrefix(endpoint, "tcp://"); ok {
		return pubTCPTransport + "://" + rest
	}
	if rest, ok := strings.CutPrefix(endpoint, "ipc://"); ok {
		return pubIPCTransport + "://" + rest
	}
	return endpoint
}

type bindError struct {
	msg string
	err error
}

func (e *bindError) Error() string { return e.msg }
func (e *bindError) Unwrap() error { return e.err }

func sanitizeBindError(endpoint, listenEndpoint string, err error) error {
	detail := err.Error()
	detail = strings.ReplaceAll(detail, listenEndpoint, endpoint)
	detail = strings.ReplaceAll(detail, pubTCPTransport, "tcp")
	detail = strings.ReplaceAll(detail, pubIPCTransport, "ipc")
	return &bindError{
		msg: fmt.Sprintf("failed to bind ZMQ publisher %q: %s", endpoint, detail),
		err: err,
	}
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

	// closeMu guards single-shot socket shutdown and coordinates with the
	// initial background dial goroutine in dial mode.
	closeMu    sync.Mutex
	closed     bool
	dialing    bool
	sockCancel context.CancelFunc
	tracker    *pubTracker   // non-nil for bound publishers
	dialDone   chan struct{} // nil in bind mode; closed when the initial dial goroutine exits
}

// NewPublisher creates a new ZMQ publisher.
// endpoint is the ZMQ address:
//   - "tcp://*:<port>": binds (server mode, like vLLM's default)
//   - "tcp://<ip>:<port>": dials (client mode)
func NewPublisher(ctx context.Context, endpoint string) (*Publisher, error) {
	if EndpointBinds(endpoint) {
		ensureManagedTransports()
		tracker, _ := ctx.Value(pubTrackerKey{}).(*pubTracker)
		if tracker == nil {
			tracker = newPubTracker()
		}
		bindCtx, bindCancel := context.WithCancel(context.WithValue(ctx, pubTrackerKey{}, tracker))
		socket := zmq4.NewPub(bindCtx,
			// -1 means try forever
			zmq4.WithDialerMaxRetries(-1),
			// reconnect if server restarts; dial mode only, because a bound socket would
			// dial its own endpoint on every lost connection and can deadlock
			zmq4.WithAutomaticReconnect(false),
			// wait 1s between attempts
			zmq4.WithDialerRetry(time.Second),
		)
		log.FromContext(ctx).Info("ZMQ publisher binding", "endpoint", endpoint)
		listenEndpoint := managedListenEndpoint(endpoint)
		if err := socket.Listen(listenEndpoint); err != nil {
			// Release the locally owned socket context while preserving the bind error.
			// Known zmq4 v0.17.0 limit: Socket.Close never closes pubMWriter, so its
			// writer goroutine remains alive by library design.
			_ = socket.Close()
			bindCancel()
			return nil, sanitizeBindError(endpoint, listenEndpoint, err)
		}
		log.FromContext(ctx).Info("ZMQ publisher bound", "endpoint", endpoint)

		return &Publisher{
			socket:   socket,
			endpoint: endpoint,
			// seqNum starts at -1 (as uint64 max) so the first PublishEvent call
			// wraps to 0, matching vLLM's 0-based itertools.count() sequence.
			seqNum:     ^uint64(0),
			sockCancel: bindCancel,
			tracker:    tracker,
		}, nil
	}

	// Keep dialCtx alive after a successful initial dial because zmq4 derives
	// the live socket context from it; Close cancels dialCtx during shutdown.
	dialCtx, dialCancel := context.WithCancel(ctx)
	socket := zmq4.NewPub(dialCtx,
		// -1 means try forever
		zmq4.WithDialerMaxRetries(-1),
		// reconnect if server restarts
		zmq4.WithAutomaticReconnect(true),
		// wait 1s between attempts
		zmq4.WithDialerRetry(time.Second),
	)
	p := &Publisher{
		socket:   socket,
		endpoint: endpoint,
		// seqNum starts at -1 (as uint64 max) so the first PublishEvent call
		// wraps to 0, matching vLLM's 0-based itertools.count() sequence.
		seqNum:     ^uint64(0),
		dialing:    true,
		sockCancel: dialCancel,
		dialDone:   make(chan struct{}),
	}

	go func() {
		defer close(p.dialDone)
		log.FromContext(ctx).Info("ZMQ publisher dialing", "endpoint", endpoint)
		err := socket.Dial(endpoint)

		p.closeMu.Lock()
		p.dialing = false
		shouldClose := p.closed
		p.closeMu.Unlock()

		if shouldClose {
			if closeErr := socket.Close(); closeErr != nil {
				log.FromContext(ctx).Error(closeErr, "failed to close ZMQ publisher", "endpoint", endpoint)
			}
			return
		}

		if err != nil {
			// Context cancellation during shutdown is expected; do not treat it as an error.
			if dialCtx.Err() != nil {
				return
			}
			log.FromContext(ctx).Error(err, "ZMQ dialer exited", "endpoint", endpoint)
		} else {
			log.FromContext(ctx).Info("ZMQ dialer connected", "endpoint", endpoint)
		}
	}()

	return p, nil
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
//
// Close is safe on a nil receiver, a zero value, and repeated calls. The
// underlying socket is closed at most once so a second Close cannot unlink an
// IPC path rebound by a successor.
//
// In bind mode, Close cancels the socket context and interrupts the tracked
// listener and connections before calling Socket.Close. In zmq4 v0.17.0, a
// stalled peer write holds pubMWriter.mu while a joining peer holds socket.mu
// waiting on pubMWriter.mu, which would otherwise block Socket.Close
// indefinitely. Closing the tracked listener releases the TCP port or unlinks
// the IPC path via net.UnixListener.Close once.
//
// In dial mode, Close cancels sockCancel and returns without waiting on an
// in-flight initial Dial; the dial goroutine closes the socket once Dial
// returns, including on late handshake success. Known zmq4 v0.17.0 limits:
//   - pubMWriter.run stays alive after Close because Socket.Close never closes
//     the writer pool.
//   - A peer-stalled ZMTP handshake inside Dial cannot be unblocked without the
//     peer closing the connection.
//   - Automatic reconnect on a live disconnect runs inside zmq4 outside this
//     wrapper.
func (p *Publisher) Close() error {
	if p == nil {
		return nil
	}
	p.closeMu.Lock()
	if p.closed || p.socket == nil {
		p.closeMu.Unlock()
		return nil
	}
	p.closed = true
	sockCancel := p.sockCancel
	dialing := p.dialing
	tracker := p.tracker
	socket := p.socket
	p.closeMu.Unlock()

	if sockCancel != nil {
		sockCancel()
	}
	var interruptErr error
	if tracker != nil {
		interruptErr = tracker.interrupt()
	}
	if dialing {
		return interruptErr
	}
	sockErr := stripNetErrClosed(socket.Close())
	if sockErr == nil {
		return interruptErr
	}
	if interruptErr == nil {
		return sockErr
	}
	if errors.Is(interruptErr, sockErr) {
		return interruptErr
	}
	return errors.Join(interruptErr, sockErr)
}
