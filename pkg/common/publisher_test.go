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
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	zmq4 "github.com/go-zeromq/zmq4"
	zmqnull "github.com/go-zeromq/zmq4/security/null"
	"github.com/llm-d/llm-d-inference-sim/pkg/eventtest"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/vmihailenco/msgpack/v5"
)

const (
	topic = "test-topic"
	data  = "Hello"
)

var _ = Describe("Publisher", func() {
	It("should publish and receive correct message", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		sub, endpoint := CreateSub(ctx, "")
		// nolint
		defer sub.Close()

		time.Sleep(100 * time.Millisecond)

		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())

		var senders eventtest.Senders
		senders.Go(sub, func() {
			// Make sure that sub.RecvMessageBytes is called before pub.PublishEvent
			time.Sleep(time.Second)
			_, _, err := pub.PublishEvent(ctx, topic, data)
			Expect(err).NotTo(HaveOccurred())
		})

		// The message should be [topic, seq, payload]
		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())

		// message should have 3 frames: topic, sequence, payload
		Expect(msg.Frames).To(HaveLen(3))

		// check topic
		Expect(string(msg.Frames[0])).To(Equal(topic))

		// check sequence
		seq := binary.BigEndian.Uint64(msg.Frames[1])
		Expect(seq).To(Equal(uint64(0)))

		// check payload
		var payload string
		err = msgpack.Unmarshal(msg.Frames[2], &payload)
		Expect(err).NotTo(HaveOccurred())
		Expect(payload).To(Equal(data))
		senders.Wait()
	})

	It("should publish with passive tcp (*) and receive correct message", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		freePort, err := FreeTCPPort()
		Expect(err).NotTo(HaveOccurred())
		endpoint := fmt.Sprintf("tcp://*:%d", freePort)

		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())

		time.Sleep(100 * time.Millisecond)

		sub := NewSub(ctx)
		err = sub.Dial(endpoint)
		Expect(err).NotTo(HaveOccurred())
		err = sub.SetOption(zmq4.OptionSubscribe, "")
		Expect(err).NotTo(HaveOccurred())
		// nolint
		defer sub.Close()

		var senders eventtest.Senders
		senders.Go(sub, func() {
			// Make sure that sub.RecvMessageBytes is called before pub.PublishEvent
			time.Sleep(time.Second)
			_, _, err := pub.PublishEvent(ctx, topic, data)
			Expect(err).NotTo(HaveOccurred())
		})

		// The message should be [topic, seq, payload]
		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())

		// message should have 3 frames: topic, sequence, payload
		Expect(msg.Frames).To(HaveLen(3))

		// check topic
		Expect(string(msg.Frames[0])).To(Equal(topic))

		// check sequence
		seq := binary.BigEndian.Uint64(msg.Frames[1])
		Expect(seq).To(Equal(uint64(0)))

		// check payload
		var payload string
		err = msgpack.Unmarshal(msg.Frames[2], &payload)
		Expect(err).NotTo(HaveOccurred())
		Expect(payload).To(Equal(data))
		senders.Wait()
	})

	It("should publish with passive tcp ([::]) and receive correct message", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		freePort, err := FreeTCPPort()
		Expect(err).NotTo(HaveOccurred())
		endpoint := fmt.Sprintf("tcp://[::]:%d", freePort)

		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())

		time.Sleep(100 * time.Millisecond)

		sub := NewSub(ctx)
		err = sub.Dial(endpoint)
		Expect(err).NotTo(HaveOccurred())
		err = sub.SetOption(zmq4.OptionSubscribe, "")
		Expect(err).NotTo(HaveOccurred())
		// nolint
		defer sub.Close()

		var senders eventtest.Senders
		senders.Go(sub, func() {
			// Make sure that sub.RecvMessageBytes is called before pub.PublishEvent
			time.Sleep(time.Second)
			_, _, err := pub.PublishEvent(ctx, topic, data)
			Expect(err).NotTo(HaveOccurred())
		})

		// The message should be [topic, seq, payload]
		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())

		// message should have 3 frames: topic, sequence, payload
		Expect(msg.Frames).To(HaveLen(3))

		// check topic
		Expect(string(msg.Frames[0])).To(Equal(topic))

		// check sequence
		seq := binary.BigEndian.Uint64(msg.Frames[1])
		Expect(seq).To(Equal(uint64(0)))

		// check payload
		var payload string
		err = msgpack.Unmarshal(msg.Frames[2], &payload)
		Expect(err).NotTo(HaveOccurred())
		Expect(payload).To(Equal(data))
		senders.Wait()
	})

	It("should publish with inproc:// and receive correct message", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		endpoint := "inproc://foo"

		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())

		time.Sleep(100 * time.Millisecond)

		sub := NewSub(ctx)
		err = sub.Dial(endpoint)
		Expect(err).NotTo(HaveOccurred())
		err = sub.SetOption(zmq4.OptionSubscribe, "")
		Expect(err).NotTo(HaveOccurred())
		// nolint
		defer sub.Close()

		var senders eventtest.Senders
		senders.Go(sub, func() {
			// Make sure that sub.RecvMessageBytes is called before pub.PublishEvent
			time.Sleep(time.Second)
			_, _, err := pub.PublishEvent(ctx, topic, data)
			Expect(err).NotTo(HaveOccurred())
		})

		// The message should be [topic, seq, payload]
		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())

		// message should have 3 frames: topic, sequence, payload
		Expect(msg.Frames).To(HaveLen(3))

		// check topic
		Expect(string(msg.Frames[0])).To(Equal(topic))

		// check sequence
		seq := binary.BigEndian.Uint64(msg.Frames[1])
		Expect(seq).To(Equal(uint64(0)))

		// check payload
		var payload string
		err = msgpack.Unmarshal(msg.Frames[2], &payload)
		Expect(err).NotTo(HaveOccurred())
		Expect(payload).To(Equal(data))
		senders.Wait()
	})

	It("should publish with ipc:// and receive correct message", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		tmpDir := GinkgoT().TempDir()
		endpoint := "ipc://" + tmpDir + "/foo"

		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())

		time.Sleep(100 * time.Millisecond)

		sub := NewSub(ctx)
		err = sub.Dial(endpoint)
		Expect(err).NotTo(HaveOccurred())
		err = sub.SetOption(zmq4.OptionSubscribe, "")
		Expect(err).NotTo(HaveOccurred())
		// nolint
		defer sub.Close()

		var senders eventtest.Senders
		senders.Go(sub, func() {
			// Make sure that sub.RecvMessageBytes is called before pub.PublishEvent
			time.Sleep(time.Second)
			_, _, err := pub.PublishEvent(ctx, topic, data)
			Expect(err).NotTo(HaveOccurred())
		})

		// The message should be [topic, seq, payload]
		msg, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())

		// message should have 3 frames: topic, sequence, payload
		Expect(msg.Frames).To(HaveLen(3))

		// check topic
		Expect(string(msg.Frames[0])).To(Equal(topic))

		// check sequence
		seq := binary.BigEndian.Uint64(msg.Frames[1])
		Expect(seq).To(Equal(uint64(0)))

		// check payload
		var payload string
		err = msgpack.Unmarshal(msg.Frames[2], &payload)
		Expect(err).NotTo(HaveOccurred())
		Expect(payload).To(Equal(data))
		senders.Wait()
	})

	It("should serve a new subscriber after a connection closes before the handshake", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		freePort, err := FreeTCPPort()
		Expect(err).NotTo(HaveOccurred())
		endpoint := fmt.Sprintf("tcp://*:%d", freePort)

		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())
		// nolint
		defer pub.Close()

		// like a TCP probe, connect and close without a ZMTP greeting
		probe, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", freePort))
		Expect(err).NotTo(HaveOccurred())
		Expect(probe.Close()).To(Succeed())

		sub := NewSub(ctx)
		// nolint
		defer sub.Close()

		connected := make(chan error, 1)
		go func() { connected <- sub.Dial(endpoint) }()
		Eventually(connected, 5*time.Second).Should(Receive(BeNil()))
		Expect(sub.SetOption(zmq4.OptionSubscribe, topic)).To(Succeed())

		received := make(chan zmq4.Msg, 1)
		go func() {
			if msg, err := sub.Recv(); err == nil {
				received <- msg
			}
		}()
		// an event published before the subscription arrives is dropped
		Eventually(func(g Gomega) {
			_, _, err := pub.PublishEvent(ctx, topic, data)
			g.Expect(err).NotTo(HaveOccurred())
			g.Expect(received).To(Receive())
		}, 5*time.Second, 50*time.Millisecond).Should(Succeed())
	})

	It("should connect to zmq listener after delay", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		freePort, err := FreeTCPPort()
		Expect(err).NotTo(HaveOccurred())
		endpoint := fmt.Sprintf("tcp://127.0.0.1:%d", freePort)

		// create publisher - it will try to connect to the listener, but the listener is not started yet
		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())
		// nolint
		defer pub.Close()

		sub := NewSub(ctx)
		// nolint
		defer sub.Close()

		var receivedEvents atomic.Int32

		// start listener after delay of 3 seconds
		go func() {
			defer GinkgoRecover()
			time.Sleep(3 * time.Second)

			StartSub(sub, endpoint, "")

			for {
				// The message should be [topic, seq, payload]
				msg, err := sub.Recv()
				if err != nil && err.Error() == "context canceled" {
					return
				}
				Expect(err).ToNot(HaveOccurred())
				// message should have 3 frames: topic, sequence, payload
				Expect(msg.Frames).To(HaveLen(3))

				receivedEvents.Add(1)
			}
		}()

		// send events
		var index uint64 = 0
		for ; index < 6; index++ {
			time.Sleep(time.Second)

			// Create message payload
			var payload bytes.Buffer
			enc := msgpack.NewEncoder(&payload)
			enc.UseArrayEncodedStructs(true)
			err := enc.Encode(index)
			Expect(err).ToNot(HaveOccurred())

			// sequence number for ordering
			seqBytes := make([]byte, 8)
			binary.BigEndian.PutUint64(seqBytes, index)

			// send topic, sequence, payload
			msg := zmq4.NewMsgFrom([]byte(topic), seqBytes, payload.Bytes())

			err = pub.socket.Send(msg)
			Expect(err).ToNot(HaveOccurred())
		}

		time.Sleep(time.Second)

		// number of received events should be between 2 and 4, depending on timing
		Expect(receivedEvents.Load()).To(BeNumerically(">=", 2))
		Expect(receivedEvents.Load()).To(BeNumerically("<=", 4))

	})

	It("should advance sequence numbers via PrepareEvent even when SendEvent is skipped", func() {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()

		sub, endpoint := CreateSub(ctx, topic)
		// nolint
		defer sub.Close()

		pub, err := NewPublisher(ctx, endpoint)
		Expect(err).NotTo(HaveOccurred())
		// nolint
		defer pub.Close()

		var senders eventtest.Senders
		senders.Go(sub, func() {
			time.Sleep(time.Second)

			// Prepare seq 0 and send it.
			seq0, payload0, err := pub.PrepareEvent("msg-0")
			Expect(err).NotTo(HaveOccurred())
			Expect(seq0).To(Equal(uint64(0)))
			Expect(pub.SendEvent(ctx, topic, seq0, payload0)).To(Succeed())

			// Prepare seq 1 and drop it (skip SendEvent).
			seq1, _, err := pub.PrepareEvent("msg-1")
			Expect(err).NotTo(HaveOccurred())
			Expect(seq1).To(Equal(uint64(1)))

			// Prepare seq 2 and send it.
			seq2, payload2, err := pub.PrepareEvent("msg-2")
			Expect(err).NotTo(HaveOccurred())
			Expect(seq2).To(Equal(uint64(2)))
			Expect(pub.SendEvent(ctx, topic, seq2, payload2)).To(Succeed())
		})

		msg0, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		Expect(binary.BigEndian.Uint64(msg0.Frames[1])).To(Equal(uint64(0)))

		msg2, err := sub.Recv()
		Expect(err).NotTo(HaveOccurred())
		Expect(binary.BigEndian.Uint64(msg2.Frames[1])).To(Equal(uint64(2)))
		senders.Wait()
	})
})

const zmqPkg = "github.com/go-zeromq/zmq4."

var _ = Describe("Publisher lifecycle and Close", SpecPriority(1), func() {
	mustPub := func(ctx context.Context, ep string) *Publisher {
		pub, err := NewPublisher(ctx, ep)
		Expect(err).NotTo(HaveOccurred())
		return pub
	}
	waitZMQ := func(want [4]int) { Eventually(countZMQ, 2*time.Second, 10*time.Millisecond).Should(Equal(want)) }

	DescribeTable("handles Listen failure, FD reclamation, live-sub Close, and repeated Close", SpecPriority(2),
		func(useIPC bool) {
			Expect((*Publisher)(nil).Close()).To(Succeed())
			Expect((&Publisher{}).Close()).To(Succeed())
			f, base := newBindFixture(useIPC), countZMQ()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			blocker, err := net.Listen(f.netw, f.listenAddr)
			Expect(err).NotTo(HaveOccurred())
			trFail := newPubTracker()
			failPub, err := NewPublisher(context.WithValue(ctx, pubTrackerKey{}, trFail), f.bindEP)
			Expect(err).To(And(MatchError(syscall.EADDRINUSE), MatchError(ContainSubstring(f.bindEP)), Not(MatchError(ContainSubstring("llmd-pub-")))))
			Expect(failPub).To(BeNil())
			Expect(ctx.Err()).To(Succeed())
			Expect(trFail.socketContext().Err()).To(MatchError(context.Canceled))
			if useIPC {
				Expect(os.Stat(f.addr)).Error().NotTo(HaveOccurred())
			}
			Expect(blocker.Close()).To(Succeed())
			waitZMQ(base)

			// Probes/partial greetings reclaim FDs without GC; incompatible Pub peers reclaim on GC.
			tr := newPubTracker()
			pub := mustPub(context.WithValue(ctx, pubTrackerKey{}, tr), f.bindEP)
			DeferCleanup(func() { _ = pub.Close() })
			baseFD := openFDCount()
			waitClean := func(gc bool) {
				Eventually(func(g Gomega) {
					if gc {
						runtime.GC()
						runtime.Gosched()
					}
					g.Expect(tr.connCount()).To(Equal(0))
					g.Expect(openFDCount()).To(Equal(baseFD))
				}, 3*time.Second, 20*time.Millisecond).Should(Succeed())
			}
			partial := []byte{0xff, 0, 0, 0, 0, 0, 0, 0, 1, 0x7f}
			for i := range 84 {
				c, dErr := net.Dial(f.netw, f.addr)
				Expect(dErr).NotTo(HaveOccurred())
				if i >= 16 && i < 80 {
					Expect(c.Write(partial)).Error().NotTo(HaveOccurred())
				} else if i >= 80 {
					Expect(zmq4.Open(c, zmqnull.Security(), zmq4.Pub, zmq4.SocketIdentity("incompat"), false, nil)).Error().To(HaveOccurred())
				}
				_ = c.Close()
				if i == 79 {
					waitClean(false)
				}
			}
			waitClean(true)

			sub := NewSub(ctx)
			DeferCleanup(func() { _ = sub.Close() })
			Expect(sub.Dial(f.dialEP)).To(Succeed())
			Expect(sub.SetOption(zmq4.OptionSubscribe, topic)).To(Succeed())
			waitDelivered(ctx, pub, sub.Recv)
			Expect(pub.Close()).To(Succeed())
			f.assertReleased()
			waitZMQ([4]int{base[0], base[1] + 1, base[2], base[3]})
			_ = sub.Close()
			waitZMQ(base)
			if useIPC {
				pub2 := mustPub(ctx, f.bindEP)
				Expect(pub.Close()).To(Succeed())
				Expect(os.Stat(f.addr)).Error().NotTo(HaveOccurred())
				Expect(pub2.Close()).To(Succeed())
				f.assertReleased()
				waitZMQ(base)
			}
		},
		Entry("TCP", false), Entry("IPC", true),
	)

	It("handles non-Linux ipc://@ unlink, symlink .., replacement safety, and EACCES", func() {
		if runtime.GOOS == "linux" {
			Skip("ipc://@ uses Linux abstract sockets on Linux")
		}
		dir, err := os.MkdirTemp("/tmp", "kv-")
		Expect(err).NotTo(HaveOccurred())
		DeferCleanup(os.RemoveAll, dir)
		origDir, err := os.Getwd()
		Expect(err).NotTo(HaveOccurred())
		Expect(os.Chdir(dir)).To(Succeed())
		DeferCleanup(func() { Expect(os.Chdir(origDir)).To(Succeed()) })
		isSock := func(p string) bool { i, e := os.Lstat(p); return e == nil && i.Mode()&os.ModeSocket != 0 }
		base, ctx := countZMQ(), context.Background()

		// Chain: @rel unlink -> repeat Close -> moved successor inode -> moved regular file.
		p1 := mustPub(ctx, "ipc://@rel")
		Expect(p1.Close()).To(Succeed())
		Expect(os.Lstat("@rel")).Error().To(MatchError(os.ErrNotExist))
		p2 := mustPub(ctx, "ipc://@rel")
		Expect(p1.Close()).To(Succeed())
		Expect(isSock("@rel")).To(BeTrue())
		Expect(os.Rename("@rel", "@rel.m1")).To(Succeed())
		p3 := mustPub(ctx, "ipc://@rel")
		Expect(p2.Close()).To(Succeed())
		Expect(isSock("@rel")).To(BeTrue())
		Expect(os.Rename("@rel", "@rel.m2")).To(Succeed())
		Expect(os.WriteFile("@rel", []byte("reg"), 0o600)).To(Succeed())
		Expect(p3.Close()).To(Succeed())
		Expect(os.ReadFile("@rel")).To(Equal([]byte("reg")))

		// Symlink parent @link/../keep must not collapse ".." lexically onto ./keep.
		Expect(os.MkdirAll(filepath.Join("actual", "child"), 0o700)).To(Succeed())
		Expect(os.Symlink(filepath.Join("actual", "child"), "@link")).To(Succeed())
		Expect(os.WriteFile("keep", []byte("keep-file"), 0o600)).To(Succeed())
		pSym := mustPub(ctx, "ipc://@link/../keep")
		Expect(isSock(filepath.Join("actual", "keep"))).To(BeTrue())
		Expect(pSym.Close()).To(Succeed())
		Expect(os.Lstat(filepath.Join("actual", "keep"))).Error().To(MatchError(os.ErrNotExist))
		Expect(os.ReadFile("keep")).To(Equal([]byte("keep-file")))

		if os.Geteuid() != 0 {
			parentDir := filepath.Join(dir, "@parent")
			Expect(os.Mkdir(parentDir, 0o700)).To(Succeed())
			DeferCleanup(func() { _ = os.Chmod(parentDir, 0o700) })
			for _, mode := range []os.FileMode{0o000, 0o600, 0o500} {
				name := fmt.Sprintf("pub-%o", mode)
				pPerm := mustPub(ctx, "ipc://@parent/"+name)
				Expect(os.Chmod(parentDir, mode)).To(Succeed())
				Expect(pPerm.Close()).To(And(MatchError(syscall.EACCES), MatchError(os.ErrPermission)))
				Expect(os.Chmod(parentDir, 0o700)).To(Succeed())
				Expect(isSock(filepath.Join(parentDir, name))).To(BeTrue())
			}
		}
		waitZMQ(base)
	})

	It("filters net.ErrClosed and preserves independent sentinels across single and concurrent Close", func() {
		sLn, sConn, sSingle, sSock := errors.New("ln"), errors.New("conn"), errors.New("single"), errors.New("sock")
		for _, e := range []error{nil, net.ErrClosed, fmt.Errorf("w: %w", net.ErrClosed), errors.Join(net.ErrClosed, fmt.Errorf("w: %w", net.ErrClosed))} {
			Expect(stripNetErrClosed(e)).To(Succeed())
		}
		checkErr := func(got error, wants ...error) {
			for _, w := range wants {
				Expect(got).To(MatchError(w))
			}
			Expect(got).NotTo(MatchError(net.ErrClosed))
		}
		checkErr(stripNetErrClosed(fmt.Errorf("w: %w", errors.Join(net.ErrClosed, sConn))), sConn)
		pipeConn := func(err error) *faultCloser {
			s, c := net.Pipe()
			DeferCleanup(func() { _ = c.Close() })
			return &faultCloser{Conn: s, err: err}
		}
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		Expect(err).NotTo(HaveOccurred())
		fl, fc1, fc2, fs := &faultCloser{Listener: ln, err: errors.Join(net.ErrClosed, sLn)}, pipeConn(errors.Join(net.ErrClosed, sConn)), pipeConn(sSingle), &faultCloser{err: errors.Join(net.ErrClosed, sSock)}
		tr := newPubTracker()
		tl, tc1 := &trackedListener{Listener: fl, tracker: tr}, &trackedConn{Conn: fc1, tracker: tr}
		tr.setListener(tl)
		Expect(tr.addConn(tc1)).To(BeTrue())
		Expect(tr.addConn(&trackedConn{Conn: fc2, tracker: tr})).To(BeTrue())
		pub, ch := &Publisher{socket: fs, tracker: tr}, make(chan error, 4)
		var wg sync.WaitGroup
		for range 4 {
			wg.Go(func() {
				if e := pub.Close(); e != nil {
					ch <- e
				}
			})
		}
		wg.Wait()
		Expect(ch).To(HaveLen(1))
		checkErr(<-ch, sLn, sConn, sSingle, sSock)
		Expect(tl.Close()).To(MatchError(sLn))
		Expect(tc1.Close()).To(MatchError(sConn))
		Expect([4]int32{fl.n.Load(), fc1.n.Load(), fc2.n.Load(), fs.n.Load()}).To(Equal([4]int32{1, 1, 1, 1}))
		Expect(tr.connCount()).To(Equal(0))

		closePair := func(cErr, sErr error) error {
			t2, fc, fs2 := newPubTracker(), pipeConn(cErr), &faultCloser{err: sErr}
			Expect(t2.addConn(&trackedConn{Conn: fc, tracker: t2})).To(BeTrue())
			out := (&Publisher{socket: fs2, tracker: t2}).Close()
			Expect([2]int32{fc.n.Load(), fs2.n.Load()}).To(Equal([2]int32{1, 1}))
			return out
		}
		checkErr(closePair(sSingle, errors.Join(net.ErrClosed, sSock)), sSingle, sSock)
		dedup := closePair(errors.Join(net.ErrClosed, sConn), errors.Join(net.ErrClosed, sConn))
		checkErr(dedup, sConn)
		Expect(strings.Count(dedup.Error(), sConn.Error())).To(Equal(1))
	})

	It("closes dial publishers across connected, retrying/interleaved, silent, and late-handshake states", func() {
		base := countZMQ()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		sub, ep := CreateSub(ctx, topic)
		DeferCleanup(func() { _ = sub.Close() })
		subBase := [4]int{base[0] + 1, base[1] + 1, base[2], base[3]}
		waitZMQ(subBase)
		pub := mustPub(ctx, ep)
		Eventually(pub.dialDone, 2*time.Second).Should(BeClosed())
		waitDelivered(ctx, pub, sub.Recv)
		Expect(pub.Close()).To(Succeed())
		Expect(pub.Close()).To(Succeed())
		waitZMQ(subBase)
		_ = sub.Close()
		waitZMQ(base)

		port, err := FreeTCPPort()
		Expect(err).NotTo(HaveOccurred())
		unreachable := fmt.Sprintf("tcp://127.0.0.1:%d", port)
		dones, closeErrs := make([]chan struct{}, 6), make([]error, 6)
		var wg sync.WaitGroup
		for i := range 6 {
			iCtx, iCancel := context.WithCancel(context.Background())
			iPub := mustPub(iCtx, unreachable)
			dones[i] = iPub.dialDone
			switch i % 3 {
			case 0:
				iCancel()
				closeErrs[i] = iPub.Close()
			case 1:
				Eventually(func() int { return countZMQ()[3] }, time.Second, 10*time.Millisecond).Should(BeNumerically(">", base[3]))
				start := time.Now()
				closeErrs[i] = iPub.Close()
				Expect(time.Since(start)).To(BeNumerically("<", 300*time.Millisecond))
				iCancel()
			default:
				wg.Go(iCancel)
				wg.Go(func() { closeErrs[i] = iPub.Close() })
			}
		}
		wg.Wait()
		for i := range 6 {
			Expect(closeErrs[i]).To(Succeed())
			Eventually(dones[i], 4*time.Second).Should(BeClosed())
		}
		waitZMQ(base)
		for _, late := range []bool{false, true} {
			ln, lErr := net.ListenTCP("tcp", &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1)})
			Expect(lErr).NotTo(HaveOccurred())
			Expect(ln.SetDeadline(time.Now().Add(2 * time.Second))).To(Succeed())
			lPub := mustPub(ctx, "tcp://"+ln.Addr().String())
			srv, aErr := ln.Accept()
			Expect(aErr).NotTo(HaveOccurred())
			Eventually(func() int { return countStacks(zmqPkg + "(*Conn).greet(") }, 2*time.Second).Should(BeNumerically(">", 0))
			start := time.Now()
			Expect(lPub.Close()).To(Succeed())
			Expect(time.Since(start)).To(BeNumerically("<", 500*time.Millisecond))
			if late {
				zc, oErr := zmq4.Open(srv, zmqnull.Security(), zmq4.Sub, zmq4.SocketIdentity("late"), true, nil)
				Expect(oErr).NotTo(HaveOccurred())
				DeferCleanup(func() { _ = zc.Close() })
			} else {
				Expect(srv.Close()).To(Succeed())
			}
			Eventually(lPub.dialDone, 2*time.Second).Should(BeClosed())
			waitZMQ(base)
			_ = srv.Close()
			_ = ln.Close()
		}
	})

	DescribeTable("closes promptly when a stalled peer blocks pubMWriter and a second peer joins",
		func(useIPC bool) {
			f, base := newBindFixture(useIPC), countZMQ()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			pub := mustPub(ctx, f.bindEP)
			DeferCleanup(func() { _ = pub.Close() })
			rawConn, err := net.Dial(f.netw, f.addr)
			Expect(err).NotTo(HaveOccurred())
			DeferCleanup(func() { _ = rawConn.Close() })
			if tc, ok := rawConn.(*net.TCPConn); ok {
				Expect(tc.SetReadBuffer(4096)).To(Succeed())
			}
			rawSub, err := zmq4.Open(rawConn, zmqnull.Security(), zmq4.Sub, zmq4.SocketIdentity("stalled"), false, nil)
			Expect(err).NotTo(HaveOccurred())
			Expect(rawSub.SendMsg(zmq4.NewMsg([]byte{1}))).To(Succeed())
			waitDelivered(ctx, pub, rawSub.RecvMsg)
			payload, stalled, seq := make([]byte, 16*1024*1024), 0, uint64(0)
			Eventually(func(g Gomega) {
				if countStacks("[IO wait", "internal/poll.(*FD).Write(", zmqPkg+"(*pubMWriter).sendMsg(", zmqPkg+"(*Conn).SendMsg(") > 0 {
					stalled++
				} else if stalled = 0; countStacks("internal/poll.(*FD).Write(", zmqPkg+"(*pubMWriter).sendMsg(") == 0 {
					seq++
					g.Expect(pub.SendEvent(ctx, topic, seq, payload)).To(Succeed())
				}
				g.Expect(stalled).To(BeNumerically(">=", 10))
			}, 10*time.Second, 15*time.Millisecond).Should(Succeed())
			sub2 := NewSub(ctx)
			DeferCleanup(func() { _ = sub2.Close() })
			Expect(sub2.Dial(f.dialEP)).To(Succeed())
			inAdd := func() bool { return countStacks(zmqPkg+"(*socket).addConn(", zmqPkg+"(*pubMWriter).addConn(") > 0 }
			Eventually(inAdd, 2*time.Second, 10*time.Millisecond).Should(BeTrue())
			Consistently(inAdd, 150*time.Millisecond, 25*time.Millisecond).Should(BeTrue())
			closeErr := make(chan error, 1)
			go func() { closeErr <- pub.Close() }()
			Eventually(closeErr, 2*time.Second).Should(Receive(Succeed()))
			f.assertReleased()
			_ = rawConn.Close()
			_ = sub2.Close()
			waitZMQ(base)
			Expect(countStacks("[chan send", zmqPkg+"(*qreader).listen(")).To(Equal(0))
		},
		Entry("TCP", false), Entry("IPC", true),
	)
})

type faultCloser struct {
	net.Conn
	net.Listener
	zmq4.Socket
	err error
	n   atomic.Int32
}

func (f *faultCloser) Addr() net.Addr { return nil }
func (f *faultCloser) Close() error {
	f.n.Add(1)
	if f.Conn != nil {
		_ = f.Conn.Close()
	}
	if f.Listener != nil {
		_ = f.Listener.Close()
	}
	return f.err
}
func goroutineBlocks() []string {
	for buf := make([]byte, 64*1024); ; buf = make([]byte, len(buf)*2) {
		if n := runtime.Stack(buf, true); n < len(buf) {
			return strings.Split(string(buf[:n]), "\n\n")
		}
	}
}
func countStacks(markers ...string) int {
	n := 0
	for _, b := range goroutineBlocks() {
		if !slices.ContainsFunc(markers, func(m string) bool { return !strings.Contains(b, m) }) {
			n++
		}
	}
	return n
}
func countZMQ() [4]int {
	var c [4]int
	for _, b := range goroutineBlocks() {
		for i, m := range [4]string{"(*socket).accept(", "(*socket).connReaper(", "(*pubQReader).listen(", "(*socket).Dial("} {
			if strings.Contains(b, zmqPkg+m) {
				c[i]++
			}
		}
	}
	return c
}

type bindFixture struct{ bindEP, dialEP, netw, addr, listenAddr string }

func (f bindFixture) assertReleased() {
	if f.netw == "unix" {
		Expect(os.Stat(f.addr)).Error().To(MatchError(os.ErrNotExist))
		return
	}
	ln, err := net.Listen("tcp", f.listenAddr)
	Expect(err).NotTo(HaveOccurred())
	Expect(ln.Close()).To(Succeed())
}
func newBindFixture(useIPC bool) bindFixture {
	if useIPC {
		dir, err := os.MkdirTemp("/tmp", "kv-")
		Expect(err).NotTo(HaveOccurred())
		DeferCleanup(os.RemoveAll, dir)
		sock := filepath.Join(dir, "s")
		return bindFixture{"ipc://" + sock, "ipc://" + sock, "unix", sock, sock}
	}
	port, err := FreeTCPPort()
	Expect(err).NotTo(HaveOccurred())
	return bindFixture{fmt.Sprintf("tcp://*:%d", port), fmt.Sprintf("tcp://127.0.0.1:%d", port), "tcp", fmt.Sprintf("127.0.0.1:%d", port), fmt.Sprintf("0.0.0.0:%d", port)}
}
func openFDCount() int {
	for _, d := range []string{"/proc/self/fd", "/dev/fd"} {
		if es, err := os.ReadDir(d); err == nil {
			return len(es)
		}
	}
	Fail("cannot inspect open FDs")
	return -1
}
func waitDelivered(ctx context.Context, pub *Publisher, recv func() (zmq4.Msg, error)) {
	got := make(chan zmq4.Msg, 1)
	go func() {
		if m, e := recv(); e == nil {
			got <- m
		}
	}()
	Eventually(func(g Gomega) {
		_, _, e := pub.PublishEvent(ctx, topic, data)
		g.Expect(e).NotTo(HaveOccurred())
		g.Expect(got).To(Receive())
	}, 5*time.Second, 50*time.Millisecond).Should(Succeed())
}
