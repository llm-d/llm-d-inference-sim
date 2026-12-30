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
	"encoding/binary"
	"errors"
	"net"
	"strings"
	"sync"
	"time"

	zmq4 "github.com/go-zeromq/zmq4"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("kvEventsReplayer", func() {
	const (
		// Port 0 lets the OS assign a free port; listen() reports back which one.
		replayEndpoint = "tcp://127.0.0.1:0"
		replayTopic    = "kv.test-topic"
	)

	Describe("replayQueue", func() {
		It("stores entries and returns them in insertion order", func() {
			q := newReplayQueue(5)
			for i := uint64(1); i <= 3; i++ {
				q.push(replayEntry{seq: i, payload: []byte{byte(i)}})
			}
			Expect(q.len()).To(Equal(3))
			Expect(q.since(1)).To(HaveLen(3))
			Expect(q.since(2)).To(HaveLen(2))
			Expect(q.since(3)).To(HaveLen(1))
			Expect(q.since(4)).To(BeEmpty())
		})

		It("overwrites the oldest entry when full", func() {
			q := newReplayQueue(3)
			for i := uint64(1); i <= 5; i++ {
				q.push(replayEntry{seq: i, payload: []byte{byte(i)}})
			}
			Expect(q.len()).To(Equal(3))
			// seq 1 and 2 have been dropped; only 3, 4, 5 remain
			Expect(q.since(1)).To(HaveLen(3))
			seqs := make([]uint64, 0, 3)
			for _, e := range q.since(1) {
				seqs = append(seqs, e.seq)
			}
			Expect(seqs).To(Equal([]uint64{3, 4, 5}))
		})

		It("returns correct payloads for since", func() {
			q := newReplayQueue(10)
			for i := uint64(1); i <= 5; i++ {
				q.push(replayEntry{seq: i, payload: []byte{byte(i * 10)}})
			}
			entries := q.since(3)
			Expect(entries).To(HaveLen(3))
			Expect(entries[0].seq).To(Equal(uint64(3)))
			Expect(entries[1].seq).To(Equal(uint64(4)))
			Expect(entries[2].seq).To(Equal(uint64(5)))
		})
	})

	Describe("kvEventsReplayer.store", func() {
		It("feeds batches into the queue", func() {
			r := newKVEventsReplayer(replayEndpoint, replayTopic, 10, GinkgoLogr)

			r.store(1, []byte("batch-1"))
			r.store(2, []byte("batch-2"))
			r.store(3, []byte("batch-3"))

			Expect(r.queue.len()).To(Equal(3))
			entries := r.queue.since(2)
			Expect(entries).To(HaveLen(2))
			Expect(entries[0].seq).To(Equal(uint64(2)))
			Expect(entries[0].payload).To(Equal([]byte("batch-2")))
		})
	})

	Describe("kvEventsReplayer.run", func() {
		// startReplayer binds r and serves it in the background, returning the
		// resolved endpoint (with the OS-assigned port, if any) and a channel
		// closed once serve returns.
		startReplayer := func(ctx context.Context, r *kvEventsReplayer) (string, chan struct{}) {
			addr, err := r.listen(ctx)
			Expect(err).NotTo(HaveOccurred())

			done := make(chan struct{})
			go func() {
				defer close(done)
				_ = r.serve(ctx)
			}()
			return "tcp://" + addr.String(), done
		}

		It("receives replay request and sends matched batches back to the requester", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			r := newKVEventsReplayer(replayEndpoint, replayTopic, 10, GinkgoLogr)

			// Pre-populate the queue with 4 batches
			for i := uint64(1); i <= 4; i++ {
				r.store(i, []byte{byte(i)})
			}

			endpoint, runDone := startReplayer(ctx, r)

			// Send a replay request from seq 3; expect 2 batches + sentinel back
			replies := SendReplayRequestAndRecv(ctx, endpoint, 3)

			// Last reply is the sentinel; the rest are the matched batches
			Expect(replies).To(HaveLen(3)) // seq 3, seq 4, sentinel
			Expect(string(replies[0].Frames[0])).To(Equal(replayTopic))
			Expect(binary.BigEndian.Uint64(replies[0].Frames[1])).To(Equal(uint64(3)))
			Expect(string(replies[1].Frames[0])).To(Equal(replayTopic))
			Expect(binary.BigEndian.Uint64(replies[1].Frames[1])).To(Equal(uint64(4)))
			// The sentinel carries an empty topic frame, distinguishing it from real batches.
			Expect(replies[2].Frames[0]).To(BeEmpty())
			Expect(binary.BigEndian.Uint64(replies[2].Frames[1])).To(Equal(replaySentinel))

			cancel()
			Eventually(runDone, 3*time.Second).Should(BeClosed())
		})

		It("ignores messages with unexpected frame counts", func() {
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			r := newKVEventsReplayer(replayEndpoint, replayTopic, 10, GinkgoLogr)
			r.store(1, []byte{0x01})

			endpoint, runDone := startReplayer(ctx, r)

			// A DEALER socket is a legal raw peer for ROUTER but does NOT add an empty
			// delimiter frame. Sending one frame from DEALER produces [identity, data] at
			// the ROUTER — 2 frames, not the expected 3 — so it must be ignored.
			dealer := zmq4.NewDealer(ctx)
			defer dealer.Close() //nolint:errcheck
			Expect(dealer.Dial(endpoint)).To(Succeed())
			err := dealer.Send(zmq4.NewMsg([]byte("bad-request")))
			Expect(err).NotTo(HaveOccurred())

			time.Sleep(200 * time.Millisecond)
			// Queue should be unchanged
			Expect(r.queue.len()).To(Equal(1))

			cancel()
			Eventually(runDone, 3*time.Second).Should(BeClosed())
		})
	})

	Describe("cancelable replay listen", func() {
		It("validates passthrough, invalid TCP ports, and localhost ports", func() {
			noDNS := &net.Resolver{PreferGo: true, Dial: func(context.Context, string, string) (net.Conn, error) {
				return nil, errors.New("unexpected DNS")
			}}
			for _, ep := range []string{
				"ipc:///tmp/sim-replay.sock", "inproc://sim-replay",
				"tcp://*:5558", "tcp://:5558", "tcp://*:0", "tcp://*:", "tcp://*:*",
				"tcp://127.0.0.1:0", "tcp://127.0.0.1:65535", "tcp://[::1]:5558",
			} {
				Expect(resolveListenEndpoint(context.Background(), ep, noDNS)).To(Equal(ep), ep)
			}
			for _, ep := range []string{
				"tcp://sim-replay.example.test.:-1", "tcp://sim-replay.example.test.:65536",
				"tcp://sim-replay.example.test.:+65536", "tcp://sim-replay.example.test.:00065536",
				"tcp://sim-replay.example.test.:4294972854",
				"tcp://sim-replay.example.test.:4294967300294967300294972854",
				"tcp://localhost:4294972854", "tcp://*:4294972854", "tcp://:-1",
				"tcp://127.0.0.1:4294972854", "tcp://[::1]:65536",
			} {
				r := &kvEventsReplayer{endpoint: ep, logger: GinkgoLogr, resolver: noDNS}
				addr, err := r.listen(context.Background())
				Expect(err).To(MatchError(ContainSubstring("invalid TCP port")), ep)
				Expect(addr).To(BeNil(), ep)
				Expect(r.socket).To(BeNil(), ep)
			}
			for _, port := range []string{"0", "65535", "", "*", "http"} {
				got, err := resolveListenEndpoint(context.Background(), "tcp://localhost:"+port, nil)
				Expect(err).NotTo(HaveOccurred(), port)
				Expect(got).To(HavePrefix("tcp://"), port)
				host, gotPort, err := net.SplitHostPort(strings.TrimPrefix(got, "tcp://"))
				Expect(err).NotTo(HaveOccurred(), port)
				Expect(net.ParseIP(host)).NotTo(BeNil(), port)
				Expect(gotPort).To(Equal(port))
			}
			r := newKVEventsReplayer("tcp://localhost:0", replayTopic, 10, GinkgoLogr)
			Expect(r.listen(context.Background())).NotTo(BeNil())
			Expect(r.socket.Close()).To(Succeed())
		})

		It("cancels pre-canceled and held hostname lookups without binding", func() {
			entered := make(chan struct{})
			onEnter := sync.OnceFunc(func() { close(entered) })
			r := &kvEventsReplayer{endpoint: "tcp://sim-replay.example.test.:5558", logger: GinkgoLogr}
			r.resolver = &net.Resolver{PreferGo: true, Dial: func(dctx context.Context, _, _ string) (net.Conn, error) {
				onEnter()
				<-dctx.Done()
				return nil, dctx.Err()
			}}
			ctx, cancel := context.WithCancel(context.Background())
			cancel()
			_, err := r.listen(ctx)
			Expect(err).To(MatchError(context.Canceled))
			Expect(entered).NotTo(BeClosed())
			ctx, cancel = context.WithCancel(context.Background())
			defer cancel()
			errCh := make(chan error, 1)
			go func() {
				a, listenErr := r.listen(ctx)
				if a != nil {
					_ = r.socket.Close()
				}
				errCh <- listenErr
			}()
			Eventually(entered, time.Second).Should(BeClosed())
			cancel()
			Eventually(errCh, time.Second).Should(Receive(MatchError(context.Canceled)))
			Expect(r.socket).To(BeNil())
		})
	})
})
