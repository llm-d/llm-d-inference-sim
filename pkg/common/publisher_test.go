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
	"fmt"
	"net"
	"sync/atomic"

	"time"

	zmq4 "github.com/go-zeromq/zmq4"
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
