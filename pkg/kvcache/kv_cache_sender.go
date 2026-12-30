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
package kvcache

import (
	"context"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/vmihailenco/msgpack/v5"
	"golang.org/x/sync/errgroup"
)

type EventAction int

const (
	ActionStore EventAction = iota
	ActionRemove
	ActionAllBlocksCleared
)

// Event is one KV-cache event, in the engine-independent form the block cache
// produces. The active engine's EventEncoder turns it into that engine's own
// wire representation.
type Event struct {
	Action EventAction
	Tokens []uint32
	Hashes []uint64
	// ParentHash is the last already-cached block hash, or nil when there is
	// no parent (first block of the sequence). Only meaningful for ActionStore.
	ParentHash *uint64
	LoraName   *string
	LoraID     *int
	// CacheSalt is set only on a store event whose first block is the
	// request's first block. Only meaningful for ActionStore.
	CacheSalt *string
	// MMExtraKeys holds, for each block in Hashes, the multimodal items the
	// block overlaps, or is nil when no block overlaps one. Only meaningful for
	// ActionStore.
	MMExtraKeys [][]MMExtraKey
}

// MMExtraKey is a multimodal item in a block's hash: its identifier, and its
// start relative to the block start, negative when it began in an earlier block.
type MMExtraKey struct {
	Identifier string
	Offset     int
}

// EventEncoder marshals one Event into the wire form of a particular engine.
// Batching, the batch envelope, the topic, and publishing are common to every
// engine and stay in this package.
type EventEncoder interface {
	EncodeEvent(ev Event) ([]byte, error)
}

// MediumGPU is the storage medium both engines report for blocks held in
// device memory, the only tier the simulated cache has.
const MediumGPU = "GPU"

// EventTag is embedded by the map-encoded event types of both engines. It
// carries the event's type name under the "type" key, which vLLM's map format
// and sglang's both read to tell the events apart.
type EventTag struct {
	Tag string `msgpack:"type"`
}

// msgpackEventBatch is the published batch envelope. Both vLLM and SGLang use
// this same shape, so it is not part of EventEncoder.
type msgpackEventBatch struct {
	//nolint:unused
	_msgpack         struct{} `msgpack:",as_array"`
	TS               float64
	Events           []msgpack.RawMessage
	DataParallelRank *int `msgpack:",omitempty"`
}

// msgpackIdentifiedEventBatch is the envelope of a publisher that serves
// snapshots: vLLM's IdentifiedKVEventBatch, with the publisher's identity last.
type msgpackIdentifiedEventBatch struct {
	//nolint:unused
	_msgpack         struct{} `msgpack:",as_array"`
	TS               float64
	Events           []msgpack.RawMessage
	DataParallelRank *int
	PublisherID      []byte
}

// batchTime is the timestamp of a batch, in seconds.
func batchTime() float64 {
	return float64(time.Now().UnixNano()) / 1e9
}

type KVEventSender struct {
	publisher     *common.Publisher
	topic         string
	eventChan     common.Channel[Event]
	maxBatchSize  int
	flushInterval time.Duration
	publishDelay  time.Duration
	dropRate      float64
	rng           *common.Random
	batch         []msgpack.RawMessage
	encoder       EventEncoder
	logger        logr.Logger
	dpRank        int
	replayer      *kvEventsReplayer // nil when replay is disabled
	delayed       chan delayedBatch // nil when publishDelay is 0

	snapshotter *kvEventsSnapshotter // nil when snapshots are disabled
	batchEvents []Event              // the events in batch, kept for the snapshotter
	heartbeat   *time.Timer          // nil when snapshots are disabled
}

// delayedBatch is a prepared event batch that is sent once due.
type delayedBatch struct {
	due     time.Time
	seq     uint64
	payload []byte
}

func NewKVEventSender(publisher *common.Publisher, topic string, ch common.Channel[Event], maxBatchSize int,
	flushInterval time.Duration, publishDelay time.Duration, dropRate float64, rng *common.Random,
	encoder EventEncoder, dpRank int, logger logr.Logger, replayer *kvEventsReplayer) *KVEventSender {
	return &KVEventSender{
		publisher:     publisher,
		topic:         topic,
		eventChan:     ch,
		maxBatchSize:  maxBatchSize,
		flushInterval: flushInterval,
		publishDelay:  publishDelay,
		dropRate:      dropRate,
		rng:           rng,
		batch:         make([]msgpack.RawMessage, 0, maxBatchSize),
		encoder:       encoder,
		logger:        logger,
		dpRank:        dpRank,
		replayer:      replayer,
	}
}

func (s *KVEventSender) Run(ctx context.Context) error {
	if s.publishDelay <= 0 {
		return s.batchAndPublish(ctx)
	}
	// Delayed batches are sent from a second goroutine, so the delays of
	// consecutive batches overlap. The queue holds as many full batches as the
	// event channel holds events; when it is full, batching waits for room.
	s.delayed = make(chan delayedBatch, max(1, cap(s.eventChan.Channel)/s.maxBatchSize))
	g, ctx := errgroup.WithContext(ctx)
	g.Go(func() error {
		defer close(s.delayed)
		return s.batchAndPublish(ctx)
	})
	g.Go(func() error { return s.sendDelayed(ctx) })
	return g.Wait()
}

func (s *KVEventSender) batchAndPublish(ctx context.Context) error {
	var timer *time.Timer
	var timerCh <-chan time.Time
	if s.flushInterval > 0 {
		timer = time.NewTimer(s.flushInterval)
		defer timer.Stop()
		timerCh = timer.C
	}
	var heartbeatCh <-chan time.Time
	if s.snapshotter != nil {
		s.heartbeat = time.NewTimer(snapshotHeartbeat)
		defer s.heartbeat.Stop()
		heartbeatCh = s.heartbeat.C
	}

	for {
		select {
		case <-ctx.Done():
			// Exiting, discard remaining events if any
			if len(s.batch) > 0 {
				s.logger.V(logging.INFO).Info("Exiting, discard remaining events", "num of events", len(s.batch))
			}
			return ctx.Err()

		case event, ok := <-s.eventChan.Channel:
			if !ok {
				// Channel closed, discard remaining events and exit
				if len(s.batch) > 0 {
					s.logger.V(logging.INFO).Info("Channel closed, discard remaining events", "num of events", len(s.batch))
				}
				return nil
			}

			if s.publisher == nil {
				continue
			}

			encoded, err := s.encoder.EncodeEvent(event)
			if err != nil {
				return err
			}
			s.batch = append(s.batch, encoded)
			if s.snapshotter != nil {
				s.batchEvents = append(s.batchEvents, event)
			}

			// Flush immediately when flushInterval == 0 or when the batch reaches maxBatchSize.
			if s.flushInterval == 0 || len(s.batch) >= s.maxBatchSize {
				if err := s.publishHelper(ctx); err != nil {
					return err
				}

				if timer != nil {
					if !timer.Stop() {
						select {
						case <-timer.C:
						default:
						}
					}
					timer.Reset(s.flushInterval)
				}
			}

		case <-timerCh:
			if s.publisher == nil {
				timer.Reset(s.flushInterval)
				continue
			}
			if err := s.publishHelper(ctx); err != nil {
				return err
			}
			timer.Reset(s.flushInterval)

		case <-heartbeatCh:
			if err := s.publish(ctx, []msgpack.RawMessage{}, nil); err != nil {
				return err
			}
		}
	}
}

func (s *KVEventSender) shouldDrop() bool {
	if s.dropRate <= 0 {
		return false
	}
	if s.dropRate >= 1 {
		return true
	}
	return s.rng != nil && s.rng.RandomFloat(0, 1) < s.dropRate
}

// helper to publish collected batch if not empty
func (s *KVEventSender) publishHelper(ctx context.Context) error {
	if len(s.batch) == 0 {
		return nil
	}
	encoded, events := s.batch, s.batchEvents
	s.batch = make([]msgpack.RawMessage, 0, s.maxBatchSize)
	s.batchEvents = nil
	return s.publish(ctx, encoded, events)
}

// publish sends one batch. events are the events in encoded, which only the
// snapshotter needs.
func (s *KVEventSender) publish(ctx context.Context, encoded []msgpack.RawMessage, events []Event) error {
	var batch any = msgpackEventBatch{TS: batchTime(), Events: encoded, DataParallelRank: &s.dpRank}
	if s.snapshotter != nil {
		batch = msgpackIdentifiedEventBatch{
			TS: batchTime(), Events: encoded, DataParallelRank: &s.dpRank, PublisherID: s.snapshotter.publisherID,
		}
	}

	seq, payload, err := s.publisher.PrepareEvent(batch)
	if err != nil {
		return err
	}

	if s.snapshotter != nil {
		s.snapshotter.record(seq, events)
		s.heartbeat.Reset(snapshotHeartbeat)
	}
	if s.replayer != nil {
		s.replayer.store(seq, payload)
	}

	// A heartbeat has no event to lose, and it shows a subscriber that a batch
	// before it was dropped.
	if len(encoded) > 0 && s.shouldDrop() {
		s.logger.V(logging.TRACE).Info("Dropping KV event batch", "topic", s.topic, "seq", seq)
		return nil
	}

	if s.publishDelay > 0 {
		select {
		case s.delayed <- delayedBatch{due: time.Now().Add(s.publishDelay), seq: seq, payload: payload}:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}

	return s.publisher.SendEvent(ctx, s.topic, seq, payload)
}

// sendDelayed sends the delayed batches in order, each once it is due.
func (s *KVEventSender) sendDelayed(ctx context.Context) error {
	for batch := range s.delayed {
		timer := time.NewTimer(time.Until(batch.due))
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
		if err := s.publisher.SendEvent(ctx, s.topic, batch.seq, batch.payload); err != nil {
			return err
		}
	}
	return nil
}
