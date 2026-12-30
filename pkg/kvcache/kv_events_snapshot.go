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
	"container/list"
	"context"
	"crypto/rand"
	"sync"
	"time"

	"github.com/go-logr/logr"
	zmq4 "github.com/go-zeromq/zmq4"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/vmihailenco/msgpack/v5"
)

const (
	// snapshotRequest is the only request the snapshot endpoint answers.
	snapshotRequest = "snapshot"
	// A snapshot stores at most this many blocks per event and this many events
	// per batch, as vLLM's does.
	snapshotBlocksPerEvent = 1024
	snapshotEventsPerBatch = 256
	// publisherIDSize is the length of the identity that a publisher with
	// snapshots adds to its batches.
	publisherIDSize = 16
	// snapshotHeartbeat is how often an idle publisher with snapshots sends an
	// empty batch, so that a new subscriber sees that its subscription works and
	// notices a lost last batch.
	snapshotHeartbeat = time.Second
)

// kvEventsSnapshotter keeps the blocks that the published events leave in the
// cache and serves them on a ZMQ ROUTER socket, as vLLM does with
// snapshot_endpoint. A subscriber that joins late or misses a batch loads a
// snapshot and follows the live stream from there.
type kvEventsSnapshotter struct {
	routerSocket
	encoder     EventEncoder
	dpRank      int
	publisherID []byte // changes only when the simulator restarts

	mu  sync.Mutex
	seq int64 // the last recorded batch, -1 before the first
	// blocks holds a store event for each cached block. A block enters after its
	// parent and leaves before it, so the order puts parents first.
	blocks  list.List
	byBlock map[uint64]*list.Element
}

func newKVEventsSnapshotter(endpoint string, dpRank int, encoder EventEncoder, logger logr.Logger) *kvEventsSnapshotter {
	publisherID := make([]byte, publisherIDSize)
	_, _ = rand.Read(publisherID) // never returns an error
	return &kvEventsSnapshotter{
		routerSocket: routerSocket{endpoint: endpoint, logger: logger.WithName("kv-events-snapshotter")},
		encoder:      encoder,
		dpRank:       dpRank,
		publisherID:  publisherID,
		seq:          -1,
		byBlock:      make(map[uint64]*list.Element),
	}
}

// record applies the events of a published batch. The sender calls it before it
// sends the batch, so a snapshot covers every batch that its reader has seen.
func (s *kvEventsSnapshotter) record(seq uint64, events []Event) {
	s.mu.Lock()
	defer s.mu.Unlock()

	for _, ev := range events {
		switch ev.Action {
		case ActionStore:
			s.store(ev)
		case ActionRemove:
			for _, hash := range ev.Hashes {
				if elem, ok := s.byBlock[hash]; ok {
					s.blocks.Remove(elem)
					delete(s.byBlock, hash)
				}
			}
		case ActionAllBlocksCleared:
			s.blocks.Init()
			clear(s.byBlock)
		}
	}
	s.seq = int64(seq)
}

// store splits a store event into one event per block.
func (s *kvEventsSnapshotter) store(ev Event) {
	blockSize := len(ev.Tokens) / len(ev.Hashes)
	parent := ev.ParentHash
	for i, hash := range ev.Hashes {
		block := Event{
			Action:     ActionStore,
			Hashes:     []uint64{hash},
			Tokens:     ev.Tokens[i*blockSize : (i+1)*blockSize],
			ParentHash: parent,
			LoraName:   ev.LoraName,
			LoraID:     ev.LoraID,
		}
		if i == 0 {
			block.CacheSalt = ev.CacheSalt
		}
		if ev.MMExtraKeys != nil {
			block.MMExtraKeys = ev.MMExtraKeys[i : i+1]
		}
		s.byBlock[hash] = s.blocks.PushBack(block)
		parent = &hash
	}
}

// snapshot returns the last recorded sequence number and store events for the
// blocks that are cached at that point, parents before their children.
func (s *kvEventsSnapshotter) snapshot() (int64, []Event) {
	s.mu.Lock()
	defer s.mu.Unlock()

	var events []Event
	for elem := s.blocks.Front(); elem != nil; elem = elem.Next() {
		block := elem.Value.(Event)
		if len(events) > 0 {
			last := &events[len(events)-1]
			if n := len(last.Hashes); n < snapshotBlocksPerEvent && block.ParentHash != nil && *block.ParentHash == last.Hashes[n-1] && sameLoraID(*last, block) {
				last.Hashes = append(last.Hashes, block.Hashes...)
				last.Tokens = append(last.Tokens, block.Tokens...)
				last.MMExtraKeys = append(last.MMExtraKeys, mmExtraKeys(block)...)
				continue
			}
		}
		block.Hashes = append([]uint64(nil), block.Hashes...)
		block.Tokens = append([]uint32(nil), block.Tokens...)
		block.MMExtraKeys = append([][]MMExtraKey(nil), mmExtraKeys(block)...)
		events = append(events, block)
	}
	return s.seq, events
}

// sameLoraID reports whether two events carry the same LoRA ID. An adapter that
// is unloaded and loaded again can get another ID, while its blocks stay cached.
func sameLoraID(a, b Event) bool {
	if a.LoraID == nil || b.LoraID == nil {
		return a.LoraID == b.LoraID
	}
	return *a.LoraID == *b.LoraID
}

// mmExtraKeys returns the multimodal keys of a one-block event, with an empty
// entry when the block overlaps no item.
func mmExtraKeys(block Event) [][]MMExtraKey {
	if block.MMExtraKeys == nil {
		return [][]MMExtraKey{nil}
	}
	return block.MMExtraKeys
}

// batches encodes events as the batches of a snapshot reply.
func (s *kvEventsSnapshotter) batches(events []Event) ([][]byte, error) {
	var payloads [][]byte
	for start := 0; start < len(events); start += snapshotEventsPerBatch {
		chunk := events[start:min(start+snapshotEventsPerBatch, len(events))]
		encoded := make([]msgpack.RawMessage, len(chunk))
		for i, ev := range chunk {
			event, err := s.encoder.EncodeEvent(ev)
			if err != nil {
				return nil, err
			}
			encoded[i] = event
		}
		payload, err := msgpack.Marshal(msgpackEventBatch{TS: batchTime(), Events: encoded, DataParallelRank: &s.dpRank})
		if err != nil {
			return nil, err
		}
		payloads = append(payloads, payload)
	}
	return payloads, nil
}

// serve handles snapshot requests on the socket bound by listen, until ctx is
// cancelled.
func (s *kvEventsSnapshotter) serve(ctx context.Context) error {
	return s.serveRequests(ctx, func(identity, request []byte) {
		if string(request) != snapshotRequest {
			s.logger.V(logging.DEBUG).Info("Unknown request, ignoring", "size", len(request))
			return
		}
		seq, events := s.snapshot()
		payloads, err := s.batches(events)
		if err != nil {
			s.logger.Error(err, "Failed to encode the snapshot")
			return
		}
		s.logger.V(logging.DEBUG).Info("Sending a snapshot", "seq", seq, "events", len(events), "batches", len(payloads))
		// The reply is one message: the sequence (-1 is sent as a signed integer),
		// the publisher and the batches.
		frames := append([][]byte{append([]byte(nil), identity...), {}, common.EncodeSeq(uint64(seq)), s.publisherID}, payloads...)
		// As in the replayer, a slow reader must not hold up the next request.
		go func() {
			if err := s.socket.Send(zmq4.NewMsgFrom(frames...)); err != nil {
				s.logger.Error(err, "Failed to send the snapshot")
			}
		}()
	})
}
