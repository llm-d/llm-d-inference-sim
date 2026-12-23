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

// The channel payloads an engine's MetricsAdapter carries from its event
// handlers to its per-metric updater goroutines.
//
// Each payload is a two-variant union: a value a real event produced, or the
// absolute target state of a fake-metrics configuration. These shapes are
// engine-neutral; a payload whose variants carry engine-specific labels stays
// with its engine.

package metrics

import "github.com/llm-d/llm-d-inference-sim/pkg/common"

// QueueOrApply queues upd on channel, whose single updater goroutine applies the
// queued updates in order. When the queue is full, the caller runs apply, that
// same updater, itself instead of dropping upd. It does not wait for room in the
// queue, but may wait for a lock that apply takes.
//
// An update applied by the caller runs concurrently with the updater goroutine
// and overtakes the queued ones. This suits the increments and observations of
// real events, which add up to the same total in any order. It does not suit a
// Reset or any other absolute value, which an older queued one would then
// overwrite.
//
// Updates still queued when the updater goroutine shuts down, or written after
// that, are lost.
func QueueOrApply[T any](channel common.Channel[T], upd T, apply func(T)) {
	if err := common.WriteToChannelWithError(channel, upd); err != nil {
		apply(upd)
	}
}

// GaugeUpdate is a gauge-channel payload. Exactly one variant must be non-nil.
//
// Add is the event-sourced variant: a delta for a gauge the adapter mirrors
// from a local counter, and the absolute value for a utilization gauge it sets
// directly. Which of the two it is belongs to the updater receiving it, not to
// the payload.
type GaugeUpdate struct {
	Add   *float64
	Reset *float64
}

// HistogramUpdate is a histogram-channel payload: either a single Observe or a
// Reset to a target bucket state. Exactly one variant must be non-nil.
type HistogramUpdate struct {
	Observe *float64
	Reset   *HistogramReset
}

// HistogramReset carries the target state for a reset-shaped histogram
// update: clear the histogram's series, then Observe once per bucket
// according to Samples over the Buckets boundaries.
type HistogramReset struct {
	Buckets []float64
	Samples []int
}

// CounterUpdate is a counter-channel payload: either an Add delta or a
// Reset to a specific value. Exactly one variant must be non-nil.
type CounterUpdate struct {
	Add   *float64
	Reset *CounterReset
}

// CounterReset carries the target state for a reset-shaped counter update:
// clear the counter's series, then Add Value. A nil Value leaves the
// counter with no series stamped, so it is absent from /metrics rather
// than reporting an explicit zero.
type CounterReset struct {
	Value *float64
}

// GaugeAdd wraps a real event's value for a gauge channel.
func GaugeAdd(v float64) GaugeUpdate {
	return GaugeUpdate{Add: &v}
}

// GaugeReset wraps an absolute fake-metrics value for a gauge channel.
func GaugeReset(v float64) GaugeUpdate {
	return GaugeUpdate{Reset: &v}
}

// Observation wraps a single Observe value for a histogram channel.
func Observation(v float64) HistogramUpdate {
	return HistogramUpdate{Observe: &v}
}
