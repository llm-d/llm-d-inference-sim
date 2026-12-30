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
	"errors"
	"fmt"
	"math/rand"
	"reflect"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"github.com/google/uuid"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
)

const InvalidMaxTokensErrMsg = "Max completion tokens and max tokens should be positive"

// Definition of buckets for time-to-first-token and time-per-output-token metrics, each value is an upper boundary of a bucket
var TTFTBucketsBoundaries = []float64{0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5,
	0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0,
	2560.0}
var TPOTBucketsBoundaries = []float64{0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75,
	1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0}

var RequestLatencyBucketsBoundaries = []float64{0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0,
	20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0}

// ValidateContextWindow checks if the prompt leaves room for at least one response token within
// the model's context window. max-tokens is not considered, the response is limited to the remaining room.
func ValidateContextWindow(promptTokens int, maxModelLen int) bool {
	return promptTokens+1 <= maxModelLen
}

// EchoResponseLen returns the number of tokens in an echo mode response for an echoed text of echoLen tokens.
// maxLen is max tokens capped by the room left in the context window.
// The echoed text is truncated to maxLen if it is longer, padded up to maxLen if it is shorter
// and padToMax is set, and padded up to min tokens if it is still shorter.
func EchoResponseLen(echoLen int, minTokens *int64, maxLen int, padToMax bool) int {
	respLen := echoLen
	if maxLen < echoLen || padToMax {
		respLen = maxLen
	}
	if minTokens != nil && int(*minTokens) > respLen {
		respLen = int(*minTokens)
	}
	return respLen
}

type Random struct {
	randomGenerator *rand.Rand
	randMutex       sync.Mutex
	uuidNamespace   uuid.UUID
	uuidName        string
	uuidCount       int
}

func NewRandom(seed int64, port int) *Random {
	src := rand.NewSource(seed)
	randomGenerator := rand.New(src)
	return &Random{randomGenerator: randomGenerator,
		uuidNamespace: uuid.NameSpaceURL,
		uuidName:      fmt.Sprintf("%d-%d", seed, port),
	}
}

// Returns an integer between min and max (included)
func (r *Random) RandomInt(min int, max int) int {
	r.randMutex.Lock()
	defer r.randMutex.Unlock()

	return r.randomGenerator.Intn(max-min+1) + min
}

// Returns true or false randomly
func (r *Random) FlipCoin() bool {
	return r.RandomInt(0, 1) != 0
}

// probability is an integer between 0 and 100
func (r *Random) RandomBool(probability int) bool {
	r.randMutex.Lock()
	defer r.randMutex.Unlock()

	return r.randomGenerator.Float64() < float64(probability)/100
}

// Returns a random float64 in the range [min, max)
func (r *Random) RandomFloat(min float64, max float64) float64 {
	r.randMutex.Lock()
	defer r.randMutex.Unlock()

	return r.randomGenerator.Float64()*(max-min) + min
}

// Returns a normally distributed float64
func (r *Random) RandomNorm(mean int, stddev int) float64 {
	if stddev == 0 {
		return float64(mean)
	}
	r.randMutex.Lock()
	defer r.randMutex.Unlock()

	mean_ := float64(mean)
	stddev_ := float64(stddev)
	return r.randomGenerator.NormFloat64()*stddev_ + mean_
}

// Returns a normally distributed int
// If the generated value differs by more than 70% from mean, the returned
// value will be 70% of mean
func (r *Random) RandomNormTruncated(mean int, stddev int) int {
	value := r.RandomNorm(mean, stddev)
	mean_ := float64(mean)
	if value < 0.3*mean_ {
		value = 0.3 * mean_
	} else if value > 1.7*mean_ {
		value = 1.7 * mean_
	}
	return int(value)
}

func (r *Random) RandomNormDuration(mean, stddev time.Duration) time.Duration {
	return time.Duration(r.RandomNormTruncated(int(mean), int(stddev)))
}

// GenerateUUIDString generates a UUID string under a lock
func (r *Random) GenerateUUIDString() string {
	r.randMutex.Lock()
	defer r.randMutex.Unlock()
	name := fmt.Sprintf("%s-%d", r.uuidName, r.uuidCount)
	r.uuidCount++
	return uuid.NewSHA1(r.uuidNamespace, []byte(name)).String()
}

func (r *Random) RandomNumericString(length int) string {
	digits := "0123456789"
	result := make([]byte, length)
	for i := 0; i < length; i++ {
		num := r.RandomInt(0, 9)
		result[i] = digits[num]
	}
	return string(result)
}

type Channel[T any] struct {
	Channel chan T
	Name    string
	// Done, if set, is closed when the reader of Channel goes away (e.g. pass ctx.Done()).
	// Producers may stop sending once it is closed, and a dropped write is not logged as a warning.
	Done <-chan struct{}
}

func NewChannel[T any](prefix string, capacity int, done <-chan struct{}) Channel[T] {
	return Channel[T]{
		Channel: make(chan T, capacity),
		Name:    prefix + "." + reflect.TypeFor[T]().Name(),
		Done:    done,
	}
}

// WriteToChannelWithError attempts a non-blocking write to channel and returns an error
// if the channel is full, unless channel.Done is closed (its reader is gone), in which case a
// full channel is not reported as an error. A zero-value channel discards the write.
func WriteToChannelWithError[T any](channel Channel[T], object T) error {
	if channel.Channel == nil {
		return nil
	}
	select {
	case channel.Channel <- object:
		return nil
	default:
	}
	if channel.Done != nil {
		select {
		case <-channel.Done:
			return nil
		default:
		}
	}
	return fmt.Errorf("failed to write to channel %s: channel is full", channel.Name)
}

func WriteToChannel[T any](channel Channel[T], object T, logger logr.Logger) {
	if err := WriteToChannelWithError(channel, object); err != nil {
		logger.V(logging.WARN).Info("failed to write to", "channel", channel.Name)
	}
}

// WriteLatestToChannel writes object without blocking, removing the oldest queued
// value when the channel is full. It suits absolute values, where a reader only
// needs to end up with the last one written. The channel must be buffered; a
// zero-value channel discards the write.
func WriteLatestToChannel[T any](channel Channel[T], object T) {
	if channel.Channel == nil {
		return
	}
	for {
		select {
		case channel.Channel <- object:
			return
		default:
		}
		select {
		case <-channel.Channel:
		default:
		}
	}
}

// Subscribe reads events from ch and dispatches them to fn until ctx is done.
func Subscribe[E any](ctx context.Context, ch Channel[E], fn func(E)) {
	for {
		select {
		case <-ctx.Done():
			return
		case event := <-ch.Channel:
			fn(event)
		}
	}
}

// MaxIntSlice receives a slice of ints, returns the maximum value in the slice if not empty,
// and error if the slice is empty
func MaxIntSlice(numbers []int) (int, error) {
	if len(numbers) == 0 {
		return 0, errors.New("cannot return maximum of an empty slice")
	}
	max := numbers[0]
	for _, num := range numbers[1:] {
		if num > max {
			max = num
		}
	}
	return max, nil
}

// FinishReason returns finish reason based on request's max tokens parameter
// and the length of the generated response
func FinishReason(maxTokens *int64, respLen int) string {
	finishReason := StopFinishReason

	if maxTokens != nil && respLen >= int(*maxTokens) {
		finishReason = LengthFinishReason
	}
	return finishReason
}

// BuildStubEmbedding returns a deterministic embedding of length dim from token ids (simulator stub).
func BuildStubEmbedding(tokens []uint32, dim int) []float32 {
	emb := make([]float32, dim)
	for i := 0; i < dim; i++ {
		var v float32
		if i < len(tokens) {
			v = 2*float32(tokens[i]%1024)/1024 - 1
		} else if len(tokens) > 0 {
			v = 2*float32(tokens[i%len(tokens)]%256)/256 - 1
		}
		emb[i] = v
	}
	return emb
}
