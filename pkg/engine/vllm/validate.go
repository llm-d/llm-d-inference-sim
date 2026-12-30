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

package vllm

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// ValidateConfig checks the vLLM-specific fields of cfg. Called after
// cfg's common fields have already been validated.
func (Engine) ValidateConfig(cfg *common.Configuration) error {
	if cfg.Lora.MaxLoras < 1 {
		return errors.New("max LoRAs cannot be less than 1")
	}
	if cfg.Lora.MaxCPULoras == 0 {
		// max CPU LoRAs by default is same as max LoRAs
		cfg.Lora.MaxCPULoras = cfg.Lora.MaxLoras
	}
	if cfg.Lora.MaxCPULoras < cfg.Lora.MaxLoras {
		return errors.New("max CPU LoRAs cannot be less than max LoRAs")
	}

	for _, lora := range cfg.Lora.LoraModules {
		if lora.Name == "" {
			return errors.New("empty LoRA name")
		}
		if slices.Contains(cfg.ServedModelNames, lora.Name) {
			return fmt.Errorf("LoRA '%s' conflicts with a served model name", lora.Name)
		}
		if lora.BaseModelName != "" && lora.BaseModelName != cfg.Model {
			return fmt.Errorf("unknown base model '%s' for LoRA '%s'", lora.BaseModelName, lora.Name)
		}
	}

	if cfg.MaxNumBatchedTokens < 0 {
		return errors.New("max num batched tokens cannot be negative")
	}
	if cfg.MaxNumBatchedTokens > 0 && cfg.MaxNumBatchedTokens < cfg.MaxNumSeqs {
		return errors.New("max num batched tokens cannot be less than max num seqs")
	}
	if (cfg.MaxNumBatchedTokens > 0) != (len(cfg.StepTimes) > 0) {
		return errors.New("max-num-batched-tokens and step-times must be set together")
	}

	// No KV cache is built in encoder-only mode, so asking for one is an error.
	if cfg.MMEncoderOnly && cfg.KVCache.EnableKVCache {
		return errors.New("the KV cache is not supported in --mm-encoder-only mode")
	}

	if cfg.EncoderCacheSize < 0 {
		return errors.New("encoder cache size cannot be negative")
	}
	// The encoder cache is built only in encoder-only mode.
	if cfg.EncoderCacheSize > 0 && !cfg.MMEncoderOnly {
		return errors.New("the encoder cache is supported only in --mm-encoder-only mode")
	}

	if cfg.KVCache.EnableKVCache {
		if cfg.KVCache.TokenBlockSize != 8 && cfg.KVCache.TokenBlockSize != 16 && cfg.KVCache.TokenBlockSize != 32 &&
			cfg.KVCache.TokenBlockSize != 64 && cfg.KVCache.TokenBlockSize != 128 {
			return errors.New("token block size should be one of the following: 8, 16, 32, 64, 128")
		}

		if cfg.KVCache.KVCacheSize < 1 {
			return errors.New("KV cache size must be at least 1")
		}
		if cfg.KVCache.EventBatchSize < 1 {
			return errors.New("event batch size cannot less than 1")
		}

		if cfg.KVCache.KVEventsReplayEndpoint != "" && cfg.KVCache.KVEventsReplayQueueSize < 1 {
			return errors.New("kv-events-replay-queue-size cannot be less than 1")
		}
		if cfg.KVCache.KVEventFlushInterval < 0 {
			return errors.New("kv-event-flush-interval cannot be negative")
		}
		if cfg.KVCache.KVEventDelay < 0 {
			return errors.New("kv-event-delay cannot be negative")
		}
		if math.IsNaN(cfg.KVCache.KVEventDropRate) || cfg.KVCache.KVEventDropRate < 0 || cfg.KVCache.KVEventDropRate > 1 {
			return errors.New("kv-event-drop-rate must be in range [0, 1]")
		}

		if err := validateEndpointPortsDontCollide(cfg); err != nil {
			return err
		}
	} else {
		// KV cache is disabled: its sizing/hashing/eventing settings are unused,
		// so report them as all-zero rather than leaking whatever defaults or
		// unused flags/YAML values happened to be set.
		cfg.KVCache = common.KVCacheConfig{}
	}

	if cfg.FakeMetrics != nil {
		if err := cfg.FakeMetrics.Validate(); err != nil {
			return err
		}
		// The token-length histograms' buckets scale with the context window, so
		// they are checked here rather than inside Validate.
		if fake, ok := cfg.FakeMetrics.(*VLLMFakeMetrics); ok {
			if err := fake.ValidateTokenBuckets(cfg.MaxModelLen); err != nil {
				return err
			}
		}
		if cfg.FakeMetricsRefreshInterval <= 0 {
			return errors.New("fake metrics refresh interval must be positive")
		}
	}

	if cfg.GlobalCacheHitThreshold < 0 || cfg.GlobalCacheHitThreshold > 1 {
		return errors.New("global cache hit threshold must be between in range [0, 1]")
	}

	return nil
}

// validateEndpointPortsDontCollide ensures the ZMQ publish endpoint and the
// KV-events-replay endpoint don't end up bound to the same port once each
// rank's offset is applied.
//
// This holds even when data-parallel-rank is set to a single fixed value for
// this process: the other ranks of the same cluster are still out there,
// each running with their own fixed rank in 0..data-parallel-size-1 and the
// same base endpoints, so this rank's ZMQ port can still collide with some
// other rank's replay port (or vice versa). The check therefore always
// spans the full 0..DPSize-1 range rather than narrowing to this process's
// own rank.
func validateEndpointPortsDontCollide(cfg *common.Configuration) error {
	if cfg.KVCache.ZMQEndpoint == "" || cfg.KVCache.KVEventsReplayEndpoint == "" {
		return nil
	}

	_, zmqPort, ok := common.ParseEndpointPort(cfg.KVCache.ZMQEndpoint)
	if !ok {
		return nil
	}
	_, replayPort, ok := common.ParseEndpointPort(cfg.KVCache.KVEventsReplayEndpoint)
	if !ok {
		return nil
	}

	// Ports occupied across ranks 0..DPSize-1: [port, port+DPSize-1].
	maxRank := cfg.DPSize - 1
	if zmqPort <= replayPort+maxRank && replayPort <= zmqPort+maxRank {
		return fmt.Errorf("zmq-endpoint (%s) and kv-events-replay-endpoint (%s) ports collide"+
			" once offset by data-parallel rank", cfg.KVCache.ZMQEndpoint, cfg.KVCache.KVEventsReplayEndpoint)
	}
	return nil
}
