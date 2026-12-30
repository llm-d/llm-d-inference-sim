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

package sglang

import (
	"errors"
	"fmt"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// ValidateConfig checks the sglang-specific fields of cfg. Called after cfg's
// common fields have already been validated, and again on every admin-config
// update.
func (Engine) ValidateConfig(cfg *common.Configuration) error {
	if _, _, err := headerOverridesFromEnv(); err != nil {
		return err
	}

	// page_size is published even when the cache is off, so it is checked
	// regardless of EnableKVCache.
	if cfg.KVCache.TokenBlockSize < 1 {
		return errors.New("page size must be at least 1")
	}

	if !cfg.KVCache.EnableKVCache {
		// Off, the group keeps the geometry the cache metrics report, and the
		// settings only a running cache reads are reported as zero, as in vLLM
		// mode.
		cfg.KVCache = common.KVCacheConfig{
			KVCacheSize:    cfg.KVCache.KVCacheSize,
			TokenBlockSize: cfg.KVCache.TokenBlockSize,
		}
	}

	if cfg.FakeMetrics != nil {
		if !cfg.EnableMetrics {
			return errors.New("fake metrics require metrics to be enabled")
		}
		if err := cfg.FakeMetrics.Validate(); err != nil {
			return err
		}
		if cfg.FakeMetricsRefreshInterval <= 0 {
			return errors.New("fake metrics refresh interval must be positive")
		}
	}

	if cfg.MaxModelLen <= reservedContextTokens {
		return fmt.Errorf("context length must be greater than %d", reservedContextTokens)
	}

	if cfg.GlobalCacheHitThreshold < 0 || cfg.GlobalCacheHitThreshold > 1 {
		return errors.New("global cache hit threshold must be in range [0, 1]")
	}

	return nil
}
