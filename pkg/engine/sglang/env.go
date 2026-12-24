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
	"fmt"
	"os"
	"strings"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

const (
	// headerOverridesEnv is read when the headerOverridesFlag flag is not
	// passed; see configuration precedence in the docs.
	headerOverridesEnv  = "SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES"
	headerOverridesFlag = "enable-request-header-overrides"
)

// ApplyEnv applies this engine's own environment-variable settings to cfg.
// Called after the flags have been parsed and before validation. An invalid
// value is reported by ValidateConfig.
func (Engine) ApplyEnv(cfg *common.Configuration, changed func(flag string) bool) {
	if enabled, set, err := headerOverridesFromEnv(); err == nil && set && !changed(headerOverridesFlag) {
		cfg.EnableRequestHeaderOverrides = enabled
	}
}

// headerOverridesFromEnv parses headerOverridesEnv the way sglang parses a
// boolean variable, which takes an empty value as unset.
func headerOverridesFromEnv() (enabled, set bool, err error) {
	value := os.Getenv(headerOverridesEnv)
	switch strings.ToLower(value) {
	case "":
		return false, false, nil
	case "true", "1", "yes", "y", "on":
		return true, true, nil
	case "false", "0", "no", "n", "off":
		return false, true, nil
	default:
		return false, false, fmt.Errorf("invalid value for %s: %q is not a valid boolean value", headerOverridesEnv, value)
	}
}
