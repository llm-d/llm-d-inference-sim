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

package common

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

// KVEventsConfigParam names the flag and the config file key that take the
// KV-event publisher settings as one JSON object.
const KVEventsConfigParam = "kv-events-config"

// KVEventsConfig is the set of fields an engine accepts in that object. The
// JSON is decoded over it, so it is passed in holding the engine's defaults,
// and a field it does not declare is rejected.
type KVEventsConfig interface {
	// Apply checks the fields and writes the publisher settings they ask for
	// to kv.
	Apply(kv *KVCacheConfig) error
}

// KVEventsConfigFromArgs returns the value of the last --kv-events-config in
// os.Args, nil when the flag is absent. A repeated flag keeps its last value,
// as in pflag.
func KVEventsConfigFromArgs() []string {
	return lastParamValueFromArgs(os.Args[1:], KVEventsConfigParam)
}

// lastParamValueFromArgs reads the values of the last --param in args, given
// as "--param value" or "--param=value".
func lastParamValueFromArgs(args []string, param string) []string {
	last := -1
	for i, arg := range args {
		if arg == "--"+param || strings.HasPrefix(arg, "--"+param+"=") {
			last = i
		}
	}
	if last < 0 {
		return nil
	}
	if value, found := strings.CutPrefix(args[last], "--"+param+"="); found {
		return []string{value}
	}
	values := []string{}
	for _, arg := range args[last+1:] {
		if strings.HasPrefix(arg, "--") {
			break
		}
		if arg != "" {
			values = append(values, arg)
		}
	}
	return values
}

// ApplyKVEventsConfig decodes a KV-events config over c and applies it to kv.
// The config is the --kv-events-config value pre-scanned from the command line
// (flagValues, nil when the flag is absent), or else the config file's
// kv-events-config key, given as a JSON string or as a mapping. The key is
// claimed, that is deleted from rawYAML, either way. Without a config, kv stays
// as it is.
//
// It is called after the config file's own keys are read and before the flags
// are registered, so a config replaces the file's values and an explicit flag
// still overrides it.
func ApplyKVEventsConfig(kv *KVCacheConfig, flagValues []string, rawYAML map[string]any, c KVEventsConfig) error {
	var data []byte
	source := "config key " + KVEventsConfigParam
	if v, ok := rawYAML[KVEventsConfigParam]; ok {
		delete(rawYAML, KVEventsConfigParam)
		switch value := v.(type) {
		case nil:
		case string:
			data = []byte(value)
		default:
			var err error
			if data, err = json.Marshal(value); err != nil {
				return fmt.Errorf("%s: %w", source, err)
			}
		}
	}
	if flagValues != nil {
		if len(flagValues) == 0 || flagValues[0] == "" {
			return fmt.Errorf("--%s requires a JSON value", KVEventsConfigParam)
		}
		data, source = []byte(flagValues[0]), "--"+KVEventsConfigParam
	}
	if data == nil {
		return nil
	}

	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(c); err != nil {
		return fmt.Errorf("%s: %w", source, err)
	}
	if dec.More() {
		return fmt.Errorf("%s: more than one JSON value", source)
	}
	if err := c.Apply(kv); err != nil {
		return fmt.Errorf("%s: %w", source, err)
	}
	return nil
}
