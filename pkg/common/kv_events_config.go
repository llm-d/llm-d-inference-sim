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
	"errors"
	"fmt"
	"os"
	"strings"
)

// KVEventsConfigParam names the flag and the config file key that take the
// KV-event publisher settings as one JSON object, as vLLM's and SGLang's own
// --kv-events-config do.
const KVEventsConfigParam = "kv-events-config"

// The defaults vLLM's and SGLang's KV-events configs share for the fields the
// simulator uses.
const (
	kvEventsDefaultEndpoint    = "tcp://*:5557"
	kvEventsDefaultBufferSteps = 10000
)

// kvEventsConfig holds the fields of vLLM's KVEventsConfig
// (vllm/config/kv_events.py) and SGLang's (sglang/srt/disaggregation/kv_events.py).
// A nil field was not given.
type kvEventsConfig struct {
	// EnableKVCacheEvents is vLLM's switch for the events. SGLang has none.
	EnableKVCacheEvents *bool   `json:"enable_kv_cache_events"`
	Publisher           *string `json:"publisher"`
	Endpoint            *string `json:"endpoint"`
	ReplayEndpoint      *string `json:"replay_endpoint"`
	BufferSteps         *int    `json:"buffer_steps"`
	HWM                 *int    `json:"hwm"`
	MaxQueueSize        *int    `json:"max_queue_size"`
	Topic               *string `json:"topic"`
	// Bind and Format are SGLang's. vLLM has neither.
	Bind   *bool   `json:"bind"`
	Format *string `json:"format"`
}

// KVEventsConfigFromArgs returns the value of the last --kv-events-config in
// os.Args, nil when the flag is absent. A repeated flag keeps its last value,
// as in pflag, vLLM and SGLang.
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

// ApplyKVEventsConfig sets the publisher settings in kv from a KV-events
// config: the --kv-events-config value pre-scanned from the command line
// (flagValues, nil when the flag is absent), or else the config file's
// kv-events-config key, given as a JSON string or as a mapping. The key is
// claimed, that is deleted from rawYAML, either way. vllm selects vLLM's fields
// and defaults; otherwise SGLang's apply.
//
// A config sets all four settings it maps onto (zmq-endpoint, zmq-topic,
// kv-events-replay-endpoint and kv-events-replay-queue-size), taking the
// engine's default for each field it leaves out. It is applied after the
// config file's own keys are read and before the flags are registered, so it
// replaces the file's values and an explicit flag still overrides it.
func ApplyKVEventsConfig(kv *KVCacheConfig, flagValues []string, rawYAML map[string]any, vllm bool) error {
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

	var c kvEventsConfig
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return fmt.Errorf("%s: %w", source, err)
	}
	if dec.More() {
		return fmt.Errorf("%s: more than one JSON value", source)
	}
	if err := c.apply(kv, vllm); err != nil {
		return fmt.Errorf("%s: %w", source, err)
	}
	return nil
}

// apply writes c over kv's publisher settings.
func (c *kvEventsConfig) apply(kv *KVCacheConfig, vllm bool) error {
	if vllm && (c.Bind != nil || c.Format != nil) {
		return errors.New("bind and format are not fields of vLLM's KV-events config")
	}
	if !vllm && c.EnableKVCacheEvents != nil {
		return errors.New("enable_kv_cache_events is not a field of SGLang's KV-events config")
	}

	enabled := !vllm || (c.EnableKVCacheEvents != nil && *c.EnableKVCacheEvents)
	publisher := "null"
	if c.Publisher != nil {
		publisher = *c.Publisher
	} else if vllm && enabled {
		publisher = "zmq"
	}
	if publisher != "zmq" && publisher != "null" {
		return fmt.Errorf("publisher must be \"zmq\" or \"null\", got %q", publisher)
	}
	if c.Format != nil && *c.Format != "default" {
		return fmt.Errorf("format %q is not supported: events are sent in SGLang's default format", *c.Format)
	}
	if c.BufferSteps != nil && *c.BufferSteps < 1 {
		return errors.New("buffer_steps must be at least 1")
	}

	if !enabled || publisher == "null" {
		// An empty ZMQEndpoint turns the publisher off.
		kv.ZMQEndpoint = ""
		kv.KVEventsReplayEndpoint = ""
		return nil
	}

	endpoint := kvEventsDefaultEndpoint
	if c.Endpoint != nil {
		endpoint = *c.Endpoint
	}
	if endpoint == "" {
		return errors.New("endpoint must not be empty with the zmq publisher")
	}
	if c.Bind != nil && *c.Bind != EndpointBinds(endpoint) {
		mode := "dials"
		if EndpointBinds(endpoint) {
			mode = "binds"
		}
		return fmt.Errorf("bind is %t, but the publisher %s %s: it binds only on a wildcard host, \"::\", ipc:// or inproc://",
			*c.Bind, mode, endpoint)
	}

	kv.ZMQEndpoint = endpoint
	kv.ZMQTopic = ""
	if c.Topic != nil {
		kv.ZMQTopic = *c.Topic
	}
	kv.KVEventsReplayEndpoint = ""
	if c.ReplayEndpoint != nil {
		kv.KVEventsReplayEndpoint = *c.ReplayEndpoint
	}
	kv.KVEventsReplayQueueSize = kvEventsDefaultBufferSteps
	if c.BufferSteps != nil {
		kv.KVEventsReplayQueueSize = *c.BufferSteps
	}
	return nil
}
