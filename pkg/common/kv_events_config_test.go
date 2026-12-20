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
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

var _ = Describe("KV-events config", func() {
	// before holds the four publisher settings a config replaces, set to values
	// no engine default matches, so each entry shows what it changed.
	before := func() KVCacheConfig {
		return KVCacheConfig{ZMQEndpoint: "tcp://127.0.0.1:5557", ZMQTopic: "old",
			KVEventsReplayEndpoint: "tcp://*:6000", KVEventsReplayQueueSize: 1024}
	}
	// off is before with publishing turned off.
	off := KVCacheConfig{ZMQTopic: "old", KVEventsReplayQueueSize: 1024}

	DescribeTable("should map the engine's fields onto the publisher settings",
		func(value string, vllm bool, expected KVCacheConfig) {
			kv := before()
			Expect(ApplyKVEventsConfig(&kv, []string{value}, nil, vllm)).To(Succeed())
			Expect(kv).To(Equal(expected))
		},
		Entry("vLLM with events on and the engine's defaults", `{"enable_kv_cache_events": true}`, true,
			KVCacheConfig{ZMQEndpoint: "tcp://*:5557", KVEventsReplayQueueSize: 10000}),
		Entry("vLLM with every field", `{"enable_kv_cache_events": true, "publisher": "zmq", `+
			`"endpoint": "tcp://zmq-listener-service:5557", "topic": "kv@10.0.0.1:8000@m", `+
			`"replay_endpoint": "tcp://*:5558", "buffer_steps": 50, "hwm": 1000, "max_queue_size": 1000}`, true,
			KVCacheConfig{ZMQEndpoint: "tcp://zmq-listener-service:5557", ZMQTopic: "kv@10.0.0.1:8000@m",
				KVEventsReplayEndpoint: "tcp://*:5558", KVEventsReplayQueueSize: 50}),
		Entry("vLLM with events off by default", `{"endpoint": "tcp://*:5557"}`, true, off),
		Entry("vLLM with events on and the null publisher", `{"enable_kv_cache_events": true, "publisher": "null"}`, true, off),
		Entry("SGLang with its default null publisher", `{"endpoint": "tcp://*:5557"}`, false, off),
		Entry("SGLang with the zmq publisher and its own fields", `{"publisher": "zmq", "endpoint": "tcp://10.0.0.2:5557", `+
			`"bind": false, "format": "default", "topic": "t", "replay_endpoint": null}`, false,
			KVCacheConfig{ZMQEndpoint: "tcp://10.0.0.2:5557", ZMQTopic: "t", KVEventsReplayQueueSize: 10000}),
	)

	DescribeTable("should reject an invalid config",
		func(value string, vllm bool, expected string) {
			kv := before()
			Expect(ApplyKVEventsConfig(&kv, []string{value}, nil, vllm)).To(MatchError(ContainSubstring(expected)))
		},
		Entry("an SGLang field in vLLM mode", `{"enable_kv_cache_events": true, "bind": true}`, true,
			"not fields of vLLM's"),
		Entry("a vLLM field in SGLang mode", `{"enable_kv_cache_events": true}`, false, "not a field of SGLang's"),
		Entry("an unknown field", `{"publisher": "zmq", "endpont": "tcp://*:5557"}`, false, `unknown field "endpont"`),
		Entry("an unknown publisher", `{"publisher": "kafka"}`, false, "publisher must be"),
		Entry("the Dynamo format", `{"publisher": "zmq", "format": "dynamo"}`, false, `format "dynamo" is not supported`),
		Entry("bind on a dialed endpoint", `{"publisher": "zmq", "endpoint": "tcp://127.0.0.1:5557", "bind": true}`, false,
			"bind is true, but the publisher dials tcp://127.0.0.1:5557"),
		Entry("no bind on a wildcard endpoint", `{"publisher": "zmq", "bind": false}`, false,
			"bind is false, but the publisher binds tcp://*:5557"),
		Entry("a zero buffer_steps", `{"enable_kv_cache_events": true, "buffer_steps": 0}`, true,
			"buffer_steps must be at least 1"),
		Entry("an empty endpoint", `{"publisher": "zmq", "endpoint": ""}`, false, "endpoint must not be empty"),
		Entry("a value that is not JSON", `endpoint=tcp://*:5557`, true, "--kv-events-config: invalid character"),
		Entry("two JSON values", `{} {}`, true, "more than one JSON value"),
	)

	It("should require a value for the flag", func() {
		kv := before()
		Expect(ApplyKVEventsConfig(&kv, []string{}, nil, true)).To(MatchError(ContainSubstring("requires a JSON value")))
	})

	It("should leave the settings alone without a config", func() {
		kv := before()
		Expect(ApplyKVEventsConfig(&kv, nil, map[string]any{"other": 1}, true)).To(Succeed())
		Expect(kv).To(Equal(before()))
	})

	It("should read and claim the config file key as a mapping or a JSON string", func() {
		raw := map[string]any{"other": 1, KVEventsConfigParam: map[string]any{
			"publisher": "zmq", "endpoint": "tcp://*:5600", "buffer_steps": 7}}
		kv := before()
		Expect(ApplyKVEventsConfig(&kv, nil, raw, false)).To(Succeed())
		Expect(kv.ZMQEndpoint).To(Equal("tcp://*:5600"))
		Expect(kv.KVEventsReplayQueueSize).To(Equal(7))
		Expect(raw).To(Equal(map[string]any{"other": 1}))

		raw = map[string]any{KVEventsConfigParam: `{"enable_kv_cache_events": true}`}
		kv = before()
		Expect(ApplyKVEventsConfig(&kv, nil, raw, true)).To(Succeed())
		Expect(kv.ZMQEndpoint).To(Equal("tcp://*:5557"))
		Expect(raw).To(BeEmpty())

		raw = map[string]any{KVEventsConfigParam: map[string]any{"publisher": "zmq", "endpont": "tcp://*:5600"}}
		Expect(ApplyKVEventsConfig(&kv, nil, raw, false)).To(
			MatchError(ContainSubstring("config key kv-events-config: json: unknown field")))
	})

	It("should let the flag replace the config file key", func() {
		raw := map[string]any{KVEventsConfigParam: map[string]any{"publisher": "zmq", "endpoint": "tcp://*:5600"}}
		kv := before()
		Expect(ApplyKVEventsConfig(&kv, []string{`{"publisher": "zmq", "endpoint": "tcp://*:5601"}`}, raw, false)).To(Succeed())
		Expect(kv.ZMQEndpoint).To(Equal("tcp://*:5601"))
		Expect(raw).To(BeEmpty())
	})

	DescribeTable("should read the last --kv-events-config",
		func(args []string, want []string) {
			Expect(lastParamValueFromArgs(args, KVEventsConfigParam)).To(Equal(want))
		},
		Entry("separate value", []string{"--model", "m", "--kv-events-config", "a"}, []string{"a"}),
		Entry("separate value before another flag", []string{"--kv-events-config", "a", "--model", "m"}, []string{"a"}),
		Entry("with =", []string{"--kv-events-config=a", "--model", "m"}, []string{"a"}),
		Entry("repeated", []string{"--kv-events-config", "a", "--model", "m", "--kv-events-config", "b"}, []string{"b"}),
		Entry("repeated with =", []string{"--kv-events-config", "a", "--kv-events-config=b"}, []string{"b"}),
		Entry("= then separate", []string{"--kv-events-config=a", "--kv-events-config", "b"}, []string{"b"}),
	)

	It("should return nil without --kv-events-config", func() {
		Expect(lastParamValueFromArgs([]string{"--model", "m", "--zmq-endpoint", "tcp://*:5557"}, KVEventsConfigParam)).To(BeNil())
	})
})
