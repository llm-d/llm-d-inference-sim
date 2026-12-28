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
	"errors"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
)

// testKVEventsConfig is a field set with one default and one rule.
type testKVEventsConfig struct {
	Endpoint    string `json:"endpoint"`
	BufferSteps int    `json:"buffer_steps"`
}

func (c *testKVEventsConfig) Apply(kv *KVCacheConfig) error {
	if c.Endpoint == "" {
		return errors.New("no endpoint")
	}
	kv.ZMQEndpoint = c.Endpoint
	kv.KVEventsReplayQueueSize = c.BufferSteps
	return nil
}

var _ = Describe("KV-events config", func() {
	apply := func(kv *KVCacheConfig, flagValues []string, rawYAML map[string]any) error {
		return ApplyKVEventsConfig(kv, flagValues, rawYAML, &testKVEventsConfig{BufferSteps: 7})
	}

	It("should decode the flag over the defaults of the field set", func() {
		kv := KVCacheConfig{ZMQTopic: "old"}
		Expect(apply(&kv, []string{`{"endpoint": "tcp://*:5600"}`}, nil)).To(Succeed())
		Expect(kv).To(Equal(KVCacheConfig{ZMQEndpoint: "tcp://*:5600", ZMQTopic: "old", KVEventsReplayQueueSize: 7}))
	})

	DescribeTable("should reject an invalid config",
		func(value string, expected string) {
			Expect(apply(&KVCacheConfig{}, []string{value}, nil)).To(MatchError(ContainSubstring(expected)))
		},
		Entry("a field outside the field set", `{"endpont": "tcp://*:5557"}`, `--kv-events-config: json: unknown field "endpont"`), // spellchecker:disable-line
		Entry("a config the field set rejects", `{}`, "--kv-events-config: no endpoint"),
		Entry("a value that is not JSON", `endpoint=tcp://*:5557`, "--kv-events-config: invalid character"),
		Entry("two JSON values", `{} {}`, "more than one JSON value"),
	)

	It("should require a value for the flag", func() {
		Expect(apply(&KVCacheConfig{}, []string{}, nil)).To(MatchError(ContainSubstring("requires a JSON value")))
	})

	It("should leave the settings alone without a config", func() {
		kv := KVCacheConfig{ZMQEndpoint: "tcp://*:5557"}
		Expect(apply(&kv, nil, map[string]any{"other": 1})).To(Succeed())
		Expect(kv).To(Equal(KVCacheConfig{ZMQEndpoint: "tcp://*:5557"}))
	})

	It("should read and claim the config file key as a mapping or a JSON string", func() {
		raw := map[string]any{"other": 1, KVEventsConfigParam: map[string]any{
			"endpoint": "tcp://*:5600", "buffer_steps": 8}}
		var kv KVCacheConfig
		Expect(apply(&kv, nil, raw)).To(Succeed())
		Expect(kv.ZMQEndpoint).To(Equal("tcp://*:5600"))
		Expect(kv.KVEventsReplayQueueSize).To(Equal(8))
		Expect(raw).To(Equal(map[string]any{"other": 1}))

		raw = map[string]any{KVEventsConfigParam: `{"endpoint": "tcp://*:5601"}`}
		Expect(apply(&kv, nil, raw)).To(Succeed())
		Expect(kv.ZMQEndpoint).To(Equal("tcp://*:5601"))
		Expect(raw).To(BeEmpty())

		raw = map[string]any{KVEventsConfigParam: map[string]any{"endpont": "tcp://*:5600"}} // spellchecker:disable-line
		Expect(apply(&kv, nil, raw)).To(
			MatchError(ContainSubstring("config key kv-events-config: json: unknown field")))
	})

	It("should let the flag replace the config file key", func() {
		raw := map[string]any{KVEventsConfigParam: map[string]any{"endpoint": "tcp://*:5600"}}
		var kv KVCacheConfig
		Expect(apply(&kv, []string{`{"endpoint": "tcp://*:5601"}`}, raw)).To(Succeed())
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
