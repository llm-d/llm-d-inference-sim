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
	"encoding/json"
	"os"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
)

// createSimConfig runs the full parse-and-load path with this engine selected,
// the same way main does.
func createSimConfig(args []string) (*common.Configuration, error) {
	oldArgs := os.Args
	defer func() {
		os.Args = oldArgs
	}()
	os.Args = args

	return common.ParseCommandParamsAndLoadConfig(New())
}

// writeConfig writes body to a temporary YAML config file and returns its path.
// writeConfig writes a config file for one spec and returns its path.
func writeConfig(contents string) string {
	return common.WriteConfigFile(GinkgoT().TempDir(), contents)
}

var _ = Describe("Configuration", func() {
	It("should load this engine's own shipped config file", func() {
		config, err := createSimConfig([]string{"cmd", "--config", "../../../manifests/sglang-config.yaml"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Model).To(Equal("Qwen/Qwen2-VL-2B-Instruct"))
		Expect(config.MaxModelLen).To(Equal(2048))
		Expect(config.MaxNumSeqs).To(Equal(5))
		Expect(config.MaxWaitingQueueLength).To(Equal(1000))
		// A single LoRA slot is all ApplyDefaults claims; no adapter can occupy it.
		Expect(config.Lora.MaxLoras).To(Equal(1))
		Expect(config.Lora.LoraModules).To(BeEmpty())
		// Only the cache geometry the metrics describing it report; simulation
		// itself stays off.
		Expect(config.KVCache).To(Equal(common.KVCacheConfig{KVCacheSize: 16384, TokenBlockSize: 1}))
		Expect(config.KVCache.EnableKVCache).To(BeFalse())
		Expect(config.FakeMetrics).To(BeNil())
	})

	// The shared example names none of the three settings the engines name
	// themselves, so it must load under this engine as it does under any other.
	It("should load the engine-independent shipped config file", func() {
		config, err := createSimConfig([]string{"cmd", "--config", "../../../manifests/basic-config.yaml"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Port).To(Equal(8001))
		Expect(config.Model).To(Equal("Qwen/Qwen2-VL-2B-Instruct"))
		Expect(config.Seed).To(Equal(int64(100100100)))
	})

	// A key for a feature this engine does not implement and cannot yet spell is
	// left unclaimed, so the parser reports it by name.
	DescribeTable("should reject an unsupported configuration key",
		func(body string, expectedKeys ...string) {
			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
				"--config", writeConfig(body)})
			Expect(err).To(MatchError(ContainSubstring("the 'sglang' engine does not recognize")))
			for _, key := range expectedKeys {
				Expect(err.Error()).To(ContainSubstring(key))
			}
		},
		Entry("nested lora block", "lora:\n  max-loras: 2\n", "lora"),
		Entry("nested kvcache block", "kvcache:\n  enable-kvcache: true\n", "kvcache"),
		Entry("deeper flat kv-cache key", "block-size: 16\n", "block-size"),
		Entry("flat lora keys", "max-loras: 2\nlora-modules:\n- '{\"name\":\"lora1\",\"path\":\"/p\"}'\n",
			"lora-modules", "max-loras"),
		// Both are vLLM's spelling and neither has a flag under this engine, so a
		// config file must get the same answer the command line does. mm-encoder-only
		// in particular is not inert: it drops /v1/embeddings and changes which
		// dataset serves responses.
		Entry("enable-sleep-mode", "enable-sleep-mode: true\n", "enable-sleep-mode"),
		Entry("enable-reasoning-parser", "enable-reasoning-parser: true\n", "enable-reasoning-parser"),
		Entry("enable-prompt-token-ids", "enable-prompt-token-ids: true\n", "enable-prompt-token-ids"),
		Entry("mm-encoder-only", "mm-encoder-only: true\n", "mm-encoder-only"),
		Entry("encoder-cache-size", "encoder-cache-size: 4096\n", "encoder-cache-size"),
	)

	// The same settings on the command line, for the symmetry the report above is
	// there to keep: neither channel may quietly apply them.
	DescribeTable("should reject an unsupported flag",
		func(flag string) {
			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, flag})
			Expect(err).To(MatchError(ContainSubstring("unknown flag")))
		},
		Entry("enable-sleep-mode", "--enable-sleep-mode"),
		Entry("enable-reasoning-parser", "--enable-reasoning-parser"),
		Entry("enable-prompt-token-ids", "--enable-prompt-token-ids"),
		Entry("mm-encoder-only", "--mm-encoder-only"),
		Entry("encoder-cache-size", "--encoder-cache-size=4096"),
	)

	DescribeTable("should accept a claimed configuration key that asks for nothing",
		func(body string) {
			config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
				"--config", writeConfig(body)})
			Expect(err).NotTo(HaveOccurred())
			Expect(config.KVCache.EnableKVCache).To(BeFalse())
			Expect(config.FakeMetrics).To(BeNil())
		},
		Entry("enable-kvcache disabled", "enable-kvcache: false\n"),
		// A valueless key must leave the default rather than fail, matching how
		// unmarshaling a null into a bool behaves for the engines that read it.
		Entry("enable-kvcache with no value", "enable-kvcache:\n"),
		// Every setting commented out is a common real-world state, and fake
		// metrics suppress every real metric, so it must not turn them on.
		Entry("empty fake-metrics block", "fake-metrics:\n  # running-requests: 5\n"),
	)

	// Both the groups this engine does not own and the keys it names its own way
	// are left unclaimed, so the report covers them together.
	It("should reject a config file written for vLLM", func() {
		_, err := createSimConfig([]string{"cmd", "--config", "../../../manifests/vllm-config.yaml"})
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("lora-modules, max-cpu-loras, max-loras"))
		Expect(err.Error()).To(ContainSubstring("max-num-seqs"))
	})

	// Metrics are opt-in, matching sglang's own enable_metrics default.
	DescribeTable("should resolve the metrics toggle",
		func(enabled bool, args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.EnableMetrics).To(Equal(enabled))
		},
		Entry("off by default", false),
		Entry("on by the flag", true, "--enable-metrics"),
		Entry("on by an explicit value", true, "--enable-metrics=true"),
		Entry("off by an explicit value", false, "--enable-metrics=false"),
		Entry("off by the no- form", false, "--no-enable-metrics"),
	)

	DescribeTable("should resolve the strict toggle",
		func(enabled bool, args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.StrictRequestValidation).To(Equal(enabled))
		},
		Entry("off by default", false),
		Entry("on by the flag", true, "--strict"),
		Entry("off by the no- form", false, "--no-strict"),
	)

	DescribeTable("should resolve the metrics toggle from a config file",
		func(enabled bool, body string, args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName,
				"--config", writeConfig(body)}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.EnableMetrics).To(Equal(enabled))
		},
		Entry("enabled by the file", true, "enable-metrics: true\n"),
		Entry("disabled by the file", false, "enable-metrics: false\n"),
		// A valueless key leaves the default, the way unmarshaling a null into a
		// bool does.
		Entry("left at the default by a valueless key", false, "enable-metrics:\n"),
		// The flag is registered after the file has been read, so it overrides.
		Entry("overridden by the flag", false, "enable-metrics: true\n", "--no-enable-metrics"),
	)

	DescribeTable("should resolve the request header overrides",
		func(expected bool, env, contents string, flags ...string) {
			GinkgoT().Setenv("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES", env)
			args := append([]string{"cmd", "--model", "m", "--config", writeConfig(contents)}, flags...)
			config, err := createSimConfig(args)
			Expect(err).NotTo(HaveOccurred())
			Expect(config.EnableRequestHeaderOverrides).To(Equal(expected))
		},
		Entry("off by default", false, "", ""),
		Entry("on by the environment variable", true, "1", ""),
		Entry("on by another spelling SGLang takes", true, "Yes", ""),
		Entry("on by the config file", true, "", "enable-request-header-overrides: true\n"),
		Entry("on by the flag", true, "", "", "--enable-request-header-overrides"),
		Entry("off by the environment variable over the file", false, "off", "enable-request-header-overrides: true\n"),
		Entry("off by the flag over the environment variable", false, "1", "", "--enable-request-header-overrides=false"),
	)

	It("should reject an environment variable for the request header overrides that is not a boolean", func() {
		GinkgoT().Setenv("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES", "maybe")
		_, err := createSimConfig([]string{"cmd", "--model", "m"})
		Expect(err).To(MatchError(ContainSubstring("SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES")))
	})

	It("should reject a non-boolean metrics toggle in a config file", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--config", writeConfig("enable-metrics: yes please\n")})
		Expect(err).To(MatchError(ContainSubstring("enable-metrics must be a boolean")))
	})

	DescribeTable("should resolve the request tracing settings",
		func(enabled bool, endpoint, body string, args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName,
				"--config", writeConfig(body)}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.EnableTrace).To(Equal(enabled))
			Expect(config.OTLPTracesEndpoint).To(Equal(endpoint))
		},
		Entry("off by default", false, "localhost:4317", ""),
		Entry("on by the flag", true, "localhost:4317", "", "--enable-trace"),
		Entry("off with only an endpoint", false, "http://otel-collector:4317", "",
			"--otlp-traces-endpoint", "http://otel-collector:4317"),
		Entry("from the file", true, "from-yaml:4317", "enable-trace: true\notlp-traces-endpoint: from-yaml:4317\n"),
		Entry("overridden by the flags", false, "from-flag:4317", "enable-trace: true\notlp-traces-endpoint: from-yaml:4317\n",
			"--no-enable-trace", "--otlp-traces-endpoint", "from-flag:4317"),
	)

	DescribeTable("should parse fake metrics",
		func(flagValue string, body string) {
			args := []string{"cmd", "--model", common.TestModelName, "--enable-metrics"}
			if flagValue != "" {
				args = append(args, "--fake-metrics", flagValue)
			}
			if body != "" {
				args = append(args, "--config", writeConfig(body))
			}

			config, err := createSimConfig(args)
			Expect(err).NotTo(HaveOccurred())

			fake, ok := config.FakeMetrics.(*SGLangFakeMetrics)
			Expect(ok).To(BeTrue())
			Expect(fake.RunningRequests.FixedValue).To(Equal(float64(16)))
			Expect(fake.QueuedRequests.IsFunction).To(BeTrue())
			Expect(fake.QueuedRequests.Function.Name).To(Equal(common.OscillateFuncName))
			Expect(*fake.NumRequestsTotal.Streaming).To(Equal(int64(412)))
			Expect(*fake.NumRequestsTotal.NonStreaming).To(Equal(int64(1038)))
			Expect(fake.QueueTimeBucketValues).To(Equal([]int{0, 2, 3}))
			Expect(fake.TTFTBucketValues.Streaming).To(Equal([]int{5, 3, 2}))
			Expect(fake.TTFTBucketValues.NonStreaming).To(Equal([]int{0, 0, 1}))
		},
		Entry("from the flag",
			`{"running-requests":16,"queue-requests":"oscillate:0:10:5s",`+
				`"num-requests-total":{"streaming":412,"non-streaming":1038},`+
				`"queue-time-buckets-values":[0,2,3],`+
				`"ttft-buckets-values":{"streaming":[5,3,2],"non-streaming":[0,0,1]}}`, ""),
		Entry("from a config file", "",
			"fake-metrics:\n"+
				"  running-requests: 16\n"+
				"  queue-requests: oscillate:0:10:5s\n"+
				"  num-requests-total:\n"+
				"    streaming: 412\n"+
				"    non-streaming: 1038\n"+
				"  queue-time-buckets-values: [0, 2, 3]\n"+
				"  ttft-buckets-values:\n"+
				"    streaming: [5, 3, 2]\n"+
				"    non-streaming: [0, 0, 1]\n"),
	)

	// The flag replaces the whole struct rather than merging into a
	// file-configured one, so the file's own metrics do not survive it.
	It("should let the fake-metrics flag supersede the config file", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-metrics",
			"--config", writeConfig("fake-metrics:\n  queue-requests: 30\n"),
			"--fake-metrics", `{"running-requests":16}`})
		Expect(err).NotTo(HaveOccurred())

		fake, ok := config.FakeMetrics.(*SGLangFakeMetrics)
		Expect(ok).To(BeTrue())
		Expect(fake.RunningRequests.FixedValue).To(Equal(float64(16)))
		Expect(fake.QueuedRequests).To(BeNil())
	})

	It("should reject a malformed fake-metrics flag", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--fake-metrics", `{"running-requests":`})
		Expect(err).To(HaveOccurred())
	})

	DescribeTable("should reject a valueless fake-metrics flag",
		func(args ...string) {
			_, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName}, args...))
			Expect(err).To(MatchError(ContainSubstring("--fake-metrics requires a JSON value")))
		},
		Entry("on its own", "--fake-metrics"),
		Entry("followed by another flag", "--fake-metrics", "--enable-metrics"),
		Entry("with an empty value", "--fake-metrics", ""),
	)

	DescribeTable("should set the fake-metrics refresh interval",
		func(expected time.Duration, args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName, "--enable-metrics",
				"--fake-metrics", `{"running-requests":16}`}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.FakeMetricsRefreshInterval).To(Equal(expected))
		},
		Entry("from its default", 100*time.Millisecond),
		Entry("from the flag", 2*time.Second, "--fake-metrics-refresh-interval", "2s"),
	)

	It("should let the fake-metrics-refresh-interval flag supersede the config file", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-metrics",
			"--config", writeConfig("fake-metrics-refresh-interval: 2s\n"),
			"--fake-metrics", `{"running-requests":16}`,
			"--fake-metrics-refresh-interval", "500ms"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.FakeMetricsRefreshInterval).To(Equal(500 * time.Millisecond))
	})

	It("should read the fake-metrics refresh interval from a config file", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-metrics",
			"--config", writeConfig("fake-metrics-refresh-interval: 2s\nfake-metrics:\n  running-requests: 16\n")})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.FakeMetricsRefreshInterval).To(Equal(2 * time.Second))
	})

	It("should reject a non-positive fake-metrics refresh interval", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-metrics",
			"--fake-metrics", `{"running-requests":16}`, "--fake-metrics-refresh-interval", "-20s"})
		Expect(err).To(MatchError(ContainSubstring("fake metrics refresh interval must be positive")))
	})

	DescribeTable("should accept a flag it can honor for a feature it lacks",
		func(args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.KVCache.EnableKVCache).To(BeFalse())
			Expect(config.FakeMetrics).To(BeNil())
		},
		// Written with "=" or as the negative spelling, since pflag gives a bool
		// flag a NoOptDefVal: in the separate-argument form the value is a
		// positional and the flag is true.
		Entry("enable-kvcache set to false", "--enable-kvcache=false"),
		Entry("enable-kvcache turned off by its no- form", "--no-enable-kvcache"),
		Entry("no flag at all"),
	)

	DescribeTable("should enable the KV cache with sglang's page size",
		func(pageSize int, args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.KVCache.EnableKVCache).To(BeTrue())
			Expect(config.KVCache.TokenBlockSize).To(Equal(pageSize))
			Expect(config.KVCache.KVCacheSize).To(Equal(16384))
		},
		Entry("default page size", 1, "--enable-kvcache"),
		Entry("page-size flag", 32, "--enable-kvcache", "--page-size", "32"),
		Entry("explicit enable value", 1, "--enable-kvcache=true", "--page-size=1"),
	)

	It("should read the page size from a config file", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--config", writeConfig("enable-kvcache: true\npage-size: 64\n")})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.EnableKVCache).To(BeTrue())
		Expect(config.KVCache.TokenBlockSize).To(Equal(64))
	})

	It("should reject a page size of 0 with the KV cache enabled", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--enable-kvcache", "--page-size", "0"})
		Expect(err).To(MatchError(ContainSubstring("page size must be at least 1")))
	})

	// LoRA is spelled differently by every engine, so this one registers no LoRA
	// flag rather than borrowing vLLM's names to reject them.
	It("should not register a LoRA flag", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--max-loras", "2"})
		Expect(err).To(MatchError(ContainSubstring("unknown flag")))
	})

	// The KV-cache transfer durations of a disaggregated P/D deployment are core:
	// the latency model applies them whichever engine runs, so the flags exist
	// here even though this engine simulates no KV cache of its own.
	It("should accept the KV-cache transfer latencies", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--kv-cache-transfer-latency", "70ms", "--kv-cache-transfer-latency-std-dev", "20ms",
			"--kv-cache-transfer-time-per-token", "5ms", "--kv-cache-transfer-time-std-dev", "1ms"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Latencies.KVCacheTransferLatency).To(Equal(70 * time.Millisecond))
		Expect(config.Latencies.KVCacheTransferLatencyStdDev).To(Equal(20 * time.Millisecond))
		Expect(config.Latencies.KVCacheTransferTimePerToken).To(Equal(5 * time.Millisecond))
		Expect(config.Latencies.KVCacheTransferTimeStdDev).To(Equal(time.Millisecond))
	})

	It("should validate the KV-cache transfer latencies", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--kv-cache-transfer-latency", "70ms", "--kv-cache-transfer-latency-std-dev", "35ms"})
		Expect(err).To(MatchError(ContainSubstring(
			"kv-cache transfer standard deviation cannot be more than 30% of kv-cache transfer")))
	})
})

var _ = Describe("Setting names", func() {
	// sglang's own names for the three core fields each engine names for itself.
	// This engine registers these flags, so a command line written for a
	// different engine must fail rather than be honored here.
	DescribeTable("should accept a setting under sglang's own flag",
		func(flag string, read func(*common.Configuration) int) {
			config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, flag, "8"})
			Expect(err).NotTo(HaveOccurred())
			Expect(read(config)).To(Equal(8))
		},
		Entry("context-length", "--context-length",
			func(c *common.Configuration) int { return c.MaxModelLen }),
		Entry("max-running-requests", "--max-running-requests",
			func(c *common.Configuration) int { return c.MaxNumSeqs }),
		Entry("max-queued-requests", "--max-queued-requests",
			func(c *common.Configuration) int { return c.MaxWaitingQueueLength }),
	)

	DescribeTable("should not register another engine's name for the setting",
		func(flag string) {
			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, flag, "4"})
			Expect(err).To(MatchError(ContainSubstring("unknown flag")))
		},
		Entry("max-model-len", "--max-model-len"),
		Entry("max-num-seqs", "--max-num-seqs"),
		Entry("max-waiting-queue-length", "--max-waiting-queue-length"),
		Entry("block-size", "--block-size"),
	)

	It("should read those settings from a config file under sglang's keys", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(
			"model: " + common.TestModelName + "\ncontext-length: 512\n" +
				"max-running-requests: 4\nmax-queued-requests: 2\n")})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.MaxModelLen).To(Equal(512))
		Expect(config.MaxNumSeqs).To(Equal(4))
		Expect(config.MaxWaitingQueueLength).To(Equal(2))
	})

	// /admin/config and the startup log report these under the same names, so
	// what a reader sees is what they would pass back on the command line.
	It("should report the settings under sglang's names for external display", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--context-length", "512"})
		Expect(err).NotTo(HaveOccurred())

		body, err := config.MarshalCleaned()
		Expect(err).NotTo(HaveOccurred())
		var shown map[string]any
		Expect(json.Unmarshal(body, &shown)).To(Succeed())

		Expect(shown).To(HaveKeyWithValue("context-length", BeEquivalentTo(512)))
		Expect(shown).NotTo(HaveKey("max-model-len"))
	})

	It("should take the publisher settings from --kv-events-config as sglang does", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-kvcache",
			"--kv-events-config", `{"publisher": "zmq", "endpoint": "tcp://*:5570", "bind": true, "topic": "kv@static"}`})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://*:5570"))
		Expect(config.KVCache.ZMQTopic).To(Equal("kv@static"))

		config, err = createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-kvcache",
			"--kv-events-config", `{"endpoint": "tcp://*:5570"}`})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(BeEmpty(), "sglang's default publisher is null")
	})

	It("should read kv-events-config from a config file", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(
			"model: " + common.TestModelName + "\nenable-kvcache: true\n" +
				`kv-events-config: '{"publisher": "zmq", "endpoint": "tcp://*:5571"}'` + "\n")})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://*:5571"))
	})

	DescribeTable("should map sglang's KV-events config onto the publisher settings",
		func(value string, expected common.KVCacheConfig) {
			// Set to values no default matches, so each entry shows what it changed.
			kv := common.KVCacheConfig{ZMQEndpoint: "tcp://127.0.0.1:5557", ZMQTopic: "old",
				KVEventsReplayEndpoint: "tcp://*:6000", KVEventsReplayQueueSize: 1024}
			Expect(common.ApplyKVEventsConfig(&kv, []string{value}, nil, newKVEventsConfig())).To(Succeed())
			Expect(kv).To(Equal(expected))
		},
		Entry("the default null publisher", `{"endpoint": "tcp://*:5557"}`,
			common.KVCacheConfig{ZMQTopic: "old", KVEventsReplayQueueSize: 1024}),
		Entry("the zmq publisher and sglang's own fields", `{"publisher": "zmq", "endpoint": "tcp://10.0.0.2:5557", `+
			`"bind": false, "format": "default", "topic": "t", "replay_endpoint": null}`,
			common.KVCacheConfig{ZMQEndpoint: "tcp://10.0.0.2:5557", ZMQTopic: "t", KVEventsReplayQueueSize: 10000}),
	)

	DescribeTable("should reject an invalid --kv-events-config",
		func(value string, expected string) {
			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--kv-events-config", value})
			Expect(err).To(MatchError(ContainSubstring(expected)))
		},
		Entry("vLLM's enable_kv_cache_events", `{"enable_kv_cache_events": true}`, `unknown field "enable_kv_cache_events"`),
		Entry("an unknown publisher", `{"publisher": "kafka"}`, "publisher must be"),
		Entry("the Dynamo format", `{"publisher": "zmq", "format": "dynamo"}`, `format "dynamo" is not supported`),
		Entry("bind on a dialed endpoint", `{"publisher": "zmq", "endpoint": "tcp://127.0.0.1:5557", "bind": true}`,
			"bind is true, but the publisher dials tcp://127.0.0.1:5557"),
		Entry("no bind on a wildcard endpoint", `{"publisher": "zmq", "bind": false}`,
			"bind is false, but the publisher binds tcp://*:5557"),
		Entry("a zero buffer_steps", `{"publisher": "zmq", "buffer_steps": 0}`, "buffer_steps must be at least 1"),
		Entry("an empty endpoint", `{"publisher": "zmq", "endpoint": ""}`, "endpoint must not be empty"),
	)

	It("should apply the last of repeated --kv-events-config flags, as sglang does", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-kvcache",
			"--kv-events-config", `{"publisher": "null"}`, `--kv-events-config={"publisher": "zmq", "endpoint": "tcp://*:5570"}`})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://*:5570"))
	})
})
