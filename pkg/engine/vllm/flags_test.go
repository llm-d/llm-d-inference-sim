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
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"time"

	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/metrics"
)

// writeConfig writes a config file for one spec and returns its path.
func writeConfig(contents string) string {
	return common.WriteConfigFile(GinkgoT().TempDir(), contents)
}

func createSimConfig(args []string) (*common.Configuration, error) {
	oldArgs := os.Args
	defer func() {
		os.Args = oldArgs
	}()
	os.Args = args

	eng := New()
	return common.ParseCommandParamsAndLoadConfig(eng)
}

// defaultConfig returns a Configuration carrying common's defaults plus this
// engine's own, the same pairing ParseCommandParamsAndLoadConfig starts from.
func defaultConfig() *common.Configuration {
	c := common.NewConfig()
	New().ApplyDefaults(c)
	return c
}

// deprecatedWarning is the startup warning about the given settings.
func deprecatedWarning(keys string) []string {
	return []string{"Deprecated settings in use: " + keys + ". Use kv-events-config instead."}
}

func createConfigWithModel(model string, servedModelNames []string) *common.Configuration {
	c := defaultConfig()
	// KV cache is disabled by default, and a disabled cache reports its
	// sizing/hashing/eventing fields as all-zero; tests that enable it
	// restore defaultConfig().KVCache explicitly.
	c.KVCache = common.KVCacheConfig{}

	c.Model = model
	if len(servedModelNames) > 0 {
		c.ServedModelNames = servedModelNames
	} else {
		c.ServedModelNames = []string{c.Model}
	}

	c.DisplayModelName = c.ServedModelNames[0]

	// A parsed configuration carries the names this engine gave the fields it
	// names itself, so an expected one has to state them too.
	c.NameField(common.FieldContextWindow, "max-model-len")
	c.NameField(common.FieldConcurrency, "max-num-seqs")
	c.NameField(common.FieldQueueLength, "max-waiting-queue-length")

	return c
}

func createDefaultConfig(model string, servedModelNames []string) *common.Configuration {
	c := createConfigWithModel(model, servedModelNames)

	c.MaxNumSeqs = 5
	c.Lora.MaxLoras = 2
	c.Lora.MaxCPULoras = 5
	c.Latencies.TimeToFirstToken = 2000 * time.Millisecond
	c.Latencies.InterTokenLatency = 1000 * time.Millisecond
	c.Latencies.KVCacheTransferLatency = 100 * time.Millisecond
	c.Seed = 100100100
	c.Lora.LoraModules = []common.LoraModule{}
	return c
}

type testCase struct {
	name           string
	args           []string
	expectedError  string
	expectedConfig *common.Configuration
}

var _ = Describe("Simulator configuration", func() {
	//nolint:prealloc
	tests := make([]testCase, 0)

	// Simple config with a few parameters
	c := createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	test := testCase{
		name:           "simple",
		args:           []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--seed", "100"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.StrictRequestValidation = true
	test = testCase{
		name:           "strict request validation",
		args:           []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--seed", "100", "--strict"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.MaxNumBatchedTokens = 2048
	c.StepTimes = common.StepTimes{{Tokens: 1, Time: 16 * time.Millisecond}, {Tokens: 2048, Time: 190 * time.Millisecond}}
	test = testCase{
		name: "engine steps",
		args: []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--seed", "100",
			"--max-num-batched-tokens", "2048", "--step-times", "1=16ms,2048=190ms"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config.yaml file
	c = createDefaultConfig(common.QwenModelName, []string{"model1", "model2"})
	c.Port = 8001
	c.Lora.LoraModules = []common.LoraModule{{Name: "lora1", Path: "/path/to/lora1"}, {Name: "lora2", Path: "/path/to/lora2"}}
	test = testCase{
		name:           "config file",
		args:           []string{"cmd", "--config", "../../../manifests/vllm-config.yaml"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config.yaml file plus command line args
	c = createDefaultConfig(common.TestModelName, []string{"alias1", "alias2"})
	c.Port = 8002
	c.Seed = 100
	c.Lora.LoraModules = []common.LoraModule{{Name: "lora3", Path: "/path/to/lora3"}, {Name: "lora4", Path: "/path/to/lora4"}}
	c.KVCache = defaultConfig().KVCache
	c.KVCache.EnableKVCache = true
	c.KVCache.EventBatchSize = 5
	test = testCase{
		name: "config file with command line args",
		args: []string{"cmd", "--model", common.TestModelName, "--config", "../../../manifests/vllm-config.yaml", "--port", "8002",
			"--served-model-name", "alias1", "alias2", "--seed", "100",
			"--lora-modules", "{\"name\":\"lora3\",\"path\":\"/path/to/lora3\"}", "{\"name\":\"lora4\",\"path\":\"/path/to/lora4\"}",
			"--enable-kvcache", "--event-batch-size", "5",
		},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config.yaml file plus command line args with different format
	c = createDefaultConfig(common.TestModelName, nil)
	c.Port = 8002
	c.Lora.LoraModules = []common.LoraModule{{Name: "lora3", Path: "/path/to/lora3"}}
	test = testCase{
		name: "config file with command line args with different format",
		args: []string{"cmd", "--model", common.TestModelName, "--config", "../../../manifests/vllm-config.yaml", "--port", "8002",
			"--served-model-name",
			"--lora-modules={\"name\":\"lora3\",\"path\":\"/path/to/lora3\"}",
		},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config.yaml file plus command line args with empty string
	c = createDefaultConfig(common.TestModelName, nil)
	c.Port = 8002
	c.Lora.LoraModules = []common.LoraModule{{Name: "lora3", Path: "/path/to/lora3"}}
	test = testCase{
		name: "config file with command line args with empty string",
		args: []string{"cmd", "--model", common.TestModelName, "--config", "../../../manifests/vllm-config.yaml", "--port", "8002",
			"--served-model-name", "",
			"--lora-modules", "{\"name\":\"lora3\",\"path\":\"/path/to/lora3\"}",
		},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config.yaml file plus command line args with empty string for loras
	c = createDefaultConfig(common.QwenModelName, []string{"model1", "model2"})
	c.Port = 8001
	test = testCase{
		name:           "config file with command line args with empty string for loras",
		args:           []string{"cmd", "--config", "../../../manifests/vllm-config.yaml", "--lora-modules", ""},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config.yaml file plus command line args with empty parameter for loras
	c = createDefaultConfig(common.QwenModelName, []string{"model1", "model2"})
	c.Port = 8001
	test = testCase{
		name:           "config file with command line args with empty parameter for loras",
		args:           []string{"cmd", "--config", "../../../manifests/vllm-config.yaml", "--lora-modules"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config_with_duration_latency.yaml file plus command line args with empty parameter for loras
	c = createDefaultConfig(common.QwenModelName, []string{"model1", "model2"})
	c.Port = 8001
	c.Latencies.TimeToFirstToken = 4 * time.Second
	c.Latencies.InterTokenLatency = 2 * time.Second
	c.Latencies.KVCacheTransferLatency = time.Second
	test = testCase{
		name:           "config file with command line args with empty parameter for loras",
		args:           []string{"cmd", "--config", "../../../manifests/vllm-config-with-duration-latency.yaml", "--lora-modules"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from basic-config.yaml file plus command line args with time to copy cache
	c = createDefaultConfig(common.QwenModelName, nil)
	c.Port = 8001
	// basic config file does not contain properties related to lora
	c.Lora.MaxLoras = 1
	c.Lora.MaxCPULoras = 1
	c.Latencies.KVCacheTransferLatency = 50 * time.Millisecond
	test = testCase{
		name:           "basic config file with command line args with time to transfer kv-cache",
		args:           []string{"cmd", "--config", "../../../manifests/basic-config.yaml", "--kv-cache-transfer-latency", "50ms"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config with a KV lease
	c = createDefaultConfig(common.QwenModelName, nil)
	c.Port = 8001
	c.Lora.MaxLoras = 1
	c.Lora.MaxCPULoras = 1
	c.KVLeaseDuration = 30 * time.Second
	c.KVLeaseExpiredPolicy = common.KVLeaseExpiredPolicyCorrupt
	test = testCase{
		name: "basic config file with a KV lease",
		args: []string{"cmd", "--config", "../../../manifests/basic-config.yaml",
			"--kv-lease-duration", "30s",
			"--kv-lease-expired-policy", "corrupt",
		},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config with image generation latencies
	c = createDefaultConfig(common.QwenModelName, nil)
	c.Port = 8001
	c.Lora.MaxLoras = 1
	c.Lora.MaxCPULoras = 1
	c.Latencies.TimeToGenerateImage = 500 * time.Millisecond
	c.Latencies.TimeToGenerateImageStdDev = 50 * time.Millisecond
	test = testCase{
		name: "basic config file with image generation latencies",
		args: []string{"cmd", "--config", "../../../manifests/basic-config.yaml",
			"--time-to-generate-image", "500ms",
			"--time-to-generate-image-std-dev", "50ms",
		},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Config from config_with_fake.yaml file
	c = createDefaultConfig(common.QwenModelName, nil)
	c.FakeMetrics = &VLLMFakeMetrics{
		RunningRequests: &common.FakeMetricWithFunction{FixedValue: 16},
		WaitingRequests: &common.FakeMetricWithFunction{
			FixedValue: 0,
			IsFunction: true,
			Function: &common.FunctionInfo{
				Name:   common.OscillateFuncName,
				Start:  0,
				End:    5,
				Period: time.Second,
			},
		},
		KVCacheUsagePercentage: &common.FakeMetricWithFunction{FixedValue: 0.3},
		LoraMetrics: []common.LorasMetrics{
			{RunningLoras: "lora1,lora2", WaitingLoras: "lora3", Timestamp: 1257894567},
			{RunningLoras: "lora1,lora3", WaitingLoras: "", Timestamp: 1257894569},
		},
		LorasString: []string{
			"{\"running\":\"lora1,lora2\",\"waiting\":\"lora3\",\"timestamp\":1257894567}",
			"{\"running\":\"lora1,lora3\",\"waiting\":\"\",\"timestamp\":1257894569}",
		},
		TTFTBucketValues:           []int{10, 20, 30, 10},
		TPOTBucketValues:           []int{0, 0, 10, 20, 30},
		RequestPromptTokens:        []int{10, 20, 30, 15},
		RequestGenerationTokens:    []int{50, 60, 40},
		RequestParamsMaxTokens:     []int{128, 256, 512},
		RequestMaxGenerationTokens: []int{0, 0, 10, 20},
		RequestSuccessTotal: map[string]int64{
			common.StopFinishReason:           20,
			common.LengthFinishReason:         0,
			common.ToolsFinishReason:          0,
			common.RemoteDecodeFinishReason:   0,
			common.CacheThresholdFinishReason: 0,
			common.AbortFinishReason:          0,
		},
	}
	test = testCase{
		name:           "config with fake metrics file",
		args:           []string{"cmd", "--config", "../../../manifests/vllm-config-with-fake.yaml"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Fake metrics from command line
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.FakeMetrics = &VLLMFakeMetrics{
		RunningRequests: &common.FakeMetricWithFunction{
			FixedValue: 0,
			IsFunction: true,
			Function: &common.FunctionInfo{
				Name:   common.RampFuncName,
				Start:  10,
				End:    35,
				Period: 10 * time.Second,
			},
		},
		WaitingRequests:        &common.FakeMetricWithFunction{FixedValue: 30},
		KVCacheUsagePercentage: &common.FakeMetricWithFunction{FixedValue: 0.4},
		LoraMetrics: []common.LorasMetrics{
			{RunningLoras: "lora4,lora2", WaitingLoras: "lora3", Timestamp: 1257894567},
			{RunningLoras: "lora4,lora3", WaitingLoras: "", Timestamp: 1257894569},
		},
		LorasString: nil,
	}
	test = testCase{
		name: "metrics from command line",
		args: []string{"cmd", "--model", common.TestModelName, "--seed", "100",
			"--fake-metrics",
			"{\"running-requests\":\"ramp:10:35:10s\",\"waiting-requests\":30,\"kv-cache-usage\":0.4,\"loras\":[{\"running\":\"lora4,lora2\",\"waiting\":\"lora3\",\"timestamp\":1257894567},{\"running\":\"lora4,lora3\",\"waiting\":\"\",\"timestamp\":1257894569}]}",
		},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// Fake metrics from both the config file and command line
	c = createDefaultConfig(common.QwenModelName, nil)
	c.FakeMetrics = &VLLMFakeMetrics{
		RunningRequests:        &common.FakeMetricWithFunction{FixedValue: 10},
		WaitingRequests:        &common.FakeMetricWithFunction{FixedValue: 30},
		KVCacheUsagePercentage: &common.FakeMetricWithFunction{FixedValue: 0.4},
		LoraMetrics: []common.LorasMetrics{
			{RunningLoras: "lora4,lora2", WaitingLoras: "lora3", Timestamp: 1257894567},
			{RunningLoras: "lora4,lora3", WaitingLoras: "", Timestamp: 1257894569},
		},
		LorasString: nil,
	}
	test = testCase{
		name: "metrics from config file and command line",
		args: []string{"cmd", "--config", "../../../manifests/vllm-config-with-fake.yaml",
			"--fake-metrics",
			"{\"running-requests\":10,\"waiting-requests\":30,\"kv-cache-usage\":0.4,\"loras\":[{\"running\":\"lora4,lora2\",\"waiting\":\"lora3\",\"timestamp\":1257894567},{\"running\":\"lora4,lora3\",\"waiting\":\"\",\"timestamp\":1257894569}]}",
		},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// max-request-body-size-mb set to exactly 1 MB (lower boundary)
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.MaxRequestBodySizeMB = 1
	test = testCase{
		name:           "valid max-request-body-size-mb (1 MB boundary)",
		args:           []string{"cmd", "--model", common.TestModelName, "--seed", "100", "--max-request-body-size-mb", "1"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// kv-events-replay-endpoint set via CLI flag
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.KVCache = defaultConfig().KVCache
	c.KVCache.EnableKVCache = true
	c.KVCache.KVEventsReplayEndpoint = "tcp://*:5558"
	c.Warnings = deprecatedWarning("kv-events-replay-endpoint")
	test = testCase{
		name: "kv-events-replay-endpoint via CLI",
		args: []string{"cmd", "--model", common.TestModelName, "--seed", "100", "--enable-kvcache",
			"--kv-events-replay-endpoint", "tcp://*:5558"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// kv-events-replay-endpoint not set — defaults to empty (disabled)
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	test = testCase{
		name:           "kv-events-replay-endpoint disabled by default",
		args:           []string{"cmd", "--model", common.TestModelName, "--seed", "100"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// kv-cache-only flags without --enable-kvcache are inert: the whole
	// KVCache block reports all-zero rather than the flag values.
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.Warnings = deprecatedWarning("zmq-endpoint")
	test = testCase{
		name: "kv-cache flags without --enable-kvcache report an all-zero KVCache block",
		args: []string{"cmd", "--model", common.TestModelName, "--seed", "100",
			"--kv-cache-size", "2048", "--block-size", "32", "--zmq-endpoint", "tcp://127.0.0.1:5559",
			"--event-batch-size", "8"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// tensor-parallel-size is accepted for vLLM command line compatibility and ignored:
	// it has no Configuration field, so the resulting config is unaffected.
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	test = testCase{
		name:           "tensor-parallel-size",
		args:           []string{"cmd", "--model", common.TestModelName, "--seed", "100", "--tensor-parallel-size", "2"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// zmq-endpoint and kv-events-replay-endpoint ports far enough apart that
	// they don't collide even once each rank's offset (0..data-parallel-size-1) is applied
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.DPSize = 3
	c.KVCache = defaultConfig().KVCache
	c.KVCache.EnableKVCache = true
	c.KVCache.ZMQEndpoint = "tcp://127.0.0.1:5557"
	c.KVCache.KVEventsReplayEndpoint = "tcp://*:5600"
	c.Warnings = deprecatedWarning("zmq-endpoint, kv-events-replay-endpoint")
	test = testCase{
		name: "zmq-endpoint and kv-events-replay-endpoint ports don't collide with data-parallel-size",
		args: []string{"cmd", "--model", common.TestModelName, "--seed", "100", "--data-parallel-size", "3",
			"--enable-kvcache", "--zmq-endpoint", "tcp://127.0.0.1:5557", "--kv-events-replay-endpoint", "tcp://*:5600"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	// data-parallel-rank is set to a single fixed value for this process, but the
	// collision check still spans the full data-parallel-size range: the other
	// ranks of the cluster are still out there running with their own fixed rank
	// and the same base endpoints, so the check is unaffected by data-parallel-rank
	// being set here. These ports (range [5557,5559] vs [5600,5602]) don't collide
	// either way.
	c = createConfigWithModel(common.TestModelName, nil)
	c.Lora.MaxCPULoras = 1
	c.Seed = 100
	c.DPSize = 3
	c.Rank = 2
	c.KVCache = defaultConfig().KVCache
	c.KVCache.EnableKVCache = true
	c.KVCache.ZMQEndpoint = "tcp://127.0.0.1:5557"
	c.KVCache.KVEventsReplayEndpoint = "tcp://*:5600"
	c.Warnings = deprecatedWarning("zmq-endpoint, kv-events-replay-endpoint")
	test = testCase{
		name: "zmq-endpoint and kv-events-replay-endpoint ports don't collide when data-parallel-rank is set",
		args: []string{"cmd", "--model", common.TestModelName, "--seed", "100", "--data-parallel-size", "3",
			"--data-parallel-rank", "2", "--enable-kvcache",
			"--zmq-endpoint", "tcp://127.0.0.1:5557", "--kv-events-replay-endpoint", "tcp://*:5600"},
		expectedConfig: c,
	}
	tests = append(tests, test)

	for _, test := range tests {
		When(test.name, func() {
			It("should create correct configuration", func() {
				config, err := createSimConfig(test.args)
				Expect(err).NotTo(HaveOccurred())
				Expect(config).To(Equal(test.expectedConfig))
			})
		})
	}

	// Invalid configurations
	invalidTests := []testCase{
		{
			name:          "invalid model",
			args:          []string{"cmd", "--model", "", "--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "model parameter is empty",
		},
		{
			name:          "invalid port",
			args:          []string{"cmd", "--port", "-50", "--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid port",
		},
		{
			name:          "invalid port above the valid range",
			args:          []string{"cmd", "--port", "65536", "--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid port",
		},
		{
			name: "port too high for data parallel size",
			args: []string{"cmd", "--port", "65530", "--data-parallel-size", "8",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "too high for data parallel size",
		},
		{
			name:          "invalid max-loras",
			args:          []string{"cmd", "--max-loras", "15", "--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max CPU LoRAs cannot be less than max LoRAs",
		},
		{
			name:          "invalid mode",
			args:          []string{"cmd", "--mode", "hello", "--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid mode ",
		},
		{
			name: "invalid lora",
			args: []string{"cmd", "--config", "../../../manifests/vllm-config.yaml",
				"--lora-modules", "{\"path\":\"/path/to/lora15\"}"},
			expectedError: "empty LoRA name",
		},
		{
			name: "lora named after a served model",
			args: []string{"cmd", "--config", "../../../manifests/vllm-config.yaml",
				"--lora-modules", "{\"name\":\"model2\",\"path\":\"/path/to/lora\"}"},
			expectedError: "LoRA 'model2' conflicts with a served model name",
		},
		{
			name:          "invalid max-model-len",
			args:          []string{"cmd", "--max-model-len", "0", "--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max model len cannot be less than 1",
		},
		{
			name:          "invalid tool-call-not-required-param-probability",
			args:          []string{"cmd", "--tool-call-not-required-param-probability", "-10", "--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "ToolCallNotRequiredParamProbability should be between 0 and 100",
		},
		{
			name: "invalid max-tool-call-number-param",
			args: []string{"cmd", "--max-tool-call-number-param", "-10", "--min-tool-call-number-param", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "MaxToolCallNumberParam cannot be less than MinToolCallNumberParam",
		},
		{
			name: "invalid max-tool-call-integer-param",
			args: []string{"cmd", "--max-tool-call-integer-param", "-10", "--min-tool-call-integer-param", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "MaxToolCallIntegerParam cannot be less than MinToolCallIntegerParam",
		},
		{
			name: "invalid max-tool-call-array-param-length",
			args: []string{"cmd", "--max-tool-call-array-param-length", "-10", "--min-tool-call-array-param-length", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "MaxToolCallArrayParamLength cannot be less than MinToolCallArrayParamLength",
		},
		{
			name: "invalid tool-call-not-required-param-probability",
			args: []string{"cmd", "--tool-call-not-required-param-probability", "-10",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "ToolCallNotRequiredParamProbability should be between 0 and 100",
		},
		{
			name: "invalid object-tool-call-not-required-field-probability",
			args: []string{"cmd", "--object-tool-call-not-required-field-probability", "1210",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "ObjectToolCallNotRequiredParamProbability should be between 0 and 100",
		},
		{
			name: "invalid tool-call-extra-call-probability",
			args: []string{"cmd", "--tool-call-extra-call-probability", "-1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "ToolCallExtraCallProbability should be between 0 and 100",
		},
		{
			name: "invalid time-to-first-token-std-dev",
			args: []string{"cmd", "--time-to-first-token-std-dev", "3000ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "time to first token standard deviation cannot be more than 30%",
		},
		{
			name: "invalid (negative) time-to-first-token-std-dev",
			args: []string{"cmd", "--time-to-first-token-std-dev", "10ms", "--time-to-first-token-std-dev", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "time to first token standard deviation cannot be negative",
		},
		{
			name: "invalid inter-token-latency-std-dev",
			args: []string{"cmd", "--inter-token-latency", "1000ms", "--inter-token-latency-std-dev", "301ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "inter token latency standard deviation cannot be more than 30%",
		},
		{
			name: "invalid (negative) inter-token-latency-std-dev",
			args: []string{"cmd", "--inter-token-latency", "1000ms", "--inter-token-latency-std-dev", "-1s",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "inter token latency standard deviation cannot be negative",
		},
		{
			name: "invalid kv-cache-transfer-latency-std-dev",
			args: []string{"cmd", "--kv-cache-transfer-latency", "70ms", "--kv-cache-transfer-latency-std-dev", "35ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "kv-cache transfer standard deviation cannot be more than 30% of kv-cache transfer",
		},
		{
			name: "invalid (negative) kv-cache-transfer-latency-std-dev",
			args: []string{"cmd", "--kv-cache-transfer-latency-std-dev", "-35ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "kv-cache transfer time standard deviation cannot be negative",
		},
		{
			name: "invalid (negative) kv-lease-duration",
			args: []string{"cmd", "--kv-lease-duration", "-1s",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "kv-lease-duration cannot be negative",
		},
		{
			name: "invalid kv-lease-expired-policy",
			args: []string{"cmd", "--kv-lease-expired-policy", "recompute",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid kv-lease-expired-policy 'recompute', valid values are 'fail' and 'corrupt'",
		},
		{
			name: "invalid (negative) kv-cache-size",
			args: []string{"cmd", "--enable-kvcache", "--kv-cache-size", "-35",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "KV cache size must be at least 1",
		},
		{
			name: "invalid (zero) kv-cache-size",
			args: []string{"cmd", "--enable-kvcache", "--kv-cache-size", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "KV cache size must be at least 1",
		},
		{
			name:          "invalid enable-kvcache with mm-encoder-only",
			args:          []string{"cmd", "--model", common.TestModelName, "--mm-encoder-only", "--enable-kvcache"},
			expectedError: "the KV cache is not supported in --mm-encoder-only mode",
		},
		{
			name: "invalid (negative) encoder-cache-size",
			args: []string{"cmd", "--encoder-cache-size", "-1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "encoder cache size cannot be negative",
		},
		{
			name:          "encoder-cache-size without mm-encoder-only",
			args:          []string{"cmd", "--model", common.TestModelName, "--encoder-cache-size", "1024"},
			expectedError: "the encoder cache is supported only in --mm-encoder-only mode",
		},
		{
			name: "invalid (negative) encode-time-per-token",
			args: []string{"cmd", "--encode-time-per-token", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "encode time per token cannot be negative",
		},
		{
			name: "invalid block-size",
			args: []string{"cmd", "--enable-kvcache", "--block-size", "35",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "token block size should be one of the following",
		},
		{
			name: "invalid (negative) event-batch-size",
			args: []string{"cmd", "--enable-kvcache", "--event-batch-size", "-35",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "event batch size cannot less than 1",
		},
		{
			name:          "invalid failure injection rate > 100",
			args:          []string{"cmd", "--model", common.TestModelName, "--failure-injection-rate", "150"},
			expectedError: "failure injection rate should be between 0 and 100",
		},
		{
			name:          "invalid failure injection rate < 0",
			args:          []string{"cmd", "--model", common.TestModelName, "--failure-injection-rate", "-10"},
			expectedError: "failure injection rate should be between 0 and 100",
		},
		{
			name: "invalid failure type",
			args: []string{"cmd", "--model", common.TestModelName, "--failure-injection-rate", "50",
				"--failure-types", "invalid_type"},
			expectedError: "invalid failure type",
		},
		{
			name:          "invalid stream failure injection rate > 100",
			args:          []string{"cmd", "--model", common.TestModelName, "--stream-failure-injection-rate", "101"},
			expectedError: "stream failure injection rate should be between 0 and 100",
		},
		{
			name: "invalid stream failure type",
			args: []string{"cmd", "--model", common.TestModelName, "--stream-failure-injection-rate", "50",
				"--stream-failure-types", "rate_limit"},
			expectedError: "invalid stream failure type 'rate_limit', valid types are: abort, disconnect, error_event, stall",
		},
		{
			name:          "invalid stream failure after tokens < 1",
			args:          []string{"cmd", "--model", common.TestModelName, "--stream-failure-after-tokens", "0"},
			expectedError: "stream failure after tokens should be at least 1",
		},
		{
			name: "invalid stream failure after tokens max below the minimum",
			args: []string{"cmd", "--model", common.TestModelName, "--stream-failure-after-tokens", "5",
				"--stream-failure-after-tokens-max", "3"},
			expectedError: "stream failure after tokens max should be 0 or at least stream failure after tokens",
		},
		{
			name: "invalid fake metrics: negative running requests",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":-10,\"waiting-requests\":30,\"kv-cache-usage\":0.4}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics running-requests cannot be negative",
		},
		{
			name: "invalid fake metrics: invalid running requests function",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":\"foo:0:8:10s\",\"waiting-requests\":30,\"kv-cache-usage\":0.4}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid fake metrics generation function foo",
		},
		{
			name: "invalid fake metrics: invalid function parameter period",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":19,\"waiting-requests\":\"squarewave:0:8:170\",\"kv-cache-usage\":0.4}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "unknown format in fake metric generation function: time: missing unit in duration",
		},
		{
			name: "invalid fake metrics: invalid function parameter period, can't be 0",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":19,\"waiting-requests\":\"squarewave:0:8:0s\",\"kv-cache-usage\":0.4}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid fake metrics generation parameter: period must be positive",
		},
		{
			name: "invalid fake metrics: incomplete waiting requests function parameters",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":19,\"waiting-requests\":\"rampreset:0:8\",\"kv-cache-usage\":0.4}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "need func:start:end:period in fake metric generation function",
		},
		{
			name: "invalid fake metrics: kv cache usage",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":10,\"waiting-requests\":30,\"kv-cache-usage\":40}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics kv-cache-usage must be between 0 and 1",
		},
		{
			name: "invalid fake metrics: negative kv cache usage function parameters",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":10,\"waiting-requests\":30,\"kv-cache-usage\":\"ramp:0:-8:10s\"}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid fake metrics generation parameter: start and end must not be negative",
		},
		{
			name: "invalid fake metrics: invalid kv cache usage function parameters",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":10,\"waiting-requests\":30,\"kv-cache-usage\":\"ramp:0:5:10s\"}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics kv-cache-usage start and end must be between 0 and 1",
		},
		{
			name: "invalid fake metrics refresh period",
			args: []string{"cmd", "--fake-metrics", "{\"running-requests\":10,\"waiting-requests\":30,\"kv-cache-usage\":\"ramp:0:1:10s\"}",
				"--fake-metrics-refresh-interval", "-20s",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics refresh interval must be positive",
		},
		{
			name: "invalid (negative) prefill-overhead",
			args: []string{"cmd", "--prefill-overhead", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "prefill overhead cannot be negative",
		},
		{
			name: "invalid (negative) prefill-time-per-token",
			args: []string{"cmd", "--prefill-time-per-token", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "prefill time per token cannot be negative",
		},
		{
			name: "invalid (negative) prefill-time-std-dev",
			args: []string{"cmd", "--prefill-time-std-dev", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "prefill time standard deviation cannot be negative",
		},
		{
			name: "invalid (negative) kv-cache-transfer-time-per-token",
			args: []string{"cmd", "--kv-cache-transfer-time-per-token", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "kv-cache transfer time per token cannot be negative",
		},
		{
			name: "invalid (negative) kv-cache-transfer-time-std-dev",
			args: []string{"cmd", "--kv-cache-transfer-time-std-dev", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "kv-cache transfer time standard deviation cannot be negative",
		},
		{
			name: "invalid (negative) time-to-generate-image",
			args: []string{"cmd", "--time-to-generate-image", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "time to generate image cannot be negative",
		},
		{
			name: "invalid (negative) time-to-generate-image-std-dev",
			args: []string{"cmd", "--time-to-generate-image-std-dev", "-1ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "time to generate image standard deviation cannot be negative",
		},
		{
			name: "invalid time-to-generate-image-std-dev exceeds 30%",
			args: []string{"cmd", "--time-to-generate-image", "500ms", "--time-to-generate-image-std-dev", "200ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "time to generate image standard deviation cannot be more than 30% of time to generate image",
		},
		{
			name: "invalid data-parallel-size",
			args: []string{"cmd", "--data-parallel-size", "15",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "data parallel size must be between 1 and 8",
		},
		{
			name: "invalid data-parallel-rank",
			args: []string{"cmd", "--data-parallel-rank", "15",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "data parallel rank must be between 0 and 7",
		},
		{
			name: "data-parallel-single-port with data-parallel-rank",
			args: []string{"cmd", "--data-parallel-single-port", "--data-parallel-rank", "1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "data-parallel-single-port cannot be used with data-parallel-rank",
		},
		{
			name: "invalid zmq-endpoint and kv-events-replay-endpoint on the same port",
			args: []string{"cmd", "--enable-kvcache", "--zmq-endpoint", "tcp://127.0.0.1:5557",
				"--kv-events-replay-endpoint", "tcp://127.0.0.1:5557",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "zmq-endpoint (tcp://127.0.0.1:5557) and kv-events-replay-endpoint (tcp://127.0.0.1:5557) ports collide",
		},
		{
			name: "invalid zmq-endpoint and kv-events-replay-endpoint colliding once offset by data-parallel-size",
			args: []string{"cmd", "--enable-kvcache", "--data-parallel-size", "3",
				"--zmq-endpoint", "tcp://127.0.0.1:5557",
				"--kv-events-replay-endpoint", "tcp://127.0.0.1:5558",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "zmq-endpoint (tcp://127.0.0.1:5557) and kv-events-replay-endpoint (tcp://127.0.0.1:5558) ports collide",
		},
		{
			name: "invalid zmq-endpoint and kv-events-replay-endpoint on the same port with data-parallel-rank set",
			args: []string{"cmd", "--enable-kvcache", "--data-parallel-size", "3", "--data-parallel-rank", "2",
				"--zmq-endpoint", "tcp://127.0.0.1:5557",
				"--kv-events-replay-endpoint", "tcp://127.0.0.1:5557",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "zmq-endpoint (tcp://127.0.0.1:5557) and kv-events-replay-endpoint (tcp://127.0.0.1:5557) ports collide",
		},
		{
			// data-parallel-rank is fixed to 2 for this process, but the check still
			// spans the full data-parallel-size range: rank 2's zmq port (5559) would
			// collide with rank 0's replay port (5559) elsewhere in the same cluster,
			// even though this process's own zmq (5559) and replay (5561) ports don't
			// collide with each other.
			name: "invalid zmq-endpoint and kv-events-replay-endpoint colliding with another rank's port when data-parallel-rank is set",
			args: []string{"cmd", "--enable-kvcache", "--data-parallel-size", "3", "--data-parallel-rank", "2",
				"--zmq-endpoint", "tcp://127.0.0.1:5557",
				"--kv-events-replay-endpoint", "tcp://127.0.0.1:5559",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "zmq-endpoint (tcp://127.0.0.1:5557) and kv-events-replay-endpoint (tcp://127.0.0.1:5559) ports collide",
		},
		{
			name: "invalid kv-events-replay-queue-size",
			args: []string{"cmd", "--enable-kvcache", "--kv-events-replay-endpoint", "tcp://*:5558",
				"--kv-events-replay-queue-size", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "kv-events-replay-queue-size cannot be less than 1",
		},
		{
			name: "invalid max-num-seqs",
			args: []string{"cmd", "--max-num-seqs", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max num seqs cannot be less than 1",
		},
		{
			name: "invalid max-num-seqs",
			args: []string{"cmd", "--max-num-seqs", "-1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max num seqs cannot be less than 1",
		},
		{
			name: "negative max-num-batched-tokens",
			args: []string{"cmd", "--max-num-batched-tokens", "-1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max num batched tokens cannot be negative",
		},
		{
			name: "max-num-batched-tokens below max-num-seqs",
			args: []string{"cmd", "--max-num-batched-tokens", "4", "--max-num-seqs", "5", "--step-times", "1=1ms,4=2ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max num batched tokens cannot be less than max num seqs",
		},
		{
			name: "max-num-batched-tokens without step-times",
			args: []string{"cmd", "--max-num-batched-tokens", "2048",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max-num-batched-tokens and step-times must be set together",
		},
		{
			name: "step-times without max-num-batched-tokens",
			args: []string{"cmd", "--step-times", "1=16ms,2048=190ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max-num-batched-tokens and step-times must be set together",
		},
		{
			name: "step-times with one point",
			args: []string{"cmd", "--max-num-batched-tokens", "2048", "--step-times", "1=16ms",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "at least two points are needed",
		},
		{
			name: "invalid stream-interval zero",
			args: []string{"cmd", "--stream-interval", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "stream interval cannot be less than 1",
		},
		{
			name: "invalid stream-interval negative",
			args: []string{"cmd", "--stream-interval", "-1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "stream interval cannot be less than 1",
		},
		{
			name: "invalid max-waiting-queue-length",
			args: []string{"cmd", "--max-waiting-queue-length", "-1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "max waiting queue size cannot be less than 0",
		},
		{
			name: "invalid time-factor-under-load",
			args: []string{"cmd", "--time-factor-under-load", "0",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "time factor under load cannot be less than 1.0",
		},
		{
			name: "invalid time-factor-under-load",
			args: []string{"cmd", "--time-factor-under-load", "-1",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "time factor under load cannot be less than 1.0",
		},
		{
			name: "invalid ttft",
			args: []string{"cmd", "--fake-metrics", "{\"ttft-buckets-values\":[1, 2, -10, 1]}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics ttft-buckets-values cannot contain negative values",
		},
		{
			name: "invalid tpot",
			args: []string{"cmd", "--fake-metrics", "{\"tpot-buckets-values\":[1, 2, -10, 1]}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics tpot-buckets-values cannot contain negative values",
		},
		{
			name: "invalid request-max-generation-tokens",
			args: []string{"cmd", "--fake-metrics", "{\"request-max-generation-tokens\": [1, -1, 2]}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics request-max-generation-tokens cannot contain negative values",
		},
		{
			name: "invalid fake metrics: negative prefix-cache-hits",
			args: []string{"cmd", "--fake-metrics", "{\"prefix-cache-hits\":-5,\"prefix-cache-queries\":10}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics prefix-cache-hits cannot be negative",
		},
		{
			name: "invalid fake metrics: negative prefix-cache-queries",
			args: []string{"cmd", "--fake-metrics", "{\"prefix-cache-hits\":0,\"prefix-cache-queries\":-1}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics prefix-cache-queries cannot be negative",
		},
		{
			name: "invalid fake metrics: prefix-cache-hits without prefix-cache-queries",
			args: []string{"cmd", "--fake-metrics", "{\"prefix-cache-hits\":100}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics prefix-cache-hits and prefix-cache-queries must be specified together",
		},
		{
			name: "invalid fake metrics: prefix-cache-queries without prefix-cache-hits",
			args: []string{"cmd", "--fake-metrics", "{\"prefix-cache-queries\":100}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics prefix-cache-hits and prefix-cache-queries must be specified together",
		},
		{
			name: "invalid fake metrics: prefix-cache-hits exceeds prefix-cache-queries",
			args: []string{"cmd", "--fake-metrics", "{\"prefix-cache-hits\":100,\"prefix-cache-queries\":50}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics prefix-cache-hits cannot exceed prefix-cache-queries",
		},
		{
			name: "invalid fake metrics: external-prefix-cache-hits without external-prefix-cache-queries",
			args: []string{"cmd", "--fake-metrics", "{\"external-prefix-cache-hits\":100}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics external-prefix-cache-hits and external-prefix-cache-queries must be specified together",
		},
		{
			name: "invalid fake metrics: negative prompt-tokens-by-source",
			args: []string{"cmd", "--fake-metrics", "{\"prompt-tokens-by-source\":{\"local_compute\":-1}}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics prompt-tokens-by-source.local_compute cannot be negative",
		},
		{
			name: "invalid fake metrics: unknown source in prompt-tokens-by-source",
			args: []string{"cmd", "--fake-metrics", "{\"prompt-tokens-by-source\":{\"remote\":1}}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "invalid source in prompt-tokens-by-source: remote",
		},
		{
			name: "invalid fake metrics: negative prompt-tokens-cached",
			args: []string{"cmd", "--fake-metrics", "{\"prompt-tokens-cached\":-1}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics prompt-tokens-cached cannot be negative",
		},
		{
			name: "invalid fake metrics: negative num-preemptions",
			args: []string{"cmd", "--fake-metrics", "{\"num-preemptions\":-1}",
				"--config", "../../../manifests/vllm-config.yaml"},
			expectedError: "fake metrics num-preemptions cannot be negative",
		},
		{
			name: "invalid echo mode with dataset",
			args: []string{"cmd", "--model", common.TestModelName, "--dataset-path", "my/path",
				"--mode", "echo"},
			expectedError: "dataset cannot be defined in echo mode",
		},
		{
			name:          "invalid latency calculator",
			args:          []string{"cmd", "--config", "../../../manifests/vllm-config.yaml", "--latency-calculator", "hello"},
			expectedError: "unknown latency-calculator",
		},
		{
			name:          "invalid max-request-body-size-mb (too small)",
			args:          []string{"cmd", "--config", "../../../manifests/vllm-config.yaml", "--max-request-body-size-mb", "-1"},
			expectedError: "max-request-body-size-mb must be between 1 MB and 512 MB",
		},
		{
			name:          "invalid max-request-body-size-mb (too large)",
			args:          []string{"cmd", "--config", "../../../manifests/vllm-config.yaml", "--max-request-body-size-mb", "513"},
			expectedError: "max-request-body-size-mb must be between 1 MB and 512 MB",
		},
		{
			name:          "valueless fake-metrics on its own",
			args:          []string{"cmd", "--model", common.TestModelName, "--fake-metrics"},
			expectedError: "--fake-metrics requires a JSON value",
		},
		{
			name:          "valueless fake-metrics followed by another flag",
			args:          []string{"cmd", "--model", common.TestModelName, "--fake-metrics", "--max-loras", "2"},
			expectedError: "--fake-metrics requires a JSON value",
		},
		{
			name:          "fake-metrics with an empty value",
			args:          []string{"cmd", "--model", common.TestModelName, "--fake-metrics", ""},
			expectedError: "--fake-metrics requires a JSON value",
		},
		{
			name:          "fake-metrics with an empty inline value",
			args:          []string{"cmd", "--model", common.TestModelName, "--fake-metrics="},
			expectedError: "--fake-metrics requires a JSON value",
		},
	}

	for _, test := range invalidTests {
		When(test.name, func() {
			It("should fail for invalid configuration", func() {
				_, err := createSimConfig(test.args)
				// ensure that error occurred
				Expect(err).To(HaveOccurred())
				// ensure that an expected error occurred
				Expect(err.Error()).To(ContainSubstring(test.expectedError))
			})
		})
	}
})

var _ = Describe("Model environment variable", func() {
	BeforeEach(func() {
		Expect(os.Unsetenv(common.ModelEnv)).To(Succeed())
	})
	AfterEach(func() {
		Expect(os.Unsetenv(common.ModelEnv)).To(Succeed())
	})

	It("does not override --model when the flag is passed", func() {
		Expect(os.Setenv(common.ModelEnv, "from-env")).To(Succeed())
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--seed", "100"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Model).To(Equal(common.TestModelName))
	})

	It("overrides model from config file when --model is omitted", func() {
		Expect(os.Setenv(common.ModelEnv, "env-override-model")).To(Succeed())
		config, err := createSimConfig([]string{"cmd", "--config", "../../../manifests/vllm-config.yaml"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Model).To(Equal("env-override-model"))
	})

	It("prefers the positional model over the config file", func() {
		config, err := createSimConfig([]string{"cmd", common.TestModelName, "--config", "../../../manifests/vllm-config.yaml"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Model).To(Equal(common.TestModelName))
	})

	It("does not change model when unset and --model is passed", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeRandom, "--seed", "100"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Model).To(Equal(common.TestModelName))
	})
})

var _ = Describe("PYTHONHASHSEED environment variable", func() {
	BeforeEach(func() {
		Expect(os.Unsetenv(pythonHashSeedEnv)).To(Succeed())
	})
	AfterEach(func() {
		Expect(os.Unsetenv(pythonHashSeedEnv)).To(Succeed())
	})

	It("does not override --hash-seed when the flag is passed", func() {
		Expect(os.Setenv(pythonHashSeedEnv, "from-env")).To(Succeed())
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-kvcache", "--hash-seed", "from-flag", "--mode", common.ModeRandom, "--seed", "100"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.HashSeed).To(Equal("from-flag"))
	})

	It("applies when --hash-seed is omitted", func() {
		Expect(os.Setenv(pythonHashSeedEnv, "env-seed")).To(Succeed())
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-kvcache", "--mode", common.ModeRandom, "--seed", "100"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.HashSeed).To(Equal("env-seed"))
	})
})

var _ = Describe("VLLM_SERVER_DEV_MODE environment variable", func() {
	BeforeEach(func() {
		Expect(os.Unsetenv(devModeEnv)).To(Succeed())
	})
	AfterEach(func() {
		Expect(os.Unsetenv(devModeEnv)).To(Succeed())
	})

	It("enables dev mode when set to 1", func() {
		Expect(os.Setenv(devModeEnv, "1")).To(Succeed())
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.DevMode).To(BeTrue())
	})

	It("leaves dev mode off for any other value", func() {
		Expect(os.Setenv(devModeEnv, "true")).To(Succeed())
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.DevMode).To(BeFalse())
	})

	It("leaves dev mode off when unset", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.DevMode).To(BeFalse())
	})
})

var _ = Describe("lora YAML folding", func() {
	It("populates Lora from the nested lora block", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
lora:
  max-loras: 4
  max-cpu-loras: 8
`)})
		Expect(err).NotTo(HaveOccurred())

		Expect(config.Lora.MaxLoras).To(Equal(4))
		Expect(config.Lora.MaxCPULoras).To(Equal(8))
	})

	It("populates Lora from legacy flat top-level keys", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
max-loras: 4
max-cpu-loras: 8
`)})
		Expect(err).NotTo(HaveOccurred())

		Expect(config.Lora.MaxLoras).To(Equal(4))
		Expect(config.Lora.MaxCPULoras).To(Equal(8))
	})

	It("errors when lora settings mix the flat and nested layouts", func() {
		_, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
max-loras: 4
lora:
  max-loras: 8
`)})
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("lora"))
	})

	It("errors when a flat lora key is set alongside an unrelated nested key", func() {
		_, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
max-loras: 4
lora:
  max-cpu-loras: 8
`)})
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("lora"))
	})
})

var _ = Describe("kv-cache YAML folding", func() {
	It("populates KVCache from the nested kvcache block", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
kvcache:
  enable-kvcache: true
  kv-cache-size: 2048
  kv-cache-dtype: turboquant_4bit_nc
  block-size: 32
`)})
		Expect(err).NotTo(HaveOccurred())

		Expect(config.KVCache.EnableKVCache).To(BeTrue())
		Expect(config.KVCache.KVCacheSize).To(Equal(2048))
		Expect(config.KVCache.KVCacheDType).To(Equal("turboquant_4bit_nc"))
		Expect(config.KVCache.TokenBlockSize).To(Equal(32))
		// Settings the block omits keep the defaults ApplyDefaults applied.
		Expect(config.KVCache.EventBatchSize).To(Equal(16))
		Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://127.0.0.1:5557"))
	})

	It("lets a flag override the kvcache block, which overrides the engine default", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
kvcache:
  enable-kvcache: true
  kv-cache-size: 2048
  block-size: 32
`), "--block-size", "64"})
		Expect(err).NotTo(HaveOccurred())

		// flag wins over the config file
		Expect(config.KVCache.TokenBlockSize).To(Equal(64))
		// config file wins over ApplyDefaults' 1024
		Expect(config.KVCache.KVCacheSize).To(Equal(2048))
		// ApplyDefaults stands where neither sets a value
		Expect(config.KVCache.EventBatchSize).To(Equal(16))
	})

	It("populates KVCache from legacy flat top-level keys", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
enable-kvcache: true
kv-cache-size: 2048
kv-cache-dtype: turboquant_4bit_nc
block-size: 32
`)})
		Expect(err).NotTo(HaveOccurred())

		Expect(config.KVCache.EnableKVCache).To(BeTrue())
		Expect(config.KVCache.KVCacheSize).To(Equal(2048))
		Expect(config.KVCache.KVCacheDType).To(Equal("turboquant_4bit_nc"))
		Expect(config.KVCache.TokenBlockSize).To(Equal(32))
	})

	It("defaults zmq-topic to empty so the generated topic is used", func() {
		config, err := createSimConfig([]string{"cmd", "--model", "test-model", "--enable-kvcache"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQTopic).To(BeEmpty())
	})

	It("populates zmq-topic from the nested kvcache block and lets a flag override it", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
kvcache:
  enable-kvcache: true
  zmq-topic: from-yaml
`)})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQTopic).To(Equal("from-yaml"))

		config, err = createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
kvcache:
  enable-kvcache: true
  zmq-topic: from-yaml
`), "--zmq-topic", "from-flag"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQTopic).To(Equal("from-flag"))
	})

	It("takes the publisher settings from --kv-events-config as vLLM does", func() {
		config, err := createSimConfig([]string{"cmd", "--model", "test-model", "--enable-kvcache",
			"--kv-events-config", `{"enable_kv_cache_events": true, "publisher": "zmq", "endpoint": "tcp://*:5570", ` +
				`"topic": "kv@static", "replay_endpoint": "tcp://*:5580", "buffer_steps": 64}`})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://*:5570"))
		Expect(config.KVCache.ZMQTopic).To(Equal("kv@static"))
		Expect(config.KVCache.KVEventsReplayEndpoint).To(Equal("tcp://*:5580"))
		Expect(config.KVCache.KVEventsReplayQueueSize).To(Equal(64))
		Expect(config.Warnings).To(BeEmpty())

		config, err = createSimConfig([]string{"cmd", "--model", "test-model", "--enable-kvcache",
			"--kv-events-config", `{"endpoint": "tcp://*:5570"}`})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(BeEmpty(), "enable_kv_cache_events defaults to false")
	})

	It("reads kv-events-config from a config file and lets an explicit zmq-endpoint override it", func() {
		path := writeConfig(`
model: test-model
kvcache:
  enable-kvcache: true
  zmq-endpoint: tcp://127.0.0.1:5590
kv-events-config:
  enable_kv_cache_events: true
  endpoint: tcp://*:5570
`)
		config, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://*:5570"))

		config, err = createSimConfig([]string{"cmd", "--config", path, "--zmq-endpoint", "tcp://127.0.0.1:5591"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://127.0.0.1:5591"))
	})

	DescribeTable("warns once about the settings kv-events-config replaces",
		func(body string, flags []string, keys string) {
			args := append([]string{"cmd", "--config", writeConfig("model: test-model\n" + body)}, flags...)
			config, err := createSimConfig(args)
			Expect(err).NotTo(HaveOccurred())
			Expect(config.Warnings).To(Equal(deprecatedWarning(keys)))
		},
		Entry("flags", "", []string{"--zmq-topic=t", "--zmq-endpoint", "tcp://*:5557"}, "zmq-endpoint, zmq-topic"),
		Entry("keys in the kvcache block", "kvcache:\n  kv-events-replay-endpoint: tcp://*:5558\n  kv-events-replay-queue-size: 5\n",
			nil, "kv-events-replay-endpoint, kv-events-replay-queue-size"),
		Entry("a top-level key and a flag", "zmq-endpoint: tcp://*:5557\n", []string{"--zmq-topic", "t"}, "zmq-endpoint, zmq-topic"),
	)

	kvEventsOff := common.KVCacheConfig{ZMQTopic: "old", KVEventsReplayQueueSize: 1024}
	DescribeTable("maps vLLM's KV-events config onto the publisher settings",
		func(value string, expected common.KVCacheConfig) {
			// Set to values no default matches, so each entry shows what it changed.
			kv := common.KVCacheConfig{ZMQEndpoint: "tcp://127.0.0.1:5557", ZMQTopic: "old",
				KVEventsReplayEndpoint: "tcp://*:6000", KVEventsReplayQueueSize: 1024}
			Expect(common.ApplyKVEventsConfig(&kv, []string{value}, nil, newKVEventsConfig())).To(Succeed())
			Expect(kv).To(Equal(expected))
		},
		Entry("events on and the defaults", `{"enable_kv_cache_events": true}`,
			common.KVCacheConfig{ZMQEndpoint: "tcp://*:5557", KVEventsReplayQueueSize: 10000}),
		Entry("every field", `{"enable_kv_cache_events": true, "publisher": "zmq", `+
			`"endpoint": "tcp://zmq-listener-service:5557", "topic": "kv@10.0.0.1:8000@m", `+
			`"replay_endpoint": "tcp://*:5558", "buffer_steps": 50, "hwm": 1000, "max_queue_size": 1000}`,
			common.KVCacheConfig{ZMQEndpoint: "tcp://zmq-listener-service:5557", ZMQTopic: "kv@10.0.0.1:8000@m",
				KVEventsReplayEndpoint: "tcp://*:5558", KVEventsReplayQueueSize: 50}),
		Entry("events off by default", `{"endpoint": "tcp://*:5557"}`, kvEventsOff),
		Entry("events on and the null publisher", `{"enable_kv_cache_events": true, "publisher": "null"}`, kvEventsOff),
	)

	DescribeTable("rejects an invalid --kv-events-config",
		func(value string, expected string) {
			_, err := createSimConfig([]string{"cmd", "--model", "test-model", "--kv-events-config", value})
			Expect(err).To(MatchError(ContainSubstring(expected)))
		},
		Entry("SGLang's bind", `{"enable_kv_cache_events": true, "bind": true}`, `unknown field "bind"`),
		Entry("an unknown publisher", `{"publisher": "kafka"}`, "publisher must be"),
		Entry("a zero buffer_steps", `{"enable_kv_cache_events": true, "buffer_steps": 0}`, "buffer_steps must be at least 1"),
		Entry("an empty endpoint", `{"enable_kv_cache_events": true, "endpoint": ""}`, "endpoint must not be empty"),
	)

	It("applies the last of repeated --kv-events-config flags, as vLLM does", func() {
		enable := `{"enable_kv_cache_events": true, "endpoint": "tcp://*:5570"}`
		for _, flags := range [][]string{
			{"--kv-events-config", `{"publisher": "null"}`, "--kv-events-config", enable},
			{`--kv-events-config={"publisher": "null"}`, "--kv-events-config=" + enable},
		} {
			config, err := createSimConfig(append([]string{"cmd", "--model", "test-model", "--enable-kvcache"}, flags...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.KVCache.ZMQEndpoint).To(Equal("tcp://*:5570"))
		}
	})

	It("defaults kv-event flush interval, delay, and drop rate to current behavior", func() {
		config, err := createSimConfig([]string{"cmd", "--model", "test-model", "--enable-kvcache"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.KVEventFlushInterval).To(Equal(time.Second))
		Expect(config.KVCache.KVEventDelay).To(Equal(time.Duration(0)))
		Expect(config.KVCache.KVEventDropRate).To(Equal(0.0))
	})

	It("populates kv-event flush interval, delay, and drop rate from YAML and lets flags override them", func() {
		yamlCfg := writeConfig(`
model: test-model
kvcache:
  enable-kvcache: true
  kv-event-flush-interval: 250ms
  kv-event-delay: 50ms
  kv-event-drop-rate: 0.25
`)
		config, err := createSimConfig([]string{"cmd", "--config", yamlCfg})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.KVEventFlushInterval).To(Equal(250 * time.Millisecond))
		Expect(config.KVCache.KVEventDelay).To(Equal(50 * time.Millisecond))
		Expect(config.KVCache.KVEventDropRate).To(Equal(0.25))

		config, err = createSimConfig([]string{"cmd", "--config", yamlCfg,
			"--kv-event-flush-interval", "0s",
			"--kv-event-delay", "100ms",
			"--kv-event-drop-rate", "0.5",
		})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.KVCache.KVEventFlushInterval).To(Equal(time.Duration(0)))
		Expect(config.KVCache.KVEventDelay).To(Equal(100 * time.Millisecond))
		Expect(config.KVCache.KVEventDropRate).To(Equal(0.5))
	})

	DescribeTable("rejects invalid kv-event flush interval, delay, and drop rate",
		func(extraArgs ...string) {
			args := append([]string{"cmd", "--model", "test-model", "--enable-kvcache"}, extraArgs...)
			_, err := createSimConfig(args)
			Expect(err).To(HaveOccurred())
		},
		Entry("negative flush interval", "--kv-event-flush-interval", "-1ms"),
		Entry("negative delay", "--kv-event-delay", "-1ms"),
		Entry("negative drop rate", "--kv-event-drop-rate", "-0.1"),
		Entry("drop rate above 1", "--kv-event-drop-rate", "1.1"),
	)

	It("errors when kv-cache settings mix the flat and nested layouts", func() {
		_, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
kv-cache-size: 111
kvcache:
  kv-cache-size: 222
`)})
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("kvcache"))
	})

	It("errors when a flat kv-cache key is set alongside an unrelated nested key", func() {
		_, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
kv-cache-size: 111
kvcache:
  block-size: 32
`)})
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("kvcache"))
	})
})

var _ = Describe("legacy flat YAML key lists", func() {
	// The legacy key lists are what let a config file set these settings at the
	// top level instead of inside their nested block. Nothing else ties them to
	// the structs they mirror, so a field added to loraYAML/kvCacheYAML without
	// a matching list entry would silently stop being accepted at the top
	// level. Derive the expected lists from the structs' own yaml tags.
	yamlTagsOf := func(v any) []string {
		t := reflect.TypeOf(v)
		keys := make([]string, 0, t.NumField())
		for i := range t.NumField() {
			key := strings.SplitN(t.Field(i).Tag.Get("yaml"), ",", 2)[0]
			if key == "" || key == "-" {
				continue
			}
			keys = append(keys, key)
		}
		return keys
	}

	It("loraLegacyFlatKeys covers every loraYAML field", func() {
		Expect(loraLegacyFlatKeys).To(ConsistOf(yamlTagsOf(loraYAML{})))
	})

	It("kvCacheLegacyFlatKeys covers every kvCacheYAML field", func() {
		Expect(kvCacheLegacyFlatKeys).To(ConsistOf(yamlTagsOf(kvCacheYAML{})))
	})
})

var _ = Describe("fake-metrics and lora edge values", func() {
	It("leaves fake metrics unset when the YAML block is present but empty", func() {
		// Every setting commented out is a common real-world state. Reporting
		// fake metrics here would silently freeze the whole metrics surface at
		// zero, since fake and real metrics never coexist.
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
fake-metrics:
  # running-requests: 5
`)})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.FakeMetrics).To(BeNil())
	})

	It("leaves fake metrics unset when the flag value is JSON null", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--fake-metrics", "null"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.FakeMetrics).To(BeNil())
	})

	It("rejects an explicit max-loras of 0 from YAML", func() {
		_, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
lora:
  max-loras: 0
`)})
		Expect(err).To(HaveOccurred())
		Expect(err.Error()).To(ContainSubstring("max LoRAs"))
	})
})

var _ = Describe("boolean flags", func() {
	// The mechanism itself (pkg/common's rejectSeparateBoolValue) is exercised
	// directly in pkg/common/parser_test.go; this confirms it also covers a
	// flag this engine registers, not just the ones parser.go registers itself.
	It("should refuse a value written as a separate argument for an engine-registered flag", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-kvcache", "false"})
		Expect(err).To(MatchError(ContainSubstring("--enable-kvcache does not take a value")))
	})

	It("should point at the flag itself when the negative spelling takes a value", func() {
		_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--no-omni", "false"})
		Expect(err).To(MatchError(ContainSubstring(`or "--omni" for the opposite setting`)))
	})

	// The flags taking several space-separated values leave their own values as
	// positionals, so a boolean flag standing next to one must not be read as
	// taking the first of them.
	It("should not mistake a multi-value flag's values for a boolean's value", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--omni", "--served-model-name", "alias-one", "alias-two"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.Omni).To(BeTrue())
		Expect(config.ServedModelNames).To(ContainElements("alias-one", "alias-two"))
	})

	// Every boolean flag has a negative spelling, so "off" is expressible for all
	// of them in the form real vLLM accepts. A new boolean flag belongs in this
	// list; if it was registered with pflag's BoolVar instead of AddToggle, the
	// entry fails as an unknown flag.
	DescribeTable("should register a negative spelling",
		func(flag string) {
			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--no-" + flag})
			Expect(err).NotTo(HaveOccurred())
		},
		Entry("dataset-in-memory", "dataset-in-memory"),
		Entry("enable-request-id-headers", "enable-request-id-headers"),
		Entry("log-http", "log-http"),
		Entry("strict", "strict"),
		Entry("skip-tool-validation", "skip-tool-validation"),
		Entry("self-signed-certs", "self-signed-certs"),
		Entry("omni", "omni"),
		Entry("enable-kvcache", "enable-kvcache"),
		Entry("use-vllm-map-event-format", "use-vllm-map-event-format"),
		Entry("enable-sleep-mode", "enable-sleep-mode"),
		Entry("mm-encoder-only", "mm-encoder-only"),
		Entry("enforce-eager", "enforce-eager"),
		Entry("enable-prefix-caching", "enable-prefix-caching"),
		Entry("enable-legacy-render", "enable-legacy-render"),
	)

	It("lets --no-strict override strict validation enabled in YAML", func() {
		path := filepath.Join(GinkgoT().TempDir(), "config.yaml")
		Expect(os.WriteFile(path, []byte("model: test-model\nstrict: true\n"), 0o644)).To(Succeed())

		config, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.StrictRequestValidation).To(BeTrue())

		config, err = createSimConfig([]string{"cmd", "--config", path, "--no-strict"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.StrictRequestValidation).To(BeFalse())
	})

	// The check matches the two-argument pattern, not a stray "false": the flags
	// taking several space-separated values leave their own values as positional
	// arguments, and one of those may be the word itself.
	DescribeTable("should leave a non-boolean flag's value alone",
		func(args ...string) {
			config, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName}, args...))
			Expect(err).NotTo(HaveOccurred())
			Expect(config.Omni).To(BeFalse())
		},
		Entry("served-model-name", "--served-model-name", "false"),
		Entry("mode", "--mode", common.ModeEcho),
	)
})

var _ = Describe("unclaimed YAML keys", func() {
	// This engine claims the lora, kvcache and fake-metrics groups by deleting
	// them from the raw tree, in either layout. What is left over is reported,
	// so a key this engine does read must never end up in that report.
	DescribeTable("accepts the keys this engine claims",
		func(body string) {
			dir := GinkgoT().TempDir()
			path := filepath.Join(dir, "config.yaml")
			Expect(os.WriteFile(path, []byte(body), 0o644)).To(Succeed())

			_, err := createSimConfig([]string{"cmd", "--config", path})
			Expect(err).NotTo(HaveOccurred())
		},
		Entry("nested blocks", "model: test-model\nlora:\n  max-loras: 2\nkvcache:\n  block-size: 16\n"),
		Entry("legacy flat keys", "model: test-model\nmax-loras: 2\nblock-size: 16\n"),
		Entry("empty fake-metrics block", "model: test-model\nfake-metrics:\n"),
		Entry("the standalone boolean keys", "model: test-model\nenable-sleep-mode: true\nmm-encoder-only: true\n"),
	)

	// The two keys with no group of their own are read by this engine, not by the
	// generic loader, so claiming them must still apply them.
	DescribeTable("applies the standalone boolean keys it claims",
		func(body string, sleepMode, encoderOnly bool) {
			dir := GinkgoT().TempDir()
			path := filepath.Join(dir, "config.yaml")
			Expect(os.WriteFile(path, []byte(body), 0o644)).To(Succeed())

			config, err := createSimConfig([]string{"cmd", "--config", path})
			Expect(err).NotTo(HaveOccurred())
			Expect(config.EnableSleepMode).To(Equal(sleepMode))
			Expect(config.MMEncoderOnly).To(Equal(encoderOnly))
		},
		Entry("both set", "model: test-model\nenable-sleep-mode: true\nmm-encoder-only: true\n", true, true),
		Entry("one set", "model: test-model\nenable-sleep-mode: true\n", true, false),
		Entry("set to false", "model: test-model\nenable-sleep-mode: false\n", false, false),
		Entry("valueless", "model: test-model\nenable-sleep-mode:\n", false, false),
		Entry("neither present", "model: test-model\n", false, false),
	)

	It("reads the encoder cache settings in encoder-only mode", func() {
		path := filepath.Join(GinkgoT().TempDir(), "config.yaml")
		body := "model: test-model\nmm-encoder-only: true\nencoder-cache-size: 4096\n" +
			"latencies:\n  encode-time-per-token: 30us\n"
		Expect(os.WriteFile(path, []byte(body), 0o644)).To(Succeed())

		config, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EncoderCacheSize).To(Equal(4096))
		Expect(config.Latencies.EncodeTimePerToken).To(Equal(30 * time.Microsecond))

		config, err = createSimConfig([]string{"cmd", "--config", path, "--encoder-cache-size", "8192",
			"--encode-time-per-token", "1ms"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EncoderCacheSize).To(Equal(8192))
		Expect(config.Latencies.EncodeTimePerToken).To(Equal(time.Millisecond))

		_, err = createSimConfig([]string{"cmd", "--config", path, "--no-mm-encoder-only"})
		Expect(err).To(MatchError(ContainSubstring("the encoder cache is supported only in --mm-encoder-only mode")))
	})

	It("leaves the encoder cache off by default", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, "--mm-encoder-only"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EncoderCacheSize).To(BeZero())
		Expect(config.Latencies.EncodeTimePerToken).To(BeZero())
	})

	It("lets a flag override the standalone boolean keys", func() {
		dir := GinkgoT().TempDir()
		path := filepath.Join(dir, "config.yaml")
		Expect(os.WriteFile(path, []byte("model: test-model\nenable-sleep-mode: true\n"), 0o644)).To(Succeed())

		config, err := createSimConfig([]string{"cmd", "--config", path, "--no-enable-sleep-mode"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnableSleepMode).To(BeFalse())
	})

	// Another engine's names for the fields each engine names itself are claimed
	// by neither this engine nor the generic loader, so they reach the same report
	// a misspelling does.
	It("rejects a key another engine names the same field by", func() {
		dir := GinkgoT().TempDir()
		path := filepath.Join(dir, "config.yaml")
		Expect(os.WriteFile(path, []byte("model: test-model\ncontext-length: 512\nmax-running-requests: 4\n"), 0o644)).To(Succeed())

		_, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).To(MatchError(ContainSubstring(
			"the 'vllm' engine does not recognize the following configuration key(s): " +
				"context-length, max-running-requests")))
	})

	It("rejects a misspelled key", func() {
		dir := GinkgoT().TempDir()
		path := filepath.Join(dir, "config.yaml")
		Expect(os.WriteFile(path, []byte("model: test-model\nmax-num-seq: 4\nprot: 8000\n"), 0o644)).To(Succeed())

		_, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).To(MatchError(ContainSubstring("the 'vllm' engine does not recognize")))
		Expect(err.Error()).To(ContainSubstring("max-num-seq, prot"))
	})
})

var _ = Describe("Setting names", func() {
	// vLLM's own names for the three core fields each engine names for itself.
	// This engine registers these flags, so a command line written for a
	// different engine must fail rather than be honored here.
	DescribeTable("should accept a setting under vLLM's own flag",
		func(flag string, read func(*common.Configuration) int) {
			config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, flag, "4"})
			Expect(err).NotTo(HaveOccurred())
			Expect(read(config)).To(Equal(4))
		},
		Entry("max-model-len", "--max-model-len",
			func(c *common.Configuration) int { return c.MaxModelLen }),
		Entry("max-num-seqs", "--max-num-seqs",
			func(c *common.Configuration) int { return c.MaxNumSeqs }),
		Entry("max-waiting-queue-length", "--max-waiting-queue-length",
			func(c *common.Configuration) int { return c.MaxWaitingQueueLength }),
	)

	DescribeTable("should not register another engine's name for the setting",
		func(flag string) {
			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName, flag, "4"})
			Expect(err).To(MatchError(ContainSubstring("unknown flag")))
		},
		Entry("context-length", "--context-length"),
		Entry("max-running-requests", "--max-running-requests"),
		Entry("max-queued-requests", "--max-queued-requests"),
	)

	// vLLM exports its Prometheus metrics unconditionally and spells no flag for
	// the setting, where sglang makes them opt-in behind --enable-metrics.
	It("should export metrics without registering a flag for them", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnableMetrics).To(BeTrue())

		_, err = createSimConfig([]string{"cmd", "--model", common.TestModelName, "--enable-metrics"})
		Expect(err).To(MatchError(ContainSubstring("unknown flag")))
	})

	// Every bucket array is checked against its histogram's bucket count, not
	// only ttft and tpot.
	DescribeTable("should reject a fake-metrics bucket array longer than its histogram",
		func(key string, boundaries []float64) {
			samples := strings.TrimRight(strings.Repeat("0,", len(boundaries)+2), ",")
			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
				"--fake-metrics", fmt.Sprintf(`{%q:[%s]}`, key, samples)})
			Expect(err).To(MatchError(ContainSubstring(
				fmt.Sprintf("fake metrics %s is too long", key))))
		},
		Entry("ttft", "ttft-buckets-values", common.TTFTBucketsBoundaries),
		Entry("tpot", "tpot-buckets-values", common.TPOTBucketsBoundaries),
		Entry("request-tpot", "request-tpot-buckets-values", common.TPOTBucketsBoundaries),
		Entry("e2erl", "e2erl-buckets-values", common.RequestLatencyBucketsBoundaries),
		Entry("queue-time", "queue-time-buckets-values", common.RequestLatencyBucketsBoundaries),
		Entry("inf-time", "inf-time-buckets-values", common.RequestLatencyBucketsBoundaries),
		Entry("prefill-time", "prefill-time-buckets-values", common.RequestLatencyBucketsBoundaries),
		Entry("decode-time", "decode-time-buckets-values", common.RequestLatencyBucketsBoundaries),
	)

	// The token-length histograms' buckets are built from the context window, so
	// ValidateConfig checks them rather than Validate.
	DescribeTable("should accept a token-bucket array up to its histogram length and reject a longer one",
		func(maxModelLen int, args ...string) {
			buckets := metrics.BuildBuckets(maxModelLen, TokenBucketMantissas)
			for _, key := range []string{"request-prompt-tokens", "request-generation-tokens",
				"request-params-max-tokens", "request-max-generation-tokens"} {
				createWithSamples := func(n int) error {
					samples := strings.TrimRight(strings.Repeat("0,", n), ",")
					_, err := createSimConfig(append([]string{"cmd", "--model", common.TestModelName,
						"--fake-metrics", fmt.Sprintf(`{%q:[%s]}`, key, samples)}, args...))
					return err
				}

				Expect(createWithSamples(len(buckets)+1)).To(Succeed(), key)
				Expect(createWithSamples(len(buckets) + 2)).To(MatchError(ContainSubstring(fmt.Sprintf("fake metrics %s is too long", key))))
			}
		},
		Entry("default max-model-len", 1024),
		Entry("lower max-model-len", 512, "--max-model-len", "512"),
		Entry("higher max-model-len", 2048, "--max-model-len", "2048"),
	)

	DescribeTable("should reject a token-bucket array longer than its histogram",
		func(key string) {
			const maxModelLen = 1024
			buckets := metrics.BuildBuckets(maxModelLen, TokenBucketMantissas)
			samples := strings.TrimRight(strings.Repeat("0,", len(buckets)+2), ",")

			_, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
				"--max-model-len", strconv.Itoa(maxModelLen),
				"--fake-metrics", fmt.Sprintf(`{%q:[%s]}`, key, samples)})
			Expect(err).To(MatchError(ContainSubstring(
				fmt.Sprintf("fake metrics %s is too long", key))))
		},
		Entry("request-prompt-tokens", "request-prompt-tokens"),
		Entry("request-generation-tokens", "request-generation-tokens"),
		Entry("request-params-max-tokens", "request-params-max-tokens"),
		Entry("request-max-generation-tokens", "request-max-generation-tokens"),
	)

	It("should read those settings from a config file under vLLM's keys", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(
			"model: " + common.TestModelName + "\nmax-model-len: 512\n" +
				"max-num-seqs: 4\nmax-waiting-queue-length: 2\n")})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.MaxModelLen).To(Equal(512))
		Expect(config.MaxNumSeqs).To(Equal(4))
		Expect(config.MaxWaitingQueueLength).To(Equal(2))
	})

	It("should read the engine step settings from a config file", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(
			"model: " + common.TestModelName + "\nmax-num-batched-tokens: 512\nstep-times: 1=16ms,512=48ms\n")})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.MaxNumBatchedTokens).To(Equal(512))
		Expect(config.StepTimes).To(Equal(common.StepTimes{
			{Tokens: 1, Time: 16 * time.Millisecond}, {Tokens: 512, Time: 48 * time.Millisecond}}))
	})

	// /admin/config and the startup log report these under the same names, so
	// what a reader sees is what they would pass back on the command line.
	It("should report the settings under vLLM's names for external display", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--max-model-len", "512"})
		Expect(err).NotTo(HaveOccurred())

		body, err := config.MarshalCleaned()
		Expect(err).NotTo(HaveOccurred())
		var shown map[string]any
		Expect(json.Unmarshal(body, &shown)).To(Succeed())

		Expect(shown).To(HaveKeyWithValue("max-model-len", BeEquivalentTo(512)))
		Expect(shown).NotTo(HaveKey("context-length"))
	})
})

var _ = Describe("stream failure settings", func() {
	It("defaults to no mid-stream failures after 1 token", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.StreamFailureInjectionRate).To(Equal(0))
		Expect(config.StreamFailureTypes).To(BeEmpty())
		Expect(config.StreamFailureAfterTokens).To(Equal(1))
		Expect(config.StreamFailureAfterTokensMax).To(Equal(0))
	})

	It("reads the flags, keeping the two type lists apart", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--stream-failure-injection-rate", "40", "--stream-failure-types", "abort", "stall",
			"--failure-types", "rate_limit", "--stream-failure-after-tokens", "3", "--stream-failure-after-tokens-max", "7"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.StreamFailureInjectionRate).To(Equal(40))
		Expect(config.StreamFailureTypes).To(Equal([]string{common.StreamFailureTypeAbort, common.StreamFailureTypeStall}))
		Expect(config.FailureTypes).To(Equal([]string{common.FailureTypeRateLimit}))
		Expect(config.StreamFailureAfterTokens).To(Equal(3))
		Expect(config.StreamFailureAfterTokensMax).To(Equal(7))
	})

	It("reads the settings from a config file", func() {
		path := writeConfig("model: " + common.TestModelName + "\nstream-failure-injection-rate: 20\n" +
			"stream-failure-types: [disconnect]\nstream-failure-after-tokens: 2\n")
		config, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.StreamFailureInjectionRate).To(Equal(20))
		Expect(config.StreamFailureTypes).To(Equal([]string{common.StreamFailureTypeDisconnect}))
		Expect(config.StreamFailureAfterTokens).To(Equal(2))
	})
})

var _ = Describe("reasoning parser setting", func() {
	It("defaults off and accepts the vLLM flag", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnableReasoningParser).To(BeFalse())

		config, err = createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--enable-reasoning-parser"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnableReasoningParser).To(BeTrue())
	})

	It("allows the flag to override the YAML value", func() {
		path := writeConfig("model: " + common.TestModelName + "\nenable-reasoning-parser: true\n")
		config, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnableReasoningParser).To(BeTrue())

		config, err = createSimConfig([]string{"cmd", "--config", path, "--no-enable-reasoning-parser"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnableReasoningParser).To(BeFalse())
	})
})

var _ = Describe("prompt token ids setting", func() {
	It("defaults off and accepts the vLLM flag", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnablePromptTokenIDs).To(BeFalse())

		config, err = createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--enable-prompt-token-ids"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnablePromptTokenIDs).To(BeTrue())
	})

	It("allows the flag to override the YAML value", func() {
		path := writeConfig("model: " + common.TestModelName + "\nenable-prompt-token-ids: true\n")
		config, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnablePromptTokenIDs).To(BeTrue())

		config, err = createSimConfig([]string{"cmd", "--config", path, "--no-enable-prompt-token-ids"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.EnablePromptTokenIDs).To(BeFalse())
	})
})

var _ = Describe("OTLP traces endpoint setting", func() {
	It("defaults to empty and accepts the vLLM flags", func() {
		config, err := createSimConfig([]string{"cmd", "--model", common.TestModelName})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.OTLPTracesEndpoint).To(BeEmpty())

		config, err = createSimConfig([]string{"cmd", "--model", common.TestModelName,
			"--otlp-traces-endpoint", "http://otel-collector:4317", "--collect-detailed-traces", "all"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.OTLPTracesEndpoint).To(Equal("http://otel-collector:4317"))
	})

	It("allows the flag to override the YAML value", func() {
		path := writeConfig("model: " + common.TestModelName + "\notlp-traces-endpoint: http://from-yaml:4317\n")
		config, err := createSimConfig([]string{"cmd", "--config", path})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.OTLPTracesEndpoint).To(Equal("http://from-yaml:4317"))

		config, err = createSimConfig([]string{"cmd", "--config", path, "--otlp-traces-endpoint", "http://from-flag:4317"})
		Expect(err).NotTo(HaveOccurred())
		Expect(config.OTLPTracesEndpoint).To(Equal("http://from-flag:4317"))
	})
})

var _ = Describe("fake metrics YAML", func() {
	It("reads the total token counters from a config file", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
fake-metrics:
  total-prompt-tokens: 1234
  total-generation-tokens: 567
`)})
		Expect(err).NotTo(HaveOccurred())

		fakeMetrics, ok := config.FakeMetrics.(*VLLMFakeMetrics)
		Expect(ok).To(BeTrue())
		Expect(fakeMetrics.TotalPromptTokens).To(HaveValue(BeEquivalentTo(1234)))
		Expect(fakeMetrics.TotalGenerationTokens).To(HaveValue(BeEquivalentTo(567)))
	})

	It("reads the prompt token source, preemption and external prefix cache counters from a config file", func() {
		config, err := createSimConfig([]string{"cmd", "--config", writeConfig(`
model: test-model
fake-metrics:
  prompt-tokens-by-source:
    local_cache_hit: 300
  prompt-tokens-cached: 400
  num-preemptions: 2
  external-prefix-cache-hits: 100
  external-prefix-cache-queries: 150
`)})
		Expect(err).NotTo(HaveOccurred())

		fakeMetrics, ok := config.FakeMetrics.(*VLLMFakeMetrics)
		Expect(ok).To(BeTrue())
		Expect(fakeMetrics.PromptTokensBySource).To(Equal(map[string]int64{
			"local_compute": 0, "local_cache_hit": 300, "external_kv_transfer": 0}))
		Expect(fakeMetrics.PromptTokensCached).To(HaveValue(BeEquivalentTo(400)))
		Expect(fakeMetrics.NumPreemptions).To(HaveValue(BeEquivalentTo(2)))
		Expect(fakeMetrics.ExternalPrefixCacheHits).To(HaveValue(BeEquivalentTo(100)))
		Expect(fakeMetrics.ExternalPrefixCacheQueries).To(HaveValue(BeEquivalentTo(150)))
	})
})
