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

package tokenizer

import (
	"context"
	"fmt"
	"os"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	dockertypes "github.com/moby/moby/api/types/container"
	crlog "sigs.k8s.io/controller-runtime/pkg/log"

	testcontainers "github.com/testcontainers/testcontainers-go"
	"github.com/testcontainers/testcontainers-go/wait"
)

// hostNetworkEnvKeys are host environment variables forwarded into the render
// container so HuggingFace mirrors and proxies configured on the host reach
// the tokenizer download inside the container.
var hostNetworkEnvKeys = []string{
	"HF_ENDPOINT",
	"HF_TOKEN",
	"HF_HUB_ENDPOINT",
	"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
	"http_proxy", "https_proxy", "no_proxy",
}

// collectHostNetworkEnv returns the subset of hostNetworkEnvKeys that are set
// on the host, suitable for testcontainers.WithEnv.
func collectHostNetworkEnv() map[string]string {
	env := map[string]string{}
	for _, key := range hostNetworkEnvKeys {
		if v := os.Getenv(key); v != "" {
			env[key] = v
		}
	}
	return env
}

// renderContainerEnv forwards the host's network configuration to the render
// container and keeps requests to testcontainers' host alias, which the tests
// use to serve images, out of any proxy configured on the host.
func renderContainerEnv() map[string]string {
	env := collectHostNetworkEnv()
	for _, key := range []string{"NO_PROXY", "no_proxy"} {
		if value := env[key]; value != "" {
			env[key] = value + "," + testcontainers.HostInternal
		} else {
			env[key] = testcontainers.HostInternal
		}
	}
	return env
}

type TokenizerManager struct {
	testTokenizer Tokenizer
	qwenTokenizer Tokenizer
	mmTokenizer   Tokenizer
	cleanupFunc   func()

	logger logr.Logger
}

// creates a new tokenizer manager, each suite creates it's own manager
func NewTokenizerManager() *TokenizerManager {
	return &TokenizerManager{}
}

func (tm *TokenizerManager) TestTokenizer() Tokenizer {
	return tm.testTokenizer
}

func (tm *TokenizerManager) RealTokenizer() Tokenizer {
	return tm.qwenTokenizer
}

func (tm *TokenizerManager) MMTokenizer() Tokenizer {
	return tm.mmTokenizer
}

func (tm *TokenizerManager) Init(ctx context.Context, logger logr.Logger) error {
	tm.logger = logger
	crlog.SetLogger(logger)

	// no need to start a stand alone tokenizer - it will not be used for the test model
	tm.testTokenizer = tm.newSimpleTokenizer(common.TestModelName)

	// run one container for qwen model
	renderURL, cleanup, err := tm.startRenderContainer(ctx, common.QwenModelName)
	if err != nil {
		return err
	}
	tm.cleanupFunc = cleanup

	// don't start a new container - use an existing one
	// renderURL := "http://localhost:8001/"
	// var err error
	// create tokenizer for Qwen model
	// Use longer timeout (30s) for render requests as the container may need time to fully initialize
	tm.qwenTokenizer, err = tm.newHFTokenizer(ctx, logger, renderURL, common.QwenModelName, 30*time.Second, 60*time.Second)
	if err != nil {
		cleanup()
		return err
	}

	// create tokenizer for multimodal model
	tm.mmTokenizer, err = tm.newHFTokenizer(ctx, logger, renderURL, common.QwenModelName, 30*time.Second, 60*time.Second)
	if err != nil {
		cleanup()
		return err
	}

	return nil
}

func (tm *TokenizerManager) Clean() {
	if tm.cleanupFunc != nil {
		tm.cleanupFunc()
	}
}

// RenderToolArgs configure the render service for tool calling, as a vLLM
// that serves tools is. The simulator forwards a request's tools and
// tool_choice, and vLLM rejects tools without an explicit tool_choice:"none"
// unless these are set.
var RenderToolArgs = []string{"--enable-auto-tool-choice", "--tool-call-parser=hermes"}

// starts a docker container which runs cpu vLLM in render mode (vllm serve)
// returns the HTTP base URL (http://host:port), cleanup function and error
func (tm *TokenizerManager) startRenderContainer(ctx context.Context, model string, extraArgs ...string) (string, func(), error) {
	container, err := testcontainers.Run(ctx,
		"vllm/vllm-openai-cpu:v0.34.0",
		testcontainers.WithExposedPorts("8000/tcp"),
		testcontainers.WithEntrypoint("vllm"),
		testcontainers.WithCmd(append([]string{"launch", "render", model, "--port=8000"}, extraArgs...)...),
		testcontainers.WithTmpfs(map[string]string{"/.cache": "rw"}),
		testcontainers.WithEnv(renderContainerEnv()),
		// The container reaches servers started by the test process, e.g. the
		// image server a test sends as a URL, through this alias. host-gateway
		// is a Docker special value that resolves to the host.
		testcontainers.WithHostConfigModifier(func(hostConfig *dockertypes.HostConfig) {
			hostConfig.ExtraHosts = append(hostConfig.ExtraHosts,
				testcontainers.HostInternal+":host-gateway")
		}),
		testcontainers.WithWaitStrategy(
			wait.ForHTTP("/health").
				WithPort("8000/tcp").
				WithStartupTimeout(10*time.Minute),
		),
	)
	if err != nil {
		return "", nil, fmt.Errorf("failed to start render container: %w", err)
	}

	// get mapped port
	mappedPort, err := container.MappedPort(ctx, "8000")
	if err != nil {
		_ = container.Terminate(context.Background())
		return "", nil, fmt.Errorf("failed to get mapped port: %w", err)
	}

	// get host
	host, err := container.Host(ctx)
	if err != nil {
		_ = container.Terminate(context.Background())
		return "", nil, fmt.Errorf("failed to get container host: %w", err)
	}

	address := fmt.Sprintf("http://%s:%s", host, mappedPort.Port())

	cleanup := func() {
		// use another context for cleanup in case the original ctx was cancelled
		if err := container.Terminate(context.Background()); err != nil {
			fmt.Printf("failed to terminate render container: %s\n", err)
		}
	}

	return address, cleanup, nil
}

// create Simple Tokenizer
func (tm *TokenizerManager) newSimpleTokenizer(model string) *SimpleTokenizer {
	tm.logger.Info("Model is not a real HF model, using simulated tokenizer", "model", model)
	return NewSimpleTokenizer()
}

// create HF Tokenizer
func (tm *TokenizerManager) newHFTokenizer(ctx context.Context, logger logr.Logger, renderURL, model string,
	timeout, mmTimeout time.Duration) (*HFTokenizer, error) {
	tm.logger.V(logging.DEBUG).Info("Creating HF tokenizer", "renderURL", renderURL)
	return NewHFTokenizer(ctx, logger, renderURL, model, timeout, mmTimeout)
}
