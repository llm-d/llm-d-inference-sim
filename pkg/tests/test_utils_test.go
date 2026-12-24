/*
Copyright 2025 The llm-d-inference-sim Authors.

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

// Contains helper functions for various tests in this package
// The name ends with "_test" to be able to use the suite's tokenizerManager

package tests

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-zeromq/zmq4"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine"
	"github.com/llm-d/llm-d-inference-sim/pkg/engine/vllm"
	"github.com/llm-d/llm-d-inference-sim/pkg/simulator"
	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
	"github.com/valyala/fasthttp/fasthttputil"
	"k8s.io/klog/v2"

	"github.com/onsi/ginkgo/v2"
	"github.com/onsi/gomega"
)

const (
	baseURL         = "http://localhost/v1"
	testUserMessage = "This is a test."
	metricsUrl      = "http://localhost/metrics"
	adminConfigURL  = "http://localhost/admin/config"
)

var userMsgTokens int64
var userMsgChatTokens int64

// scrapeMetrics reads /metrics and returns the body, asserting the call
// succeeded against the passed-in Gomega so it can be used inside a polling
// closure.
func scrapeMetrics(g gomega.Gomega, client *http.Client) string {
	resp, err := client.Get(metricsUrl)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	defer func() { _ = resp.Body.Close() }()
	g.Expect(resp.StatusCode).To(gomega.Equal(http.StatusOK))

	data, err := io.ReadAll(resp.Body)
	g.Expect(err).NotTo(gomega.HaveOccurred())
	return string(data)
}

// sampleMetrics scrapes /metrics once. For tests that sample a time-varying
// fake-metrics generator on a fixed schedule, where the sampling cadence is
// the thing under test and retrying would change what is measured. Everything
// else wants eventuallyMetrics or consistentlyMetrics.
func sampleMetrics(client *http.Client) string {
	return scrapeMetrics(gomega.Default, client)
}

// eventuallyMetrics scrapes /metrics until check passes, for assertions that
// metrics converge on a value once asynchronous updates land.
func eventuallyMetrics(client *http.Client, check func(g gomega.Gomega, metricsData string)) {
	eventuallyMetricsWithin(client, 2*time.Second, check)
}

// eventuallyMetricsWithin is eventuallyMetrics with an explicit timeout, for
// states that take longer to reach than the default allows.
func eventuallyMetricsWithin(client *http.Client, timeout time.Duration, check func(g gomega.Gomega, metricsData string)) {
	gomega.Eventually(func(g gomega.Gomega) {
		check(g, scrapeMetrics(g, client))
	}).WithTimeout(timeout).WithPolling(25 * time.Millisecond).Should(gomega.Succeed())
}

// consistentlyMetrics requires check to hold on every scrape for the full
// duration, for assertions that a value stays within a range or does not
// change at all. Eventually would retry a violating sample away.
func consistentlyMetrics(client *http.Client, check func(g gomega.Gomega, metricsData string)) {
	gomega.Consistently(func(g gomega.Gomega) {
		check(g, scrapeMetrics(g, client))
	}).WithTimeout(time.Second).WithPolling(50 * time.Millisecond).Should(gomega.Succeed())
}

// eventuallyThenConsistentlyMetrics waits for check to hold and then requires
// it to keep holding. Use it after a fake-metrics update: POST /admin/config
// returns once the update is enqueued, and the updater goroutines unregister
// each collector before recreating it, so a bare consistentlyMetrics can scrape
// the window where a metric reads as absent or still carries its old value.
func eventuallyThenConsistentlyMetrics(client *http.Client, check func(g gomega.Gomega, metricsData string)) {
	eventuallyMetrics(client, check)
	consistentlyMetrics(client, check)
}

// Starts server in the given mode, no additional arguments or environment variables
func startServer(ctx context.Context, mode string) (*http.Client, error) {
	return startServerWithArgsAndEnv(ctx, mode, nil, nil)
}

// Starts server in the given mode and environment variables
// nolint
func startServerWithEnv(ctx context.Context, mode string, envs map[string]string) (*http.Client, error) {
	return startServerWithArgsAndEnv(ctx, mode, nil, envs)
}

// Starts server according to the given arguments
func startServerWithArgs(ctx context.Context, args []string) (*http.Client, error) {
	return startServerWithArgsAndEnv(ctx, "", args, nil)
}

// Starts server according the given parameters: mode, arguments and environment
// if args are defined - the mode parameter is discarded, value from args is used
func startServerWithArgsAndEnv(ctx context.Context, mode string, args []string, envs map[string]string) (*http.Client, error) {
	_, _, c, err := startServerHelper(ctx, mode, args, envs)
	return c, err
}

// resolveEngine picks the engine backend the same way main does, so a test
// that passes --engine in its args gets that engine rather than the default.
// Callers must set os.Args first, since that is where the engine name is read
// from.
func resolveEngine() (engine.Engine, error) {
	name, err := common.ResolveEngineName()
	if err != nil {
		return nil, err
	}
	return engine.Select(name)
}

// suiteEngine is the engine the suite itself was invoked with, so SIM_ENGINE
// still selects one for the specs that do not name an engine. Resolved once,
// before any spec has rewritten os.Args; an unresolvable name is left to fail
// where a spec starts a server, with the error the server itself reports.
var suiteEngine = func() string {
	name, err := common.ResolveEngineName()
	if err != nil {
		return common.DefaultEngineName
	}
	return name
}()

// currentEngine is the engine the simulator is started with when a spec's own
// arguments do not name one. forEachEngine flips it, so a spec covers several
// engines without threading the name through its arguments.
var currentEngine = suiteEngine

const vllmEngine = "vllm"

// withEngine pins a container without leaking its selection to other specs.
func withEngine(name string, body func()) func() {
	return func() {
		ginkgo.BeforeEach(func() {
			previous := currentEngine
			currentEngine = name
			ginkgo.DeferCleanup(func() { currentEngine = previous })
		})
		body()
	}
}

// forEachEngine wraps a container body so it runs once per registered engine.
// For specs that exercise only the engine-neutral surface: the
// OpenAI-compatible endpoints, the latency model, and response generation. A
// spec asserting on metrics, LoRA adapters, the KV cache, or an engine's native
// routes must stay outside it, since those are what an engine owns.
func forEachEngine(body func()) func() {
	return func() {
		for _, name := range engine.Names() {
			ginkgo.Context("engine "+name, withEngine(name, body))
		}
	}
}

// flatError holds the fields an engine may put at the top level of an error
// body instead of inside an "error" envelope. The OpenAI client fills its own
// Message and Type from that envelope alone, which sglang does not use for a
// non-streaming response, so a spec that runs under both engines must read
// neither field directly.
type flatError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}

// readFlatError parses the body of apiErr, restoring it afterwards so that
// reading one field does not consume the body the next reader needs.
func readFlatError(apiErr *openai.Error) flatError {
	var parsed flatError
	if apiErr.Response == nil || apiErr.Response.Body == nil {
		return parsed
	}
	body, err := io.ReadAll(apiErr.Response.Body)
	if err != nil {
		return parsed
	}
	apiErr.Response.Body = io.NopCloser(bytes.NewReader(body))
	if err := json.Unmarshal(body, &parsed); err != nil {
		return flatError{}
	}
	return parsed
}

// errorMessage returns the human-readable message of an API error, whichever
// error wire format the active engine emitted.
func errorMessage(apiErr *openai.Error) string {
	if apiErr.Message != "" {
		return apiErr.Message
	}
	return readFlatError(apiErr).Message
}

// errorType returns the error type of an API error, whichever error wire format
// the active engine emitted.
func errorType(apiErr *openai.Error) string {
	if apiErr.Type != "" {
		return apiErr.Type
	}
	return readFlatError(apiErr).Type
}

// expectMatchedStop asserts sglang's matched_stop convention on a raw JSON
// completion choice: present and null under sglang, absent under every other
// engine. A real (non-null) value needs stop-sequence matching, which no
// engine simulates yet.
func expectMatchedStop(choice map[string]any) {
	matchedStop, hasMatchedStop := choice["matched_stop"]
	if currentEngine == "sglang" {
		gomega.Expect(hasMatchedStop).To(gomega.BeTrue())
		gomega.Expect(matchedStop).To(gomega.BeNil())
	} else {
		gomega.Expect(hasMatchedStop).To(gomega.BeFalse())
	}
}

// engineFlags are the flags the registered engines declare for those fields (see
// each engine's flags.go). A new engine's row belongs here along with it, which
// is what every spec using fieldFlag then runs under.
var engineFlags = map[string]map[string]string{
	vllmEngine: {
		common.FieldContextWindow: "--max-model-len",
		common.FieldConcurrency:   "--max-num-seqs",
		common.FieldQueueLength:   "--max-waiting-queue-length",
	},
	"sglang": {
		common.FieldContextWindow: "--context-length",
		common.FieldConcurrency:   "--max-running-requests",
		common.FieldQueueLength:   "--max-queued-requests",
	},
}

// engineQueueFullStatus is the status each registered engine rejects a request
// with when the waiting queue is full.
var engineQueueFullStatus = map[string]int{
	vllmEngine: http.StatusTooManyRequests,
	"sglang":   http.StatusServiceUnavailable,
}

// queueFullStatus returns the full-queue status of the engine the next server is
// started with.
func queueFullStatus() int {
	status, known := engineQueueFullStatus[currentEngine]
	gomega.Expect(known).To(gomega.BeTrue(),
		"the %s engine declares no status in engineQueueFullStatus", currentEngine)
	return status
}

// expectedErrorType returns the type the active engine gives a non-streaming
// error with the given status on the OpenAI-shaped routes.
func expectedErrorType(code int) string {
	if currentEngine == "sglang" && code == http.StatusServiceUnavailable {
		return "503"
	}
	return api.ErrorCodeToType(code)
}

// engineFlag returns the flag that sets the given field under the engine the next
// server is started with.
func engineFlag(field string) string {
	flag, known := engineFlags[currentEngine][field]
	gomega.Expect(known).To(gomega.BeTrue(),
		"the %s engine declares no %s flag in fieldFlags", currentEngine, field)
	return flag
}

// apiErrorFromBody parses an error response body, which an engine frames either
// inside an "error" envelope or with the error's own fields at the top level.
func apiErrorFromBody(body []byte) api.Error {
	var envelope api.ErrorResponse
	if err := json.Unmarshal(body, &envelope); err == nil && envelope.Error.Code != 0 {
		return envelope.Error
	}
	var flat api.Error
	gomega.Expect(json.Unmarshal(body, &flat)).To(gomega.Succeed(), "body: %s", string(body))
	return flat
}

// nolint
func startServerHandle(ctx context.Context, mode string, args []string, envs map[string]string) (*simulator.Simulator,
	*communication.Communication, *http.Client, error) {
	return startServerHelper(ctx, mode, args, envs)
}

func startServerHelper(ctx context.Context, mode string, args []string, envs map[string]string) (*simulator.Simulator,
	*communication.Communication, *http.Client, error) {
	oldArgs := os.Args
	defer func() {
		os.Args = oldArgs
	}()

	if args != nil {
		os.Args = args
	} else {
		os.Args = []string{"cmd", "--model", common.TestModelName, "--mode", mode}
	}
	// Appended rather than built into the args above, so a spec keeps its own
	// --engine when it has one and every other spec follows forEachEngine.
	// Copied first, since os.Args may alias the caller's own slice.
	if len(common.GetParamValueFromArgs("engine")) == 0 {
		os.Args = append(slices.Clone(os.Args), "--engine", currentEngine)
	}

	if envs != nil {
		for k, v := range envs {
			err := os.Setenv(k, v)
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
		}

		defer func() {
			for k := range envs {
				err := os.Unsetenv(k)
				gomega.Expect(err).NotTo(gomega.HaveOccurred())
			}
		}()
	}

	logger := klog.Background()

	s, err := simulator.New(logger)
	if err != nil {
		return nil, nil, nil, err
	}
	eng, err := resolveEngine()
	if err != nil {
		return nil, nil, nil, err
	}
	config, err := common.ParseCommandParamsAndLoadConfig(eng)
	if err != nil {
		return nil, nil, nil, err
	}
	s.Context.SetConfig(config)
	s.Context.Engine = eng

	// Use test tokenizers for normal test cases.
	gomega.Expect(config.Model).To(gomega.BeElementOf(common.TestModelName, common.QwenModelName))
	switch config.Model {
	case common.TestModelName:
		s.Context.Tokenizer = tokenizerMngr.TestTokenizer()
	case common.QwenModelName:
		s.Context.Tokenizer = tokenizerMngr.RealTokenizer()
	}

	// calculate number of tokens for user message,
	tokens, _, err := s.Context.Tokenizer.RenderText(testUserMessage)
	if err != nil {
		return nil, nil, nil, err
	}
	userMsgTokens = int64(len(tokens))
	// calculate number of tokens for user message as chat/completions
	messages := []api.Message{
		{Role: api.RoleUser,
			Content: api.ChatComplContent{Raw: testUserMessage}}}
	tokens, _, _, err = s.Context.Tokenizer.RenderMessages(messages, api.RenderTools{}, "")
	if err != nil {
		return nil, nil, nil, err
	}
	userMsgChatTokens = int64(len(tokens))

	if err := s.InitializeSim(ctx); err != nil {
		return nil, nil, nil, err
	}

	listener := fasthttputil.NewInmemoryListener()
	comm := communication.New(logger, s, &s.Context)

	ginkgo.DeferCleanup(func() {
		listener.Close() //nolint:errcheck
		s.Stop()
	})
	// Registered after the cleanup above, so that it runs first: cancelling
	// ctx shuts the server down, which also ends a stalled stream.
	ctx, cancel := context.WithCancel(ctx)
	ginkgo.DeferCleanup(cancel)

	// start the http server
	go func() {
		if err := comm.StartHTTPServer(ctx, listener, eng); err != nil {
			logger.Error(err, "error starting server")
		}
	}()

	return s, comm, &http.Client{
		Transport: &http.Transport{
			DialContext: func(_ context.Context, _, _ string) (net.Conn, error) {
				return listener.Dial()
			},
			TLSClientConfig: &tls.Config{
				InsecureSkipVerify: true,
			},
		},
	}, nil
}

// startDataParallelServers parses the given args, calls simulator.Start to obtain
// one simulator per data-parallel rank, and wires each rank to its own
// in-memory HTTP listener. It returns one *http.Client per rank, each dialling
// exclusively into its own server. Cleanup (listener + sim shutdown) is
// registered via DeferCleanup.
func startDataParallelServers(ctx context.Context, args []string, envs ...map[string]string) ([]*http.Client, error) {
	oldArgs := os.Args
	defer func() { os.Args = oldArgs }()
	os.Args = args

	if len(envs) > 0 && envs[0] != nil {
		for k, v := range envs[0] {
			if err := os.Setenv(k, v); err != nil {
				return nil, err
			}
		}
		defer func() {
			for k := range envs[0] {
				gomega.Expect(os.Unsetenv(k)).To(gomega.Succeed())
			}
		}()
	}

	eng, err := resolveEngine()
	if err != nil {
		return nil, err
	}
	config, err := common.ParseCommandParamsAndLoadConfig(eng)
	if err != nil {
		return nil, err
	}

	logger := klog.Background()

	sims, err := simulator.Start(ctx, config, logger, eng)
	if err != nil {
		return nil, err
	}

	clients := make([]*http.Client, len(sims))
	for rank, sim := range sims {
		listener := fasthttputil.NewInmemoryListener()
		comm := communication.New(logger, sim, &sim.Context)

		ginkgo.DeferCleanup(func() {
			listener.Close() //nolint:errcheck
			sim.Stop()
		})

		go func() {
			if err := comm.StartHTTPServer(ctx, listener, eng); err != nil {
				logger.Error(err, "error starting server")
			}
		}()

		clients[rank] = &http.Client{
			Transport: &http.Transport{
				DialContext: func(_ context.Context, _, _ string) (net.Conn, error) {
					return listener.Dial()
				},
				TLSClientConfig: &tls.Config{InsecureSkipVerify: true}, //nolint:gosec
			},
		}
	}

	return clients, nil
}

// startSinglePortDataParallelServer starts every rank of a
// --data-parallel-single-port configuration behind one in-memory listener and
// returns a client for it and the simulator of each rank.
func startSinglePortDataParallelServer(ctx context.Context, args []string) (*http.Client, []*simulator.Simulator, error) {
	oldArgs := os.Args
	defer func() { os.Args = oldArgs }()
	os.Args = args

	eng, err := resolveEngine()
	if err != nil {
		return nil, nil, err
	}
	config, err := common.ParseCommandParamsAndLoadConfig(eng)
	if err != nil {
		return nil, nil, err
	}

	logger := klog.Background()

	sims, err := simulator.Start(ctx, config, logger, eng)
	if err != nil {
		return nil, nil, err
	}

	comms := make([]*communication.Communication, len(sims))
	for rank, sim := range sims {
		comms[rank] = communication.New(logger, sim, &sim.Context)
		ginkgo.DeferCleanup(sim.Stop)
	}
	comms[0].ServeRanks(comms)

	listener := fasthttputil.NewInmemoryListener()
	ginkgo.DeferCleanup(func() { listener.Close() }) //nolint:errcheck
	go func() {
		if err := comms[0].StartHTTPServer(ctx, listener, eng); err != nil {
			logger.Error(err, "error starting server")
		}
	}()

	return &http.Client{
		Transport: &http.Transport{
			DialContext: func(_ context.Context, _, _ string) (net.Conn, error) {
				return listener.Dial()
			},
		},
	}, sims, nil
}

// startServerForLatencyTest - starts server configured according the given latency parameters in echo modes
func startServerForLatencyTest(modelName string, ttft int, prefillTimePerToken int, interTokenLatency int, kvcacheTransferLatency int, kvCacheTransferTimePerToken int) *http.Client {
	ctx := context.TODO()

	args := []string{"cmd", "--model", modelName, "--mode", common.ModeEcho,
		"--kv-cache-transfer-latency", fmt.Sprintf("%dms", kvcacheTransferLatency),
		"--kv-cache-transfer-time-per-token", fmt.Sprintf("%dms", kvCacheTransferTimePerToken),
		"--time-to-first-token", fmt.Sprintf("%dms", ttft),
		"--prefill-time-per-token", fmt.Sprintf("%dms", prefillTimePerToken),
		"--inter-token-latency", fmt.Sprintf("%dms", interTokenLatency),
	}

	client, err := startServerWithArgs(ctx, args)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())

	return client
}

func singleRequestLatencyTest(ttft int, prefillTimePerToken int, interTokenLatency int, kvcacheTransferLatency int,
	kvCacheTransferTimePerToken int, isStreaming bool, numOfTokens int, doRemotePrefill bool) {
	client := startServerForLatencyTest(common.TestModelName, ttft, prefillTimePerToken, interTokenLatency, kvcacheTransferLatency, kvCacheTransferTimePerToken)
	sendCompletionsRequestForLatencyTest(client, common.TestModelName, testUserMessage, isStreaming, doRemotePrefill)
	checkLatencyMetrics(client, common.TestModelName, numOfTokens, numOfTokens, ttft, prefillTimePerToken, interTokenLatency, kvcacheTransferLatency,
		kvCacheTransferTimePerToken, doRemotePrefill)

}

// sendCompletionsRequestForLatencyTest sends completion request according the given parameters
// uses http.Post and not openai-api function because vllm specific fields should be sent
//
//nolint:unparam // modelName/prompt are kept as parameters to allow future variations.
func sendCompletionsRequestForLatencyTest(client *http.Client, modelName string, prompt string, isStreaming bool,
	doRemotePrefill bool) (time.Duration, time.Duration) {
	// send completions request using http post because disagregated PD fields should be included
	// Test with raw HTTP to verify the error response format
	req := &api.TextCompletionsParsedRequest{Prompt: []api.PromptInput{{Text: prompt}}}
	req.KVParams = &api.KVTransferParams{DoRemotePrefill: doRemotePrefill}
	req.Model = modelName
	req.Stream = isStreaming

	body, err := json.Marshal(req)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())

	start := time.Now()
	resp, err := client.Post("http://localhost/v1/completions", "application/json", strings.NewReader(string(body)))
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	defer func() {
		err := resp.Body.Close()
		gomega.Expect(err).NotTo(gomega.HaveOccurred())
	}()
	ttft := time.Since(start)
	if isStreaming {
		reader := bufio.NewReader(resp.Body)
		for {
			_, err := reader.ReadString('\n')
			if err == io.EOF {
				break
			}
			gomega.Expect(err).NotTo(gomega.HaveOccurred())
		}
	}
	totalTime := time.Since(start)
	return ttft, totalTime
}

// sendSimpleChatRequest starts server using the given environment variables and sends one chat completions request
func sendSimpleChatRequest(envs map[string]string, streaming bool) *http.Response {
	ctx := context.TODO()

	client, err := startServerWithEnv(ctx, common.ModeRandom, envs)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())

	openaiclient, params := getOpenAIClientAndChatParams(client, common.TestModelName, testUserMessage, streaming)
	var httpResp *http.Response
	resp, err := openaiclient.Chat.Completions.New(ctx, params, option.WithResponseInto(&httpResp))
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.Expect(resp).NotTo(gomega.BeNil())

	gomega.Expect(resp.Choices).ShouldNot(gomega.BeEmpty())
	gomega.Expect(string(resp.Object)).To(gomega.Equal(api.ChatCompletionObject))

	return httpResp
}

// sendSimpleEmbeddingsRequest starts server using the given environment variables and sends one embeddings request to /v1/embeddings
func sendSimpleEmbeddingsRequest(envs map[string]string) *http.Response {
	ctx := context.TODO()

	client, err := startServerWithEnv(ctx, common.ModeRandom, envs)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())

	openaiclient := openai.NewClient(
		option.WithBaseURL(baseURL),
		option.WithHTTPClient(client),
		option.WithMaxRetries(0))

	params := openai.EmbeddingNewParams{
		Input: openai.EmbeddingNewParamsInputUnion{
			OfString: param.NewOpt(testUserMessage),
		},
		Model: common.TestModelName,
	}
	var httpResp *http.Response
	resp, err := openaiclient.Embeddings.New(ctx, params, option.WithResponseInto(&httpResp))
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.Expect(resp).NotTo(gomega.BeNil())
	gomega.Expect(resp.Data).NotTo(gomega.BeEmpty())

	return httpResp
}

// getOpenAIClientAndChatParams - creates an openai client and params for /chat/completions call based on the given parameters
func getOpenAIClientAndChatParams(client option.HTTPClient, model string, message string,
	streaming bool) (openai.Client, openai.ChatCompletionNewParams) {
	openaiclient := openai.NewClient(
		option.WithBaseURL(baseURL),
		option.WithHTTPClient(client),
		option.WithMaxRetries(0))

	params := openai.ChatCompletionNewParams{
		Messages: []openai.ChatCompletionMessageParamUnion{
			openai.UserMessage(message),
		},
		Model: model,
	}
	if streaming {
		params.StreamOptions = openai.ChatCompletionStreamOptionsParam{IncludeUsage: param.NewOpt(true)}
	}
	return openaiclient, params
}

// nolint
// getOpenAIClientAndCompletionParams - creates an openai client and params for /completions call based on the given parameters
func getOpenAIClientAndCompletionParams(client option.HTTPClient, model string, message string,
	streaming bool) (openai.Client, openai.CompletionNewParams) {
	openaiclient := openai.NewClient(
		option.WithBaseURL(baseURL),
		option.WithHTTPClient(client))

	params := openai.CompletionNewParams{
		Prompt: openai.CompletionNewParamsPromptUnion{
			OfString: openai.String(message),
		},
		Model: openai.CompletionNewParamsModel(model),
	}
	if streaming {
		params.StreamOptions = openai.ChatCompletionStreamOptionsParam{IncludeUsage: param.NewOpt(true)}
	}
	return openaiclient, params
}

// getOpenAIClientAndResponsesParams creates an openai client and params for /v1/responses call with a string input.
// Pass a non-empty instructions string to set a system prompt.
func getOpenAIClientAndResponsesParams(client option.HTTPClient, model string, message string, instructions ...string) (openai.Client, responses.ResponseNewParams) {
	openaiclient := openai.NewClient(
		option.WithBaseURL(baseURL),
		option.WithHTTPClient(client),
		option.WithMaxRetries(0))

	params := responses.ResponseNewParams{
		Model: model,
		Input: responses.ResponseNewParamsInputUnion{
			OfString: param.NewOpt(message),
		},
	}
	if len(instructions) > 0 && instructions[0] != "" {
		params.Instructions = param.NewOpt(instructions[0])
	}
	return openaiclient, params
}

// isLoraMetricPresent checks if a matching metric exists
// metrics: the list of metrics
// running: list of loras in running_lora_adapters, the order does not matter
// waiting: list of loras in waiting_lora_adapters, the order does not matter
func isLoraMetricPresent(metrics []string, running, waiting []string) bool {
	return findLoraMetric(metrics, running, waiting) != ""
}

// getLoraTimestamp returns timestamp or nil, error
func getLoraTimestamp(metrics []string, running, waiting []string) (*float64, error) {
	metric := findLoraMetric(metrics, running, waiting)
	if metric == "" {
		return nil, nil // not found
	}
	return extractTimestamp(metric)
}

// extractTimestamp gets timestamp from the given metric
func extractTimestamp(metric string) (*float64, error) {
	// Extract timestamp: last part after space
	parts := strings.Split(metric, " ")
	if len(parts) < 2 {
		return nil, errors.New("invalid metric format")
	}
	timestampStr := parts[len(parts)-1]
	timestamp, err := strconv.ParseFloat(timestampStr, 64)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())

	return &timestamp, nil
}

func getLoraValidTimestamp(metrics []string, running, waiting []string) float64 {
	timestamp, err := getLoraTimestamp(metrics, running, waiting)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.Expect(timestamp).ToNot(gomega.BeNil())
	return *timestamp
}

func getLastLoraMetrics(metricsData []string) ([]string, error) {
	lastTimestamp := float64(0)
	var lastMetrics []string
	for _, metric := range metricsData {
		if strings.HasPrefix(metric, vllm.VLLMLoRARequestsMetricName) {
			timestamp, err := extractTimestamp(metric)
			if err != nil {
				return nil, err
			}
			if lastTimestamp > *timestamp {
				continue
			}
			lastTimestamp = *timestamp
			if lastTimestamp < *timestamp {
				lastMetrics = make([]string, 0)
			}
			lastMetrics = append(lastMetrics, metric)
		}
	}
	return lastMetrics, nil
}

// findLoraMetric finds the relevant metric by comparing with the given loras sets (ignoring order)
// metrics: lines of metrics
// running: list of running loras to find
// waiting: list of waiting loras to find
// Looks for a line with the given running and waiting loras sets, the comparison is order agnostic.
// Return metric should match in both running and waiting sets.
// E.g. for input running=["l1", "l2", "l3"] and waiting=[] will return metric
// with running_lora_adapters=["l3", "l1", "l2"] and waiting_lora_adapters=[]
func findLoraMetric(metrics []string, running, waiting []string) string {
	// sort input arrays before compare, create string of all values, separated by comma
	sort.Strings(running)
	sort.Strings(waiting)
	runStr := strings.Join(running, ",")
	waitStr := strings.Join(waiting, ",")

	// regex to extract lora metrics and values
	re := regexp.MustCompile(`vllm:lora_requests_info\{.*running_lora_adapters="([^"]*)".*waiting_lora_adapters="([^"]*)".*\}\s+([0-9.e\+\-]+)`)
	for _, metric := range metrics {
		matches := re.FindStringSubmatch(metric)
		if len(matches) == 4 {
			// this line contains loraInfo metric, check running and waiting loras lists
			// split and sort metric's running and waiting loras lists for the comparison
			metricRun := splitString(matches[1])
			metricWait := splitString(matches[2])
			sort.Strings(metricRun)
			sort.Strings(metricWait)
			// if both lists are the same - return the metric
			if strings.Join(metricRun, ",") == runStr && strings.Join(metricWait, ",") == waitStr {
				return metric
			}
		} // if the metric is not in the required format - skip it
	}

	// required metric was not found
	return ""
}

// splits the given string to array of strings with separator = ","
func splitString(str string) []string {
	if str == "" {
		return []string{}
	}
	return strings.Split(str, ",")
}

// findMetric returns the value for the first metrics with the given prefix or an empty string if not found
func findMetric(metrics []string, metricPrefix string) string {
	// regex to extract metrics and values
	for _, metric := range metrics {
		if strings.Contains(metric, metricPrefix) {
			arr := strings.Split(metric, " ")
			if len(arr) == 2 {
				return arr[1]
			}
			break
		}
	}
	// required metric was not found
	return ""
}

// findIntMetric returns the value for the first metrics with the given prefix as int or nil if not found
func findIntMetric(metrics []string, metricPrefix string) *int {
	valueStr := findMetric(metrics, metricPrefix)
	if valueStr == "" {
		return nil
	}

	val, err := strconv.Atoi(valueStr)
	if err != nil {
		return nil
	}
	return &val
}

// findFloatMetric returns the value for the first metrics with the given prefix as float or nil if not found
func findFloatMetric(metrics []string, metricPrefix string) *float64 {
	valueStr := findMetric(metrics, metricPrefix)
	if valueStr == "" {
		return nil
	}

	val, err := strconv.ParseFloat(valueStr, 64)
	if err != nil {
		return nil
	}
	return &val
}

// getFloatBucketMetricLine builds a string which will define bucket metric line for the given parameters
// model the model name
// metrics the metric name
// bucketBoundary the upper bucket boundary, Inf(1) defines the last bucket
// count bucket samples count
func getFloatBucketMetricLine(model string, metric string, bucketBoundary float64, count int) string {
	return fmt.Sprintf("%s %d", getFloatBucketMetricPrefix(model, metric, bucketBoundary), count)
}

func getCountMetricPrefix(model string, metric string) string {
	return fmt.Sprintf("%s{model_name=\"%s\"}", metric, model)
}

func getCountMetricLine(model string, metric string, count float64) string {
	return fmt.Sprintf("%s %g", getCountMetricPrefix(model, metric), count)
}

// same as getFloatBucketMetricLine but without the value part
func getFloatBucketMetricPrefix(model string, metric string, bucketBoundary float64) string {
	bucketBoundStr := "+Inf"
	if bucketBoundary != math.Inf(1) {
		bucketBoundStr = fmt.Sprintf("%g", bucketBoundary)
	}
	return fmt.Sprintf("%s_bucket{model_name=\"%s\",le=\"%s\"}", metric, model, bucketBoundStr)
}

// checkBucketBoundary checks that the given bucket's samples count is valid according the given parameters
// Scenario is a single request, so buckets counts could be 0 or 1.
// Buckets lower than the expected value should have count 0, other buckets - count 1.
// Important note: since metrics represent real timing, it could be a little bit higher than the expected,
// which is based on the pure latencies calculations, on in case the expected value is equal or very close to the
// upper boundary we can get any value (0 or 1), in this case we don't check this bucket
// metrics the full metrics response
// modelName the model name
// metricName the specific metric name
// bucketBoundary the upper boundary of the required bucket
// prevBoundary the upper boundary of the previous bucket
// expectedValue expected value in the histogram
func checkBucketBoundary(g gomega.Gomega, metrics string, modelName string, metricName string, bucketBoundary float64,
	prevBoundary float64, expectedValue float64) {
	if expectedValue > prevBoundary && bucketBoundary >= expectedValue && (bucketBoundary-expectedValue) < 0.005 {
		// expected time is too close to the bucket's boundary
		// it's possiblt that in theory we expect 1 in this bucket but will get 0 and this situation is ok
		// since there is some additional calculation time
		fmt.Printf("Expected value is too close to the boundary - skip test for this bucket (%.4f - %.4f] and expected value %.4f\n",
			prevBoundary, bucketBoundary, expectedValue)
		return
	}
	expectedCount := 0
	if bucketBoundary > expectedValue {
		expectedCount = 1
	}
	g.Expect(metrics).To(gomega.ContainSubstring(getFloatBucketMetricLine(modelName, metricName, bucketBoundary, expectedCount)))
}

// checkLatencyMetrics sends /metrics request and checks that latency related values are valid
// client the http client to be used for request send
// modelName the model name
// numOfOutputTokens number of tokens in the output of the completion request we want to validate
// ttft time to first token parameter
// prefillTimePerToken prefill time per input tokens
// interTokenLatency processing time per output token
func checkLatencyMetrics(client *http.Client, modelName string, numOfInputTokens int, numOfOutputTokens int, ttft int,
	prefillTimePerToken int, interTokenLatency int, kvcacheTransferLatency int, kvCacheTransferTimePerToken int, doRemotePrefill bool) {
	expectedPrefillTimeInSecs := 0.0
	expectedQueueTimeInSecs := 0.0
	if doRemotePrefill {
		// when doRemotePrefill is true, this means that this is decode request and prefill was executed on remote vllm:
		// it waits in the queue for the KV transfer, and its prefill is one decode step
		expectedPrefillTimeInSecs = float64(interTokenLatency) / 1000
		if kvcacheTransferLatency != 0 {
			expectedQueueTimeInSecs = float64(kvcacheTransferLatency) / 1000
		} else {
			expectedQueueTimeInSecs = float64(kvCacheTransferTimePerToken*numOfInputTokens) / 1000
		}
	} else {
		if ttft > 0 {
			// time-to-first-token overwrites calculation of prefill time based on number of input tokens
			expectedPrefillTimeInSecs = float64(ttft) / 1000

		} else {
			expectedPrefillTimeInSecs = float64(numOfInputTokens*prefillTimePerToken) / 1000
		}
	}
	expectedDecodeTimeInSecs := float64(interTokenLatency*(numOfOutputTokens-1)) / 1000
	expectedE2ELatency := expectedQueueTimeInSecs + expectedPrefillTimeInSecs + expectedDecodeTimeInSecs

	eventuallyMetrics(client, func(g gomega.Gomega, metricsData string) {
		prevBoundary := math.Inf(-1)

		for _, bucketBoundary := range common.RequestLatencyBucketsBoundaries {
			checkBucketBoundary(g, metricsData, modelName, vllm.VLLMReqQueueTimeMetricName, bucketBoundary, prevBoundary, expectedQueueTimeInSecs)
			checkBucketBoundary(g, metricsData, modelName, vllm.VLLMPrefillTimeMetricName, bucketBoundary, prevBoundary, expectedPrefillTimeInSecs)
			checkBucketBoundary(g, metricsData, modelName, vllm.VLLMDecodeTimeMetricName, bucketBoundary, prevBoundary, expectedDecodeTimeInSecs)
			checkBucketBoundary(g, metricsData, modelName, vllm.VLLME2EReqLatencyMetricName, bucketBoundary, prevBoundary, expectedE2ELatency)

			prevBoundary = bucketBoundary
		}
		// check the last bucket
		lastBoundary := common.RequestLatencyBucketsBoundaries[len(common.RequestLatencyBucketsBoundaries)-1]
		checkBucketBoundary(g, metricsData, modelName, vllm.VLLMReqQueueTimeMetricName, math.Inf(1), lastBoundary, expectedQueueTimeInSecs)
		checkBucketBoundary(g, metricsData, modelName, vllm.VLLMPrefillTimeMetricName, math.Inf(1), lastBoundary, expectedPrefillTimeInSecs)
		checkBucketBoundary(g, metricsData, modelName, vllm.VLLMDecodeTimeMetricName, math.Inf(1), lastBoundary, expectedDecodeTimeInSecs)
		checkBucketBoundary(g, metricsData, modelName, vllm.VLLME2EReqLatencyMetricName, math.Inf(1), lastBoundary, expectedE2ELatency)
	})
}

func ptr[T any](v T) *T {
	return &v
}

func checkSimSleeping(client *http.Client, expectedToSleep bool) {
	resp, err := client.Get("http://localhost/is_sleeping")
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.Expect(resp.StatusCode).To(gomega.Equal(http.StatusOK))
	defer func() {
		err := resp.Body.Close()
		gomega.Expect(err).NotTo(gomega.HaveOccurred())
	}()

	body, err := io.ReadAll(resp.Body)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	expect := fmt.Sprintf("{\"is_sleeping\":%t}", expectedToSleep)
	gomega.Expect(string(body)).To(gomega.Equal(expect))
}

// backgroundRequests sends requests while a spec waits for the KV events they
// publish. Call Wait before the spec ends: the server stops then, which would
// fail a running request.
type backgroundRequests struct {
	wg sync.WaitGroup
}

// Go runs send in a goroutine. If send fails, sub is closed, so that a spec
// waiting for an event from it fails instead of blocking.
func (r *backgroundRequests) Go(sub zmq4.Socket, send func()) {
	r.wg.Go(func() {
		succeeded := false
		defer func() {
			if !succeeded {
				_ = sub.Close()
			}
		}()
		defer ginkgo.GinkgoRecover()
		send()
		succeeded = true
	})
}

func (r *backgroundRequests) Wait() {
	done := make(chan struct{})
	go func() {
		defer close(done)
		r.wg.Wait()
	}()
	gomega.Eventually(done, 10*time.Second).Should(gomega.BeClosed())
}

// sendTextCompletionsRequest sends one text completions request
func sendTextCompletionsRequest(ctx context.Context, client *http.Client) {
	message := "aa bb cc dd ee ff gg hh ii jj aa bb cc dd ee ff gg hh ii jj"
	openaiclient, params := getOpenAIClientAndTextParams(client, common.QwenModelName, message, false)
	params.MaxTokens = openai.Int(1)
	resp, err := openaiclient.Completions.New(ctx, params)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	gomega.Expect(resp).NotTo(gomega.BeNil())
}

// nolint
// getOpenAIClientAndTextParams - creates an openai client and params for /completions call based on the given parameters
func getOpenAIClientAndTextParams(client option.HTTPClient, model string, message string, streaming bool) (openai.Client, openai.CompletionNewParams) {
	openaiclient := openai.NewClient(
		option.WithBaseURL(baseURL),
		option.WithHTTPClient(client),
		option.WithMaxRetries(0))

	params := openai.CompletionNewParams{
		Prompt: openai.CompletionNewParamsPromptUnion{OfString: param.Opt[string]{Value: message}},
		Model:  openai.CompletionNewParamsModel(model),
	}
	if streaming {
		params.StreamOptions = openai.ChatCompletionStreamOptionsParam{IncludeUsage: param.NewOpt(true)}
	}
	return openaiclient, params
}

func postAdminConfig(client *http.Client, body string) *http.Response {
	req, err := http.NewRequest("POST", adminConfigURL, strings.NewReader(body))
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	gomega.Expect(err).NotTo(gomega.HaveOccurred())
	return resp
}

// renders the given messages using the test model
func getChatPromptTokensCountForTestModel(message string) int64 {
	messages := []api.Message{{Role: api.RoleUser, Content: api.ChatComplContent{Raw: message}}}
	tokens, _, _, err := tokenizerMngr.TestTokenizer().RenderMessages(messages, api.RenderTools{}, "")
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())

	return int64(len(tokens))
}

// renders the given plain-text prompt using the test model
func getTextPromptTokensCountForTestModel(prompt string) int64 {
	tokens, _, err := tokenizerMngr.TestTokenizer().RenderText(prompt)
	gomega.Expect(err).ShouldNot(gomega.HaveOccurred())

	return int64(len(tokens))
}
