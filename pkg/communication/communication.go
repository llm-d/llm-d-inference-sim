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

package communication

import (
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"sync/atomic"
	"time"

	"github.com/buaazp/fasthttprouter"
	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/soheilhy/cmux"
	"github.com/valyala/fasthttp"
	"google.golang.org/grpc"
	"google.golang.org/grpc/health"
)

type Communication struct {
	logger logr.Logger
	// processor submits requests to the simulator's queue and controls its
	// lifecycle. runtime covers everything else the transport layer needs
	// from the simulator engine.
	processor Processor
	runtime   endpoint.Runtime

	// set to 1 during graceful shutdown; new requests are rejected while draining
	stopping atomic.Bool

	pb.UnimplementedVllmEngineServer

	// nil when no gRPC server is bound
	healthServer *health.Server

	// transport is the active engine, set when the HTTP server is built. Error
	// bodies are built through it, since their wire format is engine-specific.
	transport Transport

	// startTime records when the server started, used for startup-duration readiness check
	startTime       time.Time
	strictValidator RequestValidator

	// ranks holds, in rank order, the communication layers of every rank
	// that this one serves on its own port; nil when it serves only itself.
	ranks []*Communication

	// siblings holds every rank that shares the port of a rank, itself
	// included; nil when c has a port of its own.
	siblings []*Communication
}

// ServeRanks makes c serve every rank in ranks, in rank order, on c's own
// port. Each request goes to the rank that Transport.DataParallelRank reads from it.
func (c *Communication) ServeRanks(ranks []*Communication) {
	c.ranks = ranks
}

// served returns the communication layers c serves requests for.
func (c *Communication) served() []*Communication {
	if c.ranks != nil {
		return c.ranks
	}
	return []*Communication{c}
}

func New(logger logr.Logger, processor Processor, runtime endpoint.Runtime) *Communication {
	return &Communication{logger: logger, processor: processor, runtime: runtime, startTime: time.Now()}
}

// Config returns the simulator's configuration, for an engine that decides from
// it which of its own routes to bind.
func (c *Communication) Config() *common.Configuration {
	return c.runtime.Config()
}

// RequestValidator checks an engine's request schema and semantic constraints.
type RequestValidator interface {
	Validate(body []byte, path string) *api.Error
}

// Transport supplies the active engine's HTTP routes, gRPC service, and error
// wire format.
type Transport interface {
	// NewRequestValidator prepares the engine's strict validator at startup.
	NewRequestValidator() (RequestValidator, error)
	// BindHTTP registers the engine's own HTTP routes on r, on top of the
	// common routes Communication's own HTTP server already registers.
	BindHTTP(r *fasthttprouter.Router, comm *Communication)
	// BindGRPC registers the engine's own gRPC service on server and reports
	// whether the engine has a gRPC surface at all. Communication does not
	// open a gRPC listener when it returns false.
	BindGRPC(server *grpc.Server, comm *Communication) bool
	// ErrorBody returns the body of a non-streaming error response to a route of
	// the given family. Engines disagree on both the envelope and how an error's
	// type is spelled, so the body is built by the engine rather than here.
	ErrorBody(err api.Error, route api.ErrorRoute) any
	// StreamErrorBody returns the body of a single error frame in a streaming
	// response, which an engine need not frame the way ErrorBody does.
	StreamErrorBody(err api.Error, route api.ErrorRoute) any
	// DecorateChatChoice adds any fields this engine puts on a chat-completion
	// choice beyond the OpenAI-compatible core, called once per choice -- for
	// the full response and for each streamed chunk alike. vLLM returns choice
	// unchanged.
	DecorateChatChoice(choice api.ChatRespChoice) api.ChatRespChoice
	// DecorateChatChunkChoice is DecorateChatChoice's streaming-chunk counterpart.
	DecorateChatChunkChoice(choice api.ChatRespChunkChoice) api.ChatRespChunkChoice
	// ChatToolCallsFinishReason returns the finish reason of a chat-completion
	// choice that ends in tool calls; named reports whether tool_choice named
	// the function to call.
	ChatToolCallsFinishReason(named bool) string
	// KeepsCutNamedToolCall reports whether a chat completion or response that is
	// not streamed keeps a call to the function tool_choice names when the token
	// limit cuts its arguments short, rather than parsing them and returning no call.
	KeepsCutNamedToolCall() bool
	// AcceptsEchoOnly reports whether text completions allow echo with max_tokens set to zero.
	AcceptsEchoOnly() bool
	// EmptyModelNotFound reports whether a request to a route of the given
	// family that sets "model" to the empty string gets the unknown-model 404
	// rather than the served model. A missing or null model is the served model.
	EmptyModelNotFound(route api.ErrorRoute) bool
	// ReadsRequestIDHeader reports whether a request to a route of the given
	// family takes its ID from X-Request-Id without --enable-request-id-headers.
	ReadsRequestIDHeader(route api.ErrorRoute) bool
	// StreamErrorInBand reports whether a streaming request to a route of the
	// given family that fails with err before producing any content gets a 200
	// response carrying the error as a frame, rather than err's own status.
	StreamErrorInBand(err api.Error, route api.ErrorRoute) bool
	// DecorateTextChoice adds any fields this engine puts on a text-completion
	// choice; both the full response and streamed chunks reuse this one type.
	DecorateTextChoice(choice api.TextRespChoice) api.TextRespChoice
	// DecorateMessagesCountTokens adds any fields this engine puts on a
	// /v1/messages/count_tokens response beyond input_tokens.
	DecorateMessagesCountTokens(resp api.MessagesCountTokensResponse) api.MessagesCountTokensResponse
	// DecorateMessagesDeltaUsage adds any fields this engine puts on the usage
	// of a streamed message_delta event beyond output_tokens; full is the
	// request's complete Messages usage.
	DecorateMessagesDeltaUsage(usage api.MessagesStreamUsage, full api.MessagesUsage) api.MessagesStreamUsage
	// ReasoningFieldName names the field this engine emits an assistant
	// message's reasoning prefix under: vLLM spells it "reasoning", SGLang
	// "reasoning_content". The engine picks the name, so that a request that
	// mixes the two up fails against the real backend rather than passing here.
	ReasoningFieldName() string
	// DataParallelRankLabel names the label that tells apart the ranks' series
	// when several data-parallel ranks share one /metrics endpoint.
	DataParallelRankLabel() string
	// DataParallelRankRoutes lists the POST routes on which the engine reads
	// a data-parallel rank from the request.
	DataParallelRankRoutes() []string
	// DataParallelRank returns the rank that req names on route, one of
	// DataParallelRankRoutes, or nil when it names none. The rank is below
	// cfg.DPSize. A returned error answers the request.
	DataParallelRank(route string, req *fasthttp.Request, cfg *common.Configuration) (*int, *api.Error)
	// LoadMetrics lists the metrics of the load report that the engine attaches
	// to a completion on request, in order; nil when it has no such report.
	LoadMetrics() []LoadMetric
	// ChatReasoningUsage reports whether the engine puts the reasoning-token
	// count in a chat-completion usage on its own: SGLang does, while vLLM
	// reports it only with --enable-reasoning-parser, which the caller adds.
	ChatReasoningUsage() bool
	// ChatReturnTokenIDs reports whether a chat completion carries the
	// top-level prompt_token_ids and the per-choice token_ids when the request
	// sets return_token_ids. Text completions carry them on every engine.
	ChatReturnTokenIDs() bool
	// ForwardedPromptTokenIDs reports whether, under cfg, a request that
	// carries kv_transfer_params.prompt_token_ids uses them as its prompt
	// instead of rendering the request.
	ForwardedPromptTokenIDs(cfg *common.Configuration) bool
	// DecorateTokenizeResponse adds any fields this engine puts on a /tokenize
	// response beyond count, tokens and max_model_len; tokenStrs are the
	// prompt's token strings.
	DecorateTokenizeResponse(resp api.TokenizeResponse, req api.TokenizeRequest, tokenStrs []string) api.TokenizeResponse
}

// Start starts the communication layer: the HTTP server (with the active
// engine's routes added via transport.BindHTTP) and, unless multi-modal
// encoder-only mode is enabled, the gRPC server (with the active engine's
// service added via transport.BindGRPC).
func (c *Communication) Start(ctx context.Context, transport Transport) error {
	c.logger.V(logging.INFO).Info("Starting communication layer")
	for _, rank := range c.served() {
		if rank.runtime.Config().StrictRequestValidation {
			validator, err := transport.NewRequestValidator()
			if err != nil {
				return fmt.Errorf("strict request validation: %w", err)
			}
			rank.strictValidator = validator
		}
	}

	listener, err := c.newListener()
	if err != nil {
		c.logger.Error(err, "failed to create listener")
		return fmt.Errorf("listener creation error: %w", err)
	}

	m := cmux.New(listener)

	// Timeout idle connections during protocol matching to avoid blocking shutdown.
	m.SetReadTimeout(5 * time.Second)

	var grpcServer *grpc.Server
	var grpcErrCh <-chan error
	if !c.runtime.Config().MMEncoderOnly {
		if server, ok := c.bindGRPC(transport); ok {
			grpcServer = server
			// gRPC uses HTTP/2
			grpcL := m.Match(cmux.HTTP2())
			grpcErrCh = c.serveGRPC(grpcServer, grpcL)
			// Check for an immediate startup error.
			select {
			case err := <-grpcErrCh:
				if err != nil {
					return err
				}
			default:
			}
		}
	}

	httpL := m.Match(cmux.Any())
	httpServer, httpErrCh, err := c.startHTTPServer(ctx, httpL, transport)
	if err != nil {
		return err
	}
	// Check for an immediate startup error.
	select {
	case err := <-httpErrCh:
		if err != nil {
			return err
		}
	default:
	}

	// Run cmux in a goroutine so the select below can coordinate shutdown.
	cmuxErrCh := make(chan error, 1)
	go func() {
		if err := m.Serve(); !errors.Is(err, net.ErrClosed) {
			cmuxErrCh <- err
		} else {
			cmuxErrCh <- nil
		}
	}()

	// Centralized wait: all shutdown is handled here, not inside individual servers.
	select {
	case <-ctx.Done():
		c.logger.V(logging.INFO).Info("Shutdown signal received, shutting down servers gracefully")

		served := c.served()
		for _, rank := range served {
			rank.stopping.Store(true)
		}
		if c.healthServer != nil {
			c.healthServer.Shutdown()
		}

		// Wait for all in-flight requests to finish before tearing down the servers.
		const drainTimeout = 30 * time.Second
		drainDeadline := time.Now().Add(drainTimeout)
		c.logger.V(logging.INFO).Info("Waiting for all in-flight requests to finish")
		for openRequests(served) > 0 {
			if time.Now().After(drainDeadline) {
				c.logger.V(logging.INFO).Info("Drain timed out, proceeding with shutdown",
					"open_requests", openRequests(served))
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		// Concurrent, since each rank may wait for an unreachable trace collector.
		var wg sync.WaitGroup
		for _, rank := range served {
			wg.Go(rank.processor.Stop)
		}
		wg.Wait()

		// Shut down HTTP first: grpcServer.Stop() closes grpcL which causes cmux to stop
		// routing to httpL, making the HTTP server's Serve() return and set s.ln = nil.
		// If gRPC is stopped before HTTP, fasthttp finds s.ln == nil and returns immediately
		// without waiting for active connections.
		const shutdownTimeout = 5 * time.Second
		done := make(chan error, 1)
		go func() {
			done <- httpServer.Shutdown()
		}()
		select {
		case err := <-done:
			// Ignore closed-listener errors from cmux shutting down first.
			if err != nil && !errors.Is(err, net.ErrClosed) {
				c.logger.Error(err, "error during HTTP server shutdown")
			}
		case <-time.After(shutdownTimeout):
			c.logger.V(logging.INFO).Info("HTTP shutdown timed out, forcing close")
		}
		c.logger.V(logging.INFO).Info("HTTP server stopped")

		if grpcServer != nil {
			c.logger.V(logging.INFO).Info("Shutting down gRPC server")
			grpcServer.Stop()
			c.logger.V(logging.INFO).Info("gRPC server stopped")
		}

		listener.Close() //nolint:errcheck
		return nil

	case err := <-grpcErrCh: // nil channel if gRPC disabled — never fires
		if err != nil {
			c.logger.Error(err, "gRPC server failed")
		}
		return err

	case err := <-httpErrCh:
		if err != nil {
			c.logger.Error(err, "HTTP server failed")
		}
		return err

	case err := <-cmuxErrCh:
		if err != nil {
			return fmt.Errorf("cmux failed: %w", err)
		}
		return nil
	}
}

// Print prints to a log, implementation of fasthttp.Logger
func (c *Communication) Printf(format string, args ...interface{}) {
	c.logger.V(logging.WARN).Info("Server error", "msg", fmt.Sprintf(format, args...))
}

func openRequests(ranks []*Communication) int64 {
	var total int64
	for _, rank := range ranks {
		total += rank.processor.OpenRequests()
	}
	return total
}
