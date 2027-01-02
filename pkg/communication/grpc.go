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

package communication

import (
	"context"
	"net"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	"github.com/valyala/fasthttp"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/health"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/reflection"
	"google.golang.org/grpc/status"
)

// Submit a generation request (supports streaming)
func (c *Communication) Generate(in *pb.GenerateRequest, out grpc.ServerStreamingServer[pb.GenerateResponse]) error {
	if c.stopping.Load() {
		return status.Error(codes.Unavailable, "server is shutting down")
	}

	req := c.pbRequestToRequest(in)
	respBuilder := &generationGRPCRespBuilder{}
	ctx := out.Context()
	_, _, channel, err, _ := c.processor.HandleRequest(ctx, req)
	if err != nil {
		return status.Error(extractGRPCCode(err), err.Message)
	}

	c.logger.V(logging.DEBUG).Info("Received", "new gRPC", req.AsString())

	var respCtx endpoint.ResponseContext
	tokens := api.Tokenized{
		Tokens:  make([]uint32, 0),
		Strings: make([]string, 0),
	}

loop:
	for {
		var response *endpoint.ResponseInfo
		var ok bool
		select {
		case <-ctx.Done():
			return status.FromContextError(ctx.Err()).Err()
		case response, ok = <-channel.Channel:
			if !ok {
				break loop
			}
		}
		if err := ctx.Err(); err != nil {
			return status.FromContextError(err).Err()
		}
		if response.Err != nil {
			return status.Error(extractGRPCCode(response.Err), response.Err.Message)
		}
		respCtx = response.RespCtx

		if response.Tokens == nil {
			continue
		}
		if in.Stream {
			chunk := respBuilder.createChunk(respCtx, response.Tokens)
			if err := sendResponse(chunk, out); err != nil {
				return err
			}
		} else {
			tokens.Append(*response.Tokens)
		}
	}
	if err := ctx.Err(); err != nil {
		return status.FromContextError(err).Err()
	}
	if respCtx == nil {
		return status.Error(codes.Internal, "request ended without a response")
	}

	var resp any
	if in.Stream {
		resp = respBuilder.createLastChunk(respCtx)
	} else {
		resp = respBuilder.createResponse([]endpoint.ResponseContext{respCtx}, []api.Tokenized{tokens})
	}
	if err := sendResponse(resp, out); err != nil {
		return err
	}

	return nil
}

// Submit an embedding request
func (c *Communication) Embed(ctx context.Context, in *pb.EmbedRequest) (*pb.EmbedResponse, error) {
	return nil, nil
}

// Health check
func (c *Communication) HealthCheck(ctx context.Context, in *pb.HealthCheckRequest) (*pb.HealthCheckResponse, error) {
	return &pb.HealthCheckResponse{Healthy: true, Message: "Health"}, nil
}

// Abort a running request
func (c *Communication) Abort(ctx context.Context, in *pb.AbortRequest) (*pb.AbortResponse, error) {
	return nil, nil
}

// Get model information
func (c *Communication) GetModelInfo(ctx context.Context, in *pb.GetModelInfoRequest) (*pb.GetModelInfoResponse, error) {
	config := c.runtime.Config()
	return &pb.GetModelInfoResponse{
		ModelPath:        config.Model,
		IsGeneration:     true,
		MaxContextLength: uint32(config.MaxModelLen),
	}, nil
}

// Get server information
func (c *Communication) GetServerInfo(ctx context.Context, in *pb.GetServerInfoRequest) (*pb.GetServerInfoResponse, error) {
	return nil, nil
}

// bindGRPC creates a gRPC server and lets transport register its service on it.
// The returned bool reports whether the active engine has a gRPC surface at all;
// when false, server is nil and the caller must not create a gRPC listener for it.
func (c *Communication) bindGRPC(transport Transport) (*grpc.Server, bool) {
	server := grpc.NewServer()
	if !transport.BindGRPC(server, c) {
		return nil, false
	}
	healthServer := health.NewServer()
	c.healthServer = healthServer
	services := []string{""}
	for service := range server.GetServiceInfo() {
		services = append(services, service)
	}
	setStatus := func(status healthpb.HealthCheckResponse_ServingStatus) {
		for _, service := range services {
			healthServer.SetServingStatus(service, status)
		}
	}
	// NOT_SERVING until the simulated model load, startup-duration, ends.
	if loading := c.runtime.Config().StartupDuration - time.Since(c.startTime); loading > 0 {
		setStatus(healthpb.HealthCheckResponse_NOT_SERVING)
		time.AfterFunc(loading, func() { setStatus(healthpb.HealthCheckResponse_SERVING) })
	} else {
		setStatus(healthpb.HealthCheckResponse_SERVING)
	}
	healthpb.RegisterHealthServer(server, healthServer)
	reflection.Register(server)
	return server, true
}

// serveGRPC starts server.Serve on listener in a goroutine and returns an error channel.
// It does not handle shutdown — callers are responsible for calling server.Stop().
func (c *Communication) serveGRPC(server *grpc.Server, listener net.Listener) <-chan error {
	errCh := make(chan error, 1)
	go func() {
		c.logger.V(logging.INFO).Info("Server starting", "protocol", "gRPC", "port", c.runtime.Config().Port)
		errCh <- server.Serve(listener)
	}()
	return errCh
}

func (c *Communication) pbRequestToRequest(in *pb.GenerateRequest) *endpoint.GenerationRequest {
	var maxTokens *int64
	if in.GetSamplingParams() != nil && in.GetSamplingParams().MaxTokens != nil {
		maxTokensValue := int64(*in.GetSamplingParams().MaxTokens)
		maxTokens = &maxTokensValue
	}
	// a gRPC request names no model, so it is served by the base model under its served name
	req := api.NewGenerationRequest(in.GetRequestId(), in.GetStream(),
		c.runtime.Config().DisplayModelName, maxTokens)
	req.SetIgnoreEOS(in.GetSamplingParams().GetIgnoreEos())
	// min_tokens is a plain proto3 field, so 0 means unset, as in vLLM
	if minTokens := in.GetSamplingParams().GetMinTokens(); minTokens > 0 {
		req.MinTokens = new(int64(minTokens))
	}

	if in.GetTokenized() != nil {
		prompt := &api.Tokenized{}
		prompt.Tokens = in.GetTokenized().InputIds
		req.SetTokenizedPrompt(prompt)
	} else {
		req.Prompt = in.GetText()
	}

	return &endpoint.GenerationRequest{GenerationRequest: *req}
}

func sendResponse(response any, out grpc.ServerStreamingServer[pb.GenerateResponse]) error {
	resp, ok := response.(*pb.GenerateResponse)
	if !ok {
		return status.Error(codes.Internal, "response of invalid type")
	}

	if err := out.Send(resp); err != nil {
		return status.Errorf(codes.Internal, "send failed: %v", err)
	}

	return nil
}

func extractGRPCCode(err *api.Error) codes.Code {
	switch err.Code {
	case fasthttp.StatusBadRequest:
		return codes.InvalidArgument
	case fasthttp.StatusUnauthorized:
		return codes.Unauthenticated
	case fasthttp.StatusForbidden:
		return codes.PermissionDenied
	case fasthttp.StatusNotFound:
		return codes.NotFound
	case fasthttp.StatusConflict:
		return codes.Aborted
	case fasthttp.StatusTooManyRequests:
		return codes.ResourceExhausted
	case fasthttp.StatusNotImplemented:
		return codes.Unimplemented
	case fasthttp.StatusServiceUnavailable:
		return codes.Unavailable
	case fasthttp.StatusGatewayTimeout:
		return codes.DeadlineExceeded
	case fasthttp.StatusInternalServerError:
		return codes.Internal
	default:
		return codes.Unknown
	}
}
