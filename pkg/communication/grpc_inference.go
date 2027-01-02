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
	"strings"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
)

// InferenceServer serves vLLM's vllm.Inference service. A request runs as an
// /inference/v1/generate request.
type InferenceServer struct {
	vllmpb.UnimplementedInferenceServer
	comm *Communication
}

// NewInferenceServer returns the vllm.Inference service of comm.
func NewInferenceServer(comm *Communication) *InferenceServer {
	return &InferenceServer{comm: comm}
}

// Generate returns the whole output in one response.
func (s *InferenceServer) Generate(ctx context.Context, in *vllmpb.GenerateRequest) (*vllmpb.GenerateResponse, error) {
	var resp *vllmpb.GenerateResponse
	err := s.comm.inferenceGenerate(ctx, in, false, func(r *vllmpb.GenerateResponse) error {
		resp = r
		return nil
	})
	if err != nil {
		return nil, err
	}
	return resp, nil
}

// GenerateStream sends the prompt information, then the output tokens as they
// are generated, with the finish information on the last of them.
func (s *InferenceServer) GenerateStream(in *vllmpb.GenerateRequest, out grpc.ServerStreamingServer[vllmpb.GenerateResponse]) error {
	return s.comm.inferenceGenerate(out.Context(), in, true, out.Send)
}

func (c *Communication) inferenceGenerate(ctx context.Context, in *vllmpb.GenerateRequest, stream bool,
	send func(*vllmpb.GenerateResponse) error) error {
	if c.stopping.Load() {
		return status.Error(codes.Unavailable, "server is shutting down")
	}
	req := inferenceToGenerateRequest(in, stream)
	if req.RequestID == "" {
		req.SetRequestID(c.runtime.GetRandom().GenerateUUIDString())
	}
	_, _, channel, apiErr, _ := c.processor.HandleRequest(ctx, req)
	if apiErr != nil {
		return status.Error(extractGRPCCode(apiErr), apiErr.Message)
	}
	c.logger.V(logging.DEBUG).Info("Received", "new gRPC", req.AsString())

	// A stream follows the HTTP stream's chunk boundaries (--stream-interval):
	// prompt_info alone first, then one frame per chunk with only that chunk's
	// tokens, and finish_info on the last token frame, as vLLM's gRPC server
	// sends them. Generate answers once with everything.
	var respCtx endpoint.ResponseContext
	var output api.Tokenized
	var total uint32
	promptSent, finished := false, false
	sendPrompt := func() error {
		if promptSent {
			return nil
		}
		promptSent = true
		return send(&vllmpb.GenerateResponse{PromptInfo: inferencePromptInfo(respCtx)})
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
		total += uint32(len(response.Tokens.Tokens))
		if !stream {
			output.Tokens = append(output.Tokens, response.Tokens.Tokens...)
			output.Strings = append(output.Strings, response.Tokens.Strings...)
			continue
		}
		if err := sendPrompt(); err != nil {
			return err
		}
		frame := &vllmpb.GenerateResponse{Outputs: inferenceOutput(response.Tokens)}
		if response.Status == endpoint.ResponseEndOfTokens {
			frame.Outputs.FinishInfo = inferenceFinishInfo(respCtx, total)
			finished = true
		}
		if err := send(frame); err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return status.FromContextError(err).Err()
	}
	if respCtx == nil {
		return status.Error(codes.Internal, "request ended without a response")
	}
	if !stream {
		resp := &vllmpb.GenerateResponse{PromptInfo: inferencePromptInfo(respCtx), Outputs: inferenceOutput(&output)}
		resp.Outputs.FinishInfo = inferenceFinishInfo(respCtx, total)
		return send(resp)
	}
	if finished {
		return nil
	}
	// No token frame ended the output, as when it is empty: close it with a
	// frame that carries only finish_info.
	if err := sendPrompt(); err != nil {
		return err
	}
	return send(&vllmpb.GenerateResponse{Outputs: &vllmpb.SequenceOutput{FinishInfo: inferenceFinishInfo(respCtx, total)}})
}

func inferenceToGenerateRequest(in *vllmpb.GenerateRequest, stream bool) *endpoint.GenerateRequest {
	stopping := in.GetStopping()
	params := &api.SamplingParams{IgnoreEOS: stopping.GetIgnoreEos()}
	// max_new_tokens and min_new_tokens are plain proto3 fields, so 0 means unset
	if n := stopping.GetMaxNewTokens(); n > 0 {
		params.MaxTokens = new(int64(n))
	}
	if n := stopping.GetMinNewTokens(); n > 0 {
		params.MinTokens = new(int64(n))
	}
	req := &endpoint.GenerateRequest{}
	req.RequestID = in.GetRequestId()
	req.Model = in.GetModel()
	req.Stream = stream
	req.IgnoreEOS = params.IgnoreEOS
	req.SamplingParams = params
	if ids := in.GetTokenIds(); ids != nil {
		req.TokenIDs = ids.GetIds()
		req.SetTokenizedPrompt(&api.Tokenized{Tokens: req.TokenIDs, Strings: []string{}})
	}
	return req
}

func inferencePromptInfo(respCtx endpoint.ResponseContext) *vllmpb.PromptInfo {
	info := &vllmpb.PromptInfo{}
	if usage := respCtx.UsageData(); usage != nil {
		info.NumPromptTokens = uint32(usage.PromptTokens)
	}
	return info
}

// inferenceOutput is a SequenceOutput with tokens' IDs and text; num_tokens
// counts these tokens only.
func inferenceOutput(tokens *api.Tokenized) *vllmpb.SequenceOutput {
	return &vllmpb.SequenceOutput{
		NumTokens: uint32(len(tokens.Tokens)),
		TokenIds:  tokens.Tokens,
		Text:      strings.Join(tokens.Strings, ""),
	}
}

// inferenceFinishInfo reports how the request ended; numOutput is the number
// of tokens the request generated.
func inferenceFinishInfo(respCtx endpoint.ResponseContext, numOutput uint32) *vllmpb.FinishInfo {
	info := &vllmpb.FinishInfo{FinishReason: vllmpb.FinishInfo_STOP, NumOutputTokens: numOutput}
	if reason := respCtx.FinishReason(); reason != nil && *reason == common.LengthFinishReason {
		info.FinishReason = vllmpb.FinishInfo_LENGTH
	}
	if cached := respCtx.NumberCachedPromptTokens(); cached > 0 {
		info.NumCachedTokens = new(uint32(cached))
	}
	return info
}
