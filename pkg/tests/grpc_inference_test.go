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

package tests

import (
	"context"

	"github.com/llm-d/llm-d-router/pkg/common/grpc/vllm/gen/vllmpb"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
)

var _ = Describe("gRPC vllm.Inference", withEngine(vllmEngine, func() {
	newRequest := func(maxTokens uint32) *vllmpb.GenerateRequest {
		return &vllmpb.GenerateRequest{
			RequestId: "123",
			Prompt:    &vllmpb.GenerateRequest_TokenIds{TokenIds: &vllmpb.TokenIds{Ids: []uint32{32, 45, 78, 13}}},
			Stopping:  &vllmpb.StoppingCriteria{MaxNewTokens: maxTokens},
		}
	}
	startEcho := func(ctx context.Context, args ...string) *communication.InferenceServer {
		_, comm, _, err := startServerHandle(ctx, common.ModeEcho,
			append([]string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}, args...), nil)
		Expect(err).NotTo(HaveOccurred())
		return communication.NewInferenceServer(comm)
	}

	DescribeTable("returns promptly while queued", func(stream bool, want codes.Code) {
		checkQueuedGRPC(want, func(ctx context.Context, comm *communication.Communication) error {
			server := communication.NewInferenceServer(comm)
			if stream {
				return server.GenerateStream(newRequest(4), &mockInferenceStream{ctx: ctx})
			}
			_, err := server.Generate(ctx, newRequest(4))
			return err
		})
	},
		Entry("Generate canceled", false, codes.Canceled),
		Entry("Generate deadline exceeded", false, codes.DeadlineExceeded),
		Entry("GenerateStream canceled", true, codes.Canceled),
		Entry("GenerateStream deadline exceeded", true, codes.DeadlineExceeded),
	)

	DescribeTable("Generate returns the whole output",
		func(maxTokens uint32, reason vllmpb.FinishInfo_FinishReason) {
			resp, err := startEcho(context.TODO()).Generate(context.TODO(), newRequest(maxTokens))
			Expect(err).NotTo(HaveOccurred())
			Expect(resp.GetPromptInfo().GetNumPromptTokens()).To(Equal(uint32(4)))
			Expect(resp.GetOutputs().GetTokenIds()).To(HaveLen(4))
			Expect(resp.GetOutputs().GetNumTokens()).To(Equal(uint32(4)))
			Expect(resp.GetOutputs().GetFinishInfo().GetNumOutputTokens()).To(Equal(uint32(4)))
			Expect(resp.GetOutputs().GetFinishInfo().GetFinishReason()).To(Equal(reason))
		},
		Entry("echo ends with the prompt", uint32(128), vllmpb.FinishInfo_STOP),
		Entry("max_new_tokens reached", uint32(4), vllmpb.FinishInfo_LENGTH),
	)

	DescribeTable("GenerateStream sends prompt_info alone, then the tokens in the HTTP stream's chunks",
		func(args []string, maxTokens uint32, frameSizes []int, reason vllmpb.FinishInfo_FinishReason) {
			out := &mockInferenceStream{ctx: context.Background()}
			Expect(startEcho(context.TODO(), args...).GenerateStream(newRequest(maxTokens), out)).To(Succeed())
			Expect(out.responses).To(HaveLen(len(frameSizes) + 1))
			Expect(out.responses[0].GetPromptInfo().GetNumPromptTokens()).To(Equal(uint32(4)))
			Expect(out.responses[0].GetOutputs()).To(BeNil())
			var tokens []uint32
			for i, resp := range out.responses[1:] {
				Expect(resp.GetPromptInfo()).To(BeNil())
				Expect(resp.GetOutputs().GetTokenIds()).To(HaveLen(frameSizes[i]))
				Expect(resp.GetOutputs().GetNumTokens()).To(Equal(uint32(frameSizes[i])))
				tokens = append(tokens, resp.GetOutputs().GetTokenIds()...)
				if i < len(frameSizes)-1 {
					Expect(resp.GetOutputs().GetFinishInfo()).To(BeNil())
				}
			}
			Expect(tokens).To(Equal([]uint32{32, 45, 78, 13}[:len(tokens)]))
			finish := out.responses[len(frameSizes)].GetOutputs().GetFinishInfo()
			Expect(finish.GetFinishReason()).To(Equal(reason))
			Expect(finish.GetNumOutputTokens()).To(Equal(uint32(len(tokens))))
		},
		Entry("one token per frame by default", []string{}, uint32(128), []int{1, 1, 1, 1}, vllmpb.FinishInfo_STOP),
		Entry("first token alone, then chunks of --stream-interval", []string{"--stream-interval", "3"}, uint32(128), []int{1, 3}, vllmpb.FinishInfo_STOP),
		Entry("the last chunk flushes what is left", []string{"--stream-interval", "2"}, uint32(128), []int{1, 2, 1}, vllmpb.FinishInfo_STOP),
		Entry("max_new_tokens reached", []string{}, uint32(2), []int{1, 1}, vllmpb.FinishInfo_LENGTH),
	)

	It("returns UNAVAILABLE for an injected server error", func() {
		ctx := context.TODO()
		_, comm, _, err := startServerHandle(ctx, common.ModeRandom, []string{
			"cmd", "--model", common.TestModelName,
			"--failure-injection-rate", "100", "--failure-types", common.FailureTypeServerError,
		}, nil)
		Expect(err).NotTo(HaveOccurred())
		server := communication.NewInferenceServer(comm)

		_, err = server.Generate(ctx, newRequest(16))
		Expect(status.Code(err)).To(Equal(codes.Unavailable))
		err = server.GenerateStream(newRequest(16), &mockInferenceStream{ctx: context.Background()})
		Expect(status.Code(err)).To(Equal(codes.Unavailable))
	})
}))

type mockInferenceStream struct {
	grpc.ServerStream
	ctx       context.Context
	responses []*vllmpb.GenerateResponse
}

func (m *mockInferenceStream) Context() context.Context { return m.ctx }

func (m *mockInferenceStream) Send(resp *vllmpb.GenerateResponse) error {
	m.responses = append(m.responses, resp)
	return nil
}
