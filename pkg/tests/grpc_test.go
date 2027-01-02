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

package tests

import (
	"context"
	"fmt"
	"io"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
	"github.com/llm-d/llm-d-inference-sim/pkg/endpoint"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/metadata"
	"google.golang.org/grpc/status"
)

var _ = Describe("gRPC", withEngine(vllmEngine, func() {

	It("get model info", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho, "--max-model-len", "2048"}
		_, comm, _, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		r, err := comm.GetModelInfo(ctx, &pb.GetModelInfoRequest{})
		Expect(err).NotTo(HaveOccurred())
		Expect(r.ModelPath).To(Equal(common.TestModelName))
		Expect(r.IsGeneration).To(BeTrue())
		Expect(r.MaxContextLength).To(Equal(uint32(2048)))
	})

	It("health check reports a running server as healthy", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho}
		_, comm, _, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		r, err := comm.HealthCheck(ctx, &pb.HealthCheckRequest{})
		Expect(err).NotTo(HaveOccurred())
		Expect(r.GetHealthy()).To(BeTrue())
		Expect(r.GetMessage()).To(Equal("Health"))
	})

	DescribeTable("VllmEngine.Generate returns promptly while queued", func(stream bool, want codes.Code) {
		checkQueuedGRPC(want, func(ctx context.Context, comm *communication.Communication) error {
			req := &pb.GenerateRequest{RequestId: "queued", Stream: stream, Input: &pb.GenerateRequest_Text{Text: testUserMessage}}
			return comm.Generate(req, &mockGenerateServer{ctx: ctx})
		})
	},
		Entry("non-streaming canceled", false, codes.Canceled),
		Entry("non-streaming deadline exceeded", false, codes.DeadlineExceeded),
		Entry("streaming canceled", true, codes.Canceled),
		Entry("streaming deadline exceeded", true, codes.DeadlineExceeded),
	)

	DescribeTable("VllmEngine.Generate rejects an empty response channel", func(stream bool) {
		ctx := context.Background()
		sim, _, _, err := startServerHandle(ctx, common.ModeEcho, nil, nil)
		Expect(err).NotTo(HaveOccurred())
		comm := communication.New(sim.Context.Logger(), emptyResponseProcessor{}, &sim.Context)
		err = comm.Generate(&pb.GenerateRequest{Stream: stream}, &mockGenerateServer{ctx: ctx})
		Expect(status.Code(err)).To(Equal(codes.Internal))
	},
		Entry("non-streaming", false),
		Entry("streaming", true),
	)

	DescribeTable("generate, echo, no streaming",
		func(maxTokens uint32, finishReason string, ttft string, itl string, expectedTime time.Duration) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--time-to-first-token", ttft, "--inter-token-latency", itl}
			_, comm, _, err := startServerHandle(ctx, common.ModeEcho, args, nil)
			Expect(err).NotTo(HaveOccurred())

			req := pb.GenerateRequest{
				RequestId: "123",
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						InputIds: []uint32{32, 45, 78, 13},
					},
				},
				SamplingParams: &pb.SamplingParams{
					MaxTokens: &maxTokens,
				},
			}

			out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
			err = comm.Generate(&req, &out)
			Expect(err).NotTo(HaveOccurred())
			Expect(out.responses).To(HaveLen(1))
			resp := out.responses[0].GetComplete()
			Expect(resp).NotTo(BeNil())
			Expect(resp.OutputIds).To(HaveLen(4))
			Expect(resp.CompletionTokens).To(Equal(uint32(4)))
			Expect(resp.PromptTokens).To(Equal(uint32(4)))
			Expect(resp.FinishReason).To(Equal(finishReason))

			Expect(out.firstResponseTime).To(BeNumerically(">", expectedTime))
			if expectedTime == 0 {
				Expect(out.firstResponseTime).To(BeNumerically("<", 5*time.Millisecond))
			}
		},
		func(maxTokens uint32, finishReason string, ttft string, itl string, expectedTime time.Duration) string {
			return fmt.Sprintf("max tokens: %d, ttft: %s, intertoken latency: %s", maxTokens, ttft, itl)
		},
		Entry(nil, uint32(128), common.StopFinishReason, "0ms", "0ms", time.Duration(0)),
		Entry(nil, uint32(4), common.LengthFinishReason, "0ms", "0ms", time.Duration(0)),
		Entry(nil, uint32(128), common.StopFinishReason, "500ms", "200ms", time.Second),
	)

	DescribeTable("generate, echo, streaming",
		func(maxTokens uint32, finishReason string, ttft string, itl string, expectedTTFT time.Duration, expectedTotal time.Duration) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
				"--time-to-first-token", ttft, "--inter-token-latency", itl}
			_, comm, _, err := startServerHandle(ctx, common.ModeEcho, args, nil)
			Expect(err).NotTo(HaveOccurred())

			req := pb.GenerateRequest{
				RequestId: "123",
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						InputIds: []uint32{32, 45, 78, 13},
					},
				},
				SamplingParams: &pb.SamplingParams{
					MaxTokens: &maxTokens,
				},
				Stream: true,
			}

			out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
			err = comm.Generate(&req, &out)
			Expect(err).NotTo(HaveOccurred())
			Expect(out.responses).To(HaveLen(5))
			for i, resp := range out.responses {
				if i < 4 {
					chunk := resp.GetChunk()
					Expect(chunk).NotTo(BeNil())
					Expect(chunk.TokenIds).To(HaveLen(1))
					Expect(chunk.PromptTokens).To(Equal(uint32(4)))
				} else {
					complete := resp.GetComplete()
					Expect(complete).NotTo(BeNil())
					Expect(complete.FinishReason).To(Equal(finishReason))
				}
			}

			Expect(out.firstResponseTime).To(BeNumerically(">", expectedTTFT))
			if expectedTTFT == 0 {
				Expect(out.firstResponseTime).To(BeNumerically("<", 5*time.Millisecond))
			}
			Expect(out.totalResponseTime).To(BeNumerically(">", expectedTotal))
			if expectedTotal == 0 {
				Expect(out.firstResponseTime).To(BeNumerically("<", 5*time.Millisecond))
			}
		},
		func(maxTokens uint32, finishReason string, ttft string, itl string, expectedTTFT time.Duration, expectedTotal time.Duration) string {
			return fmt.Sprintf("max tokens: %d, ttft: %s, intertoken latency: %s", maxTokens, ttft, itl)
		},
		Entry(nil, uint32(128), common.StopFinishReason, "0ms", "0ms", time.Duration(0), time.Duration(0)),
		Entry(nil, uint32(4), common.LengthFinishReason, "0ms", "0ms", time.Duration(0), time.Duration(0)),
		Entry(nil, uint32(128), common.StopFinishReason, "500ms", "300ms", 500*time.Millisecond, 1400*time.Millisecond),
	)

	It("generate, echo, streaming with stream-interval", func() {
		ctx := context.TODO()
		args := []string{"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho, "--stream-interval", "4"}
		_, comm, _, err := startServerHandle(ctx, common.ModeEcho, args, nil)
		Expect(err).NotTo(HaveOccurred())

		inputIDs := []uint32{32, 45, 78, 13, 11, 12, 14, 15, 16, 17}
		req := pb.GenerateRequest{
			RequestId: "123",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{InputIds: inputIDs},
			},
			Stream: true,
		}

		out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
		Expect(comm.Generate(&req, &out)).To(Succeed())
		Expect(out.responses).To(HaveLen(5))
		chunkLens := make([]int, 0, 4)
		outputIDs := make([]uint32, 0, len(inputIDs))
		for _, resp := range out.responses[:4] {
			chunk := resp.GetChunk()
			Expect(chunk).NotTo(BeNil())
			chunkLens = append(chunkLens, len(chunk.TokenIds))
			outputIDs = append(outputIDs, chunk.TokenIds...)
		}
		Expect(chunkLens).To(Equal([]int{1, 4, 4, 1}))
		Expect(outputIDs).To(Equal(inputIDs))
		Expect(out.responses[4].GetComplete()).NotTo(BeNil())
	})

	DescribeTable("generate, text input",
		func(mode string, stream bool) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", mode}
			_, comm, _, err := startServerHandle(ctx, mode, args, nil)
			Expect(err).NotTo(HaveOccurred())

			req := pb.GenerateRequest{
				RequestId: "123",
				Input: &pb.GenerateRequest_Text{
					Text: testUserMessage,
				},
				Stream: stream,
			}

			out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
			err = comm.Generate(&req, &out)
			Expect(err).NotTo(HaveOccurred())
			if stream {
				if mode == common.ModeEcho {
					Expect(out.responses).To(HaveLen(6))
				} else {
					Expect(len(out.responses)).To(BeNumerically(">=", 2))
				}
			} else {
				if mode == common.ModeEcho {
					Expect(out.responses).To(HaveLen(1))
					resp := out.responses[0].GetComplete()
					Expect(resp).NotTo(BeNil())
					Expect(resp.OutputIds).To(HaveLen(5))
				} else {
					Expect(out.responses).ToNot(BeEmpty())
				}
			}
		},
		func(mode string, stream bool) string {
			return fmt.Sprintf("mode: %s stream: %t", mode, stream)
		},
		Entry(nil, common.ModeEcho, false),
		Entry(nil, common.ModeEcho, true),
		Entry(nil, common.ModeRandom, false),
		Entry(nil, common.ModeRandom, true),
	)

	DescribeTable("generate honors ignore_eos and min_tokens",
		func(mode string, params *pb.SamplingParams, expectedLen int, finishReason string) {
			ctx := context.TODO()
			args := []string{"cmd", "--model", common.TestModelName, "--mode", mode}
			_, comm, _, err := startServerHandle(ctx, mode, args, nil)
			Expect(err).NotTo(HaveOccurred())

			req := pb.GenerateRequest{
				RequestId: "123",
				Input: &pb.GenerateRequest_Tokenized{
					Tokenized: &pb.TokenizedInput{
						InputIds: []uint32{32, 45, 78, 13},
					},
				},
				SamplingParams: params,
			}

			out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
			err = comm.Generate(&req, &out)
			Expect(err).NotTo(HaveOccurred())
			Expect(out.responses).To(HaveLen(1))
			resp := out.responses[0].GetComplete()
			Expect(resp).NotTo(BeNil())
			Expect(resp.OutputIds).To(HaveLen(expectedLen))
			Expect(resp.CompletionTokens).To(Equal(uint32(expectedLen)))
			Expect(resp.FinishReason).To(Equal(finishReason))
		},
		func(mode string, params *pb.SamplingParams, expectedLen int, finishReason string) string {
			return fmt.Sprintf("mode: %s, ignore_eos: %t, min_tokens: %d, max_tokens: %d",
				mode, params.IgnoreEos, params.MinTokens, params.GetMaxTokens())
		},
		Entry(nil, common.ModeEcho, &pb.SamplingParams{MaxTokens: new(uint32(10)), IgnoreEos: true},
			10, common.LengthFinishReason),
		Entry(nil, common.ModeEcho, &pb.SamplingParams{MaxTokens: new(uint32(10)), MinTokens: 7},
			7, common.StopFinishReason),
		Entry(nil, common.ModeRandom, &pb.SamplingParams{MaxTokens: new(uint32(300)), IgnoreEos: true},
			300, common.LengthFinishReason),
		Entry(nil, common.ModeRandom, &pb.SamplingParams{MaxTokens: new(uint32(300)), MinTokens: 300},
			300, common.LengthFinishReason),
	)

	It("generate rejects min_tokens above max_tokens", func() {
		ctx := context.TODO()
		_, comm, _, err := startServerHandle(ctx, common.ModeEcho, nil, nil)
		Expect(err).NotTo(HaveOccurred())

		req := pb.GenerateRequest{
			RequestId: "123",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
			SamplingParams: &pb.SamplingParams{MaxTokens: new(uint32(5)), MinTokens: 6},
		}

		out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
		err = comm.Generate(&req, &out)
		Expect(status.Code(err)).To(Equal(codes.InvalidArgument))
		Expect(err.Error()).To(ContainSubstring("min_tokens"))
	})

	It("generate with a served model name", func() {
		ctx := context.TODO()
		_, comm, _, err := startServerHandle(ctx, common.ModeEcho, []string{
			"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho,
			"--served-model-name", "alias",
		}, nil)
		Expect(err).NotTo(HaveOccurred())

		req := pb.GenerateRequest{
			RequestId: "123",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
		}

		out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
		err = comm.Generate(&req, &out)
		Expect(err).NotTo(HaveOccurred())
		Expect(out.responses).To(HaveLen(1))
		Expect(out.responses[0].GetComplete().OutputIds).To(HaveLen(4))
	})

	It("failure", func() {
		ctx := context.TODO()
		_, comm, _, err := startServerHandle(ctx, common.ModeRandom, []string{
			"cmd", "--model", common.TestModelName,
			"--failure-injection-rate", "100",
		}, nil)
		Expect(err).NotTo(HaveOccurred())
		req := pb.GenerateRequest{
			RequestId: "123",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
		}

		out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
		err = comm.Generate(&req, &out)
		Expect(err).To(HaveOccurred())
	})

	It("failure status carries the error message", func() {
		ctx := context.TODO()
		_, comm, _, err := startServerHandle(ctx, common.ModeRandom, []string{
			"cmd", "--model", common.TestModelName,
			"--failure-injection-rate", "100", "--failure-types", common.FailureTypeServerError,
		}, nil)
		Expect(err).NotTo(HaveOccurred())
		req := pb.GenerateRequest{
			RequestId: "123",
			Input: &pb.GenerateRequest_Tokenized{
				Tokenized: &pb.TokenizedInput{
					InputIds: []uint32{32, 45, 78, 13},
				},
			},
		}

		out := mockGenerateServer{start: time.Now(), ctx: context.Background()}
		err = comm.Generate(&req, &out)
		st, ok := status.FromError(err)
		Expect(ok).To(BeTrue())
		Expect(st.Code()).To(Equal(codes.Unavailable))
		Expect(st.Message()).To(Equal("The server is overloaded or not ready yet."))
	})

}))

type emptyResponseProcessor struct{ communication.Processor }

func (emptyResponseProcessor) HandleRequest(ctx context.Context, req endpoint.Request) (int, bool,
	*common.Channel[*endpoint.ResponseInfo], *api.Error, bool) {
	ch := common.NewChannel[*endpoint.ResponseInfo]("empty", 0, ctx.Done())
	close(ch.Channel)
	return 1, req.IsStream(), &ch, nil, false
}

func checkQueuedGRPC(want codes.Code, call func(context.Context, *communication.Communication) error) {
	GinkgoHelper()
	sim, comm, _, err := startServerHandle(context.Background(), common.ModeEcho, []string{
		"cmd", "--model", common.TestModelName, "--mode", common.ModeEcho, "--max-num-seqs", "1", "--time-to-first-token", "5s",
	}, nil)
	Expect(err).NotTo(HaveOccurred())

	blocker, stop := context.WithCancel(context.Background())
	DeferCleanup(func() {
		stop()
		Eventually(sim.OpenRequests).Should(BeZero())
	})
	req := api.NewGenerationRequest("blocker", false, common.TestModelName, nil)
	req.Prompt = testUserMessage
	_, _, _, apiErr, _ := sim.HandleRequest(blocker, &endpoint.GenerationRequest{GenerationRequest: *req})
	Expect(apiErr).To(BeNil())
	Eventually(sim.OpenRequests).Should(Equal(int64(1)))

	ctx, cancel := context.WithTimeout(context.Background(), 250*time.Millisecond)
	defer cancel()
	result := make(chan error, 1)
	go func() { result <- call(ctx, comm) }()
	Eventually(sim.OpenRequests).Should(Equal(int64(2)))
	Expect(ctx.Err()).NotTo(HaveOccurred())
	if want == codes.Canceled {
		cancel()
	}
	<-ctx.Done()
	start := time.Now()
	Eventually(result, 6*time.Second).Should(Receive(&err))
	elapsed := time.Since(start)
	Expect(status.Code(err)).To(Equal(want), "returned %s after %s", status.Code(err), elapsed)
	Expect(elapsed).To(BeNumerically("<", 500*time.Millisecond))
}

type mockGenerateServer struct {
	grpc.ServerStream
	ctx               context.Context
	responses         []*pb.GenerateResponse
	start             time.Time
	firstResponseTime time.Duration
	totalResponseTime time.Duration
	err               error
}

func (m *mockGenerateServer) Context() context.Context {
	return m.ctx
}
func (m *mockGenerateServer) Send(resp *pb.GenerateResponse) error {
	if m.firstResponseTime == 0 {
		m.firstResponseTime = time.Since(m.start)
	}
	m.totalResponseTime = time.Since(m.start)
	m.responses = append(m.responses, resp)
	return m.err
}
func (m *mockGenerateServer) SetTrailer(metadata.MD)       {}
func (m *mockGenerateServer) RecvMsg(interface{}) error    { return io.EOF }
func (m *mockGenerateServer) SendHeader(metadata.MD) error { return nil }
func (m *mockGenerateServer) SendMsg(interface{}) error    { return nil }
func (m *mockGenerateServer) SetHeader(metadata.MD) error  { return nil }
