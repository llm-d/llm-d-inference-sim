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
	"fmt"
	"net"
	"time"

	"github.com/buaazp/fasthttprouter"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	healthpb "google.golang.org/grpc/health/grpc_health_v1"
	"google.golang.org/grpc/status"
	"k8s.io/klog/v2"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/communication/grpc/pb"
)

// fakeTransport is a minimal Transport double for testing the behaviour this
// package gates on the active engine -- gRPC support and the error wire format
// -- independent of any real engine.
type fakeTransport struct {
	grpcSupported         bool
	keepsCutNamedToolCall bool
}

func (fakeTransport) NewRequestValidator() (RequestValidator, error) { return nil, nil }

func (fakeTransport) BindHTTP(*fasthttprouter.Router, *Communication) {}

func (f fakeTransport) BindGRPC(server *grpc.Server, comm *Communication) bool {
	if f.grpcSupported {
		pb.RegisterVllmEngineServer(server, comm)
	}
	return f.grpcSupported
}

func (fakeTransport) ErrorBody(err api.Error, route api.ErrorRoute) any {
	if route == api.ErrorRouteMessages {
		return api.NewMessagesErrorResponse(err.Type, err.Message)
	}
	return api.ErrorResponse{Error: err}
}

func (f fakeTransport) StreamErrorBody(err api.Error, route api.ErrorRoute) any {
	return f.ErrorBody(err, route)
}

func (fakeTransport) DecorateChatChoice(choice api.ChatRespChoice) api.ChatRespChoice { return choice }

func (fakeTransport) DecorateChatChunkChoice(choice api.ChatRespChunkChoice) api.ChatRespChunkChoice {
	return choice
}

func (fakeTransport) ChatToolCallsFinishReason(bool) string { return common.ToolsFinishReason }

func (f fakeTransport) KeepsCutNamedToolCall() bool { return f.keepsCutNamedToolCall }

func (fakeTransport) AcceptsEchoOnly() bool { return true }

func (fakeTransport) EmptyModelNotFound(api.ErrorRoute) bool { return false }

func (fakeTransport) ReadsRequestIDHeader(api.ErrorRoute) bool { return false }

func (fakeTransport) StreamErrorInBand(api.Error, api.ErrorRoute) bool { return false }

func (fakeTransport) DecorateTextChoice(choice api.TextRespChoice) api.TextRespChoice { return choice }

func (fakeTransport) DecorateMessagesCountTokens(resp api.MessagesCountTokensResponse) api.MessagesCountTokensResponse {
	return resp
}

func (fakeTransport) DecorateMessagesDeltaUsage(usage api.MessagesStreamUsage, _ api.MessagesUsage) api.MessagesStreamUsage {
	return usage
}

func (fakeTransport) ReasoningFieldName() string    { return api.ReasoningField }
func (fakeTransport) DataParallelRankLabel() string { return "engine" }

func (fakeTransport) DataParallelRankRoutes() []string { return nil }

func (fakeTransport) DataParallelRank(string, *fasthttp.Request, *common.Configuration) (*int, *api.Error) {
	return nil, nil
}

func (fakeTransport) LoadMetrics() []LoadMetric {
	return []LoadMetric{{Name: "waiting", Gauge: "test:waiting"}, {Name: "usage", Gauge: "test:usage", Ratio: true}}
}

func (fakeTransport) ChatReasoningUsage() bool { return false }

func (fakeTransport) ChatReturnTokenIDs() bool { return true }

func (fakeTransport) ForwardedPromptTokenIDs(*common.Configuration) bool { return true }

func (fakeTransport) DecorateTokenizeResponse(resp api.TokenizeResponse, _ api.TokenizeRequest, _ []string) api.TokenizeResponse {
	return resp
}

var _ = Describe("bindGRPC", func() {
	var comm *Communication

	BeforeEach(func() {
		comm = New(klog.Background(), nil, strictTestRuntime{config: common.NewConfig()})
	})

	It("returns no server for an engine with no gRPC surface", func() {
		server, ok := comm.bindGRPC(fakeTransport{grpcSupported: false})
		Expect(ok).To(BeFalse())
		Expect(server).To(BeNil())
	})

	It("returns a bound server for an engine with a gRPC surface", func() {
		server, ok := comm.bindGRPC(fakeTransport{grpcSupported: true})
		Expect(ok).To(BeTrue())
		Expect(server).NotTo(BeNil())
	})

	DescribeTable("serves the standard gRPC health service",
		func(service string, expectedStatus healthpb.HealthCheckResponse_ServingStatus, expectedCode codes.Code) {
			server, ok := comm.bindGRPC(fakeTransport{grpcSupported: true})
			Expect(ok).To(BeTrue())
			listener, err := net.Listen("tcp", "127.0.0.1:0")
			Expect(err).NotTo(HaveOccurred())
			go func() { _ = server.Serve(listener) }()
			DeferCleanup(server.Stop)

			conn, err := grpc.NewClient(listener.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
			Expect(err).NotTo(HaveOccurred())
			DeferCleanup(conn.Close)

			resp, err := healthpb.NewHealthClient(conn).Check(context.TODO(), &healthpb.HealthCheckRequest{Service: service})
			Expect(status.Code(err)).To(Equal(expectedCode))
			Expect(resp.GetStatus()).To(Equal(expectedStatus))
		},
		Entry("the server as a whole", "", healthpb.HealthCheckResponse_SERVING, codes.OK),
		Entry("the engine service", "vllm.grpc.engine.VllmEngine", healthpb.HealthCheckResponse_SERVING, codes.OK),
		Entry("the health service itself", "grpc.health.v1.Health", healthpb.HealthCheckResponse_UNKNOWN, codes.NotFound),
		Entry("an unknown service", "unknown.Service", healthpb.HealthCheckResponse_UNKNOWN, codes.NotFound),
	)

	DescribeTable("reports the standard gRPC health service as NOT_SERVING until startup-duration elapses",
		func(service string) {
			comm.Config().StartupDuration = 300 * time.Millisecond
			server, ok := comm.bindGRPC(fakeTransport{grpcSupported: true})
			Expect(ok).To(BeTrue())
			listener, err := net.Listen("tcp", "127.0.0.1:0")
			Expect(err).NotTo(HaveOccurred())
			go func() { _ = server.Serve(listener) }()
			DeferCleanup(server.Stop)

			conn, err := grpc.NewClient(listener.Addr().String(), grpc.WithTransportCredentials(insecure.NewCredentials()))
			Expect(err).NotTo(HaveOccurred())
			DeferCleanup(conn.Close)
			check := func() (healthpb.HealthCheckResponse_ServingStatus, error) {
				resp, err := healthpb.NewHealthClient(conn).Check(context.TODO(), &healthpb.HealthCheckRequest{Service: service})
				return resp.GetStatus(), err
			}

			Expect(check()).To(Equal(healthpb.HealthCheckResponse_NOT_SERVING))
			Eventually(check, 5*time.Second, 20*time.Millisecond).Should(Equal(healthpb.HealthCheckResponse_SERVING))
		},
		Entry("the server as a whole", ""),
		Entry("the engine service", "vllm.grpc.engine.VllmEngine"),
	)
})

// drainingProcessor reports a request in flight until release is closed, which
// holds Start in its drain.
type drainingProcessor struct {
	Processor
	release chan struct{}
}

func (p drainingProcessor) OpenRequests() int64 {
	select {
	case <-p.release:
		return 0
	default:
		return 1
	}
}

var _ = Describe("Start", func() {
	DescribeTable("reports the standard gRPC health service as NOT_SERVING while draining",
		func(service string) {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			DeferCleanup(cancel)
			sim := newRunningSim(ctx)
			port, err := common.FreeTCPPort()
			Expect(err).NotTo(HaveOccurred())
			sim.Context.Config().Port = port
			processor := drainingProcessor{Processor: sim, release: make(chan struct{})}
			DeferCleanup(func() {
				select {
				case <-processor.release:
				default:
					close(processor.release)
				}
			})
			serverCtx, stop := context.WithCancel(ctx)
			done := make(chan error, 1)
			go func() {
				done <- New(klog.Background(), processor, &sim.Context).Start(serverCtx, fakeTransport{grpcSupported: true})
			}()

			conn, err := grpc.NewClient(fmt.Sprintf("127.0.0.1:%d", port), grpc.WithTransportCredentials(insecure.NewCredentials()))
			Expect(err).NotTo(HaveOccurred())
			DeferCleanup(conn.Close)
			check := func() (healthpb.HealthCheckResponse_ServingStatus, error) {
				resp, err := healthpb.NewHealthClient(conn).Check(ctx, &healthpb.HealthCheckRequest{Service: service}, grpc.WaitForReady(true))
				return resp.GetStatus(), err
			}
			Expect(check()).To(Equal(healthpb.HealthCheckResponse_SERVING))

			stop()
			Eventually(check).Should(Equal(healthpb.HealthCheckResponse_NOT_SERVING))

			close(processor.release)
			Eventually(done).Should(Receive(BeNil()))
		},
		Entry("the server as a whole", ""),
		Entry("the engine service", "vllm.grpc.engine.VllmEngine"),
	)
})
