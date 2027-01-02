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

package endpoint

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strconv"
	"time"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/tokenizer"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"github.com/valyala/fasthttp"
	"k8s.io/klog/v2"
)

// ptrInt64 and ptrInt return pointers to their argument; small helpers for
// building request fixtures without leaking temp vars into each test.
func ptrInt64(v int64) *int64 { return &v }
func ptrInt(v int) *int       { return &v }

// newTextCompletionsFixture builds a TextCompletionsParsedRequest populated
// with a cross-section of fields that Split must preserve on each sub-request.
// Keep this exhaustive — if you add a field to the parsed type that should
// survive the copy, add it here too.
func newTextCompletionsFixture() *TextCompletionsParsedRequest {
	req := &TextCompletionsParsedRequest{}
	req.RequestID = "req-abc"
	req.Model = "test-model"
	req.DisplayedModel = "test-model-alias"
	req.Stream = true
	req.IgnoreEOS = true
	req.StreamOptions = &api.StreamOptions{IncludeUsage: true}
	threshold := 0.25
	req.CacheHitThreshold = &threshold
	req.Prompt = []api.PromptInput{{Text: "one"}, {Text: "two"}}
	req.MaxTokens = ptrInt64(42)
	req.Logprobs = ptrInt(3)
	return req
}

var _ = Describe("convertInputToMessages", func() {
	It("converts text-only input to raw message content", func() {
		input := []api.InputItem{
			&api.InputMessage{
				Type: "message",
				Role: api.RoleUser,
				Content: []api.InputContent{
					{Type: api.ResponsesInputText, Text: "Hello"},
				},
			},
		}
		messages := convertInputToMessages(input)
		Expect(messages).To(HaveLen(1))
		Expect(messages[0].Role).To(Equal(api.RoleUser))
		Expect(messages[0].Content.Raw).To(Equal("Hello"))
	})

	It("converts image input to structured content with image_url block", func() {
		input := []api.InputItem{
			&api.InputMessage{
				Type: "message",
				Role: api.RoleUser,
				Content: []api.InputContent{
					{Type: api.ResponsesInputText, Text: "Describe this"},
					{Type: api.ResponsesInputImage, ImageURL: "https://example.com/img.png"},
				},
			},
		}
		messages := convertInputToMessages(input)
		Expect(messages).To(HaveLen(1))
		Expect(messages[0].Content.Structured).To(HaveLen(2))
		Expect(messages[0].Content.Structured[0].Type).To(Equal("text"))
		Expect(messages[0].Content.Structured[0].Text).To(Equal("Describe this"))
		Expect(messages[0].Content.Structured[1].Type).To(Equal("image_url"))
		Expect(messages[0].Content.Structured[1].ImageURL.Url).To(Equal("https://example.com/img.png"))
	})

	It("converts audio input to structured content with input_audio block", func() {
		input := []api.InputItem{
			&api.InputMessage{
				Type: "message",
				Role: api.RoleUser,
				Content: []api.InputContent{
					{Type: api.ResponsesInputText, Text: "What does this say?"},
					{Type: api.ResponsesInputAudio, AudioData: "base64data", AudioFormat: "wav"},
				},
			},
		}
		messages := convertInputToMessages(input)
		Expect(messages).To(HaveLen(1))
		Expect(messages[0].Content.Structured).To(HaveLen(2))
		Expect(messages[0].Content.Structured[0].Type).To(Equal("text"))
		Expect(messages[0].Content.Structured[0].Text).To(Equal("What does this say?"))
		Expect(messages[0].Content.Structured[1].Type).To(Equal("input_audio"))
		Expect(messages[0].Content.Structured[1].InputAudio.Data).To(Equal("base64data"))
		Expect(messages[0].Content.Structured[1].InputAudio.Format).To(Equal("wav"))
	})

	It("converts mixed text, image, and audio content to structured blocks", func() {
		input := []api.InputItem{
			&api.InputMessage{
				Type: "message",
				Role: api.RoleUser,
				Content: []api.InputContent{
					{Type: api.ResponsesInputText, Text: "Look at this"},
					{Type: api.ResponsesInputImage, ImageURL: "https://example.com/a.png"},
					{Type: api.ResponsesInputAudio, AudioData: "audio==", AudioFormat: "mp3"},
				},
			},
		}
		messages := convertInputToMessages(input)
		Expect(messages).To(HaveLen(1))
		blocks := messages[0].Content.Structured
		Expect(blocks).To(HaveLen(3))
		Expect(blocks[0].Type).To(Equal("text"))
		Expect(blocks[1].Type).To(Equal("image_url"))
		Expect(blocks[2].Type).To(Equal("input_audio"))
	})

	It("uses raw content for single text-only message", func() {
		input := []api.InputItem{
			&api.InputMessage{
				Type: "message",
				Role: api.RoleUser,
				Content: []api.InputContent{
					{Type: api.ResponsesInputText, Text: "Simple message"},
				},
			},
		}
		messages := convertInputToMessages(input)
		Expect(messages).To(HaveLen(1))
		// Single text-only input -> raw content (not structured)
		Expect(messages[0].Content.Raw).To(Equal("Simple message"))
		Expect(messages[0].Content.Structured).To(BeNil())
	})

	It("uses structured content for single image-only message", func() {
		input := []api.InputItem{
			&api.InputMessage{
				Type: "message",
				Role: api.RoleUser,
				Content: []api.InputContent{
					{Type: api.ResponsesInputImage, ImageURL: "https://example.com/img.png"},
				},
			},
		}
		messages := convertInputToMessages(input)
		Expect(messages).To(HaveLen(1))
		// Even single image -> structured content (multimodal)
		Expect(messages[0].Content.Structured).To(HaveLen(1))
		Expect(messages[0].Content.Structured[0].Type).To(Equal("image_url"))
	})
})

var _ = Describe("ChatCompletionsRequest.Validate", func() {
	It("rejects an empty messages array", func() {
		req := &ChatCompletionsRequest{}
		req.Messages = []api.Message{}

		err := req.Validate(nil)
		Expect(err).NotTo(BeNil())
		Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
		Expect(err.Message).To(Equal("messages must not be empty"))
	})

	It("accepts a request carrying at least one message", func() {
		req := &ChatCompletionsRequest{}
		req.Messages = []api.Message{{Role: api.RoleUser}}

		Expect(req.Validate(nil)).To(BeNil())
	})
})

var _ = Describe("TextCompletionsParsedRequest.Split", func() {
	It("returns one sub-request per array element with suffixed RequestIDs", func() {
		orig := newTextCompletionsFixture()

		subs := orig.Split()

		Expect(subs).To(HaveLen(2))
		first := subs[0].(*TextCompletionsRequest)
		second := subs[1].(*TextCompletionsRequest)
		Expect(first.GetRequestID()).To(Equal("req-abc-0"))
		Expect(first.Prompt).To(Equal(api.PromptInput{Text: "one"}))
		Expect(second.GetRequestID()).To(Equal("req-abc-1"))
		Expect(second.Prompt).To(Equal(api.PromptInput{Text: "two"}))
	})

	It("preserves non-prompt fields on each sub-request", func() {
		orig := newTextCompletionsFixture()

		subs := orig.Split()
		sub := subs[0].(*TextCompletionsRequest)

		Expect(sub.GetModel()).To(Equal(orig.GetModel()))
		Expect(sub.GetDisplayedModel()).To(Equal(orig.GetDisplayedModel()))
		Expect(sub.IsStream()).To(Equal(orig.IsStream()))
		Expect(sub.IncludeUsage()).To(Equal(orig.IncludeUsage()))
		Expect(sub.GetIgnoreEOS()).To(Equal(orig.GetIgnoreEOS()))
		Expect(sub.ExtractMaxTokens()).To(Equal(orig.ExtractMaxTokens()))
		Expect(sub.GetLogprobs()).To(Equal(orig.GetLogprobs()))
		Expect(sub.GetCacheHitThreshold()).To(Equal(orig.GetCacheHitThreshold()))
	})

	It("carries token-id prompts through Split and pre-populates TokenizedPrompt", func() {
		orig := &TextCompletionsParsedRequest{}
		orig.RequestID = "req-xyz"
		orig.Model = "test-model"
		orig.Prompt = []api.PromptInput{{Tokens: []uint32{10, 20, 30}}}

		subs := orig.Split()

		Expect(subs).To(HaveLen(1))
		sub := subs[0].(*TextCompletionsRequest)
		Expect(sub.GetRequestID()).To(Equal("req-xyz-0"))
		Expect(sub.Prompt).To(Equal(api.PromptInput{Tokens: []uint32{10, 20, 30}}))
		// AsSingle pre-populates TokenizedPrompt so the worker skips encode().
		Expect(sub.TokenizedPrompt()).To(Equal(&api.Tokenized{Tokens: []uint32{10, 20, 30}}))
	})

	It("does not mutate the parsed request", func() {
		orig := newTextCompletionsFixture()
		origPrompt := append([]api.PromptInput(nil), orig.Prompt...)
		origID := orig.GetRequestID()

		_ = orig.Split()

		Expect(orig.GetRequestID()).To(Equal(origID))
		Expect(orig.Prompt).To(Equal(origPrompt))
	})
})

var _ = Describe("HandleRequest", func() {
	It("returns a server error when response tokens cannot be generated", func() {
		runtime := &fakeRuntime{
			config:            &common.Configuration{MaxModelLen: 1024, Mode: common.ModeRandom},
			responseTokensErr: errors.New("invalid gen_tokens"),
		}
		req := &TextCompletionsRequest{}
		req.RequestID = "req-err"
		req.Prompt = api.PromptInput{Tokens: []uint32{1, 2, 3}}
		reqCtx := req.BuildRequestContext(runtime, common.Channel[*ResponseInfo]{}, 0, func() {})

		respCtx, err := reqCtx.HandleRequest()

		Expect(respCtx).To(BeNil())
		Expect(err).NotTo(BeNil())
		Expect(err.Code).To(Equal(fasthttp.StatusInternalServerError))
		Expect(err.Message).To(ContainSubstring("invalid gen_tokens"))
	})

	Context("when the render service answers with an error", func() {
		handleChatWithRenderAnswer := func(status int, body string) *api.Error {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(status)
				_, _ = w.Write([]byte(body))
			}))
			defer srv.Close()
			tk, err := tokenizer.NewHFTokenizer(context.Background(), klog.Background(), srv.URL, "m", time.Second, time.Second)
			Expect(err).NotTo(HaveOccurred())
			runtime := &fakeRuntime{
				config:    &common.Configuration{MaxModelLen: 2048, Mode: common.ModeRandom},
				tokenizer: tk,
			}
			req := &ChatCompletionsRequest{}
			Expect(req.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))).To(Succeed())
			req.SetRequestID("req-render")

			respCtx, apiErr := req.BuildRequestContext(runtime, common.Channel[*ResponseInfo]{}, 0, func() {}).HandleRequest()

			Expect(respCtx).To(BeNil())
			Expect(apiErr).NotTo(BeNil())
			return apiErr
		}

		It("returns a 400 from the render service to the client as it is", func() {
			// vLLM 0.33.0's render answer for a chat prompt over --max-model-len 2048
			apiErr := handleChatWithRenderAnswer(http.StatusBadRequest,
				`{"error":{"message":"This model's maximum context length is 2048 tokens. However, your prompt `+
					`contains at least 2049 input tokens, which exceeds this limit even without any output tokens. `+
					`Please reduce the length of the input prompt. (parameter=input_tokens, value=2049)",`+
					`"type":"BadRequestError","param":"input_tokens","code":400}}`)

			Expect(apiErr.Code).To(Equal(fasthttp.StatusBadRequest))
			Expect(apiErr.Type).To(Equal("BadRequestError"))
			Expect(apiErr.Message).To(Equal("This model's maximum context length is 2048 tokens. However, your prompt " +
				"contains at least 2049 input tokens, which exceeds this limit even without any output tokens. " +
				"Please reduce the length of the input prompt. (parameter=input_tokens, value=2049)"))
			Expect(apiErr.Param).To(HaveValue(Equal("input_tokens")))
		})

		DescribeTable("returns a server error for any other render answer",
			func(status int, body string) {
				apiErr := handleChatWithRenderAnswer(status, body)

				Expect(apiErr.Code).To(Equal(fasthttp.StatusInternalServerError))
			},
			// vLLM 0.33.0's render answer when it runs without --enable-scale-out
			Entry("403 from a render service without scale-out endpoints", http.StatusForbidden,
				`{"error":{"message":"Scale-out endpoints are disabled. Restart vllm serve with --enable-scale-out `+
					`to enable them.","type":"PermissionDeniedError","param":null,"code":403}}`),
			Entry("400 whose body is not an error object", http.StatusBadRequest, "bad request"),
		)
	})
})

var _ = DescribeTable("rejects empty output tokens",
	func(run func(tokenizer.Tokenizer) error, want string) {
		Expect(run(&recordingTokenizer{})).To(MatchError(want))
	},
	Entry("corruptedTokens", func(tk tokenizer.Tokenizer) error {
		reqCtx := baseRequestContext{runtime: &fakeRuntime{tokenizer: tk}}
		_, err := reqCtx.corruptedTokens(1)
		return err
	}, "render returned no tokens for '!'"),
	Entry("createToolCalls", func(tk tokenizer.Tokenizer) error {
		_, _, err := createToolCalls(makeTools(1), api.NewToolChoiceRequired(), &common.ToolCallConfig{},
			common.NewRandom(0, 0), tk, "call_")
		return err
	}, "render returned no tokens for tool arguments"),
)

var _ = Describe("baseRequestContext.validateTokenizedRequest", func() {
	It("rejects min_tokens above the context-clamped response maximum in random mode", func() {
		minTokens := int64(6)
		maxTokens := int64(20)
		req := &ChatCompletionsRequest{
			ChatCompletionsRequest: api.ChatCompletionsRequest{
				MinTokens:           &minTokens,
				MaxCompletionTokens: &maxTokens,
			},
		}
		req.SetTokenizedPrompt(&api.Tokenized{Tokens: make([]uint32, 95)})

		runtime := &fakeRuntime{config: &common.Configuration{
			Mode:        common.ModeRandom,
			MaxModelLen: 100,
		}}
		reqCtx := &chatCompletionReqCtx{
			baseRequestContext: baseRequestContext{runtime: runtime},
			req:                req,
		}
		reqCtx.RequestContext = reqCtx

		message, statusCode := reqCtx.validateTokenizedRequest()

		Expect(statusCode).To(Equal(400))
		Expect(message).To(ContainSubstring("min_tokens"))
	})

	It("rejects min_tokens above the default max when max_tokens is omitted", func() {
		minTokens := int64(6)
		req := &ChatCompletionsRequest{
			ChatCompletionsRequest: api.ChatCompletionsRequest{
				MinTokens: &minTokens,
			},
		}
		req.SetTokenizedPrompt(&api.Tokenized{Tokens: make([]uint32, 95)})

		runtime := &fakeRuntime{config: &common.Configuration{
			Mode:        common.ModeRandom,
			MaxModelLen: 100,
		}}
		reqCtx := &chatCompletionReqCtx{
			baseRequestContext: baseRequestContext{runtime: runtime},
			req:                req,
		}
		reqCtx.RequestContext = reqCtx

		message, statusCode := reqCtx.validateTokenizedRequest()

		Expect(statusCode).To(Equal(400))
		Expect(message).To(ContainSubstring("min_tokens must be less than or equal to max_tokens=5"))
	})

	DescribeTable("in echo mode",
		func(promptLen int, echoLen int, minTokens *int64, maxTokens *int64, ignoreEOS bool, maxModelLen int,
			expectedMessage string) {
			req := &ChatCompletionsRequest{
				ChatCompletionsRequest: api.ChatCompletionsRequest{MinTokens: minTokens, MaxTokens: maxTokens},
			}
			req.IgnoreEOS = ignoreEOS
			req.SetTokenizedPrompt(&api.Tokenized{Tokens: make([]uint32, promptLen)})
			req.SetTokenizedPromptForEcho(&api.Tokenized{Tokens: make([]uint32, echoLen)})

			runtime := &fakeRuntime{config: &common.Configuration{
				Mode:        common.ModeEcho,
				MaxModelLen: maxModelLen,
			}}
			reqCtx := &chatCompletionReqCtx{
				baseRequestContext: baseRequestContext{runtime: runtime},
				req:                req,
			}
			reqCtx.RequestContext = reqCtx

			message, statusCode := reqCtx.validateTokenizedRequest()

			if expectedMessage == "" {
				Expect(statusCode).To(Equal(200))
				Expect(message).To(BeEmpty())
			} else {
				Expect(statusCode).To(Equal(400))
				Expect(message).To(ContainSubstring(expectedMessage))
			}
		},
		Entry("accepts min_tokens within the echo length", 50, 10, new(int64(10)), nil, false, 100, ""),
		Entry("accepts min_tokens above the echo length", 5, 5, new(int64(20)), nil, false, 100, ""),
		Entry("rejects min_tokens above max_tokens", 50, 10, new(int64(5)), new(int64(4)), false, 100,
			"min_tokens must be less than or equal to max_tokens=4, got 5."),
		Entry("rejects min_tokens above the room left in the context window", 50, 10, new(int64(60)), nil, false, 100,
			"min_tokens must be less than or equal to max_tokens=50, got 60."),
		Entry("accepts min_tokens above the echo length when the echo is padded to max_tokens", 50, 3, new(int64(10)), new(int64(20)), true, 100, ""),
		Entry("accepts an echo response that does not fit in the context window", 50, 50, nil, nil, false, 51, ""),
		Entry("accepts an echo padded to max_tokens that does not fit in the context window", 50, 10, nil, new(int64(20)), true, 60, ""),
		Entry("rejects a prompt that fills the context window", 50, 10, nil, nil, false, 50,
			"This model's maximum context length is 50 tokens. However, you requested 50 tokens in the messages."),
	)
})

var _ = Describe("validateRequest", func() {
	It("accepts min_tokens set to zero", func() {
		minTokens := int64(0)
		maxTokens := int64(20)
		req := &api.ChatCompletionsRequest{
			MinTokens:           &minTokens,
			MaxCompletionTokens: &maxTokens,
		}

		Expect(validateRequest(req)).To(BeNil())
	})
})

var _ = Describe("ValidateN", func() {
	const maxN = 16
	DescribeTable("bounds n",
		func(n int, wantErr bool) {
			body := []byte(`{"model":"m","messages":[{"role":"user","content":"hi"}],"n":` + strconv.Itoa(n) + `}`)
			var req ChatCompletionsRequest
			Expect(json.Unmarshal(body, &req)).To(Succeed())
			if wantErr {
				Expect(ValidateN(&req, maxN)).NotTo(BeNil())
			} else {
				Expect(ValidateN(&req, maxN)).To(BeNil())
			}
		},
		Entry("one", 1, false),
		Entry("the limit", maxN, false),
		Entry("above the limit", maxN+1, true),
		Entry("huge", 1000000000000000000, true),
	)
})

var _ = Describe("ValidatePromptCount", func() {
	const maxPrompts = 2
	DescribeTable("bounds the prompt array",
		func(body string, wantErr bool) {
			var req TextCompletionsParsedRequest
			Expect(req.Unmarshal([]byte(body))).To(Succeed())
			if wantErr {
				Expect(ValidatePromptCount(&req, maxPrompts)).NotTo(BeNil())
			} else {
				Expect(ValidatePromptCount(&req, maxPrompts)).To(BeNil())
			}
		},
		Entry("one prompt", `{"model":"m","prompt":"a"}`, false),
		Entry("the limit", `{"model":"m","prompt":["a","b"]}`, false),
		Entry("above the limit", `{"model":"m","prompt":["a","b","c"]}`, true),
		Entry("one tokenized prompt", `{"model":"m","prompt":[1,2,3,4,5]}`, false),
		Entry("tokenized prompts above the limit", `{"model":"m","prompt":[[1],[2],[3]]}`, true),
	)

	It("ignores other request types", func() {
		var req ChatCompletionsRequest
		Expect(json.Unmarshal([]byte(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`), &req)).To(Succeed())
		Expect(ValidatePromptCount(&req, 0)).To(BeNil())
	})
})

var _ = Describe("ValidateLogprobs", func() {
	const maxLogprobs = 20
	chat := func(top int) (api.Request, error) {
		body := `{"model":"m","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":` + strconv.Itoa(top) + `}`
		var req ChatCompletionsRequest
		return &req, json.Unmarshal([]byte(body), &req)
	}
	text := func(logprobs int) (api.Request, error) {
		body := `{"model":"m","prompt":"hi","logprobs":` + strconv.Itoa(logprobs) + `}`
		var req TextCompletionsParsedRequest
		return &req, json.Unmarshal([]byte(body), &req)
	}
	responses := func(top int) (api.Request, error) {
		body := `{"model":"m","input":"hi","include":["message.output_text.logprobs"],"top_logprobs":` + strconv.Itoa(top) + `}`
		var req ResponsesRequest
		return &req, json.Unmarshal([]byte(body), &req)
	}
	DescribeTable("bounds the requested logprobs",
		func(newReq func(int) (api.Request, error), logprobs int, wantErr bool) {
			req, err := newReq(logprobs)
			Expect(err).NotTo(HaveOccurred())
			if wantErr {
				Expect(ValidateLogprobs(req, maxLogprobs)).NotTo(BeNil())
			} else {
				Expect(ValidateLogprobs(req, maxLogprobs)).To(BeNil())
			}
		},
		Entry("chat completions at the limit", chat, maxLogprobs, false),
		Entry("chat completions above the limit", chat, maxLogprobs+1, true),
		Entry("chat completions huge", chat, 1000000000000000000, true),
		Entry("text completions at the limit", text, maxLogprobs, false),
		Entry("text completions above the limit", text, maxLogprobs+1, true),
		Entry("text completions huge", text, 1000000000000000000, true),
		Entry("responses at the limit", responses, maxLogprobs, false),
		Entry("responses above the limit", responses, maxLogprobs+1, true),
		Entry("responses huge", responses, 1000000000000000000, true),
	)

	It("ignores top_logprobs when logprobs are not requested", func() {
		body := `{"model":"m","messages":[{"role":"user","content":"hi"}],"top_logprobs":1000000000000000000}`
		var req ChatCompletionsRequest
		Expect(json.Unmarshal([]byte(body), &req)).To(Succeed())
		Expect(ValidateLogprobs(&req, maxLogprobs)).To(BeNil())
	})
})

type workerProtocol struct {
	DecisionProtocol
	prompts []string
}

func (p workerProtocol) QuestionCount() int      { return len(p.prompts) }
func (p workerProtocol) PromptText(i int) string { return p.prompts[i] }

var _ = Describe("Decision worker", func() {
	DescribeTable("uses decision token counts instead of the response dataset",
		func(prompts []string) {
			req := &DecisionRequest{Protocol: workerProtocol{prompts: prompts}, DefaultModel: common.TestModelName}
			req.SetRequestID("decision-counts")
			req.SetDisplayedModel("alias")
			runtime := &fakeRuntime{
				config:            &common.Configuration{Mode: common.ModeEcho, MaxModelLen: 1024},
				tokenizer:         tokenizer.NewSimpleTokenizer(),
				responseTokensErr: errors.New("the response dataset must not be used"),
			}
			parts := req.Split()
			Expect(parts).To(HaveLen(len(prompts)))
			for _, part := range parts {
				Expect(part.GetRequestID()).NotTo(Equal(req.GetRequestID()))
				Expect(part.GetDisplayedModel()).To(Equal("alias"))
			}
			part := parts[0]
			resp, err := part.BuildRequestContext(runtime, common.Channel[*ResponseInfo]{}, 0, nil).HandleRequest()
			Expect(err).To(BeNil())
			Expect(resp.UsageData().PromptTokens).To(BeNumerically(">", 0))
			Expect(resp.UsageData().CompletionTokens).To(Equal(1))
			Expect(resp.UsageData().TotalTokens).To(Equal(resp.UsageData().PromptTokens + 1))
			Expect(resp.ResponseTokens().Length()).To(Equal(1))
			Expect(resp.DisplayModel()).To(Equal("alias"))
			Expect(part.TokenizedPrompt().Strings).To(BeEmpty())
			runtime.config.MaxModelLen = 1
			_, err = part.BuildRequestContext(runtime, common.Channel[*ResponseInfo]{}, 0, nil).HandleRequest()
			Expect(err).NotTo(BeNil())
			Expect(err.Code).To(Equal(fasthttp.StatusBadRequest))
		},
		Entry("multiple questions", []string{"x\nq", "x\nr"}),
		Entry("single question", []string{"x\nq"}),
	)
})
