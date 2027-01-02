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
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
	crlog "sigs.k8s.io/controller-runtime/pkg/log"
)

type HFTokenizer struct {
	baseTokenizer

	baseModel    string
	ctx          context.Context
	logger       logr.Logger
	renderClient *renderClient

	// versionMu guards the render service's vLLM version, read from its
	// /version on first use. A service without a usable /version has version "".
	versionMu      sync.Mutex
	versionChecked bool
	version        string
}

// minTokenizeVersion is the first vLLM version whose render service serves /tokenize.
var minTokenizeVersion = [3]int{0, 24, 0}

// minMessagesRenderVersion is the first vLLM version whose render service serves /v1/messages/render.
var minMessagesRenderVersion = [3]int{0, 29, 0}

var vllmVersionRe = regexp.MustCompile(`^v?(\d+)\.(\d+)\.(\d+)`)

// HF Tokenizer
func NewHFTokenizer(ctx context.Context, logger logr.Logger, renderURL, baseModel string,
	timeout, mmTimeout time.Duration) (*HFTokenizer, error) {
	crlog.SetLogger(logger)
	url := strings.TrimRight(renderURL, "/")
	logger.V(logging.INFO).Info("HF tokenizer created", "render URL", url)
	return &HFTokenizer{
		baseTokenizer: newBaseTokenizer(),
		ctx:           ctx,
		baseModel:     baseModel,
		renderClient:  newRenderClient(ctx, logger, renderURL, timeout, mmTimeout),
		logger:        logger,
	}, nil
}

func (hft *HFTokenizer) RenderText(text string) ([]uint32, []string, error) {
	req := api.NewTextCompletionsRenderRequest(hft.baseModel, text)

	tokens, strTokens, _, err := hft.renderRequest(&req, text)

	return tokens, strTokens, err
}

func (hft *HFTokenizer) RenderOutputText(text string) ([]uint32, []string, error) {
	req := api.NewTextCompletionsRenderRequest(hft.baseModel, text)
	req.AddSpecialTokens = new(false)

	tokens, strTokens, _, err := hft.renderRequest(&req, text)

	return tokens, strTokens, err
}

func (hft *HFTokenizer) RenderMessages(messages []api.Message, tools api.RenderTools, mmPayload string) ([]uint32, []string, *api.RenderMMFeatures, error) {
	req := api.NewChatCompletionsRenderRequest(hft.baseModel, messages, tools, mmPayload)

	return hft.renderRequest(&req, FlattenMessages(messages))
}

// RenderAnthropicMessages posts the client's body to the render service's
// /v1/messages/render, so vLLM converts it to chat completions with its own
// rules. A render service older than minMessagesRenderVersion renders the
// chat completions conversion instead.
func (hft *HFTokenizer) RenderAnthropicMessages(req AnthropicRequest, mmPayload string) ([]uint32, []string, *api.RenderMMFeatures, error) {
	if !hft.renderVersionAtLeast(minMessagesRenderVersion) {
		return hft.RenderMessages(req.Messages, req.Tools, mmPayload)
	}
	payload, err := hft.messagesRenderPayload(req, mmPayload)
	if err != nil {
		return nil, nil, nil, err
	}
	chatReq := api.NewChatCompletionsRenderRequest(hft.baseModel, req.Messages, req.Tools, mmPayload)
	tokenIDs, features, err := hft.renderClient.render("/v1/messages", payload, chatReq.IsMultiModal())
	if err != nil {
		return nil, nil, nil, fmt.Errorf("RenderRequest: %w", err)
	}
	return tokenIDs, hft.splitIntoTokens(FlattenMessages(req.Messages), len(tokenIDs)), features, nil
}

// countTokensFields are the fields vLLM's /v1/messages/count_tokens reads. It
// ignores the rest, which /v1/messages/render would validate.
var countTokensFields = []string{"model", "messages", "system", "tools", "tool_choice", "thinking",
	"output_config", "chat_template_kwargs"}

// minThinkingBudget is the smallest thinking.budget_tokens vLLM accepts.
const minThinkingBudget = 1024

// messagesRenderPayload returns the request's body with the base model and
// mmPayload, without the forwarded prompt ids, which the render service could
// return instead of the rendered prompt.
func (hft *HFTokenizer) messagesRenderPayload(req AnthropicRequest, mmPayload string) ([]byte, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(req.Body, &fields); err != nil {
		return nil, err
	}
	if req.CountTokens {
		var err error
		if fields, err = countTokensRenderFields(fields); err != nil {
			return nil, err
		}
	}
	model, err := json.Marshal(hft.baseModel)
	if err != nil {
		return nil, err
	}
	fields["model"] = model
	delete(fields, "mm_payload")
	delete(fields, "return_mm_kwargs")
	// The other kv_transfer_params stay: with do_remote_decode, vLLM skips its
	// check of max_tokens against the thinking budget.
	var kv map[string]json.RawMessage
	if json.Unmarshal(fields["kv_transfer_params"], &kv) == nil && kv["prompt_token_ids"] != nil {
		delete(kv, "prompt_token_ids")
		if fields["kv_transfer_params"], err = json.Marshal(kv); err != nil {
			return nil, err
		}
	}
	if mmPayload != "" {
		fields["mm_payload"], err = json.Marshal(mmPayload)
		if err != nil {
			return nil, err
		}
	}
	return json.Marshal(fields)
}

// countTokensRenderFields returns the count_tokens fields of a body, with the
// max_tokens /v1/messages/render requires. vLLM requires max_tokens to exceed
// an enabled thinking budget, so a valid budget is lowered to the minimum; the
// budget does not change the rendered prompt.
func countTokensRenderFields(body map[string]json.RawMessage) (map[string]json.RawMessage, error) {
	fields := map[string]json.RawMessage{"max_tokens": json.RawMessage("1")}
	for _, name := range countTokensFields {
		if v, found := body[name]; found {
			fields[name] = v
		}
	}
	var thinking map[string]json.RawMessage
	if json.Unmarshal(fields["thinking"], &thinking) != nil {
		return fields, nil
	}
	var thinkingType string
	var budget int64
	if json.Unmarshal(thinking["type"], &thinkingType) != nil || thinkingType != "enabled" ||
		json.Unmarshal(thinking["budget_tokens"], &budget) != nil || budget < minThinkingBudget {
		return fields, nil
	}
	thinking["budget_tokens"] = json.RawMessage(strconv.Itoa(minThinkingBudget))
	b, err := json.Marshal(thinking)
	if err != nil {
		return nil, err
	}
	fields["thinking"] = b
	fields["max_tokens"] = json.RawMessage(strconv.Itoa(minThinkingBudget + 1))
	return fields, nil
}

// Detokenize decodes token ids through the render service's
// /v1/completions/derender endpoint.
func (hft *HFTokenizer) Detokenize(tokenIDs []uint32) (string, error) {
	payload, err := json.Marshal(api.NewDetokenizeDerenderRequest(hft.baseModel, tokenIDs))
	if err != nil {
		return "", err
	}
	return hft.renderClient.derender(payload)
}

// Tokenize forwards the request to the render service's /tokenize endpoint,
// so the token IDs and strings are the model's own. A render service older
// than minTokenizeVersion renders the request instead.
func (hft *HFTokenizer) Tokenize(req api.TokenizeRequest) ([]uint32, []string, error) {
	if !hft.renderVersionAtLeast(minTokenizeVersion) {
		return tokenizeByRendering(hft, req)
	}
	body := tokenizeRenderRequest{
		Model:           hft.baseModel,
		Prompt:          req.Prompt,
		ReturnTokenStrs: req.ReturnTokenStrs,
	}
	if req.Prompt == nil {
		messages := req.Messages
		if messages == nil {
			messages = []api.Message{}
		}
		body.Messages = &messages
	}
	payload, err := json.Marshal(body)
	if err != nil {
		return nil, nil, err
	}
	return hft.renderClient.tokenize(payload)
}

// renderVersionAtLeast reports whether the render service's vLLM version is
// at least minVersion. A 4xx or a body that is not a version object counts as
// an older service; a network error or a 5xx is retried on the next call. The
// lock is not held during the read, so concurrent first calls may each read
// the version.
func (hft *HFTokenizer) renderVersionAtLeast(minVersion [3]int) bool {
	hft.versionMu.Lock()
	checked, version := hft.versionChecked, hft.version
	hft.versionMu.Unlock()
	if checked {
		return versionAtLeast(version, minVersion)
	}

	version, err := hft.renderClient.version()
	if err != nil {
		var statusErr *RenderStatusError
		isStatus := errors.As(err, &statusErr) && statusErr.StatusCode < http.StatusInternalServerError
		if !isStatus && !errors.Is(err, errVersionBody) {
			hft.logger.Error(err, "failed to read the render service version, treating it as older for this request")
			return false
		}
		hft.logger.V(logging.WARN).Info("render service has no usable /version, treating it as older",
			"error", err.Error())
		version = ""
	} else {
		hft.logger.V(logging.INFO).Info("Render service version read", "version", version)
	}

	hft.versionMu.Lock()
	hft.versionChecked, hft.version = true, version
	hft.versionMu.Unlock()
	return versionAtLeast(version, minVersion)
}

// versionAtLeast reports whether a vLLM version string such as "0.34.0" or
// "0.34.0+cpu" is at least minVersion. A version it cannot parse is not.
func versionAtLeast(version string, minVersion [3]int) bool {
	m := vllmVersionRe.FindStringSubmatch(version)
	if m == nil {
		return false
	}
	for i := range minVersion {
		n, _ := strconv.Atoi(m[i+1])
		if n != minVersion[i] {
			return n > minVersion[i]
		}
	}
	return true
}

// tokenizeRenderRequest is the body sent to the render service's /tokenize.
// vLLM picks the prompt or the chat form by which field is present, so
// messages, even an empty list, are sent only without a prompt.
type tokenizeRenderRequest struct {
	Model           string         `json:"model"`
	Prompt          *string        `json:"prompt,omitempty"`
	Messages        *[]api.Message `json:"messages,omitempty"`
	ReturnTokenStrs bool           `json:"return_token_strs,omitempty"`
}

func (hft *HFTokenizer) renderRequest(req api.RenderRequest, plainText string) ([]uint32, []string, *api.RenderMMFeatures, error) {
	if req.Endpoint() == "" {
		return nil, nil, nil, errors.New("renderRequest: render endpoint is empty")
	}

	payload, err := json.Marshal(req)
	if err != nil {
		return nil, nil, nil, err
	}

	tokenIDs, features, err := hft.renderClient.render(req.Endpoint(), payload, req.IsMultiModal())
	if err != nil {
		return nil, nil, nil, fmt.Errorf("RenderRequest: %w", err)
	}

	strTokens := hft.splitIntoTokens(plainText, len(tokenIDs))
	return tokenIDs, strTokens, features, nil
}
