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

package tokenizer

import (
	"container/list"
	"context"
	"encoding/base64"
	"fmt"
	"hash/fnv"
	"regexp"
	"strings"
	"sync"

	"github.com/go-logr/logr"
	"github.com/llm-d/llm-d-inference-sim/pkg/api"
	"github.com/llm-d/llm-d-inference-sim/pkg/common"
	"github.com/llm-d/llm-d-inference-sim/pkg/common/logging"
)

const (
	mmModalityImage = "image"
	mmModalityAudio = "audio"
	mmModalityVideo = "video"
)

type Tokenizer interface {
	// RenderText renders plain text and returns token IDs and string tokens
	RenderText(text string) ([]uint32, []string, error)
	// RenderOutputText renders text the model generates. Unlike a prompt, it gets
	// no special tokens such as BOS.
	RenderOutputText(text string) ([]uint32, []string, error)
	// RenderMessages renders chat messages and returns token IDs, string tokens, and multimodal features.
	// tools holds the request's tools and tool_choice as the client sent them.
	// mmPayload is the client's mm_payload (api.MMPayloadTensors or api.MMPayloadNone),
	// or empty for the render service's default.
	RenderMessages(messages []api.Message, tools api.RenderTools, mmPayload string) ([]uint32, []string, *api.RenderMMFeatures, error)
	// RenderAnthropicMessages renders an Anthropic Messages request and returns
	// what RenderMessages returns. mmPayload is as for RenderMessages.
	RenderAnthropicMessages(req AnthropicRequest, mmPayload string) ([]uint32, []string, *api.RenderMMFeatures, error)
	// Detokenize converts token IDs back to text
	Detokenize(tokenIDs []uint32) (string, error)
	// Tokenize returns the token IDs and string tokens of a prompt or of messages, the way /tokenize does
	Tokenize(req api.TokenizeRequest) ([]uint32, []string, error)
}

// AnthropicRequest is an Anthropic Messages request to render.
type AnthropicRequest struct {
	// Body is the request as the client sent it.
	Body []byte
	// Messages and Tools are the request converted to chat completions, for
	// renderers that do not take the Anthropic form.
	Messages []api.Message
	Tools    api.RenderTools
	// CountTokens marks a /v1/messages/count_tokens request.
	CountTokens bool
}

type baseTokenizer struct {
	re *regexp.Regexp
}

// reverseMapCapacity bounds the detokenization reverse map. At roughly a
// hundred bytes per entry the map stays within tens of MB when full.
const reverseMapCapacity = 1 << 18

type reverseMapEntry struct {
	id  uint32
	str string
}

type SimpleTokenizer struct {
	baseTokenizer

	// idToEntry and evictionOrder reverse the one-way token-id hashes for
	// Detokenize. Only ids this instance has produced are present, at most
	// capacity of them; when full, the least recently encoded ids are
	// evicted. Lookups do not refresh recency, so Detokenize only takes the
	// read lock.
	mu            sync.RWMutex
	idToEntry     map[uint32]*list.Element
	evictionOrder *list.List
	capacity      int
}

// New builds a Tokenizer based on the simulator configuration.
//
// Selection rules:
//   - A non-empty --render-url yields HFTokenizer backed by the render service.
//   - Otherwise SimpleTokenizer is used. If the model name looks like a
//     HuggingFace repo id (contains "/"), the fallback is logged at WARN so
//     restricted-network deployments do not silently serve pseudo-token ids.
func New(ctx context.Context, config *common.Configuration, logger logr.Logger) (Tokenizer, error) {
	var err error
	var tokenizer Tokenizer

	switch {
	case config.RenderURL != "":
		tokenizer, err = NewHFTokenizer(ctx, logger, config.RenderURL, config.Model, config.RenderTimeout, config.MMRenderTimeout)
	default:
		if strings.Contains(config.Model, "/") {
			logger.V(logging.WARN).Info(
				"Model name looks like a HuggingFace repo id but --render-url is not set; falling back to the simulated tokenizer. "+
					"Token ids will be pseudo-hashes and will not match a real vLLM tokenizer, breaking KV-cache block hashing and prefix-cache routing.",
				"model", config.Model)
		} else {
			logger.V(logging.INFO).Info("--render-url not set, using simulated tokenizer", "model", config.Model)
		}
		tokenizer = NewSimpleTokenizer()
	}

	return tokenizer, err
}

func newBaseTokenizer() baseTokenizer {
	// Every rune must match to avoid silently dropping input text.
	re := regexp.MustCompile(`(?:[^\p{L}\p{M}\p{N}]|[\p{L}\p{M}\p{N}_]+)[\s\p{Z}\v\x{0085}]*`)
	return baseTokenizer{re: re}
}

func (bt *baseTokenizer) splitIntoTokens(input string, count int) []string {
	// separate the given string into sub-strings simulating tokens
	tokens := bt.re.FindAllString(input, -1)

	// if tokens length is ok - return the textual tokens
	if count == -1 || count == len(tokens) {
		return tokens
	}
	if count <= 0 {
		return []string{}
	}
	// there are not enough tokens to return, pad with empty strings
	if count > len(tokens) {
		return append(tokens, make([]string, count-len(tokens))...)
	}

	// there are too many tokens, merge tail into the last kept token, and return the required number of tokens
	tokens[count-1] = strings.Join(tokens[count-1:], "")
	return tokens[:count]
}

// Simple Tokenizer
func NewSimpleTokenizer() *SimpleTokenizer {
	return newSimpleTokenizerWithCapacity(reverseMapCapacity)
}

func newSimpleTokenizerWithCapacity(capacity int) *SimpleTokenizer {
	return &SimpleTokenizer{
		baseTokenizer: newBaseTokenizer(),
		idToEntry:     map[uint32]*list.Element{},
		evictionOrder: list.New(),
		capacity:      capacity,
	}
}

func (st *baseTokenizer) tokenize(input string) ([]uint32, []string) {
	strTokens := st.splitIntoTokens(input, -1)

	return stringsToUint32sHash(strTokens), strTokens
}

// tokenize records the id-to-string mapping produced by the base tokenizer so
// Detokenize can reverse the one-way hashes.
func (st *SimpleTokenizer) tokenize(input string) ([]uint32, []string) {
	tokens, strTokens := st.baseTokenizer.tokenize(input)
	st.record(tokens, strTokens)
	return tokens, strTokens
}

func (st *SimpleTokenizer) record(tokens []uint32, strTokens []string) {
	st.mu.Lock()
	for i, id := range tokens {
		if elem, ok := st.idToEntry[id]; ok {
			entry := elem.Value.(*reverseMapEntry)
			if entry.str != strTokens[i] {
				entry.str = strings.Clone(strTokens[i])
			}
			st.evictionOrder.MoveToFront(elem)
			continue
		}
		// Cached substrings must not retain the entire source prompt.
		st.idToEntry[id] = st.evictionOrder.PushFront(&reverseMapEntry{id: id, str: strings.Clone(strTokens[i])})
		if st.evictionOrder.Len() > st.capacity {
			oldest := st.evictionOrder.Back()
			st.evictionOrder.Remove(oldest)
			delete(st.idToEntry, oldest.Value.(*reverseMapEntry).id)
		}
	}
	st.mu.Unlock()
}

func (st *SimpleTokenizer) RenderText(text string) ([]uint32, []string, error) {
	tokens, textTokens := st.tokenize(text)
	return tokens, textTokens, nil
}

func (st *SimpleTokenizer) RenderOutputText(text string) ([]uint32, []string, error) {
	return st.RenderText(text)
}

// Tokenize renders the request's prompt, or its messages when it has no prompt.
func (st *SimpleTokenizer) Tokenize(req api.TokenizeRequest) ([]uint32, []string, error) {
	return tokenizeByRendering(st, req)
}

// tokenizeByRendering renders the request's prompt, or its messages when it has no prompt.
func tokenizeByRendering(t Tokenizer, req api.TokenizeRequest) ([]uint32, []string, error) {
	if req.Prompt != nil {
		return t.RenderText(*req.Prompt)
	}
	tokens, strTokens, _, err := t.RenderMessages(req.Messages, api.RenderTools{}, "")
	return tokens, strTokens, err
}

// Detokenize maps token ids back to the strings recorded during tokenization.
// String tokens keep their trailing whitespace, so joining reconstructs the
// original text. Ids this instance has not produced are rendered as "<unk_ID>".
func (st *SimpleTokenizer) Detokenize(tokenIDs []uint32) (string, error) {
	var builder strings.Builder
	st.mu.RLock()
	defer st.mu.RUnlock()
	for _, id := range tokenIDs {
		if elem, ok := st.idToEntry[id]; ok {
			builder.WriteString(elem.Value.(*reverseMapEntry).str)
		} else {
			fmt.Fprintf(&builder, "<unk_%d>", id)
		}
	}
	return builder.String(), nil
}

// RenderMessages tokenizes the messages and synthesizes stub mm_features when
// any message contains media blocks, so downstream MM-aware code paths can be
// exercised without a real renderer. Each media item renders as a run of its
// modality's pad token, which mm_placeholders points at.
func (st *SimpleTokenizer) RenderMessages(messages []api.Message, _ api.RenderTools, mmPayload string) ([]uint32, []string, *api.RenderMMFeatures, error) {
	var tokens []uint32
	var textTokens []string
	var pending strings.Builder
	flush := func() {
		ids, strs := st.tokenize(pending.String())
		tokens = append(tokens, ids...)
		textTokens = append(textTokens, strs...)
		pending.Reset()
	}

	var features *api.RenderMMFeatures
	modalIndexes := map[string]int{}
	onMedia := func(block api.ChatComplContentBlock) {
		flush()
		modality := blockModalities[block.Type]
		layout := mmLayouts[modality]
		if features == nil {
			features = &api.RenderMMFeatures{
				MMHashes:       map[string][]string{},
				MMPlaceholders: map[string][]api.RenderPlaceholder{},
				KwargsData:     map[string][]string{},
			}
		}
		hash := simMMHash(modality, modalIndexes[modality], block.MediaIdentifier())
		modalIndexes[modality]++
		features.MMHashes[modality] = append(features.MMHashes[modality], hash)
		features.KwargsData[modality] = append(features.KwargsData[modality], base64.StdEncoding.EncodeToString([]byte(hash)))
		features.MMPlaceholders[modality] = append(features.MMPlaceholders[modality],
			api.RenderPlaceholder{Offset: len(tokens), Length: layout.spanLength()})

		run := layout.padRun()
		runStrs := make([]string, len(run))
		for i := range runStrs {
			runStrs[i] = layout.padToken
		}
		st.record(run[:1], runStrs[:1])
		tokens = append(tokens, run...)
		textTokens = append(textTokens, runStrs...)
	}

	for _, msg := range messages {
		pending.WriteString(api.StartMessageSeparator)
		msg.WalkPlainText(true, func(text string) { pending.WriteString(text) }, onMedia)
		pending.WriteString(api.EndMessageSeparator)
	}
	flush()

	if features != nil && mmPayload == api.MMPayloadNone {
		features.KwargsData = nil
	}
	return tokens, textTokens, features, nil
}

// RenderAnthropicMessages renders the request's chat completions conversion.
func (st *SimpleTokenizer) RenderAnthropicMessages(req AnthropicRequest, mmPayload string) ([]uint32, []string, *api.RenderMMFeatures, error) {
	return st.RenderMessages(req.Messages, req.Tools, mmPayload)
}

func fnv32(s string) uint32 {
	h := fnv.New32a()
	h.Write([]byte(s))
	return h.Sum32()
}

func stringsToUint32sHash(strings []string) []uint32 {
	hashes := make([]uint32, len(strings))
	for i, s := range strings {
		hashes[i] = fnv32(s)
	}
	return hashes
}

func FlattenMessages(messages []api.Message) string {
	var builder strings.Builder
	for _, msg := range messages {
		builder.WriteString(msg.PlainText(true))
	}
	return builder.String()
}
