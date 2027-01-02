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
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"strings"

	"github.com/valyala/fasthttp"

	"github.com/llm-d/llm-d-inference-sim/pkg/api"
)

// forwardedPromptParam names kv_transfer_params.prompt_token_ids in errors, as vLLM does.
const forwardedPromptParam = "kv_transfer_params.prompt_token_ids"

// forwardedPrompt holds what a request body says about forwarded prompt ids.
// vLLM reads these keys from the body as sent, so they are matched exactly,
// unlike the case-insensitive matching of encoding/json.
type forwardedPrompt struct {
	// ids is kv_transfer_params.prompt_token_ids as received, nil when absent or null.
	ids json.RawMessage
	// ignored reports that vLLM would render the request even though ids are set.
	ignored bool
}

// readForwardedPrompt reads the forwarded prompt ids of a chat completion body
// that already parsed as a chat completion request.
func readForwardedPrompt(data []byte) forwardedPrompt {
	var body map[string]json.RawMessage
	if json.Unmarshal(data, &body) != nil {
		return forwardedPrompt{}
	}
	ids := forwardedPromptIDs(body)
	if ids == nil {
		return forwardedPrompt{}
	}
	// vLLM renders the messages when the request sets echo or
	// return_prompt_text, which the simulator implements neither of, or when a
	// message carries media, which the ids would drop.
	return forwardedPrompt{
		ids:     ids,
		ignored: isTrue(body["echo"]) || isTrue(body["return_prompt_text"]) || hasNonTextContent(body["messages"]),
	}
}

// forwardedPromptIDs returns a request body's kv_transfer_params.prompt_token_ids
// as received, nil when absent or null.
func forwardedPromptIDs(body map[string]json.RawMessage) json.RawMessage {
	var kv map[string]json.RawMessage
	if json.Unmarshal(body["kv_transfer_params"], &kv) != nil {
		return nil
	}
	return present(kv["prompt_token_ids"])
}

// isTrue reports whether a boolean request field is true, read the way vLLM
// reads it.
func isTrue(field json.RawMessage) bool {
	value, ok := api.PydanticBool(field)
	return ok && value != nil && *value
}

// textContentTypes are the content part types vLLM treats as carrying no
// multimodal data (_TEXT_CONTENT_PART_TYPES in vLLM's chat_message.py).
var textContentTypes = map[string]bool{
	"text": true, "input_text": true, "output_text": true, "refusal": true, "thinking": true, "tool_reference": true,
}

// mediaContentKeys mark a content part as multimodal whatever its type, even
// with a null value (_MEDIA_CONTENT_PART_KEYS in vLLM's chat_message.py).
var mediaContentKeys = []string{
	"audio_embeds", "audio_url", "image_embeds", "image_pil", "image_url", "input_audio", "input_image",
	"prompt_embeds", "video_embeds", "video_url",
}

// hasNonTextContent ports vLLM's has_non_text_content to the messages of a
// chat completion body as received: a message carries media when its content
// is a list with a part that has a media key, or a type that is not one of the
// text types. A part without a type is text.
func hasNonTextContent(messages json.RawMessage) bool {
	var list []map[string]json.RawMessage
	if json.Unmarshal(messages, &list) != nil {
		return false
	}
	for _, msg := range list {
		var parts []json.RawMessage
		// Absent, string or null content has no parts.
		if json.Unmarshal(msg["content"], &parts) != nil {
			continue
		}
		for _, rawPart := range parts {
			var part map[string]json.RawMessage
			if json.Unmarshal(rawPart, &part) != nil || part == nil {
				continue
			}
			for _, key := range mediaContentKeys {
				if _, ok := part[key]; ok {
					return true
				}
			}
			partType, ok := part["type"]
			if !ok {
				continue
			}
			// A non-string type is not a text type; null reads as "", which is not one either.
			var name string
			if json.Unmarshal(partType, &name) != nil || !textContentTypes[name] {
				return true
			}
		}
	}
	return false
}

// parseForwardedPromptTokenIDs reads kv_transfer_params.prompt_token_ids as
// vLLM does before it uses them as the prompt: anything other than a non-empty
// list of non-negative integers is a 400. vLLM also rejects ids outside the
// model's vocabulary. The simulator does not know the vocabulary, so it
// rejects only ids too large for a token id.
func parseForwardedPromptTokenIDs(raw json.RawMessage) ([]uint32, *api.Error) {
	var value any
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.UseNumber()
	// raw comes from a body that parsed, so it is valid JSON.
	_ = decoder.Decode(&value)
	list, ok := value.([]any)
	if !ok || len(list) == 0 {
		return nil, forwardedPromptFormatError()
	}
	ids := make([]uint32, len(list))
	// vLLM checks the format of every id before it names the largest one
	// outside the vocabulary.
	var tooLarge *big.Int
	for i, item := range list {
		number, ok := item.(json.Number)
		// vLLM accepts only JSON integers: 1.0 and 1e3 parse as floats there.
		if !ok || strings.ContainsAny(number.String(), ".eE") {
			return nil, forwardedPromptFormatError()
		}
		id, _ := new(big.Int).SetString(number.String(), 10)
		if id.Sign() < 0 {
			return nil, forwardedPromptFormatError()
		}
		if !id.IsUint64() || id.Uint64() > math.MaxUint32 {
			if tooLarge == nil || id.Cmp(tooLarge) > 0 {
				tooLarge = id
			}
			continue
		}
		ids[i] = uint32(id.Uint64())
	}
	if tooLarge != nil {
		param := forwardedPromptParam
		err := api.NewError("Token id "+tooLarge.String()+" is out of vocabulary (parameter="+forwardedPromptParam+")",
			fasthttp.StatusBadRequest, &param)
		return nil, &err
	}
	return ids, nil
}

// forwardedPromptLengthError checks a forwarded prompt against max-model-len.
// vLLM skips its usual prompt-length check for forwarded ids, so the error
// comes from its later max_tokens computation instead: one for a prompt that is
// too long, and another for one that leaves no room for output.
func forwardedPromptLengthError(promptTokens int, maxModelLen int) *api.Error {
	switch {
	case promptTokens > maxModelLen:
		err := api.NewError(fmt.Sprintf("Input length (%d) exceeds model's maximum context length (%d).",
			promptTokens, maxModelLen), fasthttp.StatusBadRequest, nil)
		return &err
	case promptTokens == maxModelLen:
		param := "max_tokens"
		err := api.NewError("max_tokens must be at least 1, got 0. (parameter=max_tokens, value=0)",
			fasthttp.StatusBadRequest, &param)
		return &err
	}
	return nil
}

func forwardedPromptFormatError() *api.Error {
	param := forwardedPromptParam
	err := api.NewError("`kv_transfer_params['prompt_token_ids']` must be a non-empty list of non-negative integers."+
		" (parameter="+forwardedPromptParam+")", fasthttp.StatusBadRequest, &param)
	return &err
}
