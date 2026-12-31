# Overview 
The simulator supports a subset of fields from the standard OpenAI API in both requests and responses. Any fields not listed below may be ignored or not fully supported.


## Request & Response Structure
The following outline details the specific fields accepted in requests and returned in responses:

Structure of requests/responses

- `/v1/chat/completions`
    - **request**
        - stream
        - model (optional; defaults to the served model name)
        - modalities (array of strings: `"text"`, `"audio"`)
        - messages
            - role
            - content (string, or array of content blocks)
              - type (`text`, `image_url`, `audio_url`, `input_audio`, or `video_url`)
              - text
              - image_url
                - url
              - audio_url
                - url
              - input_audio
                - data (base64-encoded audio data)
                - format (e.g. `wav`, `mp3`)
              - video_url
                - url
            - tool_calls
              - function
                - name
                - arguments
	            - id
              - type
              - index
        - max_tokens
        - max_completion_tokens
        - min_tokens
        - tools 
          - type
          - function
            - name
            - parameters
            - description
        - tool_choice (`none`, `auto`, `required`, or `{"type":"function","function":{"name":"..."}}` naming one of `tools`; other strings and other shapes, such as the Responses API `{"type":"function","name":"..."}`, `custom` and `allowed_tools`, are rejected with `400 Bad Request`)
        - parallel_tool_calls (`false` limits the response to one tool call. Omitted or null uses `true`. Accepts the same values as on `/v1/responses`.)
        - logprobs
        - top_logprobs
        - stream_options
          - include_usage
        - ignore_eos
        - cache_hit_threshold
        - return_token_ids
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - prompt_token_ids (vllm only, with `--enable-prompt-token-ids`; used as the prompt instead of the rendered `messages`; see [configuration](configuration.md#forwarded-prompt-token-ids). Ignored, without being checked, when `echo` or `return_prompt_text` is true or a message carries media. Otherwise anything other than a non-empty list of non-negative integers, or an id above 4294967295, is rejected with `400 Bad Request`; vLLM also rejects ids outside the model's vocabulary, which the simulator does not check. A forwarded prompt longer than `max-model-len` gets vLLM's `Input length (N) exceeds model's maximum context length (M).`, and one exactly as long gets vLLM's `max_tokens must be at least 1, got 0.`)
          - remote_blocks_expiry_unix_ms
    - **response**
        - id
        - created
        - model        
        - choices
          - index
          - finish_reason
          - matched_stop (sglang only, always null)
          - message
            - role
            - content
            - reasoning (vllm only, present when the configured or overridden
              percentage allocates at least one of the choice's output tokens
              to reasoning after rounding down)
            - reasoning_content (sglang only, same conditions; sglang never emits `reasoning`)
            - audio (present when `modalities` contains `"audio"`; synthetic and fixed-size,
              does not count against `max_completion_tokens`, which governs text content only)
              - id
              - data (base64-encoded WAV)
              - expires_at
              - transcript
            - tool_calls
              - function
                - name
                - arguments
	            - id
              - type
              - index (sglang only; vLLM sends it only in streamed deltas)
          - logprobs
            - content
              - token
              - logprob
              - bytes
              - top_logprobs
          - token_ids (vllm only, present when `return_token_ids` is set; in a stream, each chunk carries
            its own tokens; for a tool call, the tokens of its arguments, while usage also counts three
            tokens per call for its name, id and type)
        - prompt_token_ids (vllm only, present when `return_token_ids` is set; in a stream, only in each
          choice's first chunk)
        - usage
          - prompt_tokens
          - completion_tokens
          - completion_tokens_details (always present for SGLang; present for vLLM only with `--enable-reasoning-parser`)
            - reasoning_tokens (sum of tokens emitted as reasoning across choices, zero when none)
          - total_tokens
          - prompt_tokens_details
            - cached_tokens
        - object
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
        - ec_transfer_params (map keyed by mm hash)
            - peer_host
            - peer_port
            - size_bytes
            - nixl_agent_metadata_b64
            - metadata (placeholder metadata of the item, e.g. `image_grid_thw`; see [Render endpoints](#render-endpoints))
- `/v1/completions`
    - **request**
        - stream
        - model (optional; defaults to the served model name)
        - prompt
        - max_tokens
        - min_tokens
        - stream_options
          - include_usage
        - ignore_eos
        - logprobs
        - echo (string prompts only)
        - cache_hit_threshold
        - return_token_ids
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
    - **response**
        - id
        - created
        - model
        - choices
          - index
          - finish_reason
          - matched_stop (sglang only, always null)
          - text
          - logprobs
            - tokens
            - token_logprobs
            - top_logprobs
            - text_offset
          - prompt_token_ids (present when `return_token_ids` is set; in a stream, only in the choice's
            first chunk)
          - token_ids (present when `return_token_ids` is set; in a stream, each chunk carries its own tokens)
        - usage
        - object
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
- `/v1/audio/speech`
    - **request**
        - input (required — text to synthesize)
        - model
        - voice (speaker name; e.g. `alloy`, `vivian`)
        - response_format (`wav` default, `mp3`, `flac`, `pcm`, `opus`)
        - speed (0.25–4.0, default 1.0)
        - stream (boolean; when true, emits SSE events)
        - stream_format (`sse` default, or `audio`; `audio` streams raw bytes regardless of `stream`)
    - **response (non-streaming, or stream_format="audio")**
        - Binary audio bytes (`Content-Type: audio/wav`)
    - **response (streaming, stream_format="sse")**
        - SSE event `speech.audio.delta`: `{type, audio}` (base64-encoded chunk)
        - SSE event `speech.audio.done`: `{type, usage: {input_tokens, output_tokens, total_tokens}}`
        - SSE `[DONE]`
- `/v1/images/generations`
    - **request**
        - prompt (required)
        - model (must be a known base model if set)
        - n (number of images, default 1)
        - size (`WIDTHxHEIGHT`, e.g. `1024x1024`)
        - response_format (`b64_json` only; `url` is not supported)
        - output_format (e.g. `png`)
    - **response**
        - created
        - data
            - b64_json (base64-encoded PNG)
        - output_format
        - size
- `/v1/models`
    - **response**
        - object
        - data
            - id
            - object
            - created
            - owned_by
            - root
            - parent
            - max_model_len (null for a LoRA adapter)
- `/v1/embeddings`
    - **request**
        - model (optional; when set, must be a served model name or a loaded LoRA adapter, otherwise the request is rejected with `404 Not Found`)
        - input (string, array of strings, array of token ids, or array of arrays of token ids). Under the vLLM engine, a request with an empty token sequence, or with an input sequence longer than the [context window](configuration.md), is rejected with `400 Bad Request`. Under the SGLang engine, a request with an input sequence longer than the configured context length less 6 tokens is rejected with `400 Bad Request`. An input's length is its token count under the simulator's tokenization: the built-in tokenizer adds no special tokens to text, where SGLang's does, so a text input near the limit may be accepted where SGLang would reject it. Inputs given as token ids are unaffected
        - truncate_prompt_tokens (vLLM only; each input sequence keeps at most this many of its leading tokens, or as many as the context window holds when `-1`, and `usage` and the vector come from the tokens kept. `truncation_side` is not supported. `0`, a value below `-1`, a value above the context window and a value that is not a JSON integer are rejected with `400 Bad Request`. With `--render-url`, text is tokenized as [`/tokenize`](tokenization.md) requests are, so a render service on vLLM `v0.24.0` or later does not apply its own context window to it; an older one rejects a text longer than that window)
        - dimensions
        - encoding_format (`float` (default) or `base64`)
        - user
    - **response**
        - object (`list`)
        - model
        - data
            - object (`embedding`)
            - index
            - embedding (array of floats when `encoding_format` is `float`, base64 string when `base64`)
        - usage
            - prompt_tokens
            - total_tokens
- `/v1/messages`
    - **request**
        - stream
        - model (required)
        - messages (required)
            - role (`user`, `assistant` or `system`)
            - content (string or array of content blocks)
              - type (`text`, `image`, `tool_use`, `tool_result`)
              - text (for `text` blocks)
              - source (for `image` blocks)
                - type (`base64` or `url`)
                - media_type
                - data
                - url
              - type, id, name, input (for `tool_use` blocks)
              - type, tool_use_id, content (for `tool_result` blocks; `content` is a string or an array of `text` and `image` blocks). As in vLLM, tool results come before the message's other blocks in the prompt, each followed by its images.
        - system (string or array of `text` blocks). As in vLLM, `text` blocks whose text starts with `x-anthropic-billing-header` are left out of the prompt; Claude Code sends a per-request hash in that block. In a `system` message inside `messages` a string with that prefix is left out too.
        - max_tokens (required)
        - tools
          - name
          - description
          - input_schema
        - tool_choice
          - type (`auto`, `any`, `tool`, `none`)
          - name (when type is `tool`)
          - disable_parallel_tool_use (`true` limits the response to one tool call)
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
    - **response**
        - id
        - type
        - role
        - content (array of content blocks)
          - type (`text` or `tool_use`)
          - text (for `text` blocks)
          - id, name, input (for `tool_use` blocks)
        - model
        - stop_reason (`end_turn`, `max_tokens`, `tool_use`)
        - stop_sequence
        - usage
          - input_tokens
          - cache_creation_input_tokens
          - cache_read_input_tokens
          - output_tokens
        - kv_transfer_params (non-streaming response only)
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
        - ec_transfer_params (map keyed by mm hash; non-streaming response only)
            - peer_host
            - peer_port
            - size_bytes
            - nixl_agent_metadata_b64
            - metadata (placeholder metadata of the item, e.g. `image_grid_thw`; see [Render endpoints](#render-endpoints))
- `/v1/messages/render`
    - **request**: same shape as `/v1/messages`, including the required positive `max_tokens`. `model` may name a loaded LoRA adapter, as in vLLM; the other render endpoints accept base models only. Only `model`, `system`, `messages`, `tools`, and `tool_choice` are inspected. Errors are framed like the other render endpoints, not in the Messages API envelope. The route is not registered when `--enable-legacy-render` is set, so requests get `404 Not Found`, matching vLLM versions that predate the endpoint.
    - **response**: single JSON object, same shape as the `/v1/chat/completions/render` response
        - token_ids
        - features (present only when `messages` contain an `image` content block)
- `/v1/messages/count_tokens`
    - **request**: same shape as `/v1/messages`; `max_tokens` is not required. `model` may name a loaded LoRA adapter. Only `model`, `system`, `messages`, `tools`, and `tool_choice` are inspected.
    - **response**
        - input_tokens (number of tokens in the rendered prompt)
        - context_management (vLLM only; see [Engine backends](engine-backends.md#what-an-engine-owns))
          - original_input_tokens (equal to input_tokens)
- `/v1/completions/render`
    - **request** — same shape as `/v1/completions`; only `model` and `prompt` are inspected
        - model
        - prompt (string, array of strings, array of token ids, or array of arrays of token ids — see [`/v1/completions` prompt forms](#v1completions-prompt-forms))
    - **response** — JSON array, one entry per prompt
        - token_ids (array of token ids; for token-id prompts the input ids are returned verbatim)
        - features (omitted; multimodal features are only produced by the chat and responses render endpoints)
- `/v1/chat/completions/render`
    - **request** — same shape as `/v1/chat/completions`. `tool_choice` (against `tools`), `n`, `max_tokens`/`max_completion_tokens` and `min_tokens` are checked as on `/v1/chat/completions`, before the request is rendered or sent to the render service, so an invalid value gets the same `400 Bad Request` with either tokenizer. After rendering, the prompt length is checked against `--max-model-len` and `min_tokens` against the tokens left for the response, as on `/v1/chat/completions`. Of the other fields, only `model` and `messages` are inspected
        - model
        - messages (same structure as `/v1/chat/completions`, including `image_url`, `audio_url`, `input_audio`, and `video_url` content blocks)
        - kv_transfer_params (not read; with `--enable-prompt-token-ids`, vLLM's render route uses `prompt_token_ids` as `/v1/chat/completions` does)
    - **response** — single JSON object
        - token_ids
        - features (present only when at least one message contains an `image_url`, `audio_url`, `input_audio`, or `video_url` block)
            - mm_hashes (map keyed by modality — `image`, `audio`, or `video` — to an array of opaque hash strings)
            - mm_placeholders (map keyed by modality to an array of placeholder regions)
                - offset (token index where the multimodal region begins)
                - length (number of tokens the region spans)
            - kwargs_data (map keyed by modality to an array of strings, one per multimodal item; content is tokenizer-dependent — see [Render endpoints](#render-endpoints))
            - mm_metadata (map keyed by modality to an array of strings, one per multimodal item; passed through from the upstream renderer, `null` from the simulated tokenizer)
- `/v1/responses/render`
    - **request** — same shape as `/v1/responses`. `tool_choice` is checked against `tools` as on `/v1/responses`, before the request is rendered or sent to the render service. Of the other fields, only `model`, `instructions`, and `input` are inspected. The endpoint is stateless: `previous_response_id` is rejected with `400 Bad Request` (a caller is expected to rehydrate the chain into `input`). The route is not registered when `--enable-legacy-render` is set, so requests get `404 Not Found`, matching vLLM versions that predate the endpoint.
        - model
        - instructions
        - input (same structure as `/v1/responses`; a bare string is treated as a single user message)
    - **response** — single JSON object
        - token_ids
        - features (present only when `input` contains an `input_image` or `input_audio` content block)
            - mm_hashes (map keyed by modality — `image` or `audio` — to an array of opaque hash strings)
            - mm_placeholders (map keyed by modality to an array of placeholder regions)
                - offset (token index where the multimodal region begins)
                - length (number of tokens the region spans)
            - kwargs_data (map keyed by modality to an array of strings, one per multimodal item; content is tokenizer-dependent — see [Render endpoints](#render-endpoints))
            - mm_metadata (map keyed by modality to an array of strings, one per multimodal item; passed through from the upstream renderer, `null` from the simulated tokenizer)
- `/v1/completions/derender`
    - **request**
        - stream (must be absent or `false`; streaming derender is rejected with `400 Bad Request`)
        - model (optional; defaults to the served model name)
        - generate_responses (required, non-empty array, one entry per prompt)
            - request_id
            - choices
                - index
                - finish_reason
                - token_ids (required, non-empty)
            - kv_transfer_params
        - prompt_tokens (optional array of per-response prompt token counts; when present its length must equal the length of `generate_responses`)
        - completion_request (the original `/v1/completions` request; accepted and ignored)
    - **response** — a `/v1/completions` response; `id` is taken verbatim from the first entry's `request_id`, choices carry a flat running `index` across all entries, and `kv_transfer_params` is passed through when all entries agree on it (see [Derender endpoints](#derender-endpoints))
- `/v1/chat/completions/derender`
    - **request**
        - stream (must be absent or `false`; streaming derender is rejected with `400 Bad Request`)
        - model (optional; defaults to the served model name)
        - generate_response (required; same entry structure as in `/v1/completions/derender`)
        - prompt_tokens (optional prompt token count, defaults to 0)
        - chat_request (the original `/v1/chat/completions` request; accepted and ignored)
    - **response** — a `/v1/chat/completions` response; `id` is taken verbatim from `request_id` and `kv_transfer_params` is passed through (see [Derender endpoints](#derender-endpoints))
- `/v1/responses`
    - **request**
        - stream
        - model (optional; defaults to the served model name; under sglang, an empty string is an unknown model)
        - input (array of input items)
            - type (`message`, `function_call`, or `function_call_output`)
            - role (`user`, `system`, `developer`) — for `message`
            - content (string or array of content blocks) — for `message`
              - type (`input_text`, `input_image`, or `input_audio`)
              - text (for `input_text`)
              - image_url (for `input_image` — a URL string)
              - data (for `input_audio` — base64-encoded audio data)
              - format (for `input_audio` — e.g. `wav`, `mp3`)
            - id, call_id, name, arguments, status — for `function_call`
            - call_id, output — for `function_call_output`
            - an empty `input` (`[]` or `""`) is rejected with `400 Bad Request`
        - instructions
        - max_output_tokens
        - tools (function tools with `type`, `name`, and `parameters`, plus optional `description` and `strict`. `--skip-tool-validation` allows omitted `parameters`.)
        - tool_choice (`none`, `auto`, `required`, `{"type":"function","name":"..."}`, or wire shapes `allowed_tools` / `custom` — the latter two are accepted but not enforced)
        - parallel_tool_calls (echoed as a boolean. Omitted or null uses `true`. Accepts booleans, numeric `0` or `1`, and the case-insensitive boolean strings accepted by vLLM and SGLang, such as `"false"` and `"on"`. Invalid values return `400 Bad Request`.)
        - text
          - format
            - type (`text`, `json_object`, `json_schema`)
        - include (array of strings, e.g. `["message.output_text.logprobs"]`)
        - top_logprobs
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
    - **response**
        - id
        - model
        - object (`response`)
        - created_at
        - status (`completed`, `in_progress`)
        - instructions
        - parallel_tool_calls
        - tool_choice (both engine modes follow vLLM's response defaults of `none` with no tools and `auto` with tools. An explicit `allowed_tools` object is echoed in Responses format.)
        - tools (function tools in Responses format, or `[]`)
        - output (array of output items, `[]` in the initial streaming events)
            - type (`message` or `function_call`)
            - id
            - role (`assistant`) — for `message`
            - status
            - content — for `message`
              - type (`output_text`)
              - text
              - logprobs (when `include` contains `message.output_text.logprobs`)
                - token
                - logprob
                - bytes
                - top_logprobs
            - call_id, name, arguments — for `function_call` (`status` is `completed`)
        - text
          - format
            - type
        - usage
          - input_tokens
          - input_tokens_details.cached_tokens (prompt tokens served by the prefix cache)
          - input_tokens_details.cache_write_tokens (zero in the simulator)
          - output_tokens
          - output_tokens_details.reasoning_tokens (zero for simulated output)
          - total_tokens
        - kv_transfer_params (final response/event only; absent from the initial `response.created`/`response.in_progress` events)
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
        - ec_transfer_params (map keyed by mm hash; final response/event only)
            - peer_host
            - peer_port
            - size_bytes
            - nixl_agent_metadata_b64
            - metadata (placeholder metadata of the item, e.g. `image_grid_thw`; see [Render endpoints](#render-endpoints))

    Tool turns: when `tools` are present and `tool_choice` is not `none`, the simulator emits exactly one `function_call` output item (non-streaming) or the equivalent SSE event sequence (streaming; see below). On the first tool turn, omitted or `auto` `tool_choice` is forced to call a tool 100% of the time (unlike the real Responses API). If `input` already contains any `function_call_output`, tool-calling stays off for the rest of that conversation — including a later, unrelated user turn that still carries prior tool history — and the simulator returns a normal assistant `message` instead. `allowed_tools` / `custom` `tool_choice` values are accepted on the wire but are not enforced. A named function that `tools` does not contain, and `required` without `tools`, get `400 Bad Request` with vLLM's message. Parallel / multi tool calls are not supported.

- `/inference/v1/generate`
    - **request**
        - stream
        - model (optional; defaults to the served model name)
        - token_ids
        - sampling_params
            - max_tokens
            - min_tokens
            - ignore_eos
        - features
            - mm_hashes
            - mm_placeholders (in encoder-only mode, the `length` of a region is the size of its item in the encoder cache; an item without a region has the size of the [simulated tokenizer](#render-endpoints)'s run for its modality)
        - content_parts (the request's media; mutually exclusive with `features`, rejected with `400 Bad Request` when both are set)
            - type (`image_url`, `audio_url`, or `video_url`)
            - url
            - uuid (the item's mm hash; when absent, the hash the simulated tokenizer's render gives the URL)
        - ignore_eos (same as `sampling_params.ignore_eos`)
        - return_token_ids
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
    - **response**
        - id
        - created
        - model
        - object
        - request_id
        - prompt_token_ids (present when `return_token_ids` is set; `null` in non-streaming responses when unset or `false`; in a stream, only in the first chunk and omitted otherwise)
        - mm_placeholders (map from modality to placeholder regions `{offset, length}`)
        - mm_hashes (map from modality to media hash strings)
        - choices
            - index
            - finish_reason
            - token_ids
        - usage
        - kv_transfer_params
          - do_remote_decode
          - do_remote_prefill
          - remote_engine_id
          - remote_block_ids
          - remote_host
          - remote_port
          - tp_size
          - remote_blocks_expiry_unix_ms
        - ec_transfer_params (map keyed by `features.mm_hashes` or `content_parts` uuid)
            - peer_host
            - peer_port
            - size_bytes
            - nixl_agent_metadata_b64
            - metadata (placeholder metadata of the item, e.g. `image_grid_thw`; see [Render endpoints](#render-endpoints))

    With `return_token_ids: true`, the simulated tokenizer supplies `mm_placeholders` and `mm_hashes` for media `content_parts` (see [Render endpoints](#render-endpoints)). Streams include these maps only in the first chunk. When metadata is unavailable or `return_token_ids` is omitted or `false`, non-streaming responses return both fields as `null` and streams omit them from every chunk, matching vLLM.

- `/v1/systemone` with `--engine vllm`
    - **request**
        - model (optional)
        - state (required)
        - questions (1 to 64 keyed `choice`, `noul`, or `score` objects)
    - **response**
        - answers (object keyed by question ID, in request order)
        - usage
- `/v1/systemone` with `--engine sglang`
    - **request** (`Content-Type: application/json`)
        - model (required string)
        - state (required string, object, or array)
        - questions (required nonempty object keyed by question ID)
            - type (`choice`, `score`, or `noul`)
            - instructions (optional string, object, or array)
            - criteria (`choice`: object of 1–255 option names and descriptions; `score`: array of 1–10 level descriptions; `noul`: optional object with `true` and/or `false` descriptions; a noul question needs nonblank instructions or a description)
        - chat_template_kwargs (optional object)
        - images (optional array of URL strings or image URL objects; nonempty input requires a multimodal model)
    - **response**
        - model (served model name)
        - answers (object keyed by question ID, in request order)
            - type
            - `choice`: choice, confidence, probabilities
            - `score`: score, confidence, legend, probabilities
            - `noul`: noul
        - usage (input_tokens, output_tokens; output_tokens is always 0)
- `/v1/decisions` with `--engine vllm`
    - **request**
        - model (required)
        - input (required text or user messages)
        - questions (1 to 200 `predicate`, `choice`, or `score` objects)
    - **response**
        - answers (array in question order)
        - usage
- `/v1/decisions` with `--engine sglang`
    - **request** (`Content-Type: application/json`)
        - model (optional string; defaults to `"default"`)
        - input (required nonblank text, object, or array)
        - questions (required nonempty array)
            - id (required distinct string)
            - type (`choice`, `score`, or `yes_no`)
            - question (required nonblank text, object, or array)
            - `choice`: options (2 to 26 objects with `name` and optional `description`)
            - `score`: levels (2 to 10 nonblank text, object, or arrays)
            - `yes_no`: optional `yes` and `no` descriptions
        - temperature (optional number greater than 0)
        - prompt_format_version (optional; must be 1)
        - return_prompt_token_ids (optional boolean)
        - read_kwargs (optional; only `null` or `{}` accepted)
        - chat_template_kwargs (optional object)
        - images (optional array; nonempty input is rejected with HTTP 400)
    - **response**
        - object (`decisions`)
        - model (requested model name, or `"default"`)
        - prompt_format_version (1)
        - answers (object keyed by question ID, in request order)
            - type
            - `choice`: choice, probabilities, label_mass
            - `score`: score, probabilities, label_mass
            - `yes_no`: probabilities, label_mass
            - prompt_token_ids, label_token_ids (only when requested)
        - usage (prompt_tokens, total_tokens, completion_tokens, reasoning_tokens)

### `/v1/responses` examples

#### Text-only request

```bash
curl -X POST http://localhost:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "input": [
      {
        "type": "message",
        "role": "user",
        "content": [
          {"type": "input_text", "text": "What is the capital of France?"}
        ]
      }
    ]
  }'
```

#### Image input

```bash
curl -X POST http://localhost:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "input": [
      {
        "type": "message",
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Describe what you see in this image."},
          {"type": "input_image", "image_url": "https://example.com/photo.jpg"}
        ]
      }
    ]
  }'
```

#### Audio input

```bash
curl -X POST http://localhost:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "input": [
      {
        "type": "message",
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Transcribe this audio clip."},
          {"type": "input_audio", "data": "BASE64_ENCODED_AUDIO_DATA", "format": "wav"}
        ]
      }
    ]
  }'
```

#### Mixed content (text + image + audio)

```bash
curl -X POST http://localhost:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "input": [
      {
        "type": "message",
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Analyze the following media."},
          {"type": "input_image", "image_url": "https://example.com/diagram.png"},
          {"type": "input_audio", "data": "BASE64_ENCODED_AUDIO_DATA", "format": "mp3"}
        ]
      }
    ]
  }'
```

#### Streaming responses

```bash
curl -N -X POST http://localhost:8000/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "stream": true,
    "input": [
      {
        "type": "message",
        "role": "user",
        "content": [
          {"type": "input_text", "text": "Tell me a story."},
          {"type": "input_image", "image_url": "https://example.com/scene.jpg"}
        ]
      }
    ]
  }'
```

The streaming response uses Server-Sent Events (SSE) and emits the following event types in order: `response.created`, `response.in_progress`, `response.output_item.added`, `response.content_part.added`, one or more `response.output_text.delta`, `response.output_text.done`, `response.content_part.done`, `response.output_item.done`, `response.completed`.

Text delta events carry token log probabilities when requested and an empty `logprobs` array by default. The text done event carries `logprobs: []`.

When the turn is a tool call (`tools` present and `tool_choice` is not `none`, and `input` has no `function_call_output`), the stream instead emits: `response.created`, `response.in_progress`, `response.output_item.added` (item type `function_call`), one or more `response.function_call_arguments.delta`, `response.function_call_arguments.done`, `response.output_item.done`, `response.completed` (with a single `function_call` in `output`).

A response that stops at the `max_output_tokens` limit has status `incomplete` and `incomplete_details.reason` `max_output_tokens`, and its stream ends with `response.incomplete` instead of `response.completed`. The output item the limit cut also has status `incomplete`.

## Unmatched routes

When the router finds no route for a request and does not redirect it, an unknown path returns `404` with `{"detail":"Not Found"}`, and a known path called with a method it does not serve returns `405` with `{"detail":"Method Not Allowed"}`. Both are `application/json`, the FastAPI default body that vLLM 0.34.0 returns. SGLang mode returns the same bodies; they have not been checked against SGLang.

Differences from vLLM that remain:

- The `405` `Allow` header ends with `OPTIONS`. vLLM lists only the route's methods.
- `OPTIONS` on a registered path returns `200` with that `Allow` header and an empty body. vLLM returns `405`, and with the default `--allowed-origins` it answers a CORS preflight (`Origin` plus `Access-Control-Request-Method`) with `400` "Disallowed CORS origin". The simulator has no CORS handling.
- A path that differs from a route registered for the request's method only by a trailing slash or by letter case is redirected before the handlers above run: `301` for `GET`, `307` for other methods. vLLM redirects a trailing-slash mismatch with `307` and matches paths case-sensitively, so a case mismatch is a `404` there.
- A path that differs only by a trailing slash from a route registered for other methods, such as `GET /v1/chat/completions/`, is not redirected and returns `404`. vLLM redirects any trailing-slash mismatch with `307`, even when the route does not serve the request's method.
- The literal path `/*`, with any method other than `OPTIONS`, returns `405` with the JSON body above, because the router reads `*` as the server-wide `OPTIONS` target. vLLM returns `404`.

## `finish_reason` values

The `finish_reason` field in choices may be one of:

- `stop` — generation finished normally (EOS reached or generation budget exhausted).
- `length` — generation stopped because the `max_tokens` / `max_completion_tokens` limit was reached.
- `tool_calls` — generation produced tool calls (chat completions only).
- `remote_decode` — used when `kv_transfer_params.do_remote_decode` is set; signals that decode is to be performed on a remote pod.
- `abort` — a [mid-stream failure](configuration.md#failure-injection) of type `abort` ended the streamed choice.
- `cache_threshold` — the request's effective KV-cache hit rate fell below `cache_hit_threshold` (or the global `global-cache-hit-threshold`), or the `X-Cache-Threshold-Finish-Reason: true` header was set. See [KV Cache Guide](kv-cache.md).

### `/v1/completions` prompt forms

The `prompt` field accepts four wire forms, matching the OpenAI spec:

| Form | JSON example | Result |
|---|---|---|
| string | `"hello"` | one prompt, one choice in the response |
| array of strings | `["a", "b"]` | one sub-request per element; one choice per element, indexed in input order |
| array of token ids | `[1, 2, 3]` | one prompt already tokenized; the simulator skips tokenization and uses the ids directly |
| array of arrays of token ids | `[[1,2], [3,4]]` | one sub-request per inner array, each already tokenized |

Notes:

- An empty top-level array (`[]`), an empty string element (`""`), or an empty token-id element (`[]` inside the outer array) are rejected with `400 Bad Request`.
- For pre-tokenized prompts, `prompt_tokens` in the usage equals the number of input ids — the tokenizer is never invoked on the prompt.
- For array prompts, `usage.prompt_tokens_details.cached_tokens` is summed across all sub-requests (counted once per prompt when `n > 1`). Note that this differs from vLLM, which reports a single prompt's `cached_tokens` for an array request (the first prompt in streaming mode, the last otherwise), while SGLang sums across prompts like the simulator.
- With `echo: true`, a string prompt is prepended to the text of each choice, and the usage is unchanged. A token-id prompt is not echoed, and `logprobs` do not cover the echoed prompt. `text_offset` is relative to the generated text, not to the returned text that starts with the prompt.
- With `echo: true` and `max_tokens: 0`, vLLM returns only the prompt for each choice and reports zero completion tokens. The SGLang simulator rejects this combination with `400 Bad Request`.
- In `--mode echo`, a token-id prompt is replayed back to the client as the comma-separated decimal of the ids (e.g. `[1,2,3]` → `"1,2,3"`); a string prompt is replayed verbatim.

For full details on the expected API behavior and specification, please refer to the [vLLM OpenAI Compatibility Documentation](https://docs.vllm.ai/en/stable/getting_started/quickstart.html#openai-completions-api-with-vllm).

### Render endpoints

`/v1/completions/render`, `/v1/chat/completions/render`, `/v1/responses/render`, and `/v1/messages/render` mirror vLLM's `/render` behavior; they return the tokenized form of a request without running generation. They are useful for debugging tokenization, pre-computing prompt token counts, and exercising multimodal feature handling. The render and derender endpoints are served by the vLLM engine only; the SGLang engine does not have them. `/v1/messages/count_tokens` is served by both.

On the chat, completions and responses render endpoints, a missing or empty `model` means the served model. `/v1/messages/render` and `/v1/messages/count_tokens` require a model, as `/v1/messages` does.

`/v1/messages/render` and `/v1/messages/count_tokens` convert the request to chat-completions messages, the same conversion the `/v1/messages` generation path uses, and render those messages, as vLLM does. `tools` are forwarded to the render service in chat-completions form (`input_schema` becomes `parameters`, with its key order preserved and `"type":"object"` added when the schema has no `type`), and `tool_choice` is mapped as vLLM maps it: `auto` to `"auto"`, `any` to `"required"`, `none` to `"none"`, and `tool` to a named function. With `--enable-legacy-render` the `/v1/messages/render` route is not registered at all, matching vLLM versions that predate the endpoint.

`/v1/responses/render` is stateless: `previous_response_id` is rejected with `400 Bad Request`. The simulator renders a Responses request by converting its `input` items to chat-completions messages — the same conversion the `/v1/responses` generation path uses — and rendering those messages. For a real model this means the upstream render service is asked to render a `/v1/chat/completions` request, so the returned token IDs are those of the chat-rendered prompt and do not necessarily match what a real vLLM `/v1/responses/render` produces for the same body. With `--enable-legacy-render` the route is not registered at all, matching vLLM versions that predate the endpoint.

All render endpoints accept `mm_payload` (`tensors`, the default, or `none`; any other value is rejected with `400 Bad Request`) and its deprecated alias `return_mm_kwargs`, where `false` means `mm_payload: "none"` and is ignored when `mm_payload` is set. With the simulated tokenizer, `none` keeps `mm_hashes` and `mm_placeholders` in `features` and returns `kwargs_data` and `mm_metadata` as `null`. With the HuggingFace tokenizer, the resolved value is sent to the upstream render service as `mm_payload`, and its `features` are returned unchanged.

Pre-tokenized prompts on `/v1/completions/render` (a token-id array, or an array of token-id arrays) are copied through verbatim — the tokenizer is not invoked for those entries — regardless of which tokenizer is active.

For everything else, behavior depends on the active tokenizer (selected automatically based on `--model`):

- **HuggingFace tokenizer** (real model): each text prompt, chat-completions request, and responses request (converted to chat messages first, as described above) is forwarded to the upstream vLLM render service at `--render-url`. `mm_features` returned by the upstream are passed through.
- **Simulated tokenizer** (dummy model): the simulator tokenizes locally using its regex-based splitter. For chat requests and converted responses input containing `image_url`, `audio_url`, `input_audio`, or `video_url` chat content blocks, synthetic `mm_features` are produced so multimodal-aware downstream code paths can be exercised without a real renderer. Each media item renders as a run of one pad token, the shape the Qwen-VL family produces, and its `mm_placeholders` region spans that run. The run length and the `metadata` in `ec_transfer_params` descriptors are fixed per modality:

| Modality | Pad token | Run length | Descriptor `metadata` |
|---|---|---|---|
| image | `<\|image_pad\|>` | 16 | `{"image_grid_thw": [1, 8, 8]}` |
| video | `<\|video_pad\|>` | 32 | `{"video_grid_thw": [2, 8, 8]}` |
| audio | `<\|audio_pad\|>` | 16 | `{"audio_num_tokens": [16]}` |

`/inference/v1/generate` with `content_parts` expects each item's run collapsed to one pad token, as a disaggregation coordinator sends it with `mm_payload: none`. With the simulated tokenizer the simulator expands each collapsed token back to its run and builds the corresponding multimodal metadata, so prompt token counts, KV-cache blocks, and `return_token_ids` fields (`prompt_token_ids`, `mm_placeholders`, `mm_hashes`) match the rendered prompt. With the HuggingFace tokenizer (`--render-url`), the simulator passes through pre-tokenized `token_ids` without generating multimodal metadata. When requested, `prompt_token_ids` echoes the input `token_ids` as sent.

### Derender endpoints

`/v1/completions/derender` and `/v1/chat/completions/derender` mirror vLLM's `/derender` behavior — the inverse of the render endpoints. They accept generation results carrying raw token IDs (the shape produced by `/inference/v1/generate`) and return a client-facing OpenAI response, letting disaggregated flows (`render` → `generate` → `derender`) be exercised end to end.

Both endpoints are synchronous and stateless. `usage` is computed from the request's `prompt_tokens` (0 when omitted) plus the total number of token IDs across all choices. Tool-call and reasoning parsing is not performed; the decoded text is returned as plain `content`. Streaming derender (`stream: true`) is not supported and is rejected with `400 Bad Request`.

Detokenization depends on the active tokenizer (selected automatically based on `--model`):

- **HuggingFace tokenizer** (real model): token IDs are decoded through the upstream vLLM render service's `/v1/completions/derender` endpoint at `--render-url`. The upstream must be a vLLM version that serves the derender endpoints, such as `v0.34.0`, the version the render image is pinned to.
- **Simulated tokenizer** (dummy model): token IDs are pseudo-hashes, so the simulator keeps a bounded in-memory reverse mapping of the IDs it has produced (through render, generation, or tokenization) and decodes by lookup; when full, the least recently encoded IDs are evicted. Only IDs produced by the same simulator instance round-trip to their original text; unknown or evicted IDs are rendered as `<unk_ID>` placeholders.

## Decision APIs

### vLLM

See [vLLM Decision APIs](https://docs.vllm.ai/en/latest/models/structured_decisions_models/#online-serving).

- Text-only; no streaming, thinking or prompt token IDs. System One ignores `priority` and `request_id`.
- Probabilities normalize weights `n, ..., 1`; scores use probability-weighted, zero-based indices. Confidence uses label mass `1`; predicates omit confidence. These are simulated results, not model predictions.
- Questions queue separately with standard prefill latency and failure injection. Usage aggregates input tokens and one synthetic output token per question, without decode delay; response datasets are ignored.

```bash
curl http://localhost:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "state": "Billing",
    "questions": {
      "team": {"type": "choice", "criteria": {"billing": null, "shipping": null}}
    }
  }'
```

```bash
curl http://localhost:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "input": "Billing",
    "questions": [
      {"type": "predicate", "instructions": "Urgent?"}
    ]
  }'
```

### SGLang System One

With `--engine sglang`, send a `model`, a `state` (string, object, or array), and a `questions` object to `POST /v1/systemone`. Choice questions accept 1 to 255 options. Score questions accept 1 to 10 levels. The response contains the served model name, answers keyed by question ID, and usage with `output_tokens: 0`.

SGLang preserves the request's question order in the answers object and omits `x_label_mass`. Choice and score confidence equals the highest synthetic label probability times the simulated label mass (1). Schema errors return HTTP 422 with a `detail` array whose first entry contains `type`, `loc`, and `msg`. Images require a multimodal model and return HTTP 400 in the simulator.

```bash
curl http://localhost:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "test-model",
    "state": "Billing",
    "questions": {
      "team": {"type": "choice", "criteria": {"billing": null, "shipping": null}}
    }
  }'
```

### SGLang Decisions

With `--engine sglang`, send an `input` (nonblank text, object, or array) and a `questions` array to `POST /v1/decisions`. Each question has a distinct `id`, a `question`, and a `type` of `choice`, `score`, or `yes_no`. Choice questions accept 2 to 26 named options. Score questions accept 2 to 10 levels. The model defaults to `"default"` and the served prompt format version is 1.

Answers are keyed by question ID in request order and contain probabilities and a synthetic `label_mass` of 1. A positive `temperature` scales probabilities. Setting `return_prompt_token_ids` returns the simulated prompt IDs and the candidate label token IDs. Usage reports prompt tokens with zero completion tokens. Invalid requests and image inputs return HTTP 400 with SGLang's error object.

```bash
curl http://localhost:8000/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "input": "Billing",
    "questions": [
      {"id":"team","type":"choice","question":"Which team?","options":[{"name":"billing"},{"name":"shipping"}]}
    ]
  }'
```

## SGLang generate

With `--engine sglang`, `POST /generate` simulates SGLang's native generation endpoint.

- **request**
    - text (a string)
    - input_ids (an array of token ids; used instead of `text` when both are set)
    - stream
    - sampling_params
        - max_new_tokens (default 128; `null` sets no limit)
        - min_new_tokens
        - ignore_eos
    - cache_salt
    - routed_dp_rank
- **response**
    - text
    - output_ids
    - meta_info
        - id
        - finish_reason (`{"type":"length","length":N,"ignored_stop":null}` or `{"type":"stop","matched":null}`)
        - prompt_tokens
        - completion_tokens
        - cached_tokens
        - dp_rank (the serving rank, `null` without `--data-parallel-single-port`)

A streamed response sends the same object in every event, with the output generated so far rather than the new tokens alone, and a `null` `finish_reason` until the last one. `data: [DONE]` ends the stream.

`routed_dp_rank` names the data-parallel rank that serves the request. With [`--enable-request-header-overrides`](configuration.md#request-header-overrides), the `x-override-routed-dp-rank` header replaces it, and a value that is not an integer gets `400 Bad Request`. `x-data-parallel-rank` is not read. A rank outside `0` to `data-parallel-size-1`, or other than `0` without `--data-parallel-single-port`, is rejected.

A request rejected for its content gets `400 Bad Request` with `{"error":{"message":"..."}}`. With `stream: true`, it gets `200 OK` and a stream of one error event, as in SGLang, except when the body cannot be parsed.

A batch (an array of texts or of token id arrays), `n` above 1 and `max_new_tokens: 0` are rejected, although SGLang serves them. Other request fields, including `rid`, and the other `x-override-*` headers are ignored.

```bash
curl http://localhost:8000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text": "The capital of France is", "sampling_params": {"max_new_tokens": 16}, "routed_dp_rank": 0}'
```
