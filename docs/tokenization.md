# Tokenization

The simulator offers flexible tokenization to balance **accuracy** vs. **performance**. The mode is selected by the `--render-url` flag: if a URL is provided the simulator uses **HuggingFace Mode**, otherwise it uses **Simulated Mode**.

## HuggingFace Mode (Real Models)
This mode is activated when `--render-url` points at a running vLLM render service. Typical usage is a real model such as `meta-llama/Llama-3.1-8B-Instruct` or `Qwen/Qwen2.5-1.5B-Instruct` served by that render service.

* **Behavior:** The simulator does **not** load a tokenizer in-process. Instead, every tokenization call is forwarded over HTTP to an external **vLLM render service** (vLLM running with `vllm launch render`). The simulator POSTs to `<render-url>/render` and consumes the returned token IDs and string tokens. Detokenization (used by the [derender endpoints](http-endpoints.md#derender-endpoints) and `POST /detokenize`) is forwarded to the render service's `/v1/completions/derender` endpoint.
* **Accuracy:** Ensures exact token counts and boundaries — tokenization is performed by a real vLLM/HuggingFace tokenizer in the render service.
* **Requirements:**
    * **A running vLLM render service** reachable at `--render-url`. See the [README](../README.md#standalone-testing) for instructions on starting the render container, or use the `make run-render` helper.
* **Performance:** Each tokenization call is a network round-trip to the render service.
* **`/tokenize`:** With a render service on vLLM `v0.24.0` or later, a `/tokenize` request and each text input of a `/v1/embeddings` request are forwarded to the render service's `/tokenize`, so `tokens` and `token_strs` are the model's own. That endpoint is not limited by the render service's context window; a newer vLLM caps it at `max_tokenize_tokens` instead (by default the larger of twice the context window and 131072). The simulator reads the version from the render service's `/version` on the first request that needs it, and reads it again on the next request if the read fails with a network error or a 5xx. A 4xx from `/version`, or an answer that is not a version object, counts as an older render service. The options that change the tokens, such as `add_special_tokens`, `add_generation_prompt`, `chat_template_kwargs` and `tools`, are forwarded as the client sent them. With an older render service, the request is rendered like other requests, without these options, and `token_strs` is the simulator's split of the text, which does not line up with `tokens`.
* **Anthropic Messages:** With a render service on vLLM `v0.29.0` or later, `/v1/messages`, `/v1/messages/render` and `/v1/messages/count_tokens` render the request body through the render service's `/v1/messages/render`, so vLLM converts it to a chat request with the rules of its version, such as whether `system` messages inside `messages` are merged into the leading system prompt. A `count_tokens` request is sent with only the fields vLLM's `count_tokens` reads, and with a `max_tokens` above its thinking budget, which `/v1/messages/render` requires. The version is read as for `/tokenize`. With an older render service, the simulator converts the request to a chat request itself and renders it through `/v1/chat/completions/render`.
* **Tools:** A chat request's `tools` and `tool_choice` are forwarded to the render service as the client sent them (fields and key order preserved), because the chat template renders tool definitions into the prompt. Start the render service with the same tool-calling options as the vLLM you are simulating, for example `--enable-auto-tool-choice --tool-call-parser hermes`. Without them, vLLM accepts tools only with `"tool_choice": "none"`, and rejects the rest with 400, just as the real server would.

## Simulated Mode (Dummy Models)
This mode is activated when `--render-url` is not set.

* **Behavior:** Uses an in-process regex-based tokenizer to split text and generates token hashes using the FNV-32a algorithm. No external service or network access is needed. Because the hashes are one-way, detokenization (used by the [derender endpoints](http-endpoints.md#derender-endpoints) and `POST /detokenize`) relies on a bounded in-memory reverse mapping of the token IDs the instance has produced (least recently encoded IDs are evicted when it is full); unknown or evicted IDs are rendered as `<unk_ID>` placeholders.
* **Accuracy:** Approximate. Token boundaries will not match real models. The regex groups Unicode letters, combining marks, and numbers into word runs, including underscores within a run. Other characters are retained individually. Trailing whitespace attaches to the preceding token; leading whitespace is retained as a separate token. This preserves the input text, including punctuation, Chinese text, accented words, and emoji; an emoji sequence can span multiple tokens.
* **Pros:**
    * **Zero startup overhead:** No render service, no downloads.
    * **High throughput:** Ideal for infrastructure testing where exact token boundaries are irrelevant.
    * **No network dependency:** Works completely offline.

When `--render-url` is not set but the model name looks like a HuggingFace repo id (contains `/`), the simulator logs a WARN and still falls back to the simulated tokenizer. This surfaces the fact that token ids will be pseudo-hashes and will not match a real vLLM tokenizer — a mismatch that breaks KV-cache block hashing and prefix-cache-aware routing.

## Performance Considerations
**Important:** If you want to avoid the cost and operational overhead of running the render service:
- Omit `--render-url`
- This is recommended for testing scenarios where exact tokenization accuracy is not required
- The render service is only required when you need accurate token counts matching actual HuggingFace models

## Configuration
| Parameter | Description | Default |
|---|---|---|
| `--model` | The model name. (Mandatory) | |
| `--render-url` | URL of the vLLM render service. When set, HuggingFace Mode is used; when unset, Simulated Mode is used. | (empty) |
| `--render-timeout` | Timeout for tokenizer render requests (Go duration, e.g. `30s`). | `30s` |
| `--mm-render-timeout` | Timeout for multi-modal tokenizer render requests. | `60s` |


## Examples
Running with HuggingFace tokenization (requires a vLLM render service):
```bash
./bin/llm-d-inference-sim \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --render-url http://localhost:8082
```

Running with simulated tokenization (no render service required):
```bash
./bin/llm-d-inference-sim --model test-sim-model
```
