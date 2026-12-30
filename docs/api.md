# API Endpoints
The simulator supports both HTTP (OpenAI-compatible) and gRPC (vLLM-compatible) interfaces on the same port.<br>
HTTP requests are routed to the HTTP server, and HTTP2 requests are routed to the gRPC server.

## HTTP Endpoints
Currently, the simulator supports a partial OpenAI-compatible API:
- `/v1/chat/completions`
- `/v1/completions`
- `/v1/responses`
- `/v1/embeddings`
- `/v1/models`

For details see the [HTTP Endpoints Guide](http-endpoints.md)

In addition, a set of the vLLM HTTP endpoints are supported. The render and derender endpoints and `/detokenize` are served by the vLLM engine only; the simulator's SGLang engine does not serve them yet:

| Endpoint | Description |
|---|---|
| /v1/messages            | Anthropic Messages API, converted to the chat completions format internally |
| /inference/v1/generate  | vLLM-specific generation endpoint |
| /generate               | SGLang's native generation endpoint, served by the SGLang engine only. See [SGLang generate](http-endpoints.md#sglang-generate) |
| /v1/load_lora_adapter   | Simulates the dynamic registration of a LoRA adapter. As in vLLM, a request without `lora_name` or `lora_path`, whose `lora_name` is a served model name, or whose `lora_name` is already loaded and `load_inplace` is not `true`, is rejected with `400 Bad Request`. With `load_inplace: true`, a loaded adapter takes the new `lora_path`. A successful load answers `200` with the body `Success: LoRA adapter '<name>' added successfully.` |
| /v1/unload_lora_adapter | Simulates the dynamic unloading and unregistration of a LoRA adapter. As in vLLM, an adapter that is not loaded is rejected with `404 Not Found`, and a request without `lora_name` with `400 Bad Request`. A successful unload answers `200` with the body `Success: LoRA adapter '<name>' removed successfully.` |
| /tokenize               | Tokenizes input text and returns token information. An optional `model`, when set, must be a served model name or a loaded LoRA adapter, otherwise the request is rejected with `404 Not Found`. A request with neither `prompt` nor `messages` is rejected with `400 Bad Request`. With `return_token_strs`, the vLLM engine returns `token_strs`. With the simulated tokenizer, `token_strs` is the simulator's split of the text. With `--render-url`, [Tokenization](tokenization.md#huggingface-mode-real-models) says where `tokens` and `token_strs` come from. A `400 Bad Request` from the render service is returned as a `400` with the render service's message. |
| /detokenize             | Converts token ids back to text and returns `{"prompt":"..."}`. `tokens` is required; a missing field, `null`, or a value that is not an array of non-negative integers is rejected with `400 Bad Request`. An empty array returns `{"prompt":""}`. An optional `model`, when set, is checked the same way as on `/tokenize`. With the simulated tokenizer, ids this process has produced join back to the original text and any other id is rendered as `<unk_ID>`. With `--render-url`, decoding uses the render service's `/v1/completions/derender`, the same path as the derender endpoints. A `400 Bad Request` from the render service is returned as a `400` with the render service's message. |
| /v1/completions/render       | Returns the token IDs for a `/v1/completions` request body without generating a response |
| /v1/chat/completions/render  | Returns the token IDs (and multimodal features when applicable) for a `/v1/chat/completions` request body without generating a response |
| /v1/responses/render         | Returns the token IDs (and multimodal features when applicable) for a `/v1/responses` request body without generating a response; stateless — `previous_response_id` is rejected. Disabled by `--enable-legacy-render` |
| /v1/messages/render          | Returns the token IDs (and multimodal features when applicable) for a `/v1/messages` request body without generating a response. Disabled by `--enable-legacy-render` |
| /v1/messages/count_tokens    | Returns the number of prompt tokens for a `/v1/messages` request body |
| /v1/completions/derender       | Converts generation results carrying raw token IDs into a `/v1/completions` response (the inverse of `/v1/completions/render`) |
| /v1/chat/completions/derender  | Converts a generation result carrying raw token IDs into a `/v1/chat/completions` response (the inverse of `/v1/chat/completions/render`) |
| /sleep                  | Puts the simulator into sleep mode and answers `{"status":"sleeping","level":1}`, where `level` echoes the optional `level` query parameter. The level does not change what sleeps. Requires both the `enable-sleep-mode` flag and the `VLLM_SERVER_DEV_MODE=1` environment variable; otherwise the request is accepted (HTTP 200, empty body) but ignored. |
| /wake_up                | Wakes up the simulator from sleep mode. Accepts optional `tags` query parameters, `weights` and `kv_cache`, each waking that part only; without `tags`, everything wakes up. A call naming a tag that is not asleep changes nothing. The KV cache is re-activated when `kv_cache` wakes up, and the simulator stays asleep until both have woken up. Answers `{"status":"awake","tags":[...]}`, with `"sleeping"` while a part is still asleep and `null` tags when the request names none. |
| /is_sleeping            | Checks if the simulator is currently in sleep mode |
| /metrics                | Exposes Prometheus metrics (see [Metrics Guide](metrics.md)) |
| /health                 | Standard health check endpoint |
| /health/ready           | Ensure the GPU is "actually working" before allowing the system to send it live traffic |

With `--render-url`, a `400 Bad Request` from the render service on the render endpoints and `/v1/messages/count_tokens` is returned as a `400` with the render service's message.

### `/admin/config`

The simulator exposes `GET` and `POST` on `/admin/config` for runtime configuration introspection and partial updates. This endpoint is simulator-specific and is intended for adjusting behavior (currently failure injection, fake metrics, request latencies, image emission, and the reasoning share) during a test run without restarting the process.

- **`GET /admin/config`** returns the current configuration as JSON. Internal helper fields (`LorasString`) are stripped, `LoraModules` is exposed as `lora-modules` nested under `lora`, and the per-rank `port` is omitted when running with `--data-parallel-size > 1`.
- **`POST /admin/config`** applies a partial JSON update and returns the new configuration. The request body must be a JSON object whose keys are a subset of the admin-configurable fields:
  - `failure-injection-rate` — integer in `[0, 100]`
  - `failure-types` — array of strings from `rate_limit`, `invalid_api_key`, `context_length`, `server_error`, `invalid_request`, `model_not_found`
  - `stream-failure-injection-rate` — integer in `[0, 100]`; see [failure injection](configuration.md#failure-injection)
  - `stream-failure-types` — array of strings from `abort`, `disconnect`, `error_event`, `stall`
  - `stream-failure-after-tokens` — integer, at least 1
  - `stream-failure-after-tokens-max` — integer, 0 or at least `stream-failure-after-tokens`
  - `max-n-sequences`, `max-images-per-request`, `max-completion-prompts` — integers, at least 1; see [request limits](configuration.md#request-limits)
  - `max-embedding-dimensions` — integer, at least `default-embedding-dimensions`
  - `max-logprobs` — integer, at least 0
  - `image-emission-rate` — integer in `[0, 100]`; probability that each `/v1/chat/completions` request emits a synthetic image chunk when the simulator is running with `--omni`. 0 disables the rate mechanism (the `X-Send-Image` header still works); 100 means every request gets an image.
  - `reasoning-percentage` — integer in `[0, 100]`; share of each `/v1/chat/completions` response's generated tokens returned as reasoning rather than `content`, the same value as the `--reasoning-percentage` flag. Takes effect on subsequent requests; a request's own `X-Reasoning-Percentage` header still overrides it.
  - `fake-metrics` — partial update of [fake metric](configuration.md#fake-metrics) values. The value is itself a JSON object containing only the metrics to change. Metrics omitted from the request remain unchanged. When the simulator was started without `--fake-metrics`, the first non-null `fake-metrics` update also switches that process into fake mode (real metrics stop updating); omitted gauges may keep their last real values until a later update sets them.

    Absent fields and fields explicitly set to `null` are treated identically — both mean "leave unchanged". To clear a metric whose value is a slice or map (e.g. `ttft-buckets-values`, `request-success-total`), send an empty value: `[]` or `{}`. There is no way to clear a scalar metric (e.g. `running-requests`, `total-prompt-tokens`) via partial update — assign a new value instead.
  - `latency-calculator` — string; same accepted values as the `--latency-calculator` flag. This is a flat, top-level field; unlike the latency fields below, it is not part of the nested `latencies` object, is always returned at the top level by `GET`, and is rejected with `400 Bad Request` if sent nested inside `latencies`.
  - Latency-related fields: `time-to-first-token`, `time-to-first-token-std-dev`, `inter-token-latency`, `inter-token-latency-std-dev`, `kv-cache-transfer-latency`, `kv-cache-transfer-latency-std-dev`, `prefill-overhead`, `prefill-time-per-token`, `prefill-time-std-dev`, `kv-cache-transfer-time-per-token`, `kv-cache-transfer-time-std-dev`, `encode-time-per-token`, `time-factor-under-load` (float). Duration fields accept a Go duration string (e.g. `"250ms"`, `"1s"`). The same validation rules apply as at startup (no negative values; std-dev ≤ 30 % of base; `time-factor-under-load` ≥ 1.0). Updates take effect on subsequent requests.

    These latency fields may also be sent nested under a top-level `latencies` object instead of at the top level, e.g. `{"latencies": {"time-to-first-token": "500ms"}}`. A field set both at the top level and inside `latencies` in the same request is rejected with `400 Bad Request`. Both `GET` and `POST` responses always return the latency fields nested under `latencies`, matching how `kvcache` fields are already nested.

    > **Deprecated:** sending these latency fields at the top level (rather than nested under `latencies`) is preserved for backward compatibility and will be removed in release v0.13.0; new callers should send them nested under `latencies`.

  Bodies containing any other field, or values that fail validation, are rejected with `400 Bad Request` and the configuration is left unchanged. Updates are atomic and serialized: concurrent in-flight requests observe either the previous or the new configuration in full, never a mix.

  Examples:
  ```bash
  # Enable 100% rate-limit failures
  curl -X POST http://localhost:8000/admin/config \
    -H 'Content-Type: application/json' \
    -d '{"failure-injection-rate": 100, "failure-types": ["rate_limit"]}'

  # Disable failures again
  curl -X POST http://localhost:8000/admin/config \
    -H 'Content-Type: application/json' \
    -d '{"failure-injection-rate": 0}'

  # Update a subset of fake metrics
  curl -X POST http://localhost:8000/admin/config \
    -H 'Content-Type: application/json' \
    -d '{"fake-metrics": {"running-requests": 7, "kv-cache-usage": 0.5}}'

  # Slow down responses: 500 ms TTFT, 20 ms inter-token latency
  curl -X POST http://localhost:8000/admin/config \
    -H 'Content-Type: application/json' \
    -d '{"time-to-first-token": "500ms", "inter-token-latency": "20ms"}'

  # Emit synthetic images in 30% of omni-mode chat completion responses
  curl -X POST http://localhost:8000/admin/config \
    -H 'Content-Type: application/json' \
    -d '{"image-emission-rate": 30}'

  # Return 25% of chat completion tokens as reasoning
  curl -X POST http://localhost:8000/admin/config \
    -H 'Content-Type: application/json' \
    -d '{"reasoning-percentage": 25}'
  ```


### Request headers

In addition to standard HTTP headers, the simulator recognizes a few simulator-specific request headers:

| Header | Description |
|---|---|
| `X-Request-Id` | Used as the request ID, which the `id` of the response is built from and the server logs carry. Echoed back as a response header, also on `/v1/embeddings`, when `--enable-request-id-headers` is set. Without the flag, the `vllm` engine reads the header on every generation endpoint except `/v1/responses`, and the `sglang` engine does not read it. |
| `X-Return-Error` | Deterministic failure injection. When set to a numeric HTTP status code (e.g. `429`, `500`), the simulator immediately returns a synthetic error response with that status code, bypassing the probabilistic `--failure-injection-rate` mechanism. A non-integer value yields HTTP 400. Honored on `/v1/chat/completions`, `/v1/completions`, and `/inference/v1/generate`; not honored by `/v1/embeddings`. |
| `X-Cache-Threshold-Finish-Reason` | Deterministic forcing of the `cache_threshold` finish reason. When set to `true`, the response is forced to use the `cache_threshold` finish reason regardless of the actual cache hit rate or the configured `cache_hit_threshold` / `global-cache-hit-threshold` values. Any other value (including `false`, missing, or unparsable) leaves the normal cache-threshold logic in place. The header is parsed for all generation endpoints, but only takes effect on `/v1/chat/completions` and `/v1/completions` (the other endpoints' request types do not implement the cache-threshold override). |
| `X-Send-Image` | Image output for omni mode. Requires the simulator to be started with `--omni`. When set to `true`, a synthetic 1×1 transparent PNG (`data:image/png;base64,…`) is appended to `/v1/chat/completions` responses. In non-streaming responses the assistant message `content` becomes a structured array — a `text` block with the generated tokens followed by an `image_url` block. In streaming responses an additional SSE chunk with `"modality":"image"` is emitted after the token stream, carrying the image in its delta `content`. Has no effect when `--omni` is not set or when the header value is not parseable as `true`. Images can also be emitted probabilistically without this header via the `--image-emission-rate` flag (or the `image-emission-rate` field on `POST /admin/config`). |
| `X-Stream-Failure` | Deterministic mid-stream failure of a streamed `/v1/chat/completions` or `/v1/completions` request, ignored on other requests. The value is `<type>;after=<N>`, optionally followed by `;id=<text>`: the request fails with one of the [mid-stream failure types](configuration.md#failure-injection) once a choice has streamed `N` tokens. Each value fails only the first request that carries it, so a retry with the same headers goes through. A request rejected before its stream starts, with an error status or an error frame (for example a 404, a full queue, or a `--failure-injection-rate` failure), does not use the value up. The process remembers the last 1024 values, which are not shared between processes and are forgotten on a restart; a value pushed out by newer ones fails a request again if it comes back. `id` only tells one value from another, for example one per test. An invalid value yields HTTP 400. The `--failure-injection-rate` mechanism is checked first. |
| `endpoint-load-metrics-format` | Read by the `vllm` engine on `/v1/chat/completions` and `/v1/completions`, as in vLLM. `TEXT` or `JSON`, in any case; another value yields HTTP 400. A successful response that is not streamed then carries the header `endpoint-load-metrics`, an ORCA load report with `num_requests_running`, `num_requests_waiting` and `kv_cache_usage_perc`, for example `TEXT named_metrics.num_requests_running=1, named_metrics.num_requests_waiting=3, named_metrics.kv_cache_usage_perc=0.25`. The values are those of `/metrics`, fake metrics included. Ranks that share a port are reported as one: counts are summed and the cache usage is averaged. |
| `X-Reasoning-Percentage` | Per-request override of `--reasoning-percentage`, honored on `/v1/chat/completions` only. An empty value uses the configured percentage. A nonempty value must be an integer in `[0, 100]` or the server returns `400 Bad Request`. A header keeps the request body valid for vLLM, which has no equivalent request field. |

## gRPC Endpoints
The simulator implements the `vllm.grpc.engine.VllmEngine` service definition.
It is served on the same port as the HTTP server, and is not started in two cases: `--mm-encoder-only` mode, and an active engine that has no gRPC surface (see [Engines](engine-backends.md)). In either case the port still serves HTTP.
Only `Generate`, `GetModelInfo` and `HealthCheck` methods are currently implemented. <br>
The `Generate` submits a generation request. Supports streaming responses and standard sampling parameters.<br>
The `GetModelInfo` retrieves metadata about the currently loaded model.<br>
The `HealthCheck` reports the server as healthy while it is running.

The same server also implements `Generate` and `GenerateStream` of vLLM's `vllm.Inference` service. A request runs as an `/inference/v1/generate` request: the prompt must be token IDs, and `stopping` sets `max_new_tokens`, `min_new_tokens` and `ignore_eos`. `Generate` answers once with the prompt info, the output tokens and the finish info (`STOP` or `LENGTH`). `GenerateStream` follows the HTTP stream's chunks (`--stream-interval`): a first frame with only `prompt_info`, then one frame per chunk whose `token_ids`, `text` and `num_tokens` cover that chunk only, with `finish_info` on the last one. Simulator errors map to gRPC status codes, for example a `503` to `UNAVAILABLE`.

The server also serves the standard `grpc.health.v1.Health` service, which Kubernetes gRPC probes call. `Check` reports `NOT_SERVING` for the empty service name, `vllm.grpc.engine.VllmEngine` and `vllm.Inference` during `startup-duration` (see [Configuration](configuration.md)) and once shutdown starts, and `SERVING` in between; any other name fails with `NOT_FOUND`.
