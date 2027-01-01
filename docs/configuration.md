# Command line parameters
The simulator can be configured using either command-line arguments or a YAML file. Parameter names are consistent across both methods.

## Configuration precedence
For a setting that can come from a YAML file, an environment variable, and command-line flags, the simulator resolves the value in this order (first wins):

1. **Command-line flags** — for example `--model` or `--hash-seed`.
2. **Environment variables** — only where documented for that setting (for example `SIM_MODEL` for `model`, or `PYTHONHASHSEED` for `hash-seed`, when the corresponding flag is not passed).
3. **YAML configuration file** — when you pass `--config` and the file defines the field.
4. **Built-in defaults** — when nothing else set the value.

Some environment variables (for example `POD_NAME`, `POD_NAMESPACE`) are not overrides of a YAML field in this sense; they populate separate runtime fields after parsing.

### Boolean flags

A boolean flag takes no separate argument. Every one of them has a `--no-` twin that turns the setting off, which is the spelling real vLLM accepts; attaching the value with `=` also works:

```bash
--enable-kvcache          # on
--enable-kvcache=true     # on
--no-enable-kvcache       # off
--enable-kvcache=false    # off
```

A value written as a separate argument is refused, whatever the value. `--enable-kvcache false` would otherwise turn the setting **on**, since the flag is set and `false` becomes a stray argument, and real vLLM rejects both `--enable-kvcache false` and `--enable-kvcache true`.

In a configuration file the same settings are plain YAML booleans, written without the `no-` prefix: `enable-kvcache: false`.
## Settings every engine supports

These come from the simulator core, so every engine accepts them, under the names listed here. Three are
the exception: the engines the simulator imitates disagree on what to call them, so each engine declares
its own flag and config-file key for them. They are listed under
[Settings each engine names itself](#settings-each-engine-names-itself), and the name the running engine
declares is the only one it answers to, on the command line and in a config file alike.

### General
- `config`: the path to a yaml configuration file that can contain the simulator's command line parameters. If a parameter is defined in both the config file and the command line, the command line value overwrites the configuration file value. An example that loads under any engine is [manifests/basic-config.yaml](../manifests/basic-config.yaml); [manifests/vllm-config.yaml](../manifests/vllm-config.yaml) and [manifests/sglang-config.yaml](../manifests/sglang-config.yaml) are written for one engine each and name it in their `engine` key. A key the simulator does not recognize is an error, not a no-op: startup fails naming the key. Since some settings are engine-owned, which keys are recognized depends on the selected engine; see [Engines](engine-backends.md).
- `port`: the port the simulator listens on, default is 8000
- `max-request-body-size-mb`: maximum allowed size of an HTTP request body in megabytes, optional, default is 4 (matching the fasthttp built-in default). Must be between 1 and 512. A request with a larger body is answered with a `413`.
- `engine`: the inference engine to simulate, one of `vllm` or `sglang`, optional, default is `vllm`. SGLang support is experimental: it currently covers the OpenAI-compatible endpoints, the metrics subset with fake metrics, the request trace span, and the KV cache, and rejects a configuration asking for LoRA adapters, sleep mode, or encoder-only mode; see [SGLang support](engine-backends.md#sglang-support-experimental). Determines which flags, environment variables, metric names, and KV-event format the simulator uses; see [Engines](engine-backends.md). If you omit `--engine` on the command line, a non-empty `SIM_ENGINE` environment variable can supply it; see [Configuration precedence](#configuration-precedence) and [Environment variables](#environment-variables).
- `model`: the currently 'loaded' model, mandatory. Can also be given as the first command-line argument instead of `--model`, as in `vllm serve <model>`; passing both is rejected. If you omit the model on the command line, a non-empty `SIM_MODEL` environment variable can supply the model; see [Configuration precedence](#configuration-precedence) and [Environment variables](#environment-variables).
- `served-model-name`: model names exposed by the API (a list of space-separated strings)
- `stream-interval`: number of tokens sent per streamed chunk; the first token is always sent alone. Must be >= 1, default is 1
- `reasoning-percentage`: percentage (0-100, default 0) of generated chat completion tokens returned as reasoning rather than `content`. The field name follows the engine: vLLM returns them in `reasoning`, SGLang in `reasoning_content` (SGLang does not emit `reasoning`). Applies to `/v1/chat/completions`, for both streaming and non-streaming responses. Disabled for tool calls, for the structured response formats `json_object`, `json_schema` and `structural_tag`, for image emission, and for audio generation; a plain-text answer, including `response_format: {"type": "text"}`, still gets reasoning. Token usage still counts the complete output. No effect at the default value. The `X-Reasoning-Percentage` request header overrides this value for one request, and `POST /admin/config` can change it at runtime.
- `mode`: the simulator mode, optional, by default `random`
    - `echo`: returns the same text that was sent in the request
    - `random`: returns a sentence chosen at random from a set of pre-defined sentences or a given dataset
- `startup-duration`: duration the simulator returns HTTP 503 on `/health/ready` to simulate GPU model loading time (e.g. `30s`, `2m`). After this duration elapses from startup, `/health/ready` returns 200. Optional, default is 0 (immediately ready).
- `enable-request-id-headers`: Enable including X-Request-Id header in responses. When enabled, the simulator will include the request ID in response headers
- `log-http`: When true, logs each HTTP request and response at INFO (method, URI, remote address, headers, and body when buffered). Gzip-encoded bodies are decoded before logging. Streamed response bodies (for example SSE) are not logged. Use only in trusted environments; may include secrets such as `Authorization` headers.
- `strict`, `no-strict`: Enable or disable validation of `/v1/chat/completions` and `/v1/completions` against the embedded vLLM 0.21.0 request schemas and engine-owned semantic checks. Optional, default is false.
- `mm-encoder-only`, `no-mm-encoder-only`: Skip  (or don't skip) the language component of the model. Owned by the `vllm` engine: the flag and the configuration key come from the engine, not the simulator core.
- `omni`, `no-omni`: Enable or disable omni mode. When enabled, the simulator appends a synthetic image (a 1×1 transparent PNG, `data:image/png;base64,…`) to `/v1/chat/completions` responses in two cases: the `X-Send-Image: true` request header is present, or a random roll succeeds against `--image-emission-rate`. In non-streaming responses the assistant message `content` becomes a structured array — a `text` block carrying the generated tokens followed by an `image_url` block. In streaming responses an extra SSE chunk with `"modality":"image"` is emitted after the token stream, carrying the same image in its delta `content`. When `--omni` is not set (the default), both mechanisms are disabled and the response is a normal text response.
- `image-emission-rate`: probability (0–100) of emitting a synthetic image chunk per `/v1/chat/completions` request when omni mode is enabled. 0 (the default) means the rate mechanism never fires; 100 means every request gets an image. The `X-Send-Image: true` header triggers emission independently of this rate. Updatable at runtime via `POST /admin/config`.

### Settings each engine names itself

The simulator keeps one field behind each row, with the default listed here, and the engine declares the
name it answers to. No name in the table works under both engines, and neither engine falls back to a name
of the simulator's: naming one the way the other engine does fails, as an unknown flag on the command line
or as an unrecognized key in a config file. A config file that names any of them therefore belongs to one
engine, and the shipped examples that do say which in their `engine` key, so that passing one with
`--config` alone selects the engine it was written for. [manifests/basic-config.yaml](../manifests/basic-config.yaml)
names none of these three and declares no engine, so it loads under either.

| setting | under vLLM | under SGLang | default | meaning |
| --- | --- | --- | --- | --- |
| context window | `max-model-len` | `context-length` | 1024 | maximum number of tokens in a single request, including input and output; under SGLang, must be greater than 6 |
| concurrency limit | `max-num-seqs` | `max-running-requests` | 5 | maximum number of inference requests processed at the same time |
| queue limit | `max-waiting-queue-length` | `max-queued-requests` | 1000 | maximum length of the waiting-request queue |

`max-model-len` and `max-num-seqs` are vLLM's own `EngineArgs` names; `context-length`,
`max-running-requests` and `max-queued-requests` are SGLang's own. vLLM has no counterpart for the queue
limit, so under vLLM that one carries the simulator's own name.

A request that finds the waiting queue full is rejected with `429` under vLLM and with `503` under SGLang,
the status SGLang's scheduler aborts it with. Under SGLang a streaming request to `/v1/chat/completions` or
`/v1/completions` gets a `200` response whose only frame is that error, followed by `[DONE]`.

`GET /admin/config` and the configuration the simulator logs at startup report these three under the same
names, so what a reader sees there is what they would pass back on the command line.

### Latency 
All latency-related parameters are defined in duration format, e.g., 100ms. Integer format is deprecated.

- `latency-calculator`: specifies the latency calculator for prefill time. Supported values are `constant` and `per-token`; see [Latency Simulation](latency-simulation.md) for details on each. Leaving this field unset (or setting it to `""`) activates a legacy precedence-based mode — retained for backward compatibility, but using `constant` or `per-token` explicitly is recommended. This is a top-level flag; it is not nested under `latencies:`.

Command-line flag names for the remaining latency parameters are as listed below. In a YAML config file, these settings may be nested under a top-level `latencies:` key using the same key names; the old flat top-level keys are still accepted for backward compatibility.

> **Deprecated:** the flat top-level latency keys in a YAML config file are preserved for backward compatibility and will be removed in release v0.13.0; new config files should nest these settings under a top-level `latencies:` key instead.

For a detailed explanation of how the simulator models inference time and what each latency parameter does, see [Latency Simulation](latency-simulation.md). For suggested values for each parameter and ready-to-use YAML profiles, see [Latency Reference Tables and Profiles](latency-profiles.md).

- `time-to-first-token`: the time to the first token, optional, by default zero
- `time-to-first-token-std-dev`: standard deviation for time before the first token will be returned, optional, default is zero. Can't be more than 30% of `time-to-first-token`, will not cause the actual time to first token to differ by more than 70% from `time-to-first-token`
- `inter-token-latency`: the time to 'generate' each additional token, optional, by default zero
- `inter-token-latency-std-dev`: standard deviation for time between generated tokens, optional, default is zero. Can't be more than 30% of `inter-token-latency`, will not cause the actual inter token latency to differ by more than 70% from `inter-token-latency`
- `kv-cache-transfer-latency`: time for KV-cache "transfer" from a remote instance, optional, by default zero. Usually much shorter than `time-to-first-token`
- `kv-cache-transfer-latency-std-dev`: standard deviation for time to "transfer" kv-cache from another instance in case P/D is activated, optional, default is zero. Can't be more than 30% of `kv-cache-transfer-latency`, will not cause the actual latency to differ by more than 70% from `kv-cache-transfer-latency`
- `kv-lease-duration`: how long the KV blocks of a prefill stay readable by the decode request (Go duration, e.g. `30s`), optional, default is 0 (no lease). Set it on the prefill instance. See [KV lease](kv-cache.md#kv-lease).
- `kv-lease-expired-policy`: what a decode request gets when it arrives after the lease has run out, optional, `fail` (default) or `corrupt`. Set it on the decode instance. See [KV lease](kv-cache.md#kv-lease).
- `time-to-generate-image`: simulated time to generate an image in omni mode. When a chat completion request is going to emit an image chunk, the simulator sleeps for this duration before sending it. Optional, default is zero.
- `time-to-generate-image-std-dev`: standard deviation for `time-to-generate-image`, optional, default is zero. Can't be more than 30% of `time-to-generate-image`, will not cause the actual image generation time to differ by more than 70% from `time-to-generate-image`.
- `encode-time-per-token`: time the multimodal encoder takes per encoder embedding of an item that is not in the [encoder cache](#sleep-mode-and-encoder-only-mode), optional, default is zero. No effect without `mm-encoder-only`. See [Latency Simulation](latency-simulation.md#encode-time-per-token).
- `seed`: random seed for operations (if not set, current Unix time in nanoseconds is used). With `data-parallel-single-port`, rank N uses `seed` + N

#### Per-token calculator parameters

- `prefill-overhead`: constant overhead time for prefill, optional, by default zero. Used by the `per-token` calculator. With an unset calculator, ignored when `time-to-first-token` is non-zero.
- `prefill-time-per-token`: time per uncached prompt token during prefill, optional, by default zero. Used by the `per-token` calculator. With an unset calculator, ignored when `time-to-first-token` is non-zero.
- `prefill-time-std-dev`: applied to the total computed prefill time (`prefill-overhead` + per-token cost). Used by the `per-token` calculator. With an unset calculator, ignored when `time-to-first-token` is non-zero.
- `kv-cache-transfer-time-per-token`: time to transfer KV cache per prompt token in disaggregated P/D, optional, by default zero. Used by the `per-token` calculator. With an unset calculator, ignored when `kv-cache-transfer-latency` is non-zero.
- `kv-cache-transfer-time-std-dev`: applied to the total computed KV transfer time. Used by the `per-token` calculator. With an unset calculator, ignored when `kv-cache-transfer-latency` is non-zero.

#### Load factor

- `time-factor-under-load`: a multiplicative factor that affects the overall time taken for requests when parallel requests are being processed. The value of this factor must be >= 1.0, with a default of 1.0. If this factor is 1.0, no extra time is added.  When the factor is x (where x > 1.0) and there are `max-num-seqs` requests, the total time will be multiplied by x. The extra time then decreases multiplicatively to 1.0 when the number of requests is less than `max-num-seqs`.

### Tools 
Command-line flag names are as listed below. In a YAML config file, these settings may be nested under a top-level `tool-calls:` key using the same key names; the old flat top-level keys are still accepted for backward compatibility.

A parameter without an `enum` whose schema sets `minimum`, `maximum`, `exclusiveMinimum` or `exclusiveMaximum` uses that bound instead of the integer or number setting for the same side. If the setting for the other side contradicts it, the value is the closest one the schema allows. Integer bounds above 2^53 are rounded to the nearest 64-bit floating-point number. If no value satisfies the bounds of a parameter that is being generated, the request fails with status 400. The same applies to a `response_format` of type `json_schema`.

- `max-tool-call-integer-param`: the maximum possible value of integer parameters in a tool call, optional, defaults to 100
- `min-tool-call-integer-param`: the minimum possible value of integer parameters in a tool call, optional, defaults to 0
- `max-tool-call-number-param`: the maximum possible value of number (float) parameters in a tool call, optional, defaults to 100
- `min-tool-call-number-param`: the minimum possible value of number (float) parameters in a tool call, optional, defaults to 0
- `max-tool-call-array-param-length`: the maximum possible length of array parameters in a tool call, optional, defaults to 5
- `min-tool-call-array-param-length`: the minimum possible length of array parameters in a tool call, optional, defaults to 1
- `tool-call-not-required-param-probability`: the probability to add a parameter, that is not required, in a tool call, optional, defaults to 50
- `object-tool-call-not-required-field-probability`: the probability to add a field, that is not required, in an object in a tool call, optional, defaults to 50
- `skip-tool-validation`: skip the built-in validation of incoming tool schemas, optional, defaults to `false`. The simulator validates every tool's `function.parameters` against a strict schema that whitelists a small subset of JSON Schema fields. Real vLLM does not meta-validate tool schemas, so a schema using fields outside that whitelist is rejected with a 400 by the simulator but accepted upstream. Enable this to match vLLM's behavior. Note that tool call generation still synthesizes arguments from the schema, so unsupported parameter types fail at generation time rather than at validation time
- `tool-call-extra-call-probability`: the probability (0-100) to make one additional tool call beyond the minimum. The roll repeats until a roll fails or all available tools are called, so the number of calls follows a truncated geometric distribution that almost always equals the minimum but can reach the total number of available tools. `0` always produces the minimum number of calls (1 for `tool_choice: "required"`, 0 for `"auto"`); `100` always calls every available tool. A request that disables parallel tool calls gets at most one call. Optional, defaults to 45.

### Failure injection
- `failure-injection-rate`: probability (0-100) of injecting failures, optional, default is 0
- `failure-types`: list of specific failure types to inject (rate_limit, invalid_api_key, context_length, server_error, invalid_request, model_not_found), optional, if empty all types are used
- `stream-failure-injection-rate`: probability (0-100) that a streamed `/v1/chat/completions` or `/v1/completions` request fails mid-stream, optional, default is 0. The failure injection above is checked first, so a request it fails is not also failed mid-stream
- `stream-failure-types`: list of mid-stream failure types to inject, optional, if empty all types are used:
  - `disconnect`: the connection is dropped, without `data: [DONE]`
  - `error_event`: the stream ends with an error frame, then `data: [DONE]`. The error is `Internal server error` with code 500, the frame vLLM streams for a request that ends with an internal error
  - `abort`: the choice ends with finish reason `abort`, as in vLLM when a request is aborted, followed by the usage chunk, if requested, and `data: [DONE]`
  - `stall`: nothing more is sent, and the connection stays open until the server shuts down. The simulator cannot see the client leave meanwhile
- `stream-failure-after-tokens`: number of tokens a choice streams before it fails, optional, default is 1. A choice that ends with fewer tokens is not failed
- `stream-failure-after-tokens-max`: if not 0, the number of tokens is drawn for each request from `stream-failure-after-tokens` to this value, optional, default is 0

A single request can be failed mid-stream with the `X-Stream-Failure` request header; see [request headers](api.md#request-headers). The metrics count an `abort` as a finished request and the other types as failed ones; see [metrics](metrics.md).

### Data parallel
- `data-parallel-size`: number of ranks to run in Data Parallel deployment, from 1 to 8, default is 1. Ports are assigned sequentially: rank 0 uses the configured `port`, rank 1 uses `port+1`, etc. When `--zmq-endpoint` is also set, each rank's ZMQ endpoint port is offset by the same amount — rank 0 publishes to the configured endpoint, rank 1 to `endpoint_port+1`, etc. Each rank also embeds its index in the `data_parallel_rank` field of every published event batch.
- `data-parallel-rank`: the rank of this instance, used only when running Data Parallel ranks as separate processes. If set, `data-parallel-size` is ignored and a single simulator starts with this rank index embedded in its ZMQ event batches.
- `data-parallel-single-port`: serve all `data-parallel-size` ranks on `port`, as vLLM's Rust frontend and SGLang with DP attention do, default is false. On the routes where the engine reads `x-data-parallel-rank` (vLLM: chat completions, completions, responses, messages, decisions, `/v1/systemone`, `/inference/v1/generate` and the render routes; SGLang: chat completions, completions and responses), a request goes to the rank in that header, a request without the header goes to the ranks in turn, and a value outside `0` to `data-parallel-size-1` gets `400`. SGLang's `/generate` does not read that header and takes the rank from [its own inputs](http-endpoints.md#sglang-generate), with the same turns for a request without one. Every other request goes to rank 0, which applies `POST /admin/config`, LoRA load and unload, `/sleep` and `/wake_up` to every rank; `/is_sleeping` reports `true` when every rank sleeps. Inference responses carry the serving rank in the `x-inference-dp-rank` header. `/metrics` returns the series of every rank, labelled `engine` (vLLM) or `dp_rank` (SGLang) with the rank. Each rank keeps its own ZMQ endpoint offsets. gRPC requests are served by rank 0. Cannot be used with `data-parallel-rank`.

### Datasets
Command-line flag names are as listed below. In a YAML config file, these settings may be nested under a top-level `dataset:` key using the same key names; the old flat top-level keys are still accepted for backward compatibility.

- `dataset-path`: Optional local file path to the SQLite database file used for generating responses from a dataset.
  - If not set, hardcoded preset responses will be used.
  - If set but the file does not exist the `dataset-url` will be used to download the database to the path specified by `dataset-path`.
  - Responses are retrieved from the dataset by the hash of the conversation history, with a fallback to a random dataset response, constrained by the maximum output tokens and EoS token handling, if no matching history is found.
  - The SQLite database file must have the format that the [dataset tool](dataset_tool.md#dataset-structure) creates. [pkg/dataset/.llm-d/test.valid.sqlite3](../pkg/dataset/.llm-d/test.valid.sqlite3) is a small example.
- `dataset-url`: Optional URL for downloading the SQLite database file used for response generation.
  - This parameter is only used if the `dataset-path` is also set and the file does not exist at that path.
  - If the file needs to be downloaded, it will be saved to the location specified by `dataset-path`.
  - If the file already exists at the `dataset-path`, it will not be downloaded again
  - A request error or non-200 HTTP response leaves the destination absent, so startup can retry the download.
- `dataset-in-memory`: If true, the entire dataset will be loaded into memory for faster access. This may require significant memory depending on the size of the dataset. Default is false.
- `dataset-table-name`: Table name for custom dataset, optional, default is 'llmd'
- `dataset-validate-content`: If true, the `gen_tokens` of every record is checked at startup, and a malformed record stops the simulator from starting. This reads the whole table, so startup takes longer on a large dataset. If false, a malformed record fails only the requests that read it. Default is false.

### Tokenizer
- `render-url`: URL of the vLLM render service used for tokenization. Required when the model is a real HuggingFace model; omit for simulated/dummy models. Default is `http://localhost:8082`.
- `render-timeout`: Timeout for tokenizer render requests (e.g. `30s`). Default is `30s`.
- `mm-render-timeout`: Timeout for multi-modal tokenizer render requests (e.g. `60s`). Default is `60s`.
- `enable-legacy-render`: Disable the `/v1/responses/render` and `/v1/messages/render` endpoints, matching vLLM versions that predate them. Callers probing the renderer for Responses or Messages render support then fall back to the chat-completions render path. Applies to the vLLM engine, which is the only one serving the render endpoints. Default is `false`.

### Embeddings
- `default-embedding-dimensions`: default size of embedding vectors returned by `/v1/embeddings` when the request does not specify a `dimensions` field, optional, defaults to 384.
- `max-embedding-dimensions`: largest `dimensions` a `/v1/embeddings` request may ask for; a larger value is rejected with 400, optional, defaults to 65536. Must be at least `default-embedding-dimensions`. Updatable at runtime via `POST /admin/config`.

### Request limits
- `max-n-sequences`: largest `n` (completions per request) a request may ask for; a larger value is rejected with 400, optional, defaults to 128. In strict mode the vLLM validator's `VLLM_MAX_N_SEQUENCES` limit also applies, so the lower of the two is the effective limit. Updatable at runtime via `POST /admin/config`.
- `max-images-per-request`: largest `n` a `/v1/images/generations` request may ask for; a larger value is rejected with 400, optional, defaults to 10. Updatable at runtime via `POST /admin/config`.
- `max-completion-prompts`: largest number of prompts a `/v1/completions` request may carry; more are rejected with 400, optional, defaults to 128. Each prompt is processed as `n` sub-requests, so this bounds the work a single request can queue. In strict mode the vLLM validator's `VLLM_MAX_COMPLETION_PROMPTS` limit also applies, so the lower of the two is the effective limit. Updatable at runtime via `POST /admin/config`.
- `max-logprobs`: largest number of logprobs a request may ask for (`top_logprobs` on `/v1/chat/completions` and `/v1/responses`, `logprobs` on `/v1/completions`); a larger value is rejected with 400, as vLLM does with its `--max-logprobs`. Optional, defaults to 20. Updatable at runtime via `POST /admin/config`. This is a simulator-wide safety limit that applies under every engine: SGLang does not cap `top_logprobs` at 20 (it bounds it by the vocabulary size), so raise `max-logprobs` to accept larger values with `--engine sglang`. Unlike vLLM's `--max-logprobs`, `-1` (vocabulary size) is not supported; the value must be at least 0.

### SSL
Command-line flag names are as listed below. In a YAML config file, these settings may be nested under a top-level `ssl:` key using the same key names; the old flat top-level keys are still accepted for backward compatibility.

- `ssl-certfile`: Path to SSL certificate file for HTTPS (optional)
- `ssl-keyfile`: Path to SSL private key file for HTTPS (optional)
- `self-signed-certs`: Enable automatic generation of self-signed certificates for HTTPS

### Klog
In addition, as we are using klog, the following parameters are available:
- `add_dir_header`: if true, adds the file directory to the header of the log messages
- `alsologtostderr`: log to standard error as well as files (no effect when -logtostderr=true)
- `log_backtrace_at`: when logging hits line file:N, emit a stack trace (default :0)
- `log_dir`: if non-empty, write log files in this directory (no effect when -logtostderr=true)
- `log_file`: if non-empty, use this log file (no effect when -logtostderr=true)
- `log_file_max_size`: defines the maximum size a log file can grow to (no effect when -logtostderr=true). Unit is megabytes. If the value is 0, the maximum file size is unlimited. (default 1800)
- `logtostderr`: log to standard error instead of files (default true)
- `one_output`: if true, only write logs to their native severity level (vs also writing to each lower severity level; no effect when -logtostderr=true)
- `skip_headers`: if true, avoid header prefixes in the log messages
- `skip_log_headers`: if true, avoid headers when opening log files (no effect when -logtostderr=true)
- `stderrthreshold`: logs at or above this threshold go to stderr when writing to files and stderr (no effect when -logtostderr=true or -alsologtostderr=true) (default 2)
- `v`: number for the log level verbosity. Supported levels:
  - Warning (1) - warning messages
  - Info (2) - general application messages, e.g., loaded configuration content, which responses dataset was loaded, etc.
  - Debug (4) - debugging messages, e.g. /completions and /chat/completions request received, load/unload lora request processed, etc.
  - Trace (5) - highest verbosity, e.g. detailed messages on completions request handling and request queue processing, etc.
- `vmodule`: comma-separated list of pattern=N settings for file-filtered logging

## Engine-owned settings

An engine owns the settings for the features it simulates, so these exist only under the engine that
owns them: the flag is not registered under any other engine, and a configuration file asking for one
fails startup naming the key rather than being quietly ignored. See [Engines](engine-backends.md) for
the hooks behind this.

### vLLM

#### Reasoning usage

- `enable-reasoning-parser`, `no-enable-reasoning-parser`: Include or omit `usage.completion_tokens_details.reasoning_tokens` in chat completions. Off by default; when enabled, the details are present even when the reasoning count is zero. This startup setting controls the usage breakdown independently of `reasoning-percentage`, which controls the emitted reasoning/content split and can change per request. With the parser disabled, a nonzero reasoning percentage still emits reasoning text but omits the usage details. SGLang always includes the details and does not accept this flag.

#### Forwarded prompt token ids

- `enable-prompt-token-ids`, `no-enable-prompt-token-ids`: Use `kv_transfer_params.prompt_token_ids` as the prompt of a chat completion that carries it, instead of rendering `messages`, as vLLM does with `--enable-prompt-token-ids`. Off by default, so the request is rendered and the ids are not checked, as on a vLLM server with neither the flag nor a KV-transfer connector that reuses prompt ids; the simulator has no such connector. The cases where the ids are ignored even with the flag, and the errors for malformed ids, are listed under `/v1/chat/completions` in [HTTP endpoints](http-endpoints.md). SGLang does not accept this flag.

#### Sleep mode and encoder-only mode

- `enable-sleep-mode`, `no-enable-sleep-mode`: Enable or disable sleep mode feature. When enabled, the simulator can be put to sleep via the `/sleep` endpoint and woken up via the `/wake_up` endpoint.
- `mm-encoder-only`, `no-mm-encoder-only`: Skip  (or don't skip) the language component of the model.
- `encoder-cache-size`: size of the simulated encoder cache in encoder embeddings; an item takes as many as it has placeholder tokens. Optional, default is 0, which means no cache: every item is encoded for every request. vLLM instead requires at least 1 and derives a size from `max_num_batched_tokens` when the flag is unset. No effect on timing while `encode-time-per-token` is 0. A size above 0 requires `mm-encoder-only`.

The encoder cache holds multimodal items by their `mm_hash` and makes room by evicting the least recently used ones. Each data-parallel rank has its own cache, and `/sleep` empties it. The main differences from vLLM:

- The cache exists only in encoder-only mode. vLLM also uses it in its normal mode.
- An item larger than the cache is encoded for every request and never stored. vLLM raises a size that is too small for the model's largest item, and rejects a request with an item larger than the cache.
- A hash that the simulator computes itself includes the item's index among the request's items of the same modality, so the same URL at another index is another item. The hash that vLLM computes does not include the index.
- A known hash is a hit even when the item's length differs from the stored one. vLLM rejects such a request.
- A request's cached items are looked up before its missing ones are stored, so a missing item never turns a later cached one into a miss. vLLM goes through the items in prompt order and can evict a cached item that comes later in the same prompt.
- The missing items of a request are encoded together, even when the cache cannot hold all of them at once. vLLM may spread them over several steps.
- No references are counted, so any entry can be evicted at any time. vLLM does not evict an entry that a request still references.
- Every placeholder token counts towards an item's size. vLLM counts only those that receive an embedding, which leaves out separator tokens inside an item.

#### LoRA
Command-line flag names are as listed below. In a YAML config file, these settings may be nested under a top-level `lora:` key using the same key names; the old flat top-level keys are still accepted for backward compatibility.

- `lora-modules`: a list of LoRA adapters (a list of space-separated JSON strings): '{"name": "name", "path": "lora_path", "base_model_name": "id"}', optional, empty by default
- `max-loras`: maximum number of LoRAs in a single batch, optional, default is one
- `max-cpu-loras`: maximum number of LoRAs to store in CPU memory, optional, must be >= than max-loras, default is max-loras

#### KV cache
Command-line flag names are as listed below. In a YAML config file, these settings (all except `global-cache-hit-threshold`, which stays top-level) may be nested under a top-level `kvcache:` key using the same key names; the old flat top-level keys are still accepted for backward compatibility. See [KV Cache Guide](kv-cache.md#configuration-options) for an example.

> **Deprecated:** the flat top-level KV-cache keys in a YAML config file are preserved for backward compatibility and will be removed in release v0.13.0; new config files should nest these settings under a top-level `kvcache:` key instead.

- `enable-kvcache`: if true, the KV cache support will be enabled in the simulator. In this case, the KV cache will be simulated, and ZMQ events will be published when a KV cache block is added or evicted.
- `kv-cache-size`: the maximum number of token blocks in kv cache
- `kv-cache-dtype`: cache dtype reported by the vLLM-compatible `cache_config_info` metric, defaults to `auto`. This metadata setting does not change simulation behavior.
- `global-cache-hit-threshold`: default cache hit threshold [0, 1] for all requests. If a request specifies cache_hit_threshold, it takes precedence over this global value
- `block-size`: token block size for contiguous chunks of tokens, possible values: 8,16,32,64,128
- `hash-seed`: seed for hash generation. If you omit `--hash-seed` on the command line, a non-empty `PYTHONHASHSEED` environment variable can supply the seed; see [Configuration precedence](#configuration-precedence) and [Environment variables](#environment-variables).
- `zmq-endpoint`: ZMQ address to publish events
- `zmq-topic`: ZMQ topic to publish KV-cache events under. Empty (the default) uses the llm-d convention `kv@<pod-ip>:<serving-port>@<model>`. When set, the value replaces that topic verbatim, matching vLLM's static `KVEventsConfig.topic`, for subscribers that expect a fixed name. Note that a static topic is shared by every rank in a data-parallel deployment, unlike the default.
- `event-batch-size`: the maximum number of kv-cache events to be sent together, defaults to 16
- `kv-event-flush-interval`: maximum time to buffer KV-cache events before flushing a partial batch (`0` flushes immediately per event), defaults to `1s`
- `kv-event-delay`: fixed delay added before publishing each KV-cache event batch over ZMQ, defaults to `0s`
- `kv-event-drop-rate`: probability `[0, 1]` of skipping a live ZMQ PUB send for a KV-cache event batch while still advancing its sequence number (seeded by `--seed`), defaults to `0`
- `use-vllm-map-event-format`: when `true`, encodes KV cache events as msgpack maps with named fields, matching the format introduced in vLLM PR #42892. When `false` (the default), events are encoded as positional msgpack arrays (legacy format). Use `true` when the event consumer is the llm-d `VLLMAdapter` parsing the new named-field schema.
- `kv-events-replay-endpoint`: ZMQ ROUTER address to bind for receiving KV events replay requests. Empty (default) disables the replay listener. Example: `tcp://*:5558`. A client that stops draining its socket without closing the connection stalls replay for every other connected client too, not just its own — see [KV events replay](kv-cache.md#kv-events-replay).
- `kv-events-replay-queue-size`: the max number of event batches held in the replay queue; oldest dropped when full. Defaults to 1024.
- `kv-events-config`: the KV-event publisher settings as one JSON object, as vLLM takes them in its own `--kv-events-config`. `endpoint`, `topic`, `replay_endpoint` and `buffer_steps` set `zmq-endpoint`, `zmq-topic`, `kv-events-replay-endpoint` and `kv-events-replay-queue-size`; a field left out takes vLLM's default (`tcp://*:5557`, an empty topic, no replay endpoint, `10000`), and an empty `topic` keeps the default topic described above. Events are published only when `enable_kv_cache_events` is `true`; `publisher` then defaults to `zmq`, and `"publisher": "null"` publishes nothing. `hwm` and `max_queue_size` are accepted and have no effect; any other field is rejected. In a YAML config file, `kv-events-config` is a top-level key whose value is the JSON string or the same fields as a mapping; it replaces the file's values of the four settings, and an explicit flag for one of them still overrides it. Example: `--kv-events-config '{"enable_kv_cache_events": true, "endpoint": "tcp://*:5557", "topic": "kv@10.0.0.1:8000@my-model"}'`. The SGLang engine takes SGLang's fields instead; see [SGLang support](engine-backends.md#sglang-support-experimental).

> **Deprecated:** `zmq-endpoint`, `zmq-topic`, `kv-events-replay-endpoint` and `kv-events-replay-queue-size` are kept for backward compatibility; use `kv-events-config` instead. Setting any of them logs a warning at startup.

#### Fake metrics
- `fake-metrics`: represents a predefined set of metrics to be sent to Prometheus as a substitute for the real metrics. When specified, only these fake metrics will be reported — real metrics and fake metrics will never be reported together. The set may include values for:
    - `running-requests` - can be either a fixed number or a generator function that produces fake metric values over time, using the parameters start, end, and period. Supported functions are:
      - oscillate: Generates a smooth sine-wave between start and end over each period.
      - ramp: Interpolates linearly from start to end over one period and then stays at end.
      - rampreset: Interpolates linearly from start to end over each period, then jumps back to start and repeats.
      - squarewave: Alternates between start and end, staying at each level for half of the period.

      The configuration format is: fun:start:end:period, for example: ramp:10:0:5s or oscillate:0:10:5s.

    - `waiting-requests` - similar to `running-requests`.
    - `kv-cache-usage` - similar to `running-requests`.
    - `loras` - an array containing LoRA information objects, each with the fields: `running` (a comma-separated list of LoRAs in use by running requests), `waiting` (a comma-separated list of LoRAs to be used by waiting requests), and `timestamp` (seconds since Jan 1 1970, the timestamp of this metric). If `loras` is omitted, `vllm:lora_requests_info` is not exposed.
    - Histogram arrays below may have at most one value per bucket (boundaries plus +Inf); longer arrays are rejected.
    - `ttft-buckets-values` - array of values for time-to-first-token buckets, each value in this array is a value for the corresponding bucket. Array may contain less values than number of buckets, all trailing missing values assumed as 0. Buckets upper boundaries are: 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0, +Inf.
    - `tpot-buckets-values` - array of values for time-per-output-token buckets, each value in this array is a value for the corresponding bucket. Array may contain less values than number of buckets, all trailing missing values assumed as 0. Buckets upper boundaries are: 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, +Inf.
    - `e2erl-buckets-values` - array of values for e2e request latency buckets, each value in this array is a value for the corresponding bucket. Array may contain less values than number of buckets, all trailing missing values assumed as 0. Buckets upper boundaries are: 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 
    960.0, 1920.0, 7680.0, +Inf.
    - `queue-time-buckets-values` - array of values for request queue time buckets, each value in this array is a value for the corresponding bucket. Array may contain less values than number of buckets, all trailing missing values assumed as 0. Buckets upper boundaries are: 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 
    960.0, 1920.0, 7680.0, +Inf.
    - `inf-time-buckets-values` - array of values for request inference time buckets, each value in this array is a value for the corresponding bucket. Array may contain less values than number of buckets, all trailing missing values assumed as 0. Buckets upper boundaries are: 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 
    960.0, 1920.0, 7680.0, +Inf.
    - `prefill-time-buckets-values` -  array of values for request prefill time buckets, each value in this array is a value for the corresponding bucket. Array may contain less values than number of buckets, all trailing missing values assumed as 0. Buckets upper boundaries are: 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 
    960.0, 1920.0, 7680.0, +Inf.
    - `decode-time-buckets-values` - array of values for request decode time buckets, each value in this array is a value for the corresponding bucket. Array may contain less values than number of buckets, all trailing missing values assumed as 0. Buckets upper boundaries are: 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 
    960.0, 1920.0, 7680.0, +Inf.
    - `request-prompt-tokens` - array of values for prompt-length buckets
    - `request-generation-tokens` - array of values for generation-length buckets
    - `request-max-generation-tokens` - array of values for request_max_num_generation_tokens buckets
    - `request-params-max-tokens` - array of values for  max_tokens parameter buckets

      Boundaries of these four token histograms are 1, 2 and 5 times powers of ten up to `max-model-len`, plus +Inf.
    - `request-success-total` - number of successful requests per finish reason, key: finish-reason (stop, length, etc.).
    - `total-prompt-tokens` - initial value for the `vllm:prompt_tokens_total` counter (total number of prompt tokens processed).
    - `total-generation-tokens` - initial value for the `vllm:generation_tokens_total` counter (total number of generated tokens).
    - `prefix-cache-hits` - initial value for the `vllm:prefix_cache_hits_total` counter (in tokens).
    - `prefix-cache-queries` - initial value for the `vllm:prefix_cache_queries_total` counter (in tokens).
    - `external-prefix-cache-hits` - initial value for the `vllm:external_prefix_cache_hits_total` counter (in tokens).
    - `external-prefix-cache-queries` - initial value for the `vllm:external_prefix_cache_queries_total` counter (in tokens).
    - `prompt-tokens-by-source` - number of prompt tokens per source for the `vllm:prompt_tokens_by_source_total` counter, key: source (`local_compute`, `local_cache_hit`, `external_kv_transfer`). A source left out is reported as 0.
    - `prompt-tokens-cached` - initial value for the `vllm:prompt_tokens_cached_total` counter (in tokens).
    - `num-preemptions` - initial value for the `vllm:num_preemptions_total` counter.
    <br>
    **Example:**<br>
      --fake-metrics '{"running-requests":"oscillate:0:10:5s","waiting-requests":30,"kv-cache-usage":0.4,"loras":[{"running":"lora4,lora2","waiting":"lora3","timestamp":1257894567},{"running":"lora4,lora3","waiting":"","timestamp":1257894569}]}'
- `fake-metrics-refresh-interval`	- defines how often function-based fake metrics are recalculated, the default value is 100ms.

Fake metric values can also be updated at runtime via [`POST /admin/config`](api.md#adminconfig) with a `fake-metrics` field — the body is a partial update, so only the specified metrics are changed and metrics omitted from the request remain unchanged. Absent fields and fields explicitly set to `null` are equivalent and leave the existing value alone; to clear a slice- or map-valued metric send `[]` or `{}` respectively. For a labeled metric that is specified in the update, such as `request-success-total`, `prompt-tokens-by-source`, `loras`, or an SGLang metric split by `is_streaming`, the new value replaces the old one as a whole: label values not included in it are removed from both `/metrics` and `GET /admin/config`, except that `request-success-total` reports the finish reasons it always carries as 0, and `prompt-tokens-by-source` its three sources. Scalar metrics cannot be cleared via partial update. A fixed numeric update replaces a generator function for the specified scalar metric. If the simulator was started without `--fake-metrics`, the first non-null `fake-metrics` update also enables fake mode for that process (useful for per-pod load shaping when replicas share one Deployment); omitted gauges may keep their last real values until a later update sets them.

#### Request tracing

- `otlp-traces-endpoint`: OTLP/gRPC endpoint to export a trace span of each finished request to, for example `http://localhost:4317`, optional, empty by default, which disables tracing. See the [Request Tracing Guide](tracing.md).

#### Ignored parameters
The following command line parameters are ignored by the simulator:
- `mm-processor-kwargs` - arguments to be forwarded to the model's processor for multi-modal data, ignored
- `ec-transfer-config` - configuration for distributed EC cache transfer, ignored
- `enforce-eager`, `no-enforce-eager` - controls whether PyTorch eager mode is always enforced, ignored
- `enable-prefix-caching`, `no-enable-prefix-caching` - enable or disable prefix caching, ignored, behaves as enable-prefix-caching=true
- `collect-detailed-traces` - modules to collect detailed traces for, ignored
- `tensor-parallel-size` - number of tensor parallel replicas, ignored

### SGLang

Its names for the three settings each engine names itself are listed under
[Settings each engine names itself](#settings-each-engine-names-itself).

#### Metrics

- `enable-metrics`: serves the Prometheus `/metrics` route, optional, default is off. SGLang's own
  `--enable-metrics` is opt-in the same way, and without it nothing is mounted at `/metrics`, so a
  scrape of a simulator started without this flag gets a 404 rather than an empty body. The vLLM engine
  exports its metrics unconditionally and spells no flag for the setting. See [Metrics](metrics.md#sglang)
  for what is reported once it is on.

SGLang's other metrics flags are not accepted: `--enable-mfu-metrics` and `--enable-metrics-for-all-schedulers`
describe a runtime and a device topology the simulator does not model, and `--extra-metric-labels`
together with the `--bucket-*` boundary overrides are listed under [Metrics](metrics.md#sglang) as
deliberately absent.

#### Fake metrics

- `running-requests` - `sglang:num_running_reqs`. A fixed number or a generator function, in the same
  `fun:start:end:period` form the [vLLM section](#fake-metrics) describes.
- `queue-requests` - `sglang:num_queue_reqs`, same shape.
- `token-usage` - `sglang:token_usage`, same shape, between 0 and 1. The absolute token counts beside it,
  `sglang:num_used_tokens`, `sglang:kv_used_tokens` and `sglang:kv_available_tokens`, are derived from it
  and the cache's configured capacity.
- `total-prompt-tokens`, `total-generation-tokens`, `num-requests-total` - `sglang:prompt_tokens_total`,
  `sglang:generation_tokens_total` and `sglang:num_requests_total`. SGLang labels these by
  `is_streaming`, so each takes both series as an object with the keys `streaming` and `non-streaming`.
  Either key may be omitted, which leaves that series absent from a scrape rather than reporting a zero.
- `cached-tokens`, `queried-tokens` - the prefix cache's cumulative tallies, in tokens. The first is
  reported as `sglang:cached_tokens_total`, and the two together as `sglang:cache_hit_rate`, so they must
  be specified together and the first may not exceed the second.

Each histogram takes an array of bucket sample counts, in bucket order. The array may be shorter than the
number of buckets, which leaves the trailing ones empty, and may not be longer. Every sample is observed
at its bucket's upper boundary, so the histogram's `_sum` follows from which buckets are filled rather
than being configurable on its own. The three SGLang labels by `is_streaming` take one array per series,
under the same `streaming` / `non-streaming` keys as the counters:

- `ttft-buckets-values` - `sglang:time_to_first_token_seconds`, split.
- `request-tpot-buckets-values` - `sglang:request_time_per_output_token_seconds`, split.
- `e2erl-buckets-values` - `sglang:e2e_request_latency_seconds`, split.
- `itl-buckets-values` - `sglang:inter_token_latency_seconds`.
- `queue-time-buckets-values` - `sglang:queue_time_seconds`.
- `prompt-tokens-buckets-values` - `sglang:prompt_tokens_histogram`.
- `uncached-prompt-tokens-buckets-values` - `sglang:uncached_prompt_tokens_histogram`.
- `generation-tokens-buckets-values` - `sglang:generation_tokens_histogram`.

The bucket boundaries are SGLang's own defaults, listed in [Metrics](metrics.md#sglang); the simulator
does not accept the `--bucket-*` flags that override them. Unlike the vLLM engine, no token total is
derived from a histogram: SGLang splits `prompt_tokens_total` by `is_streaming` but reports
`prompt_tokens_histogram` without the label, so the totals are set on their own.

The gauges describing the configuration are not fakeable and keep their real values: `sglang:context_len`,
`sglang:page_size`, `sglang:num_pages` and `sglang:max_total_num_tokens`.

**Example:**<br>
```
--fake-metrics '{"running-requests":"oscillate:0:10:5s","queue-requests":30,"token-usage":0.4,"cached-tokens":2000,"queried-tokens":8000,"num-requests-total":{"streaming":412,"non-streaming":1038},"queue-time-buckets-values":[0,2,3],"ttft-buckets-values":{"streaming":[5,3,2],"non-streaming":[0,0,1,4,10]}}'
```

#### KV cache

- `enable-kvcache`: as under vLLM.
- `page-size`: the block size of the simulated KV cache, which vLLM calls `block-size`; 1 or more, default 1,
  as in SGLang. The cache holds 16384 pages, so 16384 tokens at the default page size.

In a YAML config file both keys stay top-level. This engine has no flag yet for the rest of the KV-cache
settings, which keep their defaults, so it does not accept a nested `kvcache:` block: startup fails naming it.

#### Request tracing

- `enable-trace`: exports a trace span of each finished request, optional, default is off. See the [Request Tracing Guide](tracing.md).
- `otlp-traces-endpoint`: OTLP/gRPC endpoint to export the spans to, optional, default is `localhost:4317`. It has no effect without `enable-trace`.

#### Request header overrides

- `enable-request-header-overrides`: lets the `x-override-routed-dp-rank` header replace `routed_dp_rank` on
  [`/generate`](http-endpoints.md#sglang-generate), optional, default is off. SGLang has no such flag and reads
  only the `SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES` [environment variable](#sglang-1).

#### Other settings

None of the other vLLM settings above are available under this engine, which simulates the
engine-neutral surface only.

Every other setting SGLang spells the way the core does, including `model`, which SGLang accepts as an
alias of its own `--model-path`, and `data-parallel-size`, an alias of its `--dp-size`. `seed` and
`max-request-body-size-mb` have no SGLang counterpart and are the simulator's own.

# Environment variables

## Available with every engine
- `SIM_ENGINE`: when non-empty and **`--engine` is not passed on the command line**, selects the engine and overrides the `engine` value from the YAML file (if any) and the default. If you pass `--engine`, it always wins. See [Engines](engine-backends.md).
- `SIM_MODEL`: when non-empty and **the model is not passed on the command line** (neither `--model` nor positionally), sets the model name. In that case it overrides the `model` value from the YAML file (if any) and the default. If you pass the model on the command line, it always wins. Useful in Kubernetes when the same image arguments are reused and the model name comes from the pod environment.
- `POD_NAME`: the simulator pod name. If defined, the response will contain the HTTP header `x-inference-pod` with this value, and the HTTP header `x-inference-port` with the port that the request was received on 
- `POD_NAMESPACE`: the simulator pod namespace. If defined, the response will contain the HTTP header `x-inference-namespace` with this value
- `POD_IP`: the simulator pod IP address. Used together with the serving port (`--port`) to build the kv-events topic `kv@<ip>:<port>@<model>` (see [KV cache](kv-cache.md#topic-format)).
Example of definition in yaml: 
  ```yaml
  env:
    - name: POD_IP
      valueFrom:
        fieldRef:
          fieldPath: status.podIP
  ```
- `OTEL_*`: the OpenTelemetry settings of [request tracing](tracing.md#environment-variables).

### Strict request validation

Enable strict request validation without any additional files:

```sh
llm-d-inference-sim --strict
```

The vLLM engine compiles its embedded schemas once at startup and validates requests
when received, before tokenization or generation. The embedded schemas are pinned to
vLLM 0.21.0. Set `VLLM_MAX_N_SEQUENCES` and `VLLM_MAX_COMPLETION_PROMPTS` to match the
limits of the simulated server (defaults: 16384 sequences and 1024 prompts).

Strict validation covers request structure, sampling ranges and cross-field rules.
Schema defaults are used for validation only. The generic request and context checks
remain shared with lenient mode. Model-dependent checks such as vocabulary limits,
logprob capacity and structured-output backend compilation require the actual model
configuration and are not inferred by strict mode. The full
[validation audit and snapshot regeneration instructions](../pkg/engine/vllm/schema/README.md)
describe the covered fields, exact-message scope and tokenization-dependent limits.

With `strict` disabled, no schema is loaded and request parsing retains its lenient
behavior. Strict validation applies only to the two completion endpoints.
## Engine-owned

### vLLM

- `PYTHONHASHSEED`: when **`--hash-seed` is not passed on the command line**, a non-empty value supplies the hash seed and overrides `hash-seed` from the YAML file (if any) and the default. If you pass `--hash-seed`, it always wins. Matches common Python hash randomization behavior.
- `VLLM_SERVER_DEV_MODE`: when set to `1`, enables vLLM development mode. Currently used as an additional gate for the `/sleep` endpoint: even with `--enable-sleep-mode`, `/sleep` is a no-op unless `VLLM_SERVER_DEV_MODE=1` is set in the simulator's environment.

### SGLang

- `SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES`: when **`--enable-request-header-overrides` is not passed on the command line**, a non-empty value sets it and overrides the YAML file (if any) and the default. As in SGLang, `true`, `1`, `yes`, `y` and `on` enable it, `false`, `0`, `no`, `n` and `off` disable it, in any case, and any other value is an error, which stops the simulator at startup.
