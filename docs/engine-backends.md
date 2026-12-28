# Engines

The simulator separates behavior that every inference engine shares from behavior an engine puts its own
name on. If a client could tell one engine from another by it, it is engine-specific, everything else is
the simulator core. That boundary is the `engine.Engine` interface in
[pkg/engine/engine.go](../pkg/engine/engine.go). Two engines are registered: `vllm`, in
[pkg/engine/vllm/](../pkg/engine/vllm/), and `sglang`, in [pkg/engine/sglang/](../pkg/engine/sglang/), whose
support is experimental; see [SGLang support (experimental)](#sglang-support-experimental).

## Selecting an engine

The `engine` setting selects which one runs: see [Configuration](configuration.md#general) for the flag and
[Configuration precedence](configuration.md#configuration-precedence) for how the flag, `SIM_ENGINE`, and
a YAML value rank against each other.

`common.ResolveEngineName` resolves the name before configuration parsing begins, because the chosen
engine registers its own flags and validates its own fields as part of that parse. `engine.Select` then
maps the name to an implementation, rejecting one that is not registered.

## SGLang support (experimental)

SGLang support is experimental and incomplete. It is not ready for production use. The simulator
supports the OpenAI-compatible endpoints, the latency model, and dataset-backed response generation,
with `owned_by` reported as `sglang`. It also serves [`/generate`](http-endpoints.md#sglang-generate),
[`/v1/systemone`](http-endpoints.md#sglang-system-one) and [`/v1/decisions`](http-endpoints.md#sglang-decisions).
`--enable-metrics` turns on the [`sglang:`-prefixed metrics](metrics.md#sglang), and `--enable-trace`
turns on the [request trace span](tracing.md).

It has no gRPC service or LoRA adapters. It rejects configuration files that request either feature
and does not register the corresponding flags.

Its KV cache takes `--page-size` for the block size and publishes events in SGLang's format. Its publisher
takes `--kv-events-config` (or a `kv-events-config` config file key) with SGLang's fields and defaults: events
go out only with `"publisher": "zmq"`, `format` can only be `default`, and `bind`, if set, must match what the
endpoint does. As in vLLM mode, the simulator binds when the endpoint contains `*` or `::`, or starts with
`ipc://` or `inproc://`, and dials otherwise. SGLang also binds on `0.0.0.0`; here `tcp://0.0.0.0:5557` dials,
so use `tcp://*:5557` to bind. See [`kv-events-config`](configuration.md#kv-cache) for the fields. Without it the
publisher keeps vLLM mode's defaults. The other KV-cache settings have no SGLang flag yet and keep their defaults.

It does not serve the render endpoints (`/v1/completions/render`, `/v1/chat/completions/render`,
`/v1/responses/render`, `/v1/messages/render`) or the derender endpoints (`/v1/completions/derender`,
`/v1/chat/completions/derender`), which SGLang does not have. `/tokenize` and `/v1/messages/count_tokens`
are served.

`/v1/embeddings` rejects an input over SGLang's input length limit, as SGLang does without
`--allow-auto-truncate`, which is not simulated.

The experimental SGLang backend also applies strict request validation when `--strict` or
`strict: true` is set. Its `NewRequestValidator` hook compiles SGLang's embedded request
schemas and enforces SGLang-specific semantic rules on `/v1/chat/completions`, `/v1/completions`,
`/v1/embeddings`, `/tokenize`, `/v1/messages`, `/v1/messages/count_tokens`, and `/v1/responses`.

Every completion choice carries SGLang's `matched_stop` field, naming which `stop` string or
`stop_token_ids` entry ended generation. It is always `null` today: matching a stop condition requires
`stop`/`stop_token_ids` request handling, which neither engine implements yet. This gap is expected to
close as SGLang support matures, not a permanent design boundary the way the vLLM/SGLang split in
[What an engine owns](#what-an-engine-owns) is.


## What an engine owns

| Hook | Owns | vLLM implementation |
| --- | --- | --- |
| `Name` | The engine's identifier, also reported as `owned_by` in `/v1/models` | [vllm.go](../pkg/engine/vllm/vllm.go) |
| `ApplyDefaults` | Default values of the configuration groups the engine owns | [defaults.go](../pkg/engine/vllm/defaults.go) |
| `BindFlags` | The engine's CLI flags, and unmarshaling its own YAML blocks out of the raw config tree | [flags.go](../pkg/engine/vllm/flags.go) |
| `ApplyEnv` | The engine's environment variables | [env.go](../pkg/engine/vllm/env.go) |
| `ValidateConfig` | Validation rules for the engine's own fields | [validate.go](../pkg/engine/vllm/validate.go) |
| `NewRequestValidator` | Strict request schemas and semantic validation rules | [strict_schema.go](../pkg/engine/vllm/strict_schema.go), [strict_validation.go](../pkg/engine/vllm/strict_validation.go) |
| `BindHTTP` | HTTP routes beyond the OpenAI-compatible set, including the render and derender endpoints | [transport.go](../pkg/engine/vllm/transport.go) |
| `BindGRPC` | The gRPC service, and whether the engine has one at all | [transport.go](../pkg/engine/vllm/transport.go) |
| `AcceptsEchoOnly` | Whether `/v1/completions` accepts `echo: true` with an explicit `max_tokens: 0` (vLLM: yes; SGLang: no) | [transport.go](../pkg/engine/vllm/transport.go) |
| `ErrorBody`, `StreamErrorBody` | How an error object is framed in a response body | [transport.go](../pkg/engine/vllm/transport.go) |
| `DecorateChatChoice`, `DecorateChatChunkChoice`, `DecorateTextChoice` | Fields a completion choice carries beyond the OpenAI-compatible core (SGLang adds `matched_stop`, and keeps `index` on non-streamed tool calls, which vLLM leaves out) | [transport.go](../pkg/engine/vllm/transport.go) |
| `ChatToolCallsFinishReason` | The `finish_reason` of a chat-completion choice that ends in tool calls (vLLM: `stop` when `tool_choice` names the function, `tool_calls` otherwise; SGLang: always `tool_calls`) | [transport.go](../pkg/engine/vllm/transport.go) |
| `KeepsCutNamedToolCall` | Whether a chat completion or `/v1/responses` response that is not streamed keeps a call to the function `tool_choice` names when the token limit cuts its arguments (vLLM: yes, with the arguments generated so far; SGLang: no) | [transport.go](../pkg/engine/vllm/transport.go) |
| `EmptyModelNotFound` | Whether an explicitly empty model name is treated as not found (vLLM: no; SGLang: only on `/v1/responses`) | [transport.go](../pkg/engine/vllm/transport.go) |
| `ReadsRequestIDHeader` | Whether a request takes its ID from `X-Request-Id` without `--enable-request-id-headers` (vLLM: yes, except on `/v1/responses`; SGLang: no) | [transport.go](../pkg/engine/vllm/transport.go) |
| `DataParallelRankRoutes`, `DataParallelRank` | With `--data-parallel-single-port`, the routes on which a request can name its rank, and how the rank is read from the request (vLLM: `x-data-parallel-rank`; SGLang: the same header on its OpenAI routes, `routed_dp_rank` or `x-override-routed-dp-rank` on `/generate`) | [transport.go](../pkg/engine/vllm/transport.go) |
| `ChatReasoningUsage` | Whether a chat-completion usage carries the reasoning-token count on its own (SGLang: always; vLLM: only with `--enable-reasoning-parser`) | [transport.go](../pkg/engine/vllm/transport.go) |
| `ChatReturnTokenIDs` | Whether a chat completion carries the prompt and output token ids when the request sets `return_token_ids` (vLLM: yes. SGLang: no; SGLang places them per choice as `prompt_token_ids` and `response_token_ids`, and only without streaming, which is not modeled, so the field has no effect on SGLang chat. Text completions carry the ids on every engine) | [transport.go](../pkg/engine/vllm/transport.go) |
| `ForwardedPromptTokenIDs` | Whether, under the configuration, a chat completion that carries `kv_transfer_params.prompt_token_ids` uses them as its prompt instead of rendering its messages (vLLM: only with `--enable-prompt-token-ids`, and not in the cases listed under the endpoint in [http-endpoints.md](http-endpoints.md); SGLang: no, its chat completions have no `kv_transfer_params`) | [transport.go](../pkg/engine/vllm/transport.go) |
| `DecorateMessagesCountTokens` | Fields a `/v1/messages/count_tokens` response carries beyond `input_tokens` (vLLM adds `context_management`; SGLang adds none) | [transport.go](../pkg/engine/vllm/transport.go) |
| `DecorateTokenizeResponse` | Fields a `/tokenize` response carries beyond `count`, `tokens` and `max_model_len` (vLLM adds `token_strs` when `return_token_strs` is set; SGLang adds none) | [transport.go](../pkg/engine/vllm/transport.go) |
| `DecorateMessagesDeltaUsage` | Fields the usage of a streamed `/v1/messages` `message_delta` event carries beyond `output_tokens` (vLLM adds the input fields of the full usage; SGLang adds none) | [transport.go](../pkg/engine/vllm/transport.go) |
| `QueuesKVTransfer` | Whether a request waits in the waiting queue, rather than on a worker, while its KV blocks arrive from a remote prefill (vLLM: yes; SGLang: no, it keeps such a request in a queue that `sglang:num_queue_reqs` does not count) | [transport.go](../pkg/engine/vllm/transport.go) |
| `NewMetricsAdapter` | Prometheus metric names, labels, and the fake-metrics schema | [metrics.go](../pkg/engine/vllm/metrics.go), [fakemetrics.go](../pkg/engine/vllm/fakemetrics.go), [sglang/fakemetrics.go](../pkg/engine/sglang/fakemetrics.go) |
| `NewRequestTracer` | The trace span of a finished request and the setting that enables it (vLLM: `llm_request`, with `--otlp-traces-endpoint`; SGLang: its root span, with `--enable-trace`) | [tracing.go](../pkg/engine/vllm/tracing.go), [sglang/tracing.go](../pkg/engine/sglang/tracing.go) |
| `NewKVEventEncoder` | The wire format of a single KV-cache event | [kvevents.go](../pkg/engine/vllm/kvevents.go) |
| `EmbeddingInputLimit` | The engine's own `/v1/embeddings` parameters, how many tokens of each input are embedded, and the rejection of an input (vLLM applies `truncate_prompt_tokens` and then rejects an input longer than the context window; SGLang rejects an input over its input length limit) | [embeddings.go](../pkg/engine/vllm/embeddings.go), [sglang/embeddings.go](../pkg/engine/sglang/embeddings.go) |

A `Configuration` group can be engine-owned even though the struct lives in `pkg/common`: `lora` and
`kvcache` are declared there so the core can read them, but their defaults, flag names, YAML keys, and
validation rules all come from the engine, and `pkg/common` holds no defaults for them. `fake-metrics`
goes further: `Configuration.FakeMetrics` is an interface, so the engine supplies the concrete type as
well, since the set of fakeable fields mirrors its own real metrics.

What an adapter does *not* own is the plumbing between its event handlers and its Prometheus
collectors: the channel payload shapes, the generator ticker behind function-valued fake metrics, and
the bucket replay a histogram reset performs are the same for every engine and live in
[pkg/metrics](../pkg/metrics). A payload whose variants carry engine-specific labels stays with its
engine, which is why vLLM keeps its LoRA and finish-reason payloads and SGLang its `is_streaming` one.

A single `Configuration` field can be engine-named the same way, for a setting the engines disagree on the
name of. `MaxModelLen`, `MaxNumSeqs` and `MaxWaitingQueueLength` are tagged `yaml:"-"` and have no core
flag: the core keeps the field, its default and its validation, and each engine's `BindFlags` registers
its own flag for the field and claims its own config-file key (`common.ClaimYAMLInt`). Every engine
declares all three, so neither engine's names are the ones the other deviates from, and a name one engine
does not declare reaches no field: the flag is unknown, and the config key is unclaimed and reported like
any other. `common.DeclareConfigIntField` does the three jobs one such field needs — claim the key, register
the flag, record the name — and the recorded name is what `/admin/config` and the startup log report the
field as, so no reader is shown a name the running engine does not take.

## What stays engine-neutral

An engine inherits these rather than reimplementing them. They are the parts most likely to be mistaken
for engine-specific:

- The OpenAI-compatible endpoints and every HTTP handler body. `BindHTTP` chooses which routes exist, the
  handlers themselves are shared and live in `pkg/communication`.
- The worker queue, latency model, dataset-backed response generation, and the tokenizer.
- The KV-event topic (`kv@<ip>:<port>@<model>`), batch envelope, ZMQ framing, and the publisher. The seam
  sits at the individual event, which is why `EventEncoder` encodes one event rather than a whole batch.
  See [KV cache](kv-cache.md).
- Block-cache accounting: eviction order, reference counting, and per-model block keys.


## Startup order

The order matters because each step's output is the next step's input. `main` resolves the engine, then:

1. `common.ParseCommandParamsAndLoadConfig`:
   1. `NewConfig` sets the common defaults and leaves the engine-owned groups zero-valued.
   2. `ApplyDefaults` fills those groups in.
   3. A `--config` file is loaded, overwriting defaults and yielding the raw YAML tree.
   4. Common flags are registered, then `BindFlags` registers the engine's own and claims the keys of the
      fields it names, the raw tree in hand. Each flag defaults to the value the config already holds, so
      an unset flag preserves the YAML value and a set flag wins.
   5. Any top-level YAML key still unclaimed is reported as unrecognized. The engine claims its own
      groups by deleting them from the raw tree as it reads them, so an engine that does not implement
      a feature gets the rejection for free and never names another engine's keys. Another engine's name
      for an engine-named field is unclaimed too, so a file written for a different engine is reported
      the same way.
   6. `f.Parse` reads the command line.
   7. Common environment variables are applied, then `ApplyEnv`. It receives `f.Changed` so an environment
      variable can act as a fallback for an unset flag rather than an override of a set one.
   8. `Configuration.validate` checks the common fields, then `ValidateConfig` checks the engine's.
2. `simulator.Start` builds each rank's `SimContext`, which calls `NewMetricsAdapter` to wire the metrics
   bus and `NewRequestTracer` to get the engine's tracer, if it is enabled. When the KV cache is enabled
   and multi-modal encoder-only mode is not, it also calls `NewKVEventEncoder` to wire the block cache.
3. `Communication.Start` calls `NewRequestValidator` when strict validation is enabled. It consults
   `BindGRPC`, unless multi-modal encoder-only mode is enabled, and opens a gRPC listener only if it
   returns true. It then calls `BindHTTP` while building the HTTP router.


## How an error is framed

An error body's shape depends on the route as much as on the engine: both engines answer `/v1/messages` in
the Anthropic envelope and `/v1/responses` nested under an `error` key, because a client of either route is
an SDK whose typed error classes parse nothing else. So the route selects the family (`api.ErrorRoute`,
derived from the request path) and the engine fills it in (`ErrorBody`, `StreamErrorBody`).

| route family | vLLM | SGLang |
| --- | --- | --- |
| the OpenAI-shaped routes | `{"error": {message, type, param, code}}` | the same fields at the top level, next to `"object": "error"`, with the type of a `503` spelled `503` |
| `/v1/responses` | as above | nested, with every error type spelled `invalid_request_error` whatever the status |
| `/v1/messages` | `{"type": "error", "error": {type, message}}`, with the type mapped from the status to Anthropic's vocabulary (`invalid_request_error`, `not_found_error`, `overloaded_error`, ...; `api_error` for any other 5xx) | the same envelope, with the type mapped to Anthropic's own vocabulary (`invalid_request_error`, `rate_limit_error`, ...) and a 5xx message replaced by `Internal server error` |

A streaming frame is framed separately, since an engine need not frame one the way it frames a whole body:
SGLang wraps the OpenAI-shaped routes' frames under an `error` key, spells the type of a `503` there
`SERVICE_UNAVAILABLE`, and keeps the error's own type on `/v1/responses` where a whole body would not. The
SSE frame around it belongs to the route: the Messages API names the event (`event: error`) and ends the
stream with no terminator, where the other routes send a bare `data:` frame followed by `[DONE]`.

What an error body *says* is not engine-specific. The message wording and the `param` field are the
simulator's own, so SGLang's `The model 'x' does not exist` with `"param": "model"` reads as
``The model `x` does not exist.`` with a null param. The exception is a hook for a rule only its engine has, such as
`EmbeddingInputLimit`, which may return that engine's own message and `param`.


## Adding an engine

1. Create `pkg/engine/<name>/` implementing `engine.Engine`. The closest reference for each hook is the
   vLLM file in the table above.
2. Add one entry to the `registry` map in [pkg/engine/registry.go](../pkg/engine/registry.go). The registry
   holds a constructor, but `vllm.Engine` is an empty struct: per-run state belongs in the objects the
   factory hooks return, not on the engine itself.
3. Document the engine's own flags, environment variables, and metric names in
   [configuration.md](configuration.md) and [metrics.md](metrics.md), and extend the `engine` flag's
   description.
4. Add a test suite in `pkg/engine/<name>/` for the parts with an external contract: the KV-event encoder
   should be asserted against the wire format its consumers parse. In `pkg/tests`, a spec that exercises
   only the engine-neutral surface belongs in a container wrapped in `forEachEngine`, which runs it once
   per registered engine, so a new engine inherits that coverage. Every other spec names its own engine. Suites resolve the engine
   the same way `main` does, so setting `SIM_ENGINE` selects it for the specs that do not.
