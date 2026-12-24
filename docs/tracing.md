# Request Tracing

The simulator can export an OpenTelemetry trace span for every finished request over OTLP/gRPC, the way the
simulated engine does. Tracing is off by default.

| | vLLM | SGLang |
|---|---|---|
| Enabled by | `--otlp-traces-endpoint` | `--enable-trace` |
| Endpoint | `--otlp-traces-endpoint` | `--otlp-traces-endpoint`, `localhost:4317` by default |
| Span name | `llm_request` | ` Req 0a1b2c3d`: a space, `Req`, and the first 8 characters of the request ID, or of what follows its last underscore |
| Span kind | `SERVER` | `INTERNAL` |

```bash
llm-d-inference-sim --model my_model --otlp-traces-endpoint http://localhost:4317
llm-d-inference-sim --engine sglang --model my_model --enable-trace --otlp-traces-endpoint localhost:4317
```

The connection is unencrypted unless the endpoint starts with `https://`. An endpoint without a scheme, such
as `localhost:4317`, is accepted too.

## Joining the caller's trace

An HTTP request that carries the W3C `traceparent` header gets a span in the caller's trace, as a child of the
caller's span, and `tracestate` is passed on. Any other request starts a trace of its own. So does every gRPC
`Generate` call: the simulator does not read a trace context from gRPC metadata.

By default a request is exported when its caller sampled it or when it carries no trace context.

## Span attributes

The span starts when the request arrives and ends when the request finishes. Durations are in seconds.

| Attribute | Value |
|---|---|
| `gen_ai.request.id` | The request ID |
| `gen_ai.usage.prompt_tokens` | Number of prompt tokens |
| `gen_ai.usage.completion_tokens` | Number of generated tokens |
| `gen_ai.latency.time_in_queue` | vLLM only. Time in the waiting queue, 0 for a request that a free worker took right away |
| `gen_ai.latency.time_to_first_token` | Time from arrival to the first token, including the time in the queue |
| `gen_ai.latency.time_in_model_prefill` | Time from the start of processing to the first token. Under SGLang it includes the time in the queue |
| `gen_ai.latency.time_in_model_decode` | Time from the first token to the end of the request |
| `gen_ai.latency.time_in_model_inference` | Prefill plus decode |
| `gen_ai.latency.e2e` | Time from arrival to the end of the request |
| `gen_ai.usage.input_tokens` | SGLang only. Same as `gen_ai.usage.prompt_tokens` |
| `gen_ai.usage.output_tokens` | SGLang only. Same as `gen_ai.usage.completion_tokens` |
| `gen_ai.provider.name` | SGLang only. `sglang` |

A request that ends with the `cache_threshold` finish reason has no first token, so its span has no
`time_to_first_token`, `time_in_model_prefill` or `time_in_model_decode`.

## Which requests get a span

Chat and text completions, responses, messages, the Decision APIs and, under vLLM, `/inference/v1/generate` and
gRPC `Generate`. A request with several choices, prompts or questions gets one span for each, all with the same
`gen_ai.request.id`. A request that is rejected, fails or is aborted gets none.

## Differences from the engines

The simulator leaves out the sampling parameters (`gen_ai.request.temperature`, `gen_ai.request.top_p`,
`gen_ai.request.max_tokens` and `gen_ai.request.n`) and the spans of embedding requests. It exports over gRPC
only and does not read `OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`.

### vLLM

The spans of vLLM's own startup, such as model loading, are left out too. In `gen_ai.request.id`, vLLM also has
the endpoint's prefix, such as `chatcmpl-`, and for text completions the prompt's index.

### SGLang

Only SGLang's root span of a request is exported, not the child spans of its stages. `rid`, `module`,
`bootstrap_room`, `gen_ai.request.top_k`, the cached token counts, `gen_ai.response.model` and
`gen_ai.response.finish_reasons` are left out too, and so are the `--trace-modules` and `--otlp-service-name`
flags.

SGLang gives every choice and prompt a `gen_ai.request.id` of its own. It also exports a span for an aborted
request and, when `n` is above 1, one for the original request and one for the prefix warm-up of each prompt.

## Environment variables

- `OTEL_SERVICE_NAME`: the service name of the spans, `sglang` by default under SGLang.
- `OTEL_TRACES_SAMPLER` and `OTEL_TRACES_SAMPLER_ARG`: which requests are exported, for example
  `parentbased_traceidratio` and `0.1`.
- `OTEL_BSP_MAX_QUEUE_SIZE`: how many finished spans can wait for the collector, 2048 by default. Further
  spans are dropped without a log message, so raise it for load tests.
