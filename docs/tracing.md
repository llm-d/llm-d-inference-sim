# Request Tracing

With `--otlp-traces-endpoint`, the simulator exports OpenTelemetry trace spans the way vLLM does: one
`llm_request` span of kind `SERVER` for every finished request, over OTLP/gRPC. Tracing is off without the
flag. Only the `vllm` engine has it.

```bash
llm-d-inference-sim --model my_model --otlp-traces-endpoint http://localhost:4317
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
| `gen_ai.latency.time_in_queue` | Time in the waiting queue, 0 for a request that a free worker took right away |
| `gen_ai.latency.time_to_first_token` | Time from arrival to the first token, including the time in the queue |
| `gen_ai.latency.time_in_model_prefill` | Time from the start of processing to the first token |
| `gen_ai.latency.time_in_model_decode` | Time from the first token to the end of the request |
| `gen_ai.latency.time_in_model_inference` | Prefill plus decode |
| `gen_ai.latency.e2e` | Time from arrival to the end of the request |

A request that ends with the `cache_threshold` finish reason has no first token, so its span has no
`time_to_first_token`, `time_in_model_prefill` or `time_in_model_decode`.

## Which requests get a span

Chat and text completions, responses, messages, `/inference/v1/generate`, the Decision APIs and gRPC
`Generate`. A request with several choices, prompts or questions gets one span for each, all with the same
`gen_ai.request.id`. A request that is rejected, fails or is aborted gets none.

## Differences from vLLM

The simulator leaves out the sampling parameters (`gen_ai.request.temperature`, `gen_ai.request.top_p`,
`gen_ai.request.max_tokens` and `gen_ai.request.n`), the spans of embedding requests and the spans of vLLM's
own startup, such as model loading. It exports over gRPC only and does not read
`OTEL_EXPORTER_OTLP_TRACES_PROTOCOL`.

In `gen_ai.request.id`, vLLM also has the endpoint's prefix, such as `chatcmpl-`, and for text completions the
prompt's index.

## Environment variables

- `OTEL_SERVICE_NAME`: the service name of the spans.
- `OTEL_TRACES_SAMPLER` and `OTEL_TRACES_SAMPLER_ARG`: which requests are exported, for example
  `parentbased_traceidratio` and `0.1`.
- `OTEL_BSP_MAX_QUEUE_SIZE`: how many finished spans can wait for the collector, 2048 by default. Further
  spans are dropped without a log message, so raise it for load tests.
