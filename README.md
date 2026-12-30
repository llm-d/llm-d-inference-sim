[![Go Report Card](https://goreportcard.com/badge/github.com/llm-d/llm-d-inference-sim)](https://goreportcard.com/report/github.com/llm-d/llm-d-inference-sim)
[![License](https://img.shields.io/github/license/llm-d/llm-d-inference-sim)](/LICENSE)
[![Join Slack](https://img.shields.io/badge/Join_Slack-blue?logo=slack)](https://llm-d.slack.com/archives/C097SUE2HSL)
[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fllm-d%2Fllm-d-inference-sim.svg?type=shield)](https://app.fossa.com/projects/git%2Bgithub.com%2Fllm-d%2Fllm-d-inference-sim?ref=badge_shield)

# vLLM Simulator

`llm-d-inference-sim` is a lightweight, configurable, and real-time simulator designed to mimic the behavior of vLLM without the need for GPUs or running actual heavy models. It operates as a fully OpenAI-compliant server, allowing developers to test clients, schedulers, and infrastructure using realistic request-response cycles, token streaming, and latency patterns.

## Why is this required?

Running full LLM inference requires significant GPU resources and introduces non-deterministic latency, making it difficult to isolate infrastructure bugs or iterate quickly on control-plane logic. This simulator decouples development from heavy inference, offering a controlled environment to:

- **Accelerate Infrastructure Development**: Test routing, scheduling, and KV cache locality logic without waiting for slow, expensive GPU operations.
- **Ensure Deterministic Testing**: simulate precise token timing and latency to isolate performance regressions and bugs in a way that is impossible with non-deterministic real models.
- **Validate Observability**: Mirror vLLM’s Prometheus metrics to ensure monitoring and alerting systems are functioning correctly before deploying to production.
- **Test Advanced Features**: Safely develop complex logic such as LoRA adapter lifecycles (loading, unloading, and switching) and Disaggregated Prefill integrations.

## How it Works

The simulator is designed to act as a drop-in replacement for vLLM, sitting between your client/infrastructure and the void where the GPU usually resides. It processes requests through a configurable simulation engine that governs what is returned and when it is returned.

For detailed configuration definitions see the [Configuration Guide](docs/configuration.md)

### Modes of Operation
The simulator decides the content of the response based on two primary modes:

- **Echo Mode** (--mode echo): <br>
Acts as a loopback. The response content mirrors the input (e.g., the last user message in a chat request).
Useful for network throughput testing where content validity is irrelevant.
- **Random Mode** (--mode random): <br>
The default mode. Generates synthetic responses based on requested parameters (like max_tokens).
Utilizes probabilistic histograms to determine response length.
Content is sourced from either a set of pre-defined sentences or a custom dataset (see below).

### Dual Protocol Support
Natively supports both HTTP (OpenAI-compatible) and gRPC (vLLM-compatible) interfaces on the same port, allowing for versatile integration testing across different client architectures. 

For detailed API definitions see the [APIs Guide](docs/api.md).

### Response Generation & Datasets
In Random Mode, the simulator can generate content in two ways:

- **Predefined Text**: By default, it constructs responses by concatenating random sentences from a built-in list until the target token length is met.

- **Real Datasets**: If a dataset is provided (via --dataset-path or --dataset-url), the simulator attempts to match the hash of the incoming prompt to a conversation history in the database.
If a match is found, it returns the stored response.
If no match is found, it falls back to a random response from the dataset or predefined text.<br>
Supports downloading SQLite datasets directly from HuggingFace.

For response generation algorithms details see [Response Generation Guide](docs/response_generation.md).

### Latency Simulation
Unlike simple mock servers that just "sleep" for a fixed time, this simulator models the physics of LLM inference:

- **Time to first token**: Simulates the prefill phase latency, including configurable standard deviation (jitter) for realism.

- **Inter-token latency**: Simulates the decode phase, adding delays between every subsequent token generation.

- **Load Simulation**: The simulator automatically increases latency as the number of concurrent requests becomes higher.

- **Disaggregated Prefill (PD)**: Can simulate KV-cache transfer latency instead of standard TTFT when mimicking Prefill/Decode disaggregation architectures.

For a detailed explanation of how the simulator models inference time and what each latency parameter does, see [Latency Simulation](docs/latency-simulation.md). For suggested values for each parameter and ready-to-use YAML profiles, see [Latency Reference Tables and Profiles](docs/latency-profiles.md).

### Tokenization
The simulator offers flexible tokenization to balance accuracy vs. performance. The mode is selected by the `--render-url` flag:
* **HuggingFace Mode:** Activated when `--render-url` points to a running vLLM render service. Forwards tokenization requests to the external render service for exact accuracy matching real models.
* **Simulated Mode:** Activated when `--render-url` is not set. Uses a fast in-process regex tokenizer for maximum performance with zero startup overhead, even when `--model` names a real model.

For details, see the [Tokenization Guide](docs/tokenization.md).

### LoRA Management
Simulates the lifecycle (loading/unloading) of LoRA adapters without occupying actual memory. Reports LoRA related Prometheus metrics.

### KV Cache Simulation
Tracks simulated memory usage and publishes ZMQ events for cache block allocation and eviction.

### Prefill/Decode (P/D)
The configuration for P/D disaggregation deployment can be found in [manifests/disaggregation](manifests/disaggregation).

### Failure Injection
Can randomly inject specific errors (e.g., rate_limit, model_not_found) to test client resilience.

### Deployment Options
The simulator is designed to run either as a standalone binary or within a Kubernetes Pod (e.g., for testing with Kind).

### Observability
The simulator supports a subset of standard vLLM Prometheus metrics.<br>

For details see the [Metrics Guide](docs/metrics.md)

It can also export an OpenTelemetry trace span for every finished request, as vLLM and SGLang do. For details see the [Request Tracing Guide](docs/tracing.md)

## Working with docker image

### Use an existing image
If you do not wish to build the simulator from source, you can use the pre-built container images hosted on the GitHub Container Registry.

Image Repository: [ghcr.io/llm-d/llm-d-inference-sim](https://github.com/llm-d/llm-d-inference-sim/pkgs/container/llm-d-inference-sim)

1. Pull the Image
You can pull the latest version of the simulator directly via Docker (see [Releases](https://github.com/llm-d/llm-d-inference-sim/releases) for the latest tag), for example:

```Bash
docker pull ghcr.io/llm-d/llm-d-inference-sim:v1.1.0
```

2. Deployment via Kubernetes<br>
To deploy the simulator in a cluster, update your deployment manifest to point to the official image. An example configuration can be found in [manifests/deployment.yaml](manifests/deployment.yaml).

### Building
To build a Docker image of the vLLM Simulator, run:
```bash
make image-build
```
Please note that the default image tag is `ghcr.io/llm-d/llm-d-inference-sim:dev`. <br>

The following environment variables can be used to change the image tag
| Variable | Descriprtion| Default Value|
| --- | --- | --- |
| IMAGE_REGISTRY | Name of the repo | ghcr.io/llm-d |
| IMAGE_TAG_BASE | Image base name | \$(IMAGE_REGISTRY)/llm-d-inference-sim |
| SIM_TAG | Image tag | dev |
| IMG | The full image specification | \$(IMAGE_TAG_BASE):\$(SIM_TAG) |

## Standalone testing

### Building
To build the vLLM simulator to run locally as an executable, run:
```bash
make build
```

### Running

To run the vLLM simulator in a standalone test environment with a real model:

1. Start the vLLM render server (requires a container engine, e.g. Docker or Podman):
   ```bash
   docker run --rm -p 8082:8082 --entrypoint vllm \
     vllm/vllm-openai-cpu:v0.34.0 launch render Qwen/Qwen2.5-0.5B-Instruct --port=8082
   ```
   Alternatively, use the `run-render` Makefile target, which runs the same container via your configured container engine (Docker or Podman):
   ```bash
   make run-render MODEL_NAME=Qwen/Qwen2.5-0.5B-Instruct RENDER_PORT=8082
   ```
   Both `MODEL_NAME` and `RENDER_PORT` are optional and default to `TinyLlama/TinyLlama-1.1B-Chat-v1.0` and `8082` respectively.
   To send requests with `tools`, start the render service with the tool-calling options of the vLLM you are simulating, for example by appending `--enable-auto-tool-choice --tool-call-parser hermes` to the command above, or `RENDER_ARGS="--enable-auto-tool-choice --tool-call-parser hermes"` to `make run-render`. See [tokenization](docs/tokenization.md#huggingface-mode-real-models).
2. Start the simulator:
   ```bash
   ./bin/llm-d-inference-sim --model Qwen/Qwen2.5-0.5B-Instruct --port 8000 --render-url http://localhost:8082
   ```

**Note:** If you do not pass `--render-url`, the simulator uses the simulated tokenizer and no vLLM render server is required.

## Testing locally
### Prerequisites

Set these environment variables before running tests:

```bash
export TESTCONTAINERS_RYUK_DISABLED=true
export DOCKER_HOST="unix://${HOME}/.colima/default/docker.sock"
```
Note:

- `TESTCONTAINERS_RYUK_DISABLED=true` disables Testcontainers' resource cleanup daemon (recommended for local testing).

- `DOCKER_HOST` should point to your Docker socket:

| Provider                           | Docker Host Path |
|------------------------------------|------------------|
| **Colima** (macOS)                 | `unix://${HOME}/.colima/default/docker.sock` |
| **Docker Desktop** (macOS/Windows) | `unix:///var/run/docker.sock` |
| **Linux**                          | `unix:///var/run/docker.sock` (default, may omit `DOCKER_HOST`) |


Verify socket accessibility with docker info. Adjust DOCKER_HOST based on your Docker provider.

If your host uses `HF_ENDPOINT`, `HF_TOKEN`, or `HTTP(S)_PROXY`/`NO_PROXY` to reach HuggingFace, those variables are forwarded into the render container. The addresses they resolve to must be reachable from *inside* the container: a proxy bound to host `127.0.0.1` will not work; use `host.docker.internal` or the container-bridge IP instead.

### Running Tests
```bash
make test
```


## Testing on Kind

### Prerequisites

- `kind`, `kubectl`, and Docker or Podman
- `envsubst`, which is part of GNU gettext (on macOS: `brew install gettext`)

### Installation

`make dev-env-kind` deploys the image tag set by `SIM_TAG`, which defaults to `dev`.
The `dev` tag is not published, so build it locally first:
```bash
make image-build
make dev-env-kind
```
To use a published image instead, set `SIM_TAG` to a release tag:
```bash
SIM_TAG=v1.1.0 make dev-env-kind
```
Check [Makefile](Makefile) for environment variables to tune the process.
For example:
```bash
 KIND_CLUSTER_NAME=mytest SIM_TAG=dev make dev-env-kind
``` 

To verify the deployment is available, run:
```bash
kubectl get deployment vllm-sim
kubectl get service vllm-sim
```

Test the API with curl

```bash
curl -X POST http://localhost:30080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

### Cleanup

To delete the cluster, run:
```bash
make clean-dev-env-kind
```






## License
[![FOSSA Status](https://app.fossa.com/api/projects/git%2Bgithub.com%2Fllm-d%2Fllm-d-inference-sim.svg?type=large)](https://app.fossa.com/projects/git%2Bgithub.com%2Fllm-d%2Fllm-d-inference-sim?ref=badge_large)