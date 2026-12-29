# vLLM Deployment for 2x RTX 4090

Docker Compose configs for serving a local model with [vLLM](https://github.com/vllm-project/vllm) on a dual RTX 4090 host.

Reference machine:

- Dell PowerEdge R750
- 2x NVIDIA GeForce RTX 4090, 24564 MiB each
- Driver 580.159.03, CUDA 13.0
- PCIe only, no NVLink, no ECC
- GPU 0 may already have Xorg resident

The two cards sit on different CPU sockets (`17:00.0` and `CA:00.0`). The current Qwen4 deployment uses tensor parallelism across both GPUs.

The verified working setup is:

- Image: `vllm/vllm-openai:qwen4` via the Huawei Cloud mirror
- Model: `Qwen/Qwen4-35B-A3B-FP8` on the host at `/data/models/Qwen4-35B-A3B-FP8`
- API: `http://<host-ip>/v1` with host port `80`

Install steps, common failures, and fixes are in [docs/install-and-troubleshooting.md](docs/install-and-troubleshooting.md).

## Quick Start

### 1. Prerequisites

- 2x RTX 4090
- NVIDIA driver 580+ for the CUDA 13 vLLM image
- Docker with NVIDIA Container Toolkit
- Docker Compose v2+ (`docker compose`, not `docker-compose`)

```bash
nvidia-smi
docker run --rm --gpus all \
  swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04 \
  nvidia-smi
bash scripts/health-check.sh
```

If `docker compose up` fails with `unknown or invalid runtime name: nvidia`, install and configure NVIDIA Container Toolkit first. See the troubleshooting guide.

### 2. Prepare a local model

On 2x 24GB cards, use the FP8 checkpoint. The BF16 repo `Qwen/Qwen4-35B-A3B` is about 114GB and does not fit in 48GB.

```bash
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 \
  --local_dir /data/models/Qwen4-35B-A3B-FP8
```

Confirm the checkpoint:

```bash
python3 - <<'PY'
import json
c = json.load(open("/data/models/Qwen4-35B-A3B-FP8/config.json"))
print("model_type:", c.get("model_type"))
print("quantization:", (c.get("quantization_config") or {}).get("quant_method"))
PY
```

Expected output includes `model_type: qwen4_moe` and `quantization: fp8`.

The compose file mounts host `/data/models` at `/data/models`. `VLLM_MODEL` must be the container path, for example `/data/models/Qwen4-35B-A3B-FP8`.

### 3. Configure

```bash
cd docker-compose
cp .env.example .env
```

The tracked `docker-compose/.env` already contains the verified Qwen4 settings. Edit the API key before exposing the service:

```bash
VLLM_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4
VLLM_MODEL=/data/models/Qwen4-35B-A3B-FP8
VLLM_SERVED_MODEL_NAME=Qwen4-35B-A3B-FP8
VLLM_PORT=80
VLLM_API_KEY=your-secure-key
TENSOR_PARALLEL_SIZE=2
MAX_MODEL_LEN=16384
GPU_MEMORY_UTILIZATION=0.95
KV_CACHE_DTYPE=nvfp4
ENABLE_AUTO_TOOL_CHOICE=true
TOOL_CALL_PARSER=qwen4
REASONING_PARSER=qwen4
```

Do not use the Huawei mirror tag `:latest`. That mirror copy is a 2024 image and cannot load `qwen4_moe`.

### 4. Deploy

```bash
cd docker-compose
docker compose pull
docker compose up -d
```

The first start can take several minutes while kernels compile. Watch logs until the server is ready:

```bash
docker logs -f vllm
```

### 5. Verify

On the deploy host:

```bash
curl http://127.0.0.1/health

curl http://127.0.0.1/v1/models \
  -H "Authorization: Bearer your-secure-key"

curl http://127.0.0.1/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secure-key" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

`/v1/models` should report `"id": "Qwen4-35B-A3B-FP8"` and `"max_model_len": 16384`.

If localhost works but another machine times out, the host firewall may be open while a network ACL still blocks the published port. On the reference network, ports `8000` and `18000` timed out from outside, while port `80` succeeded.

## Cherry Studio

Use an OpenAI-compatible provider:

- Base URL: `http://<host-ip>/v1` when `VLLM_PORT=80`
- API key: the value of `VLLM_API_KEY`
- Model: `Qwen4-35B-A3B-FP8`
- Max tokens: `4096` or `8192`. Do not use `262144`. Keep input plus output within `16384`.

Tool calling requires the server flags already enabled in compose:

```bash
--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```

## Repository Structure

```
vllm-deploy/
├── README.md
├── LICENSE
├── docker-compose/
│   ├── .env                    # Current runtime config
│   ├── .env.example            # Environment template
│   └── docker-compose.yml      # Compose file
├── models/                     # Optional local smoke-test models
│   └── README.md
├── scripts/
│   ├── benchmark.py
│   ├── check-local-model.sh
│   ├── serve-local-model.sh
│   ├── health-check.sh
│   └── monitor-inference.sh
└── docs/
    ├── install-and-troubleshooting.md
    ├── pipeline-vs-tensor.md
    └── gpu-memory-calculator.md
```

## Configuration Guide

### Which Model Fits?

See [docs/gpu-memory-calculator.md](docs/gpu-memory-calculator.md). Quick reference for 2x RTX 4090 (48GB total):

| Model | Notes | Suggested Setup |
|-------|-------|-----------------|
| Qwen4-35B-A3B-FP8 | Current verified model | TP=2, 16K ctx, NVFP4 KV |
| Qwen4-35B-A3B BF16 | About 114GB | Does not fit |
| Qwen2.5 0.5B | Smoke test | TP=1, 2K ctx |
| Llama 3.1 8B | Fits on 1x 24GB | TP=1 |
| Qwen2.5 14B | BF16 | TP/PP=2, 16K ctx |
| Qwen2.5 32B AWQ | Quantized | TP/PP=2, 8K ctx |

### Key Environment Variables

| Variable | Current value | Description |
|----------|---------------|-------------|
| `VLLM_IMAGE` | Huawei mirror `.../vllm-openai:qwen4` | Image with Qwen4 support |
| `VLLM_MODEL` | `/data/models/Qwen4-35B-A3B-FP8` | Local model path inside the container |
| `VLLM_SERVED_MODEL_NAME` | `Qwen4-35B-A3B-FP8` | Name exposed by the API |
| `VLLM_PORT` | `80` | Host port published by Compose |
| `VLLM_API_KEY` | set in `.env` | API authentication key |
| `TENSOR_PARALLEL_SIZE` | `2` | Tensor parallel size across the two GPUs |
| `MAX_MODEL_LEN` | `16384` | Maximum context length |
| `GPU_MEMORY_UTILIZATION` | `0.95` | Fraction of GPU memory to use |
| `KV_CACHE_DTYPE` | `nvfp4` | KV cache dtype recommended for Qwen4 |
| `ENABLE_AUTO_TOOL_CHOICE` | `true` | Required by clients that send `tool_choice=auto` |
| `TOOL_CALL_PARSER` | `qwen4` | Qwen4 tool-call parser |
| `REASONING_PARSER` | `qwen4` | Qwen4 reasoning parser |
| `VLLM_LOG_LEVEL` | `INFO` | Must be uppercase for older images |

## Benchmarking

```bash
pip install aiohttp
python scripts/benchmark.py --url http://localhost --concurrency 1,4,8
python scripts/benchmark.py --url http://localhost --output results.json
```

## Monitoring

```bash
bash scripts/monitor-inference.sh --url http://localhost
bash scripts/health-check.sh
bash scripts/health-check.sh --vllm-url http://localhost
```

## License

MIT License. See [LICENSE](LICENSE) for details.
