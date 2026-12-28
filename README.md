# vLLM Deployment for 2x RTX 4090

Docker Compose configs for serving a local model with [vLLM](https://github.com/vllm-project/vllm) on a dual RTX 4090 host.

Reference machine:

- Dell PowerEdge R750
- 2x NVIDIA GeForce RTX 4090, 24564 MiB each
- Driver 580.159.03, CUDA 13.0
- PCIe only, no NVLink, no ECC
- GPU 0 may already have Xorg resident

The two cards sit on different CPU sockets (`17:00.0` and `CA:00.0`). This project uses pipeline parallelism over PCIe.

## Quick Start

### 1. Prerequisites

- 2x RTX 4090
- NVIDIA driver 580+ for the CUDA 13 vLLM image
- Docker with NVIDIA Container Toolkit
- Docker Compose v2+

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
bash scripts/health-check.sh
```

### 2. Prepare a local model

Place a complete model folder under `models/`:

```bash
ls models/Qwen2.5-0.5B-Instruct
# config.json  model.safetensors  tokenizer.json  ...

bash scripts/check-local-model.sh models/Qwen2.5-0.5B-Instruct
```

The host `models/` directory is mounted read-only at `/models`. `VLLM_MODEL` must be a local container path such as `/models/Qwen2.5-0.5B-Instruct`.

### 3. Configure

```bash
cd docker-compose
cp .env.example .env
```

Edit `.env` so `VLLM_MODEL` points at the local folder and set the API key:

```bash
VLLM_MODEL=/models/Qwen2.5-0.5B-Instruct
VLLM_SERVED_MODEL_NAME=Qwen2.5-0.5B-Instruct
MODEL_CACHE_DIR=../models
VLLM_API_KEY=your-secure-key
```

Larger models also need a local download first. Llama 3.1 70B BF16 needs about 140GB and does not fit in 48GB.

### 4. Deploy

```bash
cd docker-compose
docker compose up -d
```

### 5. Verify

```bash
docker logs -f vllm

curl http://localhost:8000/health

curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-secure-key" \
  -d '{
    "model": "Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

## Repository Structure

```
vllm-deploy/
├── README.md
├── LICENSE
├── docker-compose/
│   ├── .env.example            # Environment template
│   └── docker-compose.yml      # Compose file
├── models/                     # Pre-downloaded model folders
│   └── README.md
├── scripts/
│   ├── benchmark.py
│   ├── check-local-model.sh
│   ├── serve-local-model.sh
│   ├── health-check.sh
│   └── monitor-inference.sh
└── docs/
    ├── pipeline-vs-tensor.md
    └── gpu-memory-calculator.md
```

## Configuration Guide

Default local model is `/models/Qwen2.5-0.5B-Instruct`. Other 4090 presets are listed in `.env.example`. See [docs/gpu-memory-calculator.md](docs/gpu-memory-calculator.md) for the memory budget.

### Which Model Fits?

See [docs/gpu-memory-calculator.md](docs/gpu-memory-calculator.md). Quick reference for 2x RTX 4090 (48GB total):

| Model | Notes | Suggested Setup |
|-------|-------|-----------------|
| Qwen2.5 0.5B | Default smoke test | PP=1, 2K ctx |
| Llama 3.1 8B | Fits on 1x 24GB | PP=1 |
| Qwen2.5 14B | BF16 | PP=2, 16K ctx |
| Qwen2.5 32B AWQ | Quantized | PP=2, 8K ctx |
| Llama 3.1 70B AWQ | Tight fit | PP=2, 4K ctx |

### Key Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `VLLM_MODEL` | `/models/Qwen2.5-0.5B-Instruct` | Local model path inside the container |
| `VLLM_SERVED_MODEL_NAME` | `Qwen2.5-0.5B-Instruct` | Name exposed by the API |
| `MODEL_CACHE_DIR` | `../models` | Host directory mounted at `/models` |
| `VLLM_API_KEY` | (optional) | API authentication key |
| `MAX_MODEL_LEN` | `2048` | Maximum context length |
| `GPU_MEMORY_UTILIZATION` | `0.85` | Fraction of GPU memory to use |
| `MAX_NUM_SEQS` | `8` | Max concurrent sequences |
| `QUANTIZATION` | `none` | `none`, `fp8`, `awq`, `gptq` |
| `DTYPE` | `auto` | `auto`, `bfloat16`, `float16` |
| `PIPELINE_PARALLEL_SIZE` | `1` | Pipeline stages across the two GPUs |
| `SWAP_SPACE` | `4` | CPU swap space in GiB |

## Benchmarking

```bash
pip install aiohttp
python scripts/benchmark.py --url http://localhost:8000 --concurrency 1,4,8,16,32
python scripts/benchmark.py --url http://localhost:8000 --output results.json
```

## Monitoring

```bash
bash scripts/monitor-inference.sh --url http://localhost:8000
bash scripts/health-check.sh
bash scripts/health-check.sh --vllm-url http://localhost:8000
```

## License

MIT License. See [LICENSE](LICENSE) for details.
