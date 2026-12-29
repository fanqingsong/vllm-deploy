# Local models

Download model weights first, then point `VLLM_MODEL` at the container path.

The current Compose file mounts host `/data/models` at `/data/models`.

Verified Qwen4 layout:

```
/data/models/Qwen4-35B-A3B-FP8/
├── config.json
├── model-*.safetensors
└── tokenizer files
```

Download the FP8 checkpoint for 2x RTX 4090:

```bash
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 \
  --local_dir /data/models/Qwen4-35B-A3B-FP8
```

Matching `.env` settings:

```bash
VLLM_MODEL=/data/models/Qwen4-35B-A3B-FP8
VLLM_SERVED_MODEL_NAME=Qwen4-35B-A3B-FP8
```

The BF16 repo `Qwen/Qwen4-35B-A3B` is about 114GB and does not fit in 48GB.

A small smoke-test model can still live under `models/`, but that directory is no longer the Compose mount. Either copy it to `/data/models/` or change the volume mapping.

See [docs/install-and-troubleshooting.md](../docs/install-and-troubleshooting.md) for the full install path.
