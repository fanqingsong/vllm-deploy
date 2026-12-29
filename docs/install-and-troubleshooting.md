# Install and Troubleshooting

This note records the install path used on the Dell PowerEdge R750 with 2x RTX 4090, plus the failures seen during that bring-up and the fixes that worked.

Use `docker compose`, not `docker-compose`.

## Install

### 1. Check the host

```bash
nvidia-smi
uname -m
docker version
docker compose version
```

The host must be `x86_64` / `amd64`. Driver 580+ is required for the CUDA 13 Qwen4 image.

### 2. Install NVIDIA Container Toolkit

Docker must know the `nvidia` runtime. If it does not, Compose fails before the model loads.

Ubuntu / Debian:

```bash
sudo apt-get update && sudo apt-get install -y --no-install-recommends \
  ca-certificates curl gnupg2

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Verify:

```bash
docker info | grep -i runtime
cat /etc/docker/daemon.json
docker run --rm --gpus all \
  swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04 \
  nvidia-smi
```

### 3. Download the FP8 model

Use the FP8 repo, not the BF16 repo:

```bash
# Correct for 2x 24GB
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 \
  --local_dir /data/models/Qwen4-35B-A3B-FP8

# BF16, about 114GB, does not fit
# https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B
```

Check:

```bash
ls /data/models/Qwen4-35B-A3B-FP8/config.json
python3 - <<'PY'
import json
c = json.load(open("/data/models/Qwen4-35B-A3B-FP8/config.json"))
print(c.get("model_type"))
print((c.get("quantization_config") or {}).get("quant_method"))
print(c.get("text_config", {}).get("dtype"))
PY
du -sh /data/models/Qwen4-35B-A3B-FP8
```

The FP8 folder is about 60GB on disk. GPU weights are about 40GB; the n-gram table stays in host RAM.

### 4. Configure Compose

```bash
cd docker-compose
cp .env.example .env
```

For this host, keep:

```bash
VLLM_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4
VLLM_MODEL=/data/models/Qwen4-35B-A3B-FP8
VLLM_SERVED_MODEL_NAME=Qwen4-35B-A3B-FP8
VLLM_PORT=80
TENSOR_PARALLEL_SIZE=2
MAX_MODEL_LEN=16384
GPU_MEMORY_UTILIZATION=0.95
KV_CACHE_DTYPE=nvfp4
VLLM_LOG_LEVEL=INFO
ENABLE_AUTO_TOOL_CHOICE=true
TOOL_CALL_PARSER=qwen4
REASONING_PARSER=qwen4
```

`docker-compose.yml` mounts `/data/models:/data/models:ro`, so the model path in `.env` is the same on the host and in the container.

### 5. Start and wait

```bash
cd docker-compose
docker compose pull
docker compose up -d
docker logs -f vllm
```

The Qwen4 image is about 25GB. The first start can take several minutes.

### 6. Verify locally, then remotely

```bash
curl http://127.0.0.1/health
curl http://127.0.0.1/v1/models \
  -H "Authorization: Bearer your-api-key-here"
curl http://127.0.0.1/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-api-key-here" \
  -d '{
    "model": "Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 100
  }'
```

A successful chat response includes `"model":"Qwen4-35B-A3B-FP8"` and a fingerprint with `tp2`.

## Problems and fixes

### 1. Cannot pull `vllm/vllm-openai:latest` from Docker Hub

Symptom:

```text
failed to resolve reference "docker.io/vllm/vllm-openai:latest"
dial tcp ...:443: connect: connection refused
```

Cause: the host cannot reach `registry-1.docker.io`.

Fix: prefix the image with the Huawei Cloud mirror.

```bash
VLLM_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4
```

The same prefix works for other Docker Hub images, for example:

```bash
docker pull swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04
```

### 2. Image platform is `linux/arm64` on an `amd64` host

Symptom:

```text
The requested image's platform (linux/arm64) does not match the detected host platform (linux/amd64/v4)
```

Cause: `.env` used `latest-ubuntu2404-linuxarm64`. The R750 is x86_64.

Fix: use an amd64 tag. For Qwen4 that is `:qwen4`, not an ARM suffix.

### 3. `unknown or invalid runtime name: nvidia`

Symptom:

```text
Error response from daemon: unknown or invalid runtime name: nvidia
```

Cause: `docker-compose.yml` sets `runtime: nvidia`, but Docker has no NVIDIA runtime.

Fix: install NVIDIA Container Toolkit, then:

```bash
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

`/etc/docker/daemon.json` should contain an `nvidia` runtime entry. Restarting Docker is required.

### 4. `ValueError: Unknown level: 'info'`

Symptom: vLLM crashes while configuring logging.

Cause: older images pass `VLLM_LOGGING_LEVEL` to Python logging without uppercasing it. Python only accepts `INFO`, not `info`.

Fix:

```bash
VLLM_LOG_LEVEL=INFO
```

The Compose default is also `INFO`.

### 5. `vllm serve: error: the following arguments are required: model_tag`

Symptom: the container starts, then immediately prints the `vllm serve` usage.

Cause: current vLLM expects `vllm serve <model_path> [options]`. Passing `--model /path` is no longer enough.

Fix: `scripts/serve-local-model.sh` now calls:

```bash
vllm serve "$MODEL_PATH" ...
```

`--swap-space` was also removed from the Compose command. Current vLLM no longer accepts that flag.

### 6. Transformers does not recognize `qwen4_moe`

Symptom:

```text
The checkpoint you are trying to load has model type `qwen4_moe` but Transformers does not recognize this architecture.
```

Cause: the Huawei mirror tag `:latest` is a 2024 image. Qwen4 needs Transformers >= 5.26 and a vLLM build with Qwen4 support.

Fix: use the dedicated image:

```bash
VLLM_IMAGE=swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:qwen4
```

Upgrading Transformers inside an old image is not enough. The vLLM image itself must include Qwen4.

### 7. Downloaded the BF16 model by mistake

Symptom: the ModelScope page is `Qwen/Qwen4-35B-A3B`, and the folder is about 114GB.

Cause: that repo is BF16. There is no separate "BF8" format. The 2x 4090 machine needs FP8.

Fix: download [Qwen/Qwen4-35B-A3B-FP8](https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) and set:

```bash
VLLM_MODEL=/data/models/Qwen4-35B-A3B-FP8
VLLM_SERVED_MODEL_NAME=Qwen4-35B-A3B-FP8
```

`QUANTIZATION=none` is correct for this checkpoint. The FP8 metadata is already in `config.json`.

### 8. Model path not found inside the container

Symptom: `serve-local-model.sh` reports that the local model directory is missing.

Cause: `VLLM_MODEL` is a container path. A host path only works if Compose mounts that same path.

Fix used here:

```yaml
volumes:
  - /data/models:/data/models:ro
```

```bash
VLLM_MODEL=/data/models/Qwen4-35B-A3B-FP8
```

### 9. Local API works, remote clients time out

Symptom:

- On the server, `curl http://127.0.0.1:<port>/v1/models` succeeds
- `ss -lntp` shows `docker-proxy` listening on `0.0.0.0:<port>`
- `ufw` is inactive and `iptables INPUT` policy is `ACCEPT`
- Another machine can ping the host and SSH to port 22, but the API port times out

Cause: a network ACL or upstream firewall is dropping the published port. This is not a vLLM crash.

What happened on the reference network:

| Host port | Result from outside |
|-----------|---------------------|
| 8000 | timeout |
| 18000 | timeout |
| 80 | success |

Fix: publish a port that the network allows, then recreate:

```bash
VLLM_PORT=80
docker compose up -d --force-recreate
```

If no extra port is allowed, use an SSH tunnel:

```bash
ssh -L 8000:127.0.0.1:80 team1@<host-ip>
```

Then point the client at `http://127.0.0.1:8000/v1`.

### 10. Cherry Studio: provider rejected tool calls

Symptom:

```text
"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set
```

Cause: Cherry Studio sends `tool_choice=auto`, but the server was started without tool-call flags.

Fix: keep these in `.env` and recreate the container:

```bash
ENABLE_AUTO_TOOL_CHOICE=true
TOOL_CALL_PARSER=qwen4
REASONING_PARSER=qwen4
```

Workaround: turn off Tool for this model in Cherry Studio Provider Settings.

### 11. Cherry Studio: `max_tokens=262144 cannot be greater than max_model_len`

Symptom: HTTP 400 from `/v1/chat/completions`.

Cause: Cherry Studio requested 262144 output tokens. The server context is limited because 2x 24GB cannot hold Qwen4's official 256K reasoning budget.

Fix: in Cherry Studio, set Max Tokens to `4096` or `8192`. Also cap any separate reasoning/thinking token limit so input plus output stays within `MAX_MODEL_LEN`.

Do not raise `MAX_MODEL_LEN` to 262144 on this hardware.

### 12. OpenCode: prompt exceeds `max_model_len`

Symptom:

```text
This model's maximum context length is 8192 tokens. However, your prompt contains 8260 input tokens
```

Cause: OpenCode sent a prompt longer than the server context window. The limit covers input plus output.

Fix: shorten the OpenCode context, or raise `MAX_MODEL_LEN` and recreate the container. The current setting is `16384`. If startup fails with insufficient KV cache, fall back to `8192`.

## Useful checks

```bash
docker ps --filter name=vllm
docker logs --tail 100 vllm
sudo ss -lntp | grep -E ':80 |:8000 |:18000 '
curl -sS http://127.0.0.1/v1/models -H "Authorization: Bearer your-api-key-here"
```

After any `.env` or Compose change:

```bash
docker compose up -d --force-recreate
```
