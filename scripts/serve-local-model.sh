#!/usr/bin/env bash
# Start vLLM from a local model directory only.
# Remote model IDs are rejected so the container never downloads weights.

set -euo pipefail

MODEL_PATH=""
prev=""
for arg in "$@"; do
    if [[ "$prev" == "--model" ]]; then
        MODEL_PATH="$arg"
        break
    fi
    prev="$arg"
done

if [[ -z "$MODEL_PATH" ]]; then
    echo "ERROR: --model is required and must be a local directory."
    exit 1
fi

if [[ "$MODEL_PATH" != /* ]]; then
    echo "ERROR: --model must be a local path, got: $MODEL_PATH"
    echo "Example: /models/Qwen2.5-0.5B-Instruct"
    exit 1
fi

if [[ ! -d "$MODEL_PATH" || ! -f "$MODEL_PATH/config.json" ]]; then
    echo "ERROR: local model not found: $MODEL_PATH"
    echo "Place the downloaded model folder under the host models/ directory."
    echo "Mounted /models contents:"
    ls -la /models || true
    exit 1
fi

if command -v vllm >/dev/null 2>&1; then
    exec vllm serve "$@"
fi
exec python3 -m vllm.entrypoints.openai.api_server "$@"
