#!/usr/bin/env bash
# Start vLLM from a local model directory only.
# Remote model IDs are rejected so the container never downloads weights.

set -euo pipefail

MODEL_PATH=""
SERVE_ARGS=()

if [[ $# -gt 0 && "$1" != -* ]]; then
    MODEL_PATH="$1"
    shift
fi

while [[ $# -gt 0 ]]; do
    if [[ "$1" == "--model" ]]; then
        if [[ $# -lt 2 ]]; then
            echo "ERROR: --model requires a local directory."
            exit 1
        fi
        MODEL_PATH="$2"
        shift 2
        continue
    fi
    SERVE_ARGS+=("$1")
    shift
done

MODEL_PATH="${MODEL_PATH%/}"

if [[ -z "$MODEL_PATH" ]]; then
    echo "ERROR: model path is required and must be a local directory."
    echo "Example: /data/models/Qwen4-35B-A3B"
    exit 1
fi

if [[ "$MODEL_PATH" != /* ]]; then
    echo "ERROR: model path must be absolute, got: $MODEL_PATH"
    echo "Example: /data/models/Qwen4-35B-A3B"
    exit 1
fi

if [[ ! -d "$MODEL_PATH" || ! -f "$MODEL_PATH/config.json" ]]; then
    echo "ERROR: local model not found: $MODEL_PATH"
    echo "Place the downloaded model folder under the mounted models directory."
    echo "Mounted model directories:"
    ls -la /data/models /models 2>/dev/null || true
    exit 1
fi

if command -v vllm >/dev/null 2>&1; then
    exec vllm serve "$MODEL_PATH" "${SERVE_ARGS[@]}"
fi
exec python3 -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" "${SERVE_ARGS[@]}"
