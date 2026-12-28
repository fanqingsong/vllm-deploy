#!/usr/bin/env bash
# Verify that a pre-downloaded model directory is ready for vLLM.
#
# Usage:
#   bash scripts/check-local-model.sh
#   bash scripts/check-local-model.sh models/Qwen2.5-0.5B-Instruct

set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
MODEL_DIR=${1:-}

if [[ -z "$MODEL_DIR" ]]; then
    if [[ -f "$ROOT_DIR/docker-compose/.env" ]]; then
        # shellcheck disable=SC1091
        set -a
        source "$ROOT_DIR/docker-compose/.env"
        set +a
    fi
    HOST_CACHE=${MODEL_CACHE_DIR:-$ROOT_DIR/models}
    if [[ "$HOST_CACHE" != /* ]]; then
        HOST_CACHE=$(cd "$ROOT_DIR/docker-compose" && cd "$HOST_CACHE" && pwd)
    fi
    CONTAINER_MODEL=${VLLM_MODEL:-/models/Qwen2.5-0.5B-Instruct}
    MODEL_NAME=${CONTAINER_MODEL#/models/}
    MODEL_DIR="$HOST_CACHE/$MODEL_NAME"
fi

if [[ "$MODEL_DIR" != /* ]]; then
    MODEL_DIR="$ROOT_DIR/$MODEL_DIR"
fi

echo "Checking local model: $MODEL_DIR"

if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: model directory does not exist."
    echo "Download the model first and place the folder under models/."
    exit 1
fi

if [[ ! -f "$MODEL_DIR/config.json" ]]; then
    echo "ERROR: $MODEL_DIR/config.json is missing."
    exit 1
fi

WEIGHT_COUNT=$(find "$MODEL_DIR" -maxdepth 1 \( -name '*.safetensors' -o -name '*.bin' -o -name '*.gguf' \) | wc -l)
if [[ "$WEIGHT_COUNT" -eq 0 ]]; then
    echo "ERROR: no weight files (*.safetensors, *.bin, *.gguf) found in $MODEL_DIR"
    exit 1
fi

echo "OK: config.json found"
echo "OK: $WEIGHT_COUNT weight file(s) found"
ls -lh "$MODEL_DIR"
