# Local models

Download model weights first, then point `VLLM_MODEL` at the container path.

Expected layout:

```
models/
└── Qwen2.5-0.5B-Instruct/
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── vocab.json
    └── merges.txt
```

The host `models/` directory is mounted at `/models` in the container, so the matching setting is:

```bash
VLLM_MODEL=/models/Qwen2.5-0.5B-Instruct
VLLM_SERVED_MODEL_NAME=Qwen2.5-0.5B-Instruct
MODEL_CACHE_DIR=../models
```

Check a folder before starting:

```bash
bash scripts/check-local-model.sh models/Qwen2.5-0.5B-Instruct
```
