# GPU Memory Calculator for vLLM Deployments

> **Petronella Technology Group** | [Hardware Solutions](https://petronellatech.com/hardware/ai-development-systems/) | [Contact Us](https://petronellatech.com/contact-us/)

## Overview

Correctly sizing GPU memory is critical for vLLM deployments. Insufficient memory causes out-of-memory (OOM) errors, while overprovisioning wastes expensive GPU resources. This guide provides formulas and lookup tables for common models and GPU combinations.

## Memory Components

A vLLM deployment uses GPU memory for four things:

```
Total GPU Memory = Model Weights + KV Cache + Activation Memory + CUDA Overhead
```

### 1. Model Weights

The largest component. Size depends on parameter count and data type:

| Data Type | Bytes per Parameter | Example: 70B Model |
|-----------|-------------------|-------------------|
| FP32      | 4                 | 280 GB            |
| BF16/FP16 | 2                 | 140 GB            |
| FP8       | 1                 | 70 GB             |
| INT8      | 1                 | 70 GB             |
| INT4 (AWQ/GPTQ) | 0.5        | 35 GB             |

**Formula:**
```
Weight Memory (GB) = Parameters (billions) * Bytes per Parameter
```

**Common model sizes:**

| Model | Parameters | BF16 Size | FP8 Size | INT4 Size |
|-------|-----------|-----------|----------|-----------|
| Llama 3.1 8B | 8B | 16 GB | 8 GB | 4 GB |
| Mistral 7B | 7.3B | 14.6 GB | 7.3 GB | 3.7 GB |
| Mixtral 8x7B | 46.7B | 93.4 GB | 46.7 GB | 23.4 GB |
| Llama 3.1 70B | 70B | 140 GB | 70 GB | 35 GB |
| Qwen2.5 72B | 72B | 144 GB | 72 GB | 36 GB |
| Mixtral 8x22B | 141B | 282 GB | 141 GB | 70.5 GB |
| Llama 3.1 405B | 405B | 810 GB | 405 GB | 202.5 GB |
| DeepSeek-V3 | 671B (37B active) | 1,342 GB | 671 GB | 335.5 GB |

### 2. KV Cache

The KV cache stores key-value pairs for attention computation. It grows with context length and batch size.

**Formula:**
```
KV Cache per Token (bytes) = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
```

Where:
- `2` = one K and one V tensor
- `num_layers` = number of transformer layers
- `num_kv_heads` = number of key-value heads (may differ from query heads with GQA)
- `head_dim` = hidden_dim / num_attention_heads
- `dtype_bytes` = 2 for BF16, 1 for FP8

**KV cache per token for common models:**

| Model | Layers | KV Heads | Head Dim | BF16 bytes/token | FP8 bytes/token |
|-------|--------|----------|----------|-----------------|-----------------|
| Llama 3.1 8B | 32 | 8 | 128 | 131 KB | 65.5 KB |
| Llama 3.1 70B | 80 | 8 | 128 | 328 KB | 164 KB |
| Llama 3.1 405B | 126 | 8 | 128 | 516 KB | 258 KB |
| Mixtral 8x7B | 32 | 8 | 128 | 131 KB | 65.5 KB |
| Qwen2.5 72B | 80 | 8 | 128 | 328 KB | 164 KB |

**Total KV cache for a batch:**
```
KV Cache Total (GB) = KV_per_token * max_context_length * max_concurrent_sequences / (1024^3)
```

**Example: Llama 3.1 70B, 32K context, 32 concurrent sequences, BF16:**
```
= 328 KB * 32,768 * 32
= 328 * 32,768 * 32 / (1024^2) GB
= 328 GB  (!!!)
```

This is why `gpu_memory_utilization` and `max_num_seqs` are critical knobs. vLLM uses PagedAttention to allocate KV cache dynamically, so actual usage is typically much lower than the theoretical maximum.

### 3. Activation Memory

Temporary tensors during forward pass. Relatively small compared to weights and KV cache.

**Rough estimate:**
```
Activation Memory (GB) ~= 2 * batch_size * seq_len * hidden_dim * dtype_bytes / (1024^3)
```

For most configurations, this is 1-5 GB per GPU.

### 4. CUDA Overhead

CUDA context, cuDNN/cuBLAS workspaces, NCCL buffers:
- Single GPU: ~1-2 GB
- Multi-GPU (NCCL): ~2-4 GB per GPU
- With CUDA graphs: +1-2 GB

## Quick Sizing Guide

### "Will my model fit?"

Look up your model and GPU combination:

#### Single GPU

| GPU | VRAM | Largest BF16 Model | Largest FP8 Model | Largest INT4 Model |
|-----|------|-------------------|-------------------|-------------------|
| RTX 4090 | 24 GB | 8B | 13B | 30B |
| RTX 6000 Ada | 48 GB | 22B | 40B | 70B |
| RTX 6000 Pro (Blackwell) | 96 GB | 40B | 70B | 140B |
| A100 40GB | 40 GB | 13B | 30B | 65B |
| A100 80GB | 80 GB | 30B | 65B | 140B |
| H100 SXM | 80 GB | 30B | 65B | 140B |
| H200 NVL | 141 GB | 65B | 130B | 260B |

**Note:** These assume 32K context. Longer context reduces the maximum model size.

#### Multi-GPU (Pipeline Parallel over PCIe)

| GPUs | Config | Llama 3.1 70B BF16 | Llama 3.1 405B FP8 | Mixtral 8x22B BF16 |
|------|--------|--------------------|--------------------|---------------------|
| 2x RTX 4090 (48GB) | PP=2 | 16K ctx | No | No |
| 2x RTX 6000 Pro (192GB) | PP=2 | 65K ctx | No | 32K ctx |
| 4x RTX 4090 (96GB) | PP=4 | 32K ctx | No | 16K ctx |
| 4x RTX 6000 Pro (384GB) | PP=4 | 128K ctx | 16K ctx | 65K ctx |
| 4x H100 (320GB) | PP=4 | 128K ctx | 16K ctx | 65K ctx |
| 8x RTX 6000 Pro (768GB) | PP=8 | 128K ctx | 65K ctx | 128K ctx |
| 8x H100 (640GB) | PP=8 | 128K ctx | 32K ctx | 128K ctx |

#### Multi-GPU (Tensor Parallel over NVLink)

| GPUs | Config | Llama 3.1 405B BF16 | Llama 3.1 405B FP8 |
|------|--------|---------------------|---------------------|
| 4x H100 SXM (320GB) | TP=4 | No (810GB weights) | 16K ctx |
| 8x H100 SXM (640GB) | TP=8 | 16K ctx | 32K ctx |
| 4x H200 NVL (564GB) | TP=4 | No | 32K ctx |
| 8x H200 NVL (1128GB) | TP=8 | 32K ctx | 128K ctx |

## Calculating Your Configuration

### Step 1: Determine weight memory

```
Weight per GPU = Total Weight Size / parallelism_degree
```

For PP, `parallelism_degree = pipeline_parallel_size`.
For TP, `parallelism_degree = tensor_parallel_size`.

### Step 2: Calculate available memory for KV cache

```
Available for KV = (GPU_VRAM * gpu_memory_utilization) - Weight_per_GPU - Overhead
```

Where Overhead is ~3-5 GB.

### Step 3: Determine maximum context or concurrency

```
Max tokens in KV cache = Available_for_KV / KV_per_token
Max context at concurrency N = Max_tokens / N
Max concurrency at context C = Max_tokens / C
```

### Step 4: Set vLLM parameters

```
--max-model-len = your desired context length
--max-num-seqs = max concurrent sequences (vLLM handles dynamic allocation)
--gpu-memory-utilization = 0.90 (safe default, increase to 0.95 if stable)
```

## Worked Example

**Goal:** Serve Llama 3.1 70B on 4x RTX 6000 Pro (Blackwell) with PP=4.

**Step 1: Weight memory**
```
70B * 2 bytes (BF16) = 140 GB total
140 GB / 4 GPUs = 35 GB per GPU
```

**Step 2: Available for KV**
```
96 GB * 0.90 = 86.4 GB usable
86.4 GB - 35 GB weights - 4 GB overhead = 47.4 GB for KV cache per GPU
Total KV budget: 47.4 * 4 = 189.6 GB
```

**Step 3: Context/concurrency trade-off**
```
KV per token (Llama 70B, BF16) = 328 KB

At 32K context:
  Tokens per sequence = 32,768
  Memory per sequence = 32,768 * 328 KB = 10.2 GB
  Max sequences = 189.6 GB / 10.2 GB = 18 concurrent

At 65K context:
  Tokens per sequence = 65,536
  Memory per sequence = 65,536 * 328 KB = 20.5 GB
  Max sequences = 189.6 GB / 20.5 GB = 9 concurrent

At 128K context:
  Tokens per sequence = 131,072
  Memory per sequence = 131,072 * 328 KB = 40.9 GB
  Max sequences = 189.6 GB / 40.9 GB = 4 concurrent
```

**Step 4: vLLM config**
```bash
--pipeline-parallel-size 4
--max-model-len 65536
--max-num-seqs 9
--gpu-memory-utilization 0.90
```

## Further Reading

- [RTX 6000 Pro Multi-GPU vLLM Guide](https://petronellatech.com/hardware/rtx-6000-pro-blackwell-multi-gpu-vllm/)
- [Pipeline vs Tensor Parallelism](docs/pipeline-vs-tensor.md)
- [H100/H200 NVLink Cluster Scaling](https://petronellatech.com/hardware/h100-h200-nvlink-cluster-scaling/)
- [AI Development Systems](https://petronellatech.com/hardware/ai-development-systems/)
- [Petronella Technology Group AI Services](https://petronellatech.com/ai/ai-services/)
