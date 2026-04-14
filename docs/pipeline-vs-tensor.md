# Pipeline Parallelism vs Tensor Parallelism for vLLM

> **Petronella Technology Group** | [Hardware Solutions](https://petronellatech.com/hardware/ai-development-systems/) | [Contact Us](https://petronellatech.com/contact-us/)

## Overview

When deploying large language models across multiple GPUs, you have two primary strategies: **Pipeline Parallelism (PP)** and **Tensor Parallelism (TP)**. Choosing the right one depends on your GPU interconnect, workload pattern, and latency requirements.

## Pipeline Parallelism (PP)

Pipeline parallelism splits the model **by layers** across GPUs. GPU 0 gets layers 0-19, GPU 1 gets layers 20-39, and so on. Each GPU processes its assigned layers sequentially, passing activations to the next GPU.

### How It Works

```
Request A: [GPU 0: Layers 0-19] → [GPU 1: Layers 20-39] → [GPU 2: Layers 40-59] → [GPU 3: Layers 60-79]
                                                                                          ↓
Request B: [GPU 0: Layers 0-19] → [GPU 1: Layers 20-39] → ...                      Output token
                ↑
           (fills bubble while GPU 0 waits for Request A to finish on GPU 3)
```

### The Key Insight: Bubble Filling

In naive PP, while GPU 0 waits for its output to propagate through GPUs 1-3, it sits idle -- these are called "pipeline bubbles." vLLM's scheduler solves this by **filling bubbles with queued requests from other users**. When Request A is being processed on GPU 2, GPU 0 starts processing Request B.

This makes PP exceptionally efficient for **multi-user serving** scenarios where many requests are in flight simultaneously.

### When to Use PP

- **PCIe-connected GPUs** (workstations, standard rack servers, most multi-GPU setups)
- **High-concurrency workloads** (API serving many users)
- **Cost-optimized builds** (no NVLink required)
- **Mixed GPU setups** (different GPU models in the same pipeline)

### Inter-GPU Communication

PP only transfers **activation tensors** between adjacent pipeline stages. For a typical transformer layer, this is a single tensor of shape `[batch_size, seq_len, hidden_dim]`. For Llama 3.1 70B with hidden_dim=8192, a single activation transfer at BF16 is:

```
batch_size * seq_len * 8192 * 2 bytes
= 1 * 4096 * 8192 * 2
= 67 MB per forward pass per stage
```

PCIe 5.0 x16 provides 64 GB/s, so this transfer takes ~1ms -- negligible compared to the compute time.

### Performance Characteristics

| Metric | PP Behavior |
|--------|-------------|
| Single-user latency | Higher (sequential through pipeline) |
| Multi-user throughput | Excellent (bubble filling) |
| GPU utilization at low concurrency | Low (many bubbles) |
| GPU utilization at high concurrency | High (bubbles filled) |
| PCIe bandwidth sensitivity | Low |

## Tensor Parallelism (TP)

Tensor parallelism splits **every layer's weight matrices** across GPUs. Each GPU computes a shard of every layer simultaneously, then the results are combined via all-reduce operations.

### How It Works

```
Every token, every layer:
  GPU 0: Compute shard 0 of attention → all-reduce → shard 0 of FFN → all-reduce
  GPU 1: Compute shard 1 of attention → all-reduce → shard 1 of FFN → all-reduce
  GPU 2: Compute shard 2 of attention → all-reduce → shard 2 of FFN → all-reduce
  GPU 3: Compute shard 3 of attention → all-reduce → shard 3 of FFN → all-reduce
```

### The All-Reduce Bottleneck

TP requires an **all-reduce operation after every transformer layer** (actually twice per layer: after attention and after FFN). For a 70B model with 80 layers, that is 160 all-reduce operations per token.

Each all-reduce transfers `2 * (N-1) / N * data_size` bytes across all GPUs, where N is the TP degree. With NVLink at 900 GB/s, this completes in microseconds. With PCIe at 64 GB/s, it creates a major bottleneck.

### When to Use TP

- **NVLink-connected GPUs** (DGX, HGX, NVSwitch systems)
- **Latency-sensitive workloads** (chatbots, real-time applications)
- **Low-concurrency scenarios** (few users, each needing fast responses)
- **Homogeneous GPU setups** (all GPUs must be identical)

### Performance Characteristics

| Metric | TP Behavior |
|--------|-------------|
| Single-user latency | Lowest (all GPUs work on every token) |
| Multi-user throughput | Good but limited by all-reduce |
| GPU utilization at low concurrency | High (all GPUs always active) |
| GPU utilization at high concurrency | High but all-reduce becomes bottleneck |
| NVLink bandwidth sensitivity | Very high |

## Decision Matrix

| Your Setup | Recommendation | Docker Compose File |
|------------|---------------|-------------------|
| 2-8x GPUs, PCIe, many users | **Pipeline Parallel** | `2-gpu-pp.yml` to `8-gpu-pp.yml` |
| 2-8x GPUs, NVLink, low latency | **Tensor Parallel** | `8-gpu-tp.yml` |
| 2-8x GPUs, NVLink, many users | **TP or PP** (benchmark both) | Compare with `benchmark.py` |
| Mixed GPUs, any interconnect | **Pipeline Parallel** | See `vllm-mixed-gpu.yaml` |
| DGX H100/H200 | **Tensor Parallel** | `8-gpu-tp.yml` |
| RTX 6000 Pro workstation | **Pipeline Parallel** | `4-gpu-pp.yml` |

## Hybrid: PP + TP

vLLM supports combining both strategies. For example, with 8 GPUs:
- `--tensor-parallel-size 2 --pipeline-parallel-size 4`: 4 pipeline stages, each with 2-GPU TP
- Useful when you have NVLink between GPU pairs but PCIe between pairs

This is advanced and requires benchmarking to find the optimal split. Start with pure PP or pure TP first.

## Benchmarking

Use the included benchmark script to compare PP vs TP on your hardware:

```bash
# Start PP and TP instances on different ports
docker compose -f 4-gpu-pp.yml up -d    # Port 8000
docker compose -f 8-gpu-tp.yml up -d    # Port 8001

# Run comparison benchmark
python scripts/benchmark.py --compare \
    --pp-url http://localhost:8000 \
    --tp-url http://localhost:8001 \
    --concurrency 1,4,8,16,32,64
```

Expected results on PCIe systems:
- **Concurrency 1-2**: TP wins (lower per-request latency)
- **Concurrency 8+**: PP wins (better throughput from bubble filling)
- **Crossover point**: Typically around concurrency 4-8

## Further Reading

- [RTX 6000 Pro Multi-GPU vLLM Guide](https://petronellatech.com/hardware/rtx-6000-pro-blackwell-multi-gpu-vllm/)
- [H100/H200 NVLink Cluster Scaling](https://petronellatech.com/hardware/h100-h200-nvlink-cluster-scaling/)
- [NVIDIA DGX Systems](https://petronellatech.com/hardware/nvidia-dgx/)
- [AI Development Systems](https://petronellatech.com/hardware/ai-development-systems/)
- [Petronella Technology Group AI Services](https://petronellatech.com/ai/ai-services/)
