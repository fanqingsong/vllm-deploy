#!/usr/bin/env python3
"""
Petronella Technology Group - vLLM Inference Benchmark
======================================================

Tests inference throughput at various concurrency levels and reports:
  - Tokens/sec (input and output)
  - Latency percentiles (p50, p95, p99)
  - Time to first token (TTFT)
  - Throughput comparison at different request rates

Supports comparing Pipeline Parallelism (PP) vs Tensor Parallelism (TP)
by running benchmarks against two different endpoints.

Usage:
    # Basic benchmark against single endpoint
    python benchmark.py --url http://localhost:8000

    # Full benchmark with multiple concurrency levels
    python benchmark.py --url http://localhost:8000 --concurrency 1,2,4,8,16,32,64

    # Compare PP vs TP endpoints
    python benchmark.py --compare \\
        --pp-url http://localhost:8000 \\
        --tp-url http://localhost:8001

    # Custom model and prompt settings
    python benchmark.py --url http://localhost:8000 \\
        --model meta-llama/Llama-3.1-70B-Instruct \\
        --input-len 512 --output-len 256 --num-requests 200

    # Output results as JSON
    python benchmark.py --url http://localhost:8000 --output results.json

Docs: https://petronellatech.com/hardware/tensor-vs-pipeline-parallelism/
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

try:
    import aiohttp
except ImportError:
    print("ERROR: aiohttp is required. Install with: pip install aiohttp")
    sys.exit(1)


@dataclass
class RequestResult:
    """Result of a single inference request."""
    total_latency: float       # seconds
    ttft: float                # time to first token (seconds)
    input_tokens: int
    output_tokens: int
    tokens_per_sec: float
    success: bool
    error: Optional[str] = None


@dataclass
class BenchmarkResult:
    """Aggregated benchmark results for a concurrency level."""
    concurrency: int
    num_requests: int
    successful: int
    failed: int
    total_duration: float          # wall clock seconds

    # Throughput
    requests_per_sec: float
    input_tokens_per_sec: float
    output_tokens_per_sec: float
    total_tokens_per_sec: float

    # Latency (seconds)
    latency_p50: float
    latency_p95: float
    latency_p99: float
    latency_mean: float
    latency_min: float
    latency_max: float

    # Time to first token (seconds)
    ttft_p50: float
    ttft_p95: float
    ttft_p99: float
    ttft_mean: float

    # Config
    input_len: int = 0
    output_len: int = 0
    model: str = ""
    endpoint: str = ""
    parallelism: str = ""


@dataclass
class ComparisonResult:
    """Side-by-side PP vs TP comparison."""
    pp_results: list = field(default_factory=list)
    tp_results: list = field(default_factory=list)


def percentile(data: list, p: float) -> float:
    """Calculate percentile from sorted data."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[f]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


def generate_prompt(input_len: int) -> str:
    """Generate a prompt of approximately input_len tokens."""
    # Approximate 1 token ~= 4 characters for English text
    base = (
        "You are a helpful AI assistant specializing in technology infrastructure. "
        "Please provide a detailed technical explanation of the following topic, "
        "covering architecture, performance considerations, and best practices. "
        "Topic: Explain how multi-GPU inference works for large language models, "
        "covering both pipeline parallelism and tensor parallelism approaches. "
        "Include specific details about GPU memory management, inter-GPU "
        "communication patterns, and how different interconnects (PCIe vs NVLink) "
        "affect performance. Discuss the trade-offs between latency and throughput "
        "for each parallelism strategy. "
    )
    # Repeat to reach target length
    target_chars = input_len * 4
    while len(base) < target_chars:
        base += (
            "Additionally, explain how vLLM's PagedAttention mechanism optimizes "
            "memory usage for KV caches, and how continuous batching improves "
            "throughput compared to static batching approaches. Describe the role "
            "of quantization techniques like FP8, AWQ, and GPTQ in fitting larger "
            "models into limited GPU memory. "
        )
    return base[:target_chars]


async def send_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    api_key: Optional[str] = None,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> RequestResult:
    """Send a single inference request and measure latency."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }

    start_time = time.perf_counter()
    ttft = 0.0
    output_tokens = 0
    first_token_received = False

    try:
        if semaphore:
            await semaphore.acquire()

        async with session.post(
            f"{url}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=aiohttp.ClientTimeout(total=300),
        ) as response:
            if response.status != 200:
                error_text = await response.text()
                if semaphore:
                    semaphore.release()
                return RequestResult(
                    total_latency=time.perf_counter() - start_time,
                    ttft=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    tokens_per_sec=0.0,
                    success=False,
                    error=f"HTTP {response.status}: {error_text[:200]}",
                )

            async for line in response.content:
                decoded = line.decode("utf-8").strip()
                if not decoded or not decoded.startswith("data: "):
                    continue
                data_str = decoded[6:]
                if data_str == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    if data.get("choices", [{}])[0].get("delta", {}).get("content"):
                        if not first_token_received:
                            ttft = time.perf_counter() - start_time
                            first_token_received = True
                        output_tokens += 1
                except json.JSONDecodeError:
                    continue

        if semaphore:
            semaphore.release()

        total_latency = time.perf_counter() - start_time
        # Rough input token estimate (4 chars per token)
        input_tokens = len(prompt) // 4

        return RequestResult(
            total_latency=total_latency,
            ttft=ttft,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_per_sec=output_tokens / total_latency if total_latency > 0 else 0,
            success=True,
        )

    except Exception as e:
        if semaphore:
            semaphore.release()
        return RequestResult(
            total_latency=time.perf_counter() - start_time,
            ttft=0.0,
            input_tokens=0,
            output_tokens=0,
            tokens_per_sec=0.0,
            success=False,
            error=str(e),
        )


async def run_benchmark(
    url: str,
    model: str,
    concurrency: int,
    num_requests: int,
    input_len: int,
    output_len: int,
    api_key: Optional[str] = None,
    parallelism: str = "",
) -> BenchmarkResult:
    """Run benchmark at a specific concurrency level."""
    prompt = generate_prompt(input_len)
    semaphore = asyncio.Semaphore(concurrency)

    connector = aiohttp.TCPConnector(limit=concurrency + 10)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Warmup: send 2 requests
        print(f"  Warming up with 2 requests...", end="", flush=True)
        warmup_tasks = [
            send_request(session, url, model, prompt, output_len, api_key)
            for _ in range(2)
        ]
        await asyncio.gather(*warmup_tasks)
        print(" done")

        # Actual benchmark
        print(
            f"  Running {num_requests} requests at concurrency {concurrency}...",
            end="",
            flush=True,
        )
        start_time = time.perf_counter()
        tasks = [
            send_request(session, url, model, prompt, output_len, api_key, semaphore)
            for _ in range(num_requests)
        ]
        results = await asyncio.gather(*tasks)
        total_duration = time.perf_counter() - start_time
        print(f" done ({total_duration:.1f}s)")

    # Aggregate results
    successful = [r for r in results if r.success]
    failed = [r for r in results if not r.success]

    if not successful:
        print(f"  WARNING: All {len(failed)} requests failed!")
        if failed:
            print(f"  First error: {failed[0].error}")
        return BenchmarkResult(
            concurrency=concurrency,
            num_requests=num_requests,
            successful=0,
            failed=len(failed),
            total_duration=total_duration,
            requests_per_sec=0, input_tokens_per_sec=0,
            output_tokens_per_sec=0, total_tokens_per_sec=0,
            latency_p50=0, latency_p95=0, latency_p99=0,
            latency_mean=0, latency_min=0, latency_max=0,
            ttft_p50=0, ttft_p95=0, ttft_p99=0, ttft_mean=0,
            input_len=input_len, output_len=output_len,
            model=model, endpoint=url, parallelism=parallelism,
        )

    latencies = [r.total_latency for r in successful]
    ttfts = [r.ttft for r in successful if r.ttft > 0]
    total_input = sum(r.input_tokens for r in successful)
    total_output = sum(r.output_tokens for r in successful)

    return BenchmarkResult(
        concurrency=concurrency,
        num_requests=num_requests,
        successful=len(successful),
        failed=len(failed),
        total_duration=total_duration,
        requests_per_sec=len(successful) / total_duration,
        input_tokens_per_sec=total_input / total_duration,
        output_tokens_per_sec=total_output / total_duration,
        total_tokens_per_sec=(total_input + total_output) / total_duration,
        latency_p50=percentile(latencies, 50),
        latency_p95=percentile(latencies, 95),
        latency_p99=percentile(latencies, 99),
        latency_mean=statistics.mean(latencies),
        latency_min=min(latencies),
        latency_max=max(latencies),
        ttft_p50=percentile(ttfts, 50) if ttfts else 0,
        ttft_p95=percentile(ttfts, 95) if ttfts else 0,
        ttft_p99=percentile(ttfts, 99) if ttfts else 0,
        ttft_mean=statistics.mean(ttfts) if ttfts else 0,
        input_len=input_len,
        output_len=output_len,
        model=model,
        endpoint=url,
        parallelism=parallelism,
    )


def print_results_table(results: list[BenchmarkResult], title: str = ""):
    """Print results as a human-readable table."""
    if title:
        print(f"\n{'=' * 100}")
        print(f"  {title}")
        print(f"{'=' * 100}")

    if not results:
        print("  No results to display.")
        return

    r0 = results[0]
    print(f"  Model:      {r0.model}")
    print(f"  Endpoint:   {r0.endpoint}")
    print(f"  Input len:  ~{r0.input_len} tokens")
    print(f"  Output len: {r0.output_len} tokens (max)")
    if r0.parallelism:
        print(f"  Parallelism: {r0.parallelism}")
    print()

    # Header
    header = (
        f"{'Conc':>6} | {'Reqs':>6} | {'OK':>5} | {'Fail':>5} | "
        f"{'Req/s':>8} | {'Out tok/s':>10} | "
        f"{'Lat p50':>8} | {'Lat p95':>8} | {'Lat p99':>8} | "
        f"{'TTFT p50':>9} | {'TTFT p95':>9}"
    )
    print(f"  {header}")
    print(f"  {'-' * len(header)}")

    for r in results:
        row = (
            f"{r.concurrency:>6} | {r.num_requests:>6} | {r.successful:>5} | "
            f"{r.failed:>5} | {r.requests_per_sec:>8.2f} | "
            f"{r.output_tokens_per_sec:>10.1f} | "
            f"{r.latency_p50:>7.3f}s | {r.latency_p95:>7.3f}s | "
            f"{r.latency_p99:>7.3f}s | {r.ttft_p50:>8.3f}s | "
            f"{r.ttft_p95:>8.3f}s"
        )
        print(f"  {row}")

    print()


def print_comparison_table(pp_results: list, tp_results: list):
    """Print side-by-side PP vs TP comparison."""
    print(f"\n{'=' * 110}")
    print("  Pipeline Parallelism (PP) vs Tensor Parallelism (TP) Comparison")
    print(f"{'=' * 110}")

    if pp_results:
        print(f"  PP Endpoint: {pp_results[0].endpoint}")
    if tp_results:
        print(f"  TP Endpoint: {tp_results[0].endpoint}")
    print()

    header = (
        f"{'Conc':>6} | "
        f"{'PP tok/s':>10} | {'PP p50':>8} | {'PP p95':>8} | "
        f"{'TP tok/s':>10} | {'TP p50':>8} | {'TP p95':>8} | "
        f"{'Winner':>10} | {'Delta':>8}"
    )
    print(f"  {header}")
    print(f"  {'-' * len(header)}")

    pp_by_conc = {r.concurrency: r for r in pp_results}
    tp_by_conc = {r.concurrency: r for r in tp_results}
    all_conc = sorted(set(list(pp_by_conc.keys()) + list(tp_by_conc.keys())))

    for conc in all_conc:
        pp = pp_by_conc.get(conc)
        tp = tp_by_conc.get(conc)

        pp_tps = pp.output_tokens_per_sec if pp else 0
        pp_p50 = pp.latency_p50 if pp else 0
        pp_p95 = pp.latency_p95 if pp else 0
        tp_tps = tp.output_tokens_per_sec if tp else 0
        tp_p50 = tp.latency_p50 if tp else 0
        tp_p95 = tp.latency_p95 if tp else 0

        if pp_tps > tp_tps:
            winner = "PP"
            delta = f"+{((pp_tps / tp_tps - 1) * 100):.1f}%" if tp_tps > 0 else "N/A"
        elif tp_tps > pp_tps:
            winner = "TP"
            delta = f"+{((tp_tps / pp_tps - 1) * 100):.1f}%" if pp_tps > 0 else "N/A"
        else:
            winner = "Tie"
            delta = "0%"

        row = (
            f"{conc:>6} | "
            f"{pp_tps:>10.1f} | {pp_p50:>7.3f}s | {pp_p95:>7.3f}s | "
            f"{tp_tps:>10.1f} | {tp_p50:>7.3f}s | {tp_p95:>7.3f}s | "
            f"{winner:>10} | {delta:>8}"
        )
        print(f"  {row}")

    print()
    print("  Key insight: PP typically wins at HIGH concurrency (multi-user serving)")
    print("  because it fills pipeline bubbles with other users' requests.")
    print("  TP typically wins at LOW concurrency (single-user, latency-sensitive)")
    print("  because all GPUs work on every token simultaneously.")
    print()


async def check_health(url: str) -> bool:
    """Check if the vLLM server is healthy."""
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{url}/health", timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                return response.status == 200
    except Exception:
        return False


async def get_model_name(url: str, api_key: Optional[str] = None) -> Optional[str]:
    """Get the model name from the server."""
    try:
        headers = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{url}/v1/models",
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as response:
                if response.status == 200:
                    data = await response.json()
                    if data.get("data"):
                        return data["data"][0]["id"]
    except Exception:
        pass
    return None


async def main():
    parser = argparse.ArgumentParser(
        description="Petronella Technology Group - vLLM Inference Benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --url http://localhost:8000
  %(prog)s --url http://localhost:8000 --concurrency 1,4,16,64
  %(prog)s --compare --pp-url http://localhost:8000 --tp-url http://localhost:8001
  %(prog)s --url http://localhost:8000 --output results.json

Documentation: https://petronellatech.com/hardware/tensor-vs-pipeline-parallelism/
        """,
    )

    # Single endpoint
    parser.add_argument("--url", type=str, help="vLLM server URL")
    parser.add_argument("--api-key", type=str, help="API key for authentication")

    # Comparison mode
    parser.add_argument(
        "--compare", action="store_true", help="Compare PP vs TP endpoints"
    )
    parser.add_argument("--pp-url", type=str, help="Pipeline parallel endpoint URL")
    parser.add_argument("--tp-url", type=str, help="Tensor parallel endpoint URL")

    # Request configuration
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model name (auto-detected from server if not specified)",
    )
    parser.add_argument(
        "--input-len", type=int, default=512,
        help="Approximate input length in tokens (default: 512)",
    )
    parser.add_argument(
        "--output-len", type=int, default=256,
        help="Maximum output tokens (default: 256)",
    )
    parser.add_argument(
        "--num-requests", type=int, default=100,
        help="Number of requests per concurrency level (default: 100)",
    )
    parser.add_argument(
        "--concurrency", type=str, default="1,4,8,16,32",
        help="Comma-separated concurrency levels (default: 1,4,8,16,32)",
    )

    # Output
    parser.add_argument(
        "--output", type=str, default=None,
        help="Save results to JSON file",
    )

    args = parser.parse_args()
    concurrency_levels = [int(c.strip()) for c in args.concurrency.split(",")]

    print()
    print("=" * 70)
    print("  Petronella Technology Group - vLLM Inference Benchmark")
    print("=" * 70)
    print()

    if args.compare:
        if not args.pp_url or not args.tp_url:
            parser.error("--compare requires --pp-url and --tp-url")

        # Check health
        for label, url in [("PP", args.pp_url), ("TP", args.tp_url)]:
            healthy = await check_health(url)
            if not healthy:
                print(f"ERROR: {label} server at {url} is not healthy")
                sys.exit(1)
            print(f"  {label} server at {url} is healthy")

        # Auto-detect model
        model = args.model or await get_model_name(args.pp_url, args.api_key) or "unknown"
        print(f"  Model: {model}")
        print()

        pp_results = []
        tp_results = []

        for conc in concurrency_levels:
            print(f"\n--- Concurrency: {conc} ---")
            print("  [PP]")
            pp_result = await run_benchmark(
                args.pp_url, model, conc, args.num_requests,
                args.input_len, args.output_len, args.api_key, "pipeline",
            )
            pp_results.append(pp_result)

            print("  [TP]")
            tp_result = await run_benchmark(
                args.tp_url, model, conc, args.num_requests,
                args.input_len, args.output_len, args.api_key, "tensor",
            )
            tp_results.append(tp_result)

        print_results_table(pp_results, "Pipeline Parallelism (PP) Results")
        print_results_table(tp_results, "Tensor Parallelism (TP) Results")
        print_comparison_table(pp_results, tp_results)

        if args.output:
            output_data = {
                "benchmark": "vllm-pp-vs-tp",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": {
                    "model": model,
                    "input_len": args.input_len,
                    "output_len": args.output_len,
                    "num_requests": args.num_requests,
                    "concurrency_levels": concurrency_levels,
                },
                "pp_results": [asdict(r) for r in pp_results],
                "tp_results": [asdict(r) for r in tp_results],
            }
            with open(args.output, "w") as f:
                json.dump(output_data, f, indent=2)
            print(f"  Results saved to {args.output}")

    else:
        if not args.url:
            parser.error("--url is required (or use --compare mode)")

        healthy = await check_health(args.url)
        if not healthy:
            print(f"ERROR: Server at {args.url} is not healthy")
            sys.exit(1)
        print(f"  Server at {args.url} is healthy")

        model = args.model or await get_model_name(args.url, args.api_key) or "unknown"
        print(f"  Model: {model}")
        print()

        results = []
        for conc in concurrency_levels:
            print(f"\n--- Concurrency: {conc} ---")
            result = await run_benchmark(
                args.url, model, conc, args.num_requests,
                args.input_len, args.output_len, args.api_key,
            )
            results.append(result)

        print_results_table(results, "Benchmark Results")

        if args.output:
            output_data = {
                "benchmark": "vllm-inference",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "config": {
                    "model": model,
                    "input_len": args.input_len,
                    "output_len": args.output_len,
                    "num_requests": args.num_requests,
                    "concurrency_levels": concurrency_levels,
                },
                "results": [asdict(r) for r in results],
            }
            with open(args.output, "w") as f:
                json.dump(output_data, f, indent=2)
            print(f"  Results saved to {args.output}")

    print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
