#!/usr/bin/env bash
# =============================================================================
# Petronella Technology Group - Real-Time vLLM Inference Monitor
# =============================================================================
#
# Monitors vLLM inference performance in real-time, combining GPU metrics
# with vLLM server statistics. Displays a dashboard-style view that refreshes
# at configurable intervals.
#
# Usage:
#   ./monitor-inference.sh                          # Default: localhost:8000
#   ./monitor-inference.sh --url http://gpu1:8000   # Custom URL
#   ./monitor-inference.sh --interval 5             # 5-second refresh
#   ./monitor-inference.sh --log metrics.csv        # Log metrics to CSV
#
# Docs: https://petronellatech.com/ai/ai-services/
# =============================================================================

set -euo pipefail

VLLM_URL="${VLLM_URL:-http://localhost:8000}"
INTERVAL=2
LOG_FILE=""
API_KEY="${VLLM_API_KEY:-}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --url)       VLLM_URL="$2"; shift 2 ;;
        --interval)  INTERVAL="$2"; shift 2 ;;
        --log)       LOG_FILE="$2"; shift 2 ;;
        --api-key)   API_KEY="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--url URL] [--interval SEC] [--log FILE]"
            echo ""
            echo "Options:"
            echo "  --url URL       vLLM server URL (default: http://localhost:8000)"
            echo "  --interval SEC  Refresh interval in seconds (default: 2)"
            echo "  --log FILE      Log metrics to CSV file"
            echo "  --api-key KEY   API key for authentication"
            exit 0
            ;;
        *)           echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Verify dependencies
if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found"
    exit 1
fi

if ! command -v curl &>/dev/null; then
    echo "ERROR: curl not found"
    exit 1
fi

# Initialize CSV log
if [[ -n "$LOG_FILE" ]]; then
    echo "timestamp,gpu_idx,gpu_util,gpu_mem_used,gpu_mem_total,gpu_temp,gpu_power,vllm_healthy,vllm_pending,vllm_running,vllm_gpu_cache_pct,vllm_cpu_cache_pct" > "$LOG_FILE"
    echo "Logging metrics to: $LOG_FILE"
fi

# Auth header
AUTH_HEADER=""
if [[ -n "$API_KEY" ]]; then
    AUTH_HEADER="-H 'Authorization: Bearer $API_KEY'"
fi

# Trap Ctrl+C for clean exit
trap 'echo ""; echo "Monitor stopped."; exit 0' INT

echo ""
echo "============================================================"
echo "  Petronella Technology Group - vLLM Inference Monitor"
echo "============================================================"
echo "  Server: $VLLM_URL"
echo "  Interval: ${INTERVAL}s"
echo "  Press Ctrl+C to stop"
echo ""

ITER=0
while true; do
    TIMESTAMP=$(date -u '+%Y-%m-%d %H:%M:%S UTC')
    ITER=$((ITER + 1))

    # Clear screen (keep header on first iteration)
    if [[ $ITER -gt 1 ]]; then
        clear
        echo "============================================================"
        echo "  Petronella Technology Group - vLLM Inference Monitor"
        echo "============================================================"
    fi

    echo ""
    echo "  $TIMESTAMP  (refresh: ${INTERVAL}s, iteration: $ITER)"
    echo ""

    # -----------------------------------------------------------------------
    # GPU Metrics
    # -----------------------------------------------------------------------
    echo "  --- GPU Status ---"
    printf "  %-6s %-28s %8s %18s %8s %10s %10s\n" \
        "GPU" "Name" "Util%" "Memory" "Temp" "Power" "Fan%"
    printf "  %-6s %-28s %8s %18s %8s %10s %10s\n" \
        "---" "---" "---" "---" "---" "---" "---"

    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,fan.speed \
        --format=csv,noheader,nounits 2>/dev/null | while IFS=',' read -r idx name util mem_used mem_total temp power fan; do

        idx=$(echo "$idx" | xargs)
        name=$(echo "$name" | xargs | cut -c1-27)
        util=$(echo "$util" | xargs)
        mem_used=$(echo "$mem_used" | xargs)
        mem_total=$(echo "$mem_total" | xargs)
        temp=$(echo "$temp" | xargs)
        power=$(echo "$power" | xargs)
        fan=$(echo "$fan" | xargs)

        # Color coding for utilization
        if [[ "$util" -gt 90 ]]; then
            util_display="\033[0;32m${util}%\033[0m"    # Green = good (high utilization)
        elif [[ "$util" -gt 50 ]]; then
            util_display="\033[0;33m${util}%\033[0m"    # Yellow = moderate
        else
            util_display="\033[0;31m${util}%\033[0m"    # Red = low (underutilized)
        fi

        # Color coding for temperature
        if [[ "$temp" -gt 85 ]]; then
            temp_display="\033[0;31m${temp}C\033[0m"    # Red = hot
        elif [[ "$temp" -gt 75 ]]; then
            temp_display="\033[0;33m${temp}C\033[0m"    # Yellow = warm
        else
            temp_display="\033[0;32m${temp}C\033[0m"    # Green = cool
        fi

        printf "  %-6s %-28s " "$idx" "$name"
        printf "%b" "$util_display"
        printf "%13s" "${mem_used}/${mem_total}MiB"
        printf "   "
        printf "%b" "$temp_display"
        printf "%10s" "${power}W"
        printf "%10s" "${fan}%"
        printf "\n"

        # Log to CSV
        if [[ -n "$LOG_FILE" ]]; then
            echo "${TIMESTAMP},${idx},${util},${mem_used},${mem_total},${temp},${power}" >> "$LOG_FILE"
        fi
    done

    # -----------------------------------------------------------------------
    # vLLM Server Metrics
    # -----------------------------------------------------------------------
    echo ""
    echo "  --- vLLM Server ---"

    # Health check
    HTTP_CODE=$(curl -sf -o /dev/null -w '%{http_code}' "${VLLM_URL}/health" 2>/dev/null || echo "000")
    if [[ "$HTTP_CODE" == "200" ]]; then
        echo -e "  Health: \033[0;32mHEALTHY\033[0m"
    else
        echo -e "  Health: \033[0;31mUNHEALTHY (HTTP $HTTP_CODE)\033[0m"
    fi

    # Try to get Prometheus metrics from vLLM
    METRICS=$(curl -sf "${VLLM_URL}/metrics" 2>/dev/null || echo "")
    if [[ -n "$METRICS" ]]; then
        # Parse key metrics
        PENDING=$(echo "$METRICS" | grep '^vllm:num_requests_waiting ' | awk '{print $2}' | head -1 || echo "N/A")
        RUNNING=$(echo "$METRICS" | grep '^vllm:num_requests_running ' | awk '{print $2}' | head -1 || echo "N/A")
        GPU_CACHE=$(echo "$METRICS" | grep '^vllm:gpu_cache_usage_perc ' | awk '{printf "%.1f", $2 * 100}' | head -1 || echo "N/A")
        CPU_CACHE=$(echo "$METRICS" | grep '^vllm:cpu_cache_usage_perc ' | awk '{printf "%.1f", $2 * 100}' | head -1 || echo "N/A")

        # Token counters (cumulative)
        PROMPT_TOKENS=$(echo "$METRICS" | grep '^vllm:prompt_tokens_total ' | awk '{print $2}' | head -1 || echo "N/A")
        GEN_TOKENS=$(echo "$METRICS" | grep '^vllm:generation_tokens_total ' | awk '{print $2}' | head -1 || echo "N/A")

        # Request latency histogram
        AVG_TTFT=$(echo "$METRICS" | grep '^vllm:time_to_first_token_seconds_sum ' | awk '{print $2}' | head -1 || echo "")
        AVG_TTFT_COUNT=$(echo "$METRICS" | grep '^vllm:time_to_first_token_seconds_count ' | awk '{print $2}' | head -1 || echo "")

        echo "  Requests:   pending=${PENDING:-0}  running=${RUNNING:-0}"
        echo "  KV Cache:   GPU=${GPU_CACHE:-N/A}%  CPU=${CPU_CACHE:-N/A}%"
        echo "  Tokens:     prompt=${PROMPT_TOKENS:-N/A}  generated=${GEN_TOKENS:-N/A}  (cumulative)"

        if [[ -n "$AVG_TTFT" ]] && [[ -n "$AVG_TTFT_COUNT" ]] && [[ "$AVG_TTFT_COUNT" != "0" ]]; then
            MEAN_TTFT=$(echo "$AVG_TTFT $AVG_TTFT_COUNT" | awk '{printf "%.3f", $1 / $2}')
            echo "  Mean TTFT:  ${MEAN_TTFT}s"
        fi

        # Alert conditions
        if [[ "$GPU_CACHE" != "N/A" ]]; then
            CACHE_INT=$(echo "$GPU_CACHE" | cut -d. -f1)
            if [[ "$CACHE_INT" -gt 95 ]]; then
                echo -e "  \033[0;31m[ALERT] GPU KV cache >95% -- requests may be queued or rejected\033[0m"
            fi
        fi

        if [[ "$PENDING" != "N/A" ]]; then
            PENDING_INT=$(echo "$PENDING" | cut -d. -f1)
            if [[ "$PENDING_INT" -gt 50 ]]; then
                echo -e "  \033[0;33m[WARN] ${PENDING_INT} requests pending -- consider scaling up\033[0m"
            fi
        fi
    else
        echo "  Metrics: unavailable (server may not expose /metrics)"
    fi

    # -----------------------------------------------------------------------
    # Inter-GPU Communication (NVLink or PCIe)
    # -----------------------------------------------------------------------
    echo ""
    echo "  --- Interconnect ---"

    if nvidia-smi nvlink --status &>/dev/null 2>&1; then
        NVLINK_ACTIVE=$(nvidia-smi nvlink --status 2>/dev/null | grep -c "active" || echo "0")
        echo "  Type: NVLink ($NVLINK_ACTIVE active links)"
        echo "  Recommendation: Tensor Parallelism optimal"
    else
        echo "  Type: PCIe"
        echo "  Recommendation: Pipeline Parallelism optimal for multi-user serving"
    fi

    # -----------------------------------------------------------------------
    # Process List
    # -----------------------------------------------------------------------
    echo ""
    echo "  --- GPU Processes ---"
    nvidia-smi --query-compute-apps=gpu_bus_id,pid,process_name,used_memory \
        --format=csv,noheader 2>/dev/null | head -10 | while IFS=',' read -r bus pid proc mem; do
        printf "  %-14s PID %-8s %-40s %s\n" \
            "$(echo "$bus" | xargs)" \
            "$(echo "$pid" | xargs)" \
            "$(echo "$proc" | xargs | rev | cut -d/ -f1 | rev | cut -c1-39)" \
            "$(echo "$mem" | xargs)"
    done

    if [[ $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l) -eq 0 ]]; then
        echo "  (no GPU processes running)"
    fi

    echo ""
    echo "  Press Ctrl+C to stop"

    sleep "$INTERVAL"
done
