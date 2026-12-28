#!/usr/bin/env bash
# =============================================================================
# Petronella Technology Group - GPU Health Check for vLLM Deployments
# =============================================================================
#
# Verifies GPU health before starting or during vLLM inference workloads.
# Checks: GPU availability, driver version, memory, temperature, ECC errors,
# NVLink status, PCIe bandwidth, and vLLM server health.
#
# Usage:
#   ./health-check.sh                    # Full health check
#   ./health-check.sh --quick            # Quick check (skip bandwidth test)
#   ./health-check.sh --vllm-url http://localhost:8000  # Include vLLM check
#
# Exit codes:
#   0 = All checks passed
#   1 = Critical failure (do not start vLLM)
#   2 = Warning (vLLM may run but with degraded performance)
#
# Docs: https://petronellatech.com/hardware/ai-development-systems/
# =============================================================================

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

QUICK=false
VLLM_URL=""
EXIT_CODE=0

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)     QUICK=true; shift ;;
        --vllm-url)  VLLM_URL="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--quick] [--vllm-url URL]"
            echo ""
            echo "Options:"
            echo "  --quick           Skip bandwidth tests"
            echo "  --vllm-url URL    Also check vLLM server health"
            exit 0
            ;;
        *)           echo "Unknown option: $1"; exit 1 ;;
    esac
done

log_pass() { echo -e "  ${GREEN}[PASS]${NC} $1"; }
log_warn() { echo -e "  ${YELLOW}[WARN]${NC} $1"; EXIT_CODE=2; }
log_fail() { echo -e "  ${RED}[FAIL]${NC} $1"; EXIT_CODE=1; }
log_info() { echo -e "  ${BLUE}[INFO]${NC} $1"; }

echo ""
echo "============================================================"
echo "  Petronella Technology Group - GPU Health Check"
echo "============================================================"
echo "  Date: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
echo ""

# ---------------------------------------------------------------------------
# 1. NVIDIA Driver
# ---------------------------------------------------------------------------
echo "--- NVIDIA Driver ---"

if ! command -v nvidia-smi &>/dev/null; then
    log_fail "nvidia-smi not found. NVIDIA driver is not installed."
    echo ""
    echo "CRITICAL: Cannot proceed without NVIDIA driver."
    exit 1
fi

DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
CUDA_VERSION=$(nvidia-smi --query-gpu=cuda_version --format=csv,noheader | head -1 2>/dev/null || echo "N/A")
log_pass "NVIDIA driver version: $DRIVER_VERSION"
log_info "CUDA version: $CUDA_VERSION"

# Check minimum driver version for vLLM
# CUDA 13 images (current vllm/vllm-openai:latest) need driver 580+.
DRIVER_MAJOR=$(echo "$DRIVER_VERSION" | cut -d. -f1)
if [[ "$DRIVER_MAJOR" -lt 535 ]]; then
    log_warn "Driver $DRIVER_VERSION is old. vLLM recommends 535+ for best compatibility."
elif [[ "$DRIVER_MAJOR" -lt 580 ]]; then
    log_warn "Driver $DRIVER_VERSION is below 580. Use a CUDA 12.x vLLM image (for example *-cu129), not the default CUDA 13 image."
else
    log_pass "Driver $DRIVER_VERSION supports CUDA 13 vLLM images"
fi

# ---------------------------------------------------------------------------
# 2. GPU Detection
# ---------------------------------------------------------------------------
echo ""
echo "--- GPU Detection ---"

GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)
log_info "GPUs detected: $GPU_COUNT"

nvidia-smi --query-gpu=index,name,memory.total,pci.bus_id --format=csv,noheader | while IFS=',' read -r idx name mem bus; do
    log_info "  GPU $idx:$(echo "$name" | xargs) | $(echo "$mem" | xargs) |$(echo "$bus" | xargs)"
done

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | xargs)
GPU_MEM_TOTAL=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | xargs)
if [[ "$GPU_NAME" == *"4090"* ]]; then
    log_info "RTX 4090 detected (${GPU_MEM_TOTAL} MiB). Use docker-compose/docker-compose.yml for 2-GPU hosts."
    log_info "70B BF16 models need quantization (AWQ/GPTQ) on 24GB cards."
fi
if [[ "$GPU_COUNT" -ge 2 ]]; then
    BUS_IDS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | awk -F: '{print $2}' | sort -u | wc -l)
    if [[ "$BUS_IDS" -gt 1 ]]; then
        log_info "GPUs span multiple PCI domains -- typical of dual-socket servers. Prefer Pipeline Parallelism."
    fi
fi

# ---------------------------------------------------------------------------
# 3. GPU Memory
# ---------------------------------------------------------------------------
echo ""
echo "--- GPU Memory ---"

nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free --format=csv,noheader | while IFS=',' read -r idx used total free; do
    used_val=$(echo "$used" | grep -oP '\d+')
    total_val=$(echo "$total" | grep -oP '\d+')
    free_val=$(echo "$free" | grep -oP '\d+')
    pct_used=$((used_val * 100 / total_val))

    if [[ $pct_used -gt 90 ]]; then
        echo -e "  ${RED}[FAIL]${NC} GPU $idx: ${used_val}MiB / ${total_val}MiB (${pct_used}% used) -- insufficient free memory"
        EXIT_CODE=1
    elif [[ $pct_used -gt 50 ]]; then
        echo -e "  ${YELLOW}[WARN]${NC} GPU $idx: ${used_val}MiB / ${total_val}MiB (${pct_used}% used) -- other processes using GPU"
    else
        echo -e "  ${GREEN}[PASS]${NC} GPU $idx: ${used_val}MiB / ${total_val}MiB (${pct_used}% used)"
    fi
done

# Display stacks (Xorg) show up as Type G, not compute apps, and reduce usable VRAM.
GRAPHICS_PROCS=$(nvidia-smi 2>/dev/null | grep -E 'Xorg|gnome-shell|wayland' || true)
if [[ -n "$GRAPHICS_PROCS" ]]; then
    log_warn "Graphics processes detected on the GPU. RTX 4090 hosts should keep gpu_memory_utilization around 0.85."
fi

# ---------------------------------------------------------------------------
# 4. GPU Temperature
# ---------------------------------------------------------------------------
echo ""
echo "--- GPU Temperature ---"

nvidia-smi --query-gpu=index,temperature.gpu,temperature.memory --format=csv,noheader 2>/dev/null | while IFS=',' read -r idx temp_gpu temp_mem; do
    temp_val=$(echo "$temp_gpu" | grep -oP '\d+')
    temp_mem_val=$(echo "$temp_mem" | grep -oP '\d+' || echo "N/A")

    if [[ "$temp_val" -gt 85 ]]; then
        echo -e "  ${RED}[FAIL]${NC} GPU $idx: ${temp_val}C (GPU) / ${temp_mem_val}C (MEM) -- thermal throttling likely"
        EXIT_CODE=1
    elif [[ "$temp_val" -gt 75 ]]; then
        echo -e "  ${YELLOW}[WARN]${NC} GPU $idx: ${temp_val}C (GPU) / ${temp_mem_val}C (MEM) -- running warm"
    else
        echo -e "  ${GREEN}[PASS]${NC} GPU $idx: ${temp_val}C (GPU) / ${temp_mem_val}C (MEM)"
    fi
done

# ---------------------------------------------------------------------------
# 5. ECC Errors
# ---------------------------------------------------------------------------
echo ""
echo "--- ECC Memory Errors ---"

HAS_ECC=$(nvidia-smi --query-gpu=ecc.mode.current --format=csv,noheader 2>/dev/null | head -1 || echo "N/A")
if [[ "$HAS_ECC" == *"Enabled"* ]]; then
    log_info "ECC is enabled"

    nvidia-smi --query-gpu=index,ecc.errors.uncorrected.volatile.total --format=csv,noheader 2>/dev/null | while IFS=',' read -r idx errors; do
        err_count=$(echo "$errors" | grep -oP '\d+' || echo "0")
        if [[ "$err_count" -gt 0 ]]; then
            echo -e "  ${RED}[FAIL]${NC} GPU $idx: $err_count uncorrected ECC errors -- GPU may need replacement"
            EXIT_CODE=1
        else
            echo -e "  ${GREEN}[PASS]${NC} GPU $idx: 0 uncorrected ECC errors"
        fi
    done
else
    log_info "ECC not available or disabled (normal for consumer GPUs)"
fi

# ---------------------------------------------------------------------------
# 6. NVLink Status (if available)
# ---------------------------------------------------------------------------
echo ""
echo "--- NVLink Status ---"

if nvidia-smi nvlink --status 2>/dev/null | grep -q "Link"; then
    log_pass "NVLink detected"
    nvidia-smi nvlink --status 2>/dev/null | head -20
    echo ""
    log_info "NVLink is available -- Tensor Parallelism recommended"
else
    log_info "No NVLink detected -- GPUs connected via PCIe"
    log_info "Use Pipeline Parallelism for multi-GPU deployments"
    if [[ "${GPU_NAME:-}" == *"4090"* ]] || [[ "${GPU_NAME:-}" == *"GeForce"* ]]; then
        log_info "GeForce cards have no NVLink. Keep VLLM_ENABLE_CUDA_COMPATIBILITY=0."
    fi
fi

# ---------------------------------------------------------------------------
# 7. PCIe Information
# ---------------------------------------------------------------------------
echo ""
echo "--- PCIe Configuration ---"

nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv,noheader 2>/dev/null | while IFS=',' read -r idx gen_curr gen_max width_curr width_max; do
    gen_c=$(echo "$gen_curr" | xargs)
    gen_m=$(echo "$gen_max" | xargs)
    width_c=$(echo "$width_curr" | xargs)
    width_m=$(echo "$width_max" | xargs)

    if [[ "$gen_c" != "$gen_m" ]] || [[ "$width_c" != "$width_m" ]]; then
        echo -e "  ${YELLOW}[WARN]${NC} GPU $idx: PCIe Gen${gen_c} x${width_c} (max: Gen${gen_m} x${width_m}) -- not running at full speed"
    else
        echo -e "  ${GREEN}[PASS]${NC} GPU $idx: PCIe Gen${gen_c} x${width_c}"
    fi
done

# ---------------------------------------------------------------------------
# 8. Power State
# ---------------------------------------------------------------------------
echo ""
echo "--- Power State ---"

nvidia-smi --query-gpu=index,power.draw,power.limit,clocks.current.sm,clocks.current.memory --format=csv,noheader 2>/dev/null | while IFS=',' read -r idx power_draw power_limit sm_clock mem_clock; do
    draw=$(echo "$power_draw" | grep -oP '[\d.]+' || echo "N/A")
    limit=$(echo "$power_limit" | grep -oP '[\d.]+' || echo "N/A")
    sm=$(echo "$sm_clock" | xargs)
    mem=$(echo "$mem_clock" | xargs)
    echo -e "  ${BLUE}[INFO]${NC} GPU $idx: ${draw}W / ${limit}W | SM: ${sm} | Mem: ${mem}"
done

# ---------------------------------------------------------------------------
# 9. Docker & NVIDIA Container Toolkit
# ---------------------------------------------------------------------------
echo ""
echo "--- Container Runtime ---"

if command -v docker &>/dev/null; then
    DOCKER_VERSION=$(docker --version 2>/dev/null | grep -oP '[\d.]+' | head -1)
    log_pass "Docker version: $DOCKER_VERSION"

    if docker info 2>/dev/null | grep -q "nvidia"; then
        log_pass "NVIDIA Container Toolkit is configured"
    else
        log_warn "NVIDIA runtime not found in docker info. Install nvidia-container-toolkit."
    fi
else
    log_warn "Docker not found. Required for vLLM container deployments."
fi

# ---------------------------------------------------------------------------
# 10. vLLM Server Health (if URL provided)
# ---------------------------------------------------------------------------
if [[ -n "$VLLM_URL" ]]; then
    echo ""
    echo "--- vLLM Server Health ---"

    if command -v curl &>/dev/null; then
        HTTP_CODE=$(curl -sf -o /dev/null -w '%{http_code}' "${VLLM_URL}/health" 2>/dev/null || echo "000")
        if [[ "$HTTP_CODE" == "200" ]]; then
            log_pass "vLLM server at ${VLLM_URL} is healthy (HTTP 200)"

            # Check model list
            MODELS=$(curl -sf "${VLLM_URL}/v1/models" 2>/dev/null || echo "")
            if [[ -n "$MODELS" ]]; then
                MODEL_ID=$(echo "$MODELS" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "unknown")
                log_info "Serving model: $MODEL_ID"
            fi
        elif [[ "$HTTP_CODE" == "000" ]]; then
            log_fail "vLLM server at ${VLLM_URL} is unreachable"
        else
            log_fail "vLLM server at ${VLLM_URL} returned HTTP $HTTP_CODE"
        fi
    else
        log_warn "curl not found, cannot check vLLM server"
    fi
fi

# ---------------------------------------------------------------------------
# 11. System Resources
# ---------------------------------------------------------------------------
echo ""
echo "--- System Resources ---"

# CPU
CPU_CORES=$(nproc 2>/dev/null || echo "unknown")
log_info "CPU cores: $CPU_CORES"

# RAM
if command -v free &>/dev/null; then
    TOTAL_RAM=$(free -g | awk '/^Mem:/{print $2}')
    AVAIL_RAM=$(free -g | awk '/^Mem:/{print $7}')
    log_info "RAM: ${AVAIL_RAM}GB available / ${TOTAL_RAM}GB total"

    if [[ "$AVAIL_RAM" -lt 32 ]]; then
        log_warn "Low available RAM (${AVAIL_RAM}GB). vLLM needs CPU memory for swap space."
    fi
fi

# Disk space for model cache
if [[ -d "/models" ]]; then
    DISK_AVAIL=$(df -BG /models 2>/dev/null | awk 'NR==2{print $4}' | tr -d 'G')
    log_info "Model cache (/models): ${DISK_AVAIL}GB available"
    if [[ "$DISK_AVAIL" -lt 100 ]]; then
        log_warn "Low disk space for model cache. Large models need 100-800GB."
    fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
if [[ $EXIT_CODE -eq 0 ]]; then
    echo -e "  ${GREEN}ALL CHECKS PASSED${NC} -- System is ready for vLLM deployment"
elif [[ $EXIT_CODE -eq 2 ]]; then
    echo -e "  ${YELLOW}WARNINGS DETECTED${NC} -- vLLM may run with degraded performance"
else
    echo -e "  ${RED}CRITICAL ISSUES${NC} -- Resolve errors before starting vLLM"
fi
echo "============================================================"
echo ""

exit $EXIT_CODE
