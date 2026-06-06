#!/bin/bash
# serve.sh — Qwen3.5-35B-A3B-NVFP4 on Jetson Thor (SM110/compute_110a)
# vLLM 0.16.2
#
# Usage: ./serve.sh [standalone|mtp2|coexist]
#
# ── PERFORMANCE HISTORY ────────────────────────────────────────────────────
# MTP=1 session (03-03-2026, container 956fa017427a):
#   Config: MTP=1, capture=[2,4,6,8,16,32], NO pass_config, latency backend
#   Result: 37.4 t/s base, 93.8% acceptance, 1.94 mean length → ~72 t/s effective
#   Peak:   ~85 t/s during dense code generation
#
# MTP=2 session (03-03-2026, same day):
#   Config: MTP=2, capture=[3,6,9,12,24,33], NO pass_config, latency backend
#   Result: 44-55 t/s sustained, peak 55.4 t/s (0.954/0.887 per-position accept)
#   Note:   MTP=2 superior for code, MTP=1 superior for pure prose throughput
#
# BANDWIDTH CEILING: ~89 t/s theoretical max (273 GB/s / ~23 GB/token × 2.7 avg accept)
# OBSERVED PEAK:     ~85 t/s = ~95.5% of theoretical ceiling
# ────────────────────────────────────────────────────────────────────────────
#
# ── CRITICAL CONFIG NOTES ──────────────────────────────────────────────────
# 1. NO pass_config in --compilation-config.
#    Adding fuse_norm_quant/fuse_allreduce_rms changes the torch.compile
#    cache fingerprint → forces full recompile every launch (~10 min).
#    fuse_allreduce_rms is explicitly disabled at TP=1 by vLLM anyway.
#
# 2. --max-num-seqs 1 is mandatory.
#    Any value >1 collapses MTP acceptance from 88-95% → 60-70%.
#    This is the single largest performance lever.
#
# 3. Capture sizes MUST match MTP depth (multiples of MTP+1).
#    MTP=1 → multiples of 2: [2,4,6,8,16,32]
#    MTP=2 → multiples of 3: [3,6,9,12,24,33]
#    Mismatch → verify pass falls to eager mode on non-matching sizes.
#
# 4. SM110 patch targets confirmed uv install path (not /opt/venv/).
#    If image is rebuilt, re-find path with:
#    docker exec vllm-executor find / -name "flashinfer_fp4_moe.py" 2>/dev/null

set -euo pipefail

MODE="${1:-standalone}"

# ── Paths ─────────────────────────────────────────────────────────────────
MODEL_PATH="$HOME/Qwen3.5-35B-A3B-NVFP4"
VLLM_CACHE="$HOME/thor-vllm-cache/vllm"
FLASHINFER_CACHE="$HOME/thor-vllm-cache/flashinfer"
TORCH_CACHE="$HOME/thor-vllm-cache/torch"
MOE_CONFIGS="$HOME/moe-configs"
PROFILE_BACKUP="$HOME/Thor_MoE_profile_backup_2026-03-03.json"
PROFILE_TARGET="$MOE_CONFIGS/E=256,N=512,device_name=NVIDIA_Thor.json"
PATCH_SCRIPT="$HOME/thor-vllm-cache/patch_sm110.py"
IMAGE="vllm-thor:qwen35-latest"
PORT=8001

mkdir -p "$VLLM_CACHE" "$FLASHINFER_CACHE" "$TORCH_CACHE" "$MOE_CONFIGS"

# ── SM110 patch script ─────────────────────────────────────────────────────
# Written fresh each launch to ensure it's never stale.
# Fixes is_device_capability_family(100) to also accept SM110.
cp "$(dirname "$0")/patches/patch_sm110.py" "$PATCH_SCRIPT"

# ── Triton MoE profile ─────────────────────────────────────────────────────
# E=256,N=512 tuned for Qwen3.5-35B expert configuration on Thor.
# 18 entries covering batch sizes from decode steps through prefill.
if [ ! -f "$PROFILE_TARGET" ] && [ -f "$PROFILE_BACKUP" ]; then
    cp "$PROFILE_BACKUP" "$PROFILE_TARGET"
    echo "Triton profile injected from backup"
elif [ -f "$PROFILE_TARGET" ]; then
    ENTRIES=$(python3 -c "import json; print(len(json.load(open('$PROFILE_TARGET'))))" 2>/dev/null || echo "?")
    echo "Triton profile present ($ENTRIES entries)"
else
    echo "WARNING: No Triton MoE profile found — using heuristic defaults (slower)"
    echo "  Expected: $PROFILE_TARGET"
    echo "  See: triton/TUNING.md to regenerate"
fi

# ── Mode selection ─────────────────────────────────────────────────────────
case "$MODE" in
standalone)
    # Original high-throughput config. 37.4 t/s base, 93.8% accept → ~72 t/s effective
    GPU_UTIL=0.72; MAX_MODEL_LEN=16384; MTP_TOKENS=1
    CAPTURE_SIZES='[2,4,6,8,16,32]'
    echo "Mode: standalone | util=0.72 | ctx=16k | MTP=1"
    echo "  37.4 t/s base × 1.94 mean accept = ~72 t/s effective (03-03 measured)"
    echo "  For code-heavy workloads: ./serve.sh mtp2"
    ;;
mtp2)
    # MTP=2 for higher ceiling on structured/code output
    # Sustained 44-55 t/s, peak 55.4 t/s at 92.1% acceptance (03-03 measured)
    GPU_UTIL=0.72; MAX_MODEL_LEN=16384; MTP_TOKENS=2
    CAPTURE_SIZES='[3,6,9,12,24,33]'  # Must be multiples of 3 for MTP=2 verify pass
    echo "Mode: mtp2 | util=0.72 | ctx=16k | MTP=2"
    echo "  44-55 t/s sustained | peak ~85 t/s on code (03-03 measured)"
    ;;
coexist)
    # Reduced resources for GPU sharing with other processes
    GPU_UTIL=0.37; MAX_MODEL_LEN=8192; MTP_TOKENS=1
    CAPTURE_SIZES='[2,4,6,8,16,32]'
    echo "Mode: coexist | util=0.37 | ctx=8k | MTP=1 (GPU shared)"
    ;;
*)
    echo "Usage: $0 [standalone|mtp2|coexist]"
    echo ""
    echo "  standalone  MTP=1, proven 72-85 t/s config (best general use)"
    echo "  mtp2        MTP=2, 44-55 t/s sustained, ~85 t/s code burst"
    echo "  coexist     MTP=1, half GPU util for shared operation"
    exit 1
    ;;
esac

# ── Preflight checks ───────────────────────────────────────────────────────
echo ""
echo "=== Preflight ==="

[ ! -d "$MODEL_PATH" ] && { echo "ERROR: Model not found at $MODEL_PATH"; exit 1; }
! docker image inspect "$IMAGE" &>/dev/null && { echo "ERROR: Docker image not found: $IMAGE"; exit 1; }

# Detect MTP method from model config (mtp vs qwen3_next_mtp for newer variants)
MTP_METHOD=$(python3 -c "
import json, sys
try:
    c = json.load(open('$MODEL_PATH/config.json'))
    arch = c.get('architectures', [''])[0]
    mt = c.get('model_type', '')
    print('qwen3_next_mtp' if ('Next' in arch or 'next' in mt) else 'mtp')
except Exception as e:
    print('mtp', file=sys.stderr)
    print('mtp')
" 2>/dev/null || echo "mtp")
echo "MTP method: $MTP_METHOD"

# Cache warmth check
FI_OBJS=$(find "$FLASHINFER_CACHE" -name "*.o" 2>/dev/null | wc -l)
VLLM_BINS=$(find "$VLLM_CACHE" -name "*.bin" 2>/dev/null | wc -l)

if [ "$FI_OBJS" -gt 50 ]; then
    echo "FlashInfer cache: WARM ($FI_OBJS objects) — JIT compile skipped (~90 min saved)"
else
    echo "FlashInfer cache: COLD ($FI_OBJS objects)"
    echo "  WARNING: First launch will take ~90 min to JIT compile 267 CUDA objects"
    echo "  Subsequent launches will be fast (cache is persistent volume)"
fi

if [ "$VLLM_BINS" -gt 5 ]; then
    echo "torch.compile cache: WARM ($VLLM_BINS bins)"
else
    echo "torch.compile cache: COLD"
    echo "  WARNING: Will compile PIECEWISE CudaGraphs (~5-10 min)"
    echo "  Cache will be auto-saved on exit"
fi

# ── Kill stale containers ──────────────────────────────────────────────────
echo ""
echo "=== Killing stale containers ==="
docker rm -f vllm-executor vllm-debug vllm-debug2 vllm-debug3 2>/dev/null || true
sleep 2

# ── GPU flush (rustdesk-safe) ──────────────────────────────────────────────
echo ""
echo "=== Flushing GPU memory ==="
nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader 2>/dev/null || true
nvidia-smi --query-gpu=memory.total,memory.free,memory.used --format=csv,noheader 2>/dev/null || true

# Get rustdesk PIDs to protect from kill
RUSTDESK_PIDS=$(pgrep -x rustdesk 2>/dev/null | tr '\n' ' ' || true)
GPU_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -v '^$' || true)

if [ -n "$GPU_PIDS" ]; then
    for PID in $GPU_PIDS; do
        if echo "$RUSTDESK_PIDS" | grep -qw "$PID"; then
            echo "  skipping $PID (rustdesk — protected)"
        else
            sudo kill -9 "$PID" 2>/dev/null && echo "  killed GPU process $PID" || \
                echo "  could not kill $PID (may have already exited)"
        fi
    done
    sleep 3
else
    echo "  No GPU processes to flush"
fi

sudo sync && sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
sudo sysctl -w vm.drop_caches=3 2>/dev/null || true
echo "GPU after flush:"
nvidia-smi --query-gpu=memory.total,memory.free,memory.used --format=csv,noheader 2>/dev/null || true
sleep 2

# Set CPU to performance governor for minimal scheduling jitter
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor \
    >/dev/null 2>&1 && echo "CPU: set to performance governor" || \
    echo "CPU: could not set governor (non-fatal)"

# ── Build vLLM argument strings ────────────────────────────────────────────
SPEC_CONFIG="{\"method\":\"${MTP_METHOD}\",\"num_speculative_tokens\":${MTP_TOKENS}}"

# CRITICAL: No pass_config. The validated high-throughput config had empty pass_config {}.
# Adding any fuse_* flags changes the torch.compile cache key (different hash directory)
# and forces full recompilation. fuse_allreduce_rms is disabled at TP=1 anyway.
COMPILE_CONFIG="{\"cudagraph_mode\":\"PIECEWISE\",\"cudagraph_capture_sizes\":${CAPTURE_SIZES}}"

# ── Auto cache save on container exit ─────────────────────────────────────
# Fires on Ctrl+C, crash, or OOM kill.
# FlashInfer and torch caches write through to host via volume mounts in real-time.
# This trap additionally copies any remaining vllm cache artifacts.
_save_cache() {
    echo ""
    echo "=== Auto-saving caches ==="
    if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -q "^vllm-executor$"; then
        docker cp vllm-executor:/root/.cache/vllm/. "$VLLM_CACHE/" 2>/dev/null && \
            echo "  vllm: $(du -sh "$VLLM_CACHE" 2>/dev/null | cut -f1)" || \
            echo "  vllm: volume-mounted, already on disk"
        docker cp vllm-executor:/root/.cache/torch/. "$TORCH_CACHE/" 2>/dev/null || true
    else
        echo "  Caches volume-mounted — already on disk"
    fi
    echo "  FlashInfer: $(find "$FLASHINFER_CACHE" -name "*.o" 2>/dev/null | wc -l) objects"
    echo "  torch.compile: $(find "$VLLM_CACHE" -name "*.bin" 2>/dev/null | wc -l) bins"
    echo "=== Done. Next launch will be fast. ==="
}
trap _save_cache EXIT

# ── Launch ─────────────────────────────────────────────────────────────────
echo ""
echo "=== Launching (foreground — Ctrl+C to stop) ==="
echo "  mode=$MODE | ${MTP_METHOD} x${MTP_TOKENS} | util=${GPU_UTIL} | ctx=${MAX_MODEL_LEN} | port=${PORT}"
echo ""
echo "  EXPECT in logs: 'FLASHINFER_CUTLASS' or 'FLASHINFER_TRTLLM'"
echo "  FAIL indicator: 'Marlin' means SM110 patch did not apply"
echo ""
echo "  Monitor in second terminal:"
echo "    docker logs -f vllm-executor 2>&1 | grep -E 'CUTLASS|Marlin|startup|accept|throughput|ERROR'"
echo ""
echo "  Live metrics:"
echo "    curl -s http://localhost:${PORT}/metrics | grep -E 'spec_decode|generation_throughput'"
echo ""

# NOTE: docker run without exec so _save_cache trap fires on exit.
# -it attaches terminal for visible startup logs and Ctrl+C handling.
docker run --rm -it \
    --name vllm-executor \
    --runtime nvidia \
    --gpus all \
    --ipc=host \
    --network host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --shm-size=8g \
    \
    -e VLLM_USE_FLASHINFER_MOE_FP4=1 \
    -e VLLM_FLASHINFER_MOE_BACKEND=latency \
    -e VLLM_USE_FUSED_MOE_GROUPED_TOPK=1 \
    -e VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=524288000 \
    -e VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE=163840 \
    -e VLLM_CPU_OMP_THREADS_BIND=auto \
    -e HF_HUB_DISABLE_XET=1 \
    -e VLLM_TUNED_CONFIG_FOLDER=/moe-configs \
    \
    -v "${MODEL_PATH}:/model:ro" \
    -v "${VLLM_CACHE}:/root/.cache/vllm" \
    -v "${FLASHINFER_CACHE}:/root/.cache/flashinfer" \
    -v "${TORCH_CACHE}:/root/.cache/torch" \
    -v "${MOE_CONFIGS}:/moe-configs:ro" \
    -v "${PATCH_SCRIPT}:/root/patch_sm110.py:ro" \
    "${IMAGE}" \
    bash -c "python3 /root/patch_sm110.py && exec vllm serve /model \
        --host 0.0.0.0 \
        --port ${PORT} \
        --gpu-memory-utilization ${GPU_UTIL} \
        --max-model-len ${MAX_MODEL_LEN} \
        --max-num-seqs 1 \
        --max-num-batched-tokens ${MAX_MODEL_LEN} \
        --quantization compressed-tensors \
        --attention-backend FLASHINFER \
        --reasoning-parser qwen3 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --trust-remote-code \
        --no-enable-prefix-caching \
        --no-enable-chunked-prefill \
        --speculative-config '${SPEC_CONFIG}' \
        --compilation-config '${COMPILE_CONFIG}'"
