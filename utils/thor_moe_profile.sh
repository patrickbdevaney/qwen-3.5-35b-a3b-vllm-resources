#!/bin/bash
# thor_moe_profile.sh
#
# Bulletproof MoE kernel profiler for Qwen3.5-35B-A3B-NVFP4 on NVIDIA Jetson Thor.
#
# Strategy:
#   1. Inspect the exact CLI of benchmark_moe.py inside your container
#   2. Auto-detect the correct flag names for your vLLM build
#   3. Call benchmark_moe.py --tune directly — no custom Python needed
#   4. Copy the result to ~/moe-configs/ and validate
#
# Usage:
#   chmod +x thor_moe_profile.sh
#   ./thor_moe_profile.sh
#
# Output:
#   ~/moe-configs/E=256,N=512,device_name=NVIDIA_Thor.json
#
# Runtime: 60-180 minutes. Run overnight.

set -euo pipefail

IMAGE="vllm-thor:qwen35-latest"
MOE_CONFIGS="$HOME/moe-configs"

# Qwen3.5-35B-A3B architecture — fixed, do not change
NUM_EXPERTS=256
INTERMEDIATE_SIZE=512   # moe_intermediate_size from config.json
HIDDEN_SIZE=4096
TOPK=8

# Internal path where benchmark_moe.py writes configs by default
INTERNAL_CONFIGS="/tmp/vllm/vllm/model_executor/layers/fused_moe/configs"

echo "======================================================================="
echo "Thor MoE Kernel Profiler"
echo "Model: Qwen3.5-35B-A3B-NVFP4"
echo "Dims:  E=${NUM_EXPERTS}, N=${INTERMEDIATE_SIZE}, K=${HIDDEN_SIZE}, top_k=${TOPK}"
echo "======================================================================="
echo ""

mkdir -p "$MOE_CONFIGS"

# ── Step 1: Read the --help output from inside the container ─────────────────
echo "=== Step 1: Reading benchmark_moe.py --help ==="
HELP_OUTPUT=$(docker run --rm \
  vllm-thor:qwen35-latest \
  python3 /tmp/vllm/benchmarks/kernels/benchmark_moe.py --help 2>/dev/null || true)
echo "$HELP_OUTPUT"
echo "$HELP_OUTPUT" > /tmp/benchmark_moe_help.txt
echo ""

# ── Step 2: Auto-detect flag names ───────────────────────────────────────────
echo "=== Step 2: Auto-detecting flag names ==="

flag() {
    # Usage: flag "primary" "fallback" "default"
    if echo "$HELP_OUTPUT" | grep -qE -- "$1"; then echo "$1"
    elif echo "$HELP_OUTPUT" | grep -qE -- "$2"; then echo "$2"
    else echo "$3"; fi
}

TUNE_FLAG=$(flag    "--tune"                    "--do-tune"              "--tune")
EXPERTS_FLAG=$(flag "--num-experts"             "--num_experts"          "--num-experts")
INT_FLAG=$(flag     "--shard-intermediate-size" "--intermediate-size"    "--intermediate-size")
HIDDEN_FLAG=$(flag  "--hidden-size"             "--hidden_size"          "--hidden-size")
TOPK_FLAG=$(flag    "--top-k"                   "--topk"                 "--top-k")

# save-dir is optional — only add it if the flag exists
if echo "$HELP_OUTPUT" | grep -q -- "--save-dir"; then
    SAVE_FLAG="--save-dir /moe-configs"
elif echo "$HELP_OUTPUT" | grep -q -- "--save_dir"; then
    SAVE_FLAG="--save_dir /moe-configs"
else
    SAVE_FLAG=""
fi

echo "  $TUNE_FLAG  $EXPERTS_FLAG $NUM_EXPERTS  $INT_FLAG $INTERMEDIATE_SIZE  $HIDDEN_FLAG $HIDDEN_SIZE  $TOPK_FLAG $TOPK  $SAVE_FLAG"
echo ""

# ── Step 3: Back up existing config ──────────────────────────────────────────
EXPECTED_OUTPUT="$MOE_CONFIGS/E=${NUM_EXPERTS},N=${INTERMEDIATE_SIZE},device_name=NVIDIA_Thor.json"
if [ -f "$EXPECTED_OUTPUT" ]; then
    cp "$EXPECTED_OUTPUT" "${EXPECTED_OUTPUT%.json}.h100-proxy-backup.json"
    echo "Backed up existing config."
fi

# ── Step 4: Run the profiler inside the container ────────────────────────────
echo "=== Step 4: Running profiler (60-180 min) ==="
echo ""

docker run --rm -it \
  --name thor-moe-profiler \
  --runtime nvidia \
  --gpus all \
  --ipc=host \
  -v "$MOE_CONFIGS:/moe-configs" \
  "$IMAGE" \
  bash -c "
    echo 'GPU:' && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
    echo ''

    python3 /tmp/vllm/benchmarks/kernels/benchmark_moe.py \
      $EXPERTS_FLAG $NUM_EXPERTS \
      $INT_FLAG $INTERMEDIATE_SIZE \
      $HIDDEN_FLAG $HIDDEN_SIZE \
      $TOPK_FLAG $TOPK \
      --dtype auto \
      $TUNE_FLAG \
      $SAVE_FLAG \
      2>&1 | tee /moe-configs/profiler_run.log

    echo ''
    echo '=== Checking output ==='

    # Copy from internal dir if save-dir wasn't supported
    FOUND=\$(find $INTERNAL_CONFIGS -name '*Thor*' 2>/dev/null | head -1 || true)
    if [ -n \"\$FOUND\" ]; then
        echo \"Found in internal dir: \$FOUND\"
        cp \"\$FOUND\" /moe-configs/
        echo 'Copied to /moe-configs/'
    fi

    echo ''
    echo '/moe-configs contents:'
    ls -la /moe-configs/
  " || {
    echo ""
    echo "ERROR: Profiler exited with error. Check log:"
    echo "  $MOE_CONFIGS/profiler_run.log"
    echo ""
    echo "Most likely cause: wrong flag names for your vLLM build."
    echo "Help output saved to: /tmp/benchmark_moe_help.txt"
    echo ""
    echo "Run this to inspect manually:"
    echo "  docker run --rm vllm-thor:qwen35-latest \\"
    echo "    python3 /tmp/vllm/benchmarks/kernels/benchmark_moe.py --help"
    exit 1
  }

# ── Step 5: Validate output ───────────────────────────────────────────────────
echo ""
echo "=== Step 5: Validating output ==="

THOR_CONFIG=$(find "$MOE_CONFIGS" -name "*Thor*" -name "*.json" \
  ! -name "*.backup*" ! -name "*h100*" 2>/dev/null | head -1 || true)

if [ -z "$THOR_CONFIG" ]; then
    echo "ERROR: No Thor config JSON found in $MOE_CONFIGS"
    echo "Check: $MOE_CONFIGS/profiler_run.log"
    exit 1
fi

echo "Config file: $THOR_CONFIG"
python3 << PYEOF
import json, sys

path = "$THOR_CONFIG"
data = json.load(open(path))
sizes = sorted(int(k) for k in data.keys())
print(f"Valid JSON: {len(data)} entries, batch sizes: {sizes}")
print()
print("Small-batch configs (critical for MTP decode at M=1-8):")
for k in ['1','2','4','8','16','32']:
    if k in data:
        c = data[k]
        print(f"  M={k:4s}  BM={c.get('BLOCK_SIZE_M','?'):3}  "
              f"BN={c.get('BLOCK_SIZE_N','?'):3}  "
              f"BK={c.get('BLOCK_SIZE_K','?'):3}  "
              f"warps={c.get('num_warps','?')}  "
              f"stages={c.get('num_stages','?')}")
PYEOF

# Ensure it's at the expected path
if [ "$THOR_CONFIG" != "$EXPECTED_OUTPUT" ]; then
    cp "$THOR_CONFIG" "$EXPECTED_OUTPUT"
    echo ""
    echo "Renamed to: $EXPECTED_OUTPUT"
fi

echo ""
echo "======================================================================="
echo "SUCCESS. Thor MoE config is ready."
echo ""
echo "Next step:"
echo "  ./serve_35b_executor.sh"
echo ""
echo "Confirm tuning is active — look for this in startup log:"
echo "  Using configuration from ...NVIDIA_Thor.json for MoE layer."
echo ""
echo "If you still see 'Using default MoE config' — the VLLM_TUNED_CONFIG_FOLDER"
echo "env var in serve_35b_executor.sh points vLLM to ~/moe-configs/ which"
echo "overrides the internal path. Both should work."
echo "======================================================================="