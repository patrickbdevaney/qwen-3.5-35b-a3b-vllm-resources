#!/bin/bash
# serve-qwen36-production.sh
# Converged production config for Qwen3.6-35B-A3B-NVFP4 on Jetson AGX Thor (SM110),
# tuned for a 24/7 agentic-coding backend: best achievable intelligence + decode + prefill
# at long context, with the correctness/stability traps designed AROUND, not into.
#
# ── THE REASONING THIS SCRIPT ENCODES (why each choice) ───────────────────────
#
# DECODE (tok/s): bandwidth-bound at ~273 GB/s. The two real single-stream levers are
#   (1) native NVFP4 weights (vs Marlin fallback = -40-60%), and
#   (2) MTP speculative decoding (~37 -> ~70 tok/s effective, ~94% pos-1 accept).
#
# THE CENTRAL CONFLICT (resolved deliberately, not stacked):
#   MTP + quantized-KV (fp8/turboquant) + CUDA graphs = degenerate-output loops (#40880/#40831).
#   MTP also has an illegal-memory CRASH past ~25k tokens / ~1000+ generated (#40756).
#   => Resolution: run MTP with **BF16 KV** (breaks the degenerate triple, keeps graphs).
#      The #40756 long-seq crash needs a single 25k-token UNBROKEN decode, which agentic
#      tool-calling never produces (it breaks at every tool call) — so full 262k is safe for
#      the agent. Pure long-form single generations >25k tokens use maxctx-safe (MTP off).
#
# KV / CONTEXT: GatedDeltaNet hybrid -> only ~10/40 layers grow KV. Full 262k is nearly
#   free on memory (~2.7 GB actual KV at full context). So BF16 KV (2x fp8) is affordable
#   even at max context on 128GB. We get BOTH correctness (BF16 KV) AND long context.
#
# PREFILL / TTFT at long context: chunked prefill overlaps prefill with decode and bounds
#   TTFT growth on big inputs; full CUDA graphs remove per-token dispatch overhead;
#   FlashInfer is the fastest decode+FP8-capable attention backend that loads on SM110.
#
# INTELLIGENCE: NVFP4 weights preserve full model quality on this checkpoint; thinking is
#   left ON by default (max reasoning for hard coding) and made EXPLICIT in the YAML below
#   so a future edit can't silently disable it. --language-model-only avoids the SM80
#   vision-encoder crash (#38411) without costing text quality.
#
# THINKING BUDGET (the CoT-spiral fix): the per-request `thinking_budget` field caps how
#   many reasoning tokens the model spends before it must emit output. It is enforced
#   PER REQUEST by the harness, NOT here — vLLM has no server-side budget knob (by design,
#   so each request picks its own). This server already supports it because reasoning_parser
#   is qwen3 and thinking is on. The only server-side touch is the explicit default +
#   guard comment in the YAML (see default_chat_template_kwargs). Do NOT add a server-side
#   thinking_budget arg — it does not exist and will error. See CLAUDE_thinking_budget.md
#   for the harness change that actually sets the cap.
#
# ── MODES ─────────────────────────────────────────────────────────────────────
#   ./serve-qwen36-production.sh                 # 'production' (DEFAULT): 262k ctx, MTP-2, BF16 KV
#                                                #   — the converged optimum: full long-horizon
#                                                #     context AND ~42 tok/s code AND correct.
#                                                #     This is the default the agent stack expects.
#   ./serve-qwen36-production.sh agentic         # 131k ctx, MTP-2, BF16 KV — lighter capture
#   ./serve-qwen36-production.sh longctx         # 262k ctx, MTP-2 — explicit alias of default
#   ./serve-qwen36-production.sh maxctx-safe     # 262k ctx, NO MTP — only for pure long-form
#                                                #     single generations >25k tokens (rare)
#   ./serve-qwen36-production.sh fp8-stable      # 131k ctx, MTP-2, FP8 KV — half KV, but
#                                                #     re-enables #40880 risk; coherence-check first
#
# After boot, in a 2nd terminal:
#   ./coherence-check.sh   (MUST pass before trusting any speed number)
#   ./verify-decode.sh     (confirm FLASHINFER native FP4, not Marlin)
#   ./verify-thinking.sh   (confirm per-request thinking_budget is honoured — see bottom)
#   ./measure-stream.sh 6 512

set -euo pipefail
MODE="${1:-production}"

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_NVFP4="$HOME/Qwen3.6-35B-A3B-NVFP4"
IMAGE="ghcr.io/nvidia-ai-iot/vllm:latest-jetson-thor"
PORT=8001
CACHE_ROOT="$HOME/thor-vllm-cache"
VLLM_CACHE="$CACHE_ROOT/vllm-qwen36"
FLASHINFER_CACHE="$CACHE_ROOT/flashinfer"
TORCH_CACHE="$CACHE_ROOT/torch-qwen36"
MOE_CONFIGS="$HOME/moe-configs"
CONFIG_FILE="$CACHE_ROOT/qwen36-production-config.yaml"
mkdir -p "$VLLM_CACHE" "$FLASHINFER_CACHE" "$TORCH_CACHE" "$MOE_CONFIGS"

# ── Tuned Thor MoE config (the proven 72-85 t/s lever) ────────────────────────
# Qwen3.6-35B-A3B has the SAME MoE shape as Qwen3.5: E=256, N=512. The tuned
# config from the 2026-03 profiling run (~couple hours of benchmark_moe.py --tune)
# directly applies. It is mounted into the container at /moe-configs and vLLM
# finds it via VLLM_TUNED_CONFIG_FOLDER. Without it, vLLM logs "Using default MoE
# config. Performance might be sub-optimal!" and runs the 256-expert GEMM on
# untuned tiles — the prime suspect for the 35-vs-50 tok/s base-decode gap.
TUNED_MOE="$MOE_CONFIGS/E=256,N=512,device_name=NVIDIA_Thor.json"
TUNED_MOE_BACKUP="$HOME/Thor_MoE_profile_backup_2026-03-03.json"
if [ -f "$TUNED_MOE" ]; then
    ENTRIES=$(python3 -c "import json;print(len(json.load(open('$TUNED_MOE'))))" 2>/dev/null || echo "?")
    echo "Tuned Thor MoE config present: E=256,N=512 ($ENTRIES batch-size entries)"
elif [ -f "$TUNED_MOE_BACKUP" ]; then
    cp "$TUNED_MOE_BACKUP" "$TUNED_MOE"
    echo "Tuned Thor MoE config injected from backup -> $TUNED_MOE"
else
    echo "WARN: no tuned E=256,N=512 Thor MoE config found. Server will use the default"
    echo "      (sub-optimal) MoE config. To generate one: run thor_moe_profile.sh (~1-3h)."
fi
echo "  NOTE: this config was tuned on vLLM 0.16.2. If the startup log still says"
echo "  'default MoE config' after this, the 0.19.0 config schema/device-name differs"
echo "  and it must be re-tuned against 0.19.0 (benchmark_moe.py is in ~/moe-configs)."

# ── Mode -> config knobs ──────────────────────────────────────────────────────
WEIGHTS="$MODEL_NVFP4"
MTP_TOKENS=1
MTP_METHOD="qwen3_next_mtp"
KV_DTYPE="auto"            # auto = BF16: breaks the #40880 degenerate triple
MAX_LEN=131072
GPU_UTIL=0.85
CAPTURE="[1,2,4,8,16,32]"  # multiples of (n+1)=2 for MTP-1 verify-pass alignment

case "$MODE" in
production)
    # DEFAULT = full 262k native window. The agent stack (Hermes long-horizon scaffolding)
    # expects the big window; PLAN.md + multi-subtask projects need it to avoid constant
    # compression. 262k BF16 GDN-hybrid KV is only ~2.7 GB actual, so util=0.32 (~41 GB
    # claimed) covers weights+drafter+graphs+KV+buffer and still leaves ~82 GB for the
    # harness stack (SearXNG, Phoenix, MCP servers, Docker, Chromium, Python runtimes).
    # DO NOT raise util gratuitously — on unified memory it steals from EVERYTHING ELSE.
    MAX_LEN=262144; KV_DTYPE="auto"; MTP_TOKENS=2; GPU_UTIL=0.32
    CAPTURE="[3,6,9,12]"
    echo "Mode: production (DEFAULT) | 262k FULL native | MTP-2 | BF16 KV | util=0.32 (~41 GB claimed)"
    echo "  Full long-horizon window by default. ~2.7 GB actual KV at 262k (GDN hybrid)."
    echo "  Leaves ~82 GB for harness stack. Want a lighter capture? use: agentic (131k)."
    ;;
agentic)
    MAX_LEN=131072; KV_DTYPE="auto"; MTP_TOKENS=2; GPU_UTIL=0.31
    CAPTURE="[3,6,9,12,24,33]"
    echo "Mode: agentic | 131k ctx | MTP-2 | BF16 KV | util=0.31 (~40 GB claimed)"
    echo "  Lighter capture / less KV headroom than default. Leaves ~83 GB for harness stack."
    ;;
longctx)
    # Explicit alias of the new default, kept for muscle memory / scripts that call it.
    MAX_LEN=262144; KV_DTYPE="auto"; MTP_TOKENS=2; GPU_UTIL=0.32
    CAPTURE="[3,6,9,12]"
    echo "Mode: longctx (== default) | 262k FULL native | MTP-2 | BF16 KV | util=0.32 (~41 GB claimed)"
    echo "  Identical to no-arg production. Full native window."
    ;;
mtp2)
    MAX_LEN=262144; KV_DTYPE="auto"; MTP_TOKENS=2; GPU_UTIL=0.32
    CAPTURE="[3,6,9,12]"
    echo "Mode: mtp2 | 262k ctx | MTP-2 | BF16 KV | util=0.32"
    echo "  Explicit MTP-2 at full context (same knobs as default)."
    ;;
mtp1)
    MAX_LEN=262144; KV_DTYPE="auto"; MTP_TOKENS=1; GPU_UTIL=0.32
    CAPTURE="[2,4,6,8,16,32]"
    echo "Mode: mtp1 | 262k ctx | MTP-1 | BF16 KV | util=0.32"
    echo "  Lowest-overhead speculative baseline at full context. A/B against MTP-2."
    ;;
maxctx-safe)
    MAX_LEN=262144; KV_DTYPE="auto"; MTP_TOKENS=0; GPU_UTIL=0.32
    CAPTURE="[1,2,4,8,16,32]"
    echo "Mode: maxctx-safe | 262k FULL native | NO MTP | BF16 KV | util=0.32"
    echo "  Only for pure long-form single generations >25k tokens (rare). Avoids #40756."
    ;;
fp8-stable)
    MAX_LEN=131072; KV_DTYPE="fp8"; MTP_TOKENS=2; GPU_UTIL=0.30
    CAPTURE="[3,6,9,12,24,33]"
    echo "Mode: fp8-stable | 131k ctx | MTP-2 | FP8 KV | util=0.30"
    echo "  CAUTION: FP8 KV + MTP + graphs re-enables #40880 risk. RUN coherence-check first."
    ;;
*) echo "Usage: $0 [production|agentic|longctx|mtp2|mtp1|maxctx-safe|fp8-stable]"; exit 1 ;;
esac

[ ! -d "$WEIGHTS" ] && { echo "ERROR: model not found: $WEIGHTS"; exit 1; }

# ── Thor performance + thermal + MEMORY (24/7-aware) ──────────────────────────
echo ""
echo "=== Thor performance mode (sustained-safe) ==="
# nvpmodel -m 1 = 120W sustained (NVIDIA: MAXN/-m 0 is experimental, throttles under
# prolonged load -> NOT the max sustained mode). For 24/7 use 120W, not MAXN.
sudo nvpmodel -m 1 2>/dev/null && echo "nvpmodel -m 1 (120W sustained)" || echo "WARN: nvpmodel failed"
sudo jetson_clocks 2>/dev/null && echo "jetson_clocks: locked" || echo "WARN: jetson_clocks failed"
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null 2>&1 \
    && echo "CPU governor: performance" || true

# ── Thor memory-leak mitigations (DOCUMENTED ROOT CAUSE) ──────────────────────
# Jetson Thor (L4T r38) does NOT reclaim host page-cache from mmapped model weights
# on process/container exit — confirmed by NVIDIA + multiple operators, and reproduced
# even with a plain PyTorch script (NOT a Docker or vLLM bug). After enough start/stop
# cycles, host memory is exhausted, nvidia-container-runtime can't start new containers
# (they stick in 'Created'), and every docker command hangs. Mitigations below + the
# "launch once, never cycle" discipline are the real fix.
echo ""
echo "=== Thor memory mitigations ==="
# 1. Disable hugepages (NVIDIA's first recommended mitigation for the reclaim issue)
echo 0 | sudo tee /proc/sys/vm/nr_hugepages >/dev/null 2>&1 && echo "hugepages disabled" || true
# 2. Sync + drop caches BEFORE load so we start from a clean page-cache state
sudo sync && sudo sysctl -w vm.drop_caches=3 >/dev/null 2>&1 && echo "page cache dropped (pre-load)" || true
# 3. Report available memory; warn if low (sign of accumulated leak -> reboot needed)
AVAIL_GB=$(free -g | awk '/^Mem:/{print $7}')
echo "host MemAvailable: ${AVAIL_GB} GiB"
if [ "${AVAIL_GB:-0}" -lt 40 ] 2>/dev/null; then
    echo ""
    echo "  !! WARNING: only ${AVAIL_GB} GiB available. The Thor page-cache leak may have"
    echo "     accumulated from prior runs. If launch sticks in 'Created' or docker hangs,"
    echo "     the documented recovery is: sudo reboot  (drop_caches eventually stops working)."
    echo "     A fresh boot gives ~118 GiB. Continuing anyway..."
    echo ""
fi

# ── Build spec-config + capture YAML ──────────────────────────────────────────
if [ "$MTP_TOKENS" -gt 0 ]; then
SPEC_BLOCK="speculative_config:
  method: ${MTP_METHOD}
  num_speculative_tokens: ${MTP_TOKENS}"
CAP_BLOCK="  cudagraph_capture_sizes:
$(echo "$CAPTURE" | tr -d '[]' | tr ',' '\n' | sed 's/^/    - /')"
else
SPEC_BLOCK="# MTP disabled (maxctx-safe): avoids #40756 long-seq crash"
CAP_BLOCK="  cudagraph_capture_sizes:
$(echo "$CAPTURE" | tr -d '[]' | tr ',' '\n' | sed 's/^/    - /')"
fi

cat > "$CONFIG_FILE" << YAML_EOF
# Auto-generated by serve-qwen36-production.sh  mode: ${MODE}
host: 0.0.0.0
port: ${PORT}
gpu_memory_utilization: ${GPU_UTIL}
max_model_len: ${MAX_LEN}
max_num_seqs: 1
max_num_batched_tokens: 8192
enable_chunked_prefill: true
quantization: compressed-tensors
kv_cache_dtype: ${KV_DTYPE}
tokenizer_mode: hf
reasoning_parser: qwen3
# Thinking is ON by default for the Qwen3 series; made EXPLICIT here so a future edit
# can't silently disable it (which would void every per-request thinking_budget the
# harness sends, the fix for the CoT-spiral problem). The budget itself is per-REQUEST
# ("thinking_budget": N on the chat/completions body) — vLLM has no server-side budget
# knob by design. Do NOT add a thinking_budget line here; it will error. The correct
# server-side key is default_chat_template_kwargs (NOT chat_template_kwargs, which is
# request-only). See CLAUDE_thinking_budget.md for the harness change.
default_chat_template_kwargs:
  enable_thinking: true
enable_auto_tool_choice: true
tool_call_parser: qwen3_coder
trust_remote_code: true
enable_prefix_caching: false
${SPEC_BLOCK}
compilation_config:
  cudagraph_mode: PIECEWISE
${CAP_BLOCK}
YAML_EOF

echo ""
echo "=== Config ($CONFIG_FILE) ==="
cat "$CONFIG_FILE"
echo "=============================="

# ── Stop any existing instance — pkill + drop_caches, NOT docker churn ─────────
# We never use docker stop/rm here: (a) they hang on Thor when the runtime is wedged,
# and (b) container teardown is what leaks page cache. Kill the process directly,
# free its mmapped weights from page cache, and use a fresh timestamped container
# name so a stale 'Created'/dead record can never cause a name conflict.
echo ""
echo "=== Clearing any prior vllm process ==="
if pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo "  found running vllm serve — killing..."
    sudo pkill -9 -f "vllm serve" 2>/dev/null || true
    sleep 2
    # Free the page cache the dead process left behind (the Thor leak)
    sudo sync && sudo sysctl -w vm.drop_caches=3 >/dev/null 2>&1 && echo "  page cache freed" || true
else
    echo "  no running vllm serve found (clean)"
fi
sudo fuser -k 8001/tcp 2>/dev/null || true
sleep 1

# ── Phase 1: explicit pull (visible progress, separate from run) ──────────────
echo ""
echo "=== Phase 1/3: Docker pull ==="
echo "  Checking for updated image (shows layer progress; Ctrl+C here is safe — just skips"
echo "  the update check and uses whatever is cached locally)."
echo "  On a fast connection this is a few minutes; on ethernet to ghcr.io, expect 5-20 min"
echo "  for a first pull (~15-40 GB). Subsequent runs only pull changed layers (seconds)."
echo ""
docker pull "${IMAGE}" || {
    echo ""
    echo "WARN: pull failed or interrupted. Continuing with locally-cached image."
    docker image inspect "${IMAGE}" &>/dev/null \
        || { echo "ERROR: no cached image found. Fix network and retry."; exit 1; }
}

echo ""
echo "=== Phase 2/3: Container start ==="
echo "  Image ready. Starting container — weight load + torch.compile + CUDA graph capture."
echo "  Cold compile: 5-12 min (log goes SILENT — this is normal, CPU will be high)."
echo "  Graph capture: another 2-5 min (also mostly silent)."
echo "  Open a 2nd terminal NOW and run: ./watch-launch.sh"
echo "  That gives you live phase/CPU/mem readout so the silence is never ambiguous."
echo ""
echo "  *** 24/7 DISCIPLINE (the real fix for the Thor memory leak) ***"
echo "  This is a LAUNCH-ONCE server. Do NOT stop/start it repeatedly — each teardown"
echo "  leaks host page cache that L4T doesn't reclaim, and after several cycles the box"
echo "  wedges (containers stick in 'Created', docker hangs) and needs a reboot. Launch"
echo "  once, leave it up, point the harness at it. When you MUST free memory without a"
echo "  full restart, use vLLM sleep mode (POST /sleep, /wake_up) instead of stop/start."
echo "  Optional: once READY, in a 2nd terminal run a one-shot cache drop after weights"
echo "  finish loading:   sudo sync && sudo sysctl -w vm.drop_caches=3"
echo ""
echo "  WANT in logs once ready: 'FLASHINFER' NvFp4 MoE / 'FlashInfer CUTLASS'"
echo "  FAIL: 'marlin_utils_fp4' warning => you're on the Marlin slow path"
echo ""
echo "=== Phase 3/3: Running (foreground; Ctrl+C to stop) ==="
echo ""

# Use a timestamped name so a stale dead container record from a previous run
# never causes a conflict. docker rm -f hangs on Jetson, so we never use it —
# instead we just use a fresh name every launch. Dead records accumulate in
# docker ps -a but that's cosmetic; they hold no resources and auto-clear on
# docker system prune (run manually when you want to tidy up).
CONTAINER_NAME="vllm-qwen36-$(date +%s)"
# Also write the name so watch-launch.sh and verify-decode.sh can find it
echo "$CONTAINER_NAME" > "$CACHE_ROOT/current-container-name"
echo "  container name: $CONTAINER_NAME"

# Durable fallback for the TokenizersBackend error: if tokenizer_mode:hf alone
# doesn't resolve it, set UPGRADE_TFM=1 to pip-install transformers>=5.2 into the
# container before serving (the checkpoint was exported with transformers 5.x; the
# image ships <5). Adds ~1-2 min to first launch; cached in the pip layer after.
#   UPGRADE_TFM=1 ./serve-qwen36-production.sh
UPGRADE_TFM="${UPGRADE_TFM:-0}"
if [ "$UPGRADE_TFM" = "1" ]; then
    SERVE_CMD='pip install --no-cache-dir "transformers>=5.2.0,<6" >/tmp/tfm-upgrade.log 2>&1 && echo "transformers upgraded" && exec vllm serve /model --config /root/qwen36-config.yaml --attention-backend FLASHINFER --language-model-only'
    RUN_ENTRY=(bash -c "$SERVE_CMD")
    echo "  UPGRADE_TFM=1: will install transformers>=5.2 before serving"
else
    RUN_ENTRY=(vllm serve /model --config /root/qwen36-config.yaml --attention-backend FLASHINFER --language-model-only)
fi

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --runtime nvidia --gpus all \
    --ipc=host --network host \
    --ulimit memlock=-1 --ulimit stack=67108864 --shm-size=16g \
    -e VLLM_USE_FLASHINFER_MOE_FP4=1 \
    -e VLLM_FLASHINFER_MOE_BACKEND=latency \
    -e VLLM_NVFP4_GEMM_BACKEND=flashinfer-cutlass \
    -e VLLM_USE_FUSED_MOE_GROUPED_TOPK=1 \
    -e VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=524288000 \
    -e VLLM_MAX_TOKENS_PER_EXPERT_FP4_MOE=163840 \
    -e VLLM_CPU_OMP_THREADS_BIND=auto \
    -e USE_FASTSAFETENSOR=true \
    -e VLLM_ENABLE_CUDAGRAPH_GC=0 \
    -e PYTORCH_ALLOC_CONF=expandable_segments:True \
    -e HF_HUB_DISABLE_XET=1 \
    -e VLLM_TUNED_CONFIG_FOLDER=/moe-configs \
    -e LD_PRELOAD=/usr/lib/aarch64-linux-gnu/nvidia/libcuda.so.1 \
    -v "${WEIGHTS}:/model:ro" \
    -v "${VLLM_CACHE}:/root/.cache/vllm" \
    -v "${FLASHINFER_CACHE}:/root/.cache/flashinfer" \
    -v "${TORCH_CACHE}:/root/.cache/torch" \
    -v "${MOE_CONFIGS}:/moe-configs:ro" \
    -v "${CONFIG_FILE}:/root/qwen36-config.yaml:ro" \
    "${IMAGE}" \
    "${RUN_ENTRY[@]}"

# ── VERIFY THINKING BUDGET (run from a 2nd terminal once the server is READY) ──
# Save as verify-thinking.sh, or run inline. Confirms the per-request thinking_budget
# is honoured: reasoning_content should be SHORT (~the budget), then a coherent answer.
#
#   curl -s http://100.72.56.36:8001/v1/chat/completions \
#     -H "Content-Type: application/json" \
#     -d '{
#       "model": "/model",
#       "messages": [{"role":"user","content":"Prove there are infinitely many primes."}],
#       "max_tokens": 1024,
#       "thinking_budget": 64
#     }' | python3 -c "
#   import json,sys
#   m=json.load(sys.stdin)['choices'][0]['message']
#   rc=m.get('reasoning_content') or ''
#   print('reasoning words (approx):', len(rc.split()))
#   print('reasoning head:', rc[:120])
#   print('answer head:', (m.get('content') or '')[:120])"
#
# PASS: reasoning_content is short (roughly the budget), answer is coherent.
# FAIL (empty reasoning_content): thinking got disabled — re-check the YAML default above.
# FAIL (huge reasoning_content, budget ignored): the image's vLLM build predates
#   per-request thinking_budget support. Check with:
#     docker exec "$(cat ~/thor-vllm-cache/current-container-name)" python -c "import vllm; print(vllm.__version__)"
#   If unsupported, the harness-side max_tokens budgeting + CoT-spiral watchdog
#   (CLAUDE_thinking_budget.md) still bounds runtime without server enforcement.