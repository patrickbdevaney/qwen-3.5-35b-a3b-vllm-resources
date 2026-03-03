# vllm-thor-qwen35

**Maximum-throughput inference for Qwen3.5-35B-A3B-NVFP4 on NVIDIA Jetson Thor**

> A complete, battle-tested configuration for squeezing every possible token/second out of a 35B MoE model on edge Blackwell hardware — documented from first principles through production operation.

---

## What This Achieves

| Metric | Value |
|--------|-------|
| Sustained decode speed | **44–55 t/s** (mixed prose/reasoning) |
| Peak burst (code generation) | **~85 t/s** |
| MTP acceptance rate (position 1) | **88–95%** |
| MTP acceptance rate (position 2) | **72–89%** |
| Mean accepted tokens per step | **2.62–2.84** |
| Cold startup time | **~8 min** (warm caches) |
| First startup time | **~105 min** (JIT compile) |

These are **measured numbers** from live vLLM Prometheus metrics on a single Jetson Thor unit running Qwen3.5-35B-A3B-NVFP4 with MTP=2 speculative decoding.

---

## Hardware Context

**NVIDIA Jetson Thor** (Orin successor, Blackwell-class)
- GPU: SM110 / `compute_110a` architecture
- Memory: Unified LPDDR5X — ~273 GB/s bandwidth
- GPU memory available to vLLM: ~60GB (72% of total)
- Compute capability: 11.0 (Blackwell)

**Why this hardware is interesting:** Thor is a Blackwell-class GPU at the edge. It runs the same NVFP4 quantization path as datacenter Blackwell (B100/B200/GB10) but with lower memory bandwidth than server-class hardware. This means every kernel selection decision matters — you are fundamentally memory-bandwidth bound, not compute-bound.

**The bandwidth ceiling math:**
- Model weights: ~23 GB loaded (NVFP4 compressed)
- Each forward pass reads all weights once: 23 GB
- At 273 GB/s bandwidth: theoretical minimum per token ≈ **84ms** → **~12 t/s** base without any tricks
- MTP speculation multiplies effective output by mean acceptance length (~2.7x at best)
- Theoretical ceiling with MTP=2 at 100% acceptance: ~33 t/s base × 2.7 ≈ **~89 t/s**
- Observed peak: **85 t/s** — we are within ~5% of the theoretical memory bandwidth ceiling

---

## Repository Structure

```
vllm-thor-qwen35/
├── README.md                    ← You are here
├── serve.sh                     ← Primary launch script
├── client/
│   ├── app.py                   ← FastAPI streaming client
│   └── templates/
│       └── chat.html            ← Web UI with live metrics
├── configs/
│   └── Thor_MoE_profile.json    ← Triton autotuned MoE dispatch config
├── patches/
│   └── patch_sm110.py           ← SM110 capability family patch
├── scripts/
│   ├── build_image.sh           ← Docker image build helper
│   ├── autotune_moe.py          ← Triton MoE profile regeneration
│   └── benchmark.sh             ← Throughput benchmark harness
├── triton/
│   └── TUNING.md                ← Triton autotuning deep dive
├── benchmarks/
│   └── results.md               ← Observed benchmark results log
└── docs/
    ├── ARCHITECTURE.md          ← Full technical deep-dive
    ├── KERNEL_SELECTION.md      ← FlashInfer vs TRTLLM vs Marlin
    ├── MTP_SPECULATIVE.md       ← MTP theory, tuning, limits
    ├── BANDWIDTH_ANALYSIS.md    ← Memory bandwidth ceiling analysis
    ├── DOCKER.md                ← Container environment details
    └── TROUBLESHOOTING.md       ← Common failures and fixes
```

---

## Quick Start

```bash
# 1. Clone and enter
git clone https://github.com/yourname/vllm-thor-qwen35
cd vllm-thor-qwen35

# 2. Place model weights
# Qwen3.5-35B-A3B-NVFP4 must be at ~/Qwen3.5-35B-A3B-NVFP4/

# 3. Place Triton MoE profile
mkdir -p ~/moe-configs
cp configs/Thor_MoE_profile.json \
   ~/moe-configs/"E=256,N=512,device_name=NVIDIA_Thor.json"

# 4. Launch (MTP=2, proven best average throughput)
./serve.sh mtp2

# 5. First launch: ~105 min for FlashInfer JIT + torch.compile
#    Subsequent launches: ~8 min (warm cache)
```

---

## Mode Reference

```bash
./serve.sh standalone   # MTP=1, capture=[2,4,6,8,16,32]
                        # Proven 72-85 t/s on 03-03-2026
                        # Best for: general use, mixed workloads

./serve.sh mtp2         # MTP=2, capture=[3,6,9,12,24,33]
                        # 44-55 t/s sustained, ~85 t/s peak on code
                        # Best for: code generation, structured output

./serve.sh coexist      # MTP=1, util=0.37, ctx=8k
                        # GPU shared with other processes
                        # Best for: running alongside other workloads
```

---

## Critical Configuration Facts

1. **No `pass_config` in compilation-config.** Adding `fuse_norm_quant`, `fuse_act_quant`, or `fuse_allreduce_rms` changes the torch.compile cache key fingerprint, forcing a full 5–10 minute recompile every launch. `fuse_allreduce_rms` is explicitly disabled at TP=1 anyway. Keep it empty.

2. **`VLLM_FLASHINFER_MOE_BACKEND=latency`** is correct for single-user decode. This selects TRT-LLM optimized kernels for low-latency single-request inference, not CUTLASS batch-optimized kernels.

3. **`--max-num-seqs 1`** is mandatory. Any value >1 enables batching which collapses MTP acceptance rates from 88–95% down to 60–70%, losing the primary performance lever.

4. **Capture sizes must align with MTP depth.** MTP=1 → multiples of 2. MTP=2 → multiples of 3. Mismatched sizes cause cudagraph verify pass failures.

5. **The SM110 patch** (`patches/patch_sm110.py`) fixes `is_device_capability_family(100)` to also match SM110. Without it, the NVFP4 path for `flashinfer_fp4_moe.py` silently falls back to Marlin quantization — roughly 40–60% slower.

---

## Client

Start the web UI:

```bash
cd client
pip install fastapi uvicorn openai httpx jinja2
uvicorn app:app --host 0.0.0.0 --port 8080
```

Open `http://localhost:8080` — live Prometheus metrics, MTP acceptance ring gauge, streaming chat with thinking mode toggle.

---

## See Also

- [Architecture Deep Dive](docs/ARCHITECTURE.md)
- [Kernel Selection Guide](docs/KERNEL_SELECTION.md)
- [MTP Speculative Decoding](docs/MTP_SPECULATIVE.md)
- [Bandwidth Analysis](docs/BANDWIDTH_ANALYSIS.md)
- [Troubleshooting](docs/TROUBLESHOOTING.md)
