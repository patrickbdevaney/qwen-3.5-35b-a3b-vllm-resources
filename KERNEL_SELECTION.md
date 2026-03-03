# Kernel Selection: FlashInfer vs TRTLLM vs Marlin

This document explains every kernel decision in the stack, why each exists, and exactly which one runs on Thor.

---

## The Decision Tree

When vLLM initializes for NVFP4 inference on Blackwell, it selects kernels through a cascading set of checks:

```
Is hardware Blackwell (SM100 or SM110)?
  ├─ NO  → Marlin (INT4 fallback, ~40-60% slower)
  └─ YES → Is VLLM_USE_FLASHINFER_MOE_FP4=1?
              ├─ NO  → Marlin
              └─ YES → FLASHINFER_CUTLASS or FLASHINFER_TRTLLM?
                          ├─ CUTLASS (default for CUTLASS-format weights)
                          └─ TRTLLM (requires do_shuffle=True weight format)
```

**Before the SM110 patch:** The `is_device_capability_family(100)` check computed `device_sm // 10 == 10`. For SM110: `110 // 10 = 11 ≠ 10` → hardware check failed → **Marlin selected silently**.

**After the SM110 patch:** The check becomes `is_device_capability_family(100) or current_platform.is_device_capability_family(110)` → SM110 passes → FlashInfer NVFP4 path selected.

---

## Kernel Comparison

### Marlin (Fallback — AVOID)

**What it is:** A general-purpose INT4/FP4 GEMM kernel originally developed for mixed-precision inference on pre-Hopper hardware. Named after the fish, implying "fast swimmer" in the original paper.

**Why it's slower:**
- Does not use Blackwell NVFp4 tensor cores natively
- Falls back to emulated 4-bit arithmetic on FP16 tensor cores
- Roughly 40–60% slower than native NVFP4 on Blackwell hardware
- No fused dequantization with GEMM

**How to detect:** Look for this in startup logs:
```
INFO  Using 'Marlin' MoE backend
```
If you see this, the SM110 patch did not apply.

---

### FlashInfer CUTLASS (Active — CORRECT for these weights)

**What it is:** NVIDIA's CUTLASS-based NVFP4 grouped GEMM kernel, integrated into FlashInfer. CUTLASS (CUDA Templates for Linear Algebra Subroutines) provides highly optimized template-based GEMM implementations that use Blackwell tensor cores natively.

**Why it's used for these weights:**
The Qwen3.5-35B-A3B-NVFP4 model weights are quantized in the **CUTLASS weight format** — a standard column-major layout without expert shuffle. This is the default NVFP4 quantization format produced by most tools.

**Performance characteristics:**
- Uses native Blackwell NVFp4 tensor cores
- Optimized for throughput across variable expert counts
- Supports the 256-expert configuration of Qwen3.5
- Works correctly with standard (non-shuffled) weight layouts

**How to detect:**
```
INFO  Using 'FLASHINFER_CUTLASS' NvFp4 MoE backend
INFO  NvFp4LinearBackend.FLASHINFER_CUTLASS
```

**Relevant env var:**
```bash
VLLM_USE_FLASHINFER_MOE_FP4=1      # Enables the NVFP4 FlashInfer path
VLLM_FLASHINFER_MOE_BACKEND=latency # Selects latency-optimized dispatch
```

---

### FlashInfer TRTLLM (Unavailable — weight format incompatible)

**What it is:** NVIDIA TensorRT-LLM's NVFP4 MoE kernel, integrated into FlashInfer. TRT-LLM uses a specialized weight layout with `do_shuffle=True` — a 128×4 tile-shuffled format that allows more efficient memory access patterns during expert dispatch.

**Why it's not usable with these weights:**
The TRTLLM backend requires weights quantized with `do_shuffle=True` in the 128×4 shuffled layout. The Qwen3.5-35B-A3B-NVFP4 weights use the standard CUTLASS layout. Using TRTLLM kernels with non-shuffled weights produces incorrect results.

**What the gain would be if re-quantized:**
On comparable NVFP4 MoE models:
- TRTLLM MoE kernels show ~15–25% faster MoE layer throughput vs CUTLASS
- But MoE layers are only ~60–70% of total compute (attention and linear layers use other kernels)
- End-to-end gain estimate: **~10–18%** → ~55–65 t/s sustained (vs current 44–55)

**To use TRTLLM kernels:** The model would need to be re-quantized from scratch using `llm-compressor` or `modelopt` with `do_shuffle=True`. This is a multi-hour process requiring the full FP16 model weights.

**How to attempt (not currently active):**
```bash
VLLM_FLASHINFER_MOE_BACKEND=latency  # latency mode selects TRTLLM kernels
```
Note: `latency` mode *attempts* TRTLLM but falls back to CUTLASS if weight format is incompatible. This fallback is silent — you must verify via logs.

---

### latency vs throughput Mode

`VLLM_FLASHINFER_MOE_BACKEND` controls dispatch optimization strategy:

| Mode | Kernel Target | Optimizes For | Best When |
|------|--------------|---------------|-----------|
| `latency` | TRT-LLM kernels | Single-request decode latency | 1 user, streaming |
| `throughput` | CUTLASS kernels | High-concurrency batch processing | Many users, batch |

For single-user Thor deployment: **`latency` is correct**.

The `throughput` mode was briefly tested (based on misread benchmarks for Nemotron-H which has non-gated activations). It was reverted. For Qwen3.5's standard gated MoE activations, `latency` wins at single-user decode.

---

## Linear Layer Kernels (Non-MoE)

For the dense linear layers (QKV projections, output projections, LM head):

```bash
VLLM_NVFP4_GEMM_BACKEND=flashinfer-cutlass
```

Options available:
- `flashinfer-cudnn`: cuDNN-based, good for specific shapes
- `flashinfer-trtllm`: same weight format restriction as MoE
- `flashinfer-cutlass`: most compatible, confirmed working ← **active**
- `cutlass`: base CUTLASS without FlashInfer wrapper
- `marlin`: fallback, avoid

Setting this explicitly prevents auto-selection from accidentally choosing Marlin if the capability detection has any edge cases.

---

## Attention Kernels

```
--attention-backend FLASHINFER
```

FlashInfer's paged attention implementation for SM110:
- Fused QKV attention with paged KV cache
- Native SM110 warp specialization
- Avoids the xFormers backend which has less Blackwell-specific optimization

The alternative (`--attention-backend TRITON`) uses a Triton-compiled attention kernel which works but is not as tightly optimized for the Blackwell SM110 warp scheduling.

---

## The MoE Expert Dispatch Pipeline

Each MoE layer processes tokens through:

```
1. Router logits computed (dense linear layer)
2. Top-K expert selection (K=8 for Qwen3.5)
3. Expert tokens grouped by assignment
4. Grouped GEMM: [tokens × hidden_dim] × [hidden_dim × expert_dim]
   → This is where FlashInfer CUTLASS activates
5. Expert outputs scattered back to token positions
6. Weighted sum of expert outputs
```

The Triton MoE profile (`E=256,N=512,device_name=NVIDIA_Thor.json`) contains the optimal BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_warps, and num_stages for step 4 across different token batch sizes.

**Why 18 entries in the profile:**
The autotuner sweeps across different token counts hitting the grouped GEMM (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, plus a few intermediate sizes). Each entry stores the fastest configuration for that specific token count on Thor.

---

## CudaGraph Capture

PIECEWISE CudaGraph mode pre-compiles the decode graph for specific batch sizes:

```python
cudagraph_capture_sizes = [3, 6, 9, 12, 24, 33]  # MTP=2
```

For each size N:
- A CUDA graph is recorded: "run the full decode forward pass with batch size N"
- The recorded graph is a fixed sequence of CUDA kernel launches
- At inference time, `cudaGraphLaunch()` replaces all Python dispatch overhead

**Why this matters:**
Without CudaGraph, each token requires ~200–400 Python-level kernel launches (one per layer, per operation). CudaGraph collapses this to a single `cudaGraphLaunch()` call — eliminating Python overhead that would otherwise cost ~15–25% of decode latency.

**MTP alignment requirement:**
With MTP=2, the verify pass processes `(num_speculative_tokens=2) + 1 = 3` tokens in the smallest step. CudaGraph sizes must be multiples of 3 to match:
- Size 3: smallest verify step
- Size 6, 9, 12: intermediate batch sizes during decode
- Size 24, 33: larger sizes for prefill continuation or multi-token scenarios

Using MTP=1 capture sizes (multiples of 2) with MTP=2 active causes the verify pass to fall through to eager mode for non-matching batch sizes, losing the CudaGraph performance benefit.
