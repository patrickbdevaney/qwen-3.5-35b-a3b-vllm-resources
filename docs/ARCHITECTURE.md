# Architecture Deep Dive

## The Full Stack

This document traces every layer of the inference stack from silicon to token, explaining what each component does and why each configuration choice was made.

---

## 1. Hardware: Jetson Thor

### GPU Architecture
Jetson Thor uses the **SM110 / compute_110a** architecture — Blackwell generation, the same tensor core design as B100/B200 but packaged for edge deployment. The critical number is the **unified memory bandwidth: ~273 GB/s**.

This is lower than:
- NVIDIA GB10 (DGX Spark): ~450 GB/s
- NVIDIA B200 SXM: ~8 TB/s HBM3e

And higher than:
- A100 PCIe: 2 TB/s HBM2e (but that's a very different die size)
- RTX 4090: 1 TB/s GDDR6X

Thor sits in a unique position: Blackwell-class compute (NVFp4, sparse tensor cores, 2nd gen transformer engine) on bandwidth that is tighter than datacenter peers. This makes memory bandwidth the dominant constraint for large model inference.

### Why Thor Is Memory-Bandwidth Bound

For autoregressive decode of a 35B parameter model:
- Each forward pass must read all KV projections, FFN weights, and attention weights
- At NVFP4: ~0.5 bytes per parameter → ~17.5 GB per forward pass
- Plus activations, KV cache reads, etc. → ~23 GB effective per token
- At 273 GB/s: **84ms minimum per token** → **~12 t/s theoretical base**

MTP speculation is the only technique that breaks this ceiling by committing multiple tokens per forward pass verification.

### SM110 vs SM100

The Blackwell family has two primary die variants:
- **SM100**: B100/B200 datacenter (the canonical Blackwell)
- **SM110**: Thor edge variant (same ISA, different TDP/bandwidth envelope)

This difference caused a critical bug: several FlashInfer kernel selection routines used `is_device_capability_family(100)` which computed `device_sm // 10 == 10`. SM110 → `110 // 10 = 11 ≠ 10` → wrong branch taken → NVFP4 paths silently disabled → Marlin fallback activated.

See [`patches/patch_sm110.py`](../patches/patch_sm110.py) for the fix.

---

## 2. Model: Qwen3.5-35B-A3B-NVFP4

### Architecture
- **Type**: Mixture-of-Experts (MoE) transformer
- **Total parameters**: ~35B
- **Active parameters per token**: ~3B (hence "A3B")
- **Experts**: 256 total, top-K routing per MoE layer
- **Expert dimensions**: N=512 per expert
- **Quantization**: NVFP4 (4-bit NV format, requires Blackwell hardware)

### Why MoE Matters for Inference

In a dense 35B model, every forward pass activates all 35B parameters. In this MoE model, only ~3B parameters are active per token — but the routing mechanism still touches all expert embeddings to determine which experts to activate.

This has two implications:
1. **Memory reads are selective** — only activated expert weights are read from DRAM, reducing effective memory bandwidth per token
2. **Expert routing overhead** — the grouped GEMM dispatch kernel must efficiently scatter/gather across 256 experts

The MoE profile (`E=256,N=512,device_name=NVIDIA_Thor.json`) contains Triton autotuning results that optimize tile sizes and dispatch parameters for this exact expert configuration on Thor.

### NVFP4 Quantization

NVFP4 is NVIDIA's 4-bit floating point format introduced with Blackwell. It is **not** the same as:
- INT4 (integer 4-bit, no exponent)
- FP8 (8-bit, supported on H100+)
- GPTQ/AWQ (PTQ methods using INT4)

NVFP4 uses a 4-bit floating point representation with a block scaling factor. It requires:
1. Hardware: Blackwell (SM100 or SM110) tensor cores
2. Software: FlashInfer NVFP4 kernels (`VLLM_USE_FLASHINFER_MOE_FP4=1`)
3. Weight format: Weights must be pre-quantized in the NVFP4 format

The weight format matters critically for backend selection (see [Kernel Selection](KERNEL_SELECTION.md)).

---

## 3. Container Environment

### Docker Image: `vllm-thor:qwen35-latest`

The image is a custom build on top of a Blackwell-capable vLLM nightly. Key properties:
- vLLM version: 0.16.2
- Python: 3.12
- CUDA: 13.0 (cu130)
- vLLM installed via `uv` into `/root/.cache/uv/archive-v0/bCjX76o0FA1ZXVvaWUYOK/`
- FlashInfer: compiled JIT, cached to `/root/.cache/flashinfer/`
- torch.compile: Inductor backend, cached to `/root/.cache/vllm/torch_compile_cache/`

### Why `uv` Install Path Matters

vLLM is installed by `uv` rather than pip, which puts it in a content-addressed archive directory rather than `/opt/venv/`. This meant the SM110 patch script had to target the correct path — early patch attempts used `/opt/venv/lib/python3.12/site-packages/vllm/` which silently failed (files not found, 0 modifications).

The correct path was discovered via:
```bash
docker exec vllm-executor find / -name "flashinfer_fp4_moe.py" 2>/dev/null
```

### Cache Strategy

Three independent caches are mounted as Docker volumes:

| Cache | Host Path | Container Path | Size | Purpose |
|-------|-----------|----------------|------|---------|
| FlashInfer JIT | `~/thor-vllm-cache/flashinfer/` | `/root/.cache/flashinfer/` | ~2GB | Compiled CUDA kernels (.o files) |
| torch.compile | `~/thor-vllm-cache/vllm/` | `/root/.cache/vllm/` | ~5.2GB | Inductor compiled graphs (.bin) |
| Torch general | `~/thor-vllm-cache/torch/` | `/root/.cache/torch/` | ~200MB | Triton compiled kernels |

**Without warm caches:**
- FlashInfer JIT: ~90 minutes to compile 267 CUDA objects
- torch.compile (PIECEWISE mode): ~5–10 minutes
- Total cold start: ~105 minutes

**With warm caches:**
- FlashInfer: skipped entirely (cache hit check)
- torch.compile: ~3–5 seconds (cache hit)
- Total warm start: ~8 minutes (model load dominates)

The `_save_cache()` trap in `serve.sh` runs `docker cp` automatically on container exit to ensure the torch.compile cache is preserved even if it writes atomically at shutdown.

### Key Docker Flags

```bash
--ipc=host          # Required for CUDA IPC between processes
--network host      # Avoids NAT overhead for Prometheus scraping
--ulimit memlock=-1 # Prevents silent allocation failures during weight loading
--ulimit stack=67108864  # Prevents stack overflow in MoE routing
--shm-size=8g       # Shared memory for tensor parallelism buffers
--runtime nvidia    # Passes through CUDA runtime
--gpus all          # Full GPU access
```

---

## 4. vLLM Configuration

### Engine Parameters

```
--gpu-memory-utilization 0.72
```
72% of GPU memory allocated to KV cache + model weights. The remaining 28% is reserved for:
- CUDA context overhead (~1–2GB)
- Activation buffers during forward pass
- CudaGraph workspace memory
- Safety margin to prevent OOM during capture

```
--max-num-seqs 1
```
**This is the single most important parameter for MTP throughput.** With `max-num-seqs=1`, only one request can be in-flight at a time. This means:
- The draft model always predicts for a single context
- Acceptance rates stay at 88–95% (single-context prediction is easy)
- No batching overhead reduces verify pass complexity

With `max-num-seqs > 1`, the draft model must predict across multiple divergent contexts simultaneously, collapsing acceptance rates to 60–70% and losing the primary MTP multiplier.

```
--no-enable-chunked-prefill
```
Chunked prefill is incompatible with MoE+NVFP4 in vLLM 0.16.2. Enabling it causes incorrect expert routing during prefill.

```
--no-enable-prefix-caching
```
Disabled because with `max-num-seqs=1` there is no concurrent request to share prefixes with. The server-side prefix cache would waste KV cache memory with no benefit. Note: the **client** implements its own prefix optimization by keeping the system prompt frozen and identical across all requests (see [client README](../client/)).

```
--attention-backend FLASHINFER
```
FlashInfer attention kernels outperform the default (xFormers/Triton) on Blackwell NVFP4. FlashInfer has native SM110 paged attention support and fused QKV projections.

### Compilation Configuration

```json
{
  "cudagraph_mode": "PIECEWISE",
  "cudagraph_capture_sizes": [3, 6, 9, 12, 24, 33]
}
```

**PIECEWISE mode** captures subgraphs for specific batch sizes rather than a single monolithic graph. This:
- Reduces CudaGraph capture time from ~30 min to ~3–5 min
- Allows the graph to handle variable batch sizes efficiently
- Enables MTP verify pass with different token counts

**Capture sizes for MTP=2:** `[3, 6, 9, 12, 24, 33]`
- These are multiples of 3 because MTP=2 means the verify pass processes `(2 draft tokens + 1 main token) = 3 tokens` per step
- The largest size (33) covers the maximum practical decode batch before fallback to eager mode
- For MTP=1: use `[2, 4, 6, 8, 16, 32]` (multiples of 2)

**No `pass_config` block** — see Critical Configuration Facts in README.

---

## 5. Startup Sequence (Annotated)

```
SM110 patch output
  ALREADY PATCHED: flashinfer_fp4_moe.py   ← patch ran, NVFP4 path enabled

INFO  Loading model weights                 ← 60s, reads 23GB from storage
INFO  Model loading took 23.45 GiB, 61.4s  ← confirms NVFP4 compressed size

INFO  FlashInfer cache: WARM (267 objects)  ← JIT compile skipped (~90min saved)

INFO  torch.compile cache directory: ...    ← Inductor reads existing graph
INFO  Dynamo bytecode transform: 7.39s      ← Fast, uses cached bytecode
INFO  Cache the graph of range (1, 16384)   ← Graph loaded from cache

INFO  Capturing CudaGraphs for [3,6,9,12,24,33]  ← ~3-5 min
INFO  Using 'FLASHINFER_CUTLASS' NvFp4 MoE backend  ← CORRECT (not Marlin)
INFO  NvFp4LinearBackend.FLASHINFER_CUTLASS  ← NVFP4 linear layers confirmed

INFO  Application startup complete.
INFO  Uvicorn running on http://0.0.0.0:8001
```

The key line to verify is `FLASHINFER_CUTLASS` — if you see `Marlin` instead, the SM110 patch did not apply correctly.

---

## 6. Request Lifecycle

```
Client sends HTTP POST /v1/chat/completions
  ↓
vLLM APIServer receives request
  ↓
Tokenizer encodes prompt → input_ids
  ↓
Prefill pass: full prompt processed in one forward pass
  (no speculative decoding during prefill)
  ↓
Decode loop begins:
  ┌─────────────────────────────────────────────────────┐
  │  Draft model (MTP head) proposes N tokens           │
  │    → runs 2 forward passes through draft MTP layers │
  │    → produces 2 candidate next tokens               │
  │                                                     │
  │  Target model verifies all N+1 tokens in ONE pass   │
  │    → CudaGraph executes pre-compiled verify graph   │
  │    → checks acceptance: P_target(t) / P_draft(t)    │
  │                                                     │
  │  Accept/reject per position:                        │
  │    pos 1: ~90% accept → token committed             │
  │    pos 2: ~80% accept → token committed             │
  │    first rejection: remaining tokens discarded      │
  │    bonus token: target's own next token always kept │
  │                                                     │
  │  Mean ~2.7 tokens committed per verify step         │
  └─────────────────────────────────────────────────────┘
  ↓
Tokens streamed to client via SSE
  ↓
Prometheus metrics updated every 10s
```
