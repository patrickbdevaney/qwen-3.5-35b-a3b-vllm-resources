#!/usr/bin/env python3
"""
thor_moe_profile.py
───────────────────
Profiles the optimal Triton fused-MoE kernel parameters for
Qwen3.5-35B-A3B-NVFP4 running on NVIDIA Jetson Thor.

Generates: ~/moe-configs/E=256,N=512,device_name=NVIDIA_Thor.json

Run INSIDE the vllm-thor container with GPU access:

    docker run --rm -it \
      --runtime nvidia \
      --gpus all \
      --ipc=host \
      -v "$HOME/Qwen3.5-35B-A3B-NVFP4:/model:ro" \
      -v "$HOME/moe-configs:/moe-configs" \
      vllm-thor:qwen35-latest \
      python3 /thor_moe_profile.py

Expected runtime: 90-180 minutes (runs overnight).
Output: /moe-configs/E=256,N=512,device_name=NVIDIA_Thor.json

The output file replaces the H100 proxy config you currently have.
Mount it the same way — VLLM_TUNED_CONFIG_FOLDER=/moe-configs.
Expected throughput gain after: 8-15% on MoE layers (~6-10% end-to-end).
"""

import json
import time
import itertools
import os
import sys
from pathlib import Path

import torch

# ── Qwen3.5-35B-A3B MoE dimensions ──────────────────────────────────────────
# These are fixed by the model architecture — do not change.
# E=256 experts, K=4096 hidden size, N=512 intermediate per expert
# top_k=8 experts activated per token (from model config)
E = 256       # number of experts
K = 4096      # hidden dimension (input to MoE layer)
N = 512       # expert intermediate size
TOP_K = 8     # active experts per token

# ── Batch sizes to profile ────────────────────────────────────────────────────
# These are the token counts per decode step that vLLM will actually use.
# Single-stream agentic use: mostly 1-8 tokens per step.
# MTP with 6 draft tokens: up to 7 tokens verified per step.
# Larger batches included for completeness and prefill characterization.
BATCH_SIZES = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096]

# ── Search space ─────────────────────────────────────────────────────────────
# Block sizes must be powers of 2, within Triton's supported range.
# Thor has fewer SMs than H100 — smaller blocks often win on small batches.
# num_stages controls software pipelining depth (memory latency hiding).
BLOCK_SIZES_M = [16, 32, 64, 128]
BLOCK_SIZES_N = [32, 64, 128, 256]
BLOCK_SIZES_K = [32, 64, 128]
GROUP_SIZES_M = [1, 4, 8, 16, 32, 64]
NUM_WARPS     = [2, 4, 8, 16]
NUM_STAGES    = [2, 3, 4, 5]

WARMUP_ITERS = 10
BENCH_ITERS  = 50
DTYPE = torch.float16


def get_device_name() -> str:
    name = torch.cuda.get_device_name(0)
    # Normalize to vLLM config filename convention
    return name.replace(" ", "_")


def make_inputs(M: int):
    """Create synthetic MoE inputs matching Qwen3.5-35B-A3B dimensions."""
    hidden  = torch.randn(M, K, dtype=DTYPE, device="cuda")
    # w1: gate+up projection fused [E, 2*N, K]
    w1 = torch.randn(E, 2 * N, K, dtype=DTYPE, device="cuda")
    # w2: down projection [E, K, N]
    w2 = torch.randn(E, K, N, dtype=DTYPE, device="cuda")
    # Router outputs: top-k weights and indices
    topk_w = torch.randn(M, TOP_K, device="cuda").softmax(dim=-1)
    topk_i = torch.randint(0, E, (M, TOP_K), device="cuda")
    return hidden, w1, w2, topk_w, topk_i


def benchmark_config(M: int, config: dict) -> float:
    """
    Returns median latency in ms for one MoE forward pass at batch size M
    with the given Triton kernel config.
    Returns float('inf') if the config is invalid or crashes.
    """
    try:
        from vllm.model_executor.layers.fused_moe import fused_moe

        hidden, w1, w2, topk_w, topk_i = make_inputs(M)

        # Warmup — fills CUDA pipeline, warms L2 cache
        for _ in range(WARMUP_ITERS):
            fused_moe(
                hidden, w1, w2, topk_w, topk_i,
                inplace=False,
                override_config=config,
            )
        torch.cuda.synchronize()

        # Timed runs
        latencies = []
        for _ in range(BENCH_ITERS):
            start = torch.cuda.Event(enable_timing=True)
            end   = torch.cuda.Event(enable_timing=True)
            start.record()
            fused_moe(
                hidden, w1, w2, topk_w, topk_i,
                inplace=False,
                override_config=config,
            )
            end.record()
            torch.cuda.synchronize()
            latencies.append(start.elapsed_time(end))

        latencies.sort()
        # Return median (robust to outliers from GPU scheduling jitter)
        return latencies[len(latencies) // 2]

    except Exception as e:
        return float("inf")


def tune_batch_size(M: int) -> tuple[dict, float]:
    """Find the best kernel config for a single batch size M."""
    best_time   = float("inf")
    best_config = None
    n_configs   = 0
    n_tested    = 0

    search = list(itertools.product(
        BLOCK_SIZES_M, BLOCK_SIZES_N, BLOCK_SIZES_K,
        GROUP_SIZES_M, NUM_WARPS, NUM_STAGES
    ))
    n_configs = len(search)

    # Prune obviously invalid configs before benchmarking:
    # BLOCK_SIZE_M must be <= M for small batches (avoids idle warps)
    # BLOCK_SIZE_N must be <= 2*N (experts intermediate size)
    valid = []
    for bm, bn, bk, gm, nw, ns in search:
        if bm > max(M, 16):         # don't use huge M blocks for tiny batches
            continue
        if bn > 2 * N:              # can't exceed expert width
            continue
        if gm > bm:                 # group size must be <= block M
            continue
        valid.append((bm, bn, bk, gm, nw, ns))

    n_valid = len(valid)
    print(f"  M={M:5d}: testing {n_valid}/{n_configs} valid configs...", flush=True)

    for i, (bm, bn, bk, gm, nw, ns) in enumerate(valid):
        config = {
            "BLOCK_SIZE_M": bm,
            "BLOCK_SIZE_N": bn,
            "BLOCK_SIZE_K": bk,
            "GROUP_SIZE_M": gm,
            "num_warps":    nw,
            "num_stages":   ns,
            "waves_per_eu": 0,
            "num_ctas":     1,
        }

        t = benchmark_config(M, config)
        n_tested += 1

        if t < best_time:
            best_time   = t
            best_config = config
            print(
                f"    [{i+1}/{n_valid}] New best: {t:.3f}ms "
                f"BM={bm} BN={bn} BK={bk} GM={gm} nw={nw} ns={ns}",
                flush=True,
            )

    return best_config, best_time


def main():
    print("=" * 70)
    print("Thor MoE Kernel Profiler for Qwen3.5-35B-A3B-NVFP4")
    print("=" * 70)

    if not torch.cuda.is_available():
        print("ERROR: No CUDA device visible. Run with --runtime nvidia --gpus all")
        sys.exit(1)

    device_name = get_device_name()
    print(f"Device:      {device_name}")
    print(f"VRAM total:  {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Model dims:  E={E}, N={N}, K={K}, top_k={TOP_K}")
    print(f"Batch sizes: {BATCH_SIZES}")
    print(f"Search:      {len(BLOCK_SIZES_M)}×{len(BLOCK_SIZES_N)}×{len(BLOCK_SIZES_K)}×"
          f"{len(GROUP_SIZES_M)}×{len(NUM_WARPS)}×{len(NUM_STAGES)} = "
          f"{len(BLOCK_SIZES_M)*len(BLOCK_SIZES_N)*len(BLOCK_SIZES_K)*len(GROUP_SIZES_M)*len(NUM_WARPS)*len(NUM_STAGES)} "
          f"configs per batch size (pruned before benchmarking)")
    print(f"Warmup/bench: {WARMUP_ITERS}/{BENCH_ITERS} iters per config")
    print()

    output_path = Path(f"/moe-configs/E={E},N={N},device_name={device_name}.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = {}
    total_start = time.time()

    for M in BATCH_SIZES:
        t0 = time.time()
        best_config, best_time = tune_batch_size(M)
        elapsed = time.time() - t0

        if best_config is None:
            print(f"  M={M}: WARNING — no valid config found, skipping")
            continue

        results[str(M)] = best_config
        print(
            f"  M={M:5d}: BEST {best_time:.3f}ms in {elapsed:.0f}s "
            f"→ BM={best_config['BLOCK_SIZE_M']} "
            f"BN={best_config['BLOCK_SIZE_N']} "
            f"BK={best_config['BLOCK_SIZE_K']} "
            f"GM={best_config['GROUP_SIZE_M']} "
            f"nw={best_config['num_warps']} "
            f"ns={best_config['num_stages']}"
        )
        print()

        # Write incrementally — if the process is killed we keep partial results
        with open(output_path, "w") as f:
            json.dump(results, f, indent=4)

    total_elapsed = time.time() - total_start
    print("=" * 70)
    print(f"Profiling complete in {total_elapsed/60:.1f} minutes")
    print(f"Config written to: {output_path}")
    print()

    # Validate the output
    loaded = json.load(open(output_path))
    print(f"Validated: {len(loaded)} batch size entries")
    print()
    print("Next steps:")
    print(f"  1. The config is already in ~/moe-configs/")
    print(f"  2. Restart serve_35b_executor.sh — it will pick up the new config")
    print(f"  3. Watch for: 'Using configuration from ...NVIDIA_Thor.json'")
    print(f"  4. Expected gain: 8-15% throughput on MoE layers")
    print("=" * 70)


if __name__ == "__main__":
    main()