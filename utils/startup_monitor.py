#!/usr/bin/env python3
"""
Startup progress monitor for vLLM on Jetson Thor.
Reads container logs via `docker logs -f`, matches known milestone strings,
and renders a tqdm progress bar to stderr.

Fixes applied (HIGH-3):
  - select-based non-blocking reads with LINE_TIMEOUT_S stall detection
  - proc.poll() check to detect container OOM/crash immediately
  - MONITOR_TIMEOUT_S absolute ceiling to prevent infinite hang
  - Docker daemon restart detection via subprocess exit code
"""
import subprocess, sys, re, time, os, select
from datetime import datetime
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, total, desc, **kw):
            self.total = total; self.n = 0; self.desc = desc
        def update(self, n=1):
            self.n += n
            pct = int(100 * self.n / self.total) if self.total else 0
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
            print(f"\r{self.desc}: [{bar}] {pct}% ({self.n}/{self.total})",
                  end="", flush=True, file=sys.stderr)
        def set_postfix_str(self, s):
            print(f" {s}", end="", flush=True, file=sys.stderr)
        def close(self):
            print(file=sys.stderr)
        def __enter__(self): return self
        def __exit__(self, *a): self.close()

CONTAINER    = sys.argv[1] if len(sys.argv) > 1 else "vllm-executor-122b"
LOG_FILE     = sys.argv[2] if len(sys.argv) > 2 else None
EXPOSED_PORT = sys.argv[3] if len(sys.argv) > 3 else "8002"

# Absolute ceilings (HIGH-3 fix)
MONITOR_TIMEOUT_S = 7200   # 2-hour absolute ceiling (cold compile can be 90min)
LINE_TIMEOUT_S    = 180    # if no log output for 3 min, flag as stall

# Ordered milestones: (search_string, label, weight)
# weight = approximate % of total startup time this step represents
MILESTONES = [
    ("assembling model directory",         "Assembling model dir",         2),
    ("Symlinking weight shards",           "Symlinking shards",            1),
    ("Model directory assembled",          "Model dir ready",              1),
    ("SM110 patch",                        "SM110 patch applied",          1),
    ("Starting vLLM API server",           "vLLM API server starting",     2),
    ("Initializing an LLM engine",         "LLM engine init",              2),
    ("Loading model weights",              "Loading weights (~76GB)",      8),
    ("Loading safetensors checkpoint",     "Loading safetensors",          5),
    ("Initializing cache engine",          "Cache engine init",            3),
    ("compressed.tensors",                 "Compressed-tensors quant",     3),
    ("NVFP4",                              "NVFP4 quant active",           2),
    ("FLASHINFER_CUTLASS",                 "FlashInfer CUTLASS selected",  3),
    ("Compiling FlashInfer",               "Compiling FlashInfer ops",     5),
    ("cached_ops",                         "FlashInfer cache hit",         3),
    ("fused_moe",                          "MoE kernels ready",            5),
    ("Capturing CUDA graphs",              "CUDA graph capture",           8),
    ("cudagraph",                          "CUDA graphs compiling",       10),
    ("Graph capture",                      "Graph capture complete",       5),
    ("speculative",                        "Speculative decoding init",    4),
    ("MTP",                                "MTP head loaded",              3),
    ("qwen3_next_mtp",                     "MTP method confirmed",         2),
    ("warmup",                             "Model warmup",                 5),
    ("Avg prompt throughput",              "First throughput log",         3),
    ("Application startup complete",       "Startup complete",             5),
    ("Uvicorn running",                    "Server listening",             3),
    ("HTTP server is ready",               "HTTP ready ✓",                5),
]

READY_STRINGS = frozenset([
    "HTTP server is ready",
    "Uvicorn running",
    "Application startup complete",
])

ERROR_STRINGS = [
    "CUDA illegal instruction",
    "RuntimeError",
    "OutOfMemoryError",
    "Traceback (most recent call last)",
    "CUDA error",
    "cuda error",
    "Segmentation fault",
    "Killed",
    "oom-kill",
]

total_weight = sum(w for _, _, w in MILESTONES)
seen = set()
start = time.monotonic()

def wait_for_container(name: str, timeout: int = 120) -> bool:
    """Wait for container to appear in docker ps with active polling."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = subprocess.run(
                ["docker", "ps", "--format", "{{.Names}}"],
                capture_output=True, text=True, timeout=10,
            )
            if name in r.stdout.splitlines():
                return True
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            print(f"  docker ps failed: {e}", file=sys.stderr)
        time.sleep(2)
    return False

def get_container_status(name: str) -> str:
    """Return container state string or 'unknown'."""
    try:
        r = subprocess.run(
            ["docker", "inspect", "--format", "{{.State.Status}}", name],
            capture_output=True, text=True, timeout=5,
        )
        return r.stdout.strip() or "unknown"
    except Exception:
        return "unknown"

print(f"\n{'='*60}", file=sys.stderr)
print(f"  vLLM 122B Startup Monitor", file=sys.stderr)
print(f"  Container: {CONTAINER}", file=sys.stderr)
print(f"  {datetime.now().strftime('%H:%M:%S')} — waiting for container...", file=sys.stderr)
print(f"{'='*60}", file=sys.stderr)

if not wait_for_container(CONTAINER):
    print(f"[ERROR] Container {CONTAINER} did not appear within 120s", file=sys.stderr)
    print(f"  Check: docker ps -a | grep {CONTAINER}", file=sys.stderr)
    sys.exit(1)

print(f"  Container found. Following logs...\n", file=sys.stderr)

FI_CACHE   = os.path.expanduser("~/thor-vllm-cache/flashinfer")
fi_before  = sum(1 for _ in Path(FI_CACHE).rglob("*.o")) if os.path.exists(FI_CACHE) else 0

accumulated_weight = 0

with tqdm(
    total=total_weight,
    desc="  vLLM startup",
    bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}] {postfix}",
    file=sys.stderr,
    colour="cyan",
    dynamic_ncols=True,
) as pbar:
    try:
        proc = subprocess.Popen(
            ["docker", "logs", "-f", "--timestamps", CONTAINER],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        last_fi_check  = time.monotonic()
        last_line_time = time.monotonic()
        fi_count       = fi_before
        monitor_start  = time.monotonic()
        server_ready   = False

        # ── HIGH-3 FIX: select-based non-blocking reads ────────────────────
        while time.monotonic() - monitor_start < MONITOR_TIMEOUT_S:

            # Check if docker logs subprocess itself has exited (daemon restart / container gone)
            if proc.poll() is not None:
                status = get_container_status(CONTAINER)
                if server_ready:
                    break  # Normal: server was ready, container still "running"
                remaining = total_weight - accumulated_weight
                if remaining > 0:
                    pbar.update(remaining)
                pbar.set_postfix_str(
                    f"docker logs exited (rc={proc.returncode}), "
                    f"container={status}"
                )
                print(
                    f"\n[ERROR] docker logs process exited (rc={proc.returncode}). "
                    f"Container state: {status}. "
                    f"vLLM may have crashed. Check: docker logs {CONTAINER} | tail -50",
                    file=sys.stderr,
                )
                sys.exit(1)

            # Non-blocking select: 5s poll interval
            ready, _, _ = select.select([proc.stdout], [], [], 5.0)

            if not ready:
                # No output — check stall timeout
                silent_s = time.monotonic() - last_line_time
                if silent_s > LINE_TIMEOUT_S:
                    status = get_container_status(CONTAINER)
                    pbar.set_postfix_str(
                        f"NO OUTPUT {silent_s:.0f}s — possible stall "
                        f"(container={status})"
                    )
                    print(
                        f"\n[WARNING] No log output for {silent_s:.0f}s. "
                        f"Container={status}. "
                        f"vLLM may be in a long CUDA compile phase. "
                        f"Manual check: docker logs {CONTAINER} | tail -5",
                        file=sys.stderr,
                    )
                    # Don't exit — CUDA graph compilation can legitimately be silent for minutes
                    # Reset the timer to avoid spamming warnings
                    last_line_time = time.monotonic()

                # Also update FlashInfer kernel count periodically during silence
                if time.monotonic() - last_fi_check > 30 and os.path.exists(FI_CACHE):
                    new_count = sum(1 for _ in Path(FI_CACHE).rglob("*.o"))
                    if new_count != fi_count:
                        fi_count = new_count
                        new_kernels = fi_count - fi_before
                        pbar.set_postfix_str(
                            f"FlashInfer compiling: +{new_kernels} new kernels "
                            f"({fi_count} total .o files)"
                        )
                    last_fi_check = time.monotonic()
                continue

            line = proc.stdout.readline()
            if not line:  # EOF
                status = get_container_status(CONTAINER)
                if server_ready:
                    break
                print(
                    f"\n[ERROR] Log stream closed (EOF). Container={status}. "
                    f"Possible OOM or SIGKILL.",
                    file=sys.stderr,
                )
                sys.exit(1)

            last_line_time = time.monotonic()
            line_stripped  = line.strip()

            # Update FlashInfer .o count every 10s
            now = time.monotonic()
            if now - last_fi_check > 10 and os.path.exists(FI_CACHE):
                new_count = sum(1 for _ in Path(FI_CACHE).rglob("*.o"))
                if new_count != fi_count:
                    fi_count = new_count
                    new_kernels = fi_count - fi_before
                    pbar.set_postfix_str(
                        f"FlashInfer: +{new_kernels} new kernels ({fi_count} total)"
                    )
                last_fi_check = now

            # Match milestones in order
            for pattern, label, weight in MILESTONES:
                if pattern in line_stripped and pattern not in seen:
                    seen.add(pattern)
                    accumulated_weight += weight
                    elapsed = time.monotonic() - start
                    pbar.update(weight)
                    pbar.set_postfix_str(f"{label} [{elapsed:.0f}s]")
                    if LOG_FILE:
                        try:
                            with open(LOG_FILE, "a") as f:
                                ts = datetime.now().strftime("%H:%M:%S")
                                f.write(
                                    f"[{ts}] +{elapsed:.0f}s "
                                    f"MILESTONE: {label}\n"
                                )
                        except OSError:
                            pass

            # Detect ready state
            if any(rs in line_stripped for rs in READY_STRINGS):
                remaining = total_weight - accumulated_weight
                if remaining > 0:
                    pbar.update(remaining)
                elapsed = time.monotonic() - start
                fi_after = (
                    sum(1 for _ in Path(FI_CACHE).rglob("*.o"))
                    if os.path.exists(FI_CACHE) else 0
                )
                pbar.set_postfix_str(
                    f"READY in {elapsed:.0f}s | "
                    f"+{fi_after - fi_before} new kernels"
                )
                server_ready = True
                if LOG_FILE:
                    try:
                        with open(LOG_FILE, "a") as f:
                            f.write(
                                f"[{datetime.now().strftime('%H:%M:%S')}] "
                                f"+{elapsed:.0f}s SERVER READY\n"
                            )
                    except OSError:
                        pass
                break

            # Detect fatal errors
            if any(err in line_stripped for err in ERROR_STRINGS):
                pbar.set_postfix_str(f"ERROR: {line_stripped[:80]}")
                print(f"\n\n[ERROR] Fatal vLLM error detected:", file=sys.stderr)
                print(f"  {line_stripped[:200]}", file=sys.stderr)
                print(
                    f"\nTo diagnose: docker logs {CONTAINER} 2>&1 | tail -100",
                    file=sys.stderr,
                )
                proc.kill()
                sys.exit(1)

    except KeyboardInterrupt:
        print("\n[INTERRUPTED] Startup monitor killed.", file=sys.stderr)
        proc.kill()
        sys.exit(130)
    finally:
        try:
            proc.kill()
        except Exception:
            pass

elapsed_total = time.monotonic() - start
fi_after = (
    sum(1 for _ in Path(FI_CACHE).rglob("*.o"))
    if os.path.exists(FI_CACHE) else 0
)

print(f"\n{'='*60}", file=sys.stderr)
print(f"  Startup complete in {elapsed_total:.0f}s ({elapsed_total/60:.1f}m)", file=sys.stderr)
print(f"  Milestones hit:    {len(seen)}/{len(MILESTONES)}", file=sys.stderr)
print(f"  FlashInfer kernels: {fi_before} → {fi_after} (+{fi_after - fi_before} new)", file=sys.stderr)
print(f"  Endpoint:          http://localhost:{EXPOSED_PORT}/v1", file=sys.stderr)
print(f"{'='*60}\n", file=sys.stderr)
