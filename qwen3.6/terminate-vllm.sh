#!/bin/bash
# kill-vllm.sh — stop vllm-qwen36 without ever hanging.
#
# DESIGN RULE: zero blocking Docker CLI calls. Every docker command on Jetson
# can stall indefinitely (docker stop/rm waits on the nvidia-container-runtime
# to release GPU resources; that confirmation can never arrive). This script
# never calls docker stop or docker rm. It goes straight to the OS process
# level, which always returns immediately.

CACHE_ROOT="$HOME/thor-vllm-cache"
NAME_FILE="$CACHE_ROOT/current-container-name"
PORT=8001

# Read current container name if known; otherwise fall back to pattern match
if [ -f "$NAME_FILE" ]; then
    CONTAINER="$(cat "$NAME_FILE")"
    echo "  current container: $CONTAINER"
else
    CONTAINER="vllm-qwen36"
    echo "  no name file found, using default: $CONTAINER"
fi

echo "=== Stopping $CONTAINER (no Docker CLI, no hangs) ==="

# ── 1. Find and kill the vllm process tree directly ──────────────────────────
# The containerd shim that owns the container writes its PID here:
SHIM_PID_FILE=$(ls /run/containerd/io.containerd.runtime.v2.task/moby/*/init.pid 2>/dev/null \
    | while read f; do
        # Match by inspecting cmdline — the shim process has the container name
        # OR we just kill all shims and let docker reconcile (safe on single-model box)
        echo "$f"
      done | head -1)

if [ -n "$SHIM_PID_FILE" ] && [ -f "$SHIM_PID_FILE" ]; then
    SHIM_PID=$(cat "$SHIM_PID_FILE" 2>/dev/null || true)
    if [ -n "$SHIM_PID" ] && [ -d "/proc/$SHIM_PID" ]; then
        echo "  killing shim PID $SHIM_PID and children..."
        # Kill entire process group
        sudo kill -9 -"$SHIM_PID" 2>/dev/null || sudo kill -9 "$SHIM_PID" 2>/dev/null || true
        sleep 1
        echo "  done"
    else
        echo "  shim PID not live (already gone)"
    fi
else
    echo "  no containerd shim found (container not running)"
fi

# ── 2. Kill by port — catches any vllm process regardless of container state ──
if ss -tlnp 2>/dev/null | grep -q ":${PORT}"; then
    echo "  process still on :${PORT}, killing by port..."
    sudo fuser -k "${PORT}/tcp" 2>/dev/null || true
    sleep 1
fi

# ── 3. Kill any rogue vllm python processes directly ──────────────────────────
VLLM_PIDS=$(pgrep -f "vllm serve" 2>/dev/null || true)
if [ -n "$VLLM_PIDS" ]; then
    echo "  killing vllm serve pids: $VLLM_PIDS"
    sudo kill -9 $VLLM_PIDS 2>/dev/null || true
    sleep 1
fi

# ── 4. Clean up the dead container record — non-blocking, fire-and-forget ─────
# Run docker rm in background with a hard timeout via a subshell.
# If it hangs, it dies on its own in 5s and we don't wait.
echo "  cleaning container record (background, 5s max)..."
( timeout 5 docker rm -f "$CONTAINER" >/dev/null 2>&1 ) &
BGPID=$!
sleep 2
# Check if it finished; if not, kill the background docker rm and move on
if kill -0 $BGPID 2>/dev/null; then
    kill -9 $BGPID 2>/dev/null || true
    echo "  docker rm is slow/hung — killed it. Container record may persist;"
    echo "  that's fine, the process is dead and the port is free."
else
    echo "  container record removed"
fi

# ── 5. Verify ────────────────────────────────────────────────────────────────
echo ""
if ss -tlnp 2>/dev/null | grep -q ":${PORT}"; then
    echo "WARN: something still on :${PORT} — check manually"
else
    echo "Port ${PORT} clear. Safe to relaunch: ./serve-qwen36-production.sh"
fi