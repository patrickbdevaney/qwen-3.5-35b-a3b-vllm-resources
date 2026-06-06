#!/bin/bash
# free-mem.sh — reclaim Thor host memory + tidy dead container records.
# Run this BETWEEN runs (on the rare occasion you must restart) or any time
# `free -h` shows MemAvailable dropping. Addresses the L4T page-cache leak.
#
# Does NOT touch a running server. Safe to run anytime.

echo "=== Before ==="
free -h | awk 'NR==1 || /^Mem:/'

# 1. Kill any stray vllm process (not the container — the process)
if pgrep -f "vllm serve" >/dev/null 2>&1; then
    echo ""
    echo "vllm serve is RUNNING. Not killing it (this script only frees cache)."
    echo "To stop it: sudo pkill -9 -f 'vllm serve' then re-run this."
else
    # 2. Reap dead container records in the background (never blocks)
    #    These accumulate from timestamped-name launches; harmless but tidy them.
    ( timeout 8 docker container prune -f >/dev/null 2>&1 ) &
    sleep 2
fi

# 3. The actual fix: sync + drop the leaked page cache
echo ""
echo "Dropping page cache..."
sudo sync
sudo sysctl -w vm.drop_caches=3 >/dev/null 2>&1 && echo "done" || echo "drop_caches failed"

# 4. Disable hugepages (idempotent; NVIDIA-recommended mitigation)
echo 0 | sudo tee /proc/sys/vm/nr_hugepages >/dev/null 2>&1 || true

echo ""
echo "=== After ==="
free -h | awk 'NR==1 || /^Mem:/'

AVAIL_GB=$(free -g | awk '/^Mem:/{print $7}')
echo ""
if [ "${AVAIL_GB:-0}" -lt 40 ] 2>/dev/null; then
    echo "MemAvailable still low (${AVAIL_GB} GiB). If a launch wedges or docker hangs,"
    echo "the documented recovery is a reboot — drop_caches eventually stops working"
    echo "once the leak is deep enough. A fresh boot restores ~118 GiB."
else
    echo "MemAvailable: ${AVAIL_GB} GiB — healthy. Safe to launch."
fi