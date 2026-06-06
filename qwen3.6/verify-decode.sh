#!/bin/bash
# full-decode-test.sh — one-stop decode diagnostic against the LIVE server.
# Pure HTTP + a bounded log read. No new engine, no docker exec, no hangs.
#
# Answers, in one run:
#   1. Which MoE backend actually engaged (native FP4 CUTLASS vs Marlin)?
#   2. Is the tuned Thor MoE config present, or are we on the slow default?
#   3. Decode tok/s + MTP acceptance on THREE workload types:
#        a) code completion  (high MTP acceptance expected — your real use)
#        b) structured/boilerplate (highest acceptance)
#        c) dense reasoning prose (worst case for MTP)
#      so you can see whether 34 was a workload artifact or a real ceiling.
#   4. Raw base rate sanity: reports server-side acceptance length per request.
#
# Usage: ./full-decode-test.sh

set -uo pipefail
PORT=8001
MODEL="/model"
CACHE_ROOT="$HOME/thor-vllm-cache"
NAME_FILE="$CACHE_ROOT/current-container-name"
URL="http://localhost:${PORT}/v1/chat/completions"

CONTAINER="$( [ -f "$NAME_FILE" ] && cat "$NAME_FILE" || echo vllm-qwen36 )"

echo "============================================================"
echo " FULL DECODE TEST — live server, no restart"
echo " container: $CONTAINER"
echo "============================================================"

# ── 0. Health ─────────────────────────────────────────────────────────────────
if ! curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "ERROR: server not responding on :${PORT}. Is it up?"
    exit 1
fi
echo "health: OK"

# ── 1+2. Backend + MoE-config from full startup logs (bounded) ────────────────
echo ""
echo "=== Backend & MoE config (from startup logs) ==="
LOGS="$(timeout 8 docker logs "$CONTAINER" 2>&1 | grep -iE 'NvFp4|MoE backend|CUTLASS|MARLIN|flashinfer|default MoE config|Thor.json|sub-optimal|attention backend' || true)"
if [ -z "$LOGS" ]; then
    echo "  (no matching log lines in window — server may have rotated logs)"
else
    echo "$LOGS" | sed 's/^/  /'
fi
echo ""
if echo "$LOGS" | grep -qiE "FLASHINFER_CUTLASS|NvFp4LinearBackend.FLASHINFER"; then
    echo "  >> VERDICT: native FP4 (FlashInfer CUTLASS) — FAST path confirmed."
elif echo "$LOGS" | grep -qiE "marlin"; then
    echo "  >> VERDICT: MARLIN fallback — SLOW path (40-60% loss)."
fi
if echo "$LOGS" | grep -qiE "default MoE config|sub-optimal"; then
    echo "  >> NOTE: using DEFAULT MoE config (no tuned NVIDIA_Thor.json)."
    echo "     Generating a tuned config is the main remaining decode lever."
fi

# ── 3. Decode measurement helper (streams, decode-only, reads server usage) ───
measure() {
  local label="$1" prompt="$2" maxtok="$3" temp="$4"
  python3 - "$PORT" "$MODEL" "$prompt" "$maxtok" "$temp" "$label" << 'PY'
import sys, json, time, urllib.request
port, model, prompt, maxtok, temp, label = sys.argv[1:7]
url = f"http://localhost:{port}/v1/chat/completions"
body = json.dumps({
    "model": model,
    "messages":[{"role":"user","content":prompt}],
    "max_tokens": int(maxtok), "temperature": float(temp),
    "stream": True, "stream_options":{"include_usage":True}
}).encode()
req = urllib.request.Request(url, data=body, headers={"Content-Type":"application/json"})
first=last=None; n=0; usage=None; t0=time.time()
with urllib.request.urlopen(req) as r:
    for raw in r:
        s=raw.decode(errors="ignore").strip()
        if not s.startswith("data: "): continue
        p=s[6:]
        if p=="[DONE]": break
        try: o=json.loads(p)
        except: continue
        if o.get("usage"): usage=o["usage"]
        ch=o.get("choices") or []
        if ch:
            d=ch[0].get("delta",{})
            if d.get("content") or d.get("reasoning") or d.get("reasoning_content"):
                now=time.time()
                if first is None: first=now
                last=now; n+=1
ttft=(first-t0) if first else 0
win=(last-first) if (first and last and last>first) else 0
toks=usage["completion_tokens"] if usage else n
rate=toks/win if win>0 else 0
print(f"  [{label}]")
print(f"    TTFT {ttft:.2f}s | gen {toks} tok | decode {win:.1f}s | RATE {rate:.1f} tok/s")
PY
  # pull the server-side acceptance for the request just completed
  sleep 1
  local acc
  acc="$(timeout 6 docker logs --tail 6 "$CONTAINER" 2>&1 | grep -iE 'acceptance length' | tail -1)"
  [ -n "$acc" ] && echo "    server: $(echo "$acc" | sed -E 's/.*(Mean acceptance[^,]*).*(Per-position[^,]*).*/\1 | \2/')"
}

echo ""
echo "=== Decode across workloads (warmup first, then 3 prompt types) ==="
# warmup, discarded
curl -s "$URL" -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":16}" >/dev/null 2>&1
sleep 1

measure "code-completion (your real workload; high MTP accept expected)" \
  "Complete and extend this Python module with full implementations: a QuickSort, a MergeSort, and a BinarySearchTree class with insert/search/delete. Write clean idiomatic code." \
  500 0.2
echo ""
measure "structured/boilerplate (highest MTP accept)" \
  "Write a Python dataclass for a User with id, name, email, created_at, and is_active fields, plus to_dict and from_dict methods. Just code." \
  400 0.2
echo ""
measure "dense reasoning prose (worst case for MTP)" \
  "Explain in depth how a B-tree database index works: node structure, search, insertion with splitting, deletion with merging, and disk-storage suitability." \
  500 0.7

echo ""
echo "============================================================"
echo " INTERPRETATION"
echo "  - If code/boilerplate rates are notably > prose rate, then 34 tok/s on the"
echo "    essay was a WORKLOAD artifact; your real coding workload runs faster."
echo "  - If ALL three are ~34 AND acceptance length ~1.9, base decode is the limit"
echo "    -> next lever is a tuned Thor MoE config (benchmark_moe.py --tune)."
echo "  - If acceptance length is ~1.0-1.3 everywhere, MTP isn't engaging -> check"
echo "    the drafter loaded and max_num_seqs=1 (it is)."
echo "  - Target effective: ~55-72 tok/s on accept-friendly (code) content."
echo "============================================================"