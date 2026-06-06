#!/bin/bash
# coherence-check.sh — prove the output is SANE, not just fast.
#
# The MTP x quantized-KV x CUDA-graph combination has a documented degenerate-output bug
# on Qwen3-Next/3.6 GDN hybrids (vLLM #40880): it can run at full speed while emitting
# garbage. A high tok/s number is worthless if the tokens are broken. Run this BEFORE
# trusting any benchmark, and after any config change.
#
# Usage: ./coherence-check.sh

set -euo pipefail
PORT=8001
MODEL="/model"
URL="http://localhost:${PORT}/v1/chat/completions"

ask() {
  local q="$1" max="${2:-1200}"
  curl -s "$URL" -H "Content-Type: application/json" \
    -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"${q}\"}],\"max_tokens\":${max},\"temperature\":0.7}" \
  | python3 -c "
import sys, json
try:
    d = json.load(sys.stdin)
    m = d['choices'][0]['message']
    fr = d['choices'][0].get('finish_reason','')
    content = m.get('content') or ''
    # Qwen3.6 thinking model: text lands in 'reasoning' and/or 'reasoning_content'
    reasoning = m.get('reasoning') or m.get('reasoning_content') or ''
    if content:
        if reasoning:
            print('[thinking]:', reasoning[:300].replace(chr(10),' '))
            print('[answer]:', content)
        else:
            print(content)
    elif reasoning:
        print('[thinking, no final answer emitted; finish_reason=%s]:' % fr)
        print(reasoning[:800])
    else:
        print('<empty>', json.dumps(d)[:300])
except Exception as e:
    print('<parse error:', e, '>')
"
}

echo "=== Coherence check 1: simple code task ==="
echo "Q: Write a Python function to merge two sorted lists."
echo "---"
ask "Write a Python function to merge two sorted lists into one sorted list, then explain it in two sentences." 1500
echo ""
echo "============================================================"
echo "=== Coherence check 2: reasoning ==="
echo "Q: If a train travels 60 mph for 2.5 hours, how far? Show steps."
echo "---"
ask "If a train travels at 60 mph for 2.5 hours, how far does it go? Show your reasoning step by step." 1200
echo ""
echo "============================================================"
echo "=== Coherence check 3: tool-call format (agentic readiness) ==="
echo "Q: a request that should elicit a clean tool call / structured reasoning"
echo "---"
ask "List three Python testing frameworks and one sentence on each." 1200
echo ""
echo "============================================================"
echo "=== Verdict (read the outputs above) ==="
echo "  GOOD  : coherent prose + correct code + ~150 miles with steps."
echo "  BROKEN: repetition loops, word salad, truncated garbage, wrong arithmetic."
echo ""
echo "  If BROKEN, you hit #40880 (MTP x FP8-KV x cudagraph). Fix options:"
echo "    1. ./serve-qwen36.sh safe        # cudagraph_mode=NONE (slower but correct)"
echo "    2. drop FP8 KV: edit config kv_cache_dtype: auto"
echo "    3. ./serve-qwen36.sh nomtp       # disable MTP, confirm baseline is clean"
echo "  Only trust a tok/s number when these three checks are GOOD."