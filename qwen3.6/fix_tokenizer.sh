#!/bin/bash
# fix-tokenizer.sh — fix the "TokenizersBackend does not exist" error by correcting
# the tokenizer_class field in the checkpoint's tokenizer_config.json.
#
# ROOT CAUSE: the NVFP4 checkpoint was exported with transformers 5.x, which writes
#   "tokenizer_class": "TokenizersBackend"
# into tokenizer_config.json. The Thor image's vLLM 0.19.0 pins transformers <5,
# which has no such class. The documented fix (NVIDIA forum) is to replace that
# field with the standard Qwen tokenizer class the older transformers knows.
#
# This edits the file in your model dir, with a timestamped backup. Idempotent.
#
# Usage: ./fix-tokenizer.sh

set -uo pipefail
MODEL_DIR="$HOME/Qwen3.6-35B-A3B-NVFP4"
TCFG="$MODEL_DIR/tokenizer_config.json"

[ ! -f "$TCFG" ] && { echo "ERROR: $TCFG not found"; exit 1; }

echo "=== Tokenizer config fix ==="
echo "File: $TCFG"
echo ""

# Show the current tokenizer_class
CURRENT=$(grep -o '"tokenizer_class"[[:space:]]*:[[:space:]]*"[^"]*"' "$TCFG" || echo "(none found)")
echo "Current: $CURRENT"

if ! echo "$CURRENT" | grep -q "TokenizersBackend"; then
    echo ""
    echo "tokenizer_class is not 'TokenizersBackend' — either already fixed or different issue."
    echo "If you still get the error, paste the current tokenizer_class line and we'll adjust."
    exit 0
fi

# Backup
BACKUP="$TCFG.bak.$(date +%s)"
cp "$TCFG" "$BACKUP"
echo "Backup: $BACKUP"

# Determine the right replacement class. Qwen3.5/3.6 use the Qwen2 tokenizer family,
# which the image's transformers knows as "Qwen2Tokenizer" (fast) / "Qwen2TokenizerFast".
# Use the non-fast name; vLLM tokenizer_mode picks the implementation.
REPLACEMENT="Qwen2Tokenizer"

# Use python for safe JSON edit (preserves structure), fall back to sed if no python
if command -v python3 >/dev/null 2>&1; then
    python3 - "$TCFG" "$REPLACEMENT" << 'PY'
import json, sys
path, repl = sys.argv[1], sys.argv[2]
with open(path) as f:
    cfg = json.load(f)
old = cfg.get("tokenizer_class")
cfg["tokenizer_class"] = repl
with open(path, "w") as f:
    json.dump(cfg, f, indent=2, ensure_ascii=False)
print(f"  changed tokenizer_class: {old} -> {repl}")
PY
else
    sed -i 's/"tokenizer_class"[[:space:]]*:[[:space:]]*"TokenizersBackend"/"tokenizer_class": "Qwen2Tokenizer"/' "$TCFG"
    echo "  changed via sed -> Qwen2Tokenizer"
fi

echo ""
echo "New: $(grep -o '"tokenizer_class"[[:space:]]*:[[:space:]]*"[^"]*"' "$TCFG")"
echo ""
echo "Done. Relaunch: ./serve-qwen36-production.sh"
echo "If the standard config alone still errors on a missing tokenizer file, we may need"
echo "to also confirm tokenizer.json / vocab files are present (they ship with the model)."
echo ""
echo "Revert anytime: cp \"$BACKUP\" \"$TCFG\""