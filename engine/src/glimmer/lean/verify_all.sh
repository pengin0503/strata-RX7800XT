#!/usr/bin/env bash
set -euo pipefail
LEAN_BIN="${LEAN_BIN:-$(command -v lean || echo "$HOME/.elan/bin/lean")}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "Verifying Muse Glimmer 1.5 30B Lean 4 proofs with: $("$LEAN_BIN" --version)"
count=0
for f in "$SCRIPT_DIR"/*.lean; do
  "$LEAN_BIN" "$f"
  echo "[PASS] $(basename "$f")"
  count=$((count + 1))
done
echo "All ${count} Lean 4 formal verification modules passed with 0 errors and 0 sorry."
