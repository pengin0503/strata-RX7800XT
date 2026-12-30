#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

chmod +x .githooks/pre-commit tools/check_context_ssot.py
git config core.hooksPath .githooks

echo "Installed Strata context SSOT git hooks (core.hooksPath = .githooks)."
python3 tools/check_context_ssot.py
