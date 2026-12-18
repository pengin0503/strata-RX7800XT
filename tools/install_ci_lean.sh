#!/usr/bin/env bash
# Install the standalone Lean compiler for CI. This repository has no Lake project.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || { echo "Lean CI installer requires Linux x86_64" >&2; exit 1; }
version=4.37.1
[[ "$(cat "$root/lean-toolchain")" == "leanprover/lean4:v$version" ]] ||
  { echo "Lean toolchain and verified release archive differ" >&2; exit 1; }
digest=dd354d8f12414de3ca9c53290c70c38f4272bd6d6c9b659da24fd3438873bea1
target="${1:?usage: install_ci_lean.sh <empty installation directory>}"
mkdir -- "$target"
archive="$(mktemp)"
trap 'rm -f -- "$archive"' EXIT
asset="lean-$version-linux"
curl --fail --silent --show-error --location --retry 2 --max-time 240 \
  "https://github.com/leanprover/lean4/releases/download/v$version/$asset.tar.zst" -o "$archive"
printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --status
tar --use-compress-program=zstd --extract --file "$archive" --directory "$target" \
  --strip-components=1 --wildcards "$asset/bin/lean" "$asset/lib/lean/*"
"$target/bin/lean" --version
