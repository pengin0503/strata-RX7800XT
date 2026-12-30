---
name: linux-build
description: Configure, build, and smoke-test `strata` and `strata-q4-lite` on Ubuntu 24.04.5 LTS with apt-installed ROCm 10.2 (`amdrocm10.2-gfx1101`, `amdrocm-core-sdk10.2-gfx1101`) targeting AMD Radeon RX 7800 XT (`gfx1101`).
---

# Ubuntu 24.04.5 LTS ROCm 10.2 Build Procedure (`gfx1101`)

Use this skill when building or rebuilding `strata` and `strata-q4-lite` on Ubuntu 24.04.5 LTS for the AMD Radeon RX 7800 XT (`gfx1101`).

## 1. Environment Rules (Hard Constraints)

- **ROCm 10.2 is installed via `apt`:** `amdrocm10.2-gfx1101` and `amdrocm-core-sdk10.2-gfx1101`.
- **NEVER run `amdgpu-install`** — it fails because `amdrocm-gfx1101` does not exist.
- **Do NOT install pip ROCm, TheRock, or Docker ROCm** on Linux; use only the system `apt` ROCm 10.2 toolchain.
- Always build in **`build-linux-gfx1101`** so Windows build directories (`build-gfx1101-verify`, `build-q4lite-standalone`) are never clobbered.

## 2. Pre-Flight Check & ROCm Root Auto-Detection

Run before configuring or building to confirm GPU visibility and resolve `ROCM_ROOT`:

```bash
# 1. Auto-detect ROCm 10.2 root
if [ -d /opt/rocm ]; then
  export ROCM_ROOT="/opt/rocm"
elif compgen -G "/opt/rocm-10.2*" > /dev/null; then
  export ROCM_ROOT="$(ls -d /opt/rocm-10.2* | sort -V | tail -n 1)"
elif command -v hipcc >/dev/null 2>&1; then
  export ROCM_ROOT="$(dirname "$(dirname "$(command -v hipcc)")")"
else
  echo "ERROR: ROCm 10.2 not found. Verify apt packages amdrocm10.2-gfx1101 and amdrocm-core-sdk10.2-gfx1101." >&2
  exit 1
fi

export HIP_PATH="${ROCM_ROOT}"
export PATH="${ROCM_ROOT}/bin:${ROCM_ROOT}/llvm/bin:${PATH}"
export LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}"

# 2. Confirm RX 7800 XT (gfx1101) and KERNEL_DISPATCH
rocminfo | grep -E "Name:|Marketing Name:|KERNEL_DISPATCH"
```

Expected `rocminfo` output includes `gfx1101`, `AMD Radeon RX 7800 XT`, and `KERNEL_DISPATCH`.

## 3. Configure (CMake + Ninja, `gfx1101`)

Run from the repository root. Uses `-S engine -B build-linux-gfx1101` to keep Linux artifacts isolated:

```bash
cmake -S engine -B build-linux-gfx1101 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_ENABLE_CUDA=OFF \ # HIP/ROCm gfx1101 build tree; build active RTX 3060 sm_86 CUDA libs (cuda_ffn_sm86, libstrata_cuda_ple_sm86, libstrata_cuda_dflash2_sm86) in separate build-linux-sm86
  -DCMAKE_PREFIX_PATH="${ROCM_ROOT}" \
  -DCMAKE_HIP_COMPILER="${ROCM_ROOT}/llvm/bin/clang++" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1101 \
  -DGPU_TARGETS=gfx1101 \
  -DAMDGPU_TARGETS=gfx1101
```

- **Optional `ccache` / `sccache`:** Add `-DSTRATA_ENABLE_SCCACHE=ON` (auto-detects `sccache` or `ccache` in `engine/CMakeLists.txt`), or pass `-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_HIP_COMPILER_LAUNCHER=ccache`.
- Keep experimental flags (e.g., `-DSTRATA_HOST_ZEN5=ON`, `-DSTRATA_ENABLE_THINLTO=ON`) opt-in only when explicitly requested.

## 4. Incremental Build (`strata` & `strata-q4-lite`)

Build both targets in parallel:

```bash
cmake --build build-linux-gfx1101 --target strata strata-q4-lite --parallel "$(nproc)"
```

Or build individually:

```bash
cmake --build build-linux-gfx1101 --target strata --parallel "$(nproc)"
cmake --build build-linux-gfx1101 --target strata-q4-lite --parallel "$(nproc)"
```

## 5. Post-Build Smoke Check

Verify dynamic linking, CLI entry points, and hardware-free CI checks:

```bash
# 1. Confirm no missing shared libraries (especially libamdhip64.so / libhipblas.so)
ldd build-linux-gfx1101/strata | grep -E "amdhip|hipblas|not found" || true
ldd build-linux-gfx1101/strata-q4-lite | grep -E "amdhip|hipblas|not found" || true

# 2. CLI smoke test
./build-linux-gfx1101/strata --help
./build-linux-gfx1101/strata-q4-lite --help

# 3. Hardware-free CI quick gate
python3 tools/ci_hardware_free_all.py --quick
```

## 6. Quick Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `hipcc: command not found` | `${ROCM_ROOT}/bin` not on `PATH` | Re-run Section 2 auto-detect and export `PATH="${ROCM_ROOT}/bin:${ROCM_ROOT}/llvm/bin:${PATH}"`; verify `dpkg -l 'amdrocm*10.2*'` |
| `libamdhip64.so: cannot open shared object file` | ROCm runtime libs missing from loader search path | Export `LD_LIBRARY_PATH="${ROCM_ROOT}/lib:${ROCM_ROOT}/lib64:${LD_LIBRARY_PATH:-}"` or run `sudo ldconfig` after adding `${ROCM_ROOT}/lib` to `/etc/ld.so.conf.d/rocm.conf` |
| `gfx1101` target mismatch / invalid device function | Stale cache or wrong `CMAKE_HIP_ARCHITECTURES` / `GPU_TARGETS` | Remove `build-linux-gfx1101/CMakeCache.txt` and reconfigure with `-DCMAKE_HIP_ARCHITECTURES=gfx1101 -DGPU_TARGETS=gfx1101 -DAMDGPU_TARGETS=gfx1101`; confirm `HSA_OVERRIDE_GFX_VERSION` is unset |
| Permission denied on `/dev/kfd` or `rocminfo` lists no GPU | User not in `render` / `video` groups | Run `sudo usermod -aG render,video "$USER"` and re-login (or start a fresh session with `newgrp render`) |
