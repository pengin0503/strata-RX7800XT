# Lane 04: `gfx1101` `spill=0` ELF/HSACO Gate & GPU-MCU Safety Certificate Verifier

Target hardware & environment:
- **GPU**: AMD Radeon RX 7800 XT (`gfx1101`, RDNA3)
- **Topology**: 30 WGP / 60 CU (2 paired CUs per WGP), Wave32
- **LDS Caps**: 64 KiB (65,536 B) per CTA, 128 KiB (131,072 B) shared per WGP
- **OS / Toolchain**: Ubuntu 24.04.5 LTS, ROCm 10.2 (`llvm-readelf --notes`)
- **Implementation**: Standard-library-only Python 3 (`tools/r24_gfx1101_spill_and_cert_check.py`)

## Overview

Lane 04 provides two mandatory build/CI verification gates for `pengin0503/strata-RX7800XT` R24 GPU-MCU kernels and execution plans:

1. **`check-notes` (`spill=0` ELF/HSACO Note Checker)**
   Inspects `.hsaco` / `.hip.o` binaries via `llvm-readelf --notes` (or parses raw AMDGPU PAL/HSA YAML metadata directly) and enforces zero register/stack spills, Wave32 execution, and CTA-LDS bounds on every kernel in `amdhsa.kernels`.
2. **`verify-plan` (GPU-MCU Safety Certificate Verifier)**
   Validates a JSON execution plan against `gfx1101` hardware topology, kernarg chaining, LDS, control-flow/PC bounds, and Track A/B isolation contracts, producing a deterministic `r24.gpu_mcu.cert.v1` JSON certificate with a canonical SHA-256 plan digest.

## Gate 1: `spill=0` ELF/HSACO Note Checker

Every kernel entry under `amdhsa.kernels` must declare and satisfy all six invariants:

| AMDGPU Metadata Field | Required Constraint | Rationale (`gfx1101`) |
| --- | --- | --- |
| `.vgpr_spill_count` | `== 0` | Zero VGPR scratch spills in persistent GPU-MCU kernels |
| `.sgpr_spill_count` | `== 0` | Zero SGPR scratch spills |
| `.private_segment_fixed_size` | `== 0` | No private scratch memory allocation |
| `.uses_dynamic_stack` | `== false` | Deterministic stack-free execution |
| `.group_segment_fixed_size` | `<= 65536` | RDNA3 64 KiB per-CTA LDS hardware cap |
| `.wavefront_size` | `== 32` | Native RDNA3 Wave32 mode |

Missing required metadata fields, malformed scalar types, mismatched `amdhsa.target` (when present or `--require-gfx1101-target` is set), or empty `amdhsa.kernels` blocks fail the gate with exit code `1`.

### Usage

```bash
# Inspect a compiled .hsaco or .hip.o binary on a ROCm 10.2 host
python3 tools/r24_gfx1101_spill_and_cert_check.py check-notes \
  --hsaco build/r24_mcu_kernel.hsaco \
  --require-gfx1101-target \
  --json

# Inspect captured `llvm-readelf --notes` output or raw YAML
python3 tools/r24_gfx1101_spill_and_cert_check.py check-notes \
  --notes-file build/r24_mcu_kernel.notes.txt
```

## Gate 2: GPU-MCU Safety Certificate Verifier (`verify-plan`)

Validates five contract domains on a JSON execution plan:

1. **30 WGP / 60 CU Mask Pairing & Exclusive/Shared Invariants (`wgp_cu_masks`)**
   - `wgp_mask` must be non-zero and fit within 30 bits (`0x3FFFFFFF`).
   - `cu_mask` must fit within 60 bits (`0x0FFFFFFFFFFFFFFF`) and match exact 2-CU WGP pairing (`WGP w <-> {CU 2w, CU 2w+1}`).
   - `exclusive_wgp_mask` and `shared_wgp_mask` must be disjoint (`(excl & shared) == 0`) and cover `wgp_mask` when both are provided.
   - Optional `topology.partitions` entries are checked for exclusive/shared non-overlap, subset containment within `wgp_mask`, and paired `cu_mask` consistency.
2. **Kernarg Chaining Contract (`kernarg_chaining`)**
   - When `kernarg.chaining_enabled` is `true`: `slot_stride_bytes >= 416` and `args_bytes + meta_bytes <= 384` (and `<= slot_stride_bytes`).
3. **LDS Limits (`lds_limits`)**
   - `lds.cta_lds_bytes <= 65536` (and any per-node `lds_bytes <= 65536`).
   - `lds.wgp_shared_lds_bytes <= 131072` (and `cta_lds_bytes * ctas_per_wgp <= 131072` when `ctas_per_wgp` is provided).
4. **Plan PC Bounds & Control-Flow Graph (`pc_bounds`)**
   - Non-empty `nodes` list with valid `entry_pc` in `[0, len(nodes) - 1]`.
   - All explicit jump/branch targets (`next_pc`, `jump_target`, `target_pc`, `branch_target`, `jump_targets`) lie within `[0, len(nodes) - 1]`, and non-terminal nodes cannot fall off the end of the plan.
   - At least one `kNodeEnd` node is reachable from `entry_pc`, and every reachable node has a path to `kNodeEnd` (no inescapable trap loops).
   - No unbounded infinite loops: removing edges from nodes carrying a valid `loop_continue_flag` bound (with positive `max_iterations` if specified) must leave the reachable subgraph acyclic.
5. **Track A/B Isolation (`track_isolation`)**
   - `track` must be `"A"` or `"B"`.
   - When `track == "A"`, Track B opcodes (`kNodeHostCallback`, `kNodeDynamicAlloc`, `kNodeExternalRpc`, `kNodeTrackBExec`, `kNodeAsyncHostSync`, `kNodeDynamicDispatch`, `kNodeSpeculativeBranch`, `kNodeHostFence`, `kNodeTrackB*`, `track_b:*`, or node-level `"track": "B"`) are strictly rejected.

### Certificate Schema (`r24.gpu_mcu.cert.v1`)

The output JSON is deterministic (sorted keys, no timestamps or random IDs) and includes:
- `schema`: `"r24.gpu_mcu.cert.v1"`
- `target`: `"gfx1101"`
- `plan_id`: Plan identifier string
- `plan_sha256`: SHA-256 hex digest of canonical plan JSON (`sort_keys=True, separators=(",", ":")`)
- `status`: `"PASS"` or `"FAIL"` (`passed`: boolean)
- `summary`: Extracted metrics (`track`, `wgp_count`, `cu_count`, `chaining_enabled`, `cta_lds_bytes`, `wgp_shared_lds_bytes`, `node_count`)
- `checks`: Per-gate pass/fail status and reason lists
- `reasons`: Flat list of all failure reasons (`[]` on `PASS`)

### Usage

```bash
python3 tools/r24_gfx1101_spill_and_cert_check.py verify-plan \
  --plan plans/decode_track_a.json \
  --out build/decode_track_a.cert.json
```

## Verification

Run the standard-library unit test suite:

```bash
python3 -m unittest discover -s tests -v
```
