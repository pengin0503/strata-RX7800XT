#!/usr/bin/env python3
"""Inspect the actual LLVM gfx1101 assembly. Counts are static, not timings."""
import re
import sys
from pathlib import Path

data = Path(sys.argv[1]).read_text()
if 'amdgcn-amd-amdhsa--gfx1101' not in data:
    raise SystemExit("Expected a gfx1101 code object listing")
rows = {}
for kernel in re.finditer(r"^\s*\.amdhsa_kernel +([^ \n]+)(.*?); COMPUTE_PGM_RSRC2:", data, re.M | re.S):
    name, metadata = kernel.groups()
    case = re.search(r"hc_exact_dot8_probeILi(\d+)ELi(\d+)ELi(\d+)", name)
    if not case:
        continue
    fmt, chunks, tokens = map(int, case.groups())
    if not re.search(r"\.amdhsa_wavefront_size32\s+1", metadata):
        raise SystemExit(f"not Wave32: {name}")
    labels = ["NumVgprs", "NumSgprs", "ScratchSize", "codeLenInByte", "Occupancy"]
    res = [int(re.search(label + r"[ =:]+(\d+)", metadata)[1]) for label in labels]
    code = data[data.index(name + ":"):].split(".Lfunc_end", 1)[0]
    ops = re.findall(r"^\t([a-z]\w*)\s", code, re.M)
    key = (tokens, chunks, fmt)
    fail = key in rows or res[2] != 0 or any("scratch" in op for op in ops)
    if fail:
        raise SystemExit(f"unexpected duplicate or scratch traffic {name}")
    counts = ["v_", "global_load", "v_fma_mix"]
    rows[key] = [sum(op.startswith(prefix) for op in ops) for prefix in counts] + res

if set(rows) != {(t, c, f) for t in [1, 3] for c in [4, 8] for f in range(4)}:
    raise SystemExit("Missing a comparison variant")
print("tokens terms codec VALU VMEM FMA_mix VGPR SGPR scratch code_bytes LLVM_occupancy")
for (t, c, f), metrics in sorted(rows.items()):
    print(t, c * 8, ["BF16", "F12", "Q8-lattice", "exact-FP16"][f], *metrics)
