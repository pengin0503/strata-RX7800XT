#!/bin/bash
# Build a probe only. The timing binaries never write logits or disable screening.
set -euo pipefail
src=${1:?source root}
snap=${2:?runner snapshot}
dir=${3:?probe directory}
mkdir -p "$dir"
cp "$snap"/*.hsaco "$dir/"
python3 - "$src" "$dir" "${4:-tree}" <<'PY'
from pathlib import Path
import sys

root, dest = map(Path, sys.argv[1:3])
mode = sys.argv[3]
runner = (root / "engine/src/kfd_native/strata_glimmer_kfd.cpp").read_text()
device = (root / "engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip").read_text()

def replace(s, anchor, replacement):
    if s.count(anchor) != 1:
        raise ValueError(anchor)
    return s.replace(anchor, replacement)

# Non-speculative control with the same verifier arithmetic. Only the root
# is live. The other rows are padding and can never commit an ID or KV.
if mode == "root":
    runner = replace(runner, "const ArbitratorDecision dec = arb.decide(history);",
                     "const ArbitratorDecision dec{};")
    runner = replace(runner, "const bool copy_only = (dec.mode == DraftMode::CopyOnly);",
                     "const bool copy_only = true;")
    runner = replace(runner, "slot->btoks[m] = dec.match.block[m];",
                     "slot->btoks[m] = m == 0 ? anchor_tok : 0;")
    runner = replace(runner, "acc = committed_count(static_cast<int>(path.accepted_len));",
                     "acc = committed_count(1);")
elif mode != "tree":
    raise ValueError(mode)

anchor = "static_cast<uint64_t>(kMaxM) * lm_tiles * 4, false);\n    auto d_part_idx"
runner = replace(runner, anchor, "(64ull * lm_tiles + 16ull * V) * 4, true);\n    auto d_part_idx")
runner = replace(runner, "    int blocks = 0;\n    while (pos < prompt_n)", """
    if (!tree_mode || tree32_mode || !row_prefill || !disable_head_screen || !d_part_val->host_ptr) return 1;
    auto dump = [&](int tiles, int row, int token) {
        const auto* p = static_cast<const float*>(d_part_val->host_ptr) + 64 * tiles + row * V;
        if (row < 0 || row >= 16 || std::fwrite(&token, 4, 1, stderr) != 1 ||
            std::fwrite(p, 4, V, stderr) != size_t(V)) std::abort();
    };
    int blocks = 0;
    while (pos < prompt_n)""")
runner = replace(runner, "        pos += rows;\n    }\n    auto tp1", """
        if (last) dump(lm_tiles, rows > 16 ? 0 : rows - 1, next_tok);
        pos += rows;
    }
    auto tp1""")
runner = replace(runner, "            RoundOutcome outcome{};", """
            for (int i = 0; i < acc; ++i)
                dump((V + 63) / 64, path.accepted_node_indices[i], output[i]);
            RoundOutcome outcome{};""")
# Wave 27 inserts answer-channel tokens without evaluating the language head.
# Record their positions separately so they cannot be counted as predictions.
if "advance_forced(anchor_tok" in runner:
    runner = replace(runner, "                gen_ids.push_back(anchor_tok);", r"""
                std::printf("[FORCED] %zu %d\n", gen_ids.size(), anchor_tok);
                gen_ids.push_back(anchor_tok);""")
elif "MuseReasoningGuard" in runner:
    runner = replace(runner, "                    gen_ids.push_back(btok);\n                    history.append(btok);", r"""
                    std::printf("[FORCED] %zu %d\n", gen_ids.size(), btok);
                    gen_ids.push_back(btok);
                    history.append(btok);""")
start = device.index(" gemm_wmma_q6k_lmhead_argmax_kernel(")
anchor = "    float bv = (n_row < V && gm < M) ? (acc[vg] * sign_mul) : -INFINITY;"
device = device[:start] + replace(device[start:], anchor, """
    if (gm < M && gm < 16 && n_row < V)
      part_val[64 * num_tiles + gm * V + n_row] = acc[vg] * output_mult;
""" + anchor)
(dest / "runner.cpp").write_text(runner)
(dest / "df2.hip").write_text(device)
PY
inc=(-I"$src/engine/src/kfd_native" -I"$src/engine/src/glimmer" -I"$src/engine/src/glimmer/hip" -I"$src/engine/src" -I"$src/engine/include")
g++ -O3 -DNDEBUG -std=c++23 "${inc[@]}" "$dir/runner.cpp" -o "$dir/runner"
amdclang++ -x hip --cuda-device-only --no-gpu-bundle-output --offload-arch=gfx1101 \
    -mno-wavefrontsize64 -mcode-object-version=5 -fno-gpu-rdc -O3 -std=c++20 \
    -DSTRATA_ENABLE_HIP=1 -DSTRATA_WMMA_GFX11=1 -DSTRATA_NATIVE_KFD_ONLY=1 \
    -D__HIP_PLATFORM_AMD__=1 "${inc[@]}" -o "$dir/glimmer_dflash2_gfx1101.gfx1101.hsaco" "$dir/df2.hip"
