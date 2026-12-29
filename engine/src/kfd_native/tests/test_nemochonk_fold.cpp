// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../../nemochonk/nemochonk_gguf_95b_mapper.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <unistd.h>

int main() {
    // GGUF block 3 contains DSA (sublayer 5) and the first routed FFN (6).
    auto path = std::filesystem::temp_directory_path() / ("nano-fold-" + std::to_string(getpid()));
    {
        std::ofstream f(path, std::ios::binary);
        auto put = [&](auto x) { f.write(reinterpret_cast<const char*>(&x), sizeof(x)); };
        auto str = [&](std::string_view s) { put(uint64_t(s.size())); f << s; };
        f << "GGUF";
        put(3u); put(4ULL); put(1ULL);
        str("nemochonk.block_count"); put(4u); put(40u);
        uint64_t off = 0;
        for (auto key : {"blk.3.attn_q.weight", "blk.3.ffn_up_exps.weight",
                         "blk.3.ffn_down_shexp.weight", "blk.3.ffn_gate_inp.weight"}) {
            str(key); put(1u); put(8ULL); put(0u); put(off);
            off += 32;
        }
        f << std::string(160, '\0');
    }
    strata::nemochonk::Gguf95bMapper mapper;
    const auto result = mapper.map_and_plan_from_file(path);
    std::filesystem::remove(path);
    assert(result.mapped_tensors.size() == 4);
    assert(result.mapped_tensors.front().sublayer_index == 5);
    assert(result.sublayers[6].routed_expert_bytes == 32);
    assert(result.sublayers[6].has_shared_expert);
    assert(result.sublayers[6].has_router);
    assert(mapper.reader().resolve_ggml_type_name(16) == "IQ2_XXS");
}
