// SPDX-License-Identifier: MIT
// Hardware-free unit test for PLaMo 3 Translate on Strata RX 7800 XT (gfx1101).
// Compiles cleanly under both C++20 (-Wall -Wextra -Werror -fsanitize=address,undefined)
// and C++23 (CMake HardwareFreeTests).
#include "strata/artifact/model_family.hpp"
#include "strata/core/v8_multimodel_geometry.hpp"
#include "plamo3_config.hpp"
#include "plamo3_swa_kv_cache.hpp"
#include "plamo3_gfx1101_kernels.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    using namespace strata;
    using namespace strata::plamo3;
    using namespace strata::plamo3::kernels;

    // 1. ModelFamily registration
    assert(model_family_from_arch("plamo3") == ModelFamily::Plamo3);
    assert(std::string(model_family_arch(ModelFamily::Plamo3)) == "plamo3");
    assert(std::string(model_family_title(ModelFamily::Plamo3)) == "PLaMo 3 Translate");

    // 2. All 4 variants SWA period-8 layer partition & GQA ratio
    const auto c08 = Plamo3Config::translate_0p8b();
    const auto c2  = Plamo3Config::translate_2b();
    const auto c8  = Plamo3Config::translate_8b();
    const auto c31 = Plamo3Config::translate_31b();

    assert(c08.count_full_layers() == 2 && c08.count_swa_layers() == 14 && c08.gqa_ratio() == 16);
    assert(c2.count_full_layers()  == 3 && c2.count_swa_layers()  == 21 && c2.gqa_ratio()  == 6);
    assert(c8.count_full_layers()  == 4 && c8.count_swa_layers()  == 28 && c8.gqa_ratio()  == 8);
    assert(c31.count_full_layers() == 8 && c31.count_swa_layers() == 56 && c31.gqa_ratio() == 8);
    assert(!c08.tie_word_embeddings && !c2.tie_word_embeddings && !c8.tie_word_embeddings && c31.tie_word_embeddings);
    assert(!c8.is_full_attn(0) && !c8.is_full_attn(6) && c8.is_full_attn(7) && c8.is_full_attn(31));

    // 3. SWA KV cache savings at 32K (82.0% reduction with W=2048, chunk=0; ~81.3% with chunk=256)
    const auto kv8_exact = estimate_kv_budget(c8, 32768, 0, 2);
    assert(kv8_exact.full_baseline_bytes == 2048ull * 1024ull * 1024ull);
    assert(kv8_exact.swa_optimized_bytes == 368ull * 1024ull * 1024ull);
    assert(kv8_exact.saved_pct() > 81.9 && kv8_exact.saved_pct() < 82.1);

    const auto fit8_q4 = evaluate_rx7800xt_fit(c8, 5280435808ull, 32768, 256, 2, 512);
    assert(fit8_q4.fits_100pct_vram);
    assert(fit8_q4.headroom_mib > 9500);

    const auto fit31_q4 = evaluate_rx7800xt_fit(c31, 19526584032ull, 32768, 256, 2, 512);
    assert(!fit31_q4.fits_100pct_vram);

    // 4. V8 multimodel geometry presets
    const auto p8 = strata::core::v8::get_model_profile(strata::core::v8::ModelProfileId::PLAMO3_TRANSLATE_8B);
    assert(p8.n_layers == 32 && p8.n_global_or_qsa_layers == 4 && p8.n_swa_layers == 28);
    assert(p8.local_swa_kv.sliding_window == 2048 && p8.native_context == 32768);

    // 5. RMSNorm + sandwich post-norm + residual add parity
    std::vector<float> res = {1.0f, -2.0f, 3.0f, -4.0f};
    std::vector<float> sub = {0.5f, 0.5f, 0.5f, 0.5f};
    std::vector<float> pw  = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> nw  = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> out(4, 0.0f);
    ref_sandwich_postnorm_res_prenorm_f32(res.data(), sub.data(), pw.data(), nw.data(), out.data(), 4, 1e-6f);
    assert(std::fabs(res[0] - 2.0f) < 1e-4f);
    assert(std::isfinite(out[0]) && std::isfinite(out[3]));

    // 6. NeoX half-split YaRN RoPE concentration & norm preservation
    std::vector<float> qvec(128, 0.0f);
    qvec[0] = 1.0f;
    qvec[64] = 0.0f;
    ref_neox_rope_head_f32(qvec.data(), 128, 123, true, c8);
    const double conc = c8.yarn_concentration();
    const double norm = std::sqrt(static_cast<double>(qvec[0]) * qvec[0] + static_cast<double>(qvec[64]) * qvec[64]);
    assert(std::fabs(norm - conc) < 1e-5);

    // 7. Packed SwiGLU [2*FF]
    std::vector<float> gu = {0.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> sw(2, 0.0f);
    ref_swiglu_packed_f32(gu.data(), sw.data(), 2);
    assert(std::fabs(sw[0] - 0.0f) < 1e-6f);
    const float expected1 = (2.0f / (1.0f + std::exp(-2.0f))) * 4.0f;
    assert(std::fabs(sw[1] - expected1) < 1e-5f);

    // 8. SWA-bounded GQA decode attention (pos=5, window=4 -> attends t in [2..5])
    Plamo3Config tiny = c08;
    tiny.n_head = 2;
    tiny.n_head_kv = 1;
    tiny.head_dim = 4;
    tiny.swa_window = 4;
    std::vector<float> q_rot(8, 0.25f);
    std::vector<float> k_cache(4 * 1 * 4, 0.25f);
    std::vector<float> v_cache(4 * 1 * 4, 1.5f);
    std::vector<float> attn_out(8, 0.0f);
    ref_swa_gqa_decode_f32(q_rot.data(), k_cache.data(), v_cache.data(), attn_out.data(), 5, 4, false, tiny);
    for (float v : attn_out) {
        assert(std::fabs(v - 1.5f) < 1e-4f);
    }

    std::printf("test_plamo3_rx7800xt: ALL PASSED\n");
    return 0;
}
