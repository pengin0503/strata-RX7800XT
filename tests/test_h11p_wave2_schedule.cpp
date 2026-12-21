#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../engine/src/prefill/moe_fused_iq_h11p_wave2.hpp"

namespace w2 = strata::prefill::h11p_w2;

static void test_env_parser() {
    assert(!w2::parse_w2_env(nullptr));
    assert(!w2::parse_w2_env(""));
    assert(!w2::parse_w2_env("0"));
    assert(!w2::parse_w2_env("2"));
    assert(!w2::parse_w2_env("10"));
    assert(!w2::parse_w2_env(" 1"));
    assert(!w2::parse_w2_env("true"));
    assert(w2::parse_w2_env("1"));
}

static void test_policy_selection() {
    // 1. Default W2=0 preserves exact legacy behavior.
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.gu = true;
        in.w2_env = 0;
        in.b_short_env = -1;
        const auto d = w2::select_policy(in);
        assert(!d.b_short && !d.w2_db && d.within_budget);
        assert(d.est_vgprs == 147 + 16);
    }
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.gu = true;
        in.w2_env = 0;
        in.b_short_env = 1;
        const auto d = w2::select_policy(in);
        assert(d.b_short && !d.w2_db && d.within_budget);
        assert(d.est_vgprs == 147);
    }

    // 2. W2=1 on gfx1101 unlocks async B + double-buffered K-step within 192 VGPRs.
    struct Expected { int qtype; bool gu; int vgprs; };
    const Expected cases[] = {
        {w2::kTypeIq3Xxs, true,  147 + 16 + 4},  // 167
        {w2::kTypeIq3Xxs, false, 144 + 16 + 4},  // 164
        {w2::kTypeIq3S,   true,  152 + 16 + 4},  // 172
        {w2::kTypeIq3S,   false, 148 + 16 + 4},  // 168
        {w2::kTypeIq2Xxs, true,  157 + 16 + 3},  // 176
        {w2::kTypeIq2Xxs, false, 150 + 16 + 3},  // 169
        {w2::kTypeIq2Xs,  true,  160 + 16 + 3},  // 179
        {w2::kTypeIq2S,   true,  160 + 16 + 3},  // 179
    };
    for (const auto& c : cases) {
        w2::PolicyInput in{};
        in.qtype = c.qtype;
        in.gu = c.gu;
        in.w2_env = 1;
        in.b_short_env = -1;
        const auto d = w2::select_policy(in);
        assert(!d.b_short && d.w2_db && d.within_budget);
        assert(d.est_vgprs == c.vgprs);
        assert(d.est_vgprs <= w2::kDefaultVgprBudget);
    }

    // 3. Explicit B_SHORT=1 overrides W2 async B.
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.w2_env = 1;
        in.b_short_env = 1;
        const auto d = w2::select_policy(in);
        assert(d.b_short && !d.w2_db && d.within_budget);
    }

    // 4. Non-gfx1101, incompatible variants, and ineligible types disable W2_DB.
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.w2_env = 1;
        in.is_gfx1101 = false;
        assert(!w2::select_policy(in).w2_db);
    }
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.w2_env = 1;
        in.fold = true;
        assert(!w2::select_policy(in).w2_db);
    }
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.w2_env = 1;
        in.tail_zero = true;
        assert(!w2::select_policy(in).w2_db);
    }
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.w2_env = 1;
        in.iq3_scale = true;
        assert(!w2::select_policy(in).w2_db);
    }
    {
        w2::PolicyInput in{};
        in.qtype = 12;  // Q4_K (ineligible for W2_DB)
        in.w2_env = 1;
        assert(!w2::select_policy(in).w2_db);
    }

    // 5. Tight VGPR budget graceful fallbacks.
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.gu = true;
        in.w2_env = 1;
        in.vgpr_budget = 165;  // fits async B (163), not double buffer (167)
        const auto d = w2::select_policy(in);
        assert(!d.b_short && !d.w2_db && d.within_budget && d.est_vgprs == 163);
    }
    {
        w2::PolicyInput in{};
        in.qtype = w2::kTypeIq3Xxs;
        in.gu = true;
        in.w2_env = 1;
        in.vgpr_budget = 150;  // only fits B_SHORT=true (147)
        const auto d = w2::select_policy(in);
        assert(d.b_short && !d.w2_db && d.within_budget && d.est_vgprs == 147);
    }
}

static void test_schedule_bijection_and_hazards() {
    const int ns_list[] = {1, 2, 3, 4, 5, 8, 16, 32};
    for (int ns : ns_list) {
        const auto ops = w2::build_w2_db_schedule(ns);
        std::vector<int> load_w(static_cast<size_t>(ns), 0);
        std::vector<int> put_w(static_cast<size_t>(ns), 0);
        std::vector<int> load_b(static_cast<size_t>(ns), 0);
        std::vector<int> store_b(static_cast<size_t>(ns), 0);
        std::vector<int> wmma(static_cast<size_t>(ns), 0);
        std::vector<int> loaded_slot(static_cast<size_t>(ns), -1);

        int slot_stage[2] = {-1, -1};
        bool slot_dirty[2] = {false, false};
        int b_reg_stage = -1;
        bool b_reg_dirty = false;
        int lds_w_stage = -1;
        int lds_b_stage = -1;
        int barrier_w_stage = -1;
        int barrier_b_stage = -1;
        int wmma_count = 0;

        for (size_t i = 0; i < ops.size(); ++i) {
            const auto& op = ops[i];
            assert(op.stage >= 0 && op.stage < ns);

            switch (op.kind) {
                case w2::OpKind::LoadW: {
                    assert(op.slot == 0 || op.slot == 1);
                    // No WAR/WAW overwrite of an unconsumed slot!
                    assert(!slot_dirty[op.slot]);
                    // Overlap check: for stage >= 1, LoadW(s) is issued before PutW(s-1).
                    if (op.stage >= 1) {
                        assert(put_w[static_cast<size_t>(op.stage - 1)] == 0);
                    }
                    slot_stage[op.slot] = op.stage;
                    slot_dirty[op.slot] = true;
                    loaded_slot[static_cast<size_t>(op.stage)] = op.slot;
                    load_w[static_cast<size_t>(op.stage)]++;
                    break;
                }
                case w2::OpKind::PutW: {
                    assert(op.slot == 0 || op.slot == 1);
                    assert(slot_dirty[op.slot]);
                    assert(slot_stage[op.slot] == op.stage);
                    assert(loaded_slot[static_cast<size_t>(op.stage)] == op.slot);
                    // Ensure LDS wasn't overwritten before barrier after prior WMMA.
                    if (op.stage > 0) {
                        assert(wmma[static_cast<size_t>(op.stage - 1)] == 1);
                    }
                    slot_dirty[op.slot] = false;
                    lds_w_stage = op.stage;
                    put_w[static_cast<size_t>(op.stage)]++;
                    break;
                }
                case w2::OpKind::LoadB: {
                    assert(!b_reg_dirty);
                    b_reg_stage = op.stage;
                    b_reg_dirty = true;
                    load_b[static_cast<size_t>(op.stage)]++;
                    break;
                }
                case w2::OpKind::StoreB: {
                    assert(b_reg_dirty && b_reg_stage == op.stage);
                    if (op.stage > 0) {
                        assert(wmma[static_cast<size_t>(op.stage - 1)] == 1);
                    }
                    b_reg_dirty = false;
                    lds_b_stage = op.stage;
                    store_b[static_cast<size_t>(op.stage)]++;
                    break;
                }
                case w2::OpKind::Barrier: {
                    barrier_w_stage = lds_w_stage;
                    barrier_b_stage = lds_b_stage;
                    break;
                }
                case w2::OpKind::Wmma: {
                    assert(op.stage == wmma_count);
                    assert(barrier_w_stage == op.stage);
                    assert(barrier_b_stage == op.stage);
                    wmma[static_cast<size_t>(op.stage)]++;
                    wmma_count++;
                    break;
                }
            }
        }

        // Exact bijection: every stage in [0, ns) executes each phase exactly once.
        assert(wmma_count == ns);
        assert(!slot_dirty[0] && !slot_dirty[1] && !b_reg_dirty);
        for (int s = 0; s < ns; ++s) {
            const auto su = static_cast<size_t>(s);
            assert(load_w[su] == 1);
            assert(put_w[su] == 1);
            assert(load_b[su] == 1);
            assert(store_b[su] == 1);
            assert(wmma[su] == 1);
        }
    }
}

static uint32_t xorshift32(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float rand_unit(uint32_t& state) {
    return static_cast<float>(static_cast<int32_t>(xorshift32(state) & 0xFFFFu) - 32768) / 32768.0f;
}

static void test_synthetic_gemm_parity() {
    constexpr int kM = 16;   // sample output channels
    constexpr int kTP = 128; // max paired token rows
    constexpr int kStageK = 64;

    const int ns_list[] = {1, 2, 3, 4, 8, 32};
    const int nrows_list[] = {1, 15, 16, 17, 63, 64, 65, 127, 128};

    uint32_t rng = 0xC0FFEE42u;
    for (int ns : ns_list) {
        const int kd = ns * kStageK;
        std::vector<float> weights(static_cast<size_t>(kM) * kd);
        std::vector<float> act(static_cast<size_t>(kTP) * kd);
        for (auto& v : weights) v = rand_unit(rng);
        for (auto& v : act) v = rand_unit(rng);

        const auto sched = w2::build_w2_db_schedule(ns);

        for (int nrows : nrows_list) {
            // Direct reference GEMM (unpipelined).
            std::vector<float> ref(static_cast<size_t>(kM) * kTP, 0.0f);
            for (int r = 0; r < nrows; ++r) {
                for (int m = 0; m < kM; ++m) {
                    float acc = 0.0f;
                    for (int s = 0; s < ns; ++s) {
                        for (int k = 0; k < kStageK; ++k) {
                            const int col = s * kStageK + k;
                            acc += weights[static_cast<size_t>(m) * kd + col] *
                                   act[static_cast<size_t>(r) * kd + col];
                        }
                    }
                    ref[static_cast<size_t>(m) * kTP + r] = acc;
                }
            }

            // Simulate double-buffered W2_DB schedule with tail row clamping (same as min(ur, nrows - 1)).
            std::vector<float> raw_db[2];
            raw_db[0].assign(static_cast<size_t>(kM) * kStageK, 0.0f);
            raw_db[1].assign(static_cast<size_t>(kM) * kStageK, 0.0f);
            std::vector<float> b_reg(static_cast<size_t>(kTP) * kStageK, 0.0f);
            std::vector<float> wt_lds(static_cast<size_t>(kM) * kStageK, 0.0f);
            std::vector<float> bt_lds(static_cast<size_t>(kTP) * kStageK, 0.0f);
            std::vector<float> out(static_cast<size_t>(kM) * kTP, 0.0f);

            for (const auto& op : sched) {
                switch (op.kind) {
                    case w2::OpKind::LoadW:
                        for (int m = 0; m < kM; ++m) {
                            std::memcpy(&raw_db[op.slot][static_cast<size_t>(m) * kStageK],
                                        &weights[static_cast<size_t>(m) * kd + op.stage * kStageK],
                                        static_cast<size_t>(kStageK) * sizeof(float));
                        }
                        break;
                    case w2::OpKind::PutW:
                        wt_lds = raw_db[op.slot];
                        break;
                    case w2::OpKind::LoadB:
                        for (int r = 0; r < kTP; ++r) {
                            const int r_act = (r < nrows) ? r : (nrows - 1);
                            std::memcpy(&b_reg[static_cast<size_t>(r) * kStageK],
                                        &act[static_cast<size_t>(r_act) * kd + op.stage * kStageK],
                                        static_cast<size_t>(kStageK) * sizeof(float));
                        }
                        break;
                    case w2::OpKind::StoreB:
                        bt_lds = b_reg;
                        break;
                    case w2::OpKind::Barrier:
                        break;
                    case w2::OpKind::Wmma:
                        for (int r = 0; r < nrows; ++r) {
                            for (int m = 0; m < kM; ++m) {
                                float acc = out[static_cast<size_t>(m) * kTP + r];
                                for (int k = 0; k < kStageK; ++k) {
                                    acc += wt_lds[static_cast<size_t>(m) * kStageK + k] *
                                           bt_lds[static_cast<size_t>(r) * kStageK + k];
                                }
                                out[static_cast<size_t>(m) * kTP + r] = acc;
                            }
                        }
                        break;
                }
            }

            // Bit-exact comparison on every live element.
            for (int m = 0; m < kM; ++m) {
                for (int r = 0; r < nrows; ++r) {
                    const size_t idx = static_cast<size_t>(m) * kTP + r;
                    assert(std::memcmp(&out[idx], &ref[idx], sizeof(float)) == 0);
                }
            }
        }
    }
}

int main() {
    test_env_parser();
    test_policy_selection();
    test_schedule_bijection_and_hazards();
    test_synthetic_gemm_parity();
    std::printf("PASS: test_h11p_wave2_schedule (env, policy, bijection/hazards, bit-exact GEMM parity)\n");
    return 0;
}
