// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_main_serve.inl
// Included inside main() of mix_main.cpp when --serve is enabled.

        auto proto = [&](const char* fmt, ...) {
            char buf[2048];
            va_list ap;
            va_start(ap, fmt);
            vsnprintf(buf, sizeof buf, fmt, ap);
            va_end(ap);
            std::fputs(buf, proto_out);
            std::fputc('\n', proto_out);
            std::fflush(proto_out);
        };
        auto now_s = []() {
            return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        auto parse_strict_long = [](const std::string& s, long& out) -> bool {
            if (s.empty()) return false;
            errno = 0;
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
            out = v;
            return true;
        };
        auto parse_strict_float = [](const std::string& s, float& out) -> bool {
            if (s.empty()) return false;
            errno = 0;
            char* end = nullptr;
            const float v = std::strtof(s.c_str(), &end);
            if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
            out = v;
            return true;
        };

        struct ServeInputState {
            std::atomic<bool> stop_flag{false};
            bool gen_active = false;
            std::mutex in_mu;
            std::condition_variable in_cv;
            std::deque<std::string> in_lines;
            bool in_eof = false;
        };
        auto input_state = std::make_shared<ServeInputState>();
        std::thread reader_thread([st = input_state]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    std::lock_guard<std::mutex> lk(st->in_mu);
                    if (st->gen_active) {
                        st->stop_flag.store(true, std::memory_order_release);
                    }
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(st->in_mu);
                    st->in_lines.push_back(std::move(line));
                }
                st->in_cv.notify_one();
            }
            {
                std::lock_guard<std::mutex> lk(st->in_mu);
                st->in_eof = true;
            }
            st->in_cv.notify_one();
        });
        reader_thread.detach();

        std::string model_base = mix_path;
        auto slash = model_base.find_last_of("/\\");
        if (slash != std::string::npos) model_base = model_base.substr(slash + 1);
        auto parse_serve_kv_cap_tokens = [](const char* raw, uint64_t fallback) noexcept -> uint64_t {
            if (!raw || raw[0] == '\0') return fallback;
            // Reject leading whitespace or sign characters so negative overrides never wrap.
            if (raw[0] < '0' || raw[0] > '9') return fallback;
            errno = 0;
            char* end = nullptr;
            const unsigned long long parsed = std::strtoull(raw, &end, 10);
            if (end == raw || *end != '\0' || errno == ERANGE || parsed == 0ULL) return fallback;
            return static_cast<uint64_t>(parsed);
        };
        auto parse_kv_format_kind = [](const std::string& name) noexcept -> strata::mix::KvFormatKind {
            if (name == "k5v4") return strata::mix::KvFormatKind::K5V4;
            if (name == "k8v4") return strata::mix::KvFormatKind::K8V4;
            if (name == "int8") return strata::mix::KvFormatKind::Int8;
            if (name == "fp16") return strata::mix::KvFormatKind::Fp16;
            return strata::mix::KvFormatKind::Int8;
        };
        const uint64_t default_serve_kv_cap =
            rt.max_ctx > 0 ? static_cast<uint64_t>(rt.max_ctx) : strata::mix::kQwen4ProdContextCapTokens;
        const uint64_t serve_kv_cap_tokens =
            parse_serve_kv_cap_tokens(std::getenv("STRATA_SERVE_KV_CAP_TOKENS"), default_serve_kv_cap);
        strata::mix::ServeCumulativeKvLedger kv_ledger(serve_kv_cap_tokens);
        strata::mix::DepthAwareConcurrencyGuard depth_guard;
        depth_guard.kv_format = parse_kv_format_kind(kv_name);
        uint64_t active_session_id = 1ULL;
        const uint32_t ready_rec_slots = depth_guard.max_slots_for_depth(
            rt.max_ctx > 0 ? static_cast<uint64_t>(rt.max_ctx) : serve_kv_cap_tokens);

        proto("INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip model=%s layers=40 vocab=%zu chunk=%d session_reuse=1 kv=%s spec=%s images=0 loras=%d lora_active=%d kv_cap_tokens=%llu kv_resident_tokens=%llu kv_evicted_sessions=%zu kv_rec_max_slots=%u",
              model_base.c_str(), vocab.size(), prefill_chunk, kv_name.c_str(), enable_spec ? "mtp" : "off",
              rt.loaded_lora_count, rt.active_lora_count(),
              static_cast<unsigned long long>(kv_ledger.cap_tokens()),
              static_cast<unsigned long long>(kv_ledger.total_resident_tokens()),
              kv_ledger.evicted_sessions(),
              static_cast<unsigned>(ready_rec_slots));
        proto("READY %d stop kv_resident_tokens=%llu kv_evicted_sessions=%zu kv_rec_max_slots=%u",
              rt.max_ctx,
              static_cast<unsigned long long>(kv_ledger.total_resident_tokens()),
              kv_ledger.evicted_sessions(),
              static_cast<unsigned>(ready_rec_slots));

        struct AdaptiveSpecLenController {
            float p_ewma = 0.65f;
            int cur_k = 1;
            int cooldown = 0;
            int zero_streak = 0;
            bool initialized = false;

            static bool env_enabled() noexcept {
                const char* v = std::getenv("STRATA_ADAPTIVE_SPEC_LEN");
                if (!v || v[0] == '\0') return false;
                errno = 0;
                char* end = nullptr;
                const long parsed = std::strtol(v, &end, 10);
                return end != v && *end == '\0' && errno != ERANGE && parsed != 0;
            }

            static float grow_thresh(int k) {
                return std::min(0.92f, 0.65f + 0.08f * static_cast<float>(std::max(0, k - 1)));
            }

            static float shrink_thresh(int k) {
                return std::max(0.25f, grow_thresh(std::max(1, k - 1)) - 0.15f);
            }

            void reset(int init_k, int max_spec) {
                p_ewma = 0.65f;
                cur_k = std::clamp(init_k, 1, std::max(1, max_spec));
                cooldown = 0;
                zero_streak = 0;
                initialized = true;
            }

            int start_turn(int init_k, int max_spec) {
                const int hi = std::max(1, max_spec);
                if (!initialized) {
                    reset(init_k, hi);
                } else {
                    cur_k = std::clamp(cur_k, 1, hi);
                    zero_streak = 0;
                    cooldown = 0;
                }
                return cur_k;
            }

            int update(int drafted, int accepted, int max_spec) {
                const int hi = std::max(1, max_spec);
                const int d = std::max(1, drafted);
                const int a = std::clamp(accepted, 0, d);
                const float obs = static_cast<float>(a) / static_cast<float>(d);
                p_ewma = 0.75f * p_ewma + 0.25f * obs;
                zero_streak = (a == 0) ? (zero_streak + 1) : 0;
                if (cooldown > 0) --cooldown;

                cur_k = std::clamp(cur_k, 1, hi);
                if (cur_k > 1 && (zero_streak >= 2 || (cooldown == 0 && p_ewma <= shrink_thresh(cur_k)))) {
                    --cur_k;
                    cooldown = 2;
                    zero_streak = 0;
                } else if (cur_k < hi && cooldown == 0 && p_ewma >= grow_thresh(cur_k)) {
                    ++cur_k;
                    cooldown = 2;
                }
                return cur_k;
            }
        };
        AdaptiveSpecLenController adaptive_spec;

        strata::mix::ServeBufferPool serve_bufs(4096, 4096);
        auto emit_token_fast = [&](int32_t tok) {
            const std::string_view sv = serve_bufs.format_token_line(tok);
            (void)std::fwrite(sv.data(), 1, sv.size(), proto_out);
            std::fflush(proto_out);
        };
        auto flush_batched_tokens = [&]() {
            const auto& lb = serve_bufs.line_buf();
            if (!lb.empty()) {
                (void)std::fwrite(lb.data(), 1, lb.size(), proto_out);
                std::fflush(proto_out);
                serve_bufs.clear_line();
            }
        };

        std::vector<int32_t> resident;
        resident.reserve(4096);
        while (true) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(input_state->in_mu);
                input_state->in_cv.wait(lk, [&]() { return !input_state->in_lines.empty() || input_state->in_eof; });
                if (input_state->in_lines.empty() && input_state->in_eof) break;
                line = std::move(input_state->in_lines.front());
                input_state->in_lines.pop_front();
            }
            if (line.empty()) continue;
            if (line == "QUIT") break;
            if (line == "LORA_LIST") {
                for (size_t i = 0; i < rt.loaded_loras.size(); ++i) {
                    const auto& lm = rt.loaded_loras[i];
                    proto("LORA %zu scale=%.6f rank=%d tensors=%d path=%s",
                          i, lm.scale, lm.max_rank, lm.tensor_count, lm.path.c_str());
                }
                proto("OK LORA_LIST count=%zu lora_active=%d", rt.loaded_loras.size(), rt.active_lora_count());
                continue;
            }
            if (line == "LORA_SCALE" || line.rfind("LORA_SCALE ", 0) == 0) {
                std::istringstream lss(line);
                std::string lcmd, idx_str, scale_str, extra;
                long idx_val = -1;
                float new_scale = 0.0f;
                if (!(lss >> lcmd >> idx_str) || !parse_strict_long(idx_str, idx_val) ||
                    idx_val < 0 || idx_val >= static_cast<long>(rt.loaded_lora_count)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                if (!(lss >> scale_str) || (lss >> extra) || !parse_strict_float(scale_str, new_scale)) {
                    proto("ERR invalid_lora_scale");
                    continue;
                }
                const int idx = static_cast<int>(idx_val);
                if (!rt.set_lora_scale(idx, new_scale)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                if (enable_spec && !rt.lm_head_loras.empty()) {
                    size_t f16_li = 0, q8_li = 0;
                    for (const auto& lp : rt.lm_head_loras) {
                        if (lp.is_q8_0) {
                            if (q8_li < mtp.lm_head_loras_q8.size()) mtp.lm_head_loras_q8[q8_li].eff_scale = lp.scale;
                            ++q8_li;
                        } else {
                            if (f16_li < mtp.lm_head_loras.size()) mtp.update_lora_scale(f16_li, lp.scale);
                            ++f16_li;
                        }
                    }
                    mtp.invalidate_graphs();
                }
                resident.clear();
                kv_ledger.remove(active_session_id);
                proto("OK LORA_SCALE idx=%d scale=%.6f", idx, new_scale);
                continue;
            }
            if (line == "LORA_LAYER_MASK" || line.rfind("LORA_LAYER_MASK ", 0) == 0) {
                std::istringstream lss(line);
                std::string lcmd, idx_str, start_str, end_str, scale_str, extra;
                long idx_val = -1, start_val = -1, end_val = -1;
                float new_scale = 0.0f;
                if (!(lss >> lcmd >> idx_str) || !parse_strict_long(idx_str, idx_val) ||
                    idx_val < 0 || idx_val >= static_cast<long>(rt.loaded_lora_count)) {
                    proto("ERR invalid_lora_index");
                    continue;
                }
                if (!(lss >> start_str >> end_str) || !parse_strict_long(start_str, start_val) ||
                    !parse_strict_long(end_str, end_val)) {
                    proto("ERR invalid_layer_range");
                    continue;
                }
                if (!(lss >> scale_str) || (lss >> extra) || !parse_strict_float(scale_str, new_scale)) {
                    proto("ERR invalid_lora_scale");
                    continue;
                }
                const int idx = static_cast<int>(idx_val);
                const int start_layer = static_cast<int>(start_val);
                const int end_layer = static_cast<int>(end_val);
                if (!rt.set_lora_layer_mask(idx, start_layer, end_layer, new_scale)) {
                    proto("ERR invalid_layer_range");
                    continue;
                }
                resident.clear();
                kv_ledger.remove(active_session_id);
                proto("OK LORA_LAYER_MASK idx=%d start=%d end=%d scale=%.6f", idx, start_layer, end_layer, new_scale);
                continue;
            }
            if (line.rfind("GEN ", 0) != 0) {
                proto("ERR unknown command");
                continue;
            }

            {
                std::lock_guard<std::mutex> lk(input_state->in_mu);
                input_state->stop_flag.store(false, std::memory_order_release);
                input_state->gen_active = true;
            }
            struct GenActiveGuard {
                std::shared_ptr<ServeInputState> st;
                ~GenActiveGuard() {
                    std::lock_guard<std::mutex> lk(st->in_mu);
                    st->gen_active = false;
                }
            } gen_active_guard{input_state};

            // Zero-copy string_view parsing of GEN <max_new> [k=v ...] <csv_ids>.
            const std::string_view line_sv(line);
            size_t scan_pos = 3;  // skip "GEN"
            auto next_ws_token = [&]() -> std::string_view {
                while (scan_pos < line_sv.size() &&
                       (line_sv[scan_pos] == ' ' || line_sv[scan_pos] == '\t')) {
                    ++scan_pos;
                }
                const size_t start = scan_pos;
                while (scan_pos < line_sv.size() &&
                       line_sv[scan_pos] != ' ' && line_sv[scan_pos] != '\t') {
                    ++scan_pos;
                }
                return line_sv.substr(start, scan_pos - start);
            };
            int req_max_new = 256;
            const std::string_view max_new_sv = next_ws_token();
            if (!max_new_sv.empty()) {
                int parsed_max = 256;
                const auto [p, ec] = std::from_chars(max_new_sv.data(), max_new_sv.data() + max_new_sv.size(), parsed_max, 10);
                if (ec == std::errc{} && p == max_new_sv.data() + max_new_sv.size()) {
                    req_max_new = parsed_max;
                }
            }
            if (req_max_new < 0) req_max_new = 0;

            std::string_view last_field;
            bool image_rejected = false;
            for (std::string_view tok_sv = next_ws_token(); !tok_sv.empty(); tok_sv = next_ws_token()) {
                if (tok_sv.find('=') != std::string_view::npos) {
                    if (tok_sv.rfind("image=", 0) == 0) {
                        proto("ERR image: picture reader not enabled on strata-mix");
                        last_field = {};
                        image_rejected = true;
                        break;
                    }
                    continue;
                }
                last_field = tok_sv;
            }
            if (last_field.empty()) {
                if (!image_rejected) proto("ERR missing prompt token ids");
                continue;
            }
            if (!serve_bufs.parse_csv_token_ids(last_field, MixRuntime::kV)) {
                proto("ERR empty prompt token ids");
                continue;
            }
            const auto& req_ids = serve_bufs.token_ids();
            if (static_cast<int>(req_ids.size()) >= rt.max_ctx) {
                proto("ERR prompt length %zu exceeds max_ctx %d", req_ids.size(), rt.max_ctx);
                continue;
            }

            size_t reused = 0;
            if (!resident.empty() && req_ids.size() > resident.size()) {
                const size_t lcp = strata::mix::StrictResumePlanner::longest_common_prefix(
                    resident.data(), resident.size(), req_ids.data(), req_ids.size());
                if (lcp == resident.size()) reused = resident.size();
            }
            const bool adaptive_spec_on = enable_spec && AdaptiveSpecLenController::env_enabled();
            const int max_spec_k = std::clamp(spec_auto ? 4 : std::max(spec_k, 1), 1, 4);
            if (reused == 0) {
                rt.reset();
                if (enable_spec) mtp.reset();
                adaptive_spec.initialized = false;
                resident.clear();
                ++active_session_id;
            } else {
                proto("RESUME %zu", reused);
            }
            (void)kv_ledger.admit_or_update(active_session_id, static_cast<uint64_t>(req_ids.size()));

            const auto turn_env = MixRuntime::DecodeStepEnvSnapshot::capture();
            const double tp0 = now_s();
            const size_t new_n = req_ids.size() - reused;
            int next_tok = -1;
            int32_t srv_draft[5] = {};
            int srv_k = adaptive_spec_on
                            ? adaptive_spec.start_turn(std::clamp(spec_k, 1, max_spec_k), max_spec_k)
                            : std::clamp(spec_k, 1, 4);
            if (new_n > 1 && prefill_chunk != 0) {
                const int batch_n = static_cast<int>(new_n) - 1;
                const bool feed_mtp_kv = enable_spec && (req_ids.size() <= 64);
                rt.prefill_chunks(
                    req_ids.data() + reused,
                    batch_n,
                    prefill_chunk,
                    feed_mtp_kv
                        ? std::function<void(const float*, int, int)>([&](const float* d_h_chunk, int off0, int n_c) {
                              for (int i = 0; i < n_c; ) {
                                  const int step_n = std::min(4, n_c - i);
                                  const int abs_pos = static_cast<int>(reused) + off0 + i;
                                  mtp.step(d_h_chunk + static_cast<size_t>(i) * rt.kHD,
                                           req_ids.data() + abs_pos + 1,
                                           step_n, abs_pos, /*commit_kv=*/true, /*want_next=*/false);
                                  i += step_n;
                              }
                          })
                        : std::function<void(const float*, int, int)>{});
                next_tok = rt.step(req_ids.back(), /*want_next=*/true, false, &turn_env);
                if (enable_spec) {
                    const int32_t mtp_tok = next_tok;
                    const int last_pos = static_cast<int>(req_ids.size()) - 1;
                    srv_draft[0] = mtp.step(rt.d_h, &mtp_tok, 1, last_pos, /*commit_kv=*/true, /*want_next=*/true);
                    for (int j = 1; j < srv_k; ++j) {
                        if (last_pos + j >= rt.max_ctx) { srv_k = j; break; }
                        srv_draft[j] = mtp.step(mtp.last_stream(), &srv_draft[j - 1], 1,
                                                last_pos + j, /*commit_kv=*/false, /*want_next=*/true);
                    }
                }
            } else {
                for (size_t i = reused; i < req_ids.size(); ++i) {
                    if (input_state->stop_flag.load(std::memory_order_acquire)) break;
                    const bool is_last = (i + 1 == req_ids.size());
                    next_tok = rt.step(req_ids[i], is_last, false, &turn_env);
                    if (enable_spec) {
                        const int32_t mtp_tok = is_last ? next_tok : req_ids[i + 1];
                        const int d0 = mtp.step(rt.d_h, &mtp_tok, 1, static_cast<int>(i), /*commit_kv=*/true, /*want_next=*/is_last);
                        if (is_last) {
                            srv_draft[0] = d0;
                            for (int j = 1; j < srv_k; ++j) {
                                if (static_cast<int>(i) + j >= rt.max_ctx) { srv_k = j; break; }
                                srv_draft[j] = mtp.step(mtp.last_stream(), &srv_draft[j - 1], 1,
                                                        static_cast<int>(i) + j, /*commit_kv=*/false, /*want_next=*/true);
                            }
                        }
                    }
                }
            }
            const double tp1 = now_s();
            const double prompt_ms = (tp1 - tp0) * 1000.0;
            const double prefill_tps = (prompt_ms > 0.0) ? (new_n / (prompt_ms / 1000.0)) : 0.0;
            proto("PP %zu %zu %.1f %.1f", new_n, new_n, prompt_ms, prefill_tps);

            const bool prefill_cancelled = input_state->stop_flag.load(std::memory_order_acquire);
            if (prefill_cancelled) {
                rt.reset();
                if (enable_spec) mtp.reset();
                resident.clear();
            } else {
                resident.reserve(req_ids.size() + static_cast<size_t>(req_max_new));
                if (reused == 0) {
                    resident.assign(req_ids.begin(), req_ids.end());
                } else {
                    resident.insert(resident.end(), req_ids.begin() + static_cast<std::ptrdiff_t>(reused), req_ids.end());
                }
            }
            const double td0 = now_s();
            int made = 0;
            const char* reason = "length";
            auto is_stop_tok = [&](int tok) {
                if (tok == eos_id || tok == eot_id || tok == pad_id) return true;
                return vocab.size() > 248046 && (tok == 248046 || tok == 248044);
            };
            if (prefill_cancelled || input_state->stop_flag.load(std::memory_order_acquire)) {
                reason = "cancel";
            } else if (req_max_new == 0) {
                reason = "length";
            } else if (!enable_spec) {
                for (int step_i = 0; step_i < req_max_new; ++step_i) {
                    if (input_state->stop_flag.load(std::memory_order_acquire)) { reason = "cancel"; break; }
                    if (rt.pos + 1 >= rt.max_ctx) { reason = "length"; break; }
                    const int tok = next_tok;
                    if (is_stop_tok(tok)) { reason = "stop"; break; }
                    emit_token_fast(tok);
                    ++made;
                    if (step_i + 1 < req_max_new && !input_state->stop_flag.load(std::memory_order_acquire)) {
                        resident.push_back(tok);
                        next_tok = rt.step(tok, /*want_next=*/true, false, &turn_env);
                    }
                }
            } else {
                // Speculative MTP decode loop (2x+ speedup on gfx1101)
                if (is_stop_tok(next_tok)) {
                    reason = "stop";
                } else {
                    emit_token_fast(next_tok);
                    ++made;
                    float ema_acc = 0.70f;
                    bool done_gen = (made >= req_max_new);
                    while (!done_gen && !input_state->stop_flag.load(std::memory_order_acquire)) {
                        if (rt.pos + srv_k + 2 >= rt.max_ctx) { reason = "length"; break; }
                        const int N = srv_k + 1;
                        int32_t win[5] = {next_tok, srv_draft[0], srv_draft[1], srv_draft[2], srv_draft[3]};
                        int32_t am[5] = {};
                        int keep = 1;
                        const int pos_before = rt.pos;
                        rt.verify_step(win, N, am, keep, &turn_env);
                        resident.insert(resident.end(), win, win + keep);
                        serve_bufs.clear_line();
                        for (int j = 0; j < keep; ++j) {
                            const int32_t tok = am[j];
                            if (is_stop_tok(tok)) {
                                reason = "stop";
                                done_gen = true;
                                break;
                            }
                            serve_bufs.append_token_line(tok);
                            ++made;
                            if (made >= req_max_new) {
                                reason = "length";
                                done_gen = true;
                                break;
                            }
                        }
                        flush_batched_tokens();
                        if (done_gen || input_state->stop_flag.load(std::memory_order_acquire)) {
                            if (input_state->stop_flag.load(std::memory_order_acquire)) reason = "cancel";
                            if (pos_before + keep <= rt.max_ctx) {
                                (void)mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/false);
                            } else {
                                resident.clear();
                            }
                            break;
                        }
                        if (adaptive_spec_on) {
                            srv_k = adaptive_spec.update(srv_k, keep - 1, max_spec_k);
                        } else if (spec_auto) {
                            const float r = static_cast<float>(keep - 1) / static_cast<float>(srv_k);
                            ema_acc = 0.78f * ema_acc + 0.22f * r;
                            if (srv_k == 1 && ema_acc > 0.74f) srv_k = 2;
                            else if (srv_k == 2 && ema_acc > 0.78f) srv_k = 3;
                            else if (srv_k == 3 && ema_acc > 0.92f) srv_k = 4;
                            else if (srv_k == 2 && ema_acc < 0.56f) srv_k = 1;
                            else if (srv_k == 3 && ema_acc < 0.66f) srv_k = 2;
                            else if (srv_k == 4 && ema_acc < 0.84f) srv_k = 3;
                        }
                        next_tok = am[keep - 1];
                        srv_draft[0] = mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/true);
                        for (int j = 1; j < srv_k; ++j) {
                            if (pos_before + keep + j - 1 >= rt.max_ctx) { srv_k = j; break; }
                            srv_draft[j] = mtp.step(mtp.last_stream(), &srv_draft[j - 1], 1,
                                                    pos_before + keep + j - 1, /*commit_kv=*/false, /*want_next=*/true);
                        }
                    }
                }
            }
            // Uphold strict resident/rt.pos invariant (e.g. if speculative verify broke early on stop/length)
            if (resident.size() != static_cast<size_t>(rt.pos)) {
                resident.clear();
            }
            if (prefill_cancelled || resident.empty()) {
                kv_ledger.remove(active_session_id);
            } else {
                (void)kv_ledger.admit_or_update(active_session_id, static_cast<uint64_t>(resident.size()));
            }
            const uint64_t stat_depth_tokens =
                resident.empty() ? static_cast<uint64_t>(req_ids.size()) : static_cast<uint64_t>(resident.size());
            const uint32_t stat_rec_slots = depth_guard.max_slots_for_depth(stat_depth_tokens);
            const double td1 = now_s();
            const double decode_ms = (td1 - td0) * 1000.0;
            const double decode_tps = (decode_ms > 0.0 && made > 0) ? (made / (decode_ms / 1000.0)) : 0.0;
            proto("STAT prefetch_hit=0 h2d_mb_per_tok=0 ssd_mb_per_tok=0 decode_tps=%.2f prefill_tps=%.2f kv_resident_tokens=%llu kv_evicted_sessions=%zu kv_rec_max_slots=%u",
                  decode_tps, prefill_tps,
                  static_cast<unsigned long long>(kv_ledger.total_resident_tokens()),
                  kv_ledger.evicted_sessions(),
                  static_cast<unsigned>(stat_rec_slots));
            proto("DONE %d %zu %.1f %.1f %s 0 0 %zu 0 0", made, req_ids.size(), prompt_ms, decode_ms, reason, reused);
        }
        if (proto_out != stdout) std::fclose(proto_out);
        return 0;
