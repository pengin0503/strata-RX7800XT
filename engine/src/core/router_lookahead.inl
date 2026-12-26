// Included in namespace strata::core. Only the source and CPU dot backend
// are external to the predictor; no GPU runtime is needed for host tests.
static inline int la_pc64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int n = 0;
    for (; x != 0; x &= x - 1) ++n;
    return n;
#endif
}

RouterLookahead::~RouterLookahead() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

void RouterLookahead::set_foresight(ForesightSwap* fs) {
    std::unique_lock<std::mutex> lk(mu_);
    // detaching: a prediction in progress finishes first (the swap space is about to go away)
    if (fs == nullptr && busy_) cv_.wait(lk, [&] { return !busy_; });
    fs_ = fs;
}

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err, bool allow_cold_source) {
    if (thread_.joinable()) { err = "RouterLookahead: already started"; return false; }
    if (src == nullptr || (!allow_cold_source && !src->warms())) { err = "RouterLookahead: the expert source does not warm"; return false; }
    if (n_embd <= 0 || n_expert <= 0 || n_embd % 8 != 0 ||
        n_embd > (std::numeric_limits<int>::max)() || n_expert > (std::numeric_limits<int>::max)() ||
        (uint64_t) n_embd > (uint64_t) SIZE_MAX / (uint64_t) n_expert) {
        err = "RouterLookahead: n_embd is not a multiple of 8";
        return false;
    }
    const size_t router_elems = (size_t) ((uint64_t) n_embd * (uint64_t) n_expert);
    for (const auto& r : routers)
        if (r.size() != router_elems) { err = "RouterLookahead: a router of another shape"; return false; }
    routers_ = std::move(routers);
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
    src_ = src;
    x_.assign((size_t) (8 * n_embd), 0.f);
    work_x_.resize((size_t) (8 * n_embd));
    res_.reserve((size_t) (4 * n_expert));
    work_res_.reserve((size_t) (4 * n_expert));
    thread_ = std::thread([this] {
        strata::platform::name_this_thread("strata-lookahead");
        strata::aux_cpus::pin_current_thread();
        try {
            run();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata: router lookahead worker exception: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "strata: router lookahead worker unknown exception\n");
        }
    });
    return true;
}

void RouterLookahead::submit(int64_t layer, const float* x, int64_t n_tok, const int32_t* host_res) {
    if (layer < -1 || layer + 1 >= (int64_t) routers_.size() || n_tok <= 0 || x == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // Zero-drop latest-submission overwrite: even when busy_ is true, overwrite the pending staging slot
        // (worker runs from work_x_ / work_res_) so the freshest L+1/L+2 prediction is never skipped!
        if (pending_) skipped_.fetch_add(1, std::memory_order_relaxed);  // superseded unstarted older layer
        n_tok_ = (std::min<int64_t>)(n_tok, 8);
        std::memcpy(x_.data(), x, (size_t) (n_tok_ * n_embd_) * sizeof(float));
        layer_ = layer + 1;
        has_res_ = host_res != nullptr;
        if (has_res_) {   // the rows of layer + 1 .. + depth, as they are now: the table changes while this runs
            const int64_t l1 = (std::min<int64_t>)(layer_ + depth_, (int64_t) routers_.size());
            res_.assign(host_res + (size_t) (layer_ * n_expert_), host_res + (size_t) (l1 * n_expert_));
        }
        sub_gen_ = gen_.load(std::memory_order_relaxed);
        pending_ = true;
    }
    cv_.notify_one();
}

void RouterLookahead::enable_stats(int64_t n_layers) {
    if (n_layers <= 0 || n_expert_ <= 0) return;
    const int64_t w = (n_expert_ + 63) / 64;
    if (w <= 0 || (uint64_t) n_layers > (std::numeric_limits<size_t>::max)() / (uint64_t) (3 * w) ||
        (uint64_t) n_layers > (std::numeric_limits<size_t>::max)() / (uint64_t) kVoteN) return;
    std::unique_lock<std::mutex> lk(mu_);
    if (busy_) cv_.wait(lk, [&] { return !busy_; });
    words_ = w;
    stats_layers_ = n_layers;
    pmask_.reset(new std::atomic<uint64_t>[(size_t) (n_layers * 3 * words_)]);
    pstamp_.reset(new std::atomic<uint64_t>[(size_t) n_layers]);
    for (int64_t i = 0; i < n_layers * 3 * words_; ++i) pmask_[(size_t) i].store(0, std::memory_order_relaxed);
    for (int64_t i = 0; i < n_layers; ++i) pstamp_[(size_t) i].store(0, std::memory_order_relaxed);
    pvote_.reset(new std::atomic<int32_t>[(size_t) (n_layers * kVoteN)]);
    for (int64_t i = 0; i < n_layers * kVoteN; ++i) pvote_[(size_t) i].store(0, std::memory_order_relaxed);
    stats_on_ = true;
}

// the dispatch thread: score the prediction made for `layer` against the experts it routes outside the GPU cache
void RouterLookahead::stats_score(int64_t layer, const int32_t* ids, int64_t n, const int32_t* host_res, int pcie_num) {
    if (!stats_on_ || layer < 1 || layer >= (int64_t) routers_.size() || layer >= stats_layers_) return;
    ++st_layers_;
    if (pstamp_[(size_t) layer].load(std::memory_order_acquire) != gen_.load(std::memory_order_relaxed) + 1) {
        ++st_nopred_;
        return;
    }
    thread_local std::vector<uint64_t> act;
    thread_local std::vector<uint64_t> pcie_mask;
    thread_local std::vector<int32_t> order_miss;
    act.assign((size_t) words_, 0);
    order_miss.clear();
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert_) continue;
        if (host_res != nullptr && host_res[(size_t) (layer * n_expert_ + e)] >= 0) continue;
        auto& word = act[(size_t) (e >> 6)];
        const uint64_t mask = 1ull << (e & 63);
        if (!(word & mask)) order_miss.push_back(e);
        word |= mask;
    }
    st_actual_ += order_miss.size();
    {   // the vote-ranked top M (the experts most tokens predict) against the misses, and against the PCIe share
        static constexpr int vm[3] = {4, 8, 12};
        int32_t vt[kVoteN];
        int nv = 0;
        for (int i = 0; i < kVoteN; ++i) {
            const int32_t v = pvote_[(size_t) (layer * kVoteN + i)].load(std::memory_order_relaxed);
            if (v == 0) break;
            vt[nv++] = v - 1;
        }
        // the misses in routing order (first appearance), the PCIe share = the last (n_miss * pcie_num / 256) of them
        const int m = pcie_num > 0 ? (int) (((int64_t) order_miss.size() * (int64_t) pcie_num) >> 8) : 0;
        st_pch_ += (uint64_t) m;
        if (m > 0) {
            pcie_mask.assign((size_t) words_, 0);
            const size_t suffix_start = order_miss.size() - (size_t) (std::min<int>)(m, (int) order_miss.size());
            for (size_t i = suffix_start; i < order_miss.size(); ++i) {
                const int32_t pe = order_miss[i];
                pcie_mask[(size_t) (pe >> 6)] |= 1ull << (pe & 63);
            }
        }
        int seen = 0, hits = 0, covered = 0;
        for (int s = 0; s < 3; ++s) {
            const int top = (std::min)(vm[s], nv);
            for (; seen < top; ++seen) {
                const int32_t e = vt[seen];
                const size_t widx = (size_t) (e >> 6);
                const uint64_t bit = 1ull << (e & 63);
                if (!(act[widx] & bit)) continue;
                ++hits;
                // PCIe covers the suffix; an absent vote can never be covered.
                if (m > 0 && (pcie_mask[widx] & bit)) ++covered;
            }
            st_vpred_[s] += (uint64_t) top;
            st_vhit_[s] += (uint64_t) hits;
            st_pcov_[s] += (uint64_t) covered;
        }
    }
    for (int s = 0; s < 3; ++s) {
        uint64_t hit = 0, np = 0;
        for (int64_t w = 0; w < words_; ++w) {
            const uint64_t pm = pmask_[(size_t) ((layer * 3 + s) * words_ + w)].load(std::memory_order_relaxed);
            hit += (uint64_t) la_pc64(pm & act[(size_t) w]);
            np += (uint64_t) la_pc64(pm);
        }
        st_hit_[s] += hit;
        st_pred_[s] += np;
    }
    if (layer == (int64_t) routers_.size() - 1 && (++st_windows_ % 100) == 0) {
        const uint64_t scored = st_layers_ - st_nopred_;
        std::fprintf(stderr, "strata lookahead stats: %llu windows, %llu layers scored, %llu without a prediction (%.1f%%); "
                     "%.2f actual non-resident experts/layer;",
                     (unsigned long long) st_windows_, (unsigned long long) scored, (unsigned long long) st_nopred_,
                     st_layers_ ? 100.0 * (double) st_nopred_ / (double) st_layers_ : 0.0,
                     scored ? (double) st_actual_ / (double) scored : 0.0);
        std::fprintf(stderr, " predictor thread %.2f ms/window;",
                     (double) busy_us_.load(std::memory_order_relaxed) / 1000.0 / (double) st_windows_);
        static constexpr int add[3] = {0, 4, 10};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " k=%d: recall %.3f precision %.3f (%.2f predicted/layer);", k_ + add[s],
                         st_actual_ ? (double) st_hit_[s] / (double) st_actual_ : 0.0,
                         st_pred_[s] ? (double) st_hit_[s] / (double) st_pred_[s] : 0.0,
                         scored ? (double) st_pred_[s] / (double) scored : 0.0);
        static constexpr int vm[3] = {4, 8, 12};
        for (int s = 0; s < 3; ++s)
            std::fprintf(stderr, " votes top%d: %.2f/layer, covers %.3f of the misses (precision %.3f), %.3f of the PCIe share (%.2f/layer);",
                         vm[s], scored ? (double) st_vpred_[s] / (double) scored : 0.0,
                         st_actual_ ? (double) st_vhit_[s] / (double) st_actual_ : 0.0,
                         st_vpred_[s] ? (double) st_vhit_[s] / (double) st_vpred_[s] : 0.0,
                         st_pch_ ? (double) st_pcov_[s] / (double) st_pch_ : 0.0,
                         scored ? (double) st_pch_ / (double) scored : 0.0);
        std::fprintf(stderr, "\n");
    }
}

void RouterLookahead::run() {
    std::vector<float> logits((size_t) (8 * n_expert_));
    struct TopEntry { float val; int32_t idx; };
    std::vector<TopEntry> topk;
    topk.reserve((size_t) (std::min<int64_t>)(k_ + 10, n_expert_));
    std::vector<int64_t> want;
    // Validate a cached position against the current list, so clear() needs
    // no full expert-table reset. Vote order matches first occurrence too.
    std::vector<size_t> position((size_t) n_expert_);
    std::vector<float> wconf;   // 149-prefetch: per wanted expert, its best rank's confidence (warm_scored)
    want.reserve((size_t) (8 * k_));
    wconf.reserve((size_t) (8 * k_));
    std::vector<uint64_t> sm;
    std::vector<std::pair<int, int32_t>> votes;
    votes.reserve((size_t) (8 * k_));
    // Better entry has larger logit (or smaller index on tie).
    auto better = [](const TopEntry& a, const TopEntry& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.idx < b.idx);
    };
#if !(defined(__aarch64__) && !defined(STRATA_GPU_METAL))
    const bool avx2_ok = strata::kernels::cpu::cpu_avx2_ok();
    const bool avx1_ok = strata::kernels::cpu::cpu_avx1_ok();
#endif
    for (;;) {
        int64_t layer, nt;
        int depth_snap = 1;
        const int32_t* host_res;   // worker-owned snapshot starting at layer_
        ForesightSwap* fs;
        uint64_t sgen;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || pending_; });
            if (quit_) return;
            pending_ = false;
            busy_ = true;
            layer = layer_;
            nt = n_tok_;
            depth_snap = depth_;
            // Exchange ownership under the mailbox mutex. Both activation
            // vectors have room and live objects for the longest next submit.
            work_x_.swap(x_);
            if (has_res_) {
                work_res_.swap(res_);
                host_res = work_res_.data();
            } else {
                host_res = nullptr;
            }
            fs = fs_;
            sgen = sub_gen_;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t layer0 = layer;
        const int depth = src_ != nullptr && !src_->read_ahead_open() ? 1 : depth_snap;   // 149: the gate closed
        for (int dj = 0; dj < depth && layer0 + dj < (int64_t) routers_.size(); ++dj) {
            layer = layer0 + dj;
            want.clear();
            wconf.clear();
            const bool scored = src_->wants_scores();
            const int32_t* resident = (host_res && (size_t) (dj + 1) * (size_t) n_expert_ <= work_res_.size())
                                          ? host_res + (size_t) dj * (size_t) n_expert_
                                          : nullptr;
            // A fully resident snapshot has no possible warm or foresight
            // candidates. Still publish empty stats and notify the source.
            const bool all_resident = resident &&
                std::all_of(resident, resident + n_expert_, [](int32_t slot) { return slot >= 0; });
            if (!all_resident) {
                // The router dot is AVX2 (kq_avx2.cpp); a CPU without AVX2 (the experimental older-CPU builds) takes the AVX1
                // one (kq_avx1.cpp) or, without AVX, the same sums in plain C++.  From the Strata_Dirigo fork (rwkeyes): an
                // AVX-only Xeon E5-2687W died here (vpmovzxwd) on its first request.  An estimate only (which experts to
                // prefetch); the order of the additions differs between the three, the output does not depend on it.
#if defined(__aarch64__) && !defined(STRATA_GPU_METAL)   // Metal (Apple silicon) keeps the plain loop below: its bf16_rows_dot_multi is a stub
                strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                          work_x_.data(), (int) nt, logits.data());
#else
                if (avx2_ok) {
                    strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                              work_x_.data(), (int) nt, logits.data());
                } else if (avx1_ok) {
                    strata::kernels::cpu::bf16_rows_dot_multi_avx1(routers_[(size_t) layer].data(), (int) n_expert_,
                                                                   (int) n_embd_, work_x_.data(), (int) nt, logits.data());
                } else {
                    // a mul and an add, not std::fma: without an FMA instruction that is a libm call per element (74x
                    // slower on a Xeon E5-2665, measured by the fork)
                    const uint16_t* rw = routers_[(size_t) layer].data();
                    for (int64_t r = 0; r < n_expert_; ++r) {
                        const uint16_t* wr = rw + (size_t) r * (size_t) n_embd_;
                        for (int64_t t = 0; t < nt; ++t) {
                            const float* xr = work_x_.data() + (size_t) t * (size_t) n_embd_;
                            float acc = 0.0f;
                            for (int64_t c = 0; c < n_embd_; ++c) {
                                const uint32_t bits = (uint32_t) wr[c] << 16;
                                float wf;
                                std::memcpy(&wf, &bits, sizeof wf);
                                acc += wf * xr[c];
                            }
                            logits[(size_t) t * (size_t) n_expert_ + (size_t) r] = acc;
                        }
                    }
                }
#endif
            }
            const bool do_stats = stats_on_ && dj == 0 && layer >= 0 && layer < stats_layers_;
            const int kmax = do_stats ? (int) (std::min<int64_t>)(k_ + 10, n_expert_) : k_;
            const int ks[3] = {k_, (int) (std::min<int64_t>)(k_ + 4, n_expert_), kmax};
            const float depth_scale = 1.0f / (float) (1u << dj);
            const float inv_k_depth = depth_scale / (float) k_;
            if (do_stats) {
                sm.assign((size_t) (3 * words_), 0);
                votes.clear();   // (sum of 64 - rank, expert)
            }
            for (int64_t t = 0; t < (all_resident ? 0 : nt); ++t) {
                const float* lt = logits.data() + (size_t) (t * n_expert_);
                // Sequential single-pass top-kmax selection with a min-heap of size kmax:
                // avoids per-token order[] refill and indirect loads on non-qualifying experts.
                auto clean_logit = [](float v) noexcept -> float {
                    return std::isnan(v) ? -(std::numeric_limits<float>::infinity)() : v;
                };
                topk.resize((size_t) kmax);
                for (int e = 0; e < kmax; ++e) topk[(size_t) e] = {clean_logit(lt[e]), e};
                if (kmax < (int) n_expert_) {
                    std::make_heap(topk.begin(), topk.end(), better);
                    for (int64_t e = kmax; e < n_expert_; ++e) {
                        const float v = clean_logit(lt[(size_t) e]);
                        if (v > topk[0].val) {
                            topk[0] = {v, (int32_t) e};
                            // Sift down the new root in the min-heap (smallest logit at index 0).
                            size_t cur = 0;
                            const size_t sz = (size_t) kmax;
                            for (;;) {
                                const size_t lc = cur * 2 + 1;
                                if (lc >= sz) break;
                                size_t worst = lc;
                                const size_t rc = lc + 1;
                                if (rc < sz && better(topk[lc], topk[rc])) worst = rc;
                                if (!better(topk[cur], topk[worst])) break;
                                std::swap(topk[cur], topk[worst]);
                                cur = worst;
                            }
                        }
                    }
                }
                std::sort(topk.begin(), topk.end(), better);
                for (int j = 0; j < kmax; ++j) {
                    const int64_t e = topk[(size_t) j].idx;
                    if (resident && resident[e] >= 0) continue;   // on the GPU
                    if (j < k_) {
                        size_t& slot = position[(size_t) e];
                        const bool fresh = slot >= want.size() || want[slot] != e;
                        if (fresh) {
                            slot = want.size();
                            want.push_back(e);
                        }
                        if (scored) {
                            // Best rank confidence across tokens, halved per layer.
                            const float c = (float) (k_ - j) * inv_k_depth;
                            if (fresh) wconf.push_back(c);
                            else if (c > wconf[slot]) wconf[slot] = c;
                        }
                        if (do_stats) {
                            if (fresh) votes.emplace_back(64 - j, (int32_t) e);
                            else votes[slot].first += 64 - j;
                        }
                    }
                    if (do_stats)
                        for (int s = 0; s < 3; ++s)
                            if (j < ks[s]) sm[(size_t) (s * words_ + (e >> 6))] |= 1ull << (e & 63);
                }
            }
            if (do_stats) {
                std::sort(votes.begin(), votes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (int i = 0; i < kVoteN; ++i)
                    pvote_[(size_t) (layer * kVoteN + i)].store(i < (int) votes.size() ? votes[(size_t) i].second + 1 : 0,
                                                                std::memory_order_relaxed);
                for (int64_t i = 0; i < 3 * words_; ++i)
                    pmask_[(size_t) (layer * 3 * words_ + i)].store(sm[(size_t) i], std::memory_order_relaxed);
                pstamp_[(size_t) layer].store(sgen + 1, std::memory_order_release);
            }
            if (scored) src_->warm_scored(layer, want.data(), wconf.data(), (int64_t) want.size(), dj + 1);
            else src_->warm(layer, want.data(), (int64_t) want.size());
            if (fs != nullptr && dj == 0)   // the next layer only: a deeper guess is too often wrong to spend a copy on
                for (const int64_t e : want) fs->predict(src_, layer, (int32_t) e);
            if (!want.empty()) predicted_.fetch_add((int64_t) want.size(), std::memory_order_relaxed);
        }
        busy_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                           std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = false;
        }
        cv_.notify_all();
    }
}
