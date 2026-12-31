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

static bool la_exact_env(const char* name) noexcept {
    const char* v=std::getenv(name);return v && v[0]=='1' && v[1]=='\0';
}

// Exact token-row equivalence (not fuzzy similarity). Unique rows retain
// first-occurrence order; multiplicity preserves all routing vote counts.
static size_t la_unique_rows(const float* x,size_t nt,size_t width,
                             std::vector<size_t>& first,std::vector<size_t>& count,
                             std::vector<float>& compact){
    first.clear();count.clear();
    if(!nt)return 0;
    first.reserve(nt);count.reserve(nt);
    for(size_t i=0;i<nt;++i){
        const float* row=x+i*width;size_t j=0;
        for(;j<first.size();++j)
            if(std::memcmp(row,x+first[j]*width,width*sizeof(float))==0)break;
        if(j<first.size())++count[j];
        else {first.push_back(i);count.push_back(1);}
    }
    if(first.size()<nt){
        compact.resize(first.size()*width);
        for(size_t j=0;j<first.size();++j)
            std::memcpy(compact.data()+j*width,x+first[j]*width,width*sizeof(float));
    }
    return first.size();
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
    if ((fs == nullptr || fs != fs_) && busy_) cv_.wait(lk, [&] { return !busy_; });
    fs_ = fs;
}

bool RouterLookahead::start(std::vector<std::vector<uint16_t>> routers, int64_t n_embd, int64_t n_expert, int k,
                            ExpertSource* src, std::string& err, bool allow_cold_source) {
    if (thread_.joinable()) { err = "RouterLookahead: already started"; return false; }
    if (src == nullptr || (!allow_cold_source && !src->warms())) { err = "RouterLookahead: the expert source does not warm"; return false; }
    if (n_embd <= 0 || n_expert <= 0 ||
        n_embd > (std::numeric_limits<int>::max)() || n_expert > (std::numeric_limits<int>::max)() ||
        (uint64_t) n_embd > (uint64_t) SIZE_MAX / (uint64_t) n_expert) {
        err = "RouterLookahead: invalid or overflowing router dimensions";
        return false;
    }
    if(routers.size()>SIZE_MAX/(size_t)n_expert || routers.size()>(size_t)INT64_MAX){
        err="RouterLookahead: layer/residency extent overflow";return false;
    }
    const size_t router_elems = (size_t) ((uint64_t) n_embd * (uint64_t) n_expert);
    bool any=false;
    for(const auto& r:routers){
        if(r.empty())continue; // an absent (dense/unavailable) router is not a model incompatibility
        if(r.size()!=router_elems){err="RouterLookahead: a router of another shape";return false;}
        any=true;
    }
    if(!any){err="RouterLookahead: no usable router";return false;}
    if((uint64_t)n_embd>SIZE_MAX/(8*sizeof(float)) ||
       (uint64_t)n_expert>SIZE_MAX/(8*sizeof(float))){
        err="RouterLookahead: scratch geometry overflow";return false;
    }
    routers_ = std::move(routers);
    n_embd_ = n_embd;
    n_expert_ = n_expert;
    k_ = k < 1 ? 1 : k > (int) n_expert ? (int) n_expert : k;
    src_ = src;
    all_rows_=la_exact_env("STRATA_LOOKAHEAD_ALL_ROWS");
    dedup_rows_=la_exact_env("STRATA_LOOKAHEAD_DUP_ROWS");
    try {
    x_.resize((size_t)(8*n_embd));work_x_.resize((size_t)(8*n_embd));
    res_.reserve((size_t)(4*n_expert));work_res_.reserve((size_t)(4*n_expert));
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
        // A failed worker must release the borrowed predictor context
        // and wake detach/stats waiters rather than leave busy_ stuck.
        {std::lock_guard<std::mutex> lk(mu_);busy_=false;pending_=false;quit_=true;}
        cv_.notify_all();
    });
    }catch(const std::exception& e){err=std::string("RouterLookahead: ")+e.what();return false;}
    return true;
}

void RouterLookahead::submit(int64_t layer,const float* x,int64_t n_tok,const int32_t* host_res){
    if(layer < -1 || layer >= (int64_t)routers_.size()-1 || n_tok<=0 || !x)return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if(quit_)return;
        const int64_t first=layer+1;
        const int64_t count=std::min<int64_t>(depth_,(int64_t)routers_.size()-first);
        bool any=false,all_resident=host_res!=nullptr;
        for(int64_t j=0;j<count;++j){
            if(routers_[(size_t)(first+j)].empty())continue;
            any=true;
            if(all_resident){
                const auto* row=host_res+(size_t)(first+j)*(size_t)n_expert_;
                all_resident=std::all_of(row,row+n_expert_,[](int32_t p){return p>=0;});
            }
        }
        if(!any)return; // no router projection or mailbox copy needed
        const int64_t nt=all_rows_?n_tok:(std::min<int64_t>)(n_tok,8);
        if(nt>INT32_MAX || (uint64_t)nt>SIZE_MAX/sizeof(float)/(uint64_t)n_embd_)return;
        const size_t xelems=all_resident?0:(size_t)nt*(size_t)n_embd_;
        if((uint64_t)count>SIZE_MAX/(uint64_t)n_expert_)return;
        const size_t relems=host_res && !all_resident?(size_t)count*(size_t)n_expert_:0;
        // Reserve before replacing an existing pending request. A failed
        // speculative allocation cannot pair a new activation with old residency.
        try {
            if(xelems>x_.size())x_.resize(xelems);
            if(relems>res_.capacity())res_.reserve(relems);
        }catch(const std::bad_alloc&){return;}
         catch(const std::length_error&){return;}
        if(pending_)skipped_.fetch_add(1,std::memory_order_relaxed);
        n_tok_=all_resident?0:nt;
        if(xelems)std::memcpy(x_.data(),x,xelems*sizeof(float));
        layer_=first;pending_depth_=(int)count;all_resident_job_=all_resident;
        has_res_=relems!=0;
        if(has_res_){
            const auto* begin=host_res+(size_t)first*(size_t)n_expert_;
            res_.assign(begin,begin+relems);
        }
        sub_gen_=gen_.load(std::memory_order_relaxed);
        pending_=true;
    }
    cv_.notify_one();
}

void RouterLookahead::enable_stats(int64_t n_layers) {
    if (n_layers <= 0 || n_expert_ <= 0) return;
    const int64_t w = (n_expert_ + 63) / 64;
    if (w <= 0 || (uint64_t)n_layers>SIZE_MAX/sizeof(std::atomic<uint64_t>)/(uint64_t)(3*w) ||
        (uint64_t)n_layers>SIZE_MAX/sizeof(std::atomic<int32_t>)/(uint64_t)kVoteN ||
        n_layers>INT64_MAX/(3*w) || n_layers>INT64_MAX/kVoteN) return;
    std::unique_lock<std::mutex> lk(mu_);
    if (busy_) cv_.wait(lk, [&] { return !busy_; });
    try{
        auto masks=std::make_unique<std::atomic<uint64_t>[]>((size_t)(n_layers*3*w));
        auto stamps=std::make_unique<std::atomic<uint64_t>[]>((size_t)n_layers);
        auto votes=std::make_unique<std::atomic<int32_t>[]>((size_t)(n_layers*kVoteN));
        for(int64_t i=0;i<n_layers*3*w;++i)masks[(size_t)i].store(0,std::memory_order_relaxed);
        for(int64_t i=0;i<n_layers;++i)stamps[(size_t)i].store(0,std::memory_order_relaxed);
        for(int64_t i=0;i<n_layers*kVoteN;++i)votes[(size_t)i].store(0,std::memory_order_relaxed);
        pmask_=std::move(masks);pstamp_=std::move(stamps);pvote_=std::move(votes);
        words_=w;stats_layers_=n_layers;
        stats_on_.store(true,std::memory_order_release);
    }catch(const std::bad_alloc&){}catch(const std::length_error&){}

}

// the dispatch thread: score the prediction made for `layer` against the experts it routes outside the GPU cache
void RouterLookahead::stats_score(int64_t layer, const int32_t* ids, int64_t n, const int32_t* host_res, int pcie_num) {
    if(!stats_on() || !ids || n<=0 || layer<1 || layer>=(int64_t)routers_.size() || routers_[(size_t)layer].empty())return;
    thread_local std::vector<uint64_t> snapshot;
    int32_t vote_snapshot[kVoteN];
    int64_t words=0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if(layer>=stats_layers_)return;
        ++st_layers_;
        if(pstamp_[(size_t)layer].load(std::memory_order_acquire)!=gen_.load(std::memory_order_relaxed)+1){
            ++st_nopred_;return;
        }
        words=words_;
        try {snapshot.resize((size_t)(3*words));}
        catch(const std::bad_alloc&){++st_nopred_;return;}
        catch(const std::length_error&){++st_nopred_;return;}
        for(int64_t i=0;i<3*words;++i)
            snapshot[(size_t)i]=pmask_[(size_t)(layer*3*words+i)].load(std::memory_order_relaxed);
        for(int i=0;i<kVoteN;++i)vote_snapshot[i]=pvote_[(size_t)(layer*kVoteN+i)].load(std::memory_order_relaxed);
    }
    thread_local std::vector<uint64_t> act;
    thread_local std::vector<uint64_t> pcie_mask;
    thread_local std::vector<int32_t> order_miss;
    act.assign((size_t) words, 0);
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
            const int32_t v = vote_snapshot[i];
            if (v == 0) break;
            vt[nv++] = v - 1;
        }
        // the misses in routing order (first appearance), the PCIe share = the last (n_miss * pcie_num / 256) of them
        const int m = pcie_num > 0 ? (int)(((int64_t)order_miss.size()*std::min(256,pcie_num))>>8) : 0;
        st_pch_ += (uint64_t) m;
        if (m > 0) {
            pcie_mask.assign((size_t) words, 0);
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
        for (int64_t w = 0; w < words; ++w) {
            const uint64_t pm = snapshot[(size_t)(s*words+w)];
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
            std::fprintf(stderr, " k=%lld: recall %.3f precision %.3f (%.2f predicted/layer);", (long long)k_ + add[s],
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
    std::vector<float> logits((size_t)(8*n_expert_));
    std::vector<size_t> unique_first,unique_count;
    std::vector<float> unique_x;
    struct TopEntry { float val; int32_t idx; };
    std::vector<TopEntry> topk;
    topk.reserve((size_t)(std::min<int64_t>)((int64_t)k_+10,n_expert_));
    std::vector<int64_t> want;
    // Validate a cached position against the current list, so clear() needs
    // no full expert-table reset. Vote order matches first occurrence too.
    std::vector<size_t> position((size_t) n_expert_);
    std::vector<float> wconf;   // 149-prefetch: per wanted expert, its best rank's confidence (warm_scored)
    want.reserve(size_t(8)*size_t(k_));
    wconf.reserve(size_t(8)*size_t(k_));
    std::vector<uint64_t> sm;
    std::vector<std::pair<int64_t, int32_t>> votes;
    votes.reserve(size_t(8)*size_t(k_));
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
        bool all_resident_job=false;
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
            depth_snap=pending_depth_;all_resident_job=all_resident_job_;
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
        int64_t project_nt=nt;
        const float* projection_x=work_x_.data();
        bool duplicate=false;
        if(dedup_rows_ && nt>1){
            try {
                project_nt=(int64_t)la_unique_rows(work_x_.data(),(size_t)nt,(size_t)n_embd_,unique_first,unique_count,unique_x);
                duplicate=project_nt<nt;
                if(duplicate)projection_x=unique_x.data();
            }catch(const std::bad_alloc&){project_nt=nt;duplicate=false;}
             catch(const std::length_error&){project_nt=nt;duplicate=false;}
        }
        if((uint64_t)project_nt>SIZE_MAX/sizeof(float)/(uint64_t)n_expert_)throw std::length_error("router logits overflow");
        if((size_t)project_nt*(size_t)n_expert_>logits.size())logits.resize((size_t)project_nt*(size_t)n_expert_);
        const int depth = src_ != nullptr && !src_->read_ahead_open() ? 1 : depth_snap;   // 149: the gate closed
        for (int dj = 0; dj < depth && layer0 + dj < (int64_t) routers_.size(); ++dj) {
            layer = layer0 + dj;
            if(routers_[(size_t)layer].empty())continue;
            want.clear();
            wconf.clear();
            const bool scored = src_->wants_scores();
            const int32_t* resident = (host_res && (size_t) (dj + 1) * (size_t) n_expert_ <= work_res_.size())
                                          ? host_res + (size_t) dj * (size_t) n_expert_
                                          : nullptr;
            // A fully resident snapshot has no possible warm or foresight
            // candidates. Still publish empty stats and notify the source.
            const bool all_resident=all_resident_job || (resident &&
                std::all_of(resident,resident+n_expert_,[](int32_t slot){return slot>=0;}));
            if (!all_resident) {
                // The router dot is AVX2 (kq_avx2.cpp); a CPU without AVX2 (the experimental older-CPU builds) takes the AVX1
                // one (kq_avx1.cpp) or, without AVX, the same sums in plain C++.  From the Strata_Dirigo fork (rwkeyes): an
                // AVX-only Xeon E5-2687W died here (vpmovzxwd) on its first request.  An estimate only (which experts to
                // prefetch); the order of the additions differs between the three, the output does not depend on it.
#if defined(__aarch64__) && !defined(STRATA_GPU_METAL)   // Metal (Apple silicon) keeps the plain loop below: its bf16_rows_dot_multi is a stub
                strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                          projection_x, (int) project_nt, logits.data());
#else
                if (avx2_ok) {
                    strata::kernels::cpu::bf16_rows_dot_multi(routers_[(size_t) layer].data(), (int) n_expert_, (int) n_embd_,
                                                              projection_x, (int) project_nt, logits.data());
                } else if (avx1_ok) {
                    strata::kernels::cpu::bf16_rows_dot_multi_avx1(routers_[(size_t) layer].data(), (int) n_expert_,
                                                                   (int) n_embd_, projection_x, (int) project_nt, logits.data());
                } else {
                    // a mul and an add, not std::fma: without an FMA instruction that is a libm call per element (74x
                    // slower on a Xeon E5-2665, measured by the fork)
                    const uint16_t* rw = routers_[(size_t) layer].data();
                    for (int64_t r = 0; r < n_expert_; ++r) {
                        const uint16_t* wr = rw + (size_t) r * (size_t) n_embd_;
                        for (int64_t t = 0; t < project_nt; ++t) {
                            const float* xr = projection_x + (size_t) t * (size_t) n_embd_;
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
            const int kmax = do_stats ? (int) (std::min<int64_t>)((int64_t)k_ + 10, n_expert_) : k_;
            const int ks[3] = {k_, (int) (std::min<int64_t>)((int64_t)k_ + 4, n_expert_), kmax};
            const float depth_scale=std::ldexp(1.0f,-dj);
            const float inv_k_depth = depth_scale / (float) k_;
            if (do_stats) {
                sm.assign((size_t) (3 * words_), 0);
                votes.clear();   // (sum of 64 - rank, expert)
            }
            for (int64_t t = 0; t < (all_resident ? 0 : project_nt); ++t) {
                const int64_t multiplicity=duplicate?(int64_t)unique_count[(size_t)t]:1;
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
                            if (fresh) votes.emplace_back((64ll-j)*multiplicity,(int32_t)e);
                            else votes[slot].first += (64ll-j)*multiplicity;
                        }
                    }
                    if (do_stats)
                        for (int s = 0; s < 3; ++s)
                            if (j < ks[s]) sm[(size_t) (s * words_ + (e >> 6))] |= 1ull << (e & 63);
                }
            }
            if (do_stats) {
                std::sort(votes.begin(), votes.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                std::lock_guard<std::mutex> stats_lk(mu_);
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
