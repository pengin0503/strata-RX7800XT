// Included by q36_engine.cu inside anonymous namespace.
// RX 7800 XT (gfx1101, 16 GiB VRAM, 60 CUs, Wave32, ROCm 10.2 / HIP) serve loop.
// ------------------------------------------------------------------------------------------------ serve
// Full-vocab NaN/Inf guard: bitmask exponent check (0x7F800000) catches every NaN and +/-Inf.
static inline bool finite_logits(const float* lg, size_t n) {
    if (!lg || n == 0) return false;
    uint32_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, lg + i, sizeof(u));
        bad |= ((u & 0x7F800000u) == 0x7F800000u) ? 1u : 0u;
    }
    return bad == 0;
}
/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
    int32_t draft = 0;            // --batch-mtp: the MTP block's proposal for the token after `x`
    bool draft_ready = false;
    long long offered = 0, accepted = 0;
};

/// The engine protocol (serve/server.py).  One request at a time on the control lines: GEN / GENI (alone: speculative
/// steps with the MTP block), or with --batch N BGEN / BGENI <slot> (the request's prompt is read into that slot's
/// session - the decode windows of the other slots go on between its chunks - then its tokens come as BT lines, one
/// window for every slot decoding, until BDONE).  BSTOP <slot> ends a slot at its next window; STOP the request on the
/// control lines.
struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    std::atomic<bool> has_lines{false};
    bool eof = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;
    // Reusable per-request scratch buffers (zero per-request heap churn across requests)
    std::vector<int32_t> req_ids, req_hist, req_fix, req_drafts;
    std::vector<uint64_t> req_img_keys;
    std::string req_emb;
    ImgReq req_ir;
    // decode windows of the other slots between two chunks of a prompt read: STRATA_Q36_READ_WINDOWS (default 1; a chunk
    // takes ~0.15 s at 512 tokens, a window ~0.012 s: more windows give the decoding slots more of the time a read takes)
    int read_windows = 1;

    static int cached_read_windows() {
        static std::atomic<int> cache{-1};
        int val = cache.load(std::memory_order_relaxed);
        if (val < 0) {
            val = 1;
            if (const char* v = std::getenv("STRATA_Q36_READ_WINDOWS")) {
                char* e = nullptr;
                const long parsed = std::strtol(v, &e, 10);
                if (e != v) val = (int) std::max<long>(0, std::min<long>(64, parsed));
            }
            cache.store(val, std::memory_order_relaxed);
        }
        return val;
    }

    static bool cached_mtp_sampled() {
        static std::atomic<int8_t> cache{-1};
        int8_t v = cache.load(std::memory_order_relaxed);
        if (v < 0) {
            v = q36_env_mtp_sampled() ? 1 : 0;
            cache.store(v, std::memory_order_relaxed);
        }
        return v != 0;
    }

    static bool cached_penalty_prompt() {
        static std::atomic<int8_t> cache{-1};
        int8_t v = cache.load(std::memory_order_relaxed);
        if (v < 0) {
            v = strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT")) ? 1 : 0;
            cache.store(v, std::memory_order_relaxed);
        }
        return v != 0;
    }

    explicit Serve(Engine& e) : E(e), slots((size_t) e.n_sess), read_windows(cached_read_windows()) {
        if (E.m) lg.reserve((size_t) E.m->g.n_vocab);
        req_fix.reserve((size_t) Engine::kVerify);
        req_drafts.reserve((size_t) Engine::kVerify);
    }

    void abort_slot_nonfinite(int b) {
        Slot& sl = slots[(size_t) b];
        Engine::Sess& ss = E.sess[(size_t) b];
        std::printf("BDONE %d %lld nonfinite %.1f\n", b, (long long) sl.produced, ms_since(sl.t0));
        sl.active = false;
        ss.active = false;
        ss.live.clear();
        ss.imgs.clear();
        --n_active;
    }

    void reset_session_state(Engine::Sess& ss) {
        ss.live.clear();
        ss.imgs.clear();
        E.reset();
    }

    /// BSTOP / BYIELD lines among the queued ones: applied now (a window is a moment away at most).
    void poll_control() {
        if (!has_lines.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const char* p = it->c_str() + 6;
                char* end = nullptr;
                const long b = std::strtol(p, &end, 10);
                if (end != p && b >= 0 && b < (long) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // (a read here does not give way: the server then goes on)
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
        has_lines.store(!lines.empty(), std::memory_order_release);
    }

    /// One decode window with MTP proposals (--batch-mtp): every active slot's next token, and for up to kVerify - S of the
    /// slots (the greedy ones, in turn) also the proposal its MTP block made: the window verifies both at once.  A slot whose
    /// proposal the main model confirms moves two tokens in the window.  The proposals for the next window come right after
    /// it, from the hidden states the window just produced (the first one of a slot from the state its prompt left).
    int mtp_turn = 0;
    void window_mtp() {
        const int N = (int) E.m->g.n_embd;
        const int V = (int) E.m->g.n_vocab;
        // Zero per-step heap allocations: E.n_sess <= Engine::kVerify (8)
        int act[Engine::kVerify];
        int S = 0;
        const int n_slots = std::min(E.n_sess, (int) slots.size());
        for (int b = 0; b < n_slots && S < Engine::kVerify; ++b)
            if (slots[(size_t) b].active) act[S++] = b;
        if (S == 0) return;
        // who verifies a proposal this window: the greedy slots in turn, as many as fit beside one row per slot
        // (STRATA_Q36_MTP_SAMPLED=1: sampled slots can also verify proposals)
        const int room = Engine::kVerify - S;
        char cand[Engine::kVerify] = {};
        int nc = 0;
        const bool mtp_sampled = cached_mtp_sampled();
        for (int k = 0; k < S && nc < room; ++k) {
            const int i = (mtp_turn + k) % S;
            if (!slots[(size_t) act[i]].smp.needs_logits() || mtp_sampled) { cand[i] = 1; ++nc; }
        }
        ++mtp_turn;
        // a candidate without a proposal gets its first one from the state its last row left
        Engine::MtpRow first[Engine::kVerify];
        int first_of[Engine::kVerify];
        int n_first = 0;
        for (int i = 0; i < S; ++i) {
            Slot& sl = slots[(size_t) act[i]];
            if (cand[i] && !sl.draft_ready) {
                Engine::Sess& ss = E.sess[(size_t) act[i]];
                first[n_first] = {act[i], sl.x, ss.pos, ss.hlast};
                first_of[n_first] = i;
                ++n_first;
            }
        }
        if (n_first > 0) {
            E.mtp_rows(first, n_first);
            for (int k = 0; k < n_first; ++k) {
                Slot& sl = slots[(size_t) act[first_of[k]]];
                sl.draft = E.mtp_pick[k];
                sl.draft_ready = true;
            }
        }
        Engine::Group gr[Engine::kVerify];
        int row0[Engine::kVerify];
        int T = 0;
        for (int i = 0; i < S; ++i) {
            const Slot& sl = slots[(size_t) act[i]];
            gr[i] = {act[i], cand[i] ? 2 : 1, {sl.x, sl.draft}};
            row0[i] = T;
            T += gr[i].n;
        }
        E.run_rows(gr, S, true);
        // the picks: emit, decide how many rows each slot keeps
        int keep[Engine::kVerify];
        int32_t last[Engine::kVerify] = {};
        char alive[Engine::kVerify] = {};
        for (int i = 0; i < S; ++i) {
            const int b = act[i];
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int n = gr[i].n, r0 = row0[i];
            int y0 = E.rows_pick[r0];
            bool nonfinite = false;
            if (sl.smp.needs_logits()) {
                E.host_logits_row(r0, lg);
                if (!finite_logits(lg.data(), lg.size())) nonfinite = true;
                else y0 = sample(lg, sl.smp, sl.hist, sl.rng);
            } else if (y0 < 0 || y0 >= V) {
                nonfinite = true;
            }
            if (nonfinite) {
                keep[i] = 1;
                abort_slot_nonfinite(b);
                alive[i] = 0;
                continue;
            }
            bool two = n == 2 && y0 == sl.draft && !is_eos(y0) && !sl.stop && sl.produced + 2 <= sl.max_new &&
                       ss.pos + 3 <= E.ctx;   // (ss.pos: the position of the slot's next token: the window did not move it)
            if (n == 2) { ++sl.offered; if (two) ++sl.accepted; }
            const int rows_kept = two ? 2 : 1;
            keep[i] = rows_kept;
            const int32_t fed[2] = {sl.x, sl.draft};
            bool done = false;
            int y = y0;
            for (int j = 0; j < rows_kept; ++j) {
                if (j == 1) y = E.rows_pick[r0 + 1];
                if (y < 0 || y >= V) {
                    abort_slot_nonfinite(b);
                    done = true;
                    break;
                }
                ss.live.push_back(fed[j]);
                std::printf("BT %d %d\n", b, y);
                ++sl.produced;
                sl.hist.push_back(y);
                const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                                  : ss.pos + j + 2 > E.ctx ? "length" : nullptr;
                if (fin) {
                    std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                    if (sl.offered > 0)
                        std::fprintf(stderr, "strata batch: slot %d: %lld of %lld MTP proposals accepted\n", b, sl.accepted,
                                     sl.offered);
                    sl.active = false;
                    ss.active = false;
                    --n_active;
                    done = true;
                    break;
                }
            }
            last[i] = y;
            alive[i] = !done;
            if (!done) sl.x = y;
        }
        E.commit_rows(gr, keep, S);
        // the hidden state after each slot's last kept row (the seed of a later first proposal), and the next proposals
        Engine::MtpRow nx[Engine::kVerify * 2];
        int nx_of[Engine::kVerify], nx_last[Engine::kVerify];
        int n_nx = 0, n_nx_slots = 0;
        for (int i = 0; i < S; ++i) {
            const int b = act[i];
            Engine::Sess& ss = E.sess[(size_t) b];
            const int r0 = row0[i];
            CK(cudaMemcpyAsync(ss.hlast, E.hmain + (size_t) (r0 + keep[i] - 1) * N, (size_t) N * 4,
                               cudaMemcpyDeviceToDevice, E.st));
            Slot& sl = slots[(size_t) b];
            sl.draft_ready = false;
            if (!alive[i] || !cand[i]) continue;
            const int64_t p_new = ss.pos;   // commit_rows moved it: the cell of the token the next window feeds
            if (keep[i] == 2) {
                nx[n_nx++] = {b, sl.draft, p_new - 1, E.hmain + (size_t) r0 * N};
                nx[n_nx++] = {b, last[i], p_new, E.hmain + (size_t) (r0 + 1) * N};
                nx_last[n_nx_slots] = n_nx - 1;
            } else {
                nx[n_nx++] = {b, last[i], p_new, E.hmain + (size_t) r0 * N};
                nx_last[n_nx_slots] = n_nx - 1;
            }
            nx_of[n_nx_slots++] = i;
        }
        std::fflush(stdout);
        if (n_nx > 0) {
            // (more rows than the window holds: the proposals come in two calls)
            for (int at = 0, k = 0; at < n_nx;) {
                int take = std::min(n_nx - at, Engine::kVerify);
                while (take > 0 && at + take < n_nx && nx[at + take].slot == nx[at + take - 1].slot) --take;   // a slot's rows together
                E.mtp_rows(nx + at, take);
                for (; k < n_nx_slots && nx_last[k] < at + take; ++k) {
                    Slot& sl = slots[(size_t) act[nx_of[k]]];
                    sl.draft = E.mtp_pick[(size_t) (nx_last[k] - at)];
                    sl.draft_ready = true;
                }
                at += take;
            }
        }
    }

    /// One decode window over every active slot: one token each.
    void window() {
        poll_control();
        if (E.bmtp && E.mtp_d > 0) {   // proposals need a row to spare and an eligible slot
            const bool mtp_sampled = cached_mtp_sampled();
            int act = 0, elig = 0;
            for (const Slot& sl : slots)
                if (sl.active) { ++act; elig += (!sl.smp.needs_logits() || mtp_sampled); }
            if (elig > 0 && Engine::kVerify - act > 0) { window_mtp(); return; }
        }
        window_plain();
    }

    /// One token of every active slot, no proposals.
    void window_plain() {
        Engine::Row rows[Engine::kVerify];
        int n_rows = 0;
        const int n_slots = std::min(E.n_sess, (int) slots.size());
        for (int b = 0; b < n_slots && n_rows < Engine::kVerify; ++b)
            if (slots[(size_t) b].active) rows[n_rows++] = {b, slots[(size_t) b].x};
        if (n_rows == 0) return;
        E.step_rows(rows, n_rows);
        const size_t Nb = (size_t) E.m->g.n_embd * 4;
        const int V = (int) E.m->g.n_vocab;
        for (int r = 0; r < n_rows; ++r) {
            const int b = rows[r].slot;
            Slot& sl = slots[(size_t) b];
            Engine::Sess& ss = E.sess[(size_t) b];
            if (E.bmtp)   // (the hidden state a later first proposal starts from)
                CK(cudaMemcpyAsync(ss.hlast, E.hmain + (size_t) r * (size_t) E.m->g.n_embd, Nb, cudaMemcpyDeviceToDevice, E.st));
            sl.draft_ready = false;
            ss.live.push_back(sl.x);
            int y = -1;
            bool nonfinite = false;
            if (sl.smp.needs_logits()) {
                E.host_logits_row(r, lg);
                if (!finite_logits(lg.data(), lg.size())) nonfinite = true;
                else y = sample(lg, sl.smp, sl.hist, sl.rng);
            } else {
                y = E.rows_pick[r];
                if (y < 0 || y >= V) nonfinite = true;
            }
            if (nonfinite) {
                abort_slot_nonfinite(b);
                continue;
            }
            std::printf("BT %d %d\n", b, y);
            ++sl.produced;
            sl.hist.push_back(y);
            const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                              : ss.pos + 1 > E.ctx ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
    }

    /// The longest common prefix of session ss's held tokens and `ids`, with the picture rule: a prefix that ends inside
    /// a picture is pulled back to that picture's start, and the pictures wholly inside the prefix must be the arriving
    /// ones (else 0).  It works whether the held run is shorter or longer than the prompt.
    size_t match_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        size_t L = 0;
        const size_t n = std::min(ss.live.size(), ids.size());
        while (L < n && ss.live[L] == ids[L]) ++L;
        for (const ImgKey& k : imgs) {                        // (a prefix ending inside a picture cannot be resumed there)
            if (k.cell >= (int64_t) L) continue;
            if (k.cell + k.n > (int64_t) L) L = k.cell > 0 ? (size_t) k.cell : 0;
        }
        if (L == 0) return 0;
        size_t ia = 0, ih = 0;
        for (;;) {
            while (ia < imgs.size() && imgs[ia].cell + imgs[ia].n > (int64_t) L) ++ia;
            while (ih < ss.imgs.size() && ss.imgs[ih].cell + ss.imgs[ih].n > (int64_t) L) ++ih;
            if (ia == imgs.size() && ih == ss.imgs.size()) return L;
            if (ia == imgs.size() || ih == ss.imgs.size() || !(imgs[ia] == ss.imgs[ih])) return 0;
            ++ia;
            ++ih;
        }
    }

    /// The length a request can resume session ss at.  With GDN checkpoints on: the whole held run when it starts the
    /// prompt (its state is exactly there, as before), else the newest checkpoint at or below the longest common prefix;
    /// 0 when no checkpoint that low (the caller then resets).  With STRATA_Q36_CKPT_N=0, the old rule: the whole held run
    /// and only when it is a strict prefix of the prompt.
    size_t resume_len(const Engine::Sess& ss, const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        size_t L = match_len(ss, ids, imgs);
        if (L == 0 || ids.empty()) return 0;
        if (E.ckpt_n <= 0 || E.ckpt_bytes == 0)
            return (L == ss.live.size() && L < ids.size()) ? L : 0;
        const size_t last = ids.size() - 1;   // the last prompt token is always read (its logits pick the first)
        if (L > last) L = last;
        if (L == ss.live.size()) return L;    // the held run is exactly this prefix: its own state resumes it
        const int64_t p = E.ckpt_at_or_below(ss, L);
        return p > 0 ? (size_t) p : 0;
    }

    /// The session a request alone takes: the one that can resume furthest, else an empty one, else the least recently
    /// used (never a decoding slot).
    int pick_session(const std::vector<int32_t>& ids, const std::vector<ImgKey>& imgs) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = resume_len(ss, ids, imgs);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void request(const std::string& line) {
        const bool adm = line[0] == 'B';
        const bool geni = line.rfind(adm ? "BGENI " : "GENI ", 0) == 0;
        if ((adm && !geni && line.rfind("BGEN ", 0) != 0) || (!adm && !geni && line.rfind("GEN ", 0) != 0)) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? (geni ? 6 : 5) : (geni ? 5 : 4));
        int slot = -1;
        if (adm) {
            const char* slot_start = p;
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == slot_start || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return;
            }
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        std::vector<uint64_t>& img_keys = req_img_keys;
        img_keys.clear();
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const size_t tk_len = (size_t) (p - st0);
            const char* eqp = tk_len > 0 ? (const char*) std::memchr(st0, '=', tk_len) : nullptr;
            if (!eqp) { p = const_cast<char*>(st0); break; }
            const size_t klen = (size_t) (eqp - st0);
            const char* v = eqp + 1;
            auto key_eq = [&](const char* lit) {
                const size_t n = std::strlen(lit);
                return klen == n && std::memcmp(st0, lit, n) == 0;
            };
            if (key_eq("temperature")) smp.temperature = std::strtof(v, nullptr);
            else if (key_eq("top_p")) smp.top_p = std::strtof(v, nullptr);
            else if (key_eq("top_k")) smp.top_k = (int) std::strtol(v, nullptr, 10);
            else if (key_eq("min_p")) smp.min_p = std::strtof(v, nullptr);
            else if (key_eq("penalty_last_n")) smp.last_n = (int) std::strtol(v, nullptr, 10);
            else if (key_eq("penalty_repeat")) smp.repeat = std::strtof(v, nullptr);
            else if (key_eq("penalty_freq")) smp.freq = std::strtof(v, nullptr);
            else if (key_eq("penalty_present")) smp.present = std::strtof(v, nullptr);
            else if (key_eq("seed")) smp.seed = std::strtoull(v, nullptr, 10);
            else if (key_eq("img_keys")) {
                const char* q = v;
                img_keys.clear();
                while (q < p) {
                    char* qe = nullptr;
                    const unsigned long long x = std::strtoull(q, &qe, 16);
                    if (qe == q || qe > p) { img_keys.clear(); break; }
                    img_keys.push_back((uint64_t) x);
                    q = (qe < p && *qe == ',') ? qe + 1 : qe;
                    if (qe < p && *qe != ',') { img_keys.clear(); break; }
                }
            }
        }
        std::string& emb = req_emb;
        emb.clear();
        if (geni) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            emb.assign(p, (size_t) (e - p));
            p = const_cast<char*>(e);
        }
        std::vector<int32_t>& ids = req_ids;
        parse_ids_into(p, ids);
        if (!std::isfinite(smp.temperature) || !std::isfinite(smp.top_p) || !std::isfinite(smp.min_p) ||
            !std::isfinite(smp.repeat) || !std::isfinite(smp.freq) || !std::isfinite(smp.present)) {
            std::printf("ERR bad request: non-finite sampling parameter\n");
            std::fflush(stdout);
            return;
        }
        if (max_new < 1 || ids.empty() || (geni && emb.empty())) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        if (geni && !E.vision) {
            std::printf("ERR this engine was started without --vision\n");
            std::fflush(stdout);
            return;
        }
        if (E.ctx <= 0 || ids.size() > (size_t) E.ctx || max_new > (long long) E.ctx - (long long) ids.size()) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->g.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        ImgReq& ir = req_ir;
        ir.rows.clear(); ir.imgs.clear(); ir.cell_row.clear(); ir.mrope.clear(); ir.delta = 0;
        if (geni) {
            const std::string ve = build_images(emb, ids, E.m->g.n_embd, img_keys, ir);
            if (!ve.empty()) { std::printf("ERR %s\n", ve.c_str()); std::fflush(stdout); return; }
        }
        stop.store(false);
        // ---- the session: the held state continues when the request extends it (or resumes from a GDN checkpoint)
        const int s = adm ? slot : pick_session(ids, ir.imgs);
        if (s < 0 || s >= (int) E.sess.size()) {
            std::printf("ERR no free session\n");
            std::fflush(stdout);
            return;
        }
        Engine::Sess& ss = E.sess[(size_t) s];
        size_t reuse = resume_len(ss, ids, ir.imgs);
        if (adm) {   // another session holding more of this prompt (the conversation was read alone): copy its state
            int src = -1;
            size_t best = reuse;
            for (int i = 0; i < E.n_sess; ++i) {
                if (i == s || E.sess[(size_t) i].active) continue;
                const size_t l = resume_len(E.sess[(size_t) i], ids, ir.imgs);
                if (l > best) { best = l; src = i; }
            }
            if (src >= 0) {
                E.copy_session(src, s);
                reuse = best;
            }
        }
        E.select(s);
        if (reuse == 0) {
            E.reset();   // (no prefix, or none the session holds a GDN checkpoint at or below: read the prompt afresh)
            ss.live.clear();
            ss.imgs.clear();
        } else if (reuse < ss.live.size()) {
            // a GDN checkpoint at or below the divergence: its recurrent state back into conv / S / hlast, and the tokens
            // after it dropped (the attention K / V of the prefix stays in its cells: nothing to copy there)
            int32_t rd = 0;
            if (!E.ckpt_resume(ss, (int64_t) reuse, rd)) {
                std::printf("ERR the session's checkpoint at %zu is gone\n", reuse);
                std::fflush(stdout);
                return;
            }
            (void) rd;   // (ckpt_resume sets the engine's rotary offset itself)
            ss.live.resize(reuse);
            ss.imgs.erase(std::remove_if(ss.imgs.begin(), ss.imgs.end(),
                                         [&](const ImgKey& k) { return k.cell + k.n > (int64_t) reuse; }),
                          ss.imgs.end());
        }
        if (geni) E.set_images(ir.rows, ir.cell_row, ir.mrope, (int64_t) ids.size(), ir.delta);
        else E.clear_images();
        const auto t0 = Clock::now();
        const Engine::TierSnap tstart = E.tier_snap();   // S7: the tier's counters for this request alone
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        bool cancelled = false;
        const int64_t got = E.process(ids.data() + reuse, fresh, [&](int64_t done) -> bool {
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
            if (n_active > 0 && done < fresh) {
                poll_control();
                // the slots decoding go on between a read's chunks (the last chunk's
                for (int w = 0; w < read_windows && n_active > 0; ++w) window();   // logits must stay for the first token)
            } else {
                poll_control();
            }
            if (stop.load() && done < fresh) { cancelled = true; return false; }
            return true;
        });
        ss.live.insert(ss.live.end(), ids.begin() + (long) reuse, ids.begin() + (long) reuse + (long) got);
        ss.imgs.clear();
        bool cut = false;
        for (const ImgKey& k : ir.imgs) {
            if (k.cell + k.n <= (int64_t) ss.live.size()) ss.imgs.push_back(k);
            else if (k.cell < (int64_t) ss.live.size()) cut = true;
        }
        if (cancelled && cut) {   // stopped inside a picture: the state cannot be continued, the next read starts over
            ss.live.clear();
            ss.imgs.clear();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double prompt_ms = ms_since(t0);
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        // #4590: the penalties count the reply's tokens (and the fed-back last prompt token), not the prompt; STRATA_PENALTY_PROMPT=1
        // restores the old window.  `ids` is the request's full prompt whether or not the session was resumed.
        const bool pen_prompt = cached_penalty_prompt();
        std::vector<int32_t>& hist = req_hist;
        hist.clear();
        if (pen_prompt) {
            hist.assign(ids.begin(), ids.end());
        } else if (!ids.empty()) {
            hist.push_back(ids.back());
        }
        const auto d0 = Clock::now();
        long long produced = 0, offered = 0, accepted = 0;
        const char* finish = "length";
        // greedy requests alone with the MTP block: speculative steps of mtp_d drafts (verified, so the text is the greedy
        // text); sampled ones, and requests beside others, one token at a time
        // (STRATA_Q36_MTP_SAMPLED=1: opt-in toggle allowing sampled requests to utilize MTP speculative drafting)
        const bool mtp_sampled = cached_mtp_sampled();
        const bool spec = E.mtp_d > 0 && (!smp.needs_logits() || mtp_sampled) && !adm;
        std::vector<int32_t>& fix = req_fix;
        std::vector<int32_t>& drafts = req_drafts;
        fix.clear();
        drafts.clear();
        int32_t picks[16];
        const int V = (int) E.m->g.n_vocab;
        int nx = smp.needs_logits() ? -1 : E.greedy();
        if (adm) {
            bool adm_nonfinite = false;
            if (smp.needs_logits()) {
                E.host_logits(lg);
                if (!finite_logits(lg.data(), lg.size())) adm_nonfinite = true;
                else nx = sample(lg, smp, hist, rng);
            } else if (nx < 0 || nx >= V) {
                adm_nonfinite = true;
            }
            if (adm_nonfinite) {
                reset_session_state(ss);
                std::printf("DONE 0 %zu %.1f %.1f nonfinite 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms,
                            ms_since(d0), reuse, (long long) fresh);
                std::printf("BADM %d 0\n", slot);
                std::fflush(stdout);
                return;
            }
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : E.pos + 1 > E.ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                sl.active = true;
                sl.stop = false;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist.assign(hist.begin(), hist.end());
                sl.t0 = Clock::now();
                sl.draft = 0;
                sl.draft_ready = false;
                sl.offered = 0;
                sl.accepted = 0;
                ss.active = true;
                ++n_active;
            }
            std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            std::fprintf(stderr, "strata batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        bool need_sample = smp.needs_logits();
        for (;;) {
            if (need_sample) {
                E.host_logits(lg);
                if (!finite_logits(lg.data(), lg.size())) {
                    finish = "nonfinite";
                    reset_session_state(ss);
                    break;
                }
                nx = sample(lg, smp, hist, rng);
            } else if (nx < 0 || nx >= V) {
                finish = "nonfinite";
                reset_session_state(ss);
                break;
            }
            need_sample = smp.needs_logits();
            auto emit = [&](int t) {   // false: the answer ends here
                std::printf("T %d\n", t);
                std::fflush(stdout);
                ++produced;
                hist.push_back(t);
                if (is_eos(t)) { finish = "stop"; return false; }
                if (produced >= max_new) return false;
                if (stop.load()) { finish = "cancel"; return false; }
                return true;
            };
            if (!emit(nx)) break;
            if (n_active > 0) window();
            if (spec && n_active == 0 && E.pos + E.mtp_d + 1 <= E.ctx) {
                const int a_raw = E.spec_step(nx, fix, E.mtp_d, drafts, picks, &stop);
                const int a = std::max(0, std::min(a_raw, std::min((int) drafts.size(), 15)));
                offered += E.mtp_d;
                accepted += a;
                // the state now holds x and every accepted draft, whether or not the answer ends inside them (an end of
                // answer, max_new): the held tokens say so, so a later request that continues this conversation matches them
                // (a prompt that has the same tokens next reuses the state, any other reads from the start) and never reads
                // a token twice
                ss.live.push_back(nx);
                for (int i = 0; i < a; ++i) ss.live.push_back(drafts[(size_t) i]);
                fix.assign(drafts.begin(), drafts.begin() + a);
                bool ended = false;
                for (int i = 0; i < a && !ended; ++i)
                    if (!emit(drafts[(size_t) i])) ended = true;
                if (ended) break;
                nx = picks[a];
                need_sample = false;
                continue;
            }
            if (E.pos + 1 > E.ctx) break;
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            ss.live.push_back(nx);
            fix.clear();
            if (!smp.needs_logits()) nx = E.greedy();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                    decode_ms, finish, accepted, offered, reuse, (long long) fresh);
        std::fflush(stdout);
        std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s), drafts accepted %lld of %lld (%s), %d ckpt\n", s, ids.size(), reuse,
                     (long long) fresh, prompt_ms, prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced,
                     decode_ms, decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, accepted, offered, finish,
                     E.ckpt_count(ss));
        if (E.peer.comp != nullptr) {   // S7: the same request's tier counters (the DONE line above is the launcher's)
            char where[32];
            std::snprintf(where, sizeof where, " session %d", s);
            E.tier_line(tstart, where);
        }
    }

    int run() {
        if (E.n_sess > 1) std::printf("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        if (E.expert_info.experts > 0) std::fputs(strata::qwen35::expert_info_line(E.expert_info).c_str(), stdout);   // #5012
        std::printf("READY %d stop\n", E.ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(std::move(l));
                has_lines.store(true, std::memory_order_release);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        std::string line;
        for (;;) {
            line.clear();
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (!lines.empty()) {
                    line = std::move(lines.front());
                    lines.pop_front();
                    has_lines.store(!lines.empty(), std::memory_order_release);
                    have = true;
                } else if (n_active == 0) {
                    lk.unlock();
                    if (reader.joinable()) reader.join();
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line.rfind("BSTOP ", 0) == 0) {
                const char* p = line.c_str() + 6;
                char* end = nullptr;
                const long b = std::strtol(p, &end, 10);
                if (end != p && b >= 0 && b < (long) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended)
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
            if (n_active > 0) window();
        }
    }
};

int serve(Engine& E) {
    Serve sv(E);
    return sv.run();
}

