// src/q4lite/q4_model.cu - see q4_model.hpp
#include "q4_model.hpp"
#include "q4_env.hpp"
#include "q4_tier.hpp"

#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/swift_hipgraph_contract_w4_gfx1101.hpp"
#include "../kernels/hip/swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp"
#include "../kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp"
#include "../kernels/hip/rdna3_w9_gelu_erfc_tail_fastmod_gfx1101.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::q4lite {

namespace {
constexpr size_t kAlign = 256;
constexpr size_t kStage = 64ull << 20;
inline size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }
std::string cuda_err(cudaError_t e, const std::string& what) { return what + ": " + cudaGetErrorString(e); }
}  // namespace

struct LoaderImpl {
    GpuModel& m;
    const Q4File& f;
    const LoadOptions& opt;
    std::string& err;
    bool dry = true;
    size_t cursor = 0;
    static constexpr size_t kHalfStage = kStage / 2;
    uint8_t* stages[2] = { nullptr, nullptr };
    cudaEvent_t ev[2] = { nullptr, nullptr };
    bool ev_armed[2] = { false, false };
    int buf = 0;
    cudaStream_t xfer_stream = nullptr;
#if defined(__linux__)
    int advise_fd = -1;
#endif
    std::vector<float> f32_scratch;
    std::vector<uint8_t> verify_back;
    uint64_t verify_fail = 0;

    LoaderImpl(GpuModel& mm, const Q4File& ff, const LoadOptions& o, std::string& e) : m(mm), f(ff), opt(o), err(e) {}

    bool init_stage(void* raw_pinned) {
        stages[0] = static_cast<uint8_t*>(raw_pinned);
        stages[1] = stages[0] + kHalfStage;
        if (cudaStreamCreateWithFlags(&xfer_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            xfer_stream = nullptr;
        }
        cudaError_t e = cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming);
        if (e != cudaSuccess) {
            if (xfer_stream) { cudaStreamDestroy(xfer_stream); xfer_stream = nullptr; }
            err = cuda_err(e, "cudaEventCreateWithFlags (stage 0)");
            return false;
        }
        e = cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming);
        if (e != cudaSuccess) {
            cudaEventDestroy(ev[0]);
            ev[0] = nullptr;
            if (xfer_stream) { cudaStreamDestroy(xfer_stream); xfer_stream = nullptr; }
            err = cuda_err(e, "cudaEventCreateWithFlags (stage 1)");
            return false;
        }
        ev_armed[0] = ev_armed[1] = false;
        buf = 0;
#if defined(__linux__)
        if (!f.path().empty()) {
            advise_fd = ::open(f.path().c_str(), O_RDONLY);
        }
#endif
        return true;
    }

    bool sync_stage() {
        for (int b = 0; b < 2; ++b) {
            if (ev_armed[b]) {
                cudaError_t se = cudaEventSynchronize(ev[b]);
                ev_armed[b] = false;
                if (se != cudaSuccess) { err = cuda_err(se, "cudaEventSynchronize (load)"); return false; }
            }
        }
        cudaError_t se = cudaStreamSynchronize(xfer_stream);
        if (se != cudaSuccess) { err = cuda_err(se, "cudaStreamSynchronize (load)"); return false; }
        return true;
    }

    void finish_stage() {
        for (int b = 0; b < 2; ++b) {
            if (ev_armed[b]) { cudaEventSynchronize(ev[b]); ev_armed[b] = false; }
            if (ev[b]) { cudaEventDestroy(ev[b]); ev[b] = nullptr; }
        }
        if (xfer_stream) {
            cudaStreamSynchronize(xfer_stream);
            cudaStreamDestroy(xfer_stream);
            xfer_stream = nullptr;
        }
#if defined(__linux__)
        if (advise_fd >= 0) {
            ::close(advise_fd);
            advise_fd = -1;
        }
#endif
    }

    size_t slot(size_t bytes) { const size_t at = cursor; cursor += align_up(bytes); return at; }
    const uint8_t* dev(size_t at) const { return dry ? nullptr : m.arena_ + at; }

    // Async pinned-staged H2D upload: avoids synchronous pageable cudaMemcpy stalls between dense S_K and fp32 tensors.
    bool put_bytes_raw(void* dst_dev, const void* host, size_t n, const char* tag) {
        if (dry || n == 0) return true;
        const uint8_t* src = static_cast<const uint8_t*>(host);
        uint8_t* dst = static_cast<uint8_t*>(dst_dev);
        for (size_t done = 0; done < n; done += kHalfStage) {
            const size_t chunk = std::min(kHalfStage, n - done);
            if (ev_armed[buf]) {
                cudaError_t se = cudaEventSynchronize(ev[buf]);
                ev_armed[buf] = false;
                if (se != cudaSuccess) { err = cuda_err(se, std::string("cudaEventSynchronize (") + tag + ")"); return false; }
            }
            uint8_t* st = stages[buf];
            std::memcpy(st, src + done, chunk);
            cudaError_t e = cudaMemcpyAsync(dst + done, st, chunk, cudaMemcpyHostToDevice, xfer_stream);
            if (e != cudaSuccess) { err = cuda_err(e, std::string("cudaMemcpyAsync H2D (") + tag + ")"); return false; }
            e = cudaEventRecord(ev[buf], xfer_stream);
            if (e != cudaSuccess) { err = cuda_err(e, std::string("cudaEventRecord (") + tag + ")"); return false; }
            ev_armed[buf] = true;
            buf ^= 1;
        }
        return true;
    }

    bool put_bytes(size_t at, const void* host, size_t n) {
        return put_bytes_raw(m.arena_ + at, host, n, "put_bytes");
    }

    bool stage_upload(uint64_t base, uint8_t* dst, uint64_t total, bool verify, const char* tag) {
#if defined(__linux__)
        if (advise_fd >= 0 && total > 0) {
            ::posix_fadvise(advise_fd, static_cast<off_t>(base), static_cast<off_t>(std::min<uint64_t>(total, kStage)), POSIX_FADV_WILLNEED);
        }
#endif
        for (uint64_t done = 0; done < total; done += kHalfStage) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kHalfStage, total - done));
            if (ev_armed[buf]) {
                cudaError_t se = cudaEventSynchronize(ev[buf]);
                ev_armed[buf] = false;
                if (se != cudaSuccess) { err = cuda_err(se, std::string("cudaEventSynchronize (") + tag + ")"); return false; }
            }
            uint8_t* st = stages[buf];
            if (!f.reader().read_at(base + done, st, n, err)) return false;
            cudaError_t e = cudaMemcpyAsync(dst + done, st, n, cudaMemcpyHostToDevice, xfer_stream);
            if (e != cudaSuccess) { err = cuda_err(e, std::string("cudaMemcpyAsync H2D (") + tag + ")"); return false; }
#if defined(__linux__)
            if (advise_fd >= 0 && done + kHalfStage < total) {
                const uint64_t next_off = base + done + kHalfStage;
                const size_t next_n = static_cast<size_t>(std::min<uint64_t>(kHalfStage, total - (done + kHalfStage)));
                ::posix_fadvise(advise_fd, static_cast<off_t>(next_off), static_cast<off_t>(next_n), POSIX_FADV_WILLNEED);
            }
#endif
            if (verify) {
                verify_back.resize(n);
                e = cudaMemcpyAsync(verify_back.data(), dst + done, n, cudaMemcpyDeviceToHost, xfer_stream);
                if (e == cudaSuccess) e = cudaStreamSynchronize(xfer_stream);
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMemcpy D2H (verify)"); return false; }
                if (std::memcmp(verify_back.data(), st, n) != 0) ++verify_fail;
            } else {
                e = cudaEventRecord(ev[buf], xfer_stream);
                if (e != cudaSuccess) { err = cuda_err(e, std::string("cudaEventRecord (") + tag + ")"); return false; }
                ev_armed[buf] = true;
                buf ^= 1;
            }
        }
        return true;
    }

    bool upload_raw(const TensorInfo& t, int section, size_t at) {
        return dry || stage_upload(f.section_offset(section) + t.off, m.arena_ + at, t.bytes, opt.verify_upload, "stage");
    }

    const TensorInfo* find(const std::string& name, int section = 1) {
        const TensorInfo* t = section == 1 ? f.man().find(name) : f.man().find2(name);
        if (!t) err = "the file has no tensor " + name;
        return t;
    }

    bool shape_is(const TensorInfo& t, std::initializer_list<int64_t> want) {
        bool ok = t.shape.size() == want.size();
        size_t i = 0;
        for (auto w : want) ok = ok && i < t.shape.size() && t.shape[i++] == w;
        if (!ok) {
            std::string a, b;
            for (auto d : t.shape) a += std::to_string(d) + " ";
            for (auto d : want) b += std::to_string(d) + " ";
            err = "tensor " + t.name + " has shape [ " + a + "], expected [ " + b + "]";
        }
        return ok;
    }

    // S_K matrix [rows, cols]
    bool mat(const std::string& name, int rows, int cols, DevMat& out) {
        if (rows <= 0 || cols <= 0) { err = "tensor " + name + ": invalid dimensions"; return false; }
        const TensorInfo* t = find(name);
        if (!t || !shape_is(*t, {rows, cols})) return false;
        if (!ling32::fmt_is_sk(t->fmt)) { err = "tensor " + name + " is not an S_K matrix (" + t->fmt_str + ")"; return false; }
        if (cols % 256) { err = "tensor " + name + ": cols not a multiple of 256"; return false; }
        const int code = ling32::fmt_sk_code(t->fmt);
        if (t->bytes != static_cast<uint64_t>(rows) * (cols / 256) * sk_bytes(code)) { err = "tensor " + name + ": byte count"; return false; }
        const size_t at = slot(t->bytes);
        if (!upload_raw(*t, 1, at)) return false;
        out.p = dev(at);
        out.code = code;
        out.rows = rows;
        out.cols = cols;
        m.trunk_bytes += t->bytes;
        return true;
    }

    // float32 vector / matrix on the device (F32 as is; BF16 / F16 / S_K widened on the host).  shape (optional): checked when non-empty.
    bool f32(const std::string& name, int64_t numel, const float*& out) {
        if (numel < 0) { err = "tensor " + name + ": negative numel"; return false; }
        const TensorInfo* t = find(name);
        if (!t) return false;
        if (t->numel() != numel) { err = "tensor " + name + " has " + std::to_string(t->numel()) + " elements, expected " + std::to_string(numel); return false; }
        const size_t at = slot(static_cast<size_t>(numel) * 4);
        if (!dry) {
            if (!f.read_float(*t, 1, f32_scratch, err) || !put_bytes(at, f32_scratch.data(), f32_scratch.size() * 4)) return false;
        }
        out = reinterpret_cast<const float*>(dev(at));
        m.trunk_bytes += static_cast<uint64_t>(numel) * 4;
        return true;
    }

    bool hc(const std::string& p, HcWeights& h, bool inject) {
        const Q4Cfg& c = m.cfg;
        const int hd = c.hcD();
        if (!f32(p + ".hc_norm.weight", hd, h.norm) || !mat(p + ".input_mix_weight_down.weight", c.hc_rank, hd, h.down) ||
            !mat(p + ".input_mix_weight_up.weight", hd, c.hc_rank, h.up))
            return false;
        if (inject && !mat(p + ".block_inject_weight.weight", c.hc, hd, h.inject)) return false;
        return true;
    }

    bool trunk() {
        const Q4Cfg& c = m.cfg;
        const int D = c.D;
        const std::string lm = "model.language_model.";
        if (!mat("lm_head.weight", c.V, D, m.head)) return false;
        if (opt.embed_on_host) {
            const TensorInfo* t = find(lm + "embed_tokens.weight");
            if (!t) return false;
            if (!dry) {
                void* hp = nullptr;
                cudaError_t e = cudaMallocHost(&hp, static_cast<size_t>(t->bytes));
                if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (embed_tokens)"); return false; }
                m.h_embed_buf_ = static_cast<uint8_t*>(hp);
                if (!f.read_tensor(*t, 1, hp, err)) return false;
                m.h_embed = m.h_embed_buf_;
            }
            m.embed.code = 8; m.embed.rows = c.V; m.embed.cols = D;
        } else if (!mat(lm + "embed_tokens.weight", c.V, D, m.embed)) {
            return false;
        }
        if (m.embed.code != 8) { err = "embed_tokens is not S8_K"; return false; }
        if (!hc(lm + "hyper_connection_mixer", m.mixer, false)) return false;
        m.layers.assign(c.n_layers, Layer{});
        for (int il = 0; il < c.n_layers; ++il) {
            Layer& L = m.layers[il];
            const std::string p = lm + "layers." + std::to_string(il);
            L.is_full = c.is_full[il] != 0;
            if (!hc(p + ".attn_hyper_connection", L.hc_attn, true) || !hc(p + ".mlp_hyper_connection", L.hc_mlp, true)) return false;
            if (L.is_full) {
                AttnLayer& a = L.attn;
                const std::string pa = p + ".self_attn";
                if (!mat(pa + ".q_proj.weight", c.n_head * 2 * c.head_dim, D, a.q) || !mat(pa + ".k_proj.weight", c.kv_dim(), D, a.k) || !mat(pa + ".v_proj.weight", c.kv_dim(), D, a.v) ||
                    !mat(pa + ".o_proj.weight", D, c.q_dim(), a.o) || !f32(pa + ".q_norm.weight", c.head_dim, a.q_norm) || !f32(pa + ".k_norm.weight", c.head_dim, a.k_norm) ||
                    !mat(pa + ".indexer.index_qk_proj.weight", (c.ix_heads + c.ix_kv_heads) * c.ix_dim, D, a.ix_qk) ||
                    !f32(pa + ".indexer.q_layernorm.weight", c.ix_dim, a.ix_q_ln) || !f32(pa + ".indexer.k_layernorm.weight", c.ix_dim, a.ix_k_ln))
                    return false;
            } else {
                GdnLayer& g = L.gdn;
                const std::string pa = p + ".linear_attn";
                if (!mat(pa + ".in_proj_qkv.weight", c.conv_dim(), D, g.qkv) || !mat(pa + ".in_proj_z.weight", c.val_dim(), D, g.z) || !mat(pa + ".out_proj.weight", D, c.val_dim(), g.out) ||
                    !f32(pa + ".in_proj_a.weight", int64_t(c.gdn_vheads) * D, g.a) || !f32(pa + ".in_proj_b.weight", int64_t(c.gdn_vheads) * D, g.b) ||
                    !f32(pa + ".conv1d.weight", int64_t(c.conv_dim()) * c.conv_k, g.conv) || !f32(pa + ".A_log", c.gdn_vheads, g.A_log) ||
                    !f32(pa + ".dt_bias", c.gdn_vheads, g.dt_bias) || !f32(pa + ".norm.weight", c.gdn_vdim, g.norm))
                    return false;
            }
            MoeLayer& e = L.moe;
            const std::string pm = p + ".mlp";
            if (!f32(pm + ".gate.weight", int64_t(c.n_exp) * D, e.gate) || !mat(pm + ".shared_expert.gate_proj.weight", c.I_shared, D, e.sh_gate) ||
                !mat(pm + ".shared_expert.up_proj.weight", c.I_shared, D, e.sh_up) || !mat(pm + ".shared_expert.down_proj.weight", D, c.I_shared, e.sh_down) ||
                !f32(pm + ".shared_expert_gate.weight", D, e.sh_gate_w))
                return false;
            if (c.has_ple(il)) {
                PleLayer& pl = L.ple;
                const std::string pp = p + ".ple";
                pl.present = true;
                if (!f32(pp + ".conv1d.weight", int64_t(c.hcD()) * c.ple_conv_k, pl.conv) || !mat(pp + ".key_proj.weight", c.hcD(), c.ple_dim, pl.key) ||
                    !mat(pp + ".value_proj.weight", D, c.ple_dim, pl.value) || !f32(pp + ".norm_key.weight", c.hcD(), pl.norm_key) ||
                    !f32(pp + ".norm_query.weight", c.hcD(), pl.norm_query) || !f32(pp + ".norm_conv.weight", c.hcD(), pl.norm_conv))
                    return false;
            }
        }
        return true;
    }

    // Section 4 -> one device block (chunked reads through the staging buffer)
    bool experts() {
        const uint64_t total = f.section_bytes(4), base = f.section_offset(4);
        cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&m.sec4_), static_cast<size_t>(total));
        if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (experts, " + std::to_string(total >> 20) + " MiB)"); return false; }
        if (!stage_upload(base, m.sec4_, total, false, "experts")) return false;
        m.d_sec4 = m.sec4_;
        m.expert_bytes = total;
        return true;
    }
};

std::unordered_set<const uint8_t*>& s8f_skip() { static std::unordered_set<const uint8_t*> s; return s; }

bool GpuModel::load(const Q4File& f, const LoadOptions& opt, std::string& err) {
    release();
    d_gemv_env_refresh();
    const auto t0 = std::chrono::steady_clock::now();
    cfg = f.cfg();
    if (cudaSetDevice(opt.device) != cudaSuccess) { err = "cudaSetDevice failed"; return false; }
    device_ = opt.device;
    LoaderImpl L(*this, f, opt, err);
    // pass 1: size
    L.dry = true;
    if (!L.trunk()) return false;
    arena_size_ = align_up(L.cursor);
    trunk_bytes = 0;
    layers.clear();
    const uint64_t freeb = q4_free_device_bytes(device_, nullptr);
    const uint64_t exp_bytes = opt.load_experts ? f.section_bytes(4) : 0;
    if (exp_bytes > std::numeric_limits<uint64_t>::max() - arena_size_ ||
        opt.reserve_bytes > std::numeric_limits<uint64_t>::max() - (arena_size_ + exp_bytes)) {
        err = "device memory requirement overflow";
        return false;
    }
    const uint64_t need = arena_size_ + exp_bytes + opt.reserve_bytes;
    if (need > freeb) {
        err = "not enough device memory: need " + std::to_string(need >> 20) + " MiB (trunk " + std::to_string(arena_size_ >> 20) + " + experts " +
              std::to_string(exp_bytes >> 20) + " + reserve), free " + std::to_string(freeb >> 20) + " MiB";
        return false;
    }
    cudaError_t e = cudaMalloc(reinterpret_cast<void**>(&arena_), arena_size_);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (trunk arena)"); return false; }
    void* st = nullptr;
    e = cudaMallocHost(&st, kStage);
    if (e != cudaSuccess) { err = cuda_err(e, "cudaMallocHost (stage)"); release(); return false; }
    if (!L.init_stage(st)) { cudaFreeHost(st); release(); return false; }
    auto fail_load = [&]() { L.finish_stage(); cudaFreeHost(st); release(); return false; };
    L.dry = false;
    L.cursor = 0;
    if (!L.trunk()) return fail_load();
    if (L.verify_fail) { err = std::to_string(L.verify_fail) + " tensor chunks differ after upload"; return fail_load(); }

    if (opt.load_experts) {
        std::string d_err;
        if (!f.validate_directory(d_err)) { err = "expert directory: " + d_err; return fail_load(); }
        if (!L.experts()) return fail_load();
        const size_t n = static_cast<size_t>(cfg.n_layers) * cfg.n_exp;
        experts.resize(n);
        std::vector<const uint8_t*> slabs(n);
        for (int il = 0; il < cfg.n_layers; ++il)
            for (int eid = 0; eid < cfg.n_exp; ++eid) {
                const auto& en = f.expert(il, eid);
                ExpertDesc d;
                d.off = en.body_offset;
                d.gu_code = en.gu_code_id;
                d.dn_code = en.dn_code_id;
                d.dn_off = static_cast<int>(en.dn_offset);
                d.body_bytes = static_cast<int>(en.body_bytes);
                const size_t k = static_cast<size_t>(il) * cfg.n_exp + eid;
                experts[k] = d;
                slabs[k] = sec4_ + d.off;
                min_code = std::min({min_code, d.gu_code, d.dn_code});
                has_code[d.gu_code & 15] = has_code[d.dn_code & 15] = true;
            }
        e = cudaMalloc(reinterpret_cast<void**>(&d_experts), n * sizeof(ExpertDesc));
        if (e == cudaSuccess) e = cudaMalloc(reinterpret_cast<void**>(&slab_tab_), n * sizeof(void*));
        if (e != cudaSuccess) { err = cuda_err(e, "expert tables"); return fail_load(); }
        if (!L.put_bytes_raw(d_experts, experts.data(), n * sizeof(ExpertDesc), "d_experts") ||
            !L.put_bytes_raw(slab_tab_, slabs.data(), n * sizeof(void*), "slab_tab"))
            return fail_load();
        d_slab_ptrs = slab_tab_;
    }
    for (const Layer& Ly : layers)   // the S8_K matrices that never had a packed copy (build_packed_s8 skips them): the file-form decode GEMV is no better than Ling's generic one there (Ultra GDN in-projections: 0.975), so S8F leaves them alone
        for (const DevMat* dm : {&Ly.gdn.qkv, &Ly.gdn.z, &Ly.moe.sh_gate, &Ly.moe.sh_up}) if (dm->p) s8f_skip().insert(dm->p);
    if (!L.sync_stage()) return fail_load();
    L.finish_stage();
    cudaFreeHost(st);
    load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool GpuModel::build_packed_s8(uint64_t keep_free, std::string& err) {
    if (env_starts_one("STRATA_Q4_NO_PACKED")) return true;   // test switch: no packed copies (the file-form kernels run)
    if (cudaSetDevice(device_) != cudaSuccess) { err = "cudaSetDevice failed (build_packed_s8)"; return false; }
    std::vector<DevMat*> mats;
    auto add = [&](DevMat& m) { if (m.p && m.code == 8 && m.cols % 64 == 0) { mats.push_back(&m); } };
    add(head);
    add(mixer.down); add(mixer.up);
    for (Layer& L : layers) {
        add(L.hc_attn.down); add(L.hc_attn.up); add(L.hc_attn.inject);
        add(L.hc_mlp.down); add(L.hc_mlp.up); add(L.hc_mlp.inject);
        add(L.gdn.out);
        add(L.attn.q); add(L.attn.k); add(L.attn.v); add(L.attn.o); add(L.attn.ix_qk);
        add(L.moe.sh_down);
        add(L.ple.key); add(L.ple.value);
    }
    uint64_t need = 0;
    for (DevMat* m : mats) {
        const uint64_t qb_a = align_up(static_cast<size_t>(m->rows) * m->cols);
        const uint64_t eb_a = align_up(static_cast<size_t>(m->rows) * (m->cols / 64) * 4);
        const uint64_t sz = qb_a + eb_a;
        if (sz > std::numeric_limits<uint64_t>::max() - need) return true;
        need += sz;
    }
    const uint64_t freeb = q4_free_device_bytes(device_, nullptr);
    if (keep_free > freeb || need > freeb - keep_free) return true;   // not enough room: the plain S8_K GEMV stays
    const size_t prev_bufs = packed_bufs_.size();
    const uint64_t prev_bytes = packed_bytes;
    auto rollback_packed = [&]() {
        for (DevMat* m : mats) { m->qp = nullptr; m->ep = nullptr; }
        for (size_t i = prev_bufs; i < packed_bufs_.size(); ++i) cudaFree(packed_bufs_[i]);
        packed_bufs_.resize(prev_bufs);
        packed_bytes = prev_bytes;
        return false;
    };
    uint8_t* slab = nullptr;
    if (need > 0 && cudaMalloc(reinterpret_cast<void**>(&slab), static_cast<size_t>(need)) == cudaSuccess) {
        packed_bufs_.push_back(slab);
    } else {
        (void) cudaGetLastError();
        slab = nullptr;
    }
    size_t off = 0;
    for (DevMat* m : mats) {
        const size_t qb_a = align_up(static_cast<size_t>(m->rows) * m->cols);
        const size_t eb_a = align_up(static_cast<size_t>(m->rows) * (m->cols >> 6) * 4);
        uint8_t* base = nullptr;
        if (slab) {
            base = slab + off;
            off += qb_a + eb_a;
        } else {
            void* buf = nullptr;
            cudaError_t e = cudaMalloc(&buf, qb_a + eb_a);
            if (e != cudaSuccess) { err = cuda_err(e, "cudaMalloc (packed S8_K)"); return rollback_packed(); }
            packed_bufs_.push_back(buf);
            base = static_cast<uint8_t*>(buf);
        }
        int8_t* q = reinterpret_cast<int8_t*>(base);
        float* ep = reinterpret_cast<float*>(base + qb_a);
        ling32::gpu::repack_s8(m->p, m->rows, m->cols, q, ep, 0);
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = cuda_err(e, "repack_s8 launch"); return rollback_packed(); }
        m->qp = q;
        m->ep = ep;
        packed_bytes += qb_a + eb_a;
    }
    cudaError_t se = cudaDeviceSynchronize();
    if (se != cudaSuccess) { err = cuda_err(se, "cudaDeviceSynchronize (build_packed_s8)"); return rollback_packed(); }
    return true;
}

void clear_ro_ssd_stager(GpuModel* m);

void GpuModel::release() {
    clear_ro_ssd_stager(this);
    for (const Layer& Ly : layers)
        for (const DevMat* dm : {&Ly.gdn.qkv, &Ly.gdn.z, &Ly.moe.sh_gate, &Ly.moe.sh_up})
            if (dm->p) s8f_skip().erase(dm->p);
    for (void* p : packed_bufs_) cudaFree(p);
    packed_bufs_.clear();
    packed_bytes = 0;
    if (arena_) cudaFree(arena_);
    if (sec4_) cudaFree(sec4_);
    if (d_experts) cudaFree(d_experts);
    if (slab_tab_) cudaFree(const_cast<uint8_t**>(slab_tab_));
    if (h_embed_buf_) cudaFreeHost(h_embed_buf_);
    if (h_sec4_) cudaFreeHost(h_sec4_);
    h_sec4_ = nullptr;
    expert_vram_bytes = expert_host_bytes = 0;
    experts_vram = experts_host = 0;
    expert_in_vram.clear();
    arena_ = sec4_ = nullptr;
    d_experts = nullptr;
    slab_tab_ = nullptr;
    h_embed_buf_ = nullptr;
    h_embed = nullptr;
    d_sec4 = nullptr;
    d_slab_ptrs = nullptr;
    trunk_bytes = expert_bytes = 0;
    arena_size_ = 0;
    min_code = 8;
    std::fill(std::begin(has_code), std::end(has_code), false);
    layers.clear();
    experts.clear();
}

#if defined(__HIP_PLATFORM_AMD__)
static inline bool q4_model_swift_contracts_active_gfx1101(size_t num_layers) {
    namespace hg_w4 = strata::kernels::swift_hipgraph_w4;
    namespace ps_w6 = strata::kernels::swift_asm_persistent_w6;
    namespace dm_w11 = strata::kernels::swift_w11_deferred_moe_hc_qsa;
    namespace ge_w9 = strata::kernels::w9_gelu_erfc_fastmod;
    static_assert(hg_w4::kRequiredScratchBytes == 0u && hg_w4::kWaveSize == 32u, "W4 hipgraph contract");
    static_assert(ps_w6::kScratchBytes == 0u && ps_w6::kLdsBytes == 0u && ps_w6::kWaveSize == 32u, "W6 persistent contract");
    static_assert(dm_w11::kScratchBytes == 0u && dm_w11::kLdsBytes == 0u && dm_w11::kWaveSize == 32, "W11 deferred MoE contract");
    static_assert(ge_w9::kScratchBytes == 0u && ge_w9::kExtraLdsBytes == 0u && ge_w9::kWaveSize == 32, "W9 GELU/fastmod contract");
    const bool hg_on = hg_w4::swift_graph_guard_w4_enabled();
    const bool ps_on = ps_w6::env_enabled();
    const auto ps_layout = ps_w6::compute_single_slab_layout();
    const bool dm_on = dm_w11::env_enabled();
    const auto dm_stats = dm_w11::compute_deferred_moe_launch_stats(num_layers > 0 ? num_layers : dm_w11::kA3bLayers, dm_w11::kA3bHiddenDim, dm_on);
    const bool ge_on = ge_w9::env_enabled();
    const float ge_probe = ge_w9::rdna3_gelu_exact_w9(-6.0f, ge_on);
    (void) ps_layout;
    (void) dm_stats;
    (void) ge_probe;
    return hg_on || ps_on || dm_on || ge_on;
}
#endif

std::string GpuModel::report() const {
#if defined(__HIP_PLATFORM_AMD__)
    const bool swift_contracts_on = q4_model_swift_contracts_active_gfx1101(layers.size());
    (void) swift_contracts_on;
#endif
    char b[256];
    std::snprintf(b, sizeof b, "q4lite: trunk %.2f GiB, experts %.2f GiB, %zu layers, load %.1f s", trunk_bytes / 1073741824.0, expert_bytes / 1073741824.0, layers.size(), load_seconds);
    return b;
}

}  // namespace strata::q4lite
