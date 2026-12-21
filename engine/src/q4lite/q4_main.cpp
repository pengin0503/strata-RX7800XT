// src/q4lite/q4_main.cpp - strata-q4-lite: the Qwen4-35B-A3B .strata engine.
//
//   strata-q4-lite --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf [options] MODE
//
// MODE:
//   --ids 1,2,3 [--gen N]               greedy continuation of the token ids (prints ids)
//   --jobs jobs.jsonl --out DIR         teacher-forced golden run: one {"id","full_ids","cont_offset","rows"} per line; writes DIR/<id>.tf.bin
//                                       (int32 P, int32 K, ids[P,K], logits[P,K], lse[P]), DIR/<id>.R39.f32 (4 x 2048 streams after layer 39, last position)
//                                       and DIR/<id>.gen.json ({"nan": bool})
//   --info                              print the file's tiers / codes and exit
//   --mtp MTP.strata [--spec K] [--mtp-vocab N (draft head over the first N token ids, default 65536, 0 = all)] [--spec-eager]         speculative decoding (K drafts per round, 1..3, default 2) for --ids ... --gen N (greedy: the ids are the plain greedy ones)
//   --prompts FILE --gen N [--mtp ...]  one comma-separated id list per line: plain greedy, then (with --mtp) speculative, compared, with tok/s and the acceptance per step
// Options: --kv fp16|int8|fp8|k8v4|q4_0 (fp16) --max-tokens N (256) --max-ctx N (8192) --device N --top K (256) --ple-io auto|direct|ram|mmap --ple-row-cache N --capture-dir DIR --version
#include "strata/ling32/ling32_json.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_engine.hpp"
#include "q4_serve.hpp"
#include "q4_tier.hpp"
#include "q4_mtp.hpp"
#include "q4_vision.hpp"
#include "q4_batch.hpp"
#include "q4_serve_batch.hpp"
#include "q4_elastic.hpp"
#include "strata/core/vmm.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "q4_kv_elastic.hpp"
#include "strata/platform/host_helpers.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/ngram.hpp"
#include "q4_mtp_reserve.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#endif

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifndef Q4LITE_VERSION
#define Q4LITE_VERSION "dev"
#endif

using namespace strata::q4lite;

#include "q4_main_cli.inl"

namespace {
void set_env_default(const char* name, const char* value) {
    strata::platform::setenv_opt(name, value, /*overwrite=*/false);
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string path_basename(const std::string& p) {
    const size_t sl = p.find_last_of("/\\");
    return sl != std::string::npos ? p.substr(sl + 1) : p;
}

void write_tf_job_outputs(const std::string& base, int32_t rows, int32_t K,
                          const std::vector<int32_t>& tid, const std::vector<float>& tlg,
                          const std::vector<float>& tlse, bool nan, const std::vector<float>* r39 = nullptr) {
    std::ofstream b(base + ".tf.bin", std::ios::binary);
    const int32_t hdr[2] = {rows, K};
    b.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
    b.write(reinterpret_cast<const char*>(tid.data()), static_cast<std::streamsize>(tid.size() * sizeof(int32_t)));
    b.write(reinterpret_cast<const char*>(tlg.data()), static_cast<std::streamsize>(tlg.size() * sizeof(float)));
    b.write(reinterpret_cast<const char*>(tlse.data()), static_cast<std::streamsize>(tlse.size() * sizeof(float)));
    if (r39) write_f32(base + ".R39.f32", *r39);
    std::ofstream g(base + ".gen.json");
    g << "{\"nan\": " << (nan ? "true" : "false") << "}\n";
}
}  // namespace

int main(int argc, char** argv) {
#if !defined(STRATA_USE_HIP)
    // CUDA 12 loads a kernel's module on its first launch (lazy loading): the first prompt batches pay ~80 ms for it (4K prompt on a 4090: 0.69 s lazy, 0.61 s eager).  Eager loading moves that to the start.
    // The user's CUDA_MODULE_LOADING wins; STRATA_Q4_LAZY_MODULES=1 keeps CUDA's default.
    if (!strata::platform::env_flag("STRATA_Q4_LAZY_MODULES")) set_env_default("CUDA_MODULE_LOADING", "EAGER");
#endif
    Opts o;
    if (!parse_args(argc, argv, o)) return 2;
    // the MTP drafter (203 MiB weights, 254 MiB experts, 147 MiB scratch + KV) and the graphs of its verify window are allocated AFTER the experts took the card: they come out of the reserve.
    // Measured on a 12 GB RTX 3060: 640 MiB ends with "spec: window graph instantiate: out of memory", 900 MiB runs.
    if (!o.mtp.empty() && o.vram_reserve_mb < 1000) o.vram_reserve_mb = 1000;
#if defined(STRATA_USE_HIP)
    // ROCm / HIP (RX 7800 XT gfx1101): the serve loop's speculative rounds (SpecDecoder) run on the verify-window hipGraphs, which are off by default on HIP (plain decode is faster without them while
    // the shared expert forks a second stream).  With the drafter on, run the graphs on one stream (two-stream fork/join breaks hipGraph).  An explicit env setting wins.
    if (o.serve && !o.mtp.empty() && o.spec > 0) {
        set_env_default("STRATA_Q4_GRAPH", "1");
        set_env_default("STRATA_Q4_ONE_STREAM", "1");
    }
#endif
    if (o.version) { std::printf("strata-q4-lite %s\n", Q4LITE_VERSION); return 0; }
    if (o.features) { std::printf("features vision=1 mtp=1 loop=1 parallel=1 serve=1 version=%s\n", Q4LITE_VERSION); return 0; }
    if (!o.encode_image.empty()) return encode_image_mode(o);
    if (o.model.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --model FILE.strata [--ple-gguf PLE.gguf] (--ids ... | --jobs ... --out DIR | --info)\n"); return 2; }
    if (o.serve) {   // only protocol lines on stdout: keep a dup of it for them, point the process's own stdout (reports) at stderr
        std::fflush(stdout);
#ifdef _WIN32
        const int out_fd = _dup(1);
        if (out_fd >= 0) {
            serve_detail::g_out = _fdopen(out_fd, "w");
            if (!serve_detail::g_out) _close(out_fd);
        }
        _dup2(2, 1);
#else
        const int out_fd = dup(1);
        if (out_fd >= 0) {
            serve_detail::g_out = fdopen(out_fd, "w");
            if (!serve_detail::g_out) close(out_fd);
        }
        dup2(2, 1);
#endif
    }
    if (!o.ids_file.empty()) {   // --ids-file: one argv is capped (128 KB), a 32K-token prompt does not fit --ids
        std::ifstream idf(o.ids_file);
        if (!idf) { std::fprintf(stderr, "cannot read %s\n", o.ids_file.c_str()); return 1; }
        std::stringstream buf;
        buf << idf.rdbuf();
        o.ids_csv = buf.str();
    }
#if !defined(STRATA_USE_HIP)
    if (!o.chunk_set) {
        // CUDA prefill chunk by card size (0.2.27): a bigger chunk is much faster (16K prompt, int8 path: 256 -> 1024 tokens = 4830 -> 6995 tok/s on a 4090, 925 -> 1223 on a 3060) but its buffers come out of the
        // experts' VRAM: on a 12 GB RTX 3060 chunk 1024 keeps 82 % of the experts resident (decode 62.4 -> 53.4 tok/s), 512 keeps 95 %.  So: >= 20 GiB cards 1024, 14..20 GiB 512, smaller cards 256.
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(o.device) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            const double gib = static_cast<double>(tot) / (1024.0 * 1024.0 * 1024.0);
            o.max_tokens = gib >= 20.0 ? 1024 : gib >= 14.0 ? 512 : 256;
        }
    }
#endif
    constexpr int kMaxChunk = 4096;   // native_qsa_rms_norm_rope fails above this (found on GB10 with --max-tokens 33000): prefill goes in chunks of at most 4096 tokens until ATTN fixes it
    if (o.max_tokens > kMaxChunk) {
        std::fprintf(stderr, "strata-q4-lite: note: the prefill chunk (--max-tokens / --chunk %d) is clamped to %d tokens (attention kernel limit); longer prompts are fed in several chunks\n", o.max_tokens, kMaxChunk);
        o.max_tokens = kMaxChunk;
    }
    for (const std::string& w : o.ignored)
        std::fprintf(stderr, "strata-q4-lite: note: %s is accepted and ignored (that feature is not built into this engine yet)\n", w.c_str());
    std::string err;
    Q4File f;
    if (!f.open(o.model, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
    const Manifest& man = f.man();
    const std::string tier_lc = to_lower_ascii(man.tier);
    std::printf("model %s tier %s format %s geometry %s, %zu trunk tensors\n", man.model_name.c_str(), man.tier.c_str(), man.format.c_str(), man.geometry.c_str(), man.trunk.size());
    if (!o.mtp.empty()) {   // CUDA and HIP
        // The drafter's scratch + KV, its weights and experts, the verify-window graphs and the engine's prefill workspace are allocated AFTER the experts took the card, so they come out of the VRAM reserve,
        // and the reserve of 1000 MiB above (measured with chunk 256 and a short context on a 12 GB RTX 3060) does not cover them once the chunk is 512 / 1024 or the context is 128K ("MTP init: cudaMalloc (MTP
        // scratch + KV): out of memory" on a 24 GB card with Balanced and Ultra, "window graph instantiate: out of memory" on a 12 GB one).
        // The reserve is computed from the settings chosen (q4_mtp_reserve.hpp); when the card cannot hold even that beside the trunk the ladder lowers the slots, then the chunk, then drops the drafter.
        uint64_t tot_b = 0;
        const uint64_t free_b = q4_free_device_bytes(o.device, &tot_b);
        std::error_code fec;
        const std::uintmax_t file_b = o.model.empty() ? 0 : std::filesystem::file_size(o.model, fec);
        const Q4MtpPlan plan_m = q4_mtp_plan(free_b >> 20, fec ? 0 : static_cast<uint64_t>(file_b >> 20), o.max_tokens, o.chunk_set, o.max_ctx, std::max(1, o.parallel), o.vram_reserve_mb,
                                             tier_lc.find("ultra") != std::string::npos);
        for (const std::string& n : plan_m.notes) std::fprintf(stderr, "strata-q4-lite: note: %s\n", n.c_str());
        o.max_tokens = plan_m.chunk;
        if (o.parallel > plan_m.slots) o.parallel = plan_m.slots;
        if (plan_m.drop_mtp) o.mtp.clear();
        else o.vram_reserve_mb = plan_m.reserve_mib;
    }
    // ---- pictures: the file's header only (a missing / foreign / truncated file = one line, pictures off, the model runs text).  The card keeps the reader's weights + one picture free of experts.
    Q4Vision vision;
    bool vision_on = false;
    if (!o.vision.empty() && !o.info) {
        std::string verr;
        VisionOpts vo;
        vo.file = o.vision; vo.backend = o.vision_device; vo.idle_s = o.vision_idle; vo.device = o.device; vo.max_pixels = o.vision_max_pixels;
        if (!o.serve) std::fprintf(stderr, "[vision] pictures are served by --serve only; outside it --vision only sets the M-RoPE table (the golden and speed runs use it to show that text does not move)\n");
        if (!vision.init(vo, verr)) std::fprintf(stderr, "[vision] pictures are off: %s\n", verr.c_str());
        else {
            vision_on = true;
            const int toks = o.vision_max_pixels > 0 ? static_cast<int>(std::min<long long>(1024, std::max<long long>(1, o.vision_max_pixels / 1024))) : 1024;
            const long long need_mib = o.vision_device == "cpu" ? 0 : (o.vision_reserve_mib >= 0 ? o.vision_reserve_mib : static_cast<long long>((Q4Vision::device_need_bytes(vision.cfg(), toks) + (1ull << 20) - 1) >> 20));
            o.vram_reserve_mb += static_cast<uint64_t>(need_mib);
            std::printf("vision: %s (%d blocks, out %d), %lld MiB of the card kept free for it\n", o.vision.c_str(), vision.cfg().depth, vision.cfg().out_dim, need_mib);
        }
    }
    if (o.info) {
        std::string derr;
        const bool dok = f.validate_directory(derr);
        std::printf("expert directory: %s%s\n", dok ? "ok" : "BAD: ", dok ? "" : derr.c_str());
        std::printf("%s", describe_profile(f).c_str());
        std::printf("prefill chunk limit: %d tokens (--max-tokens above it is clamped; attention kernel limit)\n", kMaxChunk);
        return dok ? 0 : 1;
    }

    // ---- staged load: the trunk, then the engine's own buffers (KV, state, scratch), then the experts into what is left of the card (the hottest ones in a VRAM pool,
    // the rest in pinned host memory read in place by the kernels), then the packed S8 copies if everything still fits (q4_tier.hpp)
    GpuModel model;
    LoadOptions lo;
    lo.device = o.device;
    lo.load_experts = false;
    uint64_t free0 = 0, total0 = 0;
    cudaSetDevice(o.device);
    bool integrated = false;
    free0 = q4_free_device_bytes(o.device, &total0, &integrated);
    const int el_mode = o.elastic >= 0 ? o.elastic : ((!integrated && strata::core::vmm_available()) ? 1 : 0);   // auto: the elastic tier wherever the driver can map virtual memory
    void* ballast = nullptr;   // --vram-cap-mib: the card looks like N MiB (everything below sees the real free memory)
    if (o.vram_cap_mib > 0 && free0 > (static_cast<uint64_t>(o.vram_cap_mib) << 20)) {
        const uint64_t hold = free0 - (static_cast<uint64_t>(o.vram_cap_mib) << 20);
        if (cudaMalloc(&ballast, static_cast<size_t>(hold)) != cudaSuccess) { std::fprintf(stderr, "vram cap: cannot hold %llu MiB back\n", static_cast<unsigned long long>(hold >> 20)); return 1; }
        total0 = static_cast<uint64_t>(o.vram_cap_mib) << 20;
        std::printf("vram cap: the card is held to %d MiB (ballast %llu MiB)\n", o.vram_cap_mib, static_cast<unsigned long long>(hold >> 20));
    }
    lo.embed_on_host = o.embed_host == 1 || (o.embed_host < 0 && total0 < (20ull << 30));   // 12 GB cards: the 520 MB embedding table stays in pinned host memory (one row copy per token)
    if (!model.load(f, lo, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }

    strata::kernels::PleTable ple;
    const int64_t ple_row_cache = resolve_ple_row_cache(o.ple_row_cache);
    if (!o.ple.empty()) {
        strata::kernels::PleIoOptions io;
        if (ple_row_cache >= 0) io.cache_rows = static_cast<uint64_t>(ple_row_cache);
        if (const char* pm = std::getenv("STRATA_Q4_PLE_IO")) {   // test hook: ram = memory-mapped and locked in RAM, mmap = memory-mapped; default = direct SSD reads
            if (std::strcmp(pm, "ram") == 0) { io.mode = strata::kernels::PleIo::Mmap; io.lock = true; }
            else if (std::strcmp(pm, "mmap") == 0) io.mode = strata::kernels::PleIo::Mmap;
        }
        if (!ple.open(o.ple, err, io)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
        std::printf("PLE table %s: %llu rows (row cache %llu rows)\n", ple.format(),
                    static_cast<unsigned long long>(ple.rows()), static_cast<unsigned long long>(io.cache_rows));
    }
    EngineOptions eo;
    eo.max_tokens = o.max_tokens;
    eo.max_ctx = o.max_ctx;
    eo.kv_format = o.kv_format;
    eo.device = o.device;
    eo.capture = o.capture;
    // --parallel N: batch slots (one per concurrent sequence); the Loop runs with one slot.  The logits buffer holds one row per slot for a batched decode step.
    int slots_asked = std::max(1, std::min(o.parallel, o.max_tokens));
    if (!o.loop_file.empty() || o.loop_passes >= 2) { if (slots_asked > 1) std::fprintf(stderr, "q4lite: --parallel %d: the Loop runs with one slot\n", slots_asked); slots_asked = 1; }
    eo.slots = slots_asked;
    eo.profile = o.profile || strata::platform::env_flag("STRATA_Q4_PROFILE");
    KvElastic kv_el;
    if (el_mode) { eo.kv_elastic = &kv_el; eo.kv_init_cells = (slots_asked > 1 && !o.kv_init_set) ? std::min(o.kv_init_cells, 1024) : o.kv_init_cells; }   // --parallel: 1024 cells per slot at start, the pools grow with each slot's context
    std::vector<std::unique_ptr<KvElastic>> kv_els;   // --parallel with elastic KV: one KvElastic per extra slot (its own virtual pools)
    if (el_mode && slots_asked > 1) for (int k = 1; k < slots_asked; ++k) { kv_els.emplace_back(new KvElastic); eo.kv_elastic_more.push_back(kv_els.back().get()); }
    if (!o.loop_file.empty() && o.loop_passes == 0) o.loop_passes = 2;   // --loop-adapter FILE alone: the default 2 steps
    if (o.loop_passes >= 2) {   // the owner's Loop; CUDA graphs and MTP are off while it runs
        if (o.loop_file.empty()) { std::fprintf(stderr, "--loop %d needs --loop-file Qwen4-35B-A3B-Loop.safetensors\n", o.loop_passes); return 2; }
        if (!o.mtp.empty()) { std::fprintf(stderr, "q4lite: --loop: the MTP drafter is off while the Loop runs\n"); o.mtp.clear(); }
        eo.loop_passes = o.loop_passes;
        eo.loop_file = o.loop_file;
        eo.loop_coda = o.loop_coda == "auto" ? (tier_lc.find("compact") != std::string::npos ? "compact" : "universal") : o.loop_coda;
    }
    // Size logits buffer to exact active requirement: 1 row for plain single-slot serve/CLI/loop (saves ~14.3 MiB VRAM vs 16),
    // 16 rows when MTP/bench-window is active, slots_asked for parallel batching (including batched --jobs), full max_tokens only for single-slot --jobs/--capture.
    const bool need_spec_rows = !o.mtp.empty() || !o.bench_win.empty();
    const bool need_full_logits = o.capture || (!o.jobs.empty() && slots_asked <= 1);
    if (!need_full_logits) eo.logits_rows = std::max(slots_asked, need_spec_rows ? 16 : 1);
    Q4Engine eng;
    if (!eng.init(model, eo, o.ple.empty() ? nullptr : &ple, err)) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
#if defined(__HIP_PLATFORM_AMD__)
    if (strata::platform::env_flag("STRATA_SWIFT_TELEMETRY") || strata::platform::env_flag("STRATA_VERBOSE")) {
        const uint32_t m_all = strata::swift_master::master_active_mask();
        std::fprintf(stderr,
                     "[swift_master][q4_main] active=%u/%u mask=0x%06X w8_w11_all_on=%d\n",
                     strata::swift_master::master_active_count(m_all),
                     strata::swift_master::kTotalMasterArmCount,
                     m_all,
                     strata::swift_master::master_default_on_w8_w11_all_active() ? 1 : 0);
    }
#endif
    if (vision_on && !eng.enable_mm(err)) { std::fprintf(stderr, "[vision] pictures are off: %s\n", err.c_str()); vision_on = false; }   // before the first forward: the decode graphs capture the M-RoPE table's address
    std::printf("q4lite: mixers state arena %.1f MiB for %d slot(s)\n", eng.state_bytes() / 1048576.0, eng.slots());
    ElasticExperts el_experts;
    const uint64_t reserve_bytes = o.vram_reserve_mb * (1ull << 20);   // CUDA graphs, driver workspace, fragmentation (and the desktop on a display card)
    const uint64_t freeb = q4_free_device_bytes(o.device);
    if (el_mode == 1) {
        ElasticOptions eopt;
        eopt.floor_bytes = reserve_bytes;
        eopt.path = o.model;
        eopt.swaps_per_round = std::max(0, o.usage_swaps);
        eopt.test_pin_limit_bytes = o.test_pin_limit_mib > 0 ? static_cast<uint64_t>(o.test_pin_limit_mib) << 20 : 0;
        if (o.usage_profile == "auto") {
            const char* sh = std::getenv("STRATA_HOME");
            const char* hm = std::getenv("HOME");
            if (!hm) hm = std::getenv("USERPROFILE");
            std::string dir = sh && *sh ? std::string(sh) : (hm && *hm ? std::string(hm) + "/.strata" : std::string());
            if (!dir.empty()) eopt.usage_path = dir + "/q4lite-usage/" + path_basename(o.model) + ".bin";
        } else if (o.usage_profile != "off") {
            eopt.usage_path = o.usage_profile;
        }
        eopt.ring_slots = o.ring_slots;
        eopt.kv_reserve_bytes = kv_el.full_bytes_total() > kv_el.mapped_bytes() ? kv_el.full_bytes_total() - kv_el.mapped_bytes() : 0;
        for (auto& k : kv_els) eopt.kv_reserve_bytes += k->full_bytes_total() > k->mapped_bytes() ? k->full_bytes_total() - k->mapped_bytes() : 0;   // every slot can grow to the full context
        if (o.ram_budget_mib >= 0) eopt.ram_budget_bytes = static_cast<uint64_t>(o.ram_budget_mib) << 20;
        else {   // auto: leave 10 GiB of the physical RAM to the system, the PLE table's reads and the rest; fewer than that and nothing is held back
            eopt.ram_budget_bytes = auto_ram_budget(strata::platform::total_physical_memory());
        }
        if (o.vram_budget_gb >= 0.0) eopt.vram_cap_bytes = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
        std::string how = "expert id order";
        if (o.expert_order != "id" && !expert_hot_order(f, eopt.order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
        if (!el_experts.init(f, model, eopt, err)) { std::fprintf(stderr, "elastic experts: %s\n", err.c_str()); return 1; }
        kv_el.set_source(&el_experts);
        for (auto& k : kv_els) k->set_source(&el_experts);
        if (model.stager) eng.set_graphs(false);   // the SSD tier syncs the stream at every MoE layer
        std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB (elastic)\n", model.experts_vram, model.expert_vram_bytes / 1073741824.0,
                    model.experts_host, model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
        std::printf("%s\n%s\n", kv_el.report().c_str(), el_experts.report().c_str());
    } else {
        ExpertPlan plan;
        plan.vram_budget = freeb > reserve_bytes ? freeb - reserve_bytes : 0;
        if (o.vram_budget_gb >= 0.0) plan.vram_budget = static_cast<uint64_t>(o.vram_budget_gb * 1073741824.0);
        plan.vram_frac = o.expert_frac;
        std::string how = "expert id order";
        if (o.expert_order != "id" && !expert_hot_order(f, plan.order, how)) { std::fprintf(stderr, "expert order: %s\n", how.c_str()); return 1; }
        if (!model.load_experts(f, plan, err)) { std::fprintf(stderr, "load experts: %s\n", err.c_str()); return 1; }
        std::printf("experts: %d in VRAM (%.2f GiB), %d in pinned host memory (%.2f GiB), ranked by %s; card free before %.2f GiB\n", model.experts_vram, model.expert_vram_bytes / 1073741824.0,
                    model.experts_host, model.expert_host_bytes / 1073741824.0, how.c_str(), freeb / 1073741824.0);
    }
    if (!strata::platform::env_flag("STRATA_Q4_NO_PACK") && model.experts_host == 0 && !model.build_packed_s8(reserve_bytes, err)) { std::fprintf(stderr, "pack: %s\n", err.c_str()); return 1; }
    std::printf("%s, packed S8 copies %.2f GiB%s\n", model.report().c_str(), model.packed_bytes / 1073741824.0, model.h_embed ? ", embed_tokens on the host" : "");

    // ---- the PLE (engram) table: RAM before the drive.  The experts took their share of the RAM budget first (they are read hundreds of times a token, the table 16 rows); when the table fits what is
    // left it is locked in RAM, otherwise its rows are read from the drive (4 KiB direct reads with a row cache).
    if (!o.ple.empty() && o.ple_io != "direct") {
        const uint64_t phys = strata::platform::total_physical_memory();
        const uint64_t cap = o.ram_budget_mib > 0 ? static_cast<uint64_t>(o.ram_budget_mib) << 20 : auto_ram_budget(phys);
        const uint64_t pinned = el_mode == 1 ? el_experts.pinned_bytes() : model.expert_host_bytes;
        const uint64_t room = cap > pinned ? cap - pinned : 0;
        const uint64_t need = ple.table_bytes();
        if (o.ple_io == "ram" || o.ple_io == "mmap" || (cap > 0 && room >= (1ull << 30) && need <= room - (1ull << 30))) {
            strata::kernels::PleIoOptions rio;
            rio.mode = strata::kernels::PleIo::Mmap;
            rio.lock = o.ple_io != "mmap";   // mmap: mapped, not locked (the OS file cache holds the pages as far as the RAM allows)
            ple.close();
            std::string perr;
            if (ple.open(o.ple, perr, rio) && (ple.locked() || o.ple_io == "mmap")) {
                std::printf("PLE table: %s in RAM (%.1f GiB; RAM budget %.1f GiB, experts pinned %.1f GiB)\n", ple.locked() ? "locked" : "mapped", need / 1073741824.0, cap / 1073741824.0, pinned / 1073741824.0);
            } else {
                std::fprintf(stderr, "PLE table: the lock in RAM failed (%s): reading rows from the drive\n", perr.c_str());
                ple.close();
                strata::kernels::PleIoOptions dio;
                if (ple_row_cache >= 0) dio.cache_rows = static_cast<uint64_t>(ple_row_cache);
                if (!ple.open(o.ple, err, dio)) { std::fprintf(stderr, "PLE open: %s\n", err.c_str()); return 1; }
            }
        } else {
            const uint64_t eff_cache = ple_row_cache >= 0 ? static_cast<uint64_t>(ple_row_cache) : strata::kernels::PleIoOptions{}.cache_rows;
            std::printf("PLE table: stays on the drive (%.1f GiB needs more than the %.1f GiB of the RAM budget left after the experts; row cache %llu rows)\n",
                        need / 1073741824.0, room / 1073741824.0, static_cast<unsigned long long>(eff_cache));
        }
    }

    const int V = model.cfg.V;
    Q4Mtp mtp;
    const bool use_mtp = !o.mtp.empty();
    if (use_mtp) {
        Q4File mf;
        if (!mf.open(o.mtp, err)) { std::fprintf(stderr, "MTP open: %s\n", err.c_str()); return 1; }
        if (!mtp.load(mf, o.device, err)) { std::fprintf(stderr, "MTP load: %s\n", err.c_str()); return 1; }
        if (!mtp.init(model, eo, eng.stream(), err)) { std::fprintf(stderr, "MTP init: %s\n", err.c_str()); return 1; }
        mtp.profile = eo.profile;
        mtp.set_head_rows(o.mtp_vocab);
        if (o.mtp_tail > 0 && !mtp.set_tail(o.mtp_tail, err)) { std::fprintf(stderr, "MTP tail: %s\n", err.c_str()); return 1; }
        if (o.mtp_screen && !mtp.load_screen(f, err)) { std::fprintf(stderr, "MTP screen: %s\n", err.c_str()); return 1; }
        std::printf("%s\n", mtp.report().c_str());
    }
    if (!o.bench_win.empty()) {   // --bench-window N1,N2,..  [--reps R]: the cost of a graph verify window of N tokens (the greedy continuation of the first prompt, all accepted), in ms per window
        std::vector<int> ids = parse_ids(o.ids_csv);
        if (ids.empty() && !o.prompts.empty()) { std::ifstream pf(o.prompts); std::string line; if (std::getline(pf, line)) ids = parse_ids(line); }
        if (ids.empty()) { std::fprintf(stderr, "--bench-window needs --ids or --prompts\n"); return 2; }
        std::vector<int> ns = parse_ids(o.bench_win);
        const int reps = std::max(1, o.reps);
        int maxn = 2;
        for (int n : ns) maxn = std::max(maxn, n);
        const int G = (reps + 3) * maxn + 8;
        auto prefill = [&](int& cur) -> bool {
            eng.reset();
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) return false;
                done += n;
            }
            return true;
        };
        int cur = -1;
        if (!prefill(cur)) { std::fprintf(stderr, "bench prefill: %s\n", err.c_str()); return 1; }
        std::vector<int> g;
        g.reserve(static_cast<size_t>(G));
        g.push_back(cur);
        for (int i = 1; i < G; ++i) {
            int nxt = -1;
            if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "bench forward: %s\n", err.c_str()); return 1; }
            cur = nxt;
            g.push_back(cur);
        }
        {   // plain decode time of the same tokens, for the ratio
            if (!prefill(cur)) return 1;
            const auto t0 = std::chrono::steady_clock::now();
            int nxt = -1;
            for (int i = 0; i < 64; ++i) { if (!eng.forward(&cur, 1, 1, nullptr, err, &nxt)) return 1; cur = nxt; }
            std::printf("bench: plain decode step %.3f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 64.0);
        }
        for (int n : ns) {
            if (n < 2 || n > 16 || !eng.window_ok(n)) { std::printf("bench: window N=%d not available\n", n); continue; }
            if (!prefill(cur)) return 1;
            size_t at = 0;   // g[at] is the token the next window starts with
            double tot = 0;
            int timed = 0, full = 0;
            for (int r = 0; r < reps + 2; ++r) {
                if (at + n >= g.size()) break;
                const auto t0 = std::chrono::steady_clock::now();
                if (!eng.spec_launch(g.data() + at, n, err)) { std::fprintf(stderr, "bench window: %s\n", err.c_str()); return 1; }
                cudaStreamSynchronize(eng.stream());
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int keep = 0;
                cudaMemcpyAsync(&keep, eng.spec_dev().keep, sizeof(int), cudaMemcpyDeviceToHost, eng.stream());
                cudaStreamSynchronize(eng.stream());
                eng.spec_finish(keep);
                at += static_cast<size_t>(std::max(1, keep));
                if (r >= 2) { tot += ms; ++timed; full += keep == n; }
            }
            std::printf("bench: window N=%d: %.3f ms per window over %d windows (%d fully accepted)\n", n, timed ? tot / timed : 0.0, timed, full);
        }
        return 0;
    }
    if (o.serve) {
        ServeCfg sc;
        sc.max_ctx = o.max_ctx;
        sc.loop_passes = eo.loop_passes;
        sc.chunk = o.max_tokens;
        sc.layers = model.cfg.n_layers;
        sc.vocab = V;
        sc.vram_ranks = model.experts_vram / std::max(1, model.cfg.n_layers);   // per layer on average (Mode A: all 256)
        sc.host_ranks = model.experts_host / std::max(1, model.cfg.n_layers);
        sc.tier = model.experts_host ? "B" : "A";
        {   // expected expert bytes the kernels read from pinned host memory per decoded token: top_k experts x layers x (host share) x mean slab
            const double share = model.expert_bytes ? static_cast<double>(model.expert_host_bytes) / static_cast<double>(model.expert_bytes) : 0.0;
            const double mean_slab = model.expert_bytes ? static_cast<double>(model.expert_bytes) / (static_cast<double>(model.cfg.n_layers) * model.cfg.n_exp) : 0.0;
            sc.h2d_mb_per_tok = share * model.cfg.top_k * model.cfg.n_layers * mean_slab / 1048576.0;
            char xb[160];
            std::snprintf(xb, sizeof xb, " vram_experts=%d host_experts=%d embed_host=%d", model.experts_vram, model.experts_host, model.h_embed ? 1 : 0);
            sc.extra_info = xb;
        }
        if (!o.eos_csv.empty()) sc.eos = parse_ids(o.eos_csv);
        sc.model_base = path_basename(o.model);
        for (char& ch : sc.model_base) if (ch == ' ') ch = '_';
        if (use_mtp) {
            const float eff_mtp_tau = o.mtp_conf > 0.0f ? o.mtp_conf : static_cast<float>(strata::core::FormatAgnosticOptConfig::from_env().mtp_cum_p);
            sc.mtp = &mtp; sc.spec_k = std::min(8, std::max(1, o.spec)); sc.lookup.min_match = o.lookup; sc.lookup.max_t = o.lookup_max_t; sc.lookup.digit0 = o.num_digit0; sc.lookup.cons_single = o.lookup_cons; sc.lookup.mtp_tau = eff_mtp_tau; if (eff_mtp_tau > 0.0f) sc.lookup.max_t = std::max(sc.lookup.max_t, sc.spec_k + 1);
        }
        sc.slots = eng.slots();
        sc.n_embd = model.cfg.D;
        if (vision_on && eng.mm_enabled()) sc.vision = &vision;
        // After an "ERR ..." line the serve loop returns 1, but the reader thread of LineInput is still blocked in getline(std::cin) on the Control's open pipe and holds the stdin lock; the libc exit() that
        // follows a return from main takes that lock and never returns (glibc: the process sits in futex_wait for ever, GPU idle, no exit code).  Leave at once instead; the OS frees the card.
        const int serve_rc = sc.slots > 1 ? q4_serve_batch(eng, sc) : q4_serve(eng, sc);   // --parallel N: continuous batching (q4_serve_batch.hpp)
        if (serve_rc != 0) {
            std::fflush(stdout);
            std::fflush(stderr);
            if (serve_detail::g_out) std::fflush(serve_detail::g_out);
            std::_Exit(serve_rc);
        }
        return serve_rc;
    }
    if (o.par_test && !o.prompts.empty()) {   // --parallel P --par-test --prompts FILE --gen N: lone runs against the batch slots
        std::vector<std::vector<int>> pl;
        std::ifstream pf(o.prompts);
        if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.prompts.c_str()); return 1; }
        std::string ln;
        while (std::getline(pf, ln)) { std::vector<int> v = parse_ids(ln); if (!v.empty()) pl.push_back(std::move(v)); }
        return par_selftest(eng, pl, o.gen, o.max_tokens);
    }
    if (!o.ids_csv.empty() || !o.prompts.empty()) {
        std::vector<std::vector<int>> plist;
        if (!o.ids_csv.empty()) plist.push_back(parse_ids(o.ids_csv));
        if (!o.prompts.empty()) {
            std::ifstream pf(o.prompts);
            if (!pf) { std::fprintf(stderr, "cannot read %s\n", o.prompts.c_str()); return 1; }
            std::string line;
            while (std::getline(pf, line)) {
                std::vector<int> v = parse_ids(line);
                if (!v.empty()) plist.push_back(std::move(v));
            }
        }
        int n_same = 0, n_run = 0;
        double sum_plain_ms = 0, sum_spec_ms = 0;
        long plain_toks = 0, spec_toks = 0;
        SpecStats tot;
        tot.K = o.spec;
        std::vector<int> out, sout;
        out.reserve(static_cast<size_t>(std::max(0, o.gen)));
        if (use_mtp) sout.reserve(static_cast<size_t>(std::max(0, o.gen)));
        for (size_t pi = 0; pi < plist.size(); ++pi) {
            const std::vector<int>& ids = plist[pi];
            out.clear();
            sout.clear();
            // plain greedy (device argmax, CUDA-graph decode)
            eng.reset();
            auto t0 = std::chrono::steady_clock::now();
            int cur = -1;
            size_t done = 0;
            while (done < ids.size()) {
                const int n = static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done));
                const bool last = done + n == ids.size();
                if (!last) eng.hint_next(ids.data() + done + n, static_cast<int>(std::min<size_t>(o.max_tokens, ids.size() - done - n)));
                if (!eng.forward(ids.data() + done, n, last ? 1 : 0, nullptr, err, last ? &cur : nullptr)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                done += n;
            }
            const double pf = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (eo.profile) eng.profile_report(true);
            auto t1 = std::chrono::steady_clock::now();
            for (int g = 0; g < o.gen; ++g) {
                out.push_back(cur);
                int nxt = -1;   // not &cur: forward() reads ids[] after it has written argmax_out
                if (g + 1 < o.gen && !eng.forward(&cur, 1, 1, nullptr, err, &nxt)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                cur = nxt;
            }
            const double dg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
            const int plain_steps = std::max(0, o.gen - 1);
            std::printf("prompt %zu (%zu tokens): prefill %.2f s; plain decode %d tokens %.2f s (%.2f tok/s)\n", pi, ids.size(), pf, o.gen, dg, plain_steps / std::max(1e-9, dg));
            if (plist.size() == 1 && !use_mtp) {
                std::printf("ids:");
                for (int t : out) std::printf(" %d", t);
                std::printf("\n");
                if (eo.profile) std::printf("decode profile:\n%s", eng.profile_report(true).c_str());
            }
            if (!use_mtp) continue;
            SpecStats st;
            if (eo.profile) eng.profile_report(true);
            auto t2 = std::chrono::steady_clock::now();
            const bool sampled = o.temp > 0.0f || o.spec_host;
            if (sampled) {
                SpecSampling sp;
                sp.temperature = o.temp; sp.top_p = o.top_p; sp.top_k = o.top_k; sp.seed = o.seed;
                if (!spec_generate_sampled(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sp, sout, st, err)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            } else if (!spec_generate_greedy(eng, mtp, ids.data(), static_cast<int>(ids.size()), o.gen, o.spec, sout, st, err, !o.spec_eager)) { std::fprintf(stderr, "spec: %s\n", err.c_str()); return 1; }
            const double sp = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count() - st.total_ms / 1000.0;
            size_t first_diff = 0;
            while (first_diff < out.size() && first_diff < sout.size() && out[first_diff] == sout[first_diff]) ++first_diff;
            if (eo.profile) std::printf("MTP profile:\n%s", mtp.profile_report(true).c_str());
            if (eo.profile) std::printf("spec profile (prefill chunks + verify windows):\n%s", eng.profile_report(true).c_str());
            const bool same = out == sout;
            const long spec_steps = std::max<long>(0, st.emitted - 1);
            std::printf("  spec K=%d: %ld tokens, %ld rounds (%.2f tok/round), decode %.2f s (%.2f tok/s; verify %.1f ms/round, mtp %.1f ms/round, launch %.1f ms/round), prefill+mtp %.2f s -> %s",
                        o.spec, st.emitted, st.rounds, st.rounds ? static_cast<double>(spec_steps) / st.rounds : 0.0, st.total_ms / 1000.0, spec_steps / std::max(1e-9, st.total_ms / 1000.0),
                        st.rounds ? st.verify_ms / st.rounds : 0.0, st.rounds ? st.mtp_ms / st.rounds : 0.0, st.rounds ? st.launch_ms / st.rounds : 0.0, sp, same ? "IDENTICAL" : "DIFFERENT");
            if (!same) std::printf(" (first difference at token %zu: plain %d, spec %d)", first_diff, first_diff < out.size() ? out[first_diff] : -1, first_diff < sout.size() ? sout[first_diff] : -1);
            std::printf("\n  acceptance per step:");
            for (int j = 0; j < o.spec; ++j) std::printf(" step%d %.3f (%ld/%ld)", j + 1, st.tried[j] ? double(st.accepted[j]) / st.tried[j] : 0.0, st.accepted[j], st.tried[j]);
            std::printf("\n");
            if (plist.size() == 1) {
                std::printf("ids:");
                for (int t : sout) std::printf(" %d", t);
                std::printf("\n");
            }
            ++n_run;
            n_same += same;
            sum_plain_ms += dg * 1000.0;
            plain_toks += plain_steps;
            sum_spec_ms += st.total_ms;
            spec_toks += spec_steps;
            for (int j = 0; j < 4; ++j) { tot.accepted[j] += st.accepted[j]; tot.tried[j] += st.tried[j]; }
            tot.rounds += st.rounds;
            tot.emitted += spec_steps;
            std::fflush(stdout);
        }
        if (use_mtp) {
            std::printf("SUMMARY: %d / %d prompts identical; plain %.2f tok/s, spec K=%d %.2f tok/s (x%.2f); %.2f tokens/round; acceptance per step:", n_same, n_run, plain_toks / std::max(1e-9, sum_plain_ms / 1000.0),
                        o.spec, spec_toks / std::max(1e-9, sum_spec_ms / 1000.0), (spec_toks / std::max(1e-9, sum_spec_ms)) / (plain_toks / std::max(1e-9, sum_plain_ms)),
                        tot.rounds ? double(tot.emitted) / tot.rounds : 0.0);
            for (int j = 0; j < o.spec; ++j) std::printf(" step%d %.3f", j + 1, tot.tried[j] ? double(tot.accepted[j]) / tot.tried[j] : 0.0);
            std::printf("\n");
        }
        return n_same == n_run ? 0 : 3;
    }

    if (!o.jobs.empty()) {
        std::ifstream jf(o.jobs);
        if (!jf) { std::fprintf(stderr, "cannot read %s\n", o.jobs.c_str()); return 1; }
        if (eng.slots() > 1) {   // --jobs with --parallel N: the same teacher-forced golden through the batch slots (N probes at a time: each probe's continuation is fed one token per batched decode step)
            struct JobB { std::string id; std::vector<int> ids; int co = 0, rows = 160; };
            std::vector<JobB> all;
            std::string ln;
            while (std::getline(jf, ln)) {
                if (ln.find_first_not_of(" \t\r\n") == std::string::npos) continue;
                strata::ling32::json::JVal j = strata::ling32::json::json_parse(ln);
                JobB jb;
                jb.id = j.at("id").str();
                for (const auto& v : j.at("full_ids").a) jb.ids.push_back(static_cast<int>(v.i()));
                jb.co = static_cast<int>(j.at("cont_offset").i());
                jb.rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
                if (jb.co < 0 || jb.rows <= 0 || jb.co + jb.rows > static_cast<int>(jb.ids.size()) - 1) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", jb.id.c_str()); return 1; }
                all.push_back(std::move(jb));
            }
            const int K = std::min(o.top, V), S = eng.slots();
            int n_jobs = 0;
            std::vector<int> slots_v, toks_v;
            slots_v.reserve(static_cast<size_t>(S));
            toks_v.reserve(static_cast<size_t>(S));
            std::vector<float> lgb;
            for (size_t g0 = 0; g0 < all.size(); g0 += S) {
                const size_t g1 = std::min(all.size(), g0 + static_cast<size_t>(S));
                const int G = static_cast<int>(g1 - g0);
                std::vector<std::vector<int32_t>> tid(G);
                std::vector<std::vector<float>> tlg(G), tlse(G);
                std::vector<char> nan(G, 0);
                int maxrows = 0;
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    tid[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlg[i].resize(static_cast<size_t>(jb.rows) * K);
                    tlse[i].resize(jb.rows);
                    maxrows = std::max(maxrows, jb.rows);
                    eng.select_slot(i);
                    eng.reset();
                    for (int a = 0; a < jb.co;) {   // the prompt: ordinary prefill chunks
                        const int n = std::min(o.max_tokens, jb.co - a);
                        if (!eng.forward(jb.ids.data() + a, n, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                        a += n;
                    }
                }
                eng.select_slot(0);
                for (int r = 0; r < maxrows; ++r) {
                    slots_v.clear();
                    toks_v.clear();
                    for (int i = 0; i < G; ++i) if (r < all[g0 + i].rows) { slots_v.push_back(i); toks_v.push_back(all[g0 + i].ids[all[g0 + i].co + r]); }
                    if (!eng.forward_batch(slots_v.data(), toks_v.data(), static_cast<int>(slots_v.size()), &lgb, err)) { std::fprintf(stderr, "forward_batch: %s\n", err.c_str()); return 1; }
                    for (size_t q = 0; q < slots_v.size(); ++q) {
                        const int i = slots_v[q];
                        const float* l = lgb.data() + q * static_cast<size_t>(V);
                        for (int x = 0; x < V && !nan[i]; ++x) if (!std::isfinite(l[x])) nan[i] = 1;
                        topk_row(l, V, K, tid[i].data() + static_cast<size_t>(r) * K, tlg[i].data() + static_cast<size_t>(r) * K, tlse[i][r]);
                    }
                }
                for (int i = 0; i < G; ++i) {
                    const JobB& jb = all[g0 + i];
                    if (!o.out.empty()) write_tf_job_outputs(o.out + "/" + jb.id, jb.rows, K, tid[i], tlg[i], tlse[i], nan[i] != 0);
                    ++n_jobs;
                }
                std::printf("jobs %zu..%zu done through %d batch slots\n", g0, g1 - 1, S);
                std::fflush(stdout);
            }
            std::printf("%d jobs done (batched)\n", n_jobs);
            return 0;
        }
        std::string line;
        int n_jobs = 0;
        const int K = std::min(o.top, V);
        std::vector<int> ids;
        std::vector<int32_t> top_ids;
        std::vector<float> top_lg, lse, lg, r39;
        while (std::getline(jf, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            strata::ling32::json::JVal j = strata::ling32::json::json_parse(line);
            const std::string id = j.at("id").str();
            const auto& full_ids_a = j.at("full_ids").a;
            ids.clear();
            ids.reserve(full_ids_a.size());
            for (const auto& v : full_ids_a) ids.push_back(static_cast<int>(v.i()));
            const int co = static_cast<int>(j.at("cont_offset").i());
            const int rows = j.get("rows") ? static_cast<int>(j.at("rows").i()) : 160;
            const int P = static_cast<int>(ids.size());
            if (co < 0 || rows <= 0 || co + rows > P - 1 || rows > eo.max_tokens) { std::fprintf(stderr, "job %s: bad cont_offset / rows\n", id.c_str()); return 1; }
            const auto t0 = std::chrono::steady_clock::now();
            double fwd_ms = 0;   // engine time of the prefill chunks (without the host top-k of the logits)
            eng.reset();
            top_ids.resize(static_cast<size_t>(rows) * K);
            top_lg.resize(static_cast<size_t>(rows) * K);
            lse.resize(static_cast<size_t>(rows));
            lg.clear();
            bool nan = false;
            int a = 0;
            while (a < P - 1) {
                const int n = std::min(o.max_tokens, P - 1 - a);
                const int b = a + n;
                // rows needed inside [a, b): positions co .. co+rows-1
                const int lo_p = std::max(a, co), hi_p = std::min(b, co + rows);
                const int nl = hi_p > lo_p ? hi_p - lo_p : 0;
                if (nl && hi_p != b) { std::fprintf(stderr, "job %s: internal chunking error\n", id.c_str()); return 1; }
                if (b < P - 1) eng.hint_next(ids.data() + b, std::min(o.max_tokens, P - 1 - b));
                if (!eng.forward(ids.data() + a, n, nl, nl ? &lg : nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
                fwd_ms += eng.last_forward_ms;
                for (int r = 0; r < nl; ++r) {
                    const int row = lo_p - co + r;
                    const float* l = lg.data() + static_cast<size_t>(r) * V;
                    for (int i = 0; i < V && !nan; ++i) if (!std::isfinite(l[i])) nan = true;
                    topk_row(l, V, K, top_ids.data() + static_cast<size_t>(row) * K, top_lg.data() + static_cast<size_t>(row) * K, lse[row]);
                }
                a = b;
            }
            // the last position alone (R39 streams)
            if (!eng.forward(ids.data() + (P - 1), 1, 0, nullptr, err)) { std::fprintf(stderr, "forward: %s\n", err.c_str()); return 1; }
            r39.clear();
            eng.last_streams(r39, 1, err);
            if (!o.out.empty()) write_tf_job_outputs(o.out + "/" + id, rows, K, top_ids, top_lg, lse, nan, &r39);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("job %s: %d tokens, %.1f s (%.0f tok/s), engine %.2f s (%.0f tok/s)%s\n", id.c_str(), P, s, P / std::max(1e-9, s), fwd_ms * 1e-3, P / std::max(1e-9, fwd_ms * 1e-3), nan ? " NAN" : "");
            if (eo.profile) std::printf("profile (ms per forward call, %d-token chunks):\n%s", eo.max_tokens, eng.profile_report(true).c_str());
            std::fflush(stdout);
            ++n_jobs;
        }
        std::printf("%d jobs done\n", n_jobs);
        return 0;
    }
    std::fprintf(stderr, "nothing to do: give --ids or --jobs\n");
    return 2;
}
