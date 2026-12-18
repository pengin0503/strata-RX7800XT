// src/q4lite/q4_main_cli.inl - CLI options, argument parser, and standalone helpers for q4_main.cpp.
namespace {
struct Opts {
    std::string model, ple, ids_csv, ids_file, jobs, out, capture_dir, mtp, prompts;
    float temp = 0.0f, top_p = 1.0f; int top_k = 64; uint64_t seed = 0; bool mtp_screen = false;
    int mtp_vocab = 65536;
    int lookup_cons = 0;                // --lookup-cons N: consensus lookup (needs --lookup), a single occurrence needs an N-token match
    float mtp_conf = 0.0f;              // --mtp-conf TAU: windows keep the MTP drafts while the product of the head's top-1 probabilities is >= TAU
    int mtp_tail = 0;                   // --mtp-tail T: drafter refresh of the last T kept rows only
    int lookup = 0, lookup_max_t = 16, num_digit0 = -1;   // --lookup N (suffix lookup min match, 0 = off), --lookup-max-t T, --num-draft DIGIT0 (numeric progression drafter)
    std::string loop_file, loop_coda = "auto";   // the owner's Loop (--loop N --loop-file PATH [--loop-coda auto|universal|compact]); auto: compact on the Compact tier, universal otherwise
    int loop_passes = 0;
    // pictures (q4_vision.hpp): --vision Vision.strata; the weights go to the card at the first picture (a picture that does not fit is read by the CPU encoder)
    std::string vision, vision_device = "auto", encode_image;   // --vision FILE, --vision-device auto|gpu|cpu, --encode-image PICTURE --out FILE (SVE1 record, the reader's own output: the gate against strata-vision)
    long long vision_max_pixels = 0;    // --vision-max-pixels N (the default budget is 1024 picture tokens = 1,048,576 pixels)
    double vision_idle = 0.0;           // --vision-idle S: free the card's copy after S idle seconds (0: keep)
    long long vision_reserve_mib = -1;  // --vision-reserve-mib N: VRAM kept free of experts for the picture reader (-1: its weights + one 1024-token picture)
    bool features = false;              // --features: one line of what this build can do (the Control asks before it passes --vision)
#if defined(STRATA_USE_HIP)
    int gen = 0, max_tokens = 1024, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;   // HIP (RX 7800 XT gfx1101): 1024-token prompt chunks
#else
    int gen = 0, max_tokens = 256, max_ctx = 8192, device = 0, top = 256, spec = 2, kv_format = 0;
#endif
    bool chunk_set = false;   // --chunk / --max-tokens given: the card-size default below does not apply
    bool spec_host = false, spec_eager = false, info = false, version = false, capture = false, nan_check = true, profile = false;
    // --serve (q4_serve.hpp) and the flags of features that are not built yet (accepted, ignored, noted on stderr)
    bool serve = false;
    std::string eos_csv, bench_win;
    int reps = 20;
    std::vector<std::string> ignored;   // "--flag [value]" words that were accepted and ignored
    // the 12 GB fit (q4_tier.hpp)
    double vram_budget_gb = -1.0;       // --vram-budget GB: VRAM for the routed experts (default: what is left on the card minus the reserve)
    double expert_frac = -1.0;          // --expert-frac F: measurement, F of the expert bytes in VRAM
    uint64_t vram_reserve_mb = 640;     // --vram-reserve MB
    int parallel = 1;                   // --parallel N (--batch / --slots): batch slots
    bool par_test = false;
    int embed_host = -1;                // --embed-host on|off|auto
    std::string expert_order = "strp";  // --expert-order strp|id
    // Q4-ELASTIC (q4_elastic.hpp): experts in a virtual range (the card holds a prefix, the rest is pinned RAM) and KV pools that grow from the coldest experts' chunks
    int elastic = -1;                   // --elastic on|kv|off|auto (default auto: on when the driver has virtual memory; kv: only the KV pools are elastic, chunks from the driver)
    int vram_cap_mib = 0;               // --vram-cap-mib N: tests: an emulated card of N MiB (a ballast holds the rest)
    bool kv_init_set = false;
    int kv_init_cells = 8192;           // --kv-init-cells N: KV cells mapped at start with --elastic
    int ring_slots = 0;                 // --ring-slots N: slots of the SSD tier's pinned ring (default 1024)
    std::string ple_io = "auto";         // --ple-io auto|direct|ram|mmap: the PLE (engram) table. auto: locked in RAM when it fits the RAM left after the experts, else read from the drive; direct: always the drive; ram: always RAM
    int64_t ple_row_cache = -1;          // --ple-row-cache N (env STRATA_Q4_PLE_ROW_CACHE): bounded Q8_0/PLE row cache in rows (-1: PleIoOptions default 1<<20; 0 disables)
    long long test_pin_limit_mib = 0;   // --test-pin-limit-mib N: test hook, a pinned request above N MiB fails (the fail-soft shrink of the RAM tier)
    int usage_swaps = 64;               // --usage-swaps N: swaps per round of the runtime expert usage tracking (0 = off)
    std::string usage_profile = "auto"; // --usage-profile PATH|auto|off: the per-user profile of the experts the runs really used (auto: STRATA_HOME/q4lite-usage/<model file>.bin)
    long long ram_budget_mib = -1;      // --ram-budget-mib N: pinned RAM the expert tier may hold; the coldest experts beyond it are read from the model file (the SSD tier). -1 auto: physical RAM less --ram-reserve-mib (2 GiB); 0: no limit
};

// flags the app / Control pass that this build does not use yet: value = how many arguments follow (Q4-APP's table ENGINE_FILE_FLAGS and the generic server flags)
int ignored_flag_arity(const std::string& a) {
    static const struct { const char* f; int n; } tab[] = {
        {"--loop", 1}, {"--loop-file", 1}, {"--loop-adapter", 1}, {"--loop-passes", 1}, {"--loop-coda", 1}, {"--loop-direct-t1", 0},
        {"--spec-min-p", 1}, {"--conversation-cache-mib", 1}, {"--threads", 1},   // (--ple-io is a real flag since strp; --batch is --parallel's alias)
        {"--logits-rows", 1}, {"--kv-init", 1}, {"--tail-role-token", 1}, {"--session-save-reclaim", 0}, {"--no-mmap", 0}, {"--ple-ram", 0}};
    for (const auto& t : tab) if (a == t.f) return t.n;
    return -1;
}

// ids separated by commas and / or whitespace
std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    v.reserve(s.size() / 4 + 1);
    const char* const base = s.c_str();
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && (base[i] == ',' || base[i] == ' ' || (base[i] >= 9 && base[i] <= 13))) ++i;
        if (i >= n) break;
        char* e = nullptr;
        const long x = std::strtol(base + i, &e, 10);
        if (e == base + i) break;
        v.push_back(static_cast<int>(x));
        i = static_cast<size_t>(e - base);
    }
    return v;
}

// The RAM the engine may pin for experts and the PLE table: the physical RAM less what the system keeps.  The owner's rule (12-04) is RAM before the drive: the reserve is 2 GiB, or what the app asks for
// with --ram-reserve-mib (20 % of the RAM when the user picks "leave room for my work"); 0 (no limit) only when the RAM is unknown.
uint64_t g_ram_reserve_mib = 2048;
uint64_t auto_ram_budget(uint64_t phys) {
    if (phys == 0) return 0;
    const uint64_t reserve = g_ram_reserve_mib << 20;
    return phys > reserve + (1ull << 30) ? phys - reserve : (1ull << 30);
}

int64_t resolve_ple_row_cache(int64_t cli_rows) {
    if (cli_rows >= 0) return cli_rows;
    if (const char* env = std::getenv("STRATA_Q4_PLE_ROW_CACHE"); env != nullptr && env[0] != '\0') {
        char* endp = nullptr;
        const long long n = std::strtoll(env, &endp, 10);
        if (endp != env && *endp == '\0' && n >= 0) return static_cast<int64_t>(n);
    }
    return -1;
}

bool parse_args(int argc, char** argv, Opts& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--model" || a == "--native") o.model = next();
        else if (a == "--ple-gguf") o.ple = next();
        else if (a == "--serve") o.serve = true;
        else if (a == "--chunk") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--max-context") o.max_ctx = std::atoi(next());
        else if (a == "--gpu") o.device = std::atoi(next());
        else if (a == "--eos") o.eos_csv = next();
        else if (a == "--vram-budget") o.vram_budget_gb = std::atof(next());
        else if (a == "--expert-frac") o.expert_frac = std::atof(next());
        else if (a == "--vram-reserve" || a == "--vram-reserve-mib") o.vram_reserve_mb = static_cast<uint64_t>(std::max<long long>(0, std::atoll(next())));
        else if (a == "--embed-host") { const std::string v = next(); o.embed_host = v == "on" ? 1 : v == "off" ? 0 : -1; }
        else if (a == "--expert-order") o.expert_order = next();
        else if (a == "--elastic") { const std::string v = next(); o.elastic = (v == "on" || v == "1") ? 1 : (v == "kv" ? 2 : (v == "off" || v == "0") ? 0 : -1); }
        else if (a == "--vram-cap-mib") o.vram_cap_mib = std::atoi(next());
        else if (a == "--kv-init-cells") { o.kv_init_cells = std::atoi(next()); o.kv_init_set = true; }
        else if (a == "--ram-budget-mib") o.ram_budget_mib = std::atoll(next());
        else if (a == "--ple-io") o.ple_io = next();
        else if (a == "--ple-row-cache") {
            const char* v = next();
            char* endp = nullptr;
            const long long n = std::strtoll(v, &endp, 10);
            if (endp == v || *endp != '\0' || n < 0) { std::fprintf(stderr, "--ple-row-cache must be a non-negative integer\n"); return false; }
            o.ple_row_cache = static_cast<int64_t>(n);
        }
        else if (a == "--usage-swaps") o.usage_swaps = std::atoi(next());
        else if (a == "--test-pin-limit-mib") o.test_pin_limit_mib = std::atoll(next());
        else if (a == "--usage-profile") o.usage_profile = next();
        else if (a == "--ram-reserve-mib") g_ram_reserve_mib = static_cast<uint64_t>(std::max<long long>(0, std::atoll(next())));
        else if (a == "--ring-slots") o.ring_slots = std::atoi(next());
        else if (a == "--parallel" || a == "--batch" || a == "--slots") o.parallel = std::atoi(next());   // batch slots (continuous batching); 1 = one request at a time
        else if (a == "--par-test") o.par_test = true;   // --prompts FILE --gen N --parallel P: the prompts alone, then in batch slots together: per-slot ids compared, aggregate tok/s
        else if (a == "--ids") o.ids_csv = next();
        else if (a == "--ids-file") o.ids_file = next();
        else if (a == "--gen") o.gen = std::atoi(next());
        else if (a == "--bench-window") o.bench_win = next();
        else if (a == "--reps") o.reps = std::atoi(next());
        else if (a == "--mtp") o.mtp = next();
        else if (a == "--spec") o.spec = std::atoi(next());
        else if (a == "--spec-eager") o.spec_eager = true;
        else if (a == "--spec-host") o.spec_host = true;   // the host-accept (sampling) cycle even for temperature 0: the test of the sampling path
        else if (a == "--mtp-vocab") o.mtp_vocab = std::atoi(next());
        else if (a == "--mtp-tail") o.mtp_tail = std::atoi(next());
        else if (a == "--mtp-conf") o.mtp_conf = static_cast<float>(std::atof(next()));
        else if (a == "--lookup-cons") o.lookup_cons = std::atoi(next());
        else if (a == "--lookup") o.lookup = std::atoi(next());
        else if (a == "--lookup-max-t") o.lookup_max_t = std::atoi(next());
        else if (a == "--num-draft") o.num_digit0 = std::atoi(next());
        else if (a == "--mtp-screen") o.mtp_screen = true;
        else if (a == "--temp") o.temp = static_cast<float>(std::atof(next()));
        else if (a == "--top-p") o.top_p = static_cast<float>(std::atof(next()));
        else if (a == "--top-k") o.top_k = std::atoi(next());
        else if (a == "--seed") o.seed = static_cast<uint64_t>(std::strtoull(next(), nullptr, 10));
        else if (a == "--prompts") o.prompts = next();
        else if (a == "--jobs") o.jobs = next();
        else if (a == "--out") o.out = next();
        else if (a == "--max-tokens") { o.max_tokens = std::atoi(next()); o.chunk_set = true; }
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next());
        else if (a == "--device") o.device = std::atoi(next());
        else if (a == "--kv") {   // fp16 | int8 | fp8 | k8v4
            const std::string v = next();
            if (v == "fp16") o.kv_format = 0; else if (v == "int8") o.kv_format = 1; else if (v == "fp8") o.kv_format = 2; else if (v == "k8v4") o.kv_format = 3; else if (v == "q4_0" || v == "q4") o.kv_format = 4;
            else { std::fprintf(stderr, "--kv must be fp16, int8, fp8, k8v4 or q4_0\n"); return false; }
        }
        else if (a == "--top") o.top = std::atoi(next());
        else if (a == "--capture-dir") { o.capture_dir = next(); o.capture = true; }
        else if (a == "--info") o.info = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--version") o.version = true;
        else if (a == "--features") o.features = true;
        else if (a == "--vision") { const char* v = (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0) ? next() : ""; o.vision = v; if (o.vision.empty()) o.ignored.push_back("--vision (no file)"); }
        else if (a == "--vision-device") o.vision_device = next();
        else if (a == "--vision-max-pixels") o.vision_max_pixels = std::atoll(next());
        else if (a == "--vision-idle") o.vision_idle = std::atof(next());
        else if (a == "--vision-reserve-mib") o.vision_reserve_mib = std::atoll(next());
        else if (a == "--encode-image") o.encode_image = next();
        else if (a == "--loop" || a == "--loop-passes") o.loop_passes = std::atoi(next());   // (--loop-passes / --loop-adapter: the names the other engines and the app use)
        else if (a == "--loop-file" || a == "--loop-adapter") o.loop_file = next();
        else if (a == "--loop-coda") o.loop_coda = next();
        else if (const int ar = ignored_flag_arity(a); ar >= 0) {
            std::string w = a;
            if (ar > 0) { w += " "; w += next(); }
            o.ignored.push_back(w);
        }
        else { std::fprintf(stderr, "strata-q4-lite: unknown option %s\n", a.c_str()); return false; }
    }
    return true;
}

void write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    if (!f) std::fprintf(stderr, "q4lite: failed to write %s\n", path.c_str());
}

// top-K (descending) + logsumexp of one logits row (zero per-row heap allocation via reusable thread_local index buffer)
void topk_row(const float* lg, int V, int K, int* ids, float* vals, float& lse) {
    static thread_local std::vector<int> idx;
    idx.resize(static_cast<size_t>(V));
    std::iota(idx.begin(), idx.end(), 0);
    const int kk = std::min(K, V);
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    for (int k = 0; k < kk; ++k) { ids[k] = idx[static_cast<size_t>(k)]; vals[k] = lg[idx[static_cast<size_t>(k)]]; }
    const float m = kk > 0 ? vals[0] : 0.0f;
    double s = 0.0;
    for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(lg[i]) - m);
    lse = static_cast<float>(m + std::log(s));
}
// --vision FILE --encode-image PICTURE --out FILE [--vision-device gpu|cpu]: the reader alone (no model, no engine): writes strata-vision's record (int32 'SVE1', n_tokens, nx, ny, n_embd, then
// float32 [n_tokens][n_embd]) so the output can be compared with `strata-vision --mmproj` on the same picture
int encode_image_mode(const Opts& o) {
    if (o.vision.empty() || o.out.empty()) { std::fprintf(stderr, "usage: strata-q4-lite --vision Vision.strata --encode-image PICTURE --out FILE [--vision-device gpu|cpu] [--vision-max-pixels N]\n"); return 2; }
    VisionOpts vo;
    vo.file = o.vision;
    vo.backend = o.vision_device;
    vo.device = o.device;
    vo.max_pixels = o.vision_max_pixels;
    Q4Vision v;
    std::string err;
    if (!v.init(vo, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    std::vector<float> rows;
    int gh = 0, gw = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!v.encode_file(o.encode_image, rows, gh, gw, err)) { std::fprintf(stderr, "vision: %s\n", err.c_str()); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const int32_t hdr[5] = {0x31455653, gh * gw, gw, gh, v.cfg().out_dim};   // nx = columns, ny = rows
    std::ofstream f(o.out, std::ios::binary);
    f.write(reinterpret_cast<const char*>(hdr), sizeof hdr);
    f.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(float)));
    if (!f) { std::fprintf(stderr, "vision: failed to write %s\n", o.out.c_str()); return 1; }
    std::printf("encoded %s: %d x %d tokens (%d), %.0f ms (%s; first call includes the weight upload)\n", o.encode_image.c_str(), gw, gh, gh * gw, ms, v.backend().c_str());
    return 0;
}
}  // namespace
