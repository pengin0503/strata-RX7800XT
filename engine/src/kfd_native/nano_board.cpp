// SPDX-License-Identifier: LGPL-3.0-or-later
// Diagnostic only. Run the same expert once on each board against the same input.
#include "nano_board.hpp"
#include "kfd_nemochonk.hpp"
#include "nano_expert.hpp"
#include "kfd_hsaco_registry.hpp"

#include <bit>
#include <charconv>
#include <csignal>
#include <type_traits>
#include <dlfcn.h>
#include <iostream>
#include <memory>

namespace {
using namespace strata::kfd;
using namespace strata::kfd::nano;

struct Options {
    std::string model, hsaco, cubin;
    uint32_t block{}, expert{};
    bool top10{};
};

Options parse(int argc, char** argv) {
    const std::string usage = std::string("Usage: ") + argv[0] +
        " --model MODEL.gguf --block 3 --expert 0|top10 --hsaco nano_expert.hsaco --cubin nano_expert.cubin";
    if (argc != 11) throw std::runtime_error(usage);
    auto index = [&](std::string_view s, uint32_t limit) {
        uint32_t n{};
        const auto end = s.data() + s.size();
        const auto [p, ec] = std::from_chars(s.data(), end, n);
        if (ec != std::errc{} || p != end || n >= limit)
            throw std::runtime_error("Invalid index: " + std::string(s));
        return n;
    };
    Options o;
    unsigned seen = 0;
    for (int i = 1; i < argc; i += 2) {
        std::string_view key = argv[i], value = argv[i+1];
        if (value.empty()) throw std::runtime_error(usage);
        if (key == "--model") { o.model = value; seen |= 1; }
        else if (key == "--hsaco") { o.hsaco = value; seen |= 2; }
        else if (key == "--cubin") { o.cubin = value; seen |= 4; }
        else if (key == "--block") { o.block = index(value, 40); seen |= 8; }
        else if (key == "--expert") { o.top10 = value == "top10"; if (!o.top10) o.expert = index(value, 512); seen |= 16; }
        else throw std::runtime_error(usage);
    }
    if (seen != 31) throw std::runtime_error(usage);
    return o;
}

struct Fixture {
    std::vector<uint8_t> up, down;
    uint32_t up_type, down_type;
    Input input;
    Output expected;
};

Fixture load(const Options& o, const strata::nemochonk::GgufReader& reader) {
    auto projection = [&](bool up) {
        auto name = "blk." + std::to_string(o.block) + (up ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight");
        const auto* t = reader.find_tensor(name);
        if (!t) throw std::runtime_error("Missing " + name);
        const auto r = expert_range(*t, o.expert, up);
        if (r.bytes != 12288ull * block_bytes(r.type))
            throw std::runtime_error("Unsupported kernel layout for " + name + " type=" + std::to_string(r.type));
        return r;
    };
    const Range up = projection(true), down = projection(false);
    std::ifstream model(o.model, std::ios::binary);
    Fixture f{read_slice(model, up), read_slice(model, down), up.type, down.type, {}, {}};
    // Reproducible signed multiples of 1/128, all exactly representable in BF16.
    uint32_t seed = 1;
    for (auto& b : f.input) {
        seed = seed * 1664525u + 1013904223u;
        const float x = static_cast<float>(int(seed >> 24) - 128) / 128.f;
        b = static_cast<uint16_t>(std::bit_cast<uint32_t>(x) >> 16);
    }
    std::cout << "block=" << o.block << " expert=" << o.expert
              << " up_type=" << up.type << " up_bytes=" << up.bytes
              << " down_type=" << down.type << " down_bytes=" << down.bytes << '\n';
    Hidden hidden{};
    if (!reference({f.up.data(), f.input.data(), hidden.data(), up.type, 0},
                   {f.down.data(), hidden.data(), f.expected.data(), down.type, 0}))
        throw std::runtime_error("Unsupported expert type or invalid reference input");
    if (compare(f.expected, f.expected).errors)
        throw std::runtime_error("Nonfinite host reference");
    if (std::ranges::all_of(f.expected, [](float v) { return v == 0; }))
        throw std::runtime_error("All-zero reference, check for missing or sparse expert data");
    return f;
}

template<class T>
T checked(Result<T> result) {
    if (!result) throw std::runtime_error("KFD: " + result.error().message);
    return std::move(result).value();
}

struct RxResources {
    KfdDriver& driver;
    HsacoRegistry registry{};
    KernargArena arena{};
    KfdQueue queue{};
    std::vector<KfdBuffer> buffers{};

    ~RxResources() {
        driver.destroy_queue(queue);
        for (auto& b : buffers) driver.free_buffer(b);
        arena.destroy(driver);
        registry.destroy(driver);
    }

    KfdBuffer upload(const void* src, size_t size, bool executable = false) {
        buffers.push_back(checked(driver.alloc_buffer(MemoryDomain::GttCoherent, size, true,
                                                     abi::kGpuPageSize, executable)));
        const auto b = buffers.back();
        if (src) std::memcpy(b.host_ptr, src, size);
        else std::memset(b.host_ptr, 0, size);
        return b;
    }
};

// Poison both destinations so a missing workgroup cannot match a zero reference.
template<class T>
T poison() {
    T values;
    values.fill(std::numeric_limits<float>::quiet_NaN());
    return values;
}

Args args(uint64_t weights, uint64_t input, uint64_t output, uint32_t type) {
    return {reinterpret_cast<const uint8_t*>(weights), reinterpret_cast<const void*>(input),
            reinterpret_cast<float*>(output), type, 0};
}

using Batch = std::array<Output,10>;
using Fixtures = std::array<Fixture,10>;

Batch run_rx(const Fixtures& data, std::span<const unsigned> ranks, const std::string& hsaco) {
    auto driver = checked(KfdDriver::open());
    const auto& t = driver->topology();
    if (t.cu_count() != abi::kGfx1101CuCount)
        throw std::runtime_error("Expected RX 7800 XT with 60 CUs");
    auto pci = std::filesystem::canonical("/sys/class/drm/renderD" +
                                         std::to_string(t.drm_render_minor) + "/device");
    std::cout << "RX 7800 XT gfx1101 pci=" << pci.filename().string() << " weights=coherent-GTT\n";
    RxResources rx{*driver};
    checked(rx.registry.load_file(*driver, hsaco));
    checked(rx.arena.init(*driver, 4096));
    rx.queue = checked(driver->create_compute_queue(65536, 7));
    auto ring = rx.queue.as_compute_ring(); // preserve put_dw across all experts
    Batch results{};
    for (auto rank : ranks) {
        const auto& f = data[rank];
        rx.arena.reset();
        const auto up = rx.upload(f.up.data(), f.up.size());
        const auto down = rx.upload(f.down.data(), f.down.size());
        const auto input = rx.upload(f.input.data(), sizeof(Input));
        const auto hidden = rx.upload(poison<Hidden>().data(), sizeof(Hidden));
        auto result = poison<Output>();
        const auto output = rx.upload(result.data(), sizeof(Output));
        const auto fence = rx.upload(nullptr, 4096);
        const auto cmd = rx.upload(nullptr, 4096, true);
        pm4::StaticIB ib{static_cast<uint32_t*>(cmd.host_ptr), cmd.gpu_va, 0, 1024};
        auto emit = [&](const char* symbol, unsigned rows, Args a) {
            const auto* kernel = rx.registry.find(symbol);
            if (!kernel || kernel->symbol != symbol || !kernel->wave32 ||
                kernel->kernarg_size != sizeof(Args) || !(kernel->kernel_code_properties & (1u << 3)))
                throw std::runtime_error(std::string("Missing or incompatible HSACO kernel ") + symbol);
            checked(HsacoRegistry::emit_kernel(ib, rx.arena, *driver, *kernel, rows, 1, 1, 32, 1, 1, a));
        };
        emit("nano_expert_up.kd", 4096, args(up.gpu_va, input.gpu_va, hidden.gpu_va, f.up_type));
        ib.emit_intra_chain_barrier();
        emit("nano_expert_down.kd", 768, args(down.gpu_va, hidden.gpu_va, output.gpu_va, f.down_type));
        ib.finalize();
        constexpr uint32_t generation = 1; // one submission per fresh, zeroed fence
        ring.submit_ib_step(ib, fence.gpu_va, generation);
        check_fence(static_cast<volatile uint32_t*>(fence.host_ptr), generation, 500'000'000);
        std::memcpy(result.data(), output.host_ptr, sizeof(result));
        results[rank] = result;
    }
    return results;
}

// Linux x86-64 CUDA driver ABI. The board checker needs neither a CUDA SDK on
// the host build path nor a dependency on a particular libcudart version.
class Cuda {
    struct Close {
        void operator()(void* handle) const { dlclose(handle); }
    };
    std::unique_ptr<void, Close> driver{dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL)};
public:
    Cuda() {
        if (!driver) throw std::runtime_error(dlerror());
    }

    template<class Signature>
    Signature* symbol(const char* name) const {
        auto p = dlsym(driver.get(), name);
        if (!p) throw std::runtime_error(std::string("Missing CUDA driver symbol ") + name);
        return reinterpret_cast<Signature*>(p);
    }

    template<class... Param>
    void call(const char* name, std::type_identity_t<Param>... params) const {
        const int rc = symbol<int(Param...)>(name)(params...);
        if (rc) throw std::runtime_error(std::string(name) + " failed, CUDA status " + std::to_string(rc));
    }
};

Batch run_rtx(const Fixtures& data, std::span<const unsigned> ranks, const std::string& cubin) {
    Cuda cu;
    cu.call<unsigned>("cuInit", 0);
    int count = 0, device = -1;
    cu.call<int*>("cuDeviceGetCount", &count);
    for (int i = 0; i < count; ++i) {
        int dev{}, major{}, minor{};
        char name[256]{}, pci[32]{};
        cu.call<int*, int>("cuDeviceGet", &dev, i);
        cu.call<char*, int, int>("cuDeviceGetName", name, sizeof(name), dev);
        cu.call<int*, int*, int>("cuDeviceComputeCapability", &major, &minor, dev);
        if (std::string_view(name) != "NVIDIA GeForce RTX 3060" || major != 8 || minor != 6) continue;
        cu.call<char*, int, int>("cuDeviceGetPCIBusId", pci, sizeof(pci), dev);
        std::cout << name << " sm_86 pci=" << pci << '\n';
        device = dev;
        break;
    }
    if (device < 0) throw std::runtime_error("RTX 3060 (sm_86) not found");

    // A private context owns all allocations and the module, including on errors.
    const auto destroy = cu.symbol<int(void*)>("cuCtxDestroy_v2");
    void* raw{};
    cu.call<void**, unsigned, int>("cuCtxCreate_v2", &raw, 0, device);
    std::unique_ptr<void, decltype(destroy)> context(raw, destroy);
    void* module{};
    cu.call<void**, const char*>("cuModuleLoad", &module, cubin.c_str());
    Batch results{};
    for (auto rank : ranks) {
        const auto& f = data[rank];
        size_t free{}, total{};
        cu.call<size_t*, size_t*>("cuMemGetInfo_v2", &free, &total);
        constexpr size_t cap = 11ull << 30;
        const size_t required = f.up.size() + f.down.size() + sizeof(Input) + sizeof(Hidden) + sizeof(Output);
        if (required > free || total - free > cap - required)
            throw std::runtime_error("RTX expert exceeds available memory or 11 GiB cap");

        auto upload = [&](const void* src, size_t size) {
            uint64_t ptr{};
            cu.call<uint64_t*, size_t>("cuMemAlloc_v2", &ptr, size);
            cu.call<uint64_t, const void*, size_t>("cuMemcpyHtoD_v2", ptr, src, size);
            return ptr;
        };
        const auto up = upload(f.up.data(), f.up.size());
        const auto down = upload(f.down.data(), f.down.size());
        const auto input = upload(f.input.data(), sizeof(Input));
        const auto hidden = upload(poison<Hidden>().data(), sizeof(Hidden));
        auto result = poison<Output>();
        const auto output = upload(result.data(), sizeof(Output));
        auto launch = [&](const char* name, unsigned rows, Args a) {
            void* fn{};
            cu.call<void**, void*, const char*>("cuModuleGetFunction", &fn, module, name);
            void* params[] = {&a}; // one by-value Args parameter
            cu.call<void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                    unsigned, void*, void**, void**>("cuLaunchKernel", fn, rows, 1, 1, 32, 1, 1,
                                                      0, nullptr, params, nullptr);
        };
        launch("nano_expert_up", 4096, args(up, input, hidden, f.up_type));
        launch("nano_expert_down", 768, args(down, hidden, output, f.down_type));
        cu.call<>("cuCtxSynchronize");
        cu.call<void*, uint64_t, size_t>("cuMemcpyDtoH_v2", result.data(), output, sizeof(Output));
        results[rank] = result;
    }
    return results;
}

bool report(const char* device, const Output& expected, const Output& actual) {
    const auto diff = compare(expected, actual);
    std::cout << device << " FP32 max_abs=" << diff.max_abs
              << " mismatches=" << diff.errors << '/' << expected.size() << '\n';
    return !diff.errors;
}
} // namespace

int main(int argc, char** argv) try {
    auto options = parse(argc, argv);
    strata::nemochonk::GgufReader reader;
    std::string error;
    if (!reader.open_and_parse(options.model, &error)) throw std::runtime_error(error);
    if (reader.get_string("general.architecture") != "nemochonk" || reader.get_u64("nemochonk.block_count") != 40)
        throw std::runtime_error("Expected Nano 40-block GGUF");
    Fixtures data{};
    if (options.top10) {
        for (unsigned k=0; k<10; ++k) {
            options.expert=k;
            data[k]=load(options,reader);
        }
    } else data[0]=load(options,reader);
    // Bound the whole device check, including blocking driver synchronization
    // and context teardown if either device stops responding.
    std::signal(SIGALRM, [](int) {
        constexpr char message[] = "Nano expert board check timed out\n";
        (void)!::write(STDERR_FILENO, message, sizeof(message) - 1);
        std::_Exit(124);
    });
    ::alarm(30);
    constexpr std::array<unsigned,1> one{0};
    if (!options.top10) {
        const bool rx = report("gfx1101",data[0].expected,run_rx(data,one,options.hsaco)[0]);
        const bool rtx = report("sm_86",data[0].expected,run_rtx(data,one,options.cubin)[0]);
        ::alarm(0);
        return rx && rtx ? 0 : 1;
    }

    // Exercise actual cross-device selection with a fixed router fixture.
    // Only the selected weights are loaded. The RX reads them via coherent GTT.
    const auto plan = place(reader.tensors(),{13312ull<<20,10752ull<<20,26624ull<<20});
    const std::array<uint32_t,10> ids{0,1,2,3,4,5,6,7,8,9};
    const auto jobs = route(plan,options.block,ids);
    std::vector<unsigned> local, remote;
    for (unsigned i=0; i<10; ++i)
        (plan.at(options.block,i).owner == Rtx ? remote : local).push_back(i);
    if (local.empty() || remote.empty())
        throw std::runtime_error("fixed IDs do not exercise both cards, choose a different block");
    std::cout << "fixed_ids=0..9 rx_rows=" << local.size() << " rtx_rows=" << remote.size()
              << " host_reduction=true" << std::endl;
    std::array<float,10> weights{};
    Results expected(1);
    for (unsigned k=0; k<10; ++k) {
        weights[k]=float(k+1)/55;
        expected.put(1,k,data[k].expected);
    }
    auto worker = [&](auto run, const auto& ranks, const std::string& binary) {
        return [&,run,batch=std::optional<Batch>{}](unsigned k) mutable {
            if (!batch) batch=run(data,ranks,binary);
            if (compare(data[k].expected,(*batch)[k]).errors)
                throw std::runtime_error("expert mismatch at rank " + std::to_string(k));
            return (*batch)[k];
        };
    };
    auto combined = run_split(jobs,weights,worker(run_rx,local,options.hsaco),
                              worker(run_rtx,remote,options.cubin));
    ::alarm(0);
    return report("mixed",expected.combine(weights),combined) ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << "Nano expert board check failed: " << e.what() << '\n';
    return 1;
}
