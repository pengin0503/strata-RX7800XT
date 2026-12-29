// SPDX-License-Identifier: LGPL-3.0-or-later
#include "../nano_board.hpp"
#include "../hsaco_elf_loader.hpp"

#include <cassert>
#include <iostream>
#include <sstream>

using namespace strata::kfd::nano;

static void rejects(auto action) {
    try { action(); }
    catch (const std::runtime_error&) { return; }
    assert(false && "expected rejection");
}

// Optional hardware-free verification against the actual offline kernel file.
static void verify_hsaco(const char* path) {
    namespace elf = strata::kfd::elf;
    std::ifstream stream(path, std::ios::binary);
    assert(stream);
    std::vector<uint8_t> file{std::istreambuf_iterator<char>(stream), {}}, storage;
    const auto image = elf::load_hsaco_pt_load(file, [&](uint64_t size, uint64_t) {
        storage.resize(size);
        return std::pair{0x7000'0000'0000ull, storage.data()};
    });
    assert(image);
    const auto kernels = elf::resolve_hsaco_kernels(file, *image);
    assert(kernels);
    for (const auto* name : {"nano_expert_up.kd", "nano_expert_down.kd"}) {
        auto k = std::ranges::find(*kernels, name, &elf::ResolvedKernel::symbol);
        assert(k != kernels->end() && k->wave32 && k->kernarg_size == 32);
        assert(!k->private_segment_fixed_size && (k->kernel_code_properties & 8u));
    }
}

int main(int argc, char** argv) {
    if (argc > 1) verify_hsaco(argv[1]);
    constexpr uint64_t stride = 768 * 4096 / 256 * 98;
    strata::nemochonk::GgufParsedTensor t;
    t.name = "blk.3.ffn_up_exps.weight";
    t.dims = {768, 4096, 512, 1};
    t.absolute_offset = 128;
    t.ggml_type_id = 18;
    t.byte_size = stride * 512;
    auto last = expert_range(t, 511, true);
    assert(last.offset == 128 + 511 * stride && last.bytes == stride && last.type == 18);
    rejects([&] { expert_range(t, 512, true); });
    rejects([&] { expert_range(t, 0, false); });
    t.dims[3] = 2;
    rejects([&] { expert_range(t, 0, true); });
    t.dims = {4096, 768, 512};
    t.ggml_type_id = 16;
    rejects([&] { expert_range(t, 0, false); });
    t.byte_size = 768ull * 4096 / 256 * 66 * 512;
    assert(expert_range(t, 1, false).offset == 128 + t.byte_size / 512);
    t.absolute_offset = UINT64_MAX - t.byte_size + 1;
    rejects([&] { expert_range(t, 0, false); });
    t.absolute_offset = 0;
    t.ggml_type_id = 999;
    rejects([&] { expert_range(t, 0, false); });

    std::istringstream payload("abcdef");
    auto part = read_slice(payload, {3, 3, 18});
    assert((part == std::vector<uint8_t>{'d', 'e', 'f'}));
    rejects([&] { read_slice(payload, {3, 4, 18}); });
    rejects([&] { read_slice(payload, {0, UINT64_MAX, 18}); });

    assert(valid_rtx_capacity(12ull<<30));
    assert(!valid_rtx_capacity(8ull<<30));
    std::istringstream valid("MemAvailable: 3000000 kB\nSwapTotal: 0 kB\n");
    check_probe_memory(valid);
    for (auto text : {"MemAvailable: 3000000 kB\nSwapTotal: 1 kB\n",
                      "MemAvailable: 3000000 kB\n", "MemAvailable: 2 kB\nSwapTotal: 0 kB\n"}) {
        std::istringstream bad(text);
        rejects([&] { check_probe_memory(bad); });
    }
    uint32_t fence = 17;
    check_fence(&fence, 17, 1);
    rejects([&] { check_fence(&fence, 18, 1); }); // timeout
    rejects([&] { check_fence(&fence, 16, 1); }); // unexpected completion
    rejects([&] { check_fence(&fence, 0, 1); });

    Output expected{}, actual{};
    expected[0] = actual[0] = 1.f;
    assert(compare(expected, actual).errors == 0);
    actual[767] = 0.5f;
    assert(compare(expected, actual).errors == 1);
    actual[0] = std::numeric_limits<float>::quiet_NaN();
    assert(compare(expected, actual).errors == 2);
    expected[0] = actual[0] = std::numeric_limits<float>::infinity();
    assert(compare(expected, actual).errors == 2);
    std::cout << "nano_board host checks passed\n";
}
