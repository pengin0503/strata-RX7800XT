#include "strata/core/mtp_dense_io.hpp"
#include "strata/core/mtp_dense_plan.hpp"
#include "strata/core/mtp_expert_snapshot.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace strata::core::mtp_dense_io;
struct Tensor {std::string name, kind; int64_t rows, cols; uint64_t off, bytes;};
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s (%s)\n", __LINE__, #x, err.c_str()); return 1; } } while (0)

int main() {
    std::string err;
    {
        ExpertIndex idx;
        const auto parse = [&](const char* lines) {
            std::istringstream in(lines);
            return read_expert_index(in, idx, err);
        };
        CHECK(parse("format native\r\ngu_type 2\nd_type 14 # q6\nn_expert 256\nn_ff 512\nn_embd 2048\nblob_bytes 4096"));
        CHECK(idx.format == "native" && idx.gu == 2 && idx.down == 14 && idx.experts == 256 &&
              idx.width == 2048 && idx.ff == 512 && idx.blob == 4096);
        CHECK(!parse("format native\ngu_type 2"));
        CHECK(!parse("format native\ngu_type 2\nd_type 2\nn_ff 512.5"));
        CHECK(!parse("format native\ngu_type 2\nd_type 2\nblob_bytes -1"));
        CHECK(!parse("format native\ngu_type 2\nd_type 2\nn_embd 0"));
        CHECK(!parse("format native\ngu_type 2\nd_type 2\ngu_type 3"));
        CHECK(!parse("format"));
        CHECK(!parse("gu_type 2\nd_type 2"));
        CHECK(idx.down == 14 && idx.experts == 256); // publication is atomic
        CHECK(parse("# historical pack\nformat s2\nother_field 42") && idx.format == "s2" && idx.gu == -1);
        CHECK(parse("format native\ngu_type 0\nd_type 0\n")); // explicitly expressed F32
        CHECK(parse("") && idx.format.empty()); // legacy S2
        std::istringstream broken("format native");
        broken.setstate(std::ios::badbit);
        CHECK(!read_expert_index(broken, idx, err));
    }
    {
        std::vector<Tensor> fields;
        const auto parse = [&](const char* lines) {
            std::istringstream in(lines);
            return read_dense_index(in, fields, err);
        };
        CHECK(parse("# comment\n x q8_0 1 32 0 34 # bytes\r\n y bf16 2 2 34 8"));
        CHECK(fields.size() == 2 && fields.back().bytes == 8 && fields.front().off == 0);
        CHECK(!parse("x q8_0 1 32 0 34oops"));
        CHECK(!parse("x q8_0 1 32 0 34 1"));
        CHECK(!parse("x q8_0 1 32 -1 34"));
        CHECK(fields.size() == 2 && fields.back().name == "y");
    }
    {
        using Snapshot = strata::core::MtpExpertSnapshot;
        Snapshot snap;
        std::array<uint8_t, 5> device{7, 19, 61, 123, 9}, saved{};
        const auto expected = device;
        bool fail_copy = true;
        int d2h = 0, h2d = 0;
        auto copy = [&] {
            ++d2h;
            saved[0] = device[0];  // driver can fail after a partial copy
            if (fail_copy) return false;
            saved = device;
            return true;
        };
        CHECK(snap.ensure(true, device.data(), device.size(), copy) == Snapshot::Failed);
        fail_copy = false;
        CHECK(snap.ensure(true, device.data(), device.size(), copy) == Snapshot::Copied);
        for (int room = 0; room < 3; ++room) {
            if (room) CHECK(snap.ensure(true, device.data(), device.size(), copy) == Snapshot::Reused);
            device.fill(uint8_t(room)); // borrowed region is now dirty
            ++h2d;
            device = saved;            // same-address reclaim from pinned bytes
            CHECK(device == expected);
        }
        CHECK(d2h == 2 && h2d == 3);
        CHECK(snap.ensure(false, device.data(), device.size(), copy) == Snapshot::Copied && d2h == 3);
        CHECK(snap.ensure(true, device.data() + 1, device.size() - 1, copy) == Snapshot::Copied && d2h == 4);
        snap.invalidate();  // new owner can reuse the same numeric device address
        CHECK(snap.ensure(true, device.data() + 1, device.size() - 1, copy) == Snapshot::Copied && d2h == 5);
        fail_copy = true; // replacing a good snapshot with a failed copy poisons the old image
        CHECK(snap.ensure(false, device.data() + 1, device.size() - 1, copy) == Snapshot::Failed && d2h == 6);
        fail_copy = false;
        CHECK(snap.ensure(true, device.data() + 1, device.size() - 1, copy) == Snapshot::Copied && d2h == 7);
        Snapshot independent;
        CHECK(independent.ensure(true, device.data() + 1, device.size() - 1, copy) == Snapshot::Copied && d2h == 8);
    }
    constexpr size_t cap = 8192;
    std::vector<unsigned char> src(4 * cap + 71), dst(src.size(), 0);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<unsigned char>(i * 53 + i / 17);
    std::unique_ptr<FILE, int(*)(FILE*)> file(std::tmpfile(), std::fclose);
    CHECK(file);
    CHECK(std::fwrite(src.data(), 1, src.size(), file.get()) == src.size());

    size_t next = 0, largest = 0, calls = 0;
    auto upload = [&](const void* buf, size_t off, size_t n) {
        if (off != next || off + n > dst.size()) return false;
        const auto* p = static_cast<const unsigned char*>(buf);
        std::copy_n(p, n, dst.begin() + off);
        next += n;
        largest = std::max(n,largest); ++calls;
        return true;
    };
    std::rewind(file.get());
    CHECK(read_chunks(file.get(), src.size(), nullptr, upload, err, cap));
    CHECK(dst == src && largest == cap && next == src.size() && calls == 5);
    // Conversion mode retains the source for quantization and still does one synchronized upload.
    std::vector<unsigned char> kept(src.size());
    next=largest=calls=0;
    std::rewind(file.get());
    CHECK(read_chunks(file.get(), src.size(), kept.data(), upload, err, cap));
    CHECK(kept == src && dst == src && largest == src.size() && calls == 1);
    std::rewind(file.get());
    next=calls=0;
    CHECK(!read_chunks(file.get(), src.size()+1, nullptr, upload, err, cap));
    CHECK(calls==4 && err.find("truncated")!=std::string::npos);
    std::rewind(file.get());
    calls=0;
    auto refuse=[&](const void*,size_t,size_t) { ++calls; return false; };
    CHECK(!read_chunks(file.get(),src.size(),nullptr,refuse,err,cap) && calls==1);
    // Real dense.txt field geometry and order, including aligned padding rather than a compact table.
    const std::vector<Tensor> fields{{"query","q8_0",64,2048,256,139264},
                                    {"norm","f32",1,128,139520,512}, {"scale","bf16",1,32,0,64}};
    CHECK(validate(fields, 140032, err));
    for (const auto& wrong : std::vector<Tensor>{
          {"norm","bf16",1,32,64,64}, {"overflow","f32",1,1,UINT64_MAX-3,4},
          {"short","bf16",1,32,128,62}, {"bad_kind","f16",1,1,128,2},
          {"alias","f32",1,2,139516,8}, {"bad_block","q8_0",1,31,128,34},
          {"invalid_alignment","bf16",1,1,129,2}, {"invalid_rows","f32",0,128,128,0},
          {"dangerous_mul","f32",INT64_MAX,INT64_MAX,128,32}}) {
        auto broken=fields; broken.push_back(wrong);
        CHECK(!validate(broken,140032,err) && !err.empty());
    }
    const auto shape = strata::core::MtpDenseGeometry{2048, 16, 2, 256, 4, 256, 640, 512};
    using namespace strata::core;
    std::vector<Tensor> swift;
    uint64_t at = 0;
    auto add = [&](const char* name, const char* kind, int64_t rows, int64_t cols) {
        const auto bytes = uint64_t(rows * cols) * (std::string_view(kind) == "f32" ? 4u : 2u);
        const auto raw = std::string_view(kind) == "q8_0" ? uint64_t(rows * cols / 32 * 34) : bytes;
        swift.push_back({name, kind, rows, cols, at, raw});
        at += raw;
    };
    add("fc_embedding.weight","q8_0",2048,2048);
    add("fc_hidden.weight","q8_0",2048,2048);
    add("self_attn.q_proj.weight","q8_0",8192,2048);
    add("self_attn.k_proj.weight","q8_0",512,2048);
    add("self_attn.v_proj.weight","q8_0",512,2048);
    add("self_attn.o_proj.weight","q8_0",2048,4096);
    add("mlp.shared_expert.gate_proj.weight","q8_0",640,2048);
    add("mlp.shared_expert.up_proj.weight","q8_0",640,2048);
    add("mlp.shared_expert.down_proj.weight","q8_0",2048,640);
    add("pre_fc_norm_embedding.weight","f32",1,2048);
    add("pre_fc_norm_hidden.weight","f32",4,2048);
    add("self_attn.q_norm.weight","f32",1,256);
    add("self_attn.k_norm.weight","f32",1,256);
    add("mlp.gate.weight","bf16",512,2048);
    add("mlp.shared_expert_gate.weight","bf16",1,2048);
    add("attn_hyper_connection.hc_norm.weight","f32",1,8192);
    add("attn_hyper_connection.input_mix_weight_down.weight","bf16",256,8192);
    add("attn_hyper_connection.input_mix_weight_up.weight","bf16",8192,256);
    add("attn_hyper_connection.block_inject_weight.weight","bf16",4,8192);
    add("mlp_hyper_connection.hc_norm.weight","f32",1,8192);
    add("mlp_hyper_connection.input_mix_weight_down.weight","bf16",256,8192);
    add("mlp_hyper_connection.input_mix_weight_up.weight","bf16",8192,256);
    add("mlp_hyper_connection.block_inject_weight.weight","bf16",4,8192);
    add("hyper_connection_mixer.hc_norm.weight","f32",1,8192);
    add("hyper_connection_mixer.input_mix_weight_down.weight","bf16",256,8192);
    add("hyper_connection_mixer.input_mix_weight_up.weight","bf16",8192,256);
    add("self_attn.indexer.index_qk_proj.weight","q8_0",640,2048);
    const auto plan = [&](const auto& fields, MtpDenseGeometry g, MtpDensePlan& data) {
        return validate(fields, at, err) && resolve_mtp_dense(fields, g, data, err);
    };
    MtpDensePlan layout;
    CHECK(plan(swift, shape, layout));
    CHECK(layout[MtpDenseId::Query].off == swift[2].off && layout[MtpDenseId::Output].cols == 4096);
    auto shuffled = swift;
    std::reverse(shuffled.begin(), shuffled.end());
    CHECK(plan(shuffled, shape, layout));
    for (size_t i = 0; i + 1 < swift.size(); ++i) {
        auto wrong = swift;
        wrong.erase(wrong.begin() + i);
        CHECK(validate(wrong, at, err) && !resolve_mtp_dense(wrong, shape, layout, err));
    }
    // Self-consistent tiny projection and misplaced matrix axes used to
    // pass the generic span check before the kernel read the full tensor.
    auto wrong = swift;
    wrong[2].rows = 1; wrong[2].bytes /= 8192;
    CHECK(validate(wrong, at, err) && !resolve_mtp_dense(wrong, shape, layout, err));
    wrong = swift;
    std::swap(wrong[16].rows, wrong[16].cols);
    CHECK(validate(wrong, at, err) && !resolve_mtp_dense(wrong, shape, layout, err));
    auto impossible = shape; impossible.heads = INT64_MAX;
    CHECK(!resolve_mtp_dense(swift, impossible, layout, err));
    CHECK(layout[MtpDenseId::Query].off == swift[2].off);  // failed plan cannot replace a valid one
    // Offsets may be interleaved with historical auxiliary tensors. Compact
    // in file order, preserving the low eight address bits of every slot.
    MtpDensePlan sparse = layout;
    std::array<size_t, kMtpDenseCount> original{};
    size_t extent = 512;
    for (size_t j = 0; j < kMtpDenseCount; ++j) {
        const size_t i = kMtpDenseCount - 1 - j;
        extent += j == 12 ? 1024 + 6 : 2;
        original[i] = extent;
        sparse.slots[i] = {extent, 8, 1, 4};
        extent += 8;
    }
    DenseRanges ranges;
    CHECK(ranges.compact(sparse, src.size()));
    CHECK(ranges.count == 2 && ranges.bytes == extent - 1536);
    std::vector<uint8_t> restored(ranges.bytes), held(ranges.bytes);
    std::rewind(file.get());
    CHECK(read_chunks(file.get(), ranges.bytes, held.data(),
        [&](const void* p, size_t off, size_t n) {
            if (off || n != ranges.bytes) return false;
            std::copy_n((const uint8_t*)p, n, restored.begin());
            return true;
        }, err, 51, &ranges));
    CHECK(held == restored);
    for (size_t i = 0; i < kMtpDenseCount; ++i) {
        CHECK(original[i] % 256 == sparse.slots[i].off % 256);
        CHECK(std::equal(src.begin()+original[i], src.begin()+original[i]+8,
                         restored.begin()+sparse.slots[i].off));
    }
    auto bad = sparse;
    bad.slots[0].off = bad.slots[1].off;
    DenseRanges rejected;
    CHECK(!rejected.compact(bad, src.size()));
    bad = sparse;
    bad.slots[2].off = UINT64_MAX - 1;
    CHECK(!rejected.compact(bad, src.size()));

    // Delayed copies consume slot pointers only at wait/drain, exposing
    // premature reuse; failures must drain even a partially queued copy.
    for (int fault = 0; fault < 6; ++fault) {
        constexpr size_t stride = 51;
        std::array<uint8_t, stride * 2> stage{};
        struct Pending { const uint8_t* p = nullptr; size_t off = 0, n = 0; };
        std::array<Pending, 2> pending{};
        std::vector<uint8_t> written(restored.size());
        int waits = 0, submits = 0, drains = 0, records = 0;
        auto finish = [&](int slot) {
            auto& item = pending[slot];
            if (item.p) std::copy_n(item.p, item.n, written.begin() + item.off);
            item = {};
        };
        auto wait = [&](int slot) {
            ++waits;
            if (!pending[slot].p || fault == 1) return false;
            finish(slot);
            return true;
        };
        auto push = [&](int slot, uint8_t* p, size_t off, size_t n, bool record) {
            if (pending[slot].p || p != stage.data() + slot * stride) return false;
            ++submits;
            records += record;
            pending[slot] = {p, off, n};
            return fault != 2 || submits != 2;
        };
        auto drain = [&]() {
            ++drains;
            finish(0); finish(1);
            return fault != 3;
        };
        std::rewind(file.get());
        if (fault == 4) CHECK(std::fseek(file.get(), long(src.size()-2*stride), SEEK_SET) == 0);
        const size_t done = fault == 5 ? stride : ranges.bytes;
        const bool ok = upload_pair(file.get(), done, stage.data(), stride, wait, push, drain,
                                    err, "dense.bin", fault >= 4 ? nullptr : &ranges);
        CHECK(ok == (fault == 0 || fault == 5));
        CHECK(drains == 1 && !pending[0].p && !pending[1].p);
        if (fault == 0) CHECK(written == restored && waits == submits-2 && records == waits);
        if (fault == 4) CHECK(submits == 2 && err.find("truncated") != std::string::npos);
        if (fault == 5) CHECK(submits == 1 && !records && !waits &&
                              std::equal(src.begin(), src.begin()+stride, written.begin()));
    }
    DenseRanges swift_ranges;
    CHECK(swift_ranges.compact(layout, at));
    CHECK(swift_ranges.count == 1 && swift_ranges.bytes == at - swift.back().bytes);
    std::puts("mtp_dense_io_test: byte identical bounded and full upload; malformed layout rejected");
}
