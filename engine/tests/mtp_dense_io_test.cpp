#include "strata/core/mtp_dense_io.hpp"
#include <algorithm>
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
    std::puts("mtp_dense_io_test: byte identical bounded and full upload; malformed layout rejected");
}
