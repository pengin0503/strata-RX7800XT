// ple_cp2_roundtrip_test.cpp — C++17 unit test for PR #14 Package B:
// Verifies binary compatibility between tools/convert_ple_to_cp2.py (.ple2) and
// strata::ngram::ple_cp2_dequantize_row / PleReader (STRATA_PLE_CP2_PATH opt-in, 0 SSD I/O).

#include "strata/ngram/ple_cp2.hpp"
#include "strata/ngram/ple_reader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <stdlib.h>
#endif

namespace {

void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

template <typename T>
bool read_binary_file(const std::string& path, std::vector<T>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    const auto sz = ifs.tellg();
    if (sz < 0 || (static_cast<size_t>(sz) % sizeof(T)) != 0) return false;
    out.resize(static_cast<size_t>(sz) / sizeof(T));
    ifs.seekg(0, std::ios::beg);
    if (!out.empty()) {
        ifs.read(reinterpret_cast<char*>(out.data()), sz);
        if (!ifs) return false;
    }
    return true;
}

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <fixture_dir>\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[1];
    const std::string ple2_path = dir + "/fixture_64x160.ple2";
    const std::string src_path = dir + "/fixture_64x160_src.f32";
    const std::string dec_path = dir + "/fixture_64x160_dec.f32";

    std::vector<uint8_t> ple2_bytes;
    std::vector<float> src_f32;
    std::vector<float> py_dec_f32;
    CHECK(read_binary_file(ple2_path, ple2_bytes), "read fixture_64x160.ple2");
    CHECK(read_binary_file(src_path, src_f32), "read fixture_64x160_src.f32");
    CHECK(read_binary_file(dec_path, py_dec_f32), "read fixture_64x160_dec.f32");

    // 1. Validate .ple2 binary header and direct ple_cp2_dequantize_row bit-exact match with Python
    CHECK(ple2_bytes.size() >= sizeof(strata::ngram::PleCp2FileHeader), "ple2 size >= header");
    strata::ngram::PleCp2FileHeader hdr{};
    std::memcpy(&hdr, ple2_bytes.data(), sizeof(hdr));
    CHECK(std::memcmp(hdr.magic, "PLCP", 4) == 0, "magic == PLCP");
    CHECK(hdr.version == 1u, "version == 1");
    CHECK(hdr.n_vocab == 64u, "n_vocab == 64");
    CHECK(hdr.dim == 160u, "dim == 160");
    CHECK(hdr.row_bytes == strata::ngram::ple_cp2_row_bytes(160u), "row_bytes == 56");
    CHECK(ple2_bytes.size() == sizeof(hdr) + hdr.n_vocab * hdr.row_bytes, "exact file size");
    CHECK(src_f32.size() == hdr.n_vocab * hdr.dim, "src_f32 element count");
    CHECK(py_dec_f32.size() == hdr.n_vocab * hdr.dim, "py_dec_f32 element count");

    const uint8_t* payload = ple2_bytes.data() + sizeof(hdr);
    std::vector<float> cpp_dec(hdr.dim);
    std::vector<uint8_t> cpp_enc(hdr.row_bytes);
    std::vector<float> cpp_rt(hdr.dim);

    double cos_py_src_sum = 0.0;
    double cos_cpp_py_sum = 0.0;
    float max_bit_diff = 0.0f;
    for (uint64_t r = 0; r < hdr.n_vocab; ++r) {
        const uint8_t* py_row = payload + r * hdr.row_bytes;
        strata::ngram::ple_cp2_dequantize_row(py_row, hdr.dim, cpp_dec.data());
        const float* py_ref = py_dec_f32.data() + r * hdr.dim;
        for (uint32_t j = 0; j < hdr.dim; ++j) {
            const float diff = std::fabs(cpp_dec[j] - py_ref[j]);
            if (diff > max_bit_diff) max_bit_diff = diff;
        }
        // Bit-exact match between Python decoder and C++ ple_cp2_dequantize_row
        CHECK(std::memcmp(cpp_dec.data(), py_ref, hdr.dim * sizeof(float)) == 0,
              "C++ ple_cp2_dequantize_row bit-exact match with Python decode");

        // Also check C++ ple_cp2_quantize_row -> ple_cp2_dequantize_row parity with Python
        const float* src_row = src_f32.data() + r * hdr.dim;
        strata::ngram::ple_cp2_quantize_row(src_row, hdr.dim, cpp_enc.data());
        strata::ngram::ple_cp2_dequantize_row(cpp_enc.data(), hdr.dim, cpp_rt.data());
        cos_py_src_sum += cosine_sim(src_row, cpp_dec.data(), hdr.dim);
        cos_cpp_py_sum += cosine_sim(cpp_dec.data(), cpp_rt.data(), hdr.dim);
    }
    const double mean_cos_src = cos_py_src_sum / static_cast<double>(hdr.n_vocab);
    const double mean_cos_cpp_py = cos_cpp_py_sum / static_cast<double>(hdr.n_vocab);
    std::printf("[Test 1] Direct .ple2 header & dequant bit-exact: max_diff=%.1e, mean_cos(src,cp2)=%.5f, mean_cos(py,cpp_enc)=%.6f\n",
                static_cast<double>(max_bit_diff), mean_cos_src, mean_cos_cpp_py);
    CHECK(max_bit_diff == 0.0f, "max_bit_diff == 0");
    CHECK(mean_cos_src > 0.93, "mean_cos(src, cp2) > 0.93");
    CHECK(mean_cos_cpp_py > 0.9999, "Python vs C++ encoder parity > 0.9999");

    // 2. Default OFF check: STRATA_PLE_CP2_PATH unset -> CP2 must remain OFF
    set_env_var("STRATA_PLE_CP2_PATH", nullptr);
    {
        strata::ngram::PleReader reader;
        std::string err;
        const bool ok = reader.open("/nonexistent/ple_table.gguf", 0, 64, 4, 0, err, false, 90);
        CHECK(!ok, "default OFF: nonexistent GGUF should fail");
        CHECK(!reader.is_open(), "default OFF: no reader opened");
    }
    std::printf("[Test 2] Default OFF (STRATA_PLE_CP2_PATH unset): PASS\n");

    // 3. Opt-in ON check: STRATA_PLE_CP2_PATH=<ple2_path> loads into non-pinned RAM with 0 SSD I/O
    set_env_var("STRATA_PLE_CP2_PATH", ple2_path.c_str());
    {
        strata::ngram::PleReader reader;
        std::string err;
        const uint32_t f32_row_bytes = hdr.dim * static_cast<uint32_t>(sizeof(float));
        const bool ok = reader.open("/unused/dummy.gguf", 0, 0, 4, 0, err, false, f32_row_bytes);
        CHECK(ok, "opt-in ON: PleReader::open with STRATA_PLE_CP2_PATH");
        CHECK(reader.is_open(), "reader.is_open()");
        CHECK(reader.row_bytes() == f32_row_bytes, "standalone CP2 output is one FP32 row");

        // 3a. issue() + collect() path with on-the-fly ple_cp2_dequantize_row into FP32 buffer
        const std::vector<uint32_t> query_rows = {0u, 17u, 63u, 17u, 999999u};
        std::vector<float> out_issue(query_rows.size() * hdr.dim, -1.0f);
        auto ticket = reader.issue(query_rows.data(), query_rows.size(),
                                   reinterpret_cast<uint8_t*>(out_issue.data()));
        CHECK(reader.collect(ticket, err), "reader.collect(ticket)");

        for (size_t i = 0; i < query_rows.size(); ++i) {
            const float* got = out_issue.data() + i * hdr.dim;
            if (query_rows[i] < hdr.n_vocab) {
                const float* exp = py_dec_f32.data() + query_rows[i] * hdr.dim;
                CHECK(std::memcmp(got, exp, hdr.dim * sizeof(float)) == 0,
                      "PleReader::issue() bit-exact FP32 match with Python");
            } else {
                for (uint32_t j = 0; j < hdr.dim; ++j) {
                    CHECK(got[j] == 0.0f, "out-of-range row must be zeroed");
                }
            }
        }

        // 3b. The public standalone API, including the exact boundary between the final row and OOB.
        std::vector<uint32_t> all_rows(hdr.n_vocab);
        for (uint64_t r = 0; r < hdr.n_vocab; ++r) all_rows[r] = static_cast<uint32_t>(r);
        std::vector<float> out_all(hdr.n_vocab * hdr.dim, -1.0f);
        ticket = reader.issue(all_rows.data(), all_rows.size(), reinterpret_cast<uint8_t*>(out_all.data()));
        CHECK(reader.collect(ticket, err), "collect all rows");
        CHECK(std::memcmp(out_all.data(), py_dec_f32.data(), py_dec_f32.size() * sizeof(float)) == 0,
              "all 64 rows bit-exact match with Python");

        // 3c. Verify 0 SSD I/O stats
        const auto st = reader.snapshot();
        CHECK(st.reads == 0u, "0 SSD reads in CP2 RAM mode");
        CHECK(st.bytes == 0u, "0 SSD bytes in CP2 RAM mode");
        CHECK(st.requests == query_rows.size() + all_rows.size(), "request count matches");
        CHECK(st.cache_hits == (query_rows.size() - 1u) + all_rows.size(), "in-range rows counted as RAM hits");

        std::printf("[Test 3] PleReader STRATA_PLE_CP2_PATH (issue+collect): "
                    "64/64 rows bit-exact, requests=%llu, ram_hits=%llu, ssd_reads=%llu, ssd_bytes=%llu -> PASS\n",
                    static_cast<unsigned long long>(st.requests),
                    static_cast<unsigned long long>(st.cache_hits),
                    static_cast<unsigned long long>(st.reads),
                    static_cast<unsigned long long>(st.bytes));

        reader.close();
        CHECK(!reader.is_open(), "closed: !is_open()");
    }
    set_env_var("STRATA_PLE_CP2_PATH", nullptr);

    std::printf("[ple_cp2_roundtrip_test] ALL PASS\n");
    return 0;
}
