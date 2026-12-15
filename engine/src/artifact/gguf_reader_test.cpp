// src/artifact/gguf_reader_test.cpp - the reader refuses what it cannot arbitrate (synthetic GGUF, no model,
// no GPU).
//
//   1. two tensors with distinct names: the file opens and find() sees both;
//   2. the same name twice: refused at open, and the error names the tensor and the file - GGUF has no
//      index to say which of the two a name means, and find() is first-match, so the alternative is a
//      lookup that silently picks by position.
//   3. no tensors, and the file ends at its header, before the 32-byte-aligned data start: the file opens,
//      with data_start() clamped to the file size.  A split model's first shard can hold metadata only and
//      end unpadded (unsloth's UD-Q5_K_XL shard 1 ends 6 bytes before its aligned data start; llama.cpp's
//      gguf-py reads it); nothing is ever read from its data section.
//   4. one tensor, and the file ends at its header: still refused at open ("data section starts past EOF").
//   5. a tensor name whose length is near 2^64: refused as a truncated header.  The bounds check was
//      `pos + n > size`, which wraps for such an n and let the read go on (std::string then threw
//      length_error, so nothing was read out of bounds, but only by luck).
//
// The fixture is a minimal GGUF v3 written here (header, no metadata, two F32[8] tensors, 32-byte
// alignment), so the test needs neither gguf-py nor a shard.  The file is closed before it is removed:
// on Windows an open mapping keeps it.
#include "strata/artifact/gguf_reader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A GGUF v3 file of F32[8] tensors named `names`, laid out 32 bytes apart from a 32-byte-aligned data start.
// `header_only`: the file ends right after the tensor directory - no alignment padding, no data.
std::filesystem::path write_gguf(const std::vector<std::string>& names, bool header_only = false) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());  // n_tensors
    put<uint64_t>(b, 0);             // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    if (!header_only) b.resize((b.size() + 31) / 32 * 32 + 32 * names.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return path;
}
}  // namespace

int main() {
    std::printf("gguf_reader_test\n");
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_k.weight"});
        std::string err;
        size_t n = 0;
        bool both = false;
        try {
            strata::GgufFile g(path.string());
            n = g.tensors().size();
            both = g.find("blk.0.attn_q.weight") && g.find("blk.0.attn_k.weight");
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 2 && both, "distinct names: the file opens and find() sees both tensors");
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_q.weight"});
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(!err.empty(), "the same name twice: refused at open");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "  the error names the tensor");
        check(err.find(path.filename().string()) != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({}, true);   // 24 bytes: the aligned data start (32) is past EOF
        std::string err;
        uint64_t size = 0, start = 1;
        size_t n = 1;
        try {
            strata::GgufFile g(path.string());
            size = g.file_size();
            start = g.data_start();
            n = g.tensors().size();
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 0, "no tensors, ends before the aligned data start: the file opens");
        check(err.empty() && start == size, "  data_start() is the file size (nothing to read past it)");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight"}, true);
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("data section starts past EOF") != std::string::npos,
              "one tensor, ends before the aligned data start: refused at open");
    }
    {
        // 63 bytes remain after the metadata. Even two empty-name 1-D
        // entries need 64: reject the count before reserving or decoding.
        std::vector<uint8_t> b;
        put<uint32_t>(b, 0x46554747u);
        put<uint32_t>(b, 3);
        put<uint64_t>(b, 2);
        put<uint64_t>(b, 1);
        put_str(b, "flag");
        put<uint32_t>(b, (uint32_t)strata::MetaType::U8);
        put<uint8_t>(b, 1);
        b.resize(b.size() + 63, 0);
        const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
        std::string err;
        try { strata::GgufFile g(path.string()); }
        catch (const std::exception& e) { err = e.what(); }
        std::filesystem::remove(path);
        check(err.find("unexpected end of file in header") != std::string::npos,
              "impossible directory count rejected before reading the first tensor");
    }
    {
        std::vector<uint8_t> b;
        put<uint32_t>(b, 0x46554747u);
        put<uint32_t>(b, 3);
        put<uint64_t>(b, 1);                       // n_tensors
        put<uint64_t>(b, 0);                       // n_kv
        put<uint64_t>(b, UINT64_MAX - 15);         // the name's length: pos (32) + it wraps to 16
        b.resize(64, 0);
        const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("unexpected end of file in header") != std::string::npos,
              "a name length near 2^64: refused as a truncated header");
        if (err.find("unexpected end of file in header") == std::string::npos) std::printf("  (%s)\n", err.c_str());
    }
    {
        std::vector<std::string> names;
        for (int i = 0; i < 120; ++i) names.push_back("blk." + std::to_string(i) + ".attn_q.weight");
        const auto path = write_gguf(names);
        const auto old = names.back();
        {
            const strata::GgufFile first(path.string()), second(path.string());
            check(first.data_start() > 4096 && first.find(old) && second.find(old),
                  "unchanged GGUF reopens with its complete tensor index");
        }
        names.back() = "blk.119.attn_v.weight";
        write_gguf(names);   // same path, size, first 4096 bytes and tensor count
        {
            const strata::GgufFile replaced(path.string());
            check(replaced.find(names.back()) && !replaced.find(old),
                  "replacing a late directory entry invalidates the header cache");
        }
        std::filesystem::remove(path);
    }
    {
        using strata::MetaType;
        std::vector<uint8_t> b;
        put<int8_t>(b, -1);
        put<int16_t>(b, -2);
        put<int32_t>(b, -3);
        put<int64_t>(b, -4);
        put<uint64_t>(b, UINT64_MAX);
        strata::Cursor c(b.data(), b.size());
        check(read_value(c, MetaType::I8).num() == -1 && read_value(c, MetaType::I16).num() == -2 &&
              read_value(c, MetaType::I32).num() == -3 && read_value(c, MetaType::I64).num() == -4 &&
              read_value(c, MetaType::U64).num() > 0, "integer metadata keeps its sign at all widths");
    }
    {
        using strata::MetaType;
        for (const auto type : {MetaType::U8, MetaType::I16, MetaType::F32, MetaType::U64, MetaType::STRING}) {
            std::vector<uint8_t> b;
            put<uint32_t>(b, (uint32_t) type);
            put<uint64_t>(b, 1025);
            for (int i = 0; i < 1025; ++i) {
                if (type == MetaType::STRING) put_str(b, "token-longer-than-SSO-" + std::to_string(i));
                else if (type == MetaType::U8) put<uint8_t>(b, (uint8_t) i);
                else if (type == MetaType::I16) put<int16_t>(b, (int16_t) i);
                else if (type == MetaType::F32) put<float>(b, (float) i);
                else put<uint64_t>(b, (uint64_t) i);
            }
            const size_t end = b.size();
            put<uint32_t>(b, 0x12345678u);
            strata::Cursor c(b.data(), b.size());
            const auto sample = read_value(c, MetaType::ARRAY);
            check(sample.count == 1025 && sample.items.size() == 64 &&
                  (type == MetaType::STRING ? sample.items.back().s == "token-longer-than-SSO-63" : sample.items.back().num() == 63) &&
                  c.pos() == end && c.read<uint32_t>() == 0x12345678u,
                  "large metadata array keeps the sample and positions the next key");
            strata::Cursor cut(b.data(), end - 1);
            bool refused = false;
            try { read_value(cut, MetaType::ARRAY); } catch (const std::runtime_error&) { refused = true; }
            check(refused, "the discarded tail is still checked for truncation");
        }
    }
    std::printf(g_fail ? "gguf_reader_test: %d FAILED\n" : "gguf_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
