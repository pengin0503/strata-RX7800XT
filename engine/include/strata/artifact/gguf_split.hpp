// include/strata/artifact/gguf_split.hpp - the shards of a split model.  Separate from gguf_reader.hpp, which
// includes <windows.h>, so any translation unit can resolve a model's shards.
//
// From eddoursul/Strata 8029fa9 (gguf_split_paths), with one change of contract: upstream's model_shards()
// skipped a shard it could not open and returned the rest, so a download that was still running (or a shard
// deleted by hand) produced a model with some layers missing and an error much later, or none.  A missing shard
// is now an error that names it.
#pragma once

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata {

// Split models: `<name>-00001-of-0000N.gguf` ... `<name>-0000N-of-0000N.gguf`, as llama.cpp's gguf-split names
// them.  Given ANY shard's path, the shards in split order (the metadata shard, 00001, first); a file without that
// suffix is a model of one shard.  Only the five digits of the shard number are rewritten, so the directory and
// the stem are the caller's own spelling (a symlinked Hugging Face snapshot keeps its split names).  Throws when
// a shard is missing.
inline std::vector<std::string> gguf_split_paths(const std::string& any) {
    static const char tag[] = "-of-";
    const std::size_t at = any.rfind(tag);
    // "...-NNNNN-of-MMMMM.gguf": non-empty stem, five digits before the tag, five after it, then ".gguf"
    auto eq_gguf_icase = [&](std::size_t off) {
        static constexpr char kExt[5] = {'.', 'g', 'g', 'u', 'f'};
        for (std::size_t i = 0; i < 5; ++i) {
            char c = any[off + i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
            if (c != kExt[i]) return false;
        }
        return true;
    };
    if (at == std::string::npos || at < 7 || any[at - 7] == '/' || any[at - 7] == '\\' ||
        any[at - 6] != '-' || any.size() != at + 4 + 5 + 5 || !eq_gguf_icase(at + 9))
        return {any};
    int no = 0, n = 0;
    for (std::size_t i = 0; i < 5; ++i) {
        const char a = any[at - 5 + i], b = any[at + 4 + i];
        if (a < '0' || a > '9' || b < '0' || b > '9') return {any};
        no = no * 10 + (a - '0');
        n = n * 10 + (b - '0');
    }
    if (n < 1 || no < 1 || no > n) return {any};
    std::vector<std::string> out;
    for (int i = 1; i <= n; ++i) {
        char num[12];
        std::snprintf(num, sizeof num, "%05d", i);
        std::string p = any;
        p.replace(at - 5, 5, num);
#if defined(__cpp_char8_t)
        const std::filesystem::path fsp(std::u8string_view(reinterpret_cast<const char8_t*>(p.data()), p.size()));
#else
        const std::filesystem::path fsp = std::filesystem::u8path(p);
#endif
        std::error_code ec;
        if (!std::filesystem::is_regular_file(fsp, ec) || ec || !std::ifstream(fsp, std::ios::binary))
            throw std::runtime_error("missing model shard " + p + " (shard " + std::to_string(i) + " of " +
                                     std::to_string(n) + "; is the download complete?)");
        if (i == 1 && n > 1 && n <= 1024) out.reserve(static_cast<std::size_t>(n));
        out.push_back(std::move(p));
    }
    return out;
}

}  // namespace strata
