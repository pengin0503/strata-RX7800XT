#pragma once

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

namespace strata::prefill {

// The final residual slab only contains the most recently completed
// chunk. Its live size doesn't follow (prompt_rows % configured_chunk):
// a warm first chunk, shorter tail, or cooperative yield changes it.
struct PrefillDebugTail {
    int64_t row = -1, pos = -1;

    constexpr void complete(int64_t start, int64_t rows) {
        if (start < 0 || rows <= 0 || rows - 1 > INT64_MAX - start) return;
        row = rows - 1;
        pos = start + row;
    }
};

// fclose can report an error after apparently successful buffered writes.
// Do not let a partial diagnostic file stand for a successful observation.
template<class Emit>
bool write_prefill_dump(const char* path, const char* mode, const char* label, std::string& err, Emit&& emit) {
    if (!path || !mode || !label) { err = "prefill dump: null argument"; return false; }
    struct Close {
        void operator()(std::FILE* f) const { (void) std::fclose(f); }
    };
    std::unique_ptr<std::FILE, Close> file(std::fopen(path, mode));
    if (!file) { err = std::string(label) + ": open failed"; return false; }
    const bool emitted = emit(file.get());
    const bool closed = std::fclose(file.release()) == 0;
    if (!emitted || !closed) {
        if (err.empty()) err = std::string(label) + ": write failed";
        return false;
    }
    return true;
}

}  // namespace strata::prefill
