// Ordinary model payload and interrupted-file-copy checks.
#include "engine/src/image/vae/safetensors_lite.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>

int main() {
    using namespace strata::image;
    namespace fs = std::filesystem;
    const auto name = fs::temp_directory_path() / ("strata-safetensors-read-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Remove {
        fs::path path;
        ~Remove() { std::error_code ec; fs::remove(path, ec); }
    } remove{name};
    const std::string header = R"({"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"U8","shape":[4],"data_offsets":[3,7]}})";
    const std::vector<unsigned char> payload{1, 2, 3, 4, 5, 6, 7};
    const auto write = [&](const std::string& text) {
        std::ofstream out(name, std::ios::binary | std::ios::trunc);
        for (unsigned i = 0; i < 8; ++i) out.put(char((uint64_t(text.size()) >> (i * 8)) & 255));
        out << text;
        out.write(reinterpret_cast<const char*>(payload.data()), payload.size());
        assert(out.good());
    };
    write(header);
    const auto path = name.string();
    StFile file;
    assert(st_read_header(path, file).empty());
    std::vector<unsigned char> whole, one;
    assert(st_read_all(path, file, whole).empty() && whole == payload);
    assert(st_read_tensor(path, file, file.tensors.at("b"), one).empty());
    assert(one == std::vector<unsigned char>({4, 5, 6, 7}));
    for (int threads : {0, 1, 2, 3, 16, 64}) {
        std::unique_ptr<unsigned char[]> bytes;
        size_t size = 0;
        assert(st_read_all_parallel(path, file, bytes, size, threads).empty());
        assert(size == payload.size() && std::equal(payload.begin(), payload.end(), bytes.get()));
    }
#if !defined(_WIN32)
    // A valid parsed header followed by a file copy that has not finished.
    fs::resize_file(name, file.data_start + 5);
    whole.assign({17, 23});
    one.assign({19});
    assert(!st_read_all(path, file, whole).empty() && whole == std::vector<unsigned char>({17, 23}));
    assert(!st_read_tensor(path, file, file.tensors.at("b"), one).empty() && one == std::vector<unsigned char>({19}));
    std::unique_ptr<unsigned char[]> bytes(new unsigned char[1]{43});
    const auto old = bytes.get();
    size_t size = 1;
    assert(!st_read_all_parallel(path, file, bytes, size, 4).empty());
    assert(size == 1 && bytes.get() == old && bytes[0] == 43);
    assert(!st_read_all_parallel(path + ".absent", file, bytes, size, 4).empty());
    assert(size == 1 && bytes.get() == old && bytes[0] == 43);
    write(header);
    assert(st_read_all_parallel(path, file, bytes, size, 4).empty());
    assert(size == payload.size() && std::equal(payload.begin(), payload.end(), bytes.get()));
#endif
    const auto old_start = file.data_start;
    for (const std::string invalid : {
            R"({"a":{"dtype":"U8","shape":[3]}})",
            R"({"a":{"dtype":"F32","shape":[200],"data_offsets":[0,4]}})",
            R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[3,7]}})",
            R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[7,8]}})",
            R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"\u0061":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})",
            R"({"\q":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
            R"({"\ud800":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
            R"({"__metadata__":{"x":banana},"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
            R"({"__metadata__":{},"__metadata__":{} })",
            R"({"a":{"dtype":"U8","shape":[01],"data_offsets":[0,1]}})",
            R"({"":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})",
            R"({"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}} extra)",
            R"({"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]}})",
         }) {
        write(invalid);
        assert(!st_read_header(path, file).empty());
        assert(file.data_start == old_start && file.tensors.size() == 2 && file.tensors.at("b").end == 7);
    }
    write(R"({"\u0061\uD83D\uDE00":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})");
    assert(st_read_header(path,file).empty());
    assert(file.tensors.count("a\xf0\x9f\x98\x80") == 1);
    write(header + "  ");
    assert(st_read_header(path, file).empty() && file.tensors.size() == 2);
#if !defined(_WIN32)
    // Renaming a different file over the validated path must not pair old
    // offsets with unrelated weights, even when its size matches.
    const auto displaced = name.string() + ".old";
    Remove remove_old{displaced};
    fs::rename(name,displaced);
    write(header + "  ");
    assert(!st_read_tensor(path,file,file.tensors.at("a"),one).empty());
    assert(st_read_header(path,file).empty());
    assert(st_read_tensor(path,file,file.tensors.at("a"),one).empty());
#endif
    uint64_t empty_bytes = 99;
    assert(strata::common::compute_exact_safetensors_byte_length("F32",{UINT64_MAX,UINT64_MAX,0},empty_bytes));
    assert(empty_bytes == 0);

}
