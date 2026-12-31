// Model-free end-to-end tests for HF tensor enumeration, decoding and rollback.
#include "../../src/inkling2/ink_backend.h"
#include "../../src/inkling2/ink_vision.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <filesystem>
namespace fs = std::filesystem;
static int failed = 0;
#define CHECK(e) do { if (!(e)) { std::fprintf(stderr,"FAIL line %d: %s\n", __LINE__, #e); ++failed; } } while(0)
static void fixture(const fs::path& file, const std::string& dtype, bool short_body) {
    const char* names[] = {"backbone.embeddings.patch_embedding.weight", "backbone.embeddings.position_embedding",
        "backbone.embeddings.class_embedding", "backbone.embeddings.cls_position_embedding", "backbone.ln_pre.weight",
        "proj_in.weight", "proj_out.weight"};
    std::string json = "{";
    for (int i = 0; i < 7; ++i) {
        if (i) json += ",";
        json += "\"model.visual." + std::string(names[i]) + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[1],\"data_offsets\":[" +
                std::to_string(2*i) + "," + std::to_string(2*i+2) + "]}";
    }
    json += "}";
    std::ofstream out(file, std::ios::binary);
    const uint64_t n = json.size(); out.write(reinterpret_cast<const char*>(&n), 8); out << json;
    const uint16_t val = 0x3f80;
    for (int i = 0; i < (short_body ? 6 : 7); ++i) out.write(reinterpret_cast<const char*>(&val),2);
}
int main() {
    auto dir = fs::temp_directory_path()/("strata-ink-stream-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) return 2;
    struct Cleanup { fs::path dir; ~Cleanup(){ std::error_code ec; fs::remove_all(dir, ec); } } cleanup{dir};
    const auto good = dir/"valid.safetensors", bad = dir/"invalid.safetensors", trunc = dir/"short.safetensors";
    fixture(good,"BF16",false); fixture(bad,"I16",false); fixture(trunc,"BF16",true);
    ink2::VisionShardInfo info; std::string err;
    CHECK(ink2::vision_probe(good.string(),info,err)); CHECK(info.T.size() == 7);
    ink2::CpuVisionEncoder cpu;
    CHECK(cpu.load(good.string(),err)); CHECK(cpu.loaded);
    CHECK(!cpu.load(bad.string(),err)); CHECK(!cpu.loaded);
    CHECK(cpu.load(good.string(),err)); CHECK(!cpu.load(trunc.string(),err)); CHECK(!cpu.loaded);
    CHECK(!ink2::vision_probe(bad.string(),info,err)); CHECK(!ink2::vision_probe(trunc.string(),info,err));
    ink2::ImageRec r; r.grid_h = 1; r.grid_w = 2;
    std::vector<int32_t> ids, rows;
    CHECK(ink2::expand_image_pads({1, 8, 2}, 8, {r}, ids, rows, err, 4));
    CHECK(ids == std::vector<int32_t>({1,8,8,2}) && rows == std::vector<int32_t>({-1,0,1,-1}));
    CHECK(!ink2::expand_image_pads({1, 8, 2}, 8, {r}, ids, rows, err, 3));
    if (failed) return 1;
    std::puts("ink_vision_stream_test: ok");
}
