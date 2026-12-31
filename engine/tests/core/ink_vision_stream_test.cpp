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
// Tiny two-layer F16 model: the full CPU encoder executes (not just
// directory inspection). Its actual widths differ from the shipped model.
static void tiny_fixture(const fs::path& dir) {
    fs::create_directory(dir);
    std::ofstream(dir/"config.json") << R"({"vision_config":{"hidden_size":8,"num_hidden_layers":2,"num_attention_heads":2,"patch_size":2,"spatial_merge_size":2,"posemb_grid_size":3,"projection_hidden_dim":10,"text_hidden_size":6,"mlp_ratio":2}})";
    std::vector<std::pair<std::string,int>> t;
    auto add=[&](std::string k,int n){t.emplace_back("model.visual."+k,n);};
    for(auto [k,n]:std::initializer_list<std::pair<const char*,int>>{{"class_embedding",8},{"cls_position_embedding",8},{"patch_embedding.weight",96},{"position_embedding",72}})
        add(std::string("backbone.embeddings.")+k,n);
    add("backbone.ln_pre.weight",8);add("backbone.ln_pre.bias",8);
    add("proj_in.weight",320);add("proj_out.weight",60);
    for(int layer=0;layer<2;++layer) {
        const std::string l="backbone.layers."+std::to_string(layer)+".";
        for(const char* k:{"ln_1.weight","ln_1.bias","ln_2.weight","ln_2.bias","ls_1.gamma","ls_2.gamma"})add(l+k,8);
        for(const char* k:{"q_proj","k_proj","v_proj","out_proj"}) {
            add(l+"self_attn."+k+".weight",64);add(l+"self_attn."+k+".bias",8);
        }
        add(l+"mlp.c_fc.weight",128);add(l+"mlp.c_fc.bias",16);
        add(l+"mlp.c_proj.weight",128);add(l+"mlp.c_proj.bias",8);
    }
    std::string json="{"; size_t off=0;
    for(const auto& [name,n]:t) {
        if(off) json+=",";
        json+="\""+name+"\":{\"dtype\":\"F16\",\"shape\":["+std::to_string(n)+"],\"data_offsets\":["+
              std::to_string(off)+","+std::to_string(off+size_t(n)*2)+"]}";
        off+=size_t(n)*2;
    }
    json+="}";
    std::ofstream out(dir/"model.safetensors",std::ios::binary);
    const uint64_t header=json.size();out.write(reinterpret_cast<const char*>(&header),8);out<<json;
    unsigned j=0;
    for(const auto& [name,n]:t) for(int i=0;i<n;++i) {
        const uint16_t v=ink2::f32_to_fp16((float(int(j++%73)-36))/256.0f);
        out.write(reinterpret_cast<const char*>(&v),2);
    }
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
    ink2::ImageRec malformed; malformed.grid_h=malformed.grid_w=1;malformed.pixel_values.resize(40*40*3);
    std::vector<float> embedding;
    CHECK(!cpu.encode(malformed,embedding,err)); // loaded tensor count is insufficient for actual execution
    tiny_fixture(dir/"tiny");
    CHECK(cpu.load((dir/"tiny"/"model.safetensors").string(),err));
    ink2::ImageRec small;small.grid_h=2;small.grid_w=3;small.pixel_values.resize(2*3*4*4*3);
    for(size_t i=0;i<small.pixel_values.size();++i)small.pixel_values[i]=float(int(i%31)-15)/16;
    CHECK(cpu.encode(small,embedding,err));CHECK(embedding.size()==36);
    CHECK(std::all_of(embedding.begin(),embedding.end(),[](float x){return std::isfinite(x);}));
    std::vector<float> again;CHECK(cpu.encode(small,again,err));CHECK(embedding==again);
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
