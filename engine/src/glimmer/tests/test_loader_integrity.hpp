#pragma once
#include "glimmer_weight_loader.hpp"
#include <cassert>
#include <fstream>
#include <filesystem>
#include <chrono>


inline void test_glimmer_swa_pattern_bool_array() {
    using namespace strata::glimmer;
    using namespace strata::glimmer::loader;
    namespace fs=std::filesystem;
    std::string err;
    const auto path=fs::temp_directory_path()/("strata-swa-pattern-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count())+".gguf");
    struct Cleanup {fs::path path; ~Cleanup(){std::error_code ec;fs::remove(path,ec);}} cleanup{path};
    const auto write=[&](const std::vector<uint8_t>& bytes) {
        std::ofstream f(path,std::ios::binary|std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
        assert(f.good());
    };

    std::vector<uint8_t> real_pattern;
    real_pattern.reserve(52U);
    for (int i=0;i<13;++i) {
        real_pattern.push_back(1U); real_pattern.push_back(1U);
        real_pattern.push_back(1U); real_pattern.push_back(0U);
    }
    const auto make_array_header=[&](uint32_t layers,bool array_first,
                                     const std::vector<uint8_t>& pattern) {
        SyntheticGgufBuilder b(32U);
        b.add_kv_string("general.architecture","muse-glimmer");
        if (array_first) {
            b.add_kv_bool_array("muse-glimmer.attention.sliding_window_pattern",pattern);
            b.add_kv_u32("muse-glimmer.block_count",layers);
        } else {
            b.add_kv_u32("muse-glimmer.block_count",layers);
            b.add_kv_bool_array("muse-glimmer.attention.sliding_window_pattern",pattern);
        }
        return b.build();
    };

    // Real header form: type 9 array of type 7 bools, length 52, [1,1,1,0]x13.
    // block_count intentionally follows the array in this ordering.
    const auto good=make_array_header(52U,true,real_pattern);
    GlimmerGgufSummary summary;
    assert(inspect_glimmer_gguf_bytes(good,summary,err));
    assert(summary.is_muse_glimmer);
    assert(summary.parsed_config.has_swa_pattern);
    assert(summary.parsed_config.swa_pattern.size()==52U);
    assert(summary.parsed_config.global_layer_count()==13U);
    assert(summary.parsed_config.matches_fixed_layer_layout(&err));
    for (uint32_t l=0;l<52U;++l) {
        assert(summary.parsed_config.layer_is_global(l)==GlimmerConfig::is_global_layer(l));
    }

    // Same bytes through the file path and the other key ordering.
    const auto good_reversed=make_array_header(52U,false,real_pattern);
    write(good_reversed);
    GlimmerGgufSummary file_summary;
    assert(inspect_glimmer_gguf(path.string(),file_summary,err));
    assert(file_summary.parsed_config.has_swa_pattern);
    assert(file_summary.parsed_config.global_layer_count()==13U);
    GlimmerModelWeightMap file_map;
    assert(file_map.load_file(path.string(),ArtifactKind::kTargetModel,err));
    assert(file_map.summary.parsed_config.matches_fixed_layer_layout(&err));
    // Same bytes through the memory-mapped loader path.
    MappedGgufFile memory;
    memory.open_from_memory(good);
    GlimmerModelWeightMap memory_map;
    assert(memory_map.load_from_mapped(std::move(memory),ArtifactKind::kTargetModel,err));
    assert(memory_map.summary.parsed_config.has_swa_pattern);
    assert(memory_map.summary.parsed_config.swa_pattern==real_pattern);
    assert(memory_map.summary.parsed_config.matches_fixed_layer_layout(&err));

    // Integer period 4 and omitted keys keep the existing behavior.
    {
        SyntheticGgufBuilder b(32U);
        b.add_kv_string("general.architecture","muse-glimmer");
        b.add_kv_u32("muse-glimmer.block_count",52U);
        b.add_kv_u32("muse-glimmer.attention.sliding_window_pattern",4U);
        GlimmerGgufSummary s;
        assert(inspect_glimmer_gguf_bytes(b.build(),s,err));
        assert(!s.parsed_config.has_swa_pattern);
        assert(s.parsed_config.global_period==4U);
        assert(s.parsed_config.global_layer_count()==13U);
        assert(s.parsed_config.matches_fixed_layer_layout(&err));
        for (uint32_t l=0;l<52U;++l) {
            assert(s.parsed_config.layer_is_global(l)==GlimmerConfig::is_global_layer(l));
        }
    }
    {
        SyntheticGgufBuilder b(32U);
        b.add_kv_string("general.architecture","muse-glimmer");
        b.add_kv_u32("muse-glimmer.block_count",52U);
        GlimmerGgufSummary s;
        assert(inspect_glimmer_gguf_bytes(b.build(),s,err));
        assert(!s.parsed_config.has_swa_pattern);
        assert(s.parsed_config.global_period==GlimmerConfig::kGlobalPeriod);
        assert(s.parsed_config.global_layer_count()==13U);
        assert(s.parsed_config.matches_fixed_layer_layout(&err));
    }

    // Recognition is not gated on 52 layers or period 4: a consistent 8-layer
    // array is read, while the fixed graph check refuses to execute it.
    {
        const std::vector<uint8_t> pattern8{1U,1U,1U,0U,1U,1U,1U,0U};
        GlimmerGgufSummary s;
        assert(inspect_glimmer_gguf_bytes(make_array_header(8U,true,pattern8),s,err));
        assert(s.parsed_config.num_layers==8U);
        assert(s.parsed_config.global_layer_count()==2U);
        assert(s.parsed_config.layer_is_global(3U) && s.parsed_config.layer_is_global(7U));
        assert(!s.parsed_config.layer_is_global(2U));
        std::string layout_err;
        assert(!s.parsed_config.matches_fixed_layer_layout(&layout_err));
        assert(!layout_err.empty());

        SyntheticGgufBuilder b(32U);
        b.add_kv_string("general.architecture","muse-glimmer");
        b.add_kv_u32("muse-glimmer.block_count",8U);
        b.add_kv_u32("muse-glimmer.attention.sliding_window_pattern",2U);
        GlimmerGgufSummary si;
        assert(inspect_glimmer_gguf_bytes(b.build(),si,err));
        assert(si.parsed_config.global_layer_count()==4U);
        assert(!si.parsed_config.matches_fixed_layer_layout(&layout_err));
    }

    // Last layer differs: recognized as a valid array but not handed to the
    // fixed graph layout.
    {
        auto altered=real_pattern;
        altered[51]=1U;  // layer 51 is global (0) in the fixed 3:1 layout
        GlimmerGgufSummary s;
        assert(inspect_glimmer_gguf_bytes(make_array_header(52U,true,altered),s,err));
        assert(s.parsed_config.has_swa_pattern);
        assert(s.parsed_config.global_layer_count()==12U);
        std::string layout_err;
        assert(!s.parsed_config.matches_fixed_layer_layout(&layout_err));
        assert(!layout_err.empty());
    }

    // Invalid arrays: layer-count mismatch, bool value 2, truncation, and a
    // non-bool element type all fail without publishing partial results.
    {
        GlimmerGgufSummary bad;
        bad.model_name="keep-me";
        assert(!inspect_glimmer_gguf_bytes(make_array_header(52U,true,
            std::vector<uint8_t>(real_pattern.begin(),real_pattern.begin()+51)),bad,err));
        assert(bad.model_name=="keep-me" && !bad.parsed_config.has_swa_pattern);
    }
    {
        auto longer=real_pattern;
        longer.push_back(1U);
        GlimmerGgufSummary bad;
        assert(!inspect_glimmer_gguf_bytes(make_array_header(52U,true,longer),bad,err));
    }
    {
        auto with_two=real_pattern;
        with_two[5]=2U;
        GlimmerGgufSummary bad;
        assert(!inspect_glimmer_gguf_bytes(make_array_header(52U,true,with_two),bad,err));
    }
    {
        const auto truncated_source=make_array_header(52U,false,real_pattern);
        auto truncated=truncated_source;
        assert(truncated.size()>33U);
        truncated.resize(truncated.size()-33U);
        GlimmerGgufSummary bad;
        assert(!inspect_glimmer_gguf_bytes(truncated,bad,err));
        write(truncated);
        GlimmerGgufSummary file_bad;
        assert(!inspect_glimmer_gguf(path.string(),file_bad,err));
    }
    {
        SyntheticGgufBuilder b(32U);
        b.add_kv_string("general.architecture","muse-glimmer");
        b.add_kv_u32("muse-glimmer.block_count",52U);
        b.add_kv_u32_array("muse-glimmer.attention.sliding_window_pattern",
                           std::vector<uint32_t>(52U,1U));
        GlimmerGgufSummary bad;
        assert(!inspect_glimmer_gguf_bytes(b.build(),bad,err));
    }

    // DFlash metadata (including its own bool array keys) is unchanged.
    {
        SyntheticGgufBuilder b(32U);
        b.add_kv_string("general.architecture","dflash");
        b.add_kv_u32("dflash.context_length",256U);
        b.add_kv_bool_array("dflash.attention.sliding_window_pattern",
                            std::vector<uint8_t>(5U,1U));
        GlimmerGgufSummary s;
        assert(inspect_glimmer_gguf_bytes(b.build(),s,err));
        assert(s.is_dflash_drafter && !s.is_muse_glimmer);
        assert(!s.parsed_config.has_swa_pattern);
    }
}

inline void test_glimmer_loader_integrity_r11() {
    using namespace strata::glimmer;
    using namespace strata::glimmer::loader;
    namespace fs=std::filesystem;
    const auto path=fs::temp_directory_path()/("strata-r11-mapped-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {fs::path path; ~Cleanup(){std::error_code ec;fs::remove(path,ec);fs::remove(path.string()+".old",ec);}} cleanup{path};
    const auto make=[&](std::string name,uint8_t marker) {
        SyntheticGgufBuilder b;
        b.add_kv_string("general.name","model");
        b.add_tensor(std::move(name),mckp::GgmlType::kF32,{16},std::vector<uint8_t>(64,marker));
        return b.build();
    };
    const auto write=[&](const auto& bytes) {
        std::ofstream f(path,std::ios::binary|std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
        assert(f.good());
    };
    auto old=make("tensor_a",77); auto replacement=make("tensor_b",88);
    assert(old.size()==replacement.size());
    write(old);
    std::string err;
    MappedGgufFile mapped;
    assert(mapped.open(path.string(),true,&err));
    fs::rename(path,path.string()+".old");
    write(replacement);
    GlimmerModelWeightMap model;
    assert(model.load_from_mapped(std::move(mapped),ArtifactKind::kTargetModel,err,false));
    assert(model.find("tensor_a") && !model.find("tensor_b"));
    assert(model.find("tensor_a")->payload()[0]==77);
#if defined(__linux__)
    fs::remove(path);
    assert(model.file.drop_page_cache()); // same open file description, even after replacement was removed
#endif
    MappedGgufFile memory;
    memory.open_from_memory(old);
    assert(model.load_from_mapped(std::move(memory),ArtifactKind::kTargetModel,err,false));

    GlimmerGgufSummary published;
    assert(inspect_glimmer_gguf_bytes(old,published,err) && published.model_name=="model");
    for (int bad=0;bad<5;++bad) {
        SyntheticGgufBuilder b;
        if(bad==0) {b.add_kv_string("general.name","first");b.add_kv_string("general.name","second");}
        if(bad==1) b.add_kv_string("general.alignment","bad");
        if(bad==2) b.add_kv_string("muse-glimmer.embedding_length","bad");
        if(bad==3) b.add_tensor("badshape",mckp::GgmlType::kQ4_0,{33},std::vector<uint8_t>(36));
        if(bad==4) b.add_tensor("trunc",static_cast<mckp::GgmlType>(6),{32},std::vector<uint8_t>(1));
        assert(!inspect_glimmer_gguf_bytes(b.build(),published,err));
        assert(published.model_name=="model" && published.tensors.size()==1);
    }

    // Exercise both physical order arms and overlap detection. The
    // same descriptors with swapped offsets are valid; overlap is not.
    SyntheticGgufBuilder pair;
    pair.add_tensor("a",mckp::GgmlType::kF32,{16},std::vector<uint8_t>(64,11));
    pair.add_tensor("b",mckp::GgmlType::kF32,{16},std::vector<uint8_t>(64,22));
    auto bytes=pair.build();
    const auto try_offsets=[&](uint64_t a,uint64_t b,bool valid,uint8_t first,uint8_t second) {
        auto copy=bytes;
        // Header is 24 bytes; nameLen+name+rank+dim+type=25 bytes per entry.
        const size_t off1=24+25,off2=24+33+25;
        std::memcpy(copy.data()+off1,&a,sizeof(a));
        std::memcpy(copy.data()+off2,&b,sizeof(b));
        MappedGgufFile m; m.open_from_memory(std::move(copy));
        const bool ok=model.load_from_mapped(std::move(m),ArtifactKind::kTargetModel,err);
        assert(ok==valid);
        if(valid) assert(model.find("a")->payload()[0]==first && model.find("b")->payload()[0]==second);
    };
    try_offsets(0,64,true,11,22);
    try_offsets(64,0,true,22,11);
    try_offsets(0,32,false,0,0);
    try_offsets(32,0,false,0,0);

#if defined(__unix__) || defined(__APPLE__)
    // A named pipe is not a model file and must not block before fstat.
    fs::remove(path);
    assert(::mkfifo(path.c_str(),0600)==0);
    strata::common::RoFileDescriptor fd;
    assert(!fd.open(path.string()));
#endif
}
