#pragma once
#include "glimmer_weight_loader.hpp"
#include <cassert>
#include <fstream>
#include <filesystem>
#include <chrono>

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
