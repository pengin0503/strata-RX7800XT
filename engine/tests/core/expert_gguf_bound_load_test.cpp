// Model-free cold arena loading, source identity and destination preflight.
#include "gguf_fixture.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/core/pinned.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::core;
using strata::kernels::cpu::ExpertLayout;
namespace {
int checks = 0;
void check(bool ok, const char* description) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
struct Temp {
    fs::path path;
    Temp() {
        const auto n = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("strata-expert-bind-" + std::to_string(n));
        fs::create_directories(path);
    }
    ~Temp() { std::error_code ec; fs::remove_all(path, ec); }
};
constexpr uint64_t H=32, FF=32, NE=2, piece=H*FF*4, blob=3*piece;
void exact(const std::vector<uint8_t>& data, const ExpertLayout& l, const PadMap* pad=nullptr) {
    for (int64_t layer=0;layer<l.n_layers;++layer) for (int64_t e=0;e<l.n_expert;++e) {
        const uint64_t base = pad ? pad->blob_off(layer,e) : l.blob_offset(layer,e);
        for (uint64_t r=0;r<3;++r) for (uint64_t i=0;i<piece;++i)
            if (data[base+r*piece+i] != fixture::pattern(uint8_t(11+layer*3+r),uint64_t(e)*piece+i))
                check(false,"all scattered role bytes match original source");
    }
    check(true,"all scattered role bytes match original source");
}
#if defined(__linux__)
size_t descriptors_to(const fs::path& path) {
    size_t count = 0;
    std::error_code ec;
    for (fs::directory_iterator it("/proc/self/fd",ec), end; !ec && it!=end; it.increment(ec)) {
        std::error_code link_ec;
        const auto target = fs::read_symlink(it->path(), link_ec);
        if (!link_ec && target == path) ++count;
    }
    return count;
}
#endif
}

int main() {
    Temp temp;
    const auto a = temp.path/"a.gguf", b = temp.path/"b.gguf";
    const auto replacement = temp.path/"replacement.gguf";
    const std::vector<fixture::Tensor> ta = {
        {"blk.0.ffn_gate_exps.weight",{H,FF,NE},0,11},
        {"blk.0.ffn_up_exps.weight",{H,FF,NE},0,12},
        {"blk.0.ffn_down_exps.weight",{FF,H,NE},0,13},
        {"blk.1.ffn_down_exps.weight",{FF,H,NE},0,16}};
    const std::vector<fixture::Tensor> tb = {
        {"blk.1.ffn_gate_exps.weight",{H,FF,NE},0,14},
        {"blk.1.ffn_up_exps.weight",{H,FF,NE},0,15}};
    const auto wa = fixture::write(a,{},ta), wb = fixture::write(b,{},tb);
    ExpertLayout l; l.native=true; l.n_layers=2; l.n_expert=NE;
    l.offset={0,NE*blob}; l.bytes={blob,blob}; l.total=2*NE*blob; l.max_blob=blob;
    l.fmt.resize(2);
    for (auto& f:l.fmt) { f.gu_type=0; f.d_type=0; f.n_embd=H; f.n_ff=FF; f.up_off=piece; f.down_off=2*piece; f.bytes=blob; }
    l.gguf_off={wa.data_start+wa.offsets[0], wa.data_start+wa.offsets[1], wa.data_start+wa.offsets[2],
                wb.data_start+wb.offsets[0], wb.data_start+wb.offsets[1], wa.data_start+wa.offsets[3]};
    l.gguf_file={"","","","b.gguf","b.gguf",""};
    std::string error;
    check(check_experts_gguf(a.string(),l,error),"split role tensor extents validate");
    std::vector<uint8_t> dst(l.total,0xcc);
    for (int readers : {1,3,8}) {
        const auto st=load_experts_gguf(a.string(),dst.data(),l,readers);
        check(st.ok && st.bytes==l.total,"checked packed load"); exact(dst,l);
    }
    PadMap pad;
    pad.stride={blob+4096,blob+8192};
    pad.dst_off={0, NE*pad.stride[0]}; pad.total=pad.dst_off[1]+NE*pad.stride[1];
    std::vector<uint8_t> padded(pad.total,0x7b);
    check(load_experts_gguf(a.string(),padded.data(),l,4,false,nullptr,&pad).ok,"checked padded load");
    exact(padded,l,&pad);
    for (size_t j=0;j<2;++j) for (size_t e=0;e<NE;++e)
        for (size_t i=blob;i<pad.stride[j];++i)
            if (padded[pad.blob_off(j,e)+i]!=0x7b) check(false,"padding not written");
    check(true,"padding not written");
    const auto reject = [&](const ExpertLayout& bad, const PadMap* p=nullptr) {
        std::fill(dst.begin(),dst.end(),0xcc);
        const auto st=load_experts_gguf(a.string(),dst.data(),bad,4,false,nullptr,p);
        check(!st.ok && std::all_of(dst.begin(),dst.end(),[](uint8_t x){return x==0xcc;}),
              "invalid roster refused before touching destination");
    };
    auto bad=l; bad.gguf_off[0]+=32; reject(bad);
    bad=l; bad.offset[1]=0; reject(bad);
    bad=l; bad.total-=1; reject(bad);
    bad=l; bad.gguf_file[0]="../outside.gguf"; reject(bad);
    bad=l; bad.fmt[0].down_off+=32; reject(bad);
    auto bad_pad=pad; bad_pad.dst_off[1]=0; reject(l,&bad_pad);
    bad_pad=pad; bad_pad.total=blob; reject(l,&bad_pad);
#if defined(__linux__)
    auto changed=ta; for (auto& t:changed) ++t.seed;
    fixture::write(replacement,{},changed);
    std::atomic<int> ready{0};
    LoadStats loaded;
    std::thread reader([&]{loaded=load_experts_gguf(a.string(),dst.data(),l,4,false,&ready);});
    // Both files must have the original validated GGUF descriptor and its
    // read lease before the readers are allowed to touch any arena page.
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    bool held=false;
    while (std::chrono::steady_clock::now()<deadline) {
        if (descriptors_to(a)>=2 && descriptors_to(b)>=2) { held=true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (held) { fs::rename(a,temp.path/"old.gguf"); fs::rename(replacement,a); }
    ready.store(INT_MAX,std::memory_order_release);
    reader.join();
    check(held && loaded.ok,"readers retain a validated FD per shard across pathname replacement");
    exact(dst,l);
    ready.store(0);
    std::thread altered([&]{loaded=load_experts_gguf(a.string(),dst.data(),l,4,false,&ready);});
    bool opened=false;
    const auto limit=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while (std::chrono::steady_clock::now()<limit) {
        if (descriptors_to(a)>=2 && descriptors_to(b)>=2) { opened=true; break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (opened) {
        // Same inode/size but changed contents while the loader is waiting.
        std::fstream f(a,std::ios::binary|std::ios::in|std::ios::out);
        f.seekp(wa.data_start+wa.offsets[0]);
        const char modified=123; f.write(&modified,1); f.close();
        fs::last_write_time(a, fs::last_write_time(a)+std::chrono::seconds(1));
    }
    ready.store(INT_MAX,std::memory_order_release);
    altered.join();
    check(opened && !loaded.ok && loaded.bytes==0 && loaded.error.find("changed during arena load")!=std::string::npos,
          "in-place source mutation cannot publish a mixed-generation arena");
#endif
    std::printf("expert_gguf_bound_load_test: %d checks passed\n", checks);
}
