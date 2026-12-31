#include "kfd_hsaco_registry.hpp"
#include <array>
#include <cstdio>
using namespace strata::kfd;
namespace {
int errors=0;
void check(bool value,const char* name) {
    if(!value){std::fprintf(stderr,"FAIL %s\n",name);++errors;}
}
struct Host {
    alignas(64) std::array<uint8_t,4096> bytes{};
    Result<KfdBuffer> alloc_buffer(MemoryDomain domain,uint64_t n,bool) {
        return KfdBuffer{0x100000000ull,0,n,bytes.data(),domain};
    }
};
struct Dims {uint32_t x=1,y=1,z=1,bx=32,by=1,bz=1;};
}
int main() {
    // The native format manifest binds symbol to its actual HSACO. Exact
    // C names (descriptor suffix optional) must not match variants.
    std::vector<HsacoRegistry::LoadedModule> modules{
        {.path="/a/other.hsaco", .kernels={{.symbol="target.kd"}}},
        {.path="/a/native.hsaco", .kernels={{.symbol="target_tail.kd"},{.symbol="target.kd"},
            {.symbol="_ZNabcdeflegacy_kernelXYZ.kd"},{.symbol="_ZNuvwlegacy_kernelXYZ.kd"}}}};
    auto find=[&](std::string_view module,std::string_view symbol,bool legacy=false) {
        return HsacoRegistry::find_module_kernel(modules,module,symbol,legacy);
    };
    check(find("native.hsaco","target")==&modules[1].kernels[1],"module and exact descriptor");
    check(find("native.hsaco","target.kd")==&modules[1].kernels[1],"exact descriptor suffix");
    check(!find("native.hsaco","legacy_kernel"),"legacy substring does not masquerade as exact");
    check(!find("native.hsaco","legacy_kernel",true),"ambiguous legacy symbol");
    check(find("native.hsaco","abcdeflegacy_kernel",true)==&modules[1].kernels[2],"unique legacy symbol");
    check(!find("ive.hsaco","target"),"module basename must match exactly");
    modules.push_back({.path="/b/native.hsaco",.kernels={{.symbol="target.kd"}}});
    check(!find("native.hsaco","target"),"duplicate module ambiguity");
    {
        ExactKernelIndex exact;
        exact.add(modules[0].kernels);
        exact.add(modules[1].kernels);
        check(exact.complete() && exact.find("target.kd")==&modules[0].kernels[0],
            "first loaded exact symbol wins");
        check(!exact.find("target"),"exact index never matches substring");
        exact.clear();
        check(exact.find("target.kd")==nullptr,"borrowed index reset");
    }
    {
        std::array<uint32_t,24> packet{};
        packet.fill(0xdeadbeefu);
        const auto old=packet;
        pm4::StaticIB small{packet.data(),0x1000,0,9};
        small.emit_intra_chain_barrier();
        check(small.failed&&small.size_dw==0&&packet==old,"short barrier cannot partially write");
        small.emit(0);
        check(packet==old,"failed IB rejects subsequent commands");
        pm4::StaticIB short_pad{packet.data(),0x1000,1,1};
        short_pad.finalize();
        check(short_pad.failed&&packet==old,"finalize cannot overrun or loop");
        pm4::StaticIB invalid_addr{packet.data(),0x1000,0,24};
        invalid_addr.emit_gpu_timestamp(0x1004);
        check(invalid_addr.failed&&packet==old,"unaligned timestamp address cannot silently round down");
        std::array<uint32_t,64> ring_mem{};
        volatile uint64_t put=0,bell=0;
        auto failed_stream=invalid_addr;failed_stream.size_dw=8;
        pm4::ComputeRing ring{ring_mem.data(),63,&put,&bell};
        check(!ring.submit_ib_step(failed_stream,0x7000,1)&&put==0&&bell==0,"failed IB cannot publish");
    }
    KfdDriver drv;
    elf::ResolvedKernel good{};
    good.entry_va=0x1000;good.kernarg_size=8;good.kernel_code_properties=8;
    auto reject=[&](elf::ResolvedKernel k,Dims d,uint32_t cap,const char* name) {
        Host host;KernargArena arena;check(bool(arena.init(host,host.bytes.size())),"arena init");
        std::array<uint32_t,128> cmd{};cmd.fill(0xDEADBEEFu);
        const auto before=cmd;
        const auto initial=host.bytes;
        pm4::StaticIB ib{cmd.data(),0x200000000ull,0,cap};
        auto rc=HsacoRegistry::emit_kernel(ib,arena,drv,k,d.x,d.y,d.z,d.bx,d.by,d.bz,uint64_t{7});
        check(!rc&&ib.size_dw==0&&cmd==before&&host.bytes==initial,name);
        auto p=arena.pack(uint64_t{9},elf::Cov5ImplicitArgs{});
        check(p&&p->gpu_va==0x100000000ull,"failed dispatch must not consume kernarg storage");
    };
    reject(good,Dims{.x=0},128,"zero grid");
    reject(good,Dims{.bx=0},128,"zero workgroup");
    reject(good,Dims{.bx=1025},128,"oversized workgroup");
    reject(good,Dims{.bx=512,.by=3},128,"workgroup product overflow limit");
    reject(good,Dims{.bx=65536},128,"workgroup implicit truncation");
    auto k=good;k.entry_va=0;reject(k,{},128,"null entry");
    k=good;k.entry_va=0x1001;reject(k,{},128,"unaligned entry");
    k=good;k.kernarg_size=265;reject(k,{},128,"descriptor larger than explicit + implicit bytes");
    k=good;k.kernarg_preload=uint16_t(1u|(2u<<5));reject(k,{},128,"preload exceeds ABI extent");
    k=good;k.kernel_code_properties|=1u;reject(k,{},128,"unsupported user SGPR property");
    k=good;k.kernarg_size=80;k.kernarg_preload=15;reject(k,{},128,"too many user SGPRs");
    k=good;k.wave32=false;reject(k,{},128,"unsupported Wave64 entry");
    k=good;k.group_segment_fixed_size=abi::kGfx1101LdsMaxBytes+1u;
    reject(k,{},128,"oversized LDS remains dispatch rejection");
    reject(good,{},30,"short command buffer");
    {
        Host small_host;KernargArena small;
        check(bool(small.init(small_host,320)),"one-record arena");
        check(bool(small.pack(uint64_t{1},elf::Cov5ImplicitArgs{})),"one record fits");
        check(small.peek_next_host_ptr()==nullptr,"exhausted arena cannot publish patch pointer");
        check(!small.pack(uint64_t{1},elf::Cov5ImplicitArgs{}),"exhausted arena returns error");
        small.reset();
        check(small.peek_next_host_ptr()!=nullptr,"reset restores patch pointer");
    }
    {
        Host other;KernargArena partial;
        check(bool(partial.init(other,319)),"partial arena");
        check(partial.peek_next_host_ptr()==nullptr,"partial record cannot publish patch pointer");
    }
    {
        Host storage;KernargArena packed;check(bool(packed.init(storage,4096)),"static arena");
        std::array<uint32_t,128> hot_words{},other_words{};
        pm4::StaticIB hot{hot_words.data(),0x200000000ull,0,48};
        pm4::StaticIB other{other_words.data(),0x300000000ull,0,other_words.size()};
        packed.begin_static();
        check(bool(HsacoRegistry::emit_kernel(hot,packed,drv,good,1,1,1,32,1,1,uint64_t{11})),"hot emit");
        check(bool(HsacoRegistry::emit_kernel(other,packed,drv,good,1,1,1,32,1,1,uint64_t{22})),"other emit");
        const auto first_packet=hot_words[0];
        pm4::StaticIB alias{hot.cpu_ptr,hot.gpu_va,0,hot.capacity_dw};
        const auto placed=packed.finish_static({&hot,&alias});
        check(placed.placed==1&&placed.eligible==2&&hot_words[0]==first_packet,
            "unbuilt alias must not overwrite executable hot stream");
    }
    {
        Host storage;KernargArena packed;check(bool(packed.init(storage,4096)),"overlap arena");
        std::array<uint32_t,128> first{},second{};
        pm4::StaticIB one{first.data(),0x400000000ull,0,48};
        pm4::StaticIB two{second.data(),one.gpu_va+64,0,48};
        packed.begin_static();
        check(bool(HsacoRegistry::emit_kernel(one,packed,drv,good,1,1,1,32,1,1,uint64_t{1})),"one emit");
        check(bool(HsacoRegistry::emit_kernel(two,packed,drv,good,1,1,1,32,1,1,uint64_t{2})),"two emit");
        check(packed.finish_static({&one,&two}).placed==0,"overlapping live GPU slices cannot be relocated");
    }
    {
        Host h;KernargArena compact;
        h.bytes.fill(0x5a);
        check(bool(compact.init(h,h.bytes.size())),"compact arena init");
        compact.set_compact_records(true);
        elf::Cov5ImplicitArgs imp{};
        imp.block_count_x=77;
        const auto a=compact.pack(uint64_t{11},imp,8);
        const auto b=compact.pack(uint64_t{22},imp,12);
        check(a&&b&&a->static_bytes==64&&b->gpu_va-a->gpu_va==64,"descriptor-only record uses one cache line");
        check(b&&b->cpu_u32[2]==77u,"partial implicit prefix preserved");
        check(h.bytes[128]==0x5a,"unused implicit bytes untouched");
        auto* patch=compact.peek_next_host_ptr<uint64_t>();
        const auto c=compact.pack(uint64_t{33},imp,8);
        check(c&&patch==reinterpret_cast<const uint8_t*>(c->cpu_u32)&&c->static_bytes==0,
                "mutable record still has stable full allocation");
        const auto d=compact.pack(uint64_t{44},imp,264);
        check(d&&d->gpu_va-c->gpu_va==320&&d->static_bytes==320,"full implicit ABI preserved");
        check(!compact.pack(uint64_t{1},imp,265),"descriptor overflow rejected");
    }
    Host host;KernargArena arena;check(bool(arena.init(host,host.bytes.size())),"valid arena");
    std::array<uint32_t,128> cmd{};
    pm4::StaticIB ib{cmd.data(),0x200000000ull,0,cmd.size()};
    check(bool(HsacoRegistry::emit_kernel(ib,arena,drv,good,1,1,1,32,1,1,uint64_t{7})),"valid dispatch");
    check(ib.size_dw==31,"exact command count");
    {
        std::array<uint32_t,64> ring_words{};ring_words.fill(0xdeadc0de);
        const auto before=ring_words;
        volatile uint64_t read=0,write=60,doorbell=60;
        pm4::StaticIB stream{cmd.data(),0x300000000ull,8,128};
        pm4::ComputeRing ring{ring_words.data(),63,&write,&doorbell,60,&read};
        check(!ring.submit_skipping(stream,{},0x3000,1)&&ring_words==before&&write==60&&doorbell==60,
            "skip submission must check occupied ring before writing packets");
    }
    {
        std::array<uint32_t,64> words{};volatile uint64_t write=0,doorbell=0;
        pm4::StaticIB stream{cmd.data(),0x300000000ull,8,128};
        pm4::ComputeRing ring{words.data(),63,&write,&doorbell};
        auto bad=stream;bad.gpu_va|=1;
        check(!ring.submit_skipping(bad,{},0x3000,1)&&write==0,"unaligned replay address");
        bad=stream;bad.capacity_dw=4;
        check(!ring.submit_skipping(bad,{},0x3000,1)&&write==0,"replay length exceeds stream storage");
        pm4::ComputeRing short_ring{words.data(),15,&write,&doorbell};
        check(!short_ring.submit_ib_pair_step(stream,0x3000,1,false,stream,0x3004,2,true)&&short_ring.put_dw==0,
            "pair must fit even without rptr");
    }

    return errors?1:0;
}
