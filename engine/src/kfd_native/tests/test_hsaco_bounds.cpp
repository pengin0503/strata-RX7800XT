// Executable code object admission must fail before allocating or dispatching
// malformed input. Host-only fixtures plus optional real ROCm HSACO files.
#include "hsaco_elf_loader.hpp"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>
#include <sys/wait.h>
#include <signal.h>
using namespace strata::kfd;
using namespace strata::kfd::elf;
namespace {
int errors=0;
void check(bool value,const char* name) {
    if(!value){std::fprintf(stderr,"FAIL %s\n",name);++errors;}
}
template<class T> void put(std::vector<uint8_t>& f,size_t off,const T& v) {
    assert(off<=f.size()&&sizeof(T)<=f.size()-off);
    std::memcpy(f.data()+off,&v,sizeof(v));
}
template<class T> T get(const std::vector<uint8_t>& f,size_t off) {
    T x{};std::memcpy(&x,f.data()+off,sizeof(x));return x;
}
constexpr size_t phoff=64, payload=256, symoff=800, stroff=960, relaoff=1000, shoff=1100;
constexpr uint64_t vaddr=0x1000;
std::vector<uint8_t> good() {
    std::vector<uint8_t> f(1600);
    Elf64_Ehdr h{};std::memcpy(h.e_ident,ELFMAG,SELFMAG);
    h.e_ident[EI_CLASS]=ELFCLASS64;h.e_ident[EI_DATA]=ELFDATA2LSB;
    h.e_ident[EI_VERSION]=EV_CURRENT;h.e_ident[EI_OSABI]=64;h.e_ident[EI_ABIVERSION]=3;
    h.e_machine=EM_AMDGPU;h.e_type=ET_DYN;h.e_version=EV_CURRENT;h.e_flags=0x46;
    h.e_ehsize=sizeof(h);h.e_phoff=phoff;h.e_phnum=1;h.e_phentsize=sizeof(Elf64_Phdr);
    h.e_shoff=shoff;h.e_shnum=5;h.e_shentsize=sizeof(Elf64_Shdr);put(f,0,h);
    Elf64_Phdr p{};p.p_type=PT_LOAD;p.p_flags=PF_R|PF_X;p.p_offset=payload;p.p_vaddr=vaddr;
    p.p_memsz=p.p_filesz=512;p.p_align=256;put(f,phoff,p);
    AmdhsaKernelDescriptor kd{};kd.kernel_code_entry_byte_offset=256;kd.kernel_code_properties=(1u<<10);
    put(f,payload,kd);
    Elf64_Shdr data{};data.sh_type=SHT_PROGBITS;data.sh_addr=vaddr;data.sh_offset=payload;data.sh_size=512;
    data.sh_flags=SHF_ALLOC|SHF_EXECINSTR;put(f,shoff+64,data);
    Elf64_Shdr syms{};syms.sh_type=SHT_DYNSYM;syms.sh_offset=symoff;syms.sh_size=2*sizeof(Elf64_Sym);
    syms.sh_link=3;syms.sh_entsize=sizeof(Elf64_Sym);put(f,shoff+128,syms);
    Elf64_Sym sym{};sym.st_name=1;sym.st_info=ELF64_ST_INFO(STB_GLOBAL,STT_OBJECT);
    sym.st_shndx=1;sym.st_value=vaddr;sym.st_size=sizeof(kd);put(f,symoff+24,sym);
    Elf64_Shdr strs{};strs.sh_type=SHT_STRTAB;strs.sh_offset=stroff;strs.sh_size=6;
    put(f,shoff+192,strs); std::memcpy(f.data()+stroff,"\0x.kd\0",6);
    Elf64_Shdr rela{};rela.sh_type=SHT_RELA;rela.sh_offset=relaoff;rela.sh_entsize=sizeof(Elf64_Rela);
    rela.sh_link=2;rela.sh_size=sizeof(Elf64_Rela);put(f,shoff+256,rela);
    Elf64_Rela rel{};rel.r_info=ELF64_R_INFO(0,kR_AMDGPU_RELATIVE64);rel.r_offset=vaddr+128;put(f,relaoff,rel);
    return f;
}
struct MockImage {
    std::vector<uint8_t> mem;
    int allocations=0;
    Result<LoadedHsaco> load(std::span<const uint8_t> file) {
        return load_hsaco_pt_load(file,[&](uint64_t n,uint64_t){
            ++allocations;
            if(n>1u<<24)return std::pair<uint64_t,uint8_t*>{0,nullptr};
            mem.assign(n,0);return std::pair<uint64_t,uint8_t*>{0x100000000ull,mem.data()};
        });
    }
};
void check_load_fail(std::vector<uint8_t> f,const char* name) {
    MockImage a;auto r=a.load(f);check(!r&&a.allocations==0,name);
}
void check_resolve_fail(std::vector<uint8_t> f,const char* name) {
    MockImage a;auto r=a.load(f);
    check(r&&!resolve_hsaco_kernels(f,*r),name);
}
}
int main(int argc,char**argv) {
    auto base=good();
    MockImage image;auto loaded=image.load(base);
    check(bool(loaded),"valid ELF load");auto valid=resolve_hsaco_kernels(base,*loaded);
    check(valid&&valid->size()==1&&(*valid)[0].entry_va==loaded->load_bias+vaddr+256,"valid resolver");
    {
        auto f=base;auto h=get<Elf64_Ehdr>(f,0);h.e_phnum=2;put(f,0,h);
        auto seg=get<Elf64_Phdr>(f,phoff);seg.p_memsz=576;put(f,phoff,seg);
        seg.p_vaddr=vaddr+768;seg.p_offset=900;seg.p_align=1;
        seg.p_flags=PF_R;seg.p_filesz=16;seg.p_memsz=64;put(f,phoff+sizeof(seg),seg);
        std::memset(f.data()+900,0x31,16);
        std::vector<uint8_t> actual;
        auto image=load_hsaco_pt_load(f,[&](uint64_t n,uint64_t){
            actual.assign(n,0xa5);
            return std::pair<uint64_t,uint8_t*>{0x100000000ull,actual.data()};
        },false);
        check(bool(image),"dirty HSACO allocation load");
        if(image) {
            std::vector<uint8_t> expected(actual.size(),0);
            std::memcpy(expected.data()+vaddr-image->min_vaddr,f.data()+payload,512);
            std::memcpy(expected.data()+vaddr+768-image->min_vaddr,f.data()+900,16);
            check(actual==expected,"gaps/BSS/prefetch tail zero, files copied exactly once");
        }
    }
    {
        auto f=base;auto kd=get<AmdhsaKernelDescriptor>(f,payload);
        kd.group_segment_fixed_size=abi::kGfx1101LdsMaxBytes+1;
        put(f,payload,kd);MockImage a;auto image=a.load(f);
        auto kernels=resolve_hsaco_kernels(f,*image);
        check(kernels&&kernels->size()==1,"unused oversized descriptor is admitted; dispatch validates LDS");
        check(!validate_gfx1101_descriptor(kd),"physical LDS limit remains");
    }
    auto header=[&](auto tweak,const char* name){
        auto f=base;auto h=get<Elf64_Ehdr>(f,0);tweak(h);put(f,0,h);check_load_fail(f,name);
    };
    header([](auto& h){h.e_ident[EI_DATA]=ELFDATA2MSB;},"wrong endian");
    header([](auto& h){h.e_flags=0x41;},"wrong gfx target");
    header([](auto& h){h.e_ident[EI_ABIVERSION]=4;},"wrong code object version");
    header([](auto& h){h.e_type=ET_REL;},"wrong ELF type");
    auto segment=[&](auto tweak,const char* name){
        auto f=base;auto p=get<Elf64_Phdr>(f,phoff);tweak(p);put(f,phoff,p);check_load_fail(f,name);
    };
    segment([](auto& p){p.p_offset=1550;},"truncated PT_LOAD before allocation");
    segment([](auto& p){p.p_vaddr=UINT64_MAX-511; p.p_memsz=511; p.p_filesz=256;},"prefetch addition overflow");
    segment([](auto& p){p.p_vaddr=UINT64_MAX-8191;p.p_memsz=8191;p.p_flags=PF_R|PF_X;},"page alignment overflow");
    segment([](auto& p){p.p_align=4097;},"invalid alignment");
    // Two segments: normal executable plus a far non-executable segment.
    // Code-tail alignment is valid but full image rounding must reject wrap.
    {
        auto f=base;auto h=get<Elf64_Ehdr>(f,0);h.e_phnum=2;put(f,0,h);
        auto p=get<Elf64_Phdr>(f,phoff);p.p_vaddr=0;put(f,phoff,p);
        p.p_flags=PF_R;p.p_vaddr=UINT64_MAX-4095;
        p.p_filesz=0;p.p_memsz=4095;p.p_offset=0;put(f,phoff+sizeof(p),p);
        check_load_fail(f,"non-executable tail makes page rounding overflow");
    }
    {
        auto f=base;auto h=get<Elf64_Ehdr>(f,0);h.e_phnum=2;put(f,0,h);
        auto p=get<Elf64_Phdr>(f,phoff);p.p_vaddr+=256;p.p_offset+=256;
        p.p_filesz=p.p_memsz=128;put(f,phoff+sizeof(p),p);
        check_load_fail(f,"overlapping PT_LOAD cannot overwrite an earlier segment");
        p.p_filesz=p.p_memsz=0;p.p_vaddr=1ull<<62;p.p_offset=0;
        put(f,phoff+sizeof(p),p);
        MockImage empty_tail;auto r=empty_tail.load(f);
        check(r&&r->alloc_size==loaded->alloc_size,"empty PT_LOAD does not inflate allocation");
    }
    auto d=[&](auto tweak,const char* name){
        auto f=base;auto kd=get<AmdhsaKernelDescriptor>(f,payload);tweak(kd);put(f,payload,kd);check_resolve_fail(f,name);
    };
    d([](auto& kd){kd.kernel_code_entry_byte_offset=512;},"descriptor entry in prefetch padding");
    d([](auto& kd){kd.kernel_code_entry_byte_offset=-256;},"descriptor entry before code");
    d([](auto& kd){kd.kernel_code_entry_byte_offset=INT64_MAX-255;},"descriptor entry overflow");
    {
        auto f=base;auto sym=get<Elf64_Sym>(f,symoff+24);sym.st_name=0;put(f,symoff+24,sym);
        check_resolve_fail(f,"no kernel descriptors");
    }
    auto section=[&](size_t n,auto tweak,const char* name){
        auto f=base;auto s=get<Elf64_Shdr>(f,shoff+64*n);tweak(s);put(f,shoff+64*n,s);check_resolve_fail(f,name);
    };
    section(4,[](auto& s){s.sh_size=sizeof(Elf64_Rela)+1;},"partial relocation record");
    section(4,[](auto& s){s.sh_offset=UINT64_MAX-1;},"wrapped relocation record offset");
    section(2,[](auto& s){s.sh_size=sizeof(Elf64_Sym)+1;},"partial symbol table record");
    section(3,[](auto& s){s.sh_type=SHT_PROGBITS;},"wrong string table section type");
    {
        auto f=base;auto r=get<Elf64_Rela>(f,relaoff);
        r.r_info=ELF64_R_INFO(3,kR_AMDGPU_ABS64);put(f,relaoff,r);
        check_resolve_fail(f,"relocation symbol beyond table (but within file)");
    }
    {
        auto f=base;auto s=get<Elf64_Sym>(f,symoff+24);s.st_size=1;put(f,symoff+24,s);
        check_resolve_fail(f,"truncated descriptor symbol");
    }
    {
        const Elf64_Rela noop{0,ELF64_R_INFO(0,kR_AMDGPU_NONE),0};
        check(bool(apply_rela_entry(*loaded,noop,0)),"NONE must not dereference target");
        const Elf64_Rela wrap{vaddr+128,ELF64_R_INFO(0,kR_AMDGPU_ABS64),INT64_MAX};
        check(bool(apply_rela_entry(*loaded,wrap,1)),"unsigned relocation modulo arithmetic");
    }
    {
        auto f=base;auto sh=get<Elf64_Shdr>(f,shoff+128);
        sh.sh_size=3*sizeof(Elf64_Sym);put(f,shoff+128,sh);
        auto sym=get<Elf64_Sym>(f,symoff+24);
        put(f,symoff+48,sym);
        check_resolve_fail(f,"duplicate descriptor name");
        sym.st_name=6;put(f,symoff+48,sym);
        check_resolve_fail(f,"invalid symbol name offset not silently ignored");
    }
    {
        auto f=base;auto sym=get<Elf64_Sym>(f,symoff+24);
        sym.st_shndx=125;put(f,symoff+24,sym);
        check_resolve_fail(f,"descriptor must refer to a real section");
    }
    section(1,[](auto& s){s.sh_offset+=128;},"descriptor section file mapping must match loaded segment");
    {
        // A FIFO opened O_RDONLY would wait forever before fstat. Bound the
        // old behavior in a child, never leave a blocking test process.
        char dir[]="/tmp/strata-hsaco-fifo-XXXXXX";
        if(::mkdtemp(dir)) {
            const std::string fifo=std::string(dir)+"/pipe";
            if(::mkfifo(fifo.c_str(),0600)==0) {
                const auto pid=::fork();
                if(pid==0){MappedReadOnlyFile file;_exit(file.open(fifo)?1:0);}
                else if(pid>0) {
                    int status=0;bool completed=false;
                    for(int i=0;i<100;++i){
                        if(::waitpid(pid,&status,WNOHANG)==pid){completed=true;break;}
                        ::usleep(1000);
                    }
                    if(!completed){::kill(pid,SIGKILL);::waitpid(pid,&status,0);}
                    check(completed&&WIFEXITED(status)&&WEXITSTATUS(status)==0,"nonregular FIFO rejected without blocking");
                }else check(false,"fork FIFO fixture");
                ::unlink(fifo.c_str());
            }else check(false,"create FIFO fixture");
            ::rmdir(dir);
        }else check(false,"create FIFO fixture directory");
    }
    for(int i=1;i<argc;++i){
        MappedReadOnlyFile file;
        if(!file.open(argv[i])){check(false,argv[i]);continue;}
        MockImage a;auto r=a.load(file.bytes());
        if(!r){std::fprintf(stderr,"%s: %s\n",argv[i],r.error().message.c_str());++errors;continue;}
        auto kernels=resolve_hsaco_kernels(file.bytes(),*r);
        if(!kernels||kernels->empty()){std::fprintf(stderr,"%s: %s\n",argv[i],kernels?"empty":kernels.error().message.c_str());++errors;continue;}
        std::printf("%s: %zu descriptors\n",argv[i],kernels->size());
    }
    return errors?1:0;
}
