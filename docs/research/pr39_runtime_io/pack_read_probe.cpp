#include "strata/core/weights.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
namespace strata::platform {
uint64_t total_physical_memory() { return 0; }
void advise_willneed(int, uint64_t, uint64_t) {}
}
static unsigned seeks, reads, pos;
static uint64_t asked;
extern "C" {
int __real_fseeko(FILE*,off_t,int);
size_t __real_fread(void*,size_t,size_t,FILE*);
ssize_t __real_pread(int,void*,size_t,off_t);
int __wrap_fseeko(FILE* f,off_t o,int w) { ++seeks; return __real_fseeko(f,o,w); }
size_t __wrap_fread(void* p,size_t s,size_t n,FILE* f) { ++reads; asked+=s*n; return __real_fread(p,s,n,f); }
ssize_t __wrap_pread(int f,void* p,size_t n,off_t o) { ++pos; asked+=n; return __real_pread(f,p,n,o); }
}
struct ReadCounts {uint64_t syscr=0,rchar=0,disk=0;};
static ReadCounts proc_reads() {
 ReadCounts out; std::ifstream f("/proc/self/io");
 std::string key; uint64_t v;
 while(f>>key>>v) { if(key=="syscr:") out.syscr=v; if(key=="rchar:") out.rchar=v; if(key=="read_bytes:") out.disk=v; }
 return out;
}
int main(int argc,char**argv) {
    if(argc!=4 && argc!=6) return 64;
    const int len=std::atoi(argv[2]), align=std::atoi(argv[3]);
    const int rows=argc==6 ? std::atoi(argv[4]) : 4096;
    const int anchor=argc==6 ? std::atoi(argv[5]) : 0;
    if (len < 1 || len > 65536 || align < 1 || align > 4096 ||
        rows < 1 || rows > 4096 || anchor < 0 || anchor > (4<<20)) return 64;
    const size_t stride=(len+align-1)/align*align, size=anchor+rows*stride;
    const std::filesystem::path dir=argv[1];
    if(!std::filesystem::create_directory(dir)) return 65; // Never overwrite a previous fixture.
    std::vector<unsigned char> file(size),arena(size,0xcd);
    for(size_t i=0;i<file.size();++i) file[i]=static_cast<unsigned char>(i*13+i/32);
    {std::ofstream idx(dir/"index.txt"); idx<<"# align 256 pool "<<size<<" tensors "<<(rows+(anchor>0))<<"\n";
     if (anchor) idx<<"anchor 0 0 0 "<<anchor<<" 0 "<<anchor<<" 1 1 0 0 0 0 0 0 0 0 0 0\n";
     for(int i=0;i<rows;++i) idx<<"row"<<i<<" 0 0 "<<anchor+i*stride<<" "<<len<<" "<<anchor+i*stride<<" "<<len<<" 1 1 0 0 0 0 0 0 0 0 0 0\n";}
    {std::ofstream out(dir/"dense.bin",std::ios::binary);out.write(reinterpret_cast<const char*>(file.data()),size);}
    strata::core::WeightTable t; std::string e;
    const auto before=proc_reads();
    const auto start=std::chrono::steady_clock::now();
    if(!t.load(dir.string(),arena.data(),size,e)) {std::fprintf(stderr,"%s\n",e.c_str());return 1;}
    const auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count();
    const auto after=proc_reads();
    uint64_t hash=0;
    for(size_t i=0;i<size;++i) {
     if(arena[i]!=((i<static_cast<size_t>(anchor) || (i-anchor)%stride<static_cast<size_t>(len)) ? file[i] : 0xcd)) return 2;
     hash=hash*31+arena[i];
    }
    std::printf("stride=%zu len=%d seeks=%u fread=%u pread=%u asked=%llu h2d=%zu hash=%llx os_reads=%llu os_read_bytes=%llu disk=%llu elapsed_us=%lld\n",
      stride,len,seeks,reads,pos,(unsigned long long)asked,staging_mock::copies,(unsigned long long)hash,
      (unsigned long long)(after.syscr-before.syscr),(unsigned long long)(after.rchar-before.rchar),
      (unsigned long long)(after.disk-before.disk),(long long)us);
}
