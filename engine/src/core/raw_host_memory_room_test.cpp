#include "strata/platform/raw_host_memory_room.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <unistd.h>
using namespace strata::platform;
namespace fs=std::filesystem;
int main() {
    int checks=0;
    auto check=[&](bool ok,const char* why){++checks;if(!ok){std::fprintf(stderr,"FAIL: %s\n",why);std::exit(1);}};
    char name[]="/tmp/strata-raw-ram-XXXXXX";
    const char* temp=::mkdtemp(name);
    check(temp!=nullptr,"temporary fixtures");
    const fs::path dir(temp);
    struct Clean { fs::path p; ~Clean(){std::error_code e;fs::remove_all(p,e);} } clean{dir};
    RawHostMemoryPaths p{dir/"meminfo",dir/"cgroups",dir/"sys"};
    auto put=[](const fs::path& f,const char* text){fs::create_directories(f.parent_path());std::ofstream(f)<<text;};
    put(p.meminfo,"MemAvailable: 100 kB\n");
    put(p.self_cgroup,"0::/parent/child\n");
    const auto root=p.cgroup_root;
    put(root/"parent/child/memory.max","max\n");
    put(root/"parent/memory.max","80000\n");
    put(root/"parent/memory.current","70000\n");
    put(root/"memory.max","90000\n");
    put(root/"memory.current","20000\n");
    check(raw_host_memory_room(p)==10000,"finite parent limits with unlimited child");
    put(root/"parent/child/memory.high","4000\n");
    put(root/"parent/child/memory.current","1000\n");
    check(raw_host_memory_room(p)==3000,"memory.high bounds throttling headroom");
    put(root/"parent/child/memory.current","5000\n");
    check(raw_host_memory_room(p)==0,"measured zero");
    put(root/"parent/child/memory.current","broken\n");
    check(!raw_host_memory_room(p),"unreadable finite usage fails closed");
    fs::remove(root/"parent/child/memory.high");
    check(raw_host_memory_room(p)==10000,"unlimited child needs no unused counters");
    put(root/"parent/memory.max","garbage\n");
    check(!raw_host_memory_room(p),"malformed ancestor cap fails closed");
    put(root/"parent/memory.max","max\n");
    check(raw_host_memory_room(p)==70000,"visible root charged correctly");
    put(p.self_cgroup,"0::/parent/../bad\n");
    check(!raw_host_memory_room(p),"reject noncanonical cgroup path");
    put(p.self_cgroup,"5:cpu,memory:/work/child\n");
    put(root/"memory/work/memory.limit_in_bytes","20000");
    put(root/"memory/work/memory.usage_in_bytes","11000");
    check(raw_host_memory_room(p)==9000,"v1 memory ancestor");
    put(p.self_cgroup,"0::/empty\n");
    fs::remove(root/"memory.max");
    check(raw_host_memory_room(p)==102400,"no visible memory controller");
    put(p.meminfo,"MemAvailable: 100 kB\nMemAvailable: 200 kB\n");
    check(!raw_host_memory_room(p),"duplicate MemAvailable rejected");
    put(p.meminfo,"MemAvailable: -1 kB\n");
    check(!raw_host_memory_room(p),"negative memory rejected");
    put(p.meminfo,"MemAvailable: 100 kB\n");
    fs::remove(p.self_cgroup);
    check(!raw_host_memory_room(p),"missing cgroup identity unknown");
    std::printf("raw_host_memory_room_test: %d checks\n",checks);
}
