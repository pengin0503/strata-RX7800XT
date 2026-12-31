// Exercise the real HIP VmmRange against a deterministic mock runtime.
#include "strata/core/vmm.hpp"
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
#include <vector>
int main(){
    using namespace strata::core;using namespace vmm_mock;
    auto take=[](){return VmmChunk(0);};
    VmmRange range;
    assert(vmm_available()&&range.reserve(8*gran));
    const auto* original=range.base();
    assert(range.map_range(0,3,take)&&range.map_range(5,8,take));
    assert(range.mapped_count()==6&&range.covers_bytes(0,3*gran)&&!range.covers_bytes(2*gran,4*gran));
    const int m=maps,a=accesses;
    assert(range.map_range(0,3,take)&&maps==m&&accesses==a);
    assert(range.map_range(1,7,take)&&maps==m+2&&accesses==a+2&&range.mapped_count()==8);
    assert(range.covers_bytes(1,8*gran-1)&&!range.covers_bytes(1,8*gran));
    fail_unmap=true;
    range.release();
    assert(range.base()==original&&range.mapped_count()==8&&handles.size()==8&&free_va==0);
    assert(!range.reserve(3*gran)&&range.base()==original&&maps==m+2);
    fail_unmap=false;
    std::vector<VmmChunk> loan;
    assert(range.unmap_range(2,6,[&](VmmChunk h){loan.push_back(h);})==4);
    assert(range.mapped_count()==4&&loan.size()==4&&!range.covers_bytes(2*gran,1));
    for(auto h:loan)vmm_chunk_free(h);
    fail_free_va=true;range.release();
    assert(range.base()==original&&range.mapped_count()==0&&handles.empty());
    assert(!range.reserve(gran)&&range.base()==original);
    fail_free_va=false;range.release();
    assert(!range.base()&&mappings.empty()&&va.empty());
    assert(range.reserve(4*gran));
    fail_access=true;
    assert(!range.map_range(0,4,take)&&range.mapped_count()==0&&handles.empty());
    fail_access=false;
    assert(range.map_range(0,4,take)&&range.mapped_count()==4);
    range.release();assert(handles.empty()&&va.empty());
    std::printf("HIP VMM ownership mock passed: %d maps, %d access, %d unmap calls, %d releases, %d frees\n",
        maps,accesses,unmaps,releases,free_va);
}
