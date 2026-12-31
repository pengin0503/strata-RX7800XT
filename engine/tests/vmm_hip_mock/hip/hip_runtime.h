#pragma once
#include <cstdlib>
#include <cstdint>
#include <map>
#include <set>
#include <cstddef>
using hipError_t=int;
using hipMemGenericAllocationHandle_t=void*;
inline constexpr int hipSuccess=0,hipErrorMemoryAllocation=1,hipDeviceAttributeVirtualMemoryManagementSupported=2,
    hipMemAllocationTypePinned=3,hipMemHandleTypeNone=4,hipMemLocationTypeDevice=5,
    hipMemAllocationGranularityRecommended=6,hipMemAllocationGranularityMinimum=7,hipMemAccessFlagsProtReadWrite=8;
struct hipMemLocation { int type=0,id=0; };
struct hipMemAllocationProp {int type=0,requestedHandleType=0;hipMemLocation location;};
struct hipMemAccessDesc {hipMemLocation location;int flags=0;};
namespace vmm_mock {
inline constexpr size_t gran=2ull<<20;
inline uintptr_t next_va=0x100000000ull,next_handle=10;
inline std::map<uintptr_t,size_t> va;
inline std::map<uintptr_t,uintptr_t> mappings;
inline std::set<uintptr_t> handles;
inline std::set<uintptr_t> writable;
inline int unmaps=0,releases=0,maps=0,accesses=0,free_va=0;
inline bool fail_unmap=false,fail_free_va=false,fail_access=false,fail_release=false;
}
inline hipError_t hipGetDevice(int* dev){*dev=0;return hipSuccess;}
inline hipError_t hipGetDeviceCount(int* n){*n=1;return hipSuccess;}
inline hipError_t hipGetLastError(){return hipSuccess;}
inline const char* hipGetErrorString(hipError_t){return "injected VMM error";}
inline hipError_t hipDeviceGetAttribute(int* out,int,int){*out=1;return hipSuccess;}
inline hipError_t hipMemGetAllocationGranularity(size_t* out,const hipMemAllocationProp*,int){*out=vmm_mock::gran;return hipSuccess;}
inline hipError_t hipMalloc(void** out,size_t n){*out=std::malloc(n);return *out?hipSuccess:hipErrorMemoryAllocation;}
inline hipError_t hipFree(void* p){std::free(p);return hipSuccess;}
inline hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* out,size_t n,const hipMemAllocationProp*,int){
    using namespace vmm_mock;if(n!=gran)return 1;const auto id=++next_handle;handles.insert(id);*out=(void*)id;return 0;
}
inline hipError_t hipMemRelease(hipMemGenericAllocationHandle_t h){
    using namespace vmm_mock;
    if(fail_release)return 1;
    const auto id=(uintptr_t)h;for(auto p:mappings)if(p.second==id)return 1;
    if(handles.erase(id)!=1)return 1;++releases;return 0;
}
inline hipError_t hipMemAddressReserve(void** p,size_t n,size_t,void*,int){
    using namespace vmm_mock;*p=(void*)next_va;va[next_va]=n;next_va+=n+gran;return 0;
}
inline hipError_t hipMemAddressFree(void* p,size_t n){
    using namespace vmm_mock;const uintptr_t base=(uintptr_t)p;
    if(fail_free_va||va.count(base)!=1||va[base]!=n)return 1;
    for(auto m:mappings)if(m.first>=base&&m.first<base+n)return 1;
    va.erase(base);++free_va;return 0;
}
inline hipError_t hipMemMap(void* p,size_t n,size_t,hipMemGenericAllocationHandle_t h,int){
    using namespace vmm_mock;const auto addr=(uintptr_t)p,id=(uintptr_t)h;
    if(n!=gran||!handles.count(id)||mappings.count(addr))return 1;
    mappings[addr]=id;writable.erase(addr);++maps;return 0;
}
inline hipError_t hipMemUnmap(void* p,size_t n){
    using namespace vmm_mock;const auto addr=(uintptr_t)p;
    if(fail_unmap)return 1;
    for(size_t i=0;i<n;i+=gran)if(!mappings.count(addr+i))return 1;
    for(size_t i=0;i<n;i+=gran){mappings.erase(addr+i);writable.erase(addr+i);}
    ++unmaps;return 0;
}
inline hipError_t hipMemSetAccess(void* p,size_t n,const hipMemAccessDesc*,size_t){
    using namespace vmm_mock;const auto addr=(uintptr_t)p;
    if(fail_access)return 1;
    for(size_t i=0;i<n;i+=gran){if(!mappings.count(addr+i))return 1;writable.insert(addr+i);}
    ++accesses;return 0;
}
