#pragma once
#include <cstddef>
#include <cstring>
#include <vector>
#include <unordered_map>
#define CUDART_VERSION 13020
using cudaError_t=int;
using cudaStream_t=void*;
inline constexpr int cudaSuccess=0,cudaErrorInvalidValue=1,cudaMemcpyHostToDevice=2,
    cudaMemcpySrcAccessOrderStream=3;
struct cudaMemcpyAttributes { int srcAccessOrder=0; };
namespace batch_mock {
inline int batch_calls=0,single_calls=0,alias_calls=0,fail_batch=0,fail_single=0;
inline const void* fail_alias=nullptr;
inline std::unordered_map<const void*,const void*> aliases;
inline std::vector<size_t> groups;
inline void reset(){batch_calls=single_calls=alias_calls=fail_batch=fail_single=0;fail_alias=nullptr;groups.clear();aliases.clear();}
}
inline cudaError_t cudaGetLastError(){return 0;}
inline const char* cudaGetErrorString(cudaError_t){return "injected batch failure";}
inline cudaError_t cudaHostGetDevicePointer(void** out,void* p,int){
    using namespace batch_mock;++alias_calls;if(p==fail_alias)return 1;
    auto it=aliases.find(p);*out=it==aliases.end()?p:const_cast<void*>(it->second);return 0;
}
inline cudaError_t cudaMemcpyAsync(void* dst,const void* src,size_t bytes,int,cudaStream_t){
    using namespace batch_mock;++single_calls;
    if(single_calls==fail_single)return 1;
    if(!dst||!src||!bytes)return 1;
    std::memcpy(dst,src,bytes);return 0;
}
inline cudaError_t cudaMemcpyBatchAsync(void** dst,const void** src,size_t* sizes,size_t n,
                                        cudaMemcpyAttributes* attr,size_t*,size_t, cudaStream_t){
    using namespace batch_mock;++batch_calls;groups.push_back(n);
    if(batch_calls==fail_batch)return 1;
    if(attr->srcAccessOrder!=cudaMemcpySrcAccessOrderStream)return 1;
    for(size_t i=0;i<n;++i)std::memcpy(dst[i],src[i],sizes[i]);
    return 0;
}
