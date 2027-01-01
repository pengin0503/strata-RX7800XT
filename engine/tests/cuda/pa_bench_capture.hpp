// SPDX-License-Identifier: MIT
// Host-only reader for STRATA_QSA_DUMP_STEPS=1. No model or GPU access.
#pragma once
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>
#include <filesystem>

namespace strata::bench {
struct QsaCapture {
    int32_t layer{},pos0{},rows{},cap{};
    std::vector<int32_t> ids,steps;
};

// Select one complete record by exact layer and end position. The legacy
// no-selector invocation uses the first record; explicit ambiguous matches
// fail closed (e.g. an appended capture from another execution).
inline bool read_qsa_capture(const char* path, int layer, int64_t end,
                             QsaCapture& result, std::string& error,
                             std::vector<std::array<int32_t,4>>* index=nullptr) {
    result={};
    if(index)index->clear();
    auto fail=[&](const char* why){error=why;return false;};
    std::error_code ec;
    if(!std::filesystem::is_regular_file(path,ec))return fail("not a regular QSA dump");
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    const auto size=in.tellg();
    if(size<0)return fail("could not open QSA dump");
    in.seekg(0);
    bool found=false;
    constexpr int64_t kSteps=4; // wire format QsaStep count; checked by GPU caller
    while(in.tellg()<size) {
        int32_t h[4];
        if(!in.read(reinterpret_cast<char*>(h),sizeof(h)))return fail("truncated QSA header");
        const int64_t p=h[1],n=h[2],cap=h[3];
        const auto body=in.tellg();
        if(h[0]<0||p<0||n<=0||cap<=0||n>INT32_MAX-p||body<0||body>size)
            return fail("invalid QSA record geometry");
        // Compare before multiplying and allocating.
        const int64_t words=cap+kSteps;
        if(n>(size-body)/sizeof(int32_t)/words)return fail("truncated QSA record (need steps)");
        const auto bytes=static_cast<std::streamoff>(n*words*sizeof(int32_t));
        if(index)index->push_back({h[0],h[1],h[2],h[3]});
        const bool match=!index&&(layer<0||h[0]==layer)&&(end<0||p+n==end);
        if(match&&found&&(layer>=0||end>=0))return fail("ambiguous QSA record");
        if(match&&!found) {
            const uint64_t count=static_cast<uint64_t>(n)*cap;
            if(count>result.ids.max_size()||static_cast<uint64_t>(n)*kSteps>result.steps.max_size())
                return fail("QSA capture exceeds host vector capacity");
            result.layer=h[0];result.pos0=h[1];result.rows=h[2];result.cap=h[3];
            result.ids.resize(static_cast<size_t>(count));
            result.steps.resize(static_cast<size_t>(n*kSteps));
            if(!in.read(reinterpret_cast<char*>(result.ids.data()),count*sizeof(int32_t))||
               !in.read(reinterpret_cast<char*>(result.steps.data()),n*kSteps*sizeof(int32_t)))
                return fail("truncated QSA payload");
            for(int64_t i=0;i<n;++i) {
                const auto* step=result.steps.data()+i*kSteps;
                const int64_t pos=p+i;
                const int width=step[3];
                if(step[0]!=pos||step[1]!=pos+1||step[2]<0||width<=0||width>cap||width>pos+1)
                    return fail("invalid QSA steps");
                int32_t prior=-1;
                for(int j=0;j<width;++j) {
                    const int32_t id=result.ids[static_cast<size_t>(i)*cap+j];
                    if(id<=prior||id>pos)return fail("invalid active QSA cell selection");
                    prior=id;
                }
            }
            found=true;
        }
        in.seekg(body+bytes);
        if(!in)return fail("could not seek to next QSA record");
    }
    if((index?index->empty():!found)||in.tellg()!=size)return fail("no complete matching QSA record");
    return true;
}
} // namespace strata::bench
