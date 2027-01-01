#pragma once
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace strata::core {
struct Df2CudaTensorMeta {
    std::string name,dtype;
    int64_t rows{},cols{};
    uint64_t off{},bytes{};
    bool is_q4() const noexcept { return dtype=="q4_0"; }
};

struct Df2CudaPackIndex {
    int N{},L{},NH{},NKV{},HD{},I{};
    int window=2048,group=16,rank=256,mask_token{};
    int64_t vocab{};
    float theta=1e7f,eps=1e-6f;
    std::vector<int32_t> taps;
    std::string tap,source;
    std::vector<Df2CudaTensorMeta> tensors;
    uint64_t total_blob{};
};

template<class T>
inline bool df2_index_number(std::string_view s,T& v) noexcept {
    if(s.empty())return false;
    T parsed{};
    const auto r=std::from_chars(s.data(),s.data()+s.size(),parsed);
    if(r.ec!=std::errc{} || r.ptr!=s.data()+s.size())return false;
    v=parsed;return true;
}
inline bool df2_index_float(std::string_view s,float& v) noexcept {
    float parsed{};
    if(!df2_index_number(s,parsed)||!std::isfinite(parsed)||parsed<=0)return false;
    v=parsed;return true;
}
inline bool df2_index_ws(char c) noexcept {return c==' '||c=='\t'||c=='\r'||c=='\n';}

// Independent of GPUs and locale. Parsing is transactional: no partially
// parsed metadata survives a malformed index. Unknown cfg keys remain
// forward-compatible, but record syntax and known fields are not guesses.
inline bool parse_df2_cuda_pack_index(std::string_view input,Df2CudaPackIndex& out,std::string& err) {
    Df2CudaPackIndex dst;
    // The caller owns input until return; views avoid a second heap string per tensor.
    std::unordered_set<std::string_view> keys,names;
    bool ended=false;
    size_t line_no=0;
    auto fail=[&](const char* why){
        err="DF2P index line "+std::to_string(line_no)+": "+why;
        return false;
    };
    if(input.empty()||input.size()>(64u<<20))return fail("invalid size");
    while(!input.empty()) {
        ++line_no;
        const size_t nl=input.find('\n');
        auto line=input.substr(0,nl);
        input=nl==std::string_view::npos?std::string_view{}:input.substr(nl+1);
        // A C-string parser would silently truncate embedded NUL.
        for(const char c:line)if(static_cast<unsigned char>(c)<32&&!df2_index_ws(c))return fail("invalid control byte");
        std::array<std::string_view,7> fields{};
        size_t count=0;
        while(!line.empty()){
            while(!line.empty()&&df2_index_ws(line.front()))line.remove_prefix(1);
            if(line.empty())break;
            size_t n=0;
            while(n<line.size()&&!df2_index_ws(line[n]))++n;
            if(count==fields.size())return fail("too many fields");
            fields[count++]=line.substr(0,n);line.remove_prefix(n);
        }
        if(!count)continue;
        if(ended)return fail("data after end");
        const auto tag=fields[0];
        if(tag=="end"){
            if(count!=1)return fail("malformed end");
            ended=true;continue;
        }
        if(tag=="cfg"){
            if(count!=3||fields[1].size()>63||fields[2].size()>255)return fail("malformed cfg record");
            const auto key=fields[1],val=fields[2];
            if(!keys.emplace(key).second)return fail("duplicate cfg");
            int* bound=nullptr;
            if(key=="hidden")bound=&dst.N;
            else if(key=="layers")bound=&dst.L;
            else if(key=="heads")bound=&dst.NH;
            else if(key=="kv_heads")bound=&dst.NKV;
            else if(key=="head_dim")bound=&dst.HD;
            else if(key=="inter")bound=&dst.I;
            else if(key=="window")bound=&dst.window;
            else if(key=="conv_group")bound=&dst.group;
            else if(key=="rank")bound=&dst.rank;
            else if(key=="mask_token")bound=&dst.mask_token;
            if(bound){
                if(!df2_index_number(val,*bound)||*bound<0)return fail("invalid integer cfg value");
            } else if(key=="vocab"){
                if(!df2_index_number(val,dst.vocab)||dst.vocab<=0)return fail("invalid vocabulary");
            } else if(key=="rope_theta"||key=="eps"){
                if(!df2_index_float(val,key=="eps"?dst.eps:dst.theta))return fail("invalid float cfg value");
            } else if(key=="block"||key=="conv_kernel"){
                int n{};
                if(!df2_index_number(val,n)||n!=(key=="block"?8:2))return fail("unsupported physical block/conv kernel");
            } else if(key=="tap"||key=="tap_kind"){
                std::string_view style;
                if(val=="block-input"||val=="block_input"||val=="layer_input")style="block-input";
                else if(val=="output"||val=="layer_output")style="output";
                else return fail("unsupported tap style");
                if(!dst.tap.empty()&&dst.tap!=style)return fail("conflicting tap styles");
                dst.tap=style;
            } else if(key=="source") {
                if(val.size()>=128)return fail("source too long for C ABI");
                dst.source=val;
            }
            else if(key=="taps") {
                auto rest=val;
                while(true){
                    const auto comma=rest.find(',');
                    int32_t tap{};
                    if(dst.taps.size()==16||!df2_index_number(rest.substr(0,comma),tap)||tap<0)
                        return fail("invalid tap list");
                    dst.taps.push_back(tap);
                    if(comma==std::string_view::npos)break;
                    rest.remove_prefix(comma+1);
                }
            }
        } else if(tag=="t"){
            if(count!=7||fields[1].size()>255||fields[2].size()>63)return fail("malformed tensor record");
            if(!names.emplace(fields[1]).second)return fail("duplicate tensor name");
            Df2CudaTensorMeta t;
            t.name=fields[1];t.dtype=fields[2];
            if(!df2_index_number(fields[3],t.rows)||t.rows<=0||
               !df2_index_number(fields[4],t.cols)||t.cols<=0||
               !df2_index_number(fields[5],t.off)||!df2_index_number(fields[6],t.bytes)||
               !t.bytes||t.off>UINT64_MAX-t.bytes)return fail("invalid tensor extent");
            dst.total_blob=std::max(dst.total_blob,t.off+t.bytes);
            dst.tensors.push_back(std::move(t));
        } else return fail("unknown index record");
    }
    if(!ended||dst.tensors.empty())return fail("missing end or tensors");
    // Offset ordering is independent of index order; preserve the original
    // order for upload and reject aliases before allocating any GPU storage.
    std::vector<const Df2CudaTensorMeta*> by_offset;
    by_offset.reserve(dst.tensors.size());
    for(const auto& t:dst.tensors)by_offset.push_back(&t);
    std::sort(by_offset.begin(),by_offset.end(),[](auto a,auto b){return a->off<b->off;});
    uint64_t last=0;
    for(const auto* t:by_offset){
        if((t->off&15u)!=0||t->off<last)return fail("overlapping/unaligned tensor extent");
        last=t->off+t->bytes;
    }
    err.clear();out=std::move(dst);return true;
}

constexpr bool df2_cuda_device_ordinal_admitted(int ordinal,int count) noexcept {
    return ordinal>=0&&ordinal<count;
}
} // namespace strata::core
