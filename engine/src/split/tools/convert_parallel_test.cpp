// #5800: the load-time conversion of the dense / small tensors (Gguf::convert_small_tensors) runs on several threads.  The bytes must not depend on the
// thread count: a synthetic one-file GGUF (an IQ3_S routed expert so the file counts as a mixed set; BF16 and Q6_K dense matrices, a BF16 router, a Q2_0
// tensor, a Q8_0 one that is left alone) is loaded with STRATA_CONVERT_THREADS=1 (the old loop) and with 8; every tensor must have the same type, size and
// bytes, and the same number must be converted.  A tensor that cannot be converted must still end the load with the error, whatever the thread count.
//   bin/convert_parallel_test        (CPU only, writes one file under $TMPDIR or /tmp and removes it)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <unistd.h>
#ifdef __linux__
#include <dirent.h>
#endif
#include <vector>

#include "../src/gguf.hpp"
#include "../src/tensor_convert.hpp"

namespace {

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Spec {
    std::string name;
    uint32_t type;
    std::vector<uint64_t> ne;
    std::vector<uint8_t> data;
};

uint64_t rng_state = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t) (rng_state >> 11);
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

Spec bf16_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    Spec s{name, fnx::T_BF16, {cols, rows}, {}};
    s.data.resize((size_t) (cols * rows * 2));
    for (size_t i = 0; i < cols * rows; ++i) {
        const uint16_t b = bf16_of((float) ((int) (rnd() % 2001) - 1000) / 250.0f);
        std::memcpy(&s.data[i * 2], &b, 2);
    }
    return s;
}
Spec q6k_matrix(const std::string& name, uint64_t cols, uint64_t rows) {
    const size_t blocks = (size_t) (cols * rows / 256);
    Spec s{name, fnx::T_Q6_K, {cols, rows}, std::vector<uint8_t>(blocks * 210)};
    for (size_t b = 0; b < blocks; ++b) {
        uint8_t* p = &s.data[b * 210];
        for (int i = 0; i < 208; ++i) p[i] = (uint8_t) rnd();
        const uint16_t d = 0x2C00 + (uint16_t) (rnd() % 64);   // a small, finite f16
        std::memcpy(p + 208, &d, 2);
    }
    return s;
}
Spec raw(const std::string& name, uint32_t type, uint64_t cols, uint64_t rows, size_t block_elems, size_t block_bytes) {
    const size_t blocks = (size_t) (cols * rows) / block_elems;
    Spec s{name, type, {cols, rows}, std::vector<uint8_t>(blocks * block_bytes)};
    for (auto& b : s.data) b = (uint8_t) rnd();
    return s;
}

// Compare to a single full FP32 decode, including conversion boundaries inside a row and a short last chunk.
void check_conversion(const Spec& s, uint32_t target) {
    fnx::Tensor t;
    t.name = s.name;
    t.type = s.type;
    t.ne[0] = (int64_t) s.ne[0];
    t.ne[1] = (int64_t) s.ne[1];
    t.data = s.data.data();
    t.nbytes = s.data.size();
    t.shard = 1;
    t.offset = 32;
    const size_t n = (size_t) (t.ne[0] * t.ne[1]);
    std::vector<float> full(n);
    fnx::conv::dequantize(t.type, t.data, n, full.data());
    std::vector<uint8_t> expected(target == fnx::T_F32 ? n * 4 : n / 32 * 34), out;
    if (target == fnx::T_F32) std::memcpy(expected.data(), full.data(), expected.size());
    else fnx::conv::quantize_q8_0(full.data(), n, expected.data());
    fnx::conv::convert(t, target, out);
    check(out == expected && t.type == target && t.data == out.data() && t.nbytes == out.size() &&
          t.shard == -1 && t.offset == 0, s.name + ": same bytes and ownership as whole-tensor conversion");
}

#ifdef __linux__
int fd_count() {
    DIR* dir = opendir("/proc/self/fd");
    if (!dir) return -1;
    int n = 0;
    while (readdir(dir)) ++n;
    closedir(dir);
    return n;
}
#endif

void put32(std::vector<uint8_t>& o, uint32_t v) { o.insert(o.end(), (uint8_t*) &v, (uint8_t*) &v + 4); }
void put64(std::vector<uint8_t>& o, uint64_t v) { o.insert(o.end(), (uint8_t*) &v, (uint8_t*) &v + 8); }

bool write_gguf(const std::string& path, const std::vector<Spec>& ts, uint32_t version = 3, bool meta=false) {
    std::vector<uint8_t> o;
    put32(o, 0x46554747u);
    put32(o, version);
    put64(o, ts.size());
    put64(o,meta?9:0);
    if(meta) {
        // Distinct signed/unsigned integer payloads with deliberately
        // non-aligned headers. Bool bytes stay as stored, not normalized.
        for (const auto& tsz : {std::pair{0,1},{1,1},{2,2},{3,2},{4,4},{5,4},{7,1},{10,8},{11,8}}) {
            std::string key="test.metadata.integer.array."+std::to_string(tsz.first);
            put64(o,key.size()); o.insert(o.end(),key.begin(),key.end());
            put32(o,9); put32(o,tsz.first); put64(o,3);
            for(int j=0;j<3;++j) for(int k=0;k<tsz.second;++k) o.push_back(uint8_t(j==1?0xff:j));
        }
    }
    uint64_t off = 0;
    for (const Spec& t : ts) {
        put64(o, t.name.size());
        o.insert(o.end(), t.name.begin(), t.name.end());
        put32(o, (uint32_t) t.ne.size());
        for (uint64_t e : t.ne) put64(o, e);
        put32(o, t.type);
        put64(o, off);
        off += (t.data.size() + 31) / 32 * 32;
    }
    while (o.size() % 32) o.push_back(0);
    for (const Spec& t : ts) {
        o.insert(o.end(), t.data.begin(), t.data.end());
        while (o.size() % 32) o.push_back(0);
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(o.data(), 1, o.size(), f) == o.size();
    std::fclose(f);
    return ok;
}

}  // namespace

int main() {
    check(!std::is_copy_constructible<fnx::Gguf>::value && !std::is_copy_assignable<fnx::Gguf>::value,
          "one owner per mapping");
    for (auto type : {fnx::T_Q8_0, fnx::T_F32}) {
        check_conversion(bf16_matrix("bf16", 768, 51), type);
        check_conversion(q6k_matrix("q6_k", 768, 51), type);
    }
    {
        for(uint32_t wire : {fnx::T_Q4_1,fnx::T_Q5_0,fnx::T_Q5_1,fnx::T_Q8_1}) {
            const size_t bytes=static_cast<size_t>(fnx::type_info(wire).bytes);
            std::vector<uint8_t> raw(1+bytes*256); std::vector<float> ref(256*32),out(ref.size()+2,987.f);
            const bool five=wire==fnx::T_Q5_0 || wire==fnx::T_Q5_1;
            const bool affine=wire==fnx::T_Q4_1 || wire==fnx::T_Q5_1;
            for(int b=0;b<256;++b) {
                auto* p=raw.data()+1+b*bytes;
                for(unsigned k=0;k<bytes;++k) p[k]=uint8_t(b+k*89);
                const uint16_t d=0xb800,m=0x4000;
                std::memcpy(p,&d,2); if(affine) std::memcpy(p+2,&m,2);
                for(int k=0;k<32;++k) {
                    const auto* hi=p+(affine?4:2);
                    const auto* qs=hi+(five?4:0);
                    int c=(qs[k%16]>>(4*(k/16)))&15;
                    if(five) c+=16*((hi[k/8]>>(k%8))&1);
                    if(wire==fnx::T_Q5_0) c-=16;
                    if(wire==fnx::T_Q8_1) c=static_cast<int8_t>(p[4+k]);
                    ref[b*32+k]=c*(-0.5f); if(affine) ref[b*32+k]+=2.f;
                }
            }
            bool decoded=true;
            try { fnx::conv::dequantize(wire,raw.data()+1,ref.size(),out.data()+1); }
            catch(const std::runtime_error&) { decoded=false; }
            check(decoded && !std::memcmp(out.data()+1,ref.data(),ref.size()*4) &&
                  out.front()==987.f && out.back()==987.f,"legacy wire byte-plane oracle "+std::to_string(wire));
        }
    }
    // Scalar reference for both 32-value halves; the other half supplies
    // the high nibble. Every packed payload position sees all 256 codes.
    {
        std::vector<uint8_t> data(256*18), ref(256*36), out;
        fnx::Tensor t; t.type=fnx::T_Q2_0; t.ne[0]=64; t.ne[1]=256; t.data=data.data(); t.nbytes=data.size();
        for (unsigned b=0;b<256;++b) {
            uint8_t* p=data.data()+18*b;
            for(int k=0;k<18;++k) p[k]=static_cast<uint8_t>(b+43*k);
            for(int h=0;h<2;++h) {
                auto* o=ref.data()+36*b+18*h; std::memcpy(o,p,2);
                for(int k=0;k<32;++k) {
                    int j=h*32+k;
                    o[2+k%16]|=uint8_t((7+((p[2+j/4]>>(2*(j%4)))&3))<<(4*(k/16)));
                }
            }
        }
        auto broken=t; --broken.nbytes; out={0xee};
        bool rejected=false;
        try { fnx::conv::repack_q2_0_to_q4_0(broken,out); } catch (const std::runtime_error&) {rejected=true;}
        check(rejected && out==std::vector<uint8_t>{0xee} && broken.data==data.data(),"reject partial Q2 source without changing output");
        fnx::conv::repack_q2_0_to_q4_0(t,out);
        check(out==ref,"all two-bit codes and FP16 scales repack bit-exactly");
        t.type=fnx::T_Q2_0; t.data=data.data(); t.nbytes=data.size();
        fnx::conv::repack_q2_0_to_q4_0(t,data);
        check(data==ref && t.data==data.data(),"repack invalidates no owned input while growing it");
    }
    {
        uint8_t raw[64]={}; fnx::Tensor t; t.ne[0]=32; t.type=fnx::T_BF16; t.data=raw; t.nbytes=63;
        std::vector<uint8_t> out{0xee}; bool rejected=false;
        try { fnx::conv::convert(t,fnx::T_F32,out); } catch (const std::runtime_error&) {rejected=true;}
        check(rejected && out==std::vector<uint8_t>{0xee} && t.data==raw,"conversion validates its complete source extent");
    }
    for (uint32_t type : {fnx::T_BF16,fnx::T_F16}) {
        std::vector<uint8_t> storage(65536*2);
        fnx::Tensor t; t.type=type; t.ne[0]=65536; t.nbytes=storage.size(); t.data=storage.data();
        for(unsigned i=0;i<65536;++i) { const uint16_t h=i; std::memcpy(storage.data()+i*2,&h,2); }
        std::vector<float> expected(65536);
        fnx::conv::dequantize(type,t.data,65536,expected.data());
        fnx::conv::convert(t,fnx::T_F32,storage);
        check(t.data==storage.data() && storage.size()==65536*4 &&
              !std::memcmp(expected.data(),storage.data(),storage.size()),"widen own buffer, all half bit patterns");
        auto before=storage;
        fnx::conv::convert(t,fnx::T_F32,storage);
        check(before==storage && t.data==storage.data(),"reuse an already converted tensor without requantizing");
    }
    bool rounding = true;
    for (unsigned i = 0; i < 1024; ++i) {
        const float half = std::ldexp(float(i) + 0.5f, -24);
        const float up = std::nextafter(half, 1.0f);
        rounding &= fnx::conv::f2h(std::nextafter(half, 0.0f)) == i && fnx::conv::f2h(half) == i + (i & 1) &&
                    fnx::conv::f2h(up) == i + 1 && fnx::conv::f2h(-up) == (0x8000u | (i + 1));
    }
    check(rounding, "FP16 subnormal scales: nearest-even at and around all 1024 half-way points");
    const char* tmp = std::getenv("TMPDIR");
    const std::string path = std::string(tmp ? tmp : "/tmp") + "/convert_parallel_test_" + std::to_string((long long) getpid()) + ".gguf";
    std::vector<Spec> ts;
    ts.push_back(raw("blk.0.ffn_gate_exps.weight", fnx::T_IQ3_S, 256, 8, 256, 110));   // the routed experts: IQ3_S, left as they are
    for (int l = 0; l < 24; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back(bf16_matrix(p + "attn_q.weight", 256, 24));       // BF16 -> Q8_0
        ts.push_back(q6k_matrix(p + "attn_k.weight", 256, 16));        // Q6_K -> Q8_0
        ts.push_back(bf16_matrix(p + "ffn_gate_inp.weight", 64, 8));   // BF16 -> F32
    }
    ts.push_back(raw("blk.3.ffn_down_exps.weight", fnx::T_Q2_0, 64, 6, 64, 18));      // Q2_0 -> Q4_0 blocks
    ts.push_back(raw("blk.4.attn_v.weight", fnx::T_Q8_0, 32, 4, 32, 34));             // already Q8_0: not converted
    ts.push_back(bf16_matrix("token_embd.weight", 128, 400));                         // the big one: BF16 -> Q8_0
    check(write_gguf(path, ts, 3, true), "the test file is written");

    setenv("STRATA_CONVERT_THREADS", "1", 1);
    fnx::Gguf serial(path);
    for(auto type:{0,1,2,3,4,5,7,10,11}) {
        const auto v=serial.ia("test.metadata.integer.array."+std::to_string(type));
        const int64_t ones=(type==0 || type==7)?255:type==2?65535:type==4?4294967295ll:-1;
        check(v.size()==3 && v[0]==0 && v[1]==ones,"integer metadata width/sign "+std::to_string(type));
    }
    setenv("STRATA_CONVERT_THREADS", "8", 1);
    fnx::Gguf parallel(path);
    check(serial.converted() == 24 * 3 + 2 + 0 && serial.converted() > 0, "the single-threaded load converts 24 x 3 dense tensors, the Q2_0 one and the embedding table: " + std::to_string(serial.converted()));
    check(serial.converted() == parallel.converted(), "the same number of tensors converted");
    check(serial.tensors().size() == parallel.tensors().size(), "the same tensors");
    for (const auto& kv : serial.tensors()) {
        const fnx::Tensor* b = parallel.find(kv.first);
        check(b != nullptr, kv.first + " is in both");
        if (!b) continue;
        const fnx::Tensor& a = kv.second;
        check(a.type == b->type && a.nbytes == b->nbytes && a.shard == b->shard, kv.first + ": type, size and origin");
        check(a.nbytes == b->nbytes && std::memcmp(a.data, b->data, a.nbytes) == 0, kv.first + ": the same bytes");
    }
    check(serial.t("blk.0.attn_q.weight").type == fnx::T_Q8_0 && parallel.t("blk.0.attn_q.weight").shard == -1, "a converted tensor lives in memory as Q8_0");
    check(parallel.t("blk.0.ffn_gate_inp.weight").type == fnx::T_F32, "the router is F32, type " + std::to_string(parallel.t("blk.0.ffn_gate_inp.weight").type));
    {   // the router's values are the BF16 values widened, not another conversion's
        const Spec& src = ts[3];
        uint32_t u0 = (uint32_t) src.data[0] | ((uint32_t) src.data[1] << 8);
        u0 <<= 16;
        float want0, got0;
        std::memcpy(&want0, &u0, 4);
        std::memcpy(&got0, parallel.t("blk.0.ffn_gate_inp.weight").data, 4);
        check(src.name == "blk.0.ffn_gate_inp.weight" && want0 == got0, "the router's first value is the BF16 source's");
    }
    check(parallel.t("blk.3.ffn_down_exps.weight").type == fnx::T_Q4_0, "the routed Q2_0 tensor is Q4_0 blocks");
    check(parallel.t("blk.4.attn_v.weight").shard == 0, "a tensor already in the wanted type stays in the file");

    {
        const std::string converted = "token_embd.weight", file = "blk.4.attn_v.weight";
        fnx::Stager stage(parallel, {{{converted}, false}, {{file, converted}, true}, {{file}, false}}, 2, 1);
        const auto same = [&](int group, const std::string& name) {
            const auto& ref = parallel.t(name);
            const auto& got = stage.t(group, name);
            check(got.nbytes == ref.nbytes && std::memcmp(got.data, ref.data, ref.nbytes) == 0,
                  "staged bytes: group " + std::to_string(group) + ", " + name);
        };
        for (int i = 0; i < 3; ++i) {
            if (i != 2) same(i, converted);
            stage.done(i);
            if (i != 0) same(i, file);
            if (i == 0) check(stage.disk_bytes() == 0 && stage.cache_bytes() == 0, "in-memory group: no reads");
            stage.done(i);
            bool threw = false;
            try { stage.t(i, i == 0 ? converted : file); } catch (const std::runtime_error&) { threw = true; }
            check(threw, "released stage is no longer readable");
        }
        check(stage.cache_bytes() + stage.disk_bytes() > 0, "file-backed groups were read");
    }
    {
#ifdef __linux__
        const int mapped = fd_count();
#endif
        const std::string name = "token_embd.weight";
        fnx::Stager stage(parallel, {{{name}, false}}, 1);
        check(stage.t(0, name).data == parallel.t(name).data, "converted bytes are not copied for the stager");
#ifdef __linux__
        if (mapped >= 0) check(fd_count() == mapped, "pure in-memory staging opens no input files");
#endif
        stage.abort("");
        bool threw = false;
        try { stage.t(0, name); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "abort without a reason still stops staging");
    }
    // a tensor that cannot be converted ends the load with the error, on one thread and on eight
    ts.push_back(bf16_matrix("blk.9.attn_output.weight", 30, 4));   // 30 columns: not a whole number of Q8_0 blocks
    const std::string bad = path + ".bad";
    check(write_gguf(bad, ts), "the second test file is written");
#ifdef __linux__
    const int before = fd_count();
#endif
    for (const char* n : {"1", "8"}) {
        setenv("STRATA_CONVERT_THREADS", n, 1);
        bool threw = false;
        try {
            fnx::Gguf g(bad);
        } catch (const std::exception& e) {
            threw = std::string(e.what()).find("blk.9.attn_output.weight") != std::string::npos;
        }
        check(threw, std::string("a bad tensor ends the load with its name, STRATA_CONVERT_THREADS=") + n);
    }
#ifdef __linux__
    if (before >= 0) check(fd_count() == before, "failed serial and parallel conversion leave no open shard files");
#endif
    auto reject = [&](const std::vector<Spec>& tensors, uint32_t version, const std::string& reason) {
        check(write_gguf(bad, tensors, version), "write " + reason);
        bool threw = false;
        try { fnx::Gguf g(bad); } catch (const std::runtime_error&) { threw = true; }
        check(threw, reason);
    };
    reject({ts.back()}, 1, "unsupported GGUF version");
    reject({ts.front(), ts.front()}, 3, "duplicate tensor names");
    reject({raw("short_row", fnx::T_Q8_0, 16, 2, 32, 34)}, 3, "two partial rows cannot form one quantization block");
    // One group spans two shards, a skipped >1 MiB gap and two adjacent file tensors. The stage
    // offsets must still match each source byte even with out-of-order requests and several readers.
    const std::string part1 = path + "-00001-of-00002.gguf", part2 = path + "-00002-of-00002.gguf";
    auto block = [](const char* name) { return raw(name, fnx::T_Q8_0, 32, 5, 32, 34); };
    check(write_gguf(part1, {block("a"), raw("gap", fnx::T_BF16, 1024, 544, 1, 2), block("b")}) &&
          write_gguf(part2, {block("c"), block("d")}), "two shards written");
    {
        fnx::Gguf shards(part2);
        fnx::Stager stage(shards, {{{"d", "b", "a", "c"}, true}}, 1);
        for (const char* name : {"a", "b", "c", "d"}) {
            const auto& expected = shards.t(name);
            const auto& got = stage.t(0, name);
            check(expected.nbytes == got.nbytes && expected.shard == got.shard &&
                  std::memcmp(got.data, expected.data, expected.nbytes) == 0, std::string("staged shard bytes: ") + name);
        }
        check(stage.cache_bytes() + stage.disk_bytes() < (1u << 20), "unrequested gap was not staged");
        stage.done(0);
    }
    std::remove(part1.c_str());
    std::remove(part2.c_str());
    std::remove(path.c_str());
    std::remove(bad.c_str());
    std::printf("convert_parallel_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
