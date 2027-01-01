// tests/core/model_family_test.cpp - the model families (NEW-MODELS-PLAN.md T0) on synthetic GGUFs: no model, no GPU.
//
//   * the architecture guard accepts qwen4exp and qwen35moe and refuses anything else; the engine's guard refuses
//     qwen35moe with "not ... yet" (no engine path for Qwen3.6 before T1);
//   * geometry_from_gguf reads Qwen3.6-35B-A3B's real metadata values (hidden 2048, 40 + 1 MTP layers, 32 GDN V
//     heads, conv 8192, no hyper-connections, no indexer) and Flash-Next's as exactly the compiled defaults;
//   * the layout tables, on tiny files of either family: a complete file passes, a wrong shape, a missing tensor
//     and (qwen35moe) a tensor the table does not name are refused, naming the tensor.
//
// `model_family_test --real SHARD`: the same view of a real model (headers only): family, geometry, the kernels'
// verdict and the layout check over every shard.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"
#include "strata/common/gfx1101_projection.hpp"
#include "strata/kernels/embedding_row_plan.hpp"
#include "../../src/plamo3/plamo3_gfx1101_kernels.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-model-family-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;
using fixture::Tensor;
const uint32_t F32 = 0;

struct Dims {
    uint64_t block_count, embd, heads, heads_kv, key_len, experts, used, ff, ff_sh, conv, state, groups, v_heads,
        inner, interval, nextn, hc, hc_lr, idx_heads, idx_key;
};
// Qwen3.6-35B-A3B (unsloth/Qwen3.6-35B-A3B-MTP-GGUF, every quant) and Qwen3.8-Flash-Next, as their files say
const Dims kQwen36 = {41, 2048, 16, 2, 256, 256, 8, 512, 512, 4, 128, 16, 32, 4096, 4, 1, 0, 0, 0, 0};
const Dims kFlashNext = {48, 2560, 24, 2, 256, 512, 10, 640, 640, 4, 128, 16, 48, 6144, 4, 0, 4, 320, 4, 128};
// The positive qwen4exp fixture follows the target selected at configure time. Retain the
// independent 48-layer Flash-Next fixture to check that a different build actually refuses it.
constexpr auto& cshape = strata::core::kCompiledGeometry;
constexpr Dims kTarget = {
    cshape.n_layers + cshape.n_mtp_layers, cshape.n_embd, cshape.n_head, cshape.n_head_kv,
    cshape.head_dim, cshape.n_expert, cshape.n_expert_used, cshape.n_ff, cshape.n_ff_shexp,
    cshape.ssm_d_conv, cshape.ssm_state_size, cshape.ssm_k_heads, cshape.ssm_v_heads,
    cshape.ssm_value_dim, cshape.qsa_interval, cshape.n_mtp_layers, cshape.hc, cshape.hc_lr,
    cshape.idx_q_heads, cshape.idx_key_dim};
// tiny models of each family for the layout checks (every tensor F32, a few KB)
const Dims kTiny36 = {5, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 1, 0, 0, 0, 0};
const Dims kTinyFlash = {8, 64, 2, 1, 16, 4, 2, 32, 32, 4, 8, 2, 4, 32, 4, 0, 2, 8, 2, 8};

std::vector<Kv> metadata(const char* arch, const Dims& d, uint64_t vocab) {
    const std::string p = std::string(arch) + ".";
    std::vector<Kv> kv = {fixture::str("general.architecture", arch),
                          fixture::u32(p + "block_count", d.block_count),
                          fixture::u32(p + "embedding_length", d.embd),
                          fixture::u32(p + "attention.head_count", d.heads),
                          fixture::u32(p + "attention.head_count_kv", d.heads_kv),
                          fixture::u32(p + "attention.key_length", d.key_len),
                          fixture::u32(p + "attention.value_length", d.key_len),
                          fixture::u32(p + "expert_count", d.experts),
                          fixture::u32(p + "expert_used_count", d.used),
                          fixture::u32(p + "expert_feed_forward_length", d.ff),
                          fixture::u32(p + "expert_shared_feed_forward_length", d.ff_sh),
                          fixture::u32(p + "ssm.conv_kernel", d.conv),
                          fixture::u32(p + "ssm.state_size", d.state),
                          fixture::u32(p + "ssm.group_count", d.groups),
                          fixture::u32(p + "ssm.time_step_rank", d.v_heads),
                          fixture::u32(p + "ssm.inner_size", d.inner),
                          fixture::u32(p + "full_attention_interval", d.interval)};
    if (d.nextn || std::string(arch) == "qwen35moe")
        kv.push_back(fixture::u32(p + "nextn_predict_layers", d.nextn));
    if (std::string(arch) != "qwen35moe") {
        kv.push_back(fixture::u32(p + "hyper_connection.count", d.hc));
        kv.push_back(fixture::u32(p + "hyper_connection.low_rank", d.hc_lr));
        kv.push_back(fixture::u32(p + "attention.indexer.head_count", d.idx_heads));
        kv.push_back(fixture::u32(p + "attention.indexer.key_length", d.idx_key));
    }
    std::vector<std::string> tokens;
    for (uint64_t i = 0; i < vocab; ++i) tokens.push_back("t" + std::to_string(i));
    kv.push_back(fixture::str_array("tokenizer.ggml.tokens", tokens));
    return kv;
}

/// The tensors the layout table of `g` names, as F32 fixtures.
std::vector<Tensor> tensors_of(const strata::core::ModelGeometry& g) {
    std::vector<Tensor> ts;
    uint8_t seed = 1;
    auto add = [&](const std::string& name, const std::vector<int64_t>& shape) {
        std::vector<uint64_t> s(shape.begin(), shape.end());
        ts.push_back({name, s, F32, seed++});
    };
    for (const auto& w : strata::core::global_tensors(g)) add(w.name, w.shape);
    for (int64_t l = 0; l < g.n_layers + g.n_mtp_layers; ++l)
        for (const auto& w : strata::core::layer_tensors(g, l)) add("blk." + std::to_string(l) + "." + w.name, w.shape);
    return ts;
}

bool geometry_of(const fs::path& p, strata::core::ModelGeometry& g, int64_t& k, std::string& err) {
    const strata::GgufFile f(p.string());
    return strata::core::geometry_from_gguf(f, g, k, err);
}

std::string layout_error(const fs::path& dir, const char* arch, const Dims& d, uint64_t vocab,
                         void (*mutate)(std::vector<Tensor>&)) {
    const fs::path meta = dir / "meta.gguf";
    fixture::write(meta, metadata(arch, d, vocab), {});
    strata::core::ModelGeometry g;
    int64_t k = 0;
    std::string err;
    if (std::string(arch) == "qwen35moe") {
        if (!geometry_of(meta, g, k, err)) return "geometry: " + err;
    } else {
        // the qwen4exp guard pins Flash-Next's own block count and widths, so the tiny model's geometry is set here
        g.n_layers = (int64_t) d.block_count;
        g.n_embd = (int64_t) d.embd;
        g.n_head = (int64_t) d.heads;
        g.n_head_kv = (int64_t) d.heads_kv;
        g.head_dim = (int64_t) d.key_len;
        g.n_expert = (int64_t) d.experts;
        g.n_ff = (int64_t) d.ff;
        g.n_ff_shexp = (int64_t) d.ff_sh;
        g.ssm_d_conv = (int64_t) d.conv;
        g.ssm_state_size = (int64_t) d.state;
        g.ssm_k_heads = (int64_t) d.groups;
        g.ssm_v_heads = (int64_t) d.v_heads;
        g.ssm_value_dim = (int64_t) d.inner;
        g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
        g.hc = (int64_t) d.hc;
        g.hc_lr = (int64_t) d.hc_lr;
        g.idx_q_heads = (int64_t) d.idx_heads;
        g.idx_key_dim = (int64_t) d.idx_key;
        g.n_vocab = (int64_t) vocab;
    }
    std::vector<Tensor> ts = tensors_of(g);
    if (mutate) mutate(ts);
    const fs::path model = dir / (std::string(arch) + "-tiny.gguf");
    fixture::write(model, metadata(arch, d, vocab), ts);
    const strata::GgufModel m({model.string()});
    size_t n = 0;
    if (!strata::core::check_gguf_layout(m, g, err, &n)) return err;
    return {};
}

void graph_intake(const fs::path& dir) {
    using namespace strata;
    using namespace strata::core;
    using A = common::AttentionKind;
    ModelGeometry dense;
    dense.family=ModelFamily::Plamo3; dense.n_layers=8; dense.sliding_window=2048; dense.swa_pattern=8;
    dense.n_head=2; dense.n_head_kv=1; dense.head_dim=64; dense.n_embd=256; dense.n_ff_dense=128;
    dense.hc=0; dense.n_vocab=4; dense.tied_embeddings=true;
    auto rec=dense; rec.family=ModelFamily::Qwen35Moe; rec.qsa_interval=4;
    rec.ssm_conv_channels=256; rec.n_mtp_layers=1;
    auto qkv = [](const auto& g){ for(auto& w:layer_tensors(g,0)) if(w.name=="attn_qkv.weight")return w.shape;return std::vector<int64_t>{}; };
    check(qkv(dense)==std::vector<int64_t>{256,256} && qkv(rec)==qkv(dense) &&
          layer_kind(dense,0)==LayerKind::SlidingWindow && layer_kind(rec,0)==LayerKind::Gdn &&
          !dense.n_qsa_layers() && !dense.n_gdn_layers() && rec.n_gdn_layers()==6 &&
          layer_kind(dense,7)==LayerKind::Attention && layer_kind(rec,8)==LayerKind::Mtp &&
          layer_kind(rec,9)==LayerKind::Unresolved && !resolve_attention(rec,-1),
          "equal projection shape does not equate sliding, full, GDN, or MTP state");
    {gfx1101::KernelBank<int> bank; bank.q4k=7;
     const auto bind=[&](const auto& g, gfx1101::WeightLayout layout, const auto& b) {
         const auto shape=qkv(g);
         return gfx1101::bind_row_projection(12,layout,int(shape[1]),int(shape[0]),1,{},b); };
     const auto a=bind(dense,gfx1101::WeightLayout::Tile16,bank), b=bind(rec,gfx1101::WeightLayout::Tile16,bank);
     check(a && b && a->kernel==7 && b->kernel==7 && !bind(dense,gfx1101::WeightLayout::RawGguf,bank) &&
         !bind(rec,gfx1101::WeightLayout::Tile16,gfx1101::KernelBank<int>{}),
         "state consumers may share a verified Q4_K projection; raw data or absent kernels never bind");}
    ModelGeometry unknown=dense; unknown.family=ModelFamily::Unknown;
    check(!resolve_attention(unknown,0),"no implicit layer kind for an unknown consumer");

    auto pkg=dir/"graph-set";fs::create_directories(pkg);
    auto a=pkg/"a",b=pkg/"b";
    auto keys=fixture::split_keys(0,2,0), kb=fixture::split_keys(1,2,0);
    keys.insert(keys.end(),{fixture::str("general.architecture","plamo3"),fixture::u32("plamo3.block_count",1),
             fixture::u32("plamo3.embedding_length",256),fixture::u32("plamo3.attention.key_length",64),
             fixture::u32("plamo3.feed_forward_length",128),fixture::u32("plamo3.attention.head_count",2),
             fixture::u32("plamo3.attention.head_count_kv",1),fixture::u32("plamo3.vocab_size",4),
             fixture::u32("plamo3.attention.sliding_window",2048)});
    fixture::write(a,keys,{{"token_embd.weight",{256,4,1},0,1},{"output_norm.weight",{256,1},0,2}});
    std::vector<Tensor> tail={
      {"blk.0.attn_norm.weight",{256},0,1},{"blk.0.attn_qkv.weight",{256,256},0,2},
      {"blk.0.attn_q_norm.weight",{64},0,3},{"blk.0.attn_k_norm.weight",{64},0,4},
      {"blk.0.attn_output.weight",{128,256},0,5},{"blk.0.post_attention_norm",{256},0,6},
      {"blk.0.ffn_norm.weight",{256},0,7},{"blk.0.ffn_up.weight",{256,256},0,8},
      {"blk.0.ffn_down.weight",{128,256},0,9},{"blk.0.post_ffw_norm",{256},0,10}};
    auto layout = [&](std::vector<Tensor> ts, std::string& err, bool expect_tied) {
      fixture::write(b,kb,ts);
      const auto m=GgufModel::headers({a.string(),b.string()});
      ModelGeometry g;int64_t k;RoleRanks ranks;size_t count;
      return geometry_from_gguf(m,g,k,err) && g.tied_embeddings==expect_tied &&
        check_gguf_layout(m,g,err,&count,&ranks) && count==ts.size()+2 &&
        ranks.at(m.find("token_embd.weight"))==2 && ranks.at(m.find("output_norm.weight"))==1;
    };
    std::string err;
    check(layout(tail,err,true),"upstream sandwich norm aliases resolved across shards; physical rank kept separate from role rank");
    auto standard=tail;standard[5].name="blk.0.attn_post_norm.weight";standard[9].name="blk.0.ffn_post_norm.weight";
    check(layout(standard,err,true),"old sandwich tensor names retained");
    auto untied=tail;untied.push_back({"output.weight",{256,4},0,23});
    check(layout(untied,err,false),"untied output on another shard survives geometry and layout");
    auto conflict=tail;conflict.push_back(standard[5]);
    check(!layout(conflict,err,true) && err.find("ambiguous")!=std::string::npos,
      "ambiguous aliases are not assigned by traversal order");
    auto bad=tail;bad[9].shape={255};
    check(!layout(bad,err,true) && err.find("post_ffw_norm")!=std::string::npos,"alias shape diagnostic names the actual tensor");
    check(matches_role_shape({256,128,1,1},{256,128,1}) &&
        !matches_role_shape({256,128},{256,128,1}) && !matches_role_shape({256,1,128},{256,128}) &&
        !matches_role_shape({256,128,2},{256,128}),"only appended singleton dimensions are equivalent");

    const auto p=dir/"pattern.gguf";
    keys[4]=fixture::u32("plamo3.block_count",100); // first item after general.architecture
    std::vector<uint64_t> bits(100,1);bits[2]=bits[95]=0;
    keys.push_back(fixture::u32s("plamo3.attention.sliding_window_pattern",bits));
    fixture::write(p,keys,{});
    {GgufFile m(p.string()); ModelGeometry g;int64_t k;AttentionSchedule s;
     check(geometry_from_gguf(m,g,k,err) && read_attention_schedule(m,g,s) && s.size()==100 &&
           !resolve_attention(g,96) && resolve_attention(g,2,&s)==A::Gqa && resolve_attention(g,95,&s)==A::Gqa &&
           resolve_attention(g,96,&s)==A::SlidingWindow,"explicit per-layer mask beyond the retained metadata sample takes precedence");}
    bits[96]=2;keys.back()=fixture::u32s("plamo3.attention.sliding_window_pattern",bits);fixture::write(p,keys,{});
    {GgufFile m(p.string());ModelGeometry g;int64_t k;AttentionSchedule s={A::Gqa};
     check(geometry_from_gguf(m,g,k,err) && !read_attention_schedule(m,g,s) && s==AttentionSchedule{A::Gqa},
           "invalid bit after sample is not published as a partial schedule");}

    {auto no_swa=dense;no_swa.sliding_window=0;no_swa.swa_pattern=-1;
     check(resolve_attention(no_swa,1)==A::Gqa,"no sliding window does not require a mask");}
    using namespace strata::kernels;
    const auto f32=resolve_embedding_rows(0,3,3,36),f16=resolve_embedding_rows(1,3,3,18);
    const uint8_t half_rows[18]={0,0,0,0x3c,0,0xc0,0,0,0,0,0,0,0,0x3c,0,0x40,0,0x42};
    const float float_rows[]={0,1,-2,0,0,0,1,2,3};
    bool good=f32.route==EmbeddingRowRoute::F32 && f32.pitch==12 && f16.route==EmbeddingRowRoute::F16 && f16.pitch==6;
    for(int id:{2,0,2})for(int i=0;i<3;++i){
        good=good && typed_embedding_value(half_rows+f16.pitch*id,i,true)==float_rows[3*id+i]
          && typed_embedding_value(reinterpret_cast<const uint8_t*>(float_rows)+f32.pitch*id,i,false)==float_rows[3*id+i];}
    check(good,"F16/F32 token tables use actual pitch, including non-block width, last/repeated IDs");
    check(resolve_embedding_rows(8,256,3,272*3).route==EmbeddingRowRoute::QuantBlock &&
          !resolve_embedding_rows(0,3,3,35) && !resolve_embedding_rows(8,33,1,34) &&
          !resolve_embedding_rows(12345,256,3,100) && !resolve_embedding_rows(0,512,UINT64_MAX,42),
          "exact image extents required by the actual gather; packed rows retain their own route");

    using O=common::GateUpOrder; using FF=common::FfnKind;
    using namespace plamo3::kernels;
    const float gate[]={1,2}, up[]={-1,3}, gu[]={1,2,-1,3}, ug[]={-1,3,1,2}, eu[]={1,-1,2,3}, ou[]={-1,1,3,2};
    for(auto [order,src]:std::initializer_list<std::pair<O,const float*>>{{O::Separate,gate},{O::GateThenUp,gu},{O::UpThenGate,ug},{O::EvenGate,eu},{O::OddGate,ou}}) {
        float out[2]={};bool separate=order==O::Separate;
        check(ref_swiglu_views_f32(FF::DenseSwiGlu,order,2,src,separate?2:4,up,2,out,2) &&
              std::abs(out[0]+.731059f)<1e-5 && std::abs(out[1]-5.28478f)<1e-5,"resolved Gate and Up preserve nonlinear operand order");
    }
    {auto unresolved=common::resolve_ffn_projection(3,false,FF::DenseSwiGlu,O::EvenGate);
     auto split=common::resolve_ffn_projection(3,true,FF::DenseSwiGlu,O::Separate);
     check(unresolved.first_width==6 && unresolved.activation==common::SwiGluRoute::Unresolved &&
           split.first_width==3 && split.second_width==3 && split.activation==common::SwiGluRoute::Separate,
           "unavailable activation never discards a compatible projection");}
    float out[2]={7,7};check(!ref_swiglu_views_f32(FF::DenseGeGlu,O::GateThenUp,2,gu,4,nullptr,0,out,2) &&
       !ref_swiglu_views_f32(FF::DenseSwiGlu,O::EvenGate,2,eu,3,nullptr,0,out,2) &&
       !common::gate_up_views(O::EvenGate,UINT64_MAX) && out[0]==7 && out[1]==7,"incomplete, unknown, or incompatible FFN activations leave output untouched");
}
int real_model(const std::string& any) {
    try {
        const strata::GgufModel m = strata::GgufModel::open(any);
        const std::string arch = strata::check_architecture(m.meta());
        std::printf("  %zu shard(s); architecture guard: %s; engine guard: %s\n", m.size(),
                    arch.empty() ? "ok" : arch.c_str(),
                    strata::check_engine_architecture(m.meta()).empty() ? "runs"
                                                                         : strata::check_engine_architecture(m.meta()).c_str());
        if (!arch.empty()) return 1;
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        if (!strata::core::geometry_from_gguf(m, g, k, err)) {
            std::printf("  geometry: %s\n", err.c_str());
            return 1;
        }
        std::printf("  family %s: layers %lld (+%lld MTP), hidden %lld, attention %lld/%lld x %lld every %lld, GDN K %lld"
                    " V %lld x %lld conv %lld (%lld), MoE %lld experts top-%lld FF %lld shared %lld, hc %lld, indexer"
                    " %lld, vocab %lld\n",
                    strata::model_family_title(g.family), (long long) g.n_layers, (long long) g.n_mtp_layers,
                    (long long) g.n_embd, (long long) g.n_head, (long long) g.n_head_kv, (long long) g.head_dim,
                    (long long) g.qsa_interval, (long long) g.ssm_k_heads, (long long) g.ssm_v_heads,
                    (long long) g.ssm_state_size, (long long) g.ssm_conv_channels, (long long) g.ssm_d_conv,
                    (long long) g.n_expert, (long long) k, (long long) g.n_ff, (long long) g.n_ff_shexp,
                    (long long) g.hc, (long long) g.idx_q_heads, (long long) g.n_vocab);
        const std::string mm = strata::core::compiled_geometry_mismatch(g);
        std::printf("  compiled kernels: %s\n", mm.empty() ? "match" : mm.c_str());
        size_t n = 0;
        const bool ok = strata::core::check_gguf_layout(m, g, err, &n);
        std::printf("  layout: %s (%zu tensors checked)\n", ok ? "ok" : err.c_str(), n);
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("model_family_test\n");
    TempDir d;
    graph_intake(d.path);
    {
        // the guards
        const fs::path q36 = d.path / "q36.gguf", fn = d.path / "fn.gguf", other = d.path / "other.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 8), {});
        fixture::write(fn, metadata("qwen4exp", kTarget, 8), {});
        fixture::write(other, {fixture::str("general.architecture", "llama")}, {});
        const strata::GgufFile a(q36.string()), b(fn.string()), c(other.string());
        check(strata::model_family(a) == strata::ModelFamily::Qwen35Moe &&
                  strata::model_family(b) == strata::ModelFamily::Qwen4Exp &&
                  strata::model_family(c) == strata::ModelFamily::Unknown,
              "model_family: qwen35moe, qwen4exp, unknown");
        check(strata::check_architecture(a).empty(), "the architecture guard accepts qwen35moe");
        check(strata::check_architecture(b).empty(), "the architecture guard accepts qwen4exp");
        check(strata::check_architecture(c).find("'llama'") != std::string::npos, "and refuses llama, naming it");
        const std::string e = strata::check_engine_architecture(a);
        check(e.find("Qwen3.6-35B-A3B") != std::string::npos && e.find("does not run it yet") != std::string::npos,
              "the engine guard refuses Qwen3.6: recognised, not supported yet");
        check(strata::check_engine_architecture(b).empty(), "the engine guard runs qwen4exp");
        std::vector<Kv> kv = metadata("qwen35moe", kQwen36, 8);
        for (auto it = kv.begin(); it != kv.end(); ++it)
            if (it->key == "qwen35moe.ssm.time_step_rank") { kv.erase(it); break; }
        const fs::path miss = d.path / "miss.gguf";
        fixture::write(miss, kv, {});
        check(strata::check_architecture(strata::GgufFile(miss.string())).find("ssm.time_step_rank") != std::string::npos,
              "a qwen35moe file without ssm.time_step_rank is refused, naming the key");
    }
    {
        // the geometry of the real models, from their metadata values
        const fs::path q36 = d.path / "q36g.gguf", fn = d.path / "fng.gguf";
        fixture::write(q36, metadata("qwen35moe", kQwen36, 248320), {});
        fixture::write(fn, metadata("qwen4exp", kTarget, 248320), {});
        strata::core::ModelGeometry g;
        int64_t k = 0;
        std::string err;
        const bool ok = geometry_of(q36, g, k, err);
        check(ok, "Qwen3.6 geometry reads" + (ok ? std::string() : ": " + err));
        check(g.family == strata::ModelFamily::Qwen35Moe && g.n_layers == 40 && g.n_mtp_layers == 1 && g.n_embd == 2048,
              "Qwen3.6: 40 trunk layers + 1 MTP block, hidden 2048");
        check(g.n_qsa_layers() == 10 && g.n_gdn_layers() == 30 && strata::core::layer_kind(g, 3) ==
                  strata::core::LayerKind::Attention && strata::core::layer_kind(g, 40) == strata::core::LayerKind::Mtp,
              "Qwen3.6: 10 attention / 30 GDN layers, layer 40 is the MTP block");
        check(g.ssm_k_heads == 16 && g.ssm_v_heads == 32 && g.ssm_conv_channels == 8192 && g.ssm_value_dim == 4096,
              "Qwen3.6 GDN: 16 K groups, 32 V heads, conv 8192, inner 4096");
        check(g.n_head == 16 && g.n_head_kv == 2 && g.head_dim == 256 && !g.has_indexer() && !g.has_hyper_connections(),
              "Qwen3.6 attention: 16 Q / 2 KV x 256, no indexer, no hyper-connections");
        check(g.n_expert == 256 && k == 8 && g.n_ff == 512 && g.n_ff_shexp == 512 && g.n_vocab == 248320,
              "Qwen3.6 MoE: 256 experts top-8, FF 512, shared 512; vocab 248320");
        check(!strata::core::compiled_geometry_mismatch(g).empty(), "Qwen3.6 does not match the compiled kernels");
        strata::core::ModelGeometry f;
        const bool okf = geometry_of(fn, f, k, err);
        check(okf && strata::core::compiled_geometry_mismatch(f).empty() && k == cshape.n_expert_used &&
                  f.n_expert == cshape.n_expert && f.n_layers == cshape.n_layers && f.n_mtp_layers == cshape.n_mtp_layers &&
                  f.ssm_conv_channels == cshape.ssm_conv_channels && f.n_vocab == 248320 && f.hc_dim() == cshape.hc_dim(),
              "qwen4exp metadata gives the compiled geometry and the file's MTP tail");
        const fs::path legacy = d.path / "flash-next.gguf";
        fixture::write(legacy, metadata("qwen4exp", kFlashNext, 8), {});
        const bool legacy_fits = strata::core::compiled_geometry_mismatch(strata::core::ModelGeometry{}).empty();
        check(geometry_of(legacy, f, k, err) == legacy_fits, "Flash-Next metadata runs only on a matching build");
        const fs::path trunk = d.path / "trunk.gguf";
        fixture::write(trunk, {fixture::str("general.architecture", "qwen4exp"),
                               fixture::u32("qwen4exp.block_count", cshape.n_layers),
                               fixture::u32("qwen4exp.embedding_length", cshape.n_embd),
                               fixture::u32("qwen4exp.attention.head_count", cshape.n_head),
                               fixture::u32("qwen4exp.attention.head_count_kv", cshape.n_head_kv),
                               fixture::u32("qwen4exp.expert_count", cshape.n_expert),
                               fixture::u32("qwen4exp.expert_used_count", cshape.n_expert_used)}, {});
        check(geometry_of(trunk, f, k, err) && f.n_mtp_layers == 0 && f.n_layers == cshape.n_layers &&
                  strata::core::compiled_geometry_mismatch(f).empty(),
              "a trunk-only file inherits the compiled FF and GDN widths, not Flash-Next's");
        Dims coder = kTarget;
        coder.experts /= 2;
        const fs::path cp = d.path / "coder.gguf";
        fixture::write(cp, metadata("qwen4exp", coder, 8), {});
        check(geometry_of(cp, f, k, err) && f.n_expert == (int64_t) coder.experts && strata::core::compiled_geometry_mismatch(f).empty(),
              "a pruned expert count is a run-time size, not a kernel mismatch");
        Dims wrong = kQwen36;
        wrong.inner = 4000;
        const fs::path wp = d.path / "wrong.gguf";
        fixture::write(wp, metadata("qwen35moe", wrong, 8), {});
        check(!geometry_of(wp, f, k, err) && err.find("ssm.inner_size") != std::string::npos,
              "an inconsistent ssm.inner_size is refused");
    }
    {
        // the layout tables
        check(layout_error(d.path, "qwen35moe", kTiny36, 16, nullptr).empty(),
              "a complete qwen35moe file passes its layout (incl. the nextn MTP block)");
        const std::string ef = layout_error(d.path, "qwen4exp", kTinyFlash, 16, nullptr);
        check(ef.empty(), "a complete qwen4exp file passes its layout (hyper-connections, indexer)" +
                              (ef.empty() ? std::string() : ": " + ef));
        std::string e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto& t : ts)
                if (t.name == "blk.1.ssm_conv1d.weight") t.shape[1] += 1;
        });
        check(e.find("blk.1.ssm_conv1d.weight") != std::string::npos && e.find("wants") != std::string::npos,
              "a wrong shape is refused, naming the tensor and both shapes");
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.4.nextn.eh_proj.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.4.nextn.eh_proj.weight", "a missing MTP tensor is refused");
        e = layout_error(d.path, "qwen35moe", kTiny36, 16, [](std::vector<Tensor>& ts) {
            ts.push_back({"blk.0.hc_attn_norm.weight", {64}, F32, 99});
        });
        check(e.find("blk.0.hc_attn_norm.weight") != std::string::npos && e.find("not in the") != std::string::npos,
              "a tensor the qwen35moe table does not name is refused");
        e = layout_error(d.path, "qwen4exp", kTinyFlash, 16, [](std::vector<Tensor>& ts) {
            for (auto it = ts.begin(); it != ts.end(); ++it)
                if (it->name == "blk.3.indexer.k_proj.weight") { ts.erase(it); break; }
        });
        check(e == "missing blk.3.indexer.k_proj.weight", "Flash-Next: a missing indexer tensor is refused (" + e + ")");
    }
    std::printf(g_fail ? "FAILED (%d)\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}
