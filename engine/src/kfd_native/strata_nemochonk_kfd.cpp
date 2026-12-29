// SPDX-License-Identifier: LGPL-3.0-or-later
// Planning and numerical checks only. No model server or simulated completions.
#include "kfd_nemochonk.hpp"
#include "nano_board.hpp"
#include "nano_expert.hpp"
#include "strata/quant/dequant.hpp"

#include <bit>
#include <charconv>
#include <fstream>
#include <iostream>

namespace {
using namespace strata::kfd::nano;
using namespace strata::nemochonk;

constexpr uint64_t MiB = 1ULL << 20;
struct Options {
    std::string path;
    Bytes caps{15360,11264,28672}, reserve{2048,512,2048};
    int probe = -1;
};

Options parse(int argc, char** argv) {
    if (argc < 3 || std::string_view(argv[1]) != "--model")
        throw std::runtime_error("usage: strata-nemochonk-kfd --model FILE [--headless] [--rx-only] "
            "[--rx-mib N] [--rtx-mib N] [--ram-mib N] [--host-check BLOCK]");
    Options o;
    o.path = argv[2];
    bool headless = false, single = false;
    auto number = [](std::string_view arg, unsigned max) {
        unsigned n{};
        auto [p,ec] = std::from_chars(arg.data(),arg.data()+arg.size(),n);
        if (ec != std::errc{} || p != arg.data()+arg.size() || n > max)
            throw std::runtime_error("invalid value: " + std::string(arg));
        return n;
    };
    bool explicit_rx = false;
    for (int i=3; i<argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--headless") headless = true;
        else if (key == "--rx-only") single = true;
        else if (++i >= argc) throw std::runtime_error("missing option value");
        else if (key == "--rx-mib") { o.caps[Rx]=number(argv[i],15872); explicit_rx=true; }
        else if (key == "--rtx-mib") o.caps[Rtx]=number(argv[i],11264);
        else if (key == "--ram-mib") o.caps[Ram]=number(argv[i],28672);
        else if (key == "--host-check") o.probe=static_cast<int>(number(argv[i],39));
        else throw std::runtime_error("unknown option: " + std::string(key));
    }
    if (!explicit_rx && headless) o.caps[Rx]=15872;
    if (!headless && o.caps[Rx]>15360) throw std::runtime_error("display cap is 15360 MiB");
    if (single) o.caps[Rtx]=o.reserve[Rtx]=0;
    else if (o.caps[Rtx] <= o.reserve[Rtx]) throw std::runtime_error("no peer space; use --rx-only");
    return o;
}

void validate(const GgufReader& reader) {
    UpstreamValidationOptions opt;
    opt.require_all_metadata_keys=false; // community files omit SSM defaults and a separate MTP
    const auto check = validate_upstream_nemochonk_gguf(reader,opt);
    if (!check.valid) throw std::runtime_error(check.errors.front());
    if (reader.get_u64(kKeyBlockCount)!=40 || reader.get_u64(kKeyExpertCount)!=512 ||
        reader.get_u64(kKeyExpertUsedCount)!=10 || reader.get_u64(kKeyMoeLatentSize)!=768 ||
        reader.get_u64("nemochonk.embedding_length")!=3072 || check.has_any_blk40_tensor)
        throw std::runtime_error("expected Nano 95B 40-block text GGUF without embedded MTP");
    for (const auto* name : {"token_embd.weight","output.weight","output_norm.weight","hc_head_read.weight"})
        if (!reader.find_tensor(name)) throw std::runtime_error(std::string("missing tensor: ")+name);
    for (const auto& block : fold_hybrid_pattern_to_upstream_blocks().blocks) {
        const auto require = [&](const char* key) {
            auto name = make_upstream_block_tensor_name(block.block_id,key);
            if (!reader.find_tensor(name)) throw std::runtime_error("missing tensor: "+name);
        };
        for (auto key : {"attn_norm.weight","attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight",
                         "hc_attn_read.weight","hc_attn_write.weight","hc_attn_mix.weight"}) require(key);
        if (block.is_gdp()) {
            for (auto key : {"ssm_a.weight","ssm_alpha.weight","ssm_beta.weight","ssm_conv1d.weight",
                             "ssm_dt.bias","ssm_norm.weight","attn_gate.weight"}) require(key);
        } else {
            for (auto key : {"indexer.attn_k.weight","indexer.attn_q_b.weight","indexer.k_norm.bias",
                             "indexer.k_norm.weight","indexer.proj.weight","indexer.q_norm.bias","indexer.q_norm.weight"}) require(key);
        }
        if (!block.has_ffn()) continue;
        for (auto key : {"hc_ffn_mix.weight","hc_ffn_read.weight","hc_ffn_write.weight","ffn_norm.weight"}) require(key);
        if (block.is_dense()) {
            require("ffn_up.weight");
            require("ffn_down.weight");
        } else {
            for (auto key : {"ffn_gate_inp.weight","ffn_latent_down.weight","ffn_latent_up.weight",
                             "ffn_pre_exp_norm.weight","ffn_routed_norm.weight","ffn_up_shexp.weight",
                             "ffn_down_shexp.weight","exp_probs_b.bias","hc_moe_read.weight"}) require(key);
        }
    }
}

// Independent scalar dequantization and FP64 accumulation validate the wave
// reference against real GGUF bytes. This deliberately does not time GPU work.
template<size_t N, size_t M>
void linear(const std::vector<uint8_t>& data, uint32_t type,
            const std::array<float,N>& x, std::array<float,M>& y) {
    std::array<float,N> row;
    for (size_t i=0; i<M; ++i) {
        if (!strata::quant::dequant_row(strata::quant::Type(type),data.data()+i*(data.size()/M),row.data(),N))
            throw std::runtime_error("no reference decoder for expert type");
        y[i] = static_cast<float>(std::inner_product(x.begin(),x.end(),row.begin(),0.0,
                                  std::plus<>(),std::multiplies<double>()));
    }
}

void host_check(const Options& o, const Plan& plan) {
    std::ifstream file(o.path,std::ios::binary);
    Input latent{};
    Output x{};
    for (unsigned i=0;i<x.size();++i) {
        x[i] = float(int(i%31)-15)/16;
        latent[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(x[i]) >> 16);
    }
    std::array<uint32_t,10> ids{0,1,2,3,4,5,6,7,8,9};
    std::array<float,10> weights{};
    for (size_t i=0;i<10;++i) weights[i]=float(i+1)/55;
    auto jobs = route(plan,static_cast<uint32_t>(o.probe),ids);
    Results rows(1), oracle(1);
    float worst=0;
    for (auto& group : jobs) for (auto& job : group) {
        const auto [up,down,owner,dest] = job.pair;
        const auto a=read_slice(file,up), b=read_slice(file,down);
        Hidden h{};
        Output y{},expected{};
        if (!reference({a.data(),latent.data(),h.data(),up.type,0},
                       {b.data(),h.data(),y.data(),down.type,0}))
            throw std::runtime_error("unsupported wave kernel for this expert");
        linear(a,up.type,x,h);
        for (float& v : h) {
            v=16.f*std::tanh(std::max(v,0.f)/16.f);
            v*=v;
        }
        linear(b,down.type,h,expected);
        auto diff=compare(expected,y);
        if (diff.errors || std::ranges::all_of(expected,[](float v){ return v==0; }))
            throw std::runtime_error("invalid or divergent expert " + std::to_string(job.rank));
        worst=std::max(worst,diff.max_abs);
        rows.put(1,job.rank,y);
        oracle.put(1,job.rank,expected);
    }
    auto diff=compare(oracle.combine(weights),rows.combine(weights));
    if (diff.errors) throw std::runtime_error("combined expert mismatch");
    std::cout << "host_check=PASS fixed_ids=0..9 synthetic_input=true block=" << o.probe
              << " max_abs=" << worst << " combined_max_abs=" << diff.max_abs << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    const auto o=parse(argc,argv);
    GgufReader reader;
    std::string err;
    if (!reader.open_and_parse(o.path,&err)) throw std::runtime_error(err);
    validate(reader);
    Bytes caps{};
    for (size_t i=0;i<3;++i) caps[i]=budget(o.caps[i],o.reserve[i])*MiB;
    auto plan=place(reader.tensors(),caps);
    if (caps[Rtx] && !plan.tiers[Rtx].count) throw std::runtime_error("no expert fits on peer");
    std::cout << "plan_only=true hardware_measured=false tensors=" << reader.tensor_count()
              << " payload_bytes=" << plan.payload_bytes << " aligned_trunk_bytes=" << plan.trunk_bytes << '\n';
    double sum=0;
    for (const auto& t : plan.tiers) sum+=t.prior;
    for (Tier tier : {Rx,Rtx,Ram}) {
        const auto& t=plan.tiers[tier];
        std::cout << std::array{"rx","rtx","ram"}[tier] << " cap_mib=" << o.caps[tier]
                  << " reserved_mib=" << o.reserve[tier] << " planned_bytes=" << t.bytes
                  << " experts=" << t.count << " prior_share=" << t.prior/sum << '\n';
    }
    if (o.probe>=0) host_check(o,plan);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
