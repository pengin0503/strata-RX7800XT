// tests/core/gguf_split_test.cpp - a split model's shards (strata::gguf_split_paths) and their joint view
// (strata::GgufModel), on synthetic GGUFs: no model, no GPU.
//
// The layout is Unsloth's UD-Q4_K_XL in miniature: shard 1 holds the metadata and no tensor, shards 2-4 the
// tensors, and layer 11's down sits in shard 2 while its gate and up are in shard 3.  Then the ways a real
// download goes wrong: a shard missing, a shard of another model (split keys that disagree), a tensor in two
// shards, a directory that does not add up to split.tensors.count, a truncated shard, and shard 1 opened alone.
#include "gguf_fixture.hpp"

#include "strata/artifact/gguf_split.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-gguf-split-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

std::string shard_name(int i, int n) {
    char b[64];
    std::snprintf(b, sizeof b, "Model-UD-Q4_K_XL-%05d-of-%05d.gguf", i, n);
    return b;
}

using fixture::Tensor;
const uint32_t F32 = 0, Q8_0 = 8;

/// Writes the 4-shard model; `mutate(i, kv, tensors)` may change shard i (0-based) before it is written.
template <class F> std::vector<std::string> write_model(const fs::path& dir, F mutate, uint64_t total = 7) {
    std::vector<std::string> paths;
    for (int i = 0; i < 4; ++i) {
        std::vector<fixture::Kv> kv;
        if (i == 0) kv.push_back(fixture::str("general.architecture", "qwen4exp"));
        for (const auto& k : fixture::split_keys((uint64_t) i, 4, total)) kv.push_back(k);
        std::vector<Tensor> ts;
        if (i == 1) ts = {{"output.weight", {64, 4}, Q8_0, 1}, {"token_embd.weight", {64, 4}, Q8_0, 2},
                          {"blk.11.ffn_down_exps.weight", {32, 32, 2}, F32, 3}};
        if (i == 2) ts = {{"blk.11.ffn_gate_exps.weight", {32, 32, 2}, F32, 4},
                          {"blk.11.ffn_up_exps.weight", {32, 32, 2}, F32, 5}, {"blk.12.attn_q.weight", {32, 8}, F32, 6}};
        if (i == 3) ts = {{"output_norm.weight", {32}, F32, 7}};
        uint64_t cut = 0;
        mutate(i, kv, ts, cut);
        const fs::path p = dir / shard_name(i + 1, 4);
        fixture::write(p, kv, ts, cut);
        paths.push_back(p.string());
    }
    return paths;
}
auto same = [](int, std::vector<fixture::Kv>&, std::vector<Tensor>&, uint64_t&) {};

std::string error_of(const std::vector<std::string>& paths) {
    try {
        strata::GgufModel m(paths);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}
}  // namespace

// `gguf_split_test --real SHARD`: the same view of a real model (headers only): its shards, the architecture
// check on the metadata shard, and where the tensors the engine reads by name live.
int real_model(const std::string& any) {
    try {
        const strata::GgufModel m = strata::GgufModel::open(any);
        size_t tensors = 0;
        for (size_t i = 0; i < m.size(); ++i) {
            std::printf("  shard %zu: %s, %zu tensors, data at %llu\n", i + 1, m.shard(i).path().c_str(),
                        m.shard(i).tensors().size(), (unsigned long long) m.shard(i).data_start());
            tensors += m.shard(i).tensors().size();
        }
        const std::string arch = strata::check_architecture(m.meta());
        std::printf("  %zu tensors; architecture check on the metadata shard: %s\n", tensors,
                    arch.empty() ? "ok" : arch.c_str());
        int bad = arch.empty() ? 0 : 1;
        for (const char* name : {"output.weight", "token_embd.weight", "per_layer_token_embd.weight",
                                 "blk.1.ple_key.weight", "blk.11.ffn_gate_exps.weight", "blk.11.ffn_up_exps.weight",
                                 "blk.11.ffn_down_exps.weight"}) {
            size_t s = 0;
            const strata::TensorInfo* t = m.find(name, &s);
            if (!t) { std::printf("  %-30s absent\n", name); continue; }
            const bool ok = m.in_bounds(*t, s);
            bad += !ok;
            std::printf("  %-30s shard %zu, %s, %llu B, %s\n", name, s + 1, t->type_name(),
                        (unsigned long long) strata::tensor_payload_bytes(*t), ok ? "in bounds" : "OUT OF BOUNDS");
        }
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("gguf_split_test\n");
    // All metadata-only shards, sole tensor shard at any ordinal, and a
    // warm receipt must preserve the shard index and miss semantics without
    // a cross-shard index allocation.
    for(int owner=-1;owner<4;++owner) {
        TempDir d;
        const auto paths = write_model(d.path,[&](int i,auto&,auto& tensors,uint64_t&){
            tensors.clear();
            if(i==owner) tensors.push_back({"only.weight",{16},F32,17});
        },owner<0?0:1);
        strata::GgufModel full(paths);
        size_t at=99;
        const auto* t=full.find("only.weight",&at);
        check((owner<0 ? !t && at==99 : t && at==size_t(owner) &&
              full.in_bounds(*t,at) && full.shard(at).find(t->name)==t),
              "sole data-directory lookup preserves owner/miss");
        auto prior=full.validation();
        auto native=strata::GgufModel::native_weights(paths,&prior);
        size_t other=99;
        const auto* u=native.find("only.weight",&other);
        check(bool(t)==bool(u) && at==other,"native narrow lookup preserves owner");
        at=77;
        check(!full.find("only.weigh",&at)&&at==77,"direct directory missing prefix leaves output shard unchanged");
        strata::GgufModel moved(std::move(full));
        at=99;
        check(bool(moved.find("only.weight",&at))==bool(t) && at==other,
              "direct directory index survives model move");
    }

    {
        TempDir d;
        const auto check_arch = [&](const fixture::Kv& k) {
            return error_of(write_model(d.path, [&](int i, auto& kv, auto&, uint64_t&) {
                if (i == 1) kv.push_back(k);
            }));
        };
        check(check_arch(fixture::str("general.architecture", "qwen4exp")).empty(),
              "matching replicated shard architecture accepted");
        check(!check_arch(fixture::str("general.architecture", "glimmer")).empty(),
              "shard from another architecture rejected before indexing");
        check(!check_arch(fixture::u32("general.architecture", 1)).empty(),
              "ill-typed replicated architecture rejected");
    }
    {
        TempDir d;
        using namespace fixture;
        const auto path = d.path / "single.gguf";
        auto error = [&](const std::vector<Kv>& keys) {
            fixture::write(path, keys, {});
            return error_of({path.string()});
        };
        check(error(split_keys(0, 1, 0)).empty(), "a consistent one-shard declaration is valid");
        check(!error(split_keys(1, 1, 0)).empty(), "a standalone shard cannot declare a nonzero ordinal");
        check(!error(split_keys(0, 1, 1)).empty(), "a standalone shard's tensor count is checked");
        check(!error({str("split.count", "1")}).empty(), "a split count must be an integer");
        check(!error({u32("general.alignment", 32), u32("general.alignment", 64)}).empty(),
              "a duplicate metadata key cannot silently override alignment");
        check(!error({str("general.alignment", "64")}).empty(), "alignment is not a string");
        const auto no_type = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 0) kv[1] = fixture::str("split.no", "0");
        });
        check(!error_of(no_type).empty(), "the first shard's ordinal must be an integer, not a string");
        const auto partial = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 0) kv.pop_back();
        });
        check(!error_of(partial).empty(), "shards must agree whether a tensor total is declared");
        const auto no_total = write_model(d.path, [](int, auto& kv, auto&, uint64_t&) { kv.pop_back(); });
        check(error_of(no_total).empty(), "tensor total remains optional when omitted consistently");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, same);
        strata::GgufModel moved = [&, paths] {
            strata::GgufModel source(paths);
            return strata::GgufModel(std::move(source));
        }();
        size_t at = 99;
        const auto* t = moved.find("blk.11.ffn_down_exps.weight", &at);
        check(t && at == 1 && moved.in_bounds(*t, at) && moved.shard(at).find(t->name) == t,
              "the moved model owns every tensor name, lookup entry and payload mapping");
        strata::GgufModel other(paths);
        other = std::move(moved);
        check(other.find("blk.11.ffn_down_exps.weight", &at) == t && at == 1,
              "move assignment retains the original owned tensor and its name");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, same);
        // any shard names the family; the list is in split order, metadata shard first
        std::vector<std::string> got;
        try { got = strata::gguf_split_paths(paths[2]); } catch (...) {}
        check(got == paths, "gguf_split_paths from shard 3: the 4 shards in order");
        try { got = strata::gguf_split_paths(paths[0]); } catch (...) { got.clear(); }
        check(got == paths, "gguf_split_paths from shard 1: the same 4 shards");
        check(strata::gguf_split_paths((d.path / "plain.gguf").string()).size() == 1,
              "a name without -NNNNN-of-MMMMM is a model of one file");
        std::string err;
        try {
            const strata::GgufModel m(paths);
            size_t s_out = 9, s_gate = 9, s_down = 9, s_up = 9;
            const strata::TensorInfo* out = m.find("output.weight", &s_out);
            const strata::TensorInfo* gate = m.find("blk.11.ffn_gate_exps.weight", &s_gate);
            const strata::TensorInfo* up = m.find("blk.11.ffn_up_exps.weight", &s_up);
            const strata::TensorInfo* down = m.find("blk.11.ffn_down_exps.weight", &s_down);
            check(m.size() == 4 && m.meta().get("general.architecture") && m.meta().tensors().empty(),
                  "shard 1: the metadata, no tensor");
            check(out && s_out == 1 && m.in_bounds(*out, s_out), "output.weight found in shard 2, in bounds");
            check(gate && up && down && s_gate == 2 && s_up == 2 && s_down == 1,
                  "layer 11 per role: gate/up in shard 3, down in shard 2");
            // Borrow typed substrings, not NUL-terminated strings. This also exercises the shard-local lookup.
            const std::string decorated = "[blk.11.ffn_gate_exps.weight]";
            const auto sub = std::string_view(decorated).substr(1, decorated.size() - 2);
            size_t borrowed_shard = 99;
            check(m.find(sub, &borrowed_shard) == gate && borrowed_shard == 2 && m.shard(2).find(sub) == gate,
                  "split and shard-local find accept borrowed non-NUL-terminated names");
            check(m.find(sub.substr(0, sub.size() - 1), &borrowed_shard) == nullptr && borrowed_shard == 2,
                  "a prefix is not a name and a miss leaves the output shard alone");
            const std::string decorated_meta = "[general.architecture]";
            const auto meta_key = std::string_view(decorated_meta).substr(1, decorated_meta.size() - 2);
            check(m.meta().get(meta_key) == m.meta().get("general.architecture") && m.meta().get(meta_key) != nullptr,
                  "metadata may be found by a borrowed non-NUL-terminated key");
            check(m.find("blk.99.ffn_gate_exps.weight") == nullptr, "an absent tensor is nullptr");
            check(strata::check_architecture(m.meta()).find("block_count") != std::string::npos,
                  "the architecture guard reads the metadata shard (and wants its keys)");
        } catch (const std::exception& e) {
            err = e.what();
        }
        check(err.empty(), "the 4-shard model opens" + (err.empty() ? std::string() : ": " + err));
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, same);
        fs::remove(paths[3]);
        std::string err;
        try { strata::gguf_split_paths(paths[0]); } catch (const std::exception& e) { err = e.what(); }
        check(err.find("missing model shard") != std::string::npos && err.find(shard_name(4, 4)) != std::string::npos,
              "a missing shard is an error that names it");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto&, auto& ts, uint64_t&) {
            if (i == 3) ts.push_back({"blk.11.ffn_up_exps.weight", {32, 32, 2}, F32, 9});
        }, 8);
        const std::string err = error_of(paths);
        check(err.find("in two shards") != std::string::npos && err.find(shard_name(3, 4)) != std::string::npos &&
                  err.find(shard_name(4, 4)) != std::string::npos,
              "a tensor in two shards is refused, naming both");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 2) kv = fixture::split_keys(1, 4, 7);    // says it is shard 2
        });
        check(error_of(paths).find("does not declare itself shard 3 of 4") != std::string::npos,
              "a shard whose split.no disagrees with its place is refused");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 3) kv = fixture::split_keys(3, 4, 9);    // another model's split.tensors.count
        });
        check(!error_of(paths).empty(), "a shard of another model (split.tensors.count differs) is refused");
    }
    {
        // M1 (#12271): a swapped shard may carry an older total than shard 1's authoritative baseline.
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 3) kv = fixture::split_keys(3, 4, 5);    // older total from before the swap
        });
        check(error_of(paths).empty(), "a later shard with an older split.tensors.count is accepted");
        check(strata::GgufModel(paths).find("output.weight", nullptr) != nullptr,
              "the accepted swapped shard still owns its tensors");
    }
    {
        // M1: a later shard may omit split.tensors.count entirely when shard 1 declares the baseline.
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 3) kv = {fixture::u16("split.no", 3), fixture::u16("split.count", 4)};
        });
        check(error_of(paths).empty(), "a later shard that omits split.tensors.count is accepted");
    }
    {
        // M1: relaxing later totals keeps every other split check: directory mismatch, bad ordinal, duplicate name.
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto& kv, auto& ts, uint64_t&) {
            if (i == 3) { kv = fixture::split_keys(3, 4, 5); ts.clear(); }
        });
        check(error_of(paths).find("split.tensors.count is 7") != std::string::npos,
              "an older total still cannot hide a short tensor directory");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto&, auto& ts, uint64_t&) {
            if (i == 3) ts.clear();                         // a directory short of split.tensors.count
        });
        check(error_of(paths).find("split.tensors.count is 7") != std::string::npos,
              "shards that do not add up to split.tensors.count are refused");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 0) kv.erase(kv.begin());               // no general.architecture in shard 1
        });
        check(error_of(paths).find("general.architecture") != std::string::npos,
              "a split model whose first shard has no metadata is refused");
        check(error_of({paths[0]}).find("opened as a whole model") != std::string::npos,
              "shard 1 of 4 opened as a whole model is refused");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto&, auto&, uint64_t& cut) {
            if (i == 2) cut = 100;                          // the last tensor of shard 3 is cut short
        });
        bool truncated = false, first_ok = false;
        try {
            const strata::GgufModel m(paths);
            size_t s = 0;
            const strata::TensorInfo* q = m.find("blk.12.attn_q.weight", &s);
            const strata::TensorInfo* g = m.find("blk.11.ffn_gate_exps.weight");
            truncated = q && !m.in_bounds(*q, s);
            first_ok = g && m.in_bounds(*g, 2);
        } catch (...) {}
        check(truncated && first_ok, "a truncated shard: its last tensor is out of bounds, the others are not");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, [](int i, auto& kv, auto&, uint64_t&) {
            if (i == 0) kv[0] = fixture::str("general.architecture", "qwen35moe");
            if (i == 2) kv = fixture::split_keys(1, 4, 7);
        });
        std::string why;
        try { (void) strata::GgufModel::native_preflight(paths); }
        catch (const std::exception& e) { why = e.what(); }
        check(why == strata::model_family_not_supported(strata::ModelFamily::Qwen35Moe) &&
              error_of(paths).find("does not declare itself shard 3") != std::string::npos,
              "only native preflight checks a recognised unsupported family before split consistency");
    }
    {
        TempDir d;
        const auto paths = write_model(d.path, same);
        using strata::GgufModel;
        const char* env = std::getenv("STRATA_GGUF_HEADER_CACHE");
        const bool cache_on = !env || env[0] != '0';
        // Cache eligibility excludes the file's timestamp tick and the following two seconds.
        if (cache_on) std::this_thread::sleep_for(std::chrono::seconds(3));
        const auto receipt = GgufModel::native_preflight(paths).validation();
        {
            const auto m = GgufModel::native_weights(paths, &receipt);
            size_t s = 99;
            const auto* t = m.find("token_embd.weight", &s);
            check(m.reused_split_validation() == cache_on && t && s == 1 && m.in_bounds(*t, s) &&
                  m.shard(s).tensor_data(*t)[11] == fixture::pattern(2, 11),
                  "embedding load after preflight teardown: reuse only with cached headers, fresh payload");
            s = 99;
            check(!m.find("token_embd", &s) && s == 99 && m.find("output_norm.weight", &s) && s == 3,
                  "receipt lookup preserves misses and the owning shard, including metadata-only shard 1");
            check(!GgufModel::native_weights(paths, nullptr).reused_split_validation(),
                  "an independent override is fully validated even if its headers are warm");
        }
        auto order = paths;
        std::swap(order[1], order[2]);
        auto refusal = [&](const auto& shards) {
            try { (void) GgufModel::native_weights(shards, &receipt); }
            catch (const std::exception& e) { return std::string(e.what()); }
            return std::string();
        };
        const auto reordered = refusal(order);
        check(!reordered.empty() && reordered == error_of(order), "ordered shard identities are mandatory");
        auto alias = paths;
        alias[2] = (d.path / "." / shard_name(3, 4)).string();
        check(!GgufModel::native_weights(alias, &receipt).reused_split_validation(),
              "a different path spelling for the same shard takes the ordinary validation path");
        check(refusal(std::vector<std::string>{paths.front()}).find("opened as a whole") != std::string::npos,
              "split receipt does not validate a subset");
        TempDir replacement;
        const auto fresh = write_model(replacement.path, [](int i, auto&, auto& ts, uint64_t&) {
            if (i == 1) ts[0].seed = 42;
            if (i == 3) ts[0].name = "token_embd.weight";
        });
#ifndef _WIN32
        {
            const auto open_before_rename = GgufModel::native_weights(paths, &receipt);
            fs::rename(fresh[1], paths[1]);
            size_t s = 99;
            const auto* t = open_before_rename.find("output.weight", &s);
            check(t && s == 1 && open_before_rename.shard(s).tensor_data(*t)[23] == fixture::pattern(1, 23),
                  "deferred mapping uses its opened descriptor even after the path was replaced");
        }
#else
        fs::remove(paths[1]);
        fs::rename(fresh[1], paths[1]);
#endif
        {
            const auto m = GgufModel::native_weights(paths, &receipt);
            size_t s = 99;
            const auto* t = m.find("output.weight", &s);
            check(!m.reused_split_validation() && t && s == 1 && m.shard(s).tensor_data(*t)[23] == fixture::pattern(42, 23),
                  "same-size shard replacement: full validation; head reads the replacement payload");
        }
        const auto current = GgufModel::native_preflight(paths).validation();
        fs::remove(paths[3]);
        fs::rename(fresh[3], paths[3]);
        std::string why;
        try { (void) GgufModel::native_weights(paths, &current); }
        catch (const std::exception& e) { why = e.what(); }
        check(why.find("in two shards") != std::string::npos, "an unrelated shard cannot introduce a duplicate");
    }
    {
        TempDir d;
        const auto a = d.path / "first.gguf", b = d.path / "second.gguf";
        const std::vector<std::string> paths{a.string(), b.string()};
        auto keys = fixture::split_keys(0, 2, 4);
        keys.push_back(fixture::str("general.architecture", "qwen4exp"));
        fixture::write(a, keys, {{"first", {8}, F32, 1}, {"second", {8}, F32, 2}});
        bool duplicate = false;
        for (bool rev : {false, true}) {
            fixture::write(b, fixture::split_keys(1, 2, 4), rev
                ? std::vector<Tensor>{{"second", {8}, F32, 3}, {"first", {8}, F32, 4}}
                : std::vector<Tensor>{{"output.weight", {8}, F32, 3}, {"output.input_scale", {8}, F32, 4}});
            try {
                const auto m = strata::GgufModel::native_preflight(paths);
                const auto w = strata::GgufModel::native_weights(paths, nullptr);
                size_t s = 99;
                check(!rev && m.find("first", &s) != nullptr && s == 0 &&
                      m.find_input_scale_for("output.weight", &s) && s == 1 &&
                      w.find("output.weight", &s) != nullptr && s == 1 &&
                      !w.find("absent", &s) && s == 1,
                      "two-shard native preflight and weights use exact shard ownership");
            } catch (const std::exception& e) {
                duplicate = rev && e.what() == error_of(paths) &&
                            std::string(e.what()).find("tensor second is in two shards") != std::string::npos;
            }
        }
        check(duplicate, "two-shard native duplicate report keeps second shard's directory order");
    }
    std::printf(g_fail ? "gguf_split_test: %d FAILED\n" : "gguf_split_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
