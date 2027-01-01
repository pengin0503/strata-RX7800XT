// src/artifact/gguf_reader_test.cpp - the reader refuses what it cannot arbitrate (synthetic GGUF, no model,
// no GPU).
//
//   1. two tensors with distinct names: the file opens and find() sees both;
//   2. the same name twice: refused at open, and the error names the tensor and the file - GGUF has no
//      index to say which of the two a name means, and find() is first-match, so the alternative is a
//      lookup that silently picks by position.
//   3. no tensors, and the file ends at its header, before the 32-byte-aligned data start: the file opens,
//      with data_start() clamped to the file size.  A split model's first shard can hold metadata only and
//      end unpadded (unsloth's UD-Q5_K_XL shard 1 ends 6 bytes before its aligned data start; llama.cpp's
//      gguf-py reads it); nothing is ever read from its data section.
//   4. one tensor, and the file ends at its header: still refused at open ("data section starts past EOF").
//   5. a tensor name whose length is near 2^64: refused as a truncated header.  The bounds check was
//      `pos + n > size`, which wraps for such an n and let the read go on (std::string then threw
//      length_error, so nothing was read out of bounds, but only by luck).
//
// The fixture is a minimal GGUF v3 written here (header, no metadata, two F32[8] tensors, 32-byte
// alignment), so the test needs neither gguf-py nor a shard.  The file is closed before it is removed:
// on Windows an open mapping keeps it.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/mix1_reader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// A GGUF v3 file of F32[8] tensors named `names`, laid out 32 bytes apart from a 32-byte-aligned data start.
// `header_only`: the file ends right after the tensor directory - no alignment padding, no data.
std::filesystem::path write_gguf(const std::vector<std::string>& names, bool header_only = false) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, names.size());  // n_tensors
    put<uint64_t>(b, 0);             // n_kv
    for (size_t i = 0; i < names.size(); ++i) {
        put_str(b, names[i]);
        put<uint32_t>(b, 1);         // n_dims
        put<uint64_t>(b, 8);
        put<uint32_t>(b, 0);         // F32
        put<uint64_t>(b, 32 * i);    // offset from data_start
    }
    if (!header_only) b.resize((b.size() + 31) / 32 * 32 + 32 * names.size(), 0);
    const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
    return path;
}
}  // namespace

int main() {
    std::printf("gguf_reader_test\n");
    // Numeric arrays with >1024 elements are sampled for diagnostics, but the
    // execution geometry must inspect every actual layer, including the tail.
    for (bool bad_tail : {false, true}) {
        std::vector<uint8_t> data;
        put<uint32_t>(data,0x46554747u); put<uint32_t>(data,3);
        put<uint64_t>(data,0); put<uint64_t>(data,1);
        put_str(data,"future.heads"); put<uint32_t>(data,9);
        put<uint32_t>(data,5); put<uint64_t>(data,2048);
        for (int k=0;k<2048;++k) put<int32_t>(data,k==2047 && bad_tail ? -8 : (k%4==3 ? 12 : 0));
        const auto path=std::filesystem::temp_directory_path()/"strata_gguf_large_layer_array.gguf";
        std::ofstream(path,std::ios::binary).write(reinterpret_cast<const char*>(data.data()),data.size());
        {
            strata::GgufFile g(path.string(),strata::GgufFile::Mapping::OnPayload);
            int64_t common=0;
            const auto error=strata::read_qwen35moe_layer_int(g,"future.heads",2048,0,4,common);
            check(g.get("future.heads")->items.size()==64, "long numeric array retains only diagnostic samples");
            check(bad_tail ? error.find("[2047] = -8")!=std::string::npos : error.empty() && common==12,
                  "full-depth signed layer values validated beyond diagnostic sample");
        }
        std::filesystem::remove(path);
    }
    // Large flat numeric metadata should cost O(samples), not one MetaValue per element.
    {
        constexpr size_t n=(1u<<24)+7;
        std::vector<uint8_t> b; put<uint32_t>(b,0); put<uint64_t>(b,n); b.resize(b.size()+n);
        size_t budget=100;
        bool good=false;
        try {strata::Cursor c(b.data(),b.size()); auto v=strata::read_value(c,strata::MetaType::ARRAY,0,&budget);
             good=v.count==n && v.items.size()==64 && c.pos()==b.size() && budget==35;}
        catch(const std::runtime_error&) {}
        check(good,"numeric array uses physical wire extent, not a 16M-entry limit");
    }
    // The discarded fixed-width child still validates BOOLs and charges the
    // exact same sampled-node budget as materializing that child would.
    for (bool bad_tail : {false,true}) {
        std::vector<uint8_t> data;
        put<uint32_t>(data,static_cast<uint32_t>(strata::MetaType::ARRAY)); put<uint64_t>(data,65);
        for(size_t child=0;child<65;++child) {
            put<uint32_t>(data,static_cast<uint32_t>(strata::MetaType::BOOL)); put<uint64_t>(data,1025);
            for(size_t j=0;j<1025;++j) data.push_back(bad_tail && child==64 && j==1024 ? 7 : j%2);
        }
        size_t budget=1+65*(1+64);
        bool ok=false;
        try {
            strata::Cursor c(data.data(),data.size());
            auto v=strata::read_value(c,strata::MetaType::ARRAY,0,&budget);
            ok=!bad_tail && !budget && c.pos()==data.size() && v.items.size()==64 &&
               v.items.front().items.size()==64 && v.items.front().items.back().u==1;
        } catch(const std::runtime_error& e) {ok=bad_tail && std::strstr(e.what(),"boolean");}
        check(ok,"discarded whole physical numeric child preserves boolean and node validation");
    }
    // An explicit zero is invalid. The default of 32 is for an absent key.
    for (uint32_t alignment : {0u, 3u, 24u, 32u, 16384u, 1u << 31}) {
        std::vector<uint8_t> data;
        put<uint32_t>(data, 0x46554747u);
        put<uint32_t>(data, 3);
        put<uint64_t>(data, 0);
        put<uint64_t>(data, 1);
        put_str(data, "general.alignment");
        put<uint32_t>(data, static_cast<uint32_t>(strata::MetaType::U32));
        put<uint32_t>(data, alignment);
        const auto path = std::filesystem::temp_directory_path() / "strata_gguf_alignment_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
        const bool valid = alignment >= 8 && alignment % 8 == 0;
        try {
            strata::GgufFile file(path.string());
            check(valid && file.alignment() == alignment, "honour representable aligned metadata-only shard without allocating padding");
        } catch (const std::runtime_error& e) {
            check(!valid && std::strstr(e.what(), "general.alignment") &&
                  std::strstr(e.what(), std::to_string(alignment).c_str()), "report invalid GGUF alignment value");
        }
        std::filesystem::remove(path);
    }
    // Real payload: a multiple of 8 need not be a power of two.
    // GGUF wire inspection uses checked arithmetic, not a bitmask.
    {
        std::vector<uint8_t> data;
        put<uint32_t>(data, 0x46554747u);
        put<uint32_t>(data, 3);
        put<uint64_t>(data, 1);
        put<uint64_t>(data, 1);
        put_str(data, "general.alignment");
        put<uint32_t>(data, static_cast<uint32_t>(strata::MetaType::U32));
        put<uint32_t>(data, 24);
        put_str(data, "unknown_brand.weight");
        put<uint32_t>(data, 1);
        put<uint64_t>(data, 4);
        put<uint32_t>(data, 0);
        put<uint64_t>(data, 0);
        const size_t start = (data.size() + 23) / 24 * 24;
        data.resize(start + 16, 0);
        const auto path = std::filesystem::temp_directory_path() / "strata_gguf_alignment_payload_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
        try {
            strata::GgufFile file(path.string());
            const auto* t = file.find("unknown_brand.weight");
            check(file.data_start() == start && t && file.tensor_data(*t),
                  "24-byte aligned real tensor payload stays accessible");
        } catch (const std::runtime_error& e) {
            std::printf("  (%s)\n", e.what());
            check(false, "24-byte alignment is a valid wire layout");
        }
        std::filesystem::remove(path);
    }
    {
        for (auto [type, value] : {std::pair{strata::MetaType::U64, UINT64_MAX},
                                   std::pair{strata::MetaType::I64, UINT64_C(0x8000000000000000)},
                                   std::pair{strata::MetaType::F32, UINT64_C(0x42000000)}}) {
            std::vector<uint8_t> data;
            put<uint32_t>(data, 0x46554747u);
            put<uint32_t>(data, 3);
            put<uint64_t>(data, 0);
            put<uint64_t>(data, 1);
            put_str(data, "general.alignment");
            put<uint32_t>(data, static_cast<uint32_t>(type));
            if (type == strata::MetaType::F32) put<uint32_t>(data, static_cast<uint32_t>(value));
            else put<uint64_t>(data, value);
            const auto path = std::filesystem::temp_directory_path() / "strata_gguf_alignment_type_test.gguf";
            std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data.data()), data.size());
            std::string err;
            try { strata::GgufFile file(path.string()); }
            catch (const std::runtime_error& e) { err = e.what(); }
            check(err.find("general.alignment") != std::string::npos &&
                  err.find(type == strata::MetaType::F32 ? "not an integer" :
                           type == strata::MetaType::I64 ? "-9223372036854775808" : "18446744073709551615") != std::string::npos,
                  "invalid alignment errors distinguish type, negative and overflow");
            std::filesystem::remove(path);
        }
    }
    // Physical recognition must never imply legacy artifact/GPU admission.
    {
        const auto* q8k = strata::quant::gguf_wire_layout(15u);
        const auto* fp8 = strata::quant::gguf_wire_layout(43u);
        check(q8k && q8k->elements == 256 && q8k->bytes == 292, "physical-only Q8_K geometry");
        check(fp8 && fp8->elements == 1 && fp8->bytes == 1, "physical-only F8_E4M3 geometry");
        for (uint32_t id = 0; id < 256; ++id) {
            const bool expected = (id <= 24 && id != 4 && id != 5 && id != 15) ||
                id == 29 || id == 30 || id == 39 || id == 40 || id == 42 ||
                (id >= 143 && id <= 149);
            int ne=-7, nb=-9;
            const bool admitted = strata::block_geometry(id, ne, nb);
            check(admitted == expected, "legacy artifact geometry role unchanged");
            const auto* wire = strata::quant::gguf_wire_layout(id);
            if (admitted) check(wire && uint32_t(ne)==wire->elements && uint32_t(nb)==wire->bytes,
                                "legacy artifact geometry equals physical layout");
            else check(ne==-7 && nb==-9, "failed geometry does not publish output");
        }
        check(!strata::quant::gguf_wire_layout(255u) && !strata::quant::gguf_wire_layout(UINT32_MAX),
              "unknown physical wire IDs are closed");
        check(strata::quant::fixed_block_wire_bytes(256,98,512,256) == 196,
              "two complete fixed block rows");
        check(!strata::quant::fixed_block_wire_bytes(256,98,512,128),
              "physical shape must not share blocks between rows");
        check(!strata::quant::fixed_block_wire_bytes(1,8,UINT64_MAX),
              "physical byte count overflow is closed");
    }

    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_k.weight"});
        std::string err;
        size_t n = 0;
        bool both = false;
        try {
            strata::GgufFile g(path.string());
            n = g.tensors().size();
            both = g.find("blk.0.attn_q.weight") && g.find("blk.0.attn_k.weight");
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 2 && both, "distinct names: the file opens and find() sees both tensors");
    }
    {
        const auto path=write_gguf({"short.weight","other.weight"});
        const auto refuses=[](auto&& action) {
            try { action(); } catch(const std::runtime_error&) { return true; }
            return false;
        };
        {
            const strata::GgufFile g(path.string(),strata::GgufFile::Mapping::OnPayload);
            const auto* valid=g.find("short.weight");
            check(valid && g.tensor_data(*valid)!=nullptr,"complete F32 payload still maps");
            auto forged=*valid;
            forged.shape={UINT64_MAX,2};
            check(refuses([&]{(void)g.tensor_data(forged);}),"overflowing tensor cannot expose a raw pointer");
            forged.shape={24};
            check(refuses([&]{(void)g.tensor_data(forged);}),"declared full tensor exceeding file refused before pointer publication");
            check(g.diagnostic_tensor_prefix(forged,32)!=nullptr &&
                  refuses([&]{(void)g.diagnostic_tensor_prefix(forged,65);}),
                  "explicit diagnostics allow only the physically available prefix");
            forged.offset=1;
            forged.shape={8};
            check(refuses([&]{(void)g.tensor_data(forged);}),"unaligned tensor offset cannot reach typed execution paths");
            forged.shape={8};
            forged.offset=64;
            check(refuses([&]{(void)g.tensor_data(forged);}),"nonempty tensor at EOF refused");
            forged.offset=0;
            forged.type=12;
            forged.shape={128,2};
            check(refuses([&]{(void)g.tensor_data(forged);}),"incomplete quantized row refused even when total aligned");
            forged.type=255;
            forged.shape={8};
            check(refuses([&]{(void)g.tensor_data(forged);}),"unknown physical geometry cannot expose read pointer");
            forged.type=43;
            const auto m=strata::GgufModel::open(path.string());
            check(m.in_bounds(forged,0), "wire-only F8 model span agrees with file reader");
            forged.shape={65};
            check(!m.in_bounds(forged,0),"incomplete wire-only span outside file fails");
            forged.shape={8};
            check(g.tensor_data(forged)!=nullptr && strata::tensor_payload_bytes(forged)==0,
                  "physical-only F8 span can be inspected without legacy compute admission");
        }
        std::filesystem::remove(path);
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight", "blk.0.attn_q.weight"});
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(!err.empty(), "the same name twice: refused at open");
        check(err.find("blk.0.attn_q.weight") != std::string::npos, "  the error names the tensor");
        check(err.find(path.filename().string()) != std::string::npos, "  the error names the file");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({}, true);   // 24 bytes: the aligned data start (32) is past EOF
        std::string err;
        uint64_t size = 0, start = 1;
        size_t n = 1;
        try {
            strata::GgufFile g(path.string());
            size = g.file_size();
            start = g.data_start();
            n = g.tensors().size();
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.empty() && n == 0, "no tensors, ends before the aligned data start: the file opens");
        check(err.empty() && start == size, "  data_start() is the file size (nothing to read past it)");
        if (!err.empty()) std::printf("  (%s)\n", err.c_str());
    }
    {
        const auto path = write_gguf({"blk.0.attn_q.weight"}, true);
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("data section starts past EOF") != std::string::npos,
              "one tensor, ends before the aligned data start: refused at open");
    }
    {
        // 63 bytes remain after the metadata. Even two empty-name 1-D
        // entries need 64: reject the count before reserving or decoding.
        std::vector<uint8_t> b;
        put<uint32_t>(b, 0x46554747u);
        put<uint32_t>(b, 3);
        put<uint64_t>(b, 2);
        put<uint64_t>(b, 1);
        put_str(b, "flag");
        put<uint32_t>(b, (uint32_t)strata::MetaType::U8);
        put<uint8_t>(b, 1);
        b.resize(b.size() + 63, 0);
        const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
        std::string err;
        try { strata::GgufFile g(path.string()); }
        catch (const std::exception& e) { err = e.what(); }
        std::filesystem::remove(path);
        check(err.find("unexpected end of file in header") != std::string::npos,
              "impossible directory count rejected before reading the first tensor");
    }
    {
        std::vector<uint8_t> b;
        put<uint32_t>(b, 0x46554747u);
        put<uint32_t>(b, 3);
        put<uint64_t>(b, 1);                       // n_tensors
        put<uint64_t>(b, 0);                       // n_kv
        put<uint64_t>(b, UINT64_MAX - 15);         // the name's length: pos (32) + it wraps to 16
        b.resize(64, 0);
        const auto path = std::filesystem::temp_directory_path() / "strata_gguf_reader_test.gguf";
        std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize)b.size());
        std::string err;
        try {
            strata::GgufFile g(path.string());
        } catch (const std::exception& e) {
            err = e.what();
        }
        std::filesystem::remove(path);
        check(err.find("unexpected end of file in header") != std::string::npos,
              "a name length near 2^64: refused as a truncated header");
        if (err.find("unexpected end of file in header") == std::string::npos) std::printf("  (%s)\n", err.c_str());
    }
    {
        std::vector<std::string> names;
        for (int i = 0; i < 120; ++i) names.push_back("blk." + std::to_string(i) + ".attn_q.weight");
        const auto path = write_gguf(names);
        const auto old = names.back();
        {
            const strata::GgufFile first(path.string()), second(path.string());
            check(first.data_start() > 4096 && first.find(old) && second.find(old),
                  "unchanged GGUF reopens with its complete tensor index");
        }
        names.back() = "blk.119.attn_v.weight";
        write_gguf(names);   // same path, size, first 4096 bytes and tensor count
        {
            const strata::GgufFile replaced(path.string());
            check(replaced.find(names.back()) && !replaced.find(old),
                  "replacing a late directory entry invalidates the header cache");
        }
        std::filesystem::remove(path);
    }
    {
        using strata::MetaType;
        std::vector<uint8_t> b;
        put<int8_t>(b, -1);
        put<int16_t>(b, -2);
        put<int32_t>(b, -3);
        put<int64_t>(b, -4);
        put<uint64_t>(b, UINT64_MAX);
        strata::Cursor c(b.data(), b.size());
        check(read_value(c, MetaType::I8).num() == -1 && read_value(c, MetaType::I16).num() == -2 &&
              read_value(c, MetaType::I32).num() == -3 && read_value(c, MetaType::I64).num() == -4 &&
              read_value(c, MetaType::U64).num() > 0, "integer metadata keeps its sign at all widths");
    }
    {
        using strata::MetaType;
        for (const auto type : {MetaType::U8, MetaType::I16, MetaType::F32, MetaType::U64, MetaType::STRING}) {
            std::vector<uint8_t> b;
            put<uint32_t>(b, (uint32_t) type);
            put<uint64_t>(b, 1025);
            for (int i = 0; i < 1025; ++i) {
                if (type == MetaType::STRING) put_str(b, "token-longer-than-SSO-" + std::to_string(i));
                else if (type == MetaType::U8) put<uint8_t>(b, (uint8_t) i);
                else if (type == MetaType::I16) put<int16_t>(b, (int16_t) i);
                else if (type == MetaType::F32) put<float>(b, (float) i);
                else put<uint64_t>(b, (uint64_t) i);
            }
            const size_t end = b.size();
            put<uint32_t>(b, 0x12345678u);
            strata::Cursor c(b.data(), b.size());
            const auto sample = read_value(c, MetaType::ARRAY);
            check(sample.count == 1025 && sample.items.size() == 64 &&
                  (type == MetaType::STRING ? sample.items.back().s == "token-longer-than-SSO-63" : sample.items.back().num() == 63) &&
                  c.pos() == end && c.read<uint32_t>() == 0x12345678u,
                  "large metadata array keeps the sample and positions the next key");
            strata::Cursor cut(b.data(), end - 1);
            bool refused = false;
            try { read_value(cut, MetaType::ARRAY); } catch (const std::runtime_error&) { refused = true; }
            check(refused, "the discarded tail is still checked for truncation");
        }
    }
    {
        using strata::MetaType;
        // Nested array tail validates its sampled nodes/depth/bounds without
        // allocating them, and leaves the cursor at precisely the next key.
        std::vector<uint8_t> b;
        put<uint32_t>(b,(uint32_t)MetaType::ARRAY); put<uint64_t>(b,128);
        for(int i=0;i<128;++i) {
            put<uint32_t>(b,(uint32_t)MetaType::STRING); put<uint64_t>(b,128);
            for(int j=0;j<128;++j) put_str(b,"long-vocabulary-fragment-"+std::to_string(j));
        }
        const size_t end=b.size();
        put<uint32_t>(b,0xabcdef01u);
        const size_t charged=1+128*(1+64);
        size_t budget=charged;
        strata::Cursor c(b.data(),b.size());
        auto v=read_value(c,MetaType::ARRAY,0,&budget);
        check(v.items.size()==64 && v.items.back().items.size()==64 &&
              v.items.back().items.back().s=="long-vocabulary-fragment-63" &&
              budget==0 && c.pos()==end && c.read<uint32_t>()==0xabcdef01u,
              "discarded nested metadata preserves budget, sample and cursor");
        bool refused=false;
        try { strata::Cursor cut(b.data(),end-1); (void)read_value(cut,MetaType::ARRAY); }
        catch(const std::runtime_error&) {refused=true;}
        check(refused,"discarded nested metadata rejects truncation");
        refused=false;
        try { strata::Cursor full(b.data(),b.size()); size_t budget2=charged-1; (void)read_value(full,MetaType::ARRAY,0,&budget2); }
        catch(const std::runtime_error&) {refused=true;}
        check(refused,"discarded nested metadata rejects exhausted budget");
    }
    {
        // All accepted spelling and short/long boundary combinations give the
        // same companion names, and callback view does not outlive the buffer.
        for (const auto n : {0,6,7,14,244,245,256,512}) {
            std::string weight(static_cast<size_t>(n),'x');
            for (bool suffixed : {false,true}) {
                const std::string src=weight+(suffixed?".weight":"");
                const auto expect=(suffixed && !weight.empty()?weight:src)+".input_scale";
                check(strata::gguf_input_scale_name(src)==expect,"companion owning name");
                bool called=false;
                strata::gguf_find_input_scale(src,[&](std::string_view key)->const strata::TensorInfo* {
                    called=key==expect;
                    return nullptr;
                });
                check(called,"companion stack/heap lookup name");
            }
        }
    }
    {
        // Synthetic minimal MIX1 v1 container verifying zero-copy string_view lookup,
        // memchr-based fixed_str/str_at parsing, and safe close/reopen lifecycle.
        using namespace strata::artifact;
        std::vector<uint8_t> strtab;
        auto add_str = [&](const char* s) -> uint64_t {
            const uint64_t off = strtab.size();
            const size_t len = std::strlen(s);
            strtab.insert(strtab.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + len + 1);
            return off;
        };
        const uint64_t off_arch = add_str("qwen4exp");
        const uint64_t off_model = add_str("synthetic-mix1");
        const uint64_t off_quant = add_str("mix-s");
        const uint64_t off_recipe = add_str("r46");
        const uint64_t off_by = add_str("unit-test");
        const uint64_t off_t0 = add_str("blk.0.ffn_gate_up.weight.long_non_sso_name");
        const uint64_t off_t1 = add_str("blk.0.ffn_down.weight.long_non_sso_name");
        const uint64_t off_q = add_str("mad1");
        const uint64_t off_opt = add_str("");

        const uint64_t str_off = kMix1HeaderSize;
        const uint64_t enc_off = str_off + strtab.size();
        const uint64_t dir_off = enc_off + kMix1EncSize;
        const uint64_t pl_off = dir_off + 2 * kMix1EntrySize;
        const uint64_t data_off = pl_off + 2 * kMix1PlaneSize;
        const uint64_t total_size = data_off + 64;

        std::vector<uint8_t> b(static_cast<size_t>(total_size), 0);
        auto put_at = [&](uint64_t off, auto v) {
            std::memcpy(b.data() + off, &v, sizeof(v));
        };
        put_at(0, kMix1Magic);
        put_at(4, kMix1Version);
        put_at(8, total_size);
        put_at(16, off_arch);
        put_at(24, off_model);
        put_at(32, off_quant);
        put_at(40, off_recipe);
        put_at(48, off_by);
        // Sections: 0=str, 2=dir, 3=plane, 4=enc, 7=data
        put_at(56 + 0 * 16, str_off);  put_at(56 + 0 * 16 + 8, static_cast<uint64_t>(strtab.size()));
        put_at(56 + 2 * 16, dir_off);  put_at(56 + 2 * 16 + 8, uint64_t{2});
        put_at(56 + 3 * 16, pl_off);   put_at(56 + 3 * 16 + 8, uint64_t{2});
        put_at(56 + 4 * 16, enc_off);  put_at(56 + 4 * 16 + 8, uint64_t{1});
        put_at(56 + 7 * 16, data_off); put_at(56 + 7 * 16 + 8, uint64_t{64});
        std::memcpy(b.data() + str_off, strtab.data(), strtab.size());

        // Encoding 0: 1 plane "codes"
        std::memcpy(b.data() + enc_off, "mix.mad1", 8);
        std::memcpy(b.data() + enc_off + 24, "fwht128", 7);
        put_at(enc_off + 48, int32_t{1});
        std::memcpy(b.data() + enc_off + 56, "codes", 5);
        put_at(enc_off + 56 + 24, uint32_t{19});

        // Two directory entries + plane spans
        const uint64_t name_offs[2] = {off_t0, off_t1};
        for (uint64_t i = 0; i < 2; ++i) {
            const uint64_t eb = dir_off + i * kMix1EntrySize;
            put_at(eb + 0, name_offs[i]);
            put_at(eb + 8, off_q);
            put_at(eb + 16, off_opt);
            put_at(eb + 24, uint32_t{0});   // enc_index
            put_at(eb + 28, uint32_t{2});   // rank
            put_at(eb + 32, int64_t{4});    // shape[0]
            put_at(eb + 40, int64_t{8});    // shape[1]
            put_at(eb + 80, int32_t{0});    // layer
            put_at(eb + 84, int32_t{0});    // expert
            put_at(eb + 88, static_cast<int32_t>(i));
            put_at(eb + 92, uint32_t{1});   // n_pl
            put_at(eb + 96, i);             // pfirst
            put_at(eb + 104, data_off + i * 32);
            put_at(eb + 112, uint64_t{32});
            const uint64_t pb = pl_off + i * kMix1PlaneSize;
            put_at(pb + 0, data_off + i * 32);
            put_at(pb + 8, uint64_t{32});
        }

        const auto mpath = std::filesystem::temp_directory_path() / "strata_mix1_reader_test.mix";
        std::ofstream(mpath, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
        std::string err;
        bool ok = false;
        try {
            Mix1Reader r(mpath.string());
            const auto* e0 = r.find("blk.0.ffn_gate_up.weight.long_non_sso_name");
            const auto* e1 = r.find(std::string_view("blk.0.ffn_down.weight.long_non_sso_name"));
            const auto* miss = r.find("blk.99.missing");
            uint64_t pbytes = 0;
            const uint8_t* ptr = e0 ? r.plane_ptr(*e0, "codes", &pbytes) : nullptr;
            ok = r.arch_id() == "qwen4exp" && r.encodings().size() == 1 &&
                 r.encodings()[0].scheme == "mix.mad1" && e0 != nullptr && e1 != nullptr &&
                 miss == nullptr && ptr != nullptr && pbytes == 32;
            r.close();
        } catch (const std::exception& e) {
            err = e.what();
        }
        // Corrupt one independent physical field at a time; all remain
        // within the file so merely checking mmap bounds cannot suffice.
        const auto pristine=b;
        auto reject=[&](auto mutate,const char* what) {
            b=pristine;
            mutate();
            std::ofstream(mpath,std::ios::binary|std::ios::trunc)
                .write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()));
            bool rejected=false;
            try {Mix1Reader r(mpath.string());}
            catch(const std::runtime_error&) {rejected=true;}
            check(rejected,what);
        };
        reject([&]{put_at(56+7*16,pl_off);}, "MIX1 overlapping data/plane sections rejected");
        reject([&]{put_at(dir_off+104,enc_off);}, "MIX1 payload pointing into metadata rejected");
        reject([&]{put_at(pl_off,data_off+32);}, "MIX1 plane pointing into adjacent tensor rejected");
        reject([&]{put_at(dir_off+32,INT64_MAX);}, "MIX1 shape product overflow rejected");
        reject([&]{put_at(dir_off,off_opt);}, "MIX1 empty tensor name rejected");
        reject([&]{std::memset(b.data()+enc_off+56,0,24);}, "MIX1 empty plane role rejected");
        reject([&]{
            // Two role descriptors with the same name. Also point the
            // spans into the same entry so the encoding is the first fault.
            put_at(enc_off+48,int32_t{2});
            std::memcpy(b.data()+enc_off+56+64,b.data()+enc_off+56,64);
            put_at(dir_off+92,uint32_t{2});
            put_at(dir_off+kMix1EntrySize+92,uint32_t{2});
            put_at(dir_off+kMix1EntrySize+96,uint64_t{0});
        }, "MIX1 ambiguous duplicate plane role rejected");
        // Failed optional plane lookup must not leave the size of a previous success.
        b=pristine;
        std::ofstream(mpath,std::ios::binary|std::ios::trunc)
                .write(reinterpret_cast<const char*>(b.data()),static_cast<std::streamsize>(b.size()));
        {
            Mix1Reader r(mpath.string());
            uint64_t bytes=99;
            check(r.plane_ptr(r.entries()[0],"no such plane",&bytes)==nullptr && bytes==0,
                  "MIX1 missing plane clears output byte count");
        }
        std::filesystem::remove(mpath);
        check(err.empty() && ok, "Mix1Reader zero-copy string_view find() and memchr string parsing");
    }
    {
        // The sampled metadata parser must also validate discarded tails.
        using strata::Cursor; using strata::MetaType;
        uint8_t wire[]{0,1,2};
        auto rejects = [](auto op) {
            try {op();return false;} catch(const std::runtime_error&) {return true;}
        };
        check(rejects([&]{Cursor c(wire+2,1);(void)strata::read_value(c,MetaType::BOOL);}),
              "non-binary materialized GGUF bool rejected");
        check(rejects([&]{Cursor c(wire,sizeof(wire));strata::gguf_skip_array_tail(c,MetaType::BOOL,3,1,nullptr);}),
              "non-binary discarded GGUF bool rejected");
        check(rejects([&]{Cursor c(wire,sizeof(wire));strata::gguf_skip_array_tail(c,MetaType::U64,
            std::numeric_limits<size_t>::max()/8+1,1,nullptr);}),"unrepresentable metadata array bytes rejected");
        Cursor c(wire,2); strata::gguf_skip_array_tail(c,MetaType::BOOL,2,1,nullptr);
        check(c.pos()==2,"binary bool tail consumed completely");
        const uint64_t oversize = (64ULL<<20)+1;
        std::vector<uint8_t> tail;put<uint64_t>(tail,oversize);tail.resize(8+oversize);
        check(rejects([&]{Cursor large(tail.data(),tail.size());
            strata::gguf_skip_array_tail(large,MetaType::STRING,1,1,nullptr);}),
            "discarded GGUF string respects same length cap");
    }
    std::printf(g_fail ? "gguf_reader_test: %d FAILED\n" : "gguf_reader_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
