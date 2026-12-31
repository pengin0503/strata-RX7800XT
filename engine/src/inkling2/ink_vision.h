// engine/src/inkling2/ink_vision.h - Lossless Inkling-2-Mini-Vision.strata (23L ViT, patch=20, 2x2 merge, axial 2D RoPE, LayerScale)
// MIT License - Copyright (c) 2026 Strata contributors
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <climits>
#include <memory>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "ink_batch.h"
#include "ink_json.h"
#include "ink_vision_policy.h"
#include "ink_safetensors_loader.h"
#if __has_include("strata/common/serve_line_protocol.hpp")
#include "strata/common/serve_line_protocol.hpp"
#else
#include "../../include/strata/common/serve_line_protocol.hpp"
#endif
#include "strata/artifact/strata_reader.hpp"

#ifdef INKLING_DEFINE_STBI
#define STB_IMAGE_IMPLEMENTATION
#endif
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#include "../../third_party/stb/stb_image.h"

namespace ink2 {

struct VitCfg {
    int hidden = 1024;
    int inter = 4096;
    int layers = 23;
    int heads = 16;
    int head_dim = 64;
    int patch = 20;
    int merge = 2;
    int posemb_grid = 32;
    int proj_hidden = 4096;
    int out_hidden = 2304;
    float ln_eps = 1e-5f;
    float rope_theta = 10000.0f;
    int image_token = 200054;
    int min_side = 40;
    int max_side = 4096;
    int64_t max_pixels = 4096LL * 4096LL;
};

struct VitTensor {
    int fmt = F_BF16;
    std::vector<int64_t> shape;
    uint64_t off = 0;
    uint64_t bytes = 0;
    std::string shard_path;  // populated for HF safetensors vision sources
};

struct VisionShardInfo {
    VitCfg c;
    std::unordered_map<std::string, VitTensor> T;
    uint64_t sec1_off = 0;
    uint64_t sec1_len = 0;
    std::string path;
    bool is_safetensors = false;

    const VitTensor* find(const std::string& n) const {
        auto it = T.find(n);
        return it == T.end() ? nullptr : &it->second;
    }
};

// A GPU/CPU fallback must not hold the whole vision section as a second RAM
// copy. Stream one checked tensor at a time, from a .strata section or HF shard.
inline size_t vision_numel(const VitTensor& t) noexcept {
    const size_t width = t.fmt == F_F32 ? 4 : ((t.fmt == F_F16 || t.fmt == F_BF16) ? 2 : 0);
    if (!width || t.shape.empty()) return 0;
    size_t n = 1;
    for (int64_t d : t.shape) {
        if (d <= 0 || static_cast<uint64_t>(d) > SIZE_MAX / n) return 0;
        n *= static_cast<size_t>(d);
    }
    return n <= SIZE_MAX / sizeof(float) && t.bytes == n * width ? n : 0;
}
inline bool vision_tensor_read(const VisionShardInfo& info, strata::artifact::StrataFileReader& rd,
                               const VitTensor& t, void* dst, std::string& err) {
    if (!vision_numel(t)) { err = "invalid vision tensor shape/byte length"; return false; }
    if (info.is_safetensors) return detail::read_slice_from_file(t.shard_path, t.off, dst, static_cast<size_t>(t.bytes), err);
    const auto& sec = rd.header().sections[1];
    if (t.off > sec.byte_length || t.bytes > sec.byte_length - t.off || t.off > UINT64_MAX - sec.file_offset) {
        err = "vision tensor outside section 1";
        return false;
    }
    return rd.read_at(sec.file_offset + t.off, dst, static_cast<size_t>(t.bytes), err);
}
inline bool vision_tensor_f32(const VisionShardInfo& info, strata::artifact::StrataFileReader& rd,
                              const VitTensor& t, std::vector<float>& out, std::string& err) {
    const size_t n = vision_numel(t);
    if (!n) { err = "invalid vision tensor shape/byte length"; return false; }
    out.resize(n);
    if (t.fmt == F_F32) return vision_tensor_read(info, rd, t, out.data(), err);
    // Read packed half values into the already allocated FP32 destination.
    // Expand backwards, reading each representation through memcpy so no
    // aliased uint16_t objects or unread packed cells are overwritten.
    if (!vision_tensor_read(info, rd, t, out.data(), err)) return false;
    const auto* packed=reinterpret_cast<const uint8_t*>(out.data());
    for (size_t i=n; i-- > 0;) {
        uint16_t h;
        std::memcpy(&h,packed+i*sizeof(h),sizeof(h));
        out[i]=t.fmt==F_BF16 ? bf16_to_f32(h) : fp16_to_f32(h);
    }
    return true;
}

struct ImageRec {
    int orig_w = 0, orig_h = 0;
    int padded_w = 0, padded_h = 0;   // multiples of patch*merge (40)
    int grid_h = 0, grid_w = 0;       // in merged LM tokens (= padded_h/40, padded_w/40)
    // Normalized float pixels in [-1, 1], shape [grid_h * grid_w, 40, 40, 3]
    std::vector<float> pixel_values;
    std::string file;

    int num_lm_tokens() const noexcept { return grid_h * grid_w; }
};

inline std::string pct_decode(const std::string& s) {
    return strata::common::pct_decode(s);
}

// Probe Inkling-2-Mini-Vision.strata OR HF safetensors (model.visual.*) without loading weights into RAM/VRAM
inline bool vision_probe(const std::string& path, VisionShardInfo& vi, std::string& err) {
    vi = VisionShardInfo{};
    {
        namespace fs = std::filesystem;
        std::error_code ec;
        const bool is_st = fs::is_directory(path, ec) ||
            (path.size() >= 12 && path.substr(path.size() - 12) == ".safetensors") ||
            (path.size() >= 28 && path.substr(path.size() - 28) == "model.safetensors.index.json");
        if (is_st) {
            std::string base_dir = path;
            std::vector<std::string> shards;
            if (fs::is_directory(path, ec)) {
                fs::path idx_p = fs::path(path) / "model.safetensors.index.json";
                if (fs::is_regular_file(idx_p, ec)) {
                    std::string txt;
                    if (detail::read_file_text(idx_p.string(), txt)) {
                        try {
                            JVal j = json_parse(txt);
                            if (const JVal* wm = j.get("weight_map")) {
                                std::unordered_map<std::string, bool> seen;
                                for (const auto& kv : wm->o) {
                                    if (kv.first.rfind("model.visual.", 0) == 0 && kv.second.t == JVal::STR) {
                                        std::string sp = (fs::path(path) / kv.second.s).string();
                                        if (!seen[sp]) { seen[sp] = true; shards.push_back(sp); }
                                    }
                                }
                            }
                        } catch (...) {}
                    }
                }
                if (shards.empty()) {
                    for (const auto& ent : fs::directory_iterator(path, ec)) {
                        if (!ent.is_regular_file(ec)) continue;
                        auto fn = ent.path().filename().string();
                        if (fn.size() > 12 && fn.substr(fn.size() - 12) == ".safetensors" && fn != "mtp.safetensors") {
                            shards.push_back(ent.path().string());
                        }
                    }
                }
                std::sort(shards.begin(), shards.end());
            } else {
                fs::path fp(path);
                base_dir = fp.parent_path().empty() ? "." : fp.parent_path().string();
                if (fp.filename().string() == "model.safetensors.index.json") {
                    return vision_probe(base_dir, vi, err);
                }
                shards.push_back(path);
            }
            std::string cfg_txt;
            if (detail::read_file_text((fs::path(base_dir) / "config.json").string(), cfg_txt)) {
                try {
                    JVal j = json_parse(cfg_txt);
                    if (const JVal* vc = j.get("vision_config")) {
                        VitCfg& c = vi.c;
                        if (const JVal* v = vc->get("hidden_size")) c.hidden = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("num_hidden_layers")) c.layers = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("num_attention_heads")) c.heads = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("native_patch_size")) c.patch = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("patch_size")) c.patch = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("adapter_merge_size")) c.merge = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("spatial_merge_size")) c.merge = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("posemb_grid_size")) c.posemb_grid = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("projection_hidden_dim")) c.proj_hidden = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("text_hidden_size")) c.out_hidden = static_cast<int>(v->i());
                        if (const JVal* v = vc->get("layer_norm_eps")) c.ln_eps = static_cast<float>(v->f());
                        if (const JVal* v = vc->get("mlp_ratio")) c.inter = static_cast<int>(c.hidden * v->f());
                        if (c.heads > 0) c.head_dim = c.hidden / c.heads;
                    }
                } catch (...) {}
            }
            for (const auto& sp : shards) {
                const uintmax_t file_bytes = fs::file_size(sp, ec);
                if (ec) { err = "cannot stat vision weights: " + sp; return false; }
                strata::image::StFile st;
                std::string se = strata::image::st_read_header(sp, st);
                if (!se.empty()) {
                    err = "safetensors vision header: " + se;
                    return false;
                }
                for (const auto& kv : st.tensors) {
                    if (kv.first.rfind("model.visual.", 0) != 0) continue;
                    VitTensor vt;
                    vt.fmt = fmt_from_str(kv.second.dtype);
                    if (vt.fmt != F_F32 && vt.fmt != F_F16 && vt.fmt != F_BF16) {
                        err = "unsupported vision tensor dtype: " + kv.second.dtype;
                        return false;
                    }
                    if (st.data_start > file_bytes || kv.second.end > file_bytes - st.data_start || kv.second.end < kv.second.begin) {
                        err = "invalid vision tensor file range: " + kv.first;
                        return false;
                    }
                    vt.shape = kv.second.shape;
                    vt.off = st.data_start + kv.second.begin;
                    vt.bytes = kv.second.end - kv.second.begin;
                    vt.shard_path = sp;
                    if (vt.bytes > UINT64_MAX - vi.sec1_len || !vision_numel(vt) || !vi.T.emplace(kv.first, std::move(vt)).second) {
                        err = "invalid or duplicate safetensors vision tensor: " + kv.first;
                        return false;
                    }
                    vi.sec1_len += kv.second.end - kv.second.begin;  // size planning for a multi-shard GPU reader
                }
            }
            vi.path = path;
            vi.is_safetensors = true;
            const char* req[] = {
                "model.visual.backbone.embeddings.patch_embedding.weight",
                "model.visual.backbone.embeddings.position_embedding",
                "model.visual.backbone.embeddings.class_embedding",
                "model.visual.backbone.embeddings.cls_position_embedding",
                "model.visual.backbone.ln_pre.weight",
                "model.visual.proj_in.weight",
                "model.visual.proj_out.weight",
            };
            for (const char* k : req) {
                if (!vi.T.count(k)) {
                    err = std::string("safetensors vision missing tensor ") + k;
                    return false;
                }
            }
            return true;
        }
    }

    strata::artifact::StrataFileReader rd;
    if (!rd.open(path, err)) return false;
    // header profile VisionShard, or a manifest that says arch = inkling2_vision (the 16 KiB-aligned shard)
    if (!rd.is_vision_shard()) {
        err = "not a Vision shard (profile " + std::to_string(static_cast<int>(rd.header().profile)) + ")";
        return false;
    }
    try {
        JVal m = json_parse(rd.manifest_json());
        if (const JVal* vc = m.get("vision_config")) {
            VitCfg& c = vi.c;
            if (const JVal* v = vc->get("hidden_size")) c.hidden = static_cast<int>(v->i());
            if (const JVal* v = vc->get("num_hidden_layers")) c.layers = static_cast<int>(v->i());
            if (const JVal* v = vc->get("num_attention_heads")) c.heads = static_cast<int>(v->i());
            if (const JVal* v = vc->get("native_patch_size")) c.patch = static_cast<int>(v->i());
            if (const JVal* v = vc->get("patch_size")) c.patch = static_cast<int>(v->i());
            if (const JVal* v = vc->get("adapter_merge_size")) c.merge = static_cast<int>(v->i());
            if (const JVal* v = vc->get("spatial_merge_size")) c.merge = static_cast<int>(v->i());
            if (const JVal* v = vc->get("posemb_grid_size")) c.posemb_grid = static_cast<int>(v->i());
            if (const JVal* v = vc->get("projection_hidden_dim")) c.proj_hidden = static_cast<int>(v->i());
            if (const JVal* v = vc->get("text_hidden_size")) c.out_hidden = static_cast<int>(v->i());
            if (const JVal* v = vc->get("layer_norm_eps")) c.ln_eps = static_cast<float>(v->f());
            if (const JVal* v = vc->get("mlp_ratio")) c.inter = static_cast<int>(c.hidden * v->f());
            if (c.heads > 0) c.head_dim = c.hidden / c.heads;
        }
        for (const JVal& t : m.at("tensors").a) {
            VitTensor vt;
            vt.fmt = fmt_from_str(t.at("dtype").str());
            if (vt.fmt < 0) {
                err = "unsupported vision tensor dtype " + t.at("dtype").str();
                return false;
            }
            for (const JVal& s : t.at("shape").a) vt.shape.push_back(s.i());
            vt.off = static_cast<uint64_t>(t.at("offset").i());
            vt.bytes = static_cast<uint64_t>(t.at("bytes").i());
            const auto& sec = rd.header().sections[1];
            if (!vision_numel(vt) || vt.off > sec.byte_length || vt.bytes > sec.byte_length - vt.off ||
                !vi.T.emplace(t.at("name").str(), std::move(vt)).second) {
                err = "invalid or duplicate vision tensor: " + t.at("name").str();
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("vision manifest: ") + e.what();
        return false;
    }
    vi.sec1_off = rd.header().sections[1].file_offset;
    vi.sec1_len = rd.header().sections[1].byte_length;
    vi.path = path;
    const char* req[] = {
        "model.visual.backbone.embeddings.patch_embedding.weight",
        "model.visual.backbone.embeddings.position_embedding",
        "model.visual.backbone.embeddings.class_embedding",
        "model.visual.backbone.embeddings.cls_position_embedding",
        "model.visual.backbone.ln_pre.weight",
        "model.visual.proj_in.weight",
        "model.visual.proj_out.weight",
    };
    for (const char* k : req) {
        if (!vi.T.count(k)) {
            err = std::string("vision shard missing tensor ") + k;
            return false;
        }
    }
    return true;
}

// Decode PNG/JPEG/BMP/GIF, composite RGBA onto Inkling2 8x8 checkerboard (204/153), clamp to [40..max_side],
// pad to multiple of 40 with fill=-1.0 (0..255 scale), normalize (x/255 - 0.5)/0.5, and tile into [grid_h*grid_w, 40, 40, 3].
inline bool prepare_picture(const std::string& path, const VitCfg& cfg, ImageRec& rec, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open image " + path;
        return false;
    }
    int w=0,h=0,comp=0;
    std::unique_ptr<uint8_t,decltype(&stbi_image_free)> rgba(stbi_load_from_file(f,&w,&h,&comp,4),stbi_image_free);
    const bool read_error=std::ferror(f)!=0;
    std::fclose(f);
    if (!rgba || read_error) {
        const char* why=stbi_failure_reason();
        err="cannot decode image "+path+": "+(read_error ? "read error" : (why?why:"unknown image error"));
        return false;
    }
    if (w<1 || h<1 || size_t(w)>SIZE_MAX/size_t(h)/3u ||
        cfg.patch<=0 || cfg.merge<=0 || cfg.patch>INT_MAX/cfg.merge ||
        cfg.max_side<=0 || cfg.max_pixels<=0) {
        err="invalid image dimensions or pixel geometry"; return false;
    }

    // 1. RGBA -> RGB using Inkling2ImageProcessor's exact 8x8 checkerboard (204 / 153)
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i4 = (static_cast<size_t>(y) * w + x) * 4;
            const size_t i3 = (static_cast<size_t>(y) * w + x) * 3;
            const int a = rgba.get()[i4 + 3];
            if (a == 255) {
                rgb[i3 + 0] = rgba.get()[i4 + 0];
                rgb[i3 + 1] = rgba.get()[i4 + 1];
                rgb[i3 + 2] = rgba.get()[i4 + 2];
            } else {
                const int bg = (((y / 8) + (x / 8)) % 2 == 0) ? 204 : 153;
                for (int c = 0; c < 3; ++c) {
                    rgb[i3 + c] = static_cast<uint8_t>((rgba.get()[i4 + c] * a + bg * (255 - a) + 127) / 255);
                }
            }
        }
    }
    rgba.reset();

    // 2. Downscale proportionally only if exceeding max_side (4096) or max_pixels
    int sw = w, sh = h;
    if (sw > cfg.max_side || sh > cfg.max_side || static_cast<int64_t>(sw) * sh > cfg.max_pixels) {
        double s = 1.0;
        if (sw > cfg.max_side) s = std::min(s, static_cast<double>(cfg.max_side) / sw);
        if (sh > cfg.max_side) s = std::min(s, static_cast<double>(cfg.max_side) / sh);
        if (static_cast<int64_t>(sw) * sh > cfg.max_pixels) {
            s = std::min(s, std::sqrt(static_cast<double>(cfg.max_pixels) / (static_cast<double>(sw) * sh)));
        }
        int nw = std::max(1, static_cast<int>(std::floor(sw * s)));
        int nh = std::max(1, static_cast<int>(std::floor(sh * s)));
        std::vector<uint8_t> resized(static_cast<size_t>(nw) * nh * 3);
        struct XCoord {int x0,x1; float wx;};
        std::vector<XCoord> xcoord(static_cast<size_t>(nw));
        for (int x=0;x<nw;++x) {
            const float fx=(x+0.5f)*(static_cast<float>(sw)/nw)-0.5f;
            const int x0=std::max(0,std::min(sw-1,static_cast<int>(std::floor(fx))));
            xcoord[x]={x0,std::min(sw-1,x0+1),std::max(0.0f,std::min(1.0f,fx-x0))};
        }
        for (int y = 0; y < nh; ++y) {
            float fy = (y + 0.5f) * (static_cast<float>(sh) / nh) - 0.5f;
            int y0 = std::max(0, std::min(sh - 1, static_cast<int>(std::floor(fy))));
            int y1 = std::min(sh - 1, y0 + 1);
            float wy = std::max(0.0f, std::min(1.0f, fy - y0));
            for (int x = 0; x < nw; ++x) {
                const auto [x0,x1,wx]=xcoord[x];
                for (int c = 0; c < 3; ++c) {
                    float v00 = rgb[(static_cast<size_t>(y0) * sw + x0) * 3 + c];
                    float v01 = rgb[(static_cast<size_t>(y0) * sw + x1) * 3 + c];
                    float v10 = rgb[(static_cast<size_t>(y1) * sw + x0) * 3 + c];
                    float v11 = rgb[(static_cast<size_t>(y1) * sw + x1) * 3 + c];
                    float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                    resized[(static_cast<size_t>(y) * nw + x) * 3 + c] =
                        static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, std::round(v))));
                }
            }
        }
        rgb.swap(resized);
        sw = nw;
        sh = nh;
    }

    // 3. Pad to multiple of cell = patch * merge (40) with fill_value = -1.0 on 0..255 scale, then (x/255 - 0.5)/0.5
    const int cell = cfg.patch * cfg.merge;  // 40
    const int rows=(sh-1)/cell+1, cols=(sw-1)/cell+1;
    if (rows>INT_MAX/cell || cols>INT_MAX/cell || rows>INT_MAX/cols) {
        err="padded image grid exceeds addressable geometry"; return false;
    }
    const int ph=rows*cell, pw=cols*cell;
    if (size_t(pw)>rec.pixel_values.max_size()/size_t(ph)/3u) {
        err="padded image pixels exceed addressable memory"; return false;
    }
    const float pad_norm = (-1.0f / 255.0f - 0.5f) / 0.5f;

    rec.orig_w = sw;
    rec.orig_h = sh;
    rec.padded_w = pw;
    rec.padded_h = ph;
    rec.grid_h = rows;
    rec.grid_w = cols;
    rec.file = path;
    rec.pixel_values.assign(static_cast<size_t>(rows) * cols * cell * cell * 3, pad_norm);

    static const auto normalize=[] {
        std::array<float,256> lut{};
        for (size_t i=0;i<lut.size();++i) lut[i]=(static_cast<float>(i)/255.0f-0.5f)/0.5f;
        return lut;
    }();
    // Contiguous cell rows replace per-pixel division/modulo and keep the
    // exact same destination coordinates and normalization formula.
    for (int gr=0;gr<rows;++gr) for (int gc=0;gc<cols;++gc) {
        const int y0=gr*cell,x0=gc*cell;
        const int valid_w=std::min(cell,sw-x0),valid_h=std::min(cell,sh-y0);
        const size_t token=static_cast<size_t>(gr)*cols+gc;
        for (int ly=0;ly<valid_h;++ly) {
            float* dst=rec.pixel_values.data()+((token*cell+ly)*cell)*3;
            const uint8_t* src=rgb.data()+(static_cast<size_t>(y0+ly)*sw+x0)*3;
            for(size_t j=0;j<static_cast<size_t>(valid_w)*3;++j) dst[j]=normalize[src[j]];
        }
    }
    return true;
}

// Expand each single image placeholder (200054) into grid_h * grid_w consecutive image placeholders
inline bool expand_image_pads(
    const std::vector<int32_t>& ids,
    int image_token,
    const std::vector<ImageRec>& recs,
    std::vector<int32_t>& out_ids,
    std::vector<int32_t>& out_img_idx,
    std::string& err, size_t limit = static_cast<size_t>(INT_MAX)) {
    size_t pads = 0;
    for (int32_t t : ids) pads += (t == image_token);
    if (pads != recs.size()) {
        err = std::to_string(recs.size()) + " image file(s) for " + std::to_string(pads) + " image placeholder(s)";
        return false;
    }
    out_ids.clear();
    out_img_idx.clear();
    limit = std::min(limit, static_cast<size_t>(INT_MAX));
    size_t total = ids.size() - pads;
    if (total > limit) { err = "expanded image prompt exceeds context"; return false; }
    for (const auto& r : recs) {
        if (r.grid_h <= 0 || r.grid_w <= 0 || size_t(r.grid_h) > (limit - total) / size_t(r.grid_w)) {
            err = "expanded image prompt exceeds context";
            return false;
        }
        total += size_t(r.grid_h) * size_t(r.grid_w);
    }
    out_ids.reserve(total);
    out_img_idx.reserve(total);
    size_t k = 0;
    int32_t row_cursor = 0;
    for (int32_t t : ids) {
        if (t != image_token) {
            out_ids.push_back(t);
            out_img_idx.push_back(-1);
        } else {
            const int n = recs[k].num_lm_tokens();
            for (int i = 0; i < n; ++i) {
                out_ids.push_back(image_token);
                out_img_idx.push_back(row_cursor++);
            }
            ++k;
        }
    }
    return true;
}

// ---- Exact CPU 23-Layer Inkling2VisionModel (reference & universal fallback; GPU backends may override encode_image) ----
class CpuVisionEncoder {
public:
    bool loaded = false;
    VisionShardInfo info;

    bool load(const std::string& path, std::string& err) {
        if (loaded && info.path == path) return true;
        loaded = false;
        weights_.clear();
        if (!vision_probe(path, info, err)) return false;
        strata::artifact::StrataFileReader rd;
        if (!info.is_safetensors && !rd.open(path, err)) return false;
        for (const auto& kv : info.T) {
            if (!vision_tensor_f32(info, rd, kv.second, weights_[kv.first], err)) {
                weights_.clear();
                return false;
            }
        }
        loaded = true;
        return true;
    }

    // Encode one prepared ImageRec -> [grid_h * grid_w, 2304] FP32 embeddings (bypasses LLM embed_norm!)
    bool encode(const ImageRec& img, std::vector<float>& out, std::string& err) const {
        if (!loaded) {
            err = "vision encoder not loaded";
            return false;
        }
        const VitCfg& c = info.c;
        const int merge = c.merge;       // 2
        const int patch = c.patch;       // 20
        if (!vision_grid_fits(img.grid_h, img.grid_w, patch, merge, img.pixel_values.size(), c.hidden)) {
            err = "invalid vision pixel grid";
            return false;
        }
        const int cell = patch * merge;  // 40
        const int n_tok = img.num_lm_tokens();
        const int ph = img.grid_h * merge;
        const int pw = img.grid_w * merge;
        const int n_patches = ph * pw;
        const int S = n_patches + 1;     // CLS at index 0, patches at 1..n_patches
        const int D = c.hidden;          // 1024
        const int H = c.heads;           // 16
        const int hd = c.head_dim;       // 64
        if (img.grid_h <= 0 || img.grid_w <= 0 || merge <= 0 || patch <= 0 || D <= 0 || H <= 0 || hd <= 0 || c.posemb_grid <= 0) {
            err = "vision encoder: invalid image or model geometry";
            return false;
        }

        // The tensor directory is format-independent, so accept any valid
        // geometry the actual CPU operations can execute. Check precisely
        // the arrays read below, rather than dereferencing missing/short data.
        if (hd%4 || int64_t(H)*hd!=D || c.layers<0 || c.inter<=0 || c.proj_hidden<=0 ||
            c.out_hidden<=0 || uint64_t(merge)*merge>uint64_t(INT_MAX)/D) {
            err="vision encoder: incompatible attention/MLP geometry"; return false;
        }
        auto fits=[&](const std::string& name, std::initializer_list<size_t> dims) {
            size_t n=1;
            for(size_t dim:dims) {
                if (!dim || dim>SIZE_MAX/n) { err="vision tensor size overflow: "+name; return false; }
                n*=dim;
            }
            auto it=weights_.find(name);
            if(it==weights_.end() || it->second.size()!=n) {
                err="missing or mismatched vision tensor: "+name; return false;
            }
            return true;
        };
        const size_t dim=static_cast<size_t>(D), f=static_cast<size_t>(c.inter);
        const size_t proj_hidden=static_cast<size_t>(c.proj_hidden);
        const std::string emb="model.visual.backbone.embeddings.";
        if(!fits(emb+"class_embedding",{dim}) ||
           !fits(emb+"cls_position_embedding",{dim}) ||
           !fits(emb+"patch_embedding.weight",{dim,size_t(patch),size_t(patch),3}) ||
           !fits(emb+"position_embedding",{size_t(c.posemb_grid),size_t(c.posemb_grid),dim}) ||
           !fits("model.visual.backbone.ln_pre.weight",{dim}) ||
           !fits("model.visual.backbone.ln_pre.bias",{dim}) ||
           !fits("model.visual.proj_in.weight",{proj_hidden,size_t(merge),size_t(merge),dim}) ||
           !fits("model.visual.proj_out.weight",{size_t(c.out_hidden),proj_hidden})) return false;
        for(int il=0;il<c.layers;++il) {
            const std::string layer="model.visual.backbone.layers."+std::to_string(il);
            for(const char* n:{".ln_1.weight",".ln_1.bias",".ln_2.weight",".ln_2.bias",".ls_1.gamma",".ls_2.gamma"})
                if(!fits(layer+n,{dim})) return false;
            for(const char* n:{".self_attn.q_proj",".self_attn.k_proj",".self_attn.v_proj",".self_attn.out_proj"})
                if(!fits(layer+n+".weight",{dim,dim}) || !fits(layer+n+".bias",{dim})) return false;
            if(!fits(layer+".mlp.c_fc.weight",{f,dim}) || !fits(layer+".mlp.c_fc.bias",{f}) ||
               !fits(layer+".mlp.c_proj.weight",{dim,f}) || !fits(layer+".mlp.c_proj.bias",{dim})) return false;
        }

        auto W = [&](const std::string& name) -> const float* {
            auto it = weights_.find(name);
            return it == weights_.end() ? nullptr : it->second.data();
        };

        // 1. Patchify [n_tok, merge, patch, merge, patch, 3] -> transpose(2,3) -> [n_patches, 1200]
        // Patch order inside each merged cell (gr, gc): (mr=0,mc=0), (mr=0,mc=1), (mr=1,mc=0), (mr=1,mc=1)
        const int patch_in = 3 * patch * patch;  // 1200
        std::vector<float> patch_buf(static_cast<size_t>(n_patches) * patch_in);
        std::vector<int> pos_h(S, 0), pos_w(S, 0);
        int pi = 0;
        for (int gr = 0; gr < img.grid_h; ++gr) {
            for (int gc = 0; gc < img.grid_w; ++gc) {
                const size_t tok = static_cast<size_t>(gr) * img.grid_w + gc;
                const float* cell_px = img.pixel_values.data() + tok * cell * cell * 3;
                for (int mr = 0; mr < merge; ++mr) {
                    for (int mc = 0; mc < merge; ++mc) {
                        float* dst = patch_buf.data() + static_cast<size_t>(pi) * patch_in;
                        for (int py=0;py<patch;++py) {
                            const int ly=mr*patch+py, lx=mc*patch;
                            const float* src=cell_px+(static_cast<size_t>(ly)*cell+lx)*3;
                            std::memcpy(dst+static_cast<size_t>(py)*patch*3,src,static_cast<size_t>(patch)*3*sizeof(float));
                        }
                        pos_h[pi + 1] = gr * merge + mr + 1;  // 1-indexed for patches, 0 for CLS
                        pos_w[pi + 1] = gc * merge + mc + 1;
                        ++pi;
                    }
                }
            }
        }

        // 2. Patch linear embedding + bilinearly interpolated 32x32 position_embedding + CLS token
        std::vector<float> cur(static_cast<size_t>(S) * D, 0.0f);
        const float* w_cls = W("model.visual.backbone.embeddings.class_embedding");
        const float* w_cls_pos = W("model.visual.backbone.embeddings.cls_position_embedding");
        const float* w_patch = W("model.visual.backbone.embeddings.patch_embedding.weight");
        const float* w_pos = W("model.visual.backbone.embeddings.position_embedding");
        if (!w_cls || !w_cls_pos || !w_patch || !w_pos) {
            err = "vision encoder: missing required embedding weights";
            return false;
        }
        for (int d = 0; d < D; ++d) cur[d] = w_cls[d] + w_cls_pos[d];

        const int G = c.posemb_grid;  // 32
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int p = 0; p < n_patches; ++p) {
            float* dst = cur.data() + static_cast<size_t>(p + 1) * D;
            const float* xp = patch_buf.data() + static_cast<size_t>(p) * patch_in;
            for (int d = 0; d < D; ++d) {
                const float* wr = w_patch + static_cast<size_t>(d) * patch_in;
                float s = 0.0f;
                for (int k = 0; k < patch_in; ++k) s += wr[k] * xp[k];
                dst[d] = s;
            }
            // Bilinear interpolation (align_corners=False) from [G, G] to [ph, pw]
            const float y = (static_cast<float>(pos_h[p + 1] - 1) + 0.5f) * (static_cast<float>(G) / ph) - 0.5f;
            const float x = (static_cast<float>(pos_w[p + 1] - 1) + 0.5f) * (static_cast<float>(G) / pw) - 0.5f;
            const int y0 = std::max(0, std::min(G - 1, static_cast<int>(std::floor(y))));
            const int y1 = std::min(G - 1, y0 + 1);
            const int x0 = std::max(0, std::min(G - 1, static_cast<int>(std::floor(x))));
            const int x1 = std::min(G - 1, x0 + 1);
            const float wy = std::max(0.0f, std::min(1.0f, y - y0));
            const float wx = std::max(0.0f, std::min(1.0f, x - x0));
            const float w00 = (1.0f - wy) * (1.0f - wx);
            const float w01 = (1.0f - wy) * wx;
            const float w10 = wy * (1.0f - wx);
            const float w11 = wy * wx;
            const float* p00 = w_pos + (static_cast<size_t>(y0) * G + x0) * D;
            const float* p01 = w_pos + (static_cast<size_t>(y0) * G + x1) * D;
            const float* p10 = w_pos + (static_cast<size_t>(y1) * G + x0) * D;
            const float* p11 = w_pos + (static_cast<size_t>(y1) * G + x1) * D;
            for (int d = 0; d < D; ++d) {
                dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }

        // 3. Pre-LayerNorm
        layer_norm_rows(cur.data(), W("model.visual.backbone.ln_pre.weight"), W("model.visual.backbone.ln_pre.bias"), S, D, c.ln_eps);

        // 4. Axial 2D RoPE cos/sin table [S, hd]: [w_freqs, h_freqs] interleaved pairwise
        const int sp_dim = hd / 2;  // 32
        const int n_freq = sp_dim / 2;  // 16
        std::vector<float> inv_freq(n_freq);
        for (int i = 0; i < n_freq; ++i) {
            inv_freq[i] = 1.0f / std::pow(c.rope_theta, static_cast<float>(2 * i) / sp_dim);
        }
        const int rope_positions=std::max(ph,pw)+1;
        std::vector<float> rope_cos(static_cast<size_t>(rope_positions)*sp_dim),rope_sin(rope_cos.size());
        for(int p=0;p<rope_positions;++p) {
            float* rc=rope_cos.data()+static_cast<size_t>(p)*sp_dim;
            float* rs=rope_sin.data()+static_cast<size_t>(p)*sp_dim;
            for(int i=0;i<n_freq;++i) {
                const float a=static_cast<float>(p)*inv_freq[i];
                rc[2*i]=rc[2*i+1]=std::cos(a);
                rs[2*i]=rs[2*i+1]=std::sin(a);
            }
        }

        // 5. 23 ViT Layers (Pre-LN + Self-Attn w/ Axial 2D RoPE + LayerScale ls_1 + Pre-LN + GELU MLP + ls_2)
        std::vector<float> norm(static_cast<size_t>(S) * D);
        std::vector<float> q(static_cast<size_t>(S) * D), k(static_cast<size_t>(S) * D), v(static_cast<size_t>(S) * D);
        std::vector<float> attn_out(static_cast<size_t>(S) * D), proj(static_cast<size_t>(S) * D);
        std::vector<float> mlp_h(static_cast<size_t>(S) * c.inter);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

        for (int il = 0; il < c.layers; ++il) {
            const std::string p = "model.visual.backbone.layers." + std::to_string(il);
            layer_norm_rows_from(cur.data(),norm.data(),W(p+".ln_1.weight"),W(p+".ln_1.bias"),S,D,c.ln_eps);

            linear_bias(norm.data(), W(p + ".self_attn.q_proj.weight"), W(p + ".self_attn.q_proj.bias"), q.data(), S, D, D);
            linear_bias(norm.data(), W(p + ".self_attn.k_proj.weight"), W(p + ".self_attn.k_proj.bias"), k.data(), S, D, D);
            linear_bias(norm.data(), W(p + ".self_attn.v_proj.weight"), W(p + ".self_attn.v_proj.bias"), v.data(), S, D, D);

            // Apply pairwise axial 2D RoPE to Q and K
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (int t = 0; t < S; ++t) {
                const float* rc[2]={rope_cos.data()+static_cast<size_t>(pos_w[t])*sp_dim,
                                    rope_cos.data()+static_cast<size_t>(pos_h[t])*sp_dim};
                const float* rs[2]={rope_sin.data()+static_cast<size_t>(pos_w[t])*sp_dim,
                                    rope_sin.data()+static_cast<size_t>(pos_h[t])*sp_dim};
                for (int h = 0; h < H; ++h) {
                    float* qh = q.data() + (static_cast<size_t>(t) * H + h) * hd;
                    float* kh = k.data() + (static_cast<size_t>(t) * H + h) * hd;
                    for(int axis=0;axis<2;++axis) {
                        float* qa=qh+axis*sp_dim;
                        float* ka=kh+axis*sp_dim;
                        for(int j=0;j<sp_dim;j+=2) {
                            float q0=qa[j],q1=qa[j+1],k0=ka[j],k1=ka[j+1];
                            qa[j]=q0*rc[axis][j]-q1*rs[axis][j];
                            qa[j+1]=q1*rc[axis][j+1]+q0*rs[axis][j+1];
                            ka[j]=k0*rc[axis][j]-k1*rs[axis][j];
                            ka[j+1]=k1*rc[axis][j+1]+k0*rs[axis][j+1];
                        }
                    }
                }
            }

            // Full non-causal self-attention across all S tokens
#ifdef _OPENMP
            #pragma omp parallel
#endif
            {
                std::vector<float> sc(S);
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
            for (int qi = 0; qi < S; ++qi) {
                for (int h = 0; h < H; ++h) {
                    const float* qv = q.data() + (static_cast<size_t>(qi) * H + h) * hd;
                    float mx = -1e30f;
                    for (int ki = 0; ki < S; ++ki) {
                        const float* kv = k.data() + (static_cast<size_t>(ki) * H + h) * hd;
                        float dot = 0.0f;
                        for (int j = 0; j < hd; ++j) dot += qv[j] * kv[j];
                        sc[ki] = dot * attn_scale;
                        if (sc[ki] > mx) mx = sc[ki];
                    }
                    float sum = 0.0f;
                    for (int ki = 0; ki < S; ++ki) { sc[ki] = std::exp(sc[ki] - mx); sum += sc[ki]; }
                    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                    float* ov = attn_out.data() + (static_cast<size_t>(qi) * H + h) * hd;
                    std::memset(ov, 0, hd * sizeof(float));
                    for (int ki = 0; ki < S; ++ki) {
                        const float prob = sc[ki] * inv;
                        const float* vv = v.data() + (static_cast<size_t>(ki) * H + h) * hd;
                        for (int j = 0; j < hd; ++j) ov[j] += prob * vv[j];
                    }
                }
            }

            } // one score scratch per thread
            linear_bias(attn_out.data(), W(p + ".self_attn.out_proj.weight"), W(p + ".self_attn.out_proj.bias"), proj.data(), S, D, D);
            const float* ls1 = W(p + ".ls_1.gamma");
            for (int t = 0; t < S; ++t) {
                float* ct = cur.data() + static_cast<size_t>(t) * D;
                const float* pt = proj.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) ct[d] += ls1[d] * pt[d];
            }

            // MLP sublayer
            layer_norm_rows_from(cur.data(),norm.data(),W(p+".ln_2.weight"),W(p+".ln_2.bias"),S,D,c.ln_eps);
            linear_bias(norm.data(), W(p + ".mlp.c_fc.weight"), W(p + ".mlp.c_fc.bias"), mlp_h.data(), S, c.inter, D);
            for (float& x : mlp_h) x = gelu_exact(x);
            linear_bias(mlp_h.data(), W(p + ".mlp.c_proj.weight"), W(p + ".mlp.c_proj.bias"), proj.data(), S, D, c.inter);
            const float* ls2 = W(p + ".ls_2.gamma");
            for (int t = 0; t < S; ++t) {
                float* ct = cur.data() + static_cast<size_t>(t) * D;
                const float* pt = proj.data() + static_cast<size_t>(t) * D;
                for (int d = 0; d < D; ++d) ct[d] += ls2[d] * pt[d];
            }
        }

        // 6. Drop CLS (index 0), merge 2x2 patches [n_tok, 4096] -> proj_in [4096,4096] -> GELU -> proj_out [2304,4096]
        const int merged_dim = merge * merge * D;  // 4096
        const float* patch_states = cur.data() + D;  // already in [n_tok, merge*merge, D] raster order!
        std::vector<float> mid(static_cast<size_t>(n_tok) * c.proj_hidden);
        linear_bias(patch_states, W("model.visual.proj_in.weight"), nullptr, mid.data(), n_tok, c.proj_hidden, merged_dim);
        for (float& x : mid) x = gelu_exact(x);
        out.resize(static_cast<size_t>(n_tok) * c.out_hidden);
        linear_bias(mid.data(), W("model.visual.proj_out.weight"), nullptr, out.data(), n_tok, c.out_hidden, c.proj_hidden);
        return true;
    }

private:
    std::unordered_map<std::string, std::vector<float>> weights_;

    static inline float gelu_exact(float x) noexcept {
        return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475f));
    }

    static void layer_norm_rows(float* x,const float* w,const float* b,int rows,int D,float eps) {
        layer_norm_rows_from(x,x,w,b,rows,D,eps);
    }
    static void layer_norm_rows_from(const float* x,float* y,const float* w,const float* b,int rows,int D,float eps) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + static_cast<size_t>(r) * D;
            float* yr=y+static_cast<size_t>(r)*D;
            float mean = 0.0f;
            for (int d = 0; d < D; ++d) mean += xr[d];
            mean /= static_cast<float>(D);
            float var = 0.0f;
            for (int d = 0; d < D; ++d) { float t = xr[d] - mean; var += t * t; }
            const float inv = 1.0f / std::sqrt(var / static_cast<float>(D) + eps);
            for (int d = 0; d < D; ++d) yr[d] = (xr[d] - mean) * inv * w[d] + b[d];
        }
    }

    static void linear_bias(const float* x, const float* w, const float* b, float* y, int M, int N, int K) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int m = 0; m < M; ++m) {
            const float* xm = x + static_cast<size_t>(m) * K;
            float* ym = y + static_cast<size_t>(m) * N;
            for (int n = 0; n < N; ++n) {
                const float* wn = w + static_cast<size_t>(n) * K;
                float s = b ? b[n] : 0.0f;
                for (int k = 0; k < K; ++k) s += xm[k] * wn[k];
                ym[n] = s;
            }
        }
    }
};

}  // namespace ink2
