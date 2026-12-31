// Hardware-independent v0.2.47 regressions: exercise real request parsers, transfer
// plans and image preprocessing. No device, fake embeddings or weights needed.
#include "kfd_chat_park.hpp"
#include "../glimmer/glimmer_generation_integrity.hpp"
#include "../glimmer/glimmer_host_pool.hpp"
#include "../glimmer/glimmer_openai_request.hpp"
#include "../glimmer/glimmer_vision_pipeline.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>
#include <unistd.h>

namespace g = strata::glimmer;
namespace vp = g::vision_pipeline;
using namespace strata::kfd;

void displaced() {
  // Two 4K conversations with no prior parking of B: A->B->A->B.
  // Compare old and new policies and ensure an undersized cache never
  // overwrites the very conversation we are about to restore.
  for (bool preserve : {false, true}) for (uint64_t cap : {4096U,8192U}) {
    LiveSwaReuse::Cache cache;
    LiveSwaReuse rings{2560,2048,2304};
    ParkedChat p; p.set_slots(2,cap,[](size_t n){return n;});
    p.preserve_displaced_on_restore(preserve);
    std::vector<int32_t> a(4096,1), b(4096,2), side{3};
    std::vector<int32_t> gtt(cap, -1);
    auto seed = [&](const auto& ids) {
      cache.record_turn_completion(ids,{},0,0);
      rings.record(cache,0,ids.size(),ids.size());
    };
    auto prepare = [&](const auto& ids) {
      auto d=rings.plan(cache,ids);
      bool ok = p.prepare(cache,rings,ids,d,[&](bool restore,size_t n,uint64_t off,uint64_t extent) {
        assert(n==extent && off < cap && n <= cap-off);
        if (restore) assert(gtt[off] == ids[0]);
        else std::copy(cache.cached_tokens.begin(),cache.cached_tokens.end(),gtt.begin()+off);
        return ParkTransfer::done;
      });
      assert(ok); return d.reuse_len;
    };
    seed(a); assert(prepare(side)==0);
    seed(b); assert(prepare(a)==4095);
    assert(prepare(b)==(preserve && cap==8192 ? 4095U : 0U));
  }
}

void snapshot_layout() {
  struct Layer {uint64_t k_cache,v_cache;}; std::array<Layer,52> layers{};
  for (size_t l=0;l<layers.size();++l) layers[l]={0x1000000+65536*l,0x2000000+65536*l};
  for(size_t tokens : {1U,7U,8U,9U}) {
    const auto a=ChatParkPlan::build(layers,4096,65536,0x800000,1024,tokens);
    const auto b=ChatParkPlan::build(layers,4096,65536,0x800000,1024,tokens,true);
    assert(a.bytes-b.bytes == 78*(4096-std::min<size_t>(4096,tokens*512)));
    assert(a.count==b.count && a.count==105);
    assert(b.packets(0x900000,b.bytes,false,0x12000,19));
    assert(b.packets(0x900000,b.bytes,true,0x12000,20));
    assert(!b.packets(UINT64_MAX-5,b.bytes,false,0x12000,19));
    for(uint32_t i=0;i<a.count;++i) assert(b.spans[i].va==a.spans[i].va);
  }
  layers[0].k_cache=UINT64_MAX-1;
  assert(!ChatParkPlan::build(layers,4096,65536,0,0,1,true).bytes);
}

void bound_host() {
  namespace fs=std::filesystem;
  char name[]="/tmp/strata-glimmer-XXXXXX";
  const auto tmp=::mkdtemp(name); assert(tmp); fs::path d(tmp);
  fs::create_directories(d/"slice/leaf");
  std::ofstream(d/"mem") << "HugePages_Total: 0\nMemTotal: 33554432 kB\nMemFree: 2048 kB\nMemAvailable: 16777216 kB\n";
  std::ofstream(d/"group") << "0::/slice/leaf\n";
  constexpr uint64_t GiB=1ull<<30;
  std::ofstream(d/"memory.max") << "max\n";
  std::ofstream(d/"slice/memory.max") << 5*GiB;
  std::ofstream(d/"slice/memory.current") << 4*GiB;
  std::ofstream(d/"slice/leaf/memory.max") << 8*GiB;
  std::ofstream(d/"slice/leaf/memory.current") << 3*GiB;
  auto b=g::probe_host_ram_budget((d/"mem").string(),(d/"group").string(),d.string());
  assert(b.available_physical_bytes==16*GiB && b.usable_budget_bytes==GiB && b.safe_pin_ceiling_bytes==0);
  std::ofstream(d/"mem") << "MemAvailable: 0 kB\nMemFree: 9999999 kB\n";
  b=g::probe_host_ram_budget((d/"mem").string(),(d/"group").string(),d.string());
  assert(b.usable_budget_bytes==0);
  fs::remove_all(d);
}

void text_only() {
  std::string text;
  assert(g::openai::parse_message_content(R"([{"type":"text","text":"a"},{"text":"b"}])",text) && text=="a\nb");
  for (auto s : {R"([{"text":"caption"},{"type":"image_url","image_url":{"url":"x"}}])",
                R"([{"type":"input_audio","text":"caption"}])",R"([{"image_url":null}])",
                R"([{"type":"text"}])",R"([{"type":"input_image","text":"caption"}])"})
    assert(!g::openai::parse_message_content(s,text));
}

void vision() {
  g::vision::PerceptionConfig cfg{}; cfg.projector_out_dim=8;
  g::vision::PerceptionConfig huge=cfg; huge.mmproj_weight_bytes=UINT64_MAX-1;
  assert(g::vision::resolve_vision_mode(g::vision::VisionMode::kAuto,UINT64_MAX,huge,10)==g::vision::VisionMode::kCpuOffload);
  assert(g::vision::resolve_vision_mode(g::vision::VisionMode::kGpu,UINT64_MAX,huge,10)==g::vision::VisionMode::kCpuOffload);
  vp::VisionSafetyLimits limits{}; limits.tile_size=56; limits.min_tiles=limits.max_tiles=4; limits.min_image_tokens=4;
  vp::GlimmerVisionPipeline p(cfg,limits);
  std::vector<uint8_t> rgba(112*100*4);
  for(size_t i=0;i<rgba.size();++i) rgba[i]=uint8_t((i*37+(i/37))&255);
  vp::RawImageInput img{112,100,4,rgba};
  vp::PreprocessedImage out;
  assert(p.preprocess(img,out)==vp::VisionPipelineStatus::kOk);
  assert(out.tiles.size()==5);
  int64_t side=limits.tile_size;
  auto resize=strata::core::vision_prep::pillow_resize_bicubic_rgba8(rgba,112,100,out.tiles_x*side,out.tiles_y*side);
  for(const auto& t:out.tiles) if(!t.is_thumbnail) {
    std::vector<uint8_t> crop(size_t(side*side*4));
    for(int64_t j=0;j<side;++j)
      std::copy_n(resize.data()+((t.tile_y*side+j)*out.tiles_x*side+t.tile_x*side)*4,4*side,crop.data()+4*j*side);
    assert(strata::core::vision_prep::picture_planes(crop,side,side,{side,side}) == t.chw_rgb);
  }
  limits.max_image_tokens=4; vp::GlimmerVisionPipeline small(cfg,limits);
  assert(small.preprocess(img,out)==vp::VisionPipelineStatus::kExceedsTileLimit && out.tiles.empty());
  limits.max_image_tokens=4096; limits.max_h2d_staging_bytes=1;
  vp::GlimmerVisionPipeline tight(cfg,limits); strata::core::VisionOut v{}; v.rows=42; v.main={1};
  assert(tight.encode_image(img,v)==vp::VisionPipelineStatus::kExceedsTileLimit && v.main.empty() && !v.rows);
}

void failed_encoder() {
  using namespace g;
  struct Failure final : vp::IVisionEncoderBackend {
    bool oom{};
    vp::VisionBackendKind kind() const noexcept override { return vp::VisionBackendKind::kGpuVram; }
    bool encode_and_project(const vp::PreprocessedImage&, const vision::PerceptionConfig&,
        strata::core::VisionOut& out, vp::VisionDispatchStats&, std::string*,
        const std::function<bool()>&) override {
      out.main = {123}; if (oom) throw std::bad_alloc(); return false;
    }
  } gpu;
  vision::PerceptionConfig cfg{}; cfg.projector_out_dim=8;
  vp::GlimmerVisionPipeline p(cfg); guard::GlimmerMall64MiBManager mall{};
  mem::PlanRequest pr{}; pr.context_len=32768; pr.vision=mem::Residency::kAuto;
  pr.quant=mem::WeightQuant::kMagnitudeIq3Xxs; pr.global_kv_fmt=mem::KvFormat::kK8V4;
  pr.dflash2=mem::Residency::kDisabled;
  auto plan=mem::plan_0ssd(mem::kRx7800XtDesktop,pr);
  auto rep=p.resolve_with_plan(vision::VisionMode::kAuto,plan,mall,strata::common::PlatformKind::LinuxRocm);
  assert(rep.effective_mode==vision::VisionMode::kGpu);
  std::vector<uint8_t> rgb(28*28*3,31); vp::RawImageInput img{28,28,3,rgb};
  strata::core::VisionOut out{};
  assert(p.encode_image(img,out,nullptr)==vp::VisionPipelineStatus::kDispatchFailed && out.main.empty());
  assert(p.encode_image(img,out,&gpu)==vp::VisionPipelineStatus::kDispatchFailed && out.main.empty());
  gpu.oom=true;
  assert(p.encode_image(img,out,&gpu)==vp::VisionPipelineStatus::kHostAllocationFailed && out.main.empty());
}

void trunctaps() {
  // Differential replay: preserve exact [row,slot,channel] indices consumed by
  // the draft projector; poison skipped rows so accidental writes are visible.
  constexpr int H=7, taps=5;
  for (int m=1; m<=64; ++m) for(int skip=0; skip<=m; ++skip) {
    const auto s=g::generation_integrity::TapPackSlice::from(m,H,skip);
    std::vector<int> original(size_t(m)*H*taps), sliced(original.size(),-1);
    for(int slot=0; slot<taps; ++slot) {
      for(int r=0;r<m;++r) for(int c=0;c<H;++c) original[size_t((r*taps+slot)*H+c)]=r*H+c;
      for(int r=0;r<s.rows;++r) for(int c=0;c<H;++c)
        sliced[s.output_elements+size_t((r*taps+slot)*H+c)]=static_cast<int>(s.input_elements)+r*H+c;
    }
    for(size_t i=0;i<sliced.size();++i)
      assert(sliced[i]==(i<size_t(skip)*H*taps ? -1 : original[i]));
  }
}
int main(){failed_encoder();trunctaps();displaced(); snapshot_layout(); bound_host(); text_only(); vision(); std::cout<<"v0.2.47 host regressions passed\n";}
