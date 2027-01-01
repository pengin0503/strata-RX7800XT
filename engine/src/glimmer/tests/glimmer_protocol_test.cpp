#undef NDEBUG

#include "glimmer_protocol.hpp"
#include "glimmer_openai_request.hpp"
#include "glimmer_chat_prompt.hpp"
#include "glimmer_generation_integrity.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace strata::glimmer;

// Compile-time checks for image placeholder contract.
static_assert(image_placeholder_error(0, 0) == nullptr);
static_assert(image_placeholder_error(0, 1) == nullptr);
static_assert(image_placeholder_error(2, 2) == nullptr);
static_assert(image_placeholder_error(0, 2) != nullptr);
static_assert(image_placeholder_error(1, 0) != nullptr);
static_assert(image_placeholder_error(1, 2) != nullptr);

void test_percent_decode_single_pass() {
    std::string out;
    std::string err;

    assert(decode_wire_path("a%20b%25c%0Ad%0De%09f", out, err));
    assert(out == "a b%c\nd\re\tf");

    // Single-pass decode must turn %2520 into literal "%20", never " ".
    assert(decode_wire_path("%2520", out, err));
    assert(out == "%20");

    // Lowercase hex digits accepted.
    assert(decode_wire_path("%0a%0d", out, err));
    assert(out == "\n\r");

    // Reject truncated and invalid percent escapes.
    assert(!decode_wire_path("abc%", out, err));
    assert(!decode_wire_path("abc%2", out, err));
    assert(!decode_wire_path("abc%ZZ", out, err));
    assert(!decode_wire_path("abc%2G", out, err));
    assert(!decode_wire_path("abc%00", out, err));
}

void test_gen_and_bgen_commands() {
    GenCommand g;
    std::string err;
    assert(parse_gen_command(
        "GEN 32 temperature=0.7 top_p=0.9 top_k=40 min_p=0.05 penalty_repeat=1.1 "
        "penalty_freq=0.2 penalty_present=0.1 penalty_last_n=16 pen_from=1 "
        "ignore_eos=1 cache_prompt=0 pos0=4 seed=12345 image=images/a%2520b.png 10,20,30",
        g, err));
    assert(g.max_new == 32);
    assert(g.pos0_override == 4);
    assert(g.ignore_eos && g.smp.ignore_eos);
    assert(!g.cache_prompt);
    assert(g.smp.seed == 12345u);
    assert(g.smp.top_k == 40);
    assert(g.smp.penalty_last_n == 16 && g.smp.pen_from == 1);
    assert(g.smp.penalties_active());
    assert(g.images.size() == 1u && g.images[0] == "images/a%20b.png");
    assert(g.ids == (std::vector<int32_t>{10, 20, 30}));

    // Malformed GEN cases.
    assert(!parse_gen_command("GEN 0 1,2", g, err));
    assert(!parse_gen_command("GEN 4 badopt 1,2", g, err));
    assert(!parse_gen_command("GEN 4 temperature=nan 1,2", g, err));
    assert(!parse_gen_command("GEN 4 top_k=true 1,2", g, err));
    assert(!parse_gen_command("GEN 4 pos0=-1 1,2", g, err));
    assert(!parse_gen_command("GEN 4 seed=-1 1,2", g, err));
    assert(!parse_gen_command("GEN 4 penalty_repeat=0 1,2", g, err));
    assert(!parse_gen_command("GEN 4 pen_from=5 1,2", g, err));
    assert(!parse_gen_command("GEN 4 image=/bad%2 1,2", g, err));
    assert(!parse_gen_command("GEN 4 image=/bad\n.png 1,2", g, err));
    assert(!parse_gen_command("GEN 4 1,bad", g, err));
    assert(!parse_gen_command("GEN 4 1,,2", g, err));
    assert(!parse_gen_command("NOTGEN 4 1,2", g, err));

    // BGEN valid and invalid cases.
    BgenCommand bg;
    assert(parse_bgen_command("BGEN 2 16 temperature=0 7,8,9", bg, err));
    assert(bg.slot == 2 && bg.req.max_new == 16);
    assert(bg.req.ids == (std::vector<int32_t>{7, 8, 9}));
    assert(parse_bgen_command("BGEN\t3\t8\t1,2", bg, err));
    assert(bg.slot == 3 && bg.req.max_new == 8);
    assert(!parse_bgen_command("BGEN -1 16 7,8", bg, err));
    assert(!parse_bgen_command("BGEN 2", bg, err));
    assert(!parse_bgen_command("BGEN bad 16 7,8", bg, err));
    assert(!parse_bgen_command("BGENX 2 16 7,8", bg, err));

    // BSTOP valid and invalid cases.
    int slot = -1;
    assert(parse_bstop_command("BSTOP 3", slot, err) && slot == 3);
    assert(!parse_bstop_command("BSTOP -1", slot, err));
    assert(!parse_bstop_command("BSTOP 3 extra", slot, err));
    assert(!parse_bstop_command("BSTOP", slot, err));
}

void test_prefill_img_and_enc_img_commands() {
    PrefillCommand pf;
    std::string err;
    assert(parse_prefill_command("PREFILL 8 1,2,3", pf, err));
    assert(pf.pos0 == 8 && pf.ids == (std::vector<int32_t>{1, 2, 3}));
    assert(!parse_prefill_command("PREFILL -1 1,2", pf, err));
    assert(!parse_prefill_command("PREFILL 0 1,2 extra", pf, err));
    assert(!parse_prefill_command("PREFILL 0", pf, err));
    assert(!parse_prefill_command("PREFILLX 0 1,2", pf, err));

    ImgCommand ic;
    assert(parse_img_command("IMG 4 256 /data/my%20img%2520.f32", ic, err));
    assert(ic.pos0 == 4 && ic.n_tokens == 256 && ic.path == "/data/my img%20.f32");
    assert(!parse_img_command("IMG 4 0 /data/a.f32", ic, err));
    assert(!parse_img_command("IMG -1 10 /data/a.f32", ic, err));
    assert(!parse_img_command("IMG 4 10 /bad%2", ic, err));
    assert(!parse_img_command("IMG 4 10 /bad\n.f32", ic, err));
    assert(!parse_img_command("IMGX 4 10 /a.f32", ic, err));

    EncImgCommand ec;
    assert(parse_enc_img_command("ENC_IMG 12 /img/cat%20pic%2520.png", ec, err));
    assert(ec.pos0 == 12 && ec.path == "/img/cat pic%20.png");
    assert(!parse_enc_img_command("ENC_IMG -1 /img/cat.png", ec, err));
    assert(!parse_enc_img_command("ENC_IMG 0", ec, err));
    assert(!parse_enc_img_command("ENC_IMG 0 /img/a.png extra", ec, err));
    assert(!parse_enc_img_command("ENC_IMG 0 /img/bad%ZZ.png", ec, err));
    assert(!parse_enc_img_command("ENC_IMG 0 /img/bad\r.png", ec, err));
}

void test_patch_segment_planner() {
    const int32_t kPatch = kPatchTokenId;
    const int32_t kImg = kImageTokenId;
    const int32_t kStart = kImageStartTokenId;
    const int32_t kEnd = kImageEndTokenId;

    PatchPlan plan;
    std::string err;

    // Text-only prompt.
    assert(plan_patch_segments({1, 2, 3}, {}, plan, err));
    assert(plan.segments.size() == 1u && plan.segments[0].kind == PatchSegmentKind::TextTokens);
    assert(plan.text_history == (std::vector<int32_t>{1, 2, 3}));
    assert(!plan.used_prepend_fallback);

    // Two explicit <|patch|> placeholders matching two images.
    assert(plan_patch_segments({10, kPatch, 20, kPatch, 30}, {"a.png", "b.png"}, plan, err));
    assert(!plan.used_prepend_fallback);
    assert(plan.placeholder_count == 2u);
    assert(plan.text_history == (std::vector<int32_t>{10, 20, 30}));
    assert(plan.segments.size() == 5u);
    assert(plan.segments[0].tokens == (std::vector<int32_t>{10, kStart}));
    assert(plan.segments[1].kind == PatchSegmentKind::Image && plan.segments[1].image_index == 0u);
    assert(plan.segments[2].tokens == (std::vector<int32_t>{kEnd, 20, kStart}));
    assert(plan.segments[3].kind == PatchSegmentKind::Image && plan.segments[3].image_index == 1u);
    assert(plan.segments[4].tokens == (std::vector<int32_t>{kEnd, 30}));

    // Existing <|img_start|>/<|img_end|> around <|img|> placeholder are not duplicated.
    assert(plan_patch_segments({10, kStart, kImg, kEnd, 20}, {"a.png"}, plan, err));
    assert(!plan.used_prepend_fallback);
    assert(plan.placeholder_count == 1u);
    assert(plan.text_history == (std::vector<int32_t>{10, kStart, kEnd, 20}));
    assert(plan.segments.size() == 3u);
    assert(plan.segments[0].tokens == (std::vector<int32_t>{10, kStart}));
    assert(plan.segments[1].kind == PatchSegmentKind::Image && plan.segments[1].image_index == 0u);
    assert(plan.segments[2].tokens == (std::vector<int32_t>{kEnd, 20}));

    // Single image without placeholder uses prepend fallback.
    assert(plan_patch_segments({5, 6}, {"only.png"}, plan, err));
    assert(plan.used_prepend_fallback);
    assert(plan.segments.size() == 3u);
    assert(plan.segments[0].tokens == (std::vector<int32_t>{kStart}));
    assert(plan.segments[1].kind == PatchSegmentKind::Image && plan.segments[1].image_index == 0u);
    assert(plan.segments[2].tokens == (std::vector<int32_t>{kEnd, 5, 6}));

    // Mismatched placeholder count rejected.
    assert(!plan_patch_segments({5, 6}, {"a.png", "b.png"}, plan, err));
    assert(!plan_patch_segments({kPatch}, {"a.png", "b.png"}, plan, err));
    assert(!plan_patch_segments({kPatch}, {}, plan, err));
    assert(!plan_patch_segments({kImg}, {}, plan, err));
}

void test_cli_option_arity() {
    assert(cli_option_arity("--export-tokenizer") == 2);
    assert(cli_option_arity("--info") == 1);
    assert(cli_option_arity("--model") == 1);
    assert(cli_option_arity("--draft") == 1);
    assert(cli_option_arity("--parallel") == 1);
    assert(cli_option_arity("--batch") == 1);
    assert(cli_option_arity("--kv-swa") == 1);
    assert(cli_option_arity("--vision-mode") == 1);
    assert(cli_option_arity("--draft-k") == 1);
    assert(cli_option_arity("--bench-batch") == 1);
    assert(cli_option_arity("--serve") == 0);
    assert(cli_option_arity("--serve-stdio") == 0);
    assert(cli_option_arity("--fast-exp2") == 0);
    assert(cli_option_arity("--unknown-flag") == 0);
}

void test_batch_slot_scheduler() {
    BatchSlotScheduler sched(2, 16);
    std::string err;

    // Admit slot 0 and slot 1.
    assert(sched.admit(0, 10, 4, 100, 3, false, err));
    assert(sched.admit(1, 11, 4, 200, 4, true, err));
    assert(sched.active_count() == 2);

    // Reject busy slot and overflow capacity.
    assert(!sched.admit(0, 12, 4, 101, 2, false, err) && !err.empty());
    assert(!sched.admit(2, 12, 4, 101, 2, false, err) && !err.empty());
    assert(!sched.admit(0, 12, 15, 101, 2, false, err) && !err.empty());

    std::vector<int> act;
    sched.active_slots(act);
    assert(act == (std::vector<int>{0, 1}));

    // Commit EOS on slot 0 -> evicted with "stop".
    const char* fin = nullptr;
    assert(sched.commit_token(0, 200001, 200001, 200008, fin));
    assert(fin != nullptr && std::string(fin) == "stop");
    assert(sched.active_count() == 1);

    // ignore_eos=true on slot 1 ignores EOS and stops on "length" after max_new=4.
    assert(sched.commit_token(1, 200001, 200001, 200008, fin) && fin == nullptr);
    assert(sched.commit_token(1, 200008, 200001, 200008, fin) && fin == nullptr);
    assert(sched.commit_token(1, 55, 200001, 200008, fin));
    assert(fin != nullptr && std::string(fin) == "length");
    assert(sched.active_count() == 0);

    // Pending BSTOP before admission cancels slot cleanly without error.
    assert(!sched.request_stop(0, 50));
    assert(sched.has_pending_stop_after(0, 49));
    assert(!sched.admit(0, 49, 4, 100, 2, false, err) && err.empty());
    assert(sched.active_count() == 0);

    // Active stop drained cleanly.
    assert(sched.admit(0, 60, 4, 100, 5, false, err));
    assert(sched.request_stop(0, 61));
    std::vector<int> evicted;
    sched.drain_stopped(evicted);
    assert(evicted == (std::vector<int>{0}));
    assert(sched.active_count() == 0);
}

void test_http_request_boundaries() {
  openai::ParsedChatReq req;
  assert(openai::parse_openai_chat_request(R"({"messages":[{"role":"user","content":"hi"}],"temperature":0.7,"tools":[]})",req));
  assert(!openai::has_tool_metadata(req)&&req.sampling.supplied&&req.sampling.temperature==0.7);
  assert(openai::parse_openai_chat_request(R"({"messages":[{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Tokyo\",\"days\":2}"}}]},{"role":"tool","content":"sun","tool_call_id":"a"},{"role":"user","content":"thanks"}],"tools":[{"type":"function","function":{"name":"weather","description":"temperature","parameters":{"type":"object"}}}]})",req));
  assert(req.tool_history.size()==2&&req.messages.size()==3);
  auto conv=openai::structured_conversation(req);
  assert(conv && conv->messages[0].tool_calls[0].args.size()==2);
  auto tok=tokenizer::GlimmerBpeTokenizer::make_synthetic();
  ChatPromptCache cache(tok,"user","assistant to=user");
  const auto ids_a=cache.encode_request(req);
  assert(!ids_a.empty()&&ids_a.front()==SpecialTokens::kBos&&ids_a.back()==SpecialTokens::kMessage);
  // Structured BPE reuse uses exact rendered prefix bytes through complete
  // markers, including changes within tool arguments, headers and user data.
  ChatPromptCache cached(tok,"user","assistant to=user",true);
  ChatPromptCache fresh(tok,"user","assistant to=user",false);
  for (const char* text : {"", "a", "a<|start|>", "a<|start|>\n長文", "別の文", ""}) {
    auto changed=req;
    changed.messages.back().second=text;
    assert(cached.encode_request(changed)==fresh.encode_request(changed));
  }
  openai::ParsedChatReq replay;
  assert(openai::parse_openai_chat_request(
    R"({"messages":[{"role":"assistant","reasoning_content":"trace fixture","content":"x","recipient":"user","end_turn":false}]})", replay));
  auto history=openai::structured_conversation(replay);
  assert(history && history->messages[0].reasoning=="trace fixture" &&
         history->messages[0].recipient=="user" && history->messages[0].end_turn==false);
  const auto history_ids=cached.encode_request(replay);
  replay.tool_history[0].reasoning="changed";
  assert(cached.encode_request(replay)!=history_ids && cached.encode_request(replay)==fresh.encode_request(replay));
  auto other=req;
  other.tool_history[1].call_id="b";
  const auto ids_b=cache.encode_request(other);
  assert(ids_a!=ids_b);
  assert(cache.encode_request(req)==ids_a);
  openai::ParsedChatReq ordinary;
  assert(openai::parse_openai_chat_request(R"({"messages":[{"role":"user","content":"hello"}],"tools":[]})",ordinary));
  const auto ordinary_ids=cache.encode(ordinary.messages);
  assert(cache.encode_request(ordinary)==ordinary_ids);

  assert(conv->messages[0].tool_calls[0].args[0].first=="city");
  assert(conv->messages[0].tool_calls[0].args[0].second=="\"Tokyo\"");
  assert(conv->tools[0].parameters_json==R"({"type":"object"})");
  TemplateRenderOptions opt;
  opt.preserve_tool_ids=true;
  auto a=render_chat_template(conv->messages,conv->tools,opt);
  assert(a.find("id=\"a\"")!=a.npos&&a.find("tool_call_id=\"a\"")!=a.npos);
  conv->messages[1].tool_call_id="b";
  assert(a!=render_chat_template(conv->messages,conv->tools,opt));
  assert(openai::parse_openai_chat_request(R"({"messages":[{"role":"assistant","tool_calls":[{"id":"x"}]}]})",req));
  assert(openai::has_tool_metadata(req)&&!openai::structured_conversation(req));
  openai::ParsedCompletionReq completion;
  assert(openai::parse_openai_completion_request(R"({"prompt":"x","temperature":0,"temperature":0.7})",completion));
  assert(completion.sampling.temperature==0);
  assert(openai::parse_openai_completion_request(R"({"prompt":"x"})",completion)&&!completion.sampling.supplied);
  using namespace serve_sse;
  StreamingStopMatcher m(StopSequenceConfig{{"END"}});
  const std::vector<int32_t> ids{0,1,2,3,4};
  const std::vector<std::string> text{"P","A","EN","D","B"};
  auto decode=[&](std::span<const int32_t> v){std::string s; for(auto id:v)s+=text[id];return s;};
  std::string sent;
  auto emit=[&](std::string_view s){sent+=s;return true;};
  auto d=deliver_token_chunk(std::span(ids).first(3),true,m,decode,emit);
  assert(d.consumed==3&&d.keep_going&&sent=="PA");
  d=deliver_token_chunk(std::span(ids).subspan(3),true,m,decode,emit);
  assert(d.consumed==1&&!d.keep_going&&sent=="PA");
  StreamingStopMatcher empty;
  sent.clear();
  int decodes=0;
  d=deliver_token_chunk(ids,false,empty,[&](auto x){++decodes;return decode(x);},emit);
  assert(d.consumed==5&&d.keep_going&&sent=="PAENDB"&&decodes==1);
  assert(generation_error_json("error").find("generation_failed")!=std::string_view::npos);
  assert(generation_error_json("length").empty());
  size_t index=9; float scale=9;
  assert(openai::parse_lora_update(R"({"index":2,"scale":-0.5})",index,scale));
  assert(index==2&&scale==-0.5f);
  for (auto bad : {R"({"index":2.3,"scale":1})", R"({"index":0,"scale":1e999})",
                   R"({"index":-1,"scale":0})", R"({"index":2,"scale":2} junk)"})
    assert(!openai::parse_lora_update(bad,index,scale));
}

void test_generation_boundaries() {
  using namespace generation_integrity;
  assert(generation_limit(4064,4096,32)==32);
  assert(generation_limit(4095,4096,1)==1);
  assert(generation_limit(4096,4096,1)==0);
  assert(generation_limit(4095,4096,100)==1);
  assert(generation_limit(4097,4096,1)==0);
  assert(growth_capacity(0,1,4096)==1);
  assert(growth_capacity(32768,32769,65536)==65536);
  assert(growth_capacity(65536,100000,100000)==100000);
  assert(growth_capacity(1,100,99)==0);
  int calls=0; std::vector<unsigned> attempts;
  assert(ensure_capacity(32768,32769,65536,[&](unsigned n){attempts.push_back(n);return ++calls==2;}));
  assert((attempts==std::vector<unsigned>{65536,32769}));
  assert(!ensure_capacity(1,2,4,[](unsigned){return false;}));
  assert(ensure_capacity(4,4,4,[](unsigned){assert(false);return false;}));
  assert(verify_width(16,16,32)==16);
  assert(verify_width(16,15,32)==8);
  assert(verify_width(16,7,32)==0);
  assert(verify_width(8,16,7)==0);
  int copied=0, retired=0;
  assert(!copy_rows(4,[&](size_t){return ++copied<2;},[&]{++retired;return true;}));
  assert(copied==2&&retired==1);
  copied=retired=0;
  assert(copy_rows(4,[&](size_t){++copied;return true;},[&]{++retired;return true;}));
  assert(copied==4&&retired==0);
}

} // namespace

int main() {
    test_percent_decode_single_pass();
    test_gen_and_bgen_commands();
    test_prefill_img_and_enc_img_commands();
    test_patch_segment_planner();
    test_cli_option_arity();
    test_batch_slot_scheduler();
    test_http_request_boundaries();
    test_generation_boundaries();
    std::puts("glimmer_protocol_test passed");
    return 0;
}
