"""Host operation-count and exact-output oracles. No external URL or hardware is accessed."""
import gc
import threading
from types import SimpleNamespace
from unittest import TestCase, mock

from serve import inkling_dialect, responses
from serve.server import ClientGone, Event, Service, Vision
from serve.frontend import OutputParser


class Costs(TestCase):
    def test_count_waits_for_shared_tokenizer(self):
        svc=Service.__new__(Service)
        svc._encode_lock=threading.Lock()
        svc._encode_pending_lock=threading.Lock()
        entered=threading.Event()
        release=threading.Event()
        svc._encode_prompt_locked=lambda *args: (entered.set(),release.wait(3),[1])[-1]
        svc.engine=SimpleNamespace(_encode_pending=0,_encode_pending_lock=threading.Lock())
        # Even when the token counter raises, neither call leaves phantom work in the engine.
        svc.literals={}
        svc.template=SimpleNamespace(source="")  # real Service always owns the template
        svc.render_prompt=mock.Mock(side_effect=ValueError("invalid"))
        barrier=threading.Thread(target=svc.encode_prompt,args=([],None,{}))
        barrier.start()
        errors=[]
        self.assertTrue(entered.wait(3))
        def count():
            try:
                svc.count_prompt_tokens([],None,{})
            except ValueError as e:
                errors.append(str(e))
        counter=threading.Thread(target=count)
        counter.start()
        try:
            counter.join(.05)
            self.assertTrue(counter.is_alive())
        finally:
            release.set()
            barrier.join(3)
            counter.join(3)
        self.assertEqual(errors,["invalid"])
        self.assertEqual(svc.engine._encode_pending,0)

    def test_request_local_image_dedup_and_cancellation(self):
        url="https://fixture.invalid/picture"
        seen={}
        with mock.patch.object(Vision,"download",side_effect=[b"one",b"two"]) as download:
            self.assertEqual(Service._fetch_images([url,"local",url],seen,None),[b"one","local",b"one"])
            self.assertEqual(Service._fetch_images([url],{},None),[b"two"])
            ev=threading.Event(); ev.set()
            with self.assertRaises(ClientGone):
                Service._fetch_images([url],seen,ev)
            self.assertEqual(download.call_count,2)

    def test_failed_image_is_not_cached(self):
        url="https://fixture.invalid/picture"
        seen={}
        with mock.patch.object(Vision,"download",side_effect=[ValueError("temporary"),b"ok"]) as download:
            with self.assertRaises(ValueError):
                Service._fetch_images([url],seen,None)
            self.assertEqual(Service._fetch_images([url,url],seen,None),[b"ok",b"ok"])
            self.assertEqual(download.call_count,2)

    def test_raw_and_unscoped_output_do_not_accumulate_text(self):
        # If run() appends each raw/unscoped chunk for later reuse it pins this object.
        import weakref
        class Chunk(str): pass
        for raw in (False,True):
            svc=Service.__new__(Service)
            svc.keep_awake=svc.key_limits=None
            def replay(*a,**kw):
                item=Chunk("not cached"); ref=weakref.ref(item)
                yield "event",Event("content",item)
                del item
                yield "ping",None
                gc.collect()
                self.assertIsNone(ref())
                yield "done",{}
            svc._run_opencc=replay
            for _ in svc.run([],False,None,1,{},threading.Event(),raw=raw): pass

    def test_marker_metadata_scanned_once_and_invalidated_on_tokenizer_replacement(self):
        svc=Service.__new__(Service)
        class Types(list):
            scans=0
            def __iter__(self):
                self.scans+=1
                return super().__iter__()
        types=Types([3,1,3])
        svc.tok=SimpleNamespace(tokens=["unused","x",inkling_dialect.CONTENT_THINK],token_types=types)
        self.assertEqual(svc._inkling_channel_ids(),{2})
        self.assertEqual(svc._inkling_channel_ids(),{2})
        self.assertEqual(types.scans,1)
        svc.tok=SimpleNamespace(tokens=[inkling_dialect.END_MSG],token_types=Types([3]))
        self.assertEqual(svc._inkling_channel_ids(),{0})

    def test_think_end_id_is_cached_per_marker_and_tokenizer(self):
        svc=Service.__new__(Service)
        svc.tok=SimpleNamespace(encode=mock.Mock(side_effect=([17],[2,3],[31],[2,3])))
        svc.think_end="</think>"
        self.assertEqual(svc._think_end_token_id(),17)
        self.assertEqual(svc._think_end_token_id(),17)
        self.assertEqual(svc.tok.encode.call_count,2)
        svc.think_end="</other>"
        self.assertEqual(svc._think_end_token_id(),31)

    def test_supported_opener_bias_never_bans_ordinary_text(self):
        svc=Service.__new__(Service)
        svc.parser_cls=OutputParser
        svc.engine=SimpleNamespace(info={"logit_bias":1})
        svc.tok=SimpleNamespace(tokens=["a","b","<tool_call>"],special_tokens={"<tool_call>":2})
        data={"logit_bias":{"0":1},"tool_choice":"none"}
        self.assertEqual(svc._without_tool_opener(data)["logit_bias"],{0:1.0,2:-100.0})
        self.assertEqual(data["logit_bias"],{"0":1})
        svc.tok.special_tokens={"<tool_call>":True}
        self.assertIs(svc._without_tool_opener(data),data)
        svc.tok.special_tokens={"<tool_call>":2}
        svc.engine.split_engine=True
        self.assertIs(svc._without_tool_opener(data),data)

    def test_responses_preserves_directive_position(self):
        fmt={"type":"json_object","directive_position":"end"}
        self.assertEqual(responses.text_format({"text":{"format":fmt}}),fmt)

class Compaction(TestCase):
    @staticmethod
    def req(kind, tid="a"):
        import json
        return {"client_metadata":{"x-codex-turn-metadata":json.dumps(
            {"session_id":"s","thread_id":tid,"request_kind":kind})}}

    def test_parallel_conversations_resume_separately(self):
        cache = responses.PromptToolCache(max_entries=2)
        cache.remember(self.req("turn","a"), [{"name":"a"}], "alice")
        cache.remember(self.req("turn","b"), [{"name":"b"}], "alice")
        self.assertEqual(cache.lookup(self.req("compaction","a"), None,"alice"),[{"name":"a"}])
        self.assertIsNone(cache.lookup(self.req("compaction","a"),None,"bob"))
        self.assertIsNone(responses.PromptToolCache().lookup(self.req("compaction","a"),None,"alice"))
        cache.remember(self.req("turn","c"),[{"name":"c"}],"alice")
        self.assertIsNone(cache.lookup(self.req("compaction","b"),None,"alice"))
        self.assertEqual(cache.lookup(self.req("compaction","a"),None,"alice"),[{"name":"a"}])

    def test_current_tools_and_oversize_update(self):
        cache = responses.PromptToolCache(max_bytes=150)
        cache.remember(self.req("turn"),[{"name":"a"}],None)
        own=[{"name":"present_in_input"}]
        self.assertIs(cache.lookup(self.req("compaction"),own,None),own)
        cache.remember(self.req("turn"),[{"description":"文"*150}],None)
        self.assertIsNone(cache.lookup(self.req("compaction"),None,None))

    def test_dead_logit_bias_identity_cache_does_not_retain_request(self):
        from serve import logit_bias
        import weakref
        class Bias(dict): pass
        value=Bias({str(i):1.0 for i in range(100)})
        ref=weakref.ref(value)
        logit_bias.engine_key(value)
        del value
        gc.collect()
        self.assertIsNone(ref())

    def test_invalid_responses_tool_schema_has_field_error(self):
        for tool, field in (({"type":[]}, "type"), ({"type":"function","name":"f","parameters":[]}, "parameters"),
                            ({"type":"namespace","name":"n","tools":{}}, "tools")):
            with self.subTest(field=field):
                with self.assertRaises(responses.ResponsesError) as e:
                    responses.request_tools({"tools":[tool]})
                self.assertEqual(e.exception.param,"tools[0]."+field)
