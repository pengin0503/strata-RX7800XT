"""Exact native protocol tests; no GPU or model needed."""
import io
import queue
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from serve import server

def proc():
    return mock.Mock(stdin=io.StringIO())

def engine():
    e=server.StrataEngine.__new__(server.StrataEngine)
    e.proc=proc()
    e.lines=queue.Queue()
    e.gen,e.batch,e.silence_s,e.can_stop=1,0,0,True
    e.wlock=threading.Lock()
    e.ended=False
    e.alive=lambda:True
    e.sampling_keys=lambda *a,**kw:""
    e._engine_died=lambda *a:server.EngineDied("replaced or unavailable")
    return e

class NativeProtocol(unittest.TestCase):
    def test_precancel_never_serializes_or_sends(self):
        e=engine()
        wire=e._prompt_wire=server._PromptWire(e.proc)
        wire.previous=b"known previous"
        cancel=threading.Event()
        cancel.set()
        with mock.patch.object(server,"_prompt_csv") as csv:
            self.assertEqual(list(e.generate([1]*4096,7,{},cancel)),[])
        csv.assert_not_called()
        self.assertEqual(e.proc.stdin.getvalue(),"")
        self.assertEqual(wire.previous,b"known previous")

    def test_cancel_during_serialization_never_sends(self):
        e=engine()
        cancel=threading.Event()
        def serialize(*a,**kw):
            cancel.set()
            return "GEN 7 1\n"
        with mock.patch.object(server,"_prompt_csv",side_effect=serialize), mock.patch.object(server.bias_api,"validate_request"), mock.patch.object(server,"refuse_for_split"):
            self.assertEqual(list(e.generate([1],7,{},cancel)),[])
        self.assertEqual(e.proc.stdin.getvalue(),"")

    def test_replacement_during_session_never_reads_or_kills_successor(self):
        e=engine()
        old=e.proc
        new=proc()
        new_q=queue.Queue()
        new_q.put("SAVED 3 10 2")
        def write(_):
            e.gen+=1
            e.proc,e.lines=new,new_q
        old.stdin=mock.Mock()
        old.stdin.write.side_effect=write
        with self.assertRaises(server.EngineDied):
            e.session_file("save","sample")
        new.kill.assert_not_called()
        self.assertEqual(new_q.get_nowait(),"SAVED 3 10 2")
        self.assertFalse(e.ended)

    def test_session_poll_not_hung_on_replaced_silent_engine(self):
        e=engine()
        old=e.proc
        entered=threading.Event()
        old.stdin=mock.Mock()
        old.stdin.write.side_effect=lambda _:entered.set()
        errors=[]
        def session():
            try:e.session_file("save","sample")
            except Exception as exc:errors.append(exc)
        th=threading.Thread(target=session,daemon=True)
        th.start()
        self.assertTrue(entered.wait(1))
        e.proc,e.lines=proc(),queue.Queue()
        th.join(1.0)
        self.assertFalse(th.is_alive())
        self.assertEqual(len(errors),1)
        self.assertIsInstance(errors[0],server.EngineDied)
        e.proc.kill.assert_not_called()

    def test_session_progress_total_mismatch(self):
        e=engine()
        e.lines.put("SESSION 4 10")
        e.lines.put("SESSION 5 12")
        with self.assertRaises(server.EngineDied):
            e.session_file("restore","sample")
        e.proc.kill.assert_called_once()
        self.assertTrue(e.ended)

    def test_repeated_progress_no_false_heartbeat(self):
        e=engine()
        e.silence_s=.05
        e.lines=mock.Mock()
        def line(*a,**kw):
            time.sleep(.012)
            return "SESSION 0 10"
        e.lines.get.side_effect=line
        with self.assertRaises(server.EngineSilent):
            e.session_file("save","sample")
        self.assertTrue(e.ended)

    def test_fatal_marks_engine_ended(self):
        e=engine()
        e.lines.put("FATAL failed transfer")
        with self.assertRaisesRegex(server.EngineDied,"failed transfer"):
            e.session_file("restore","sample")
        self.assertTrue(e.ended)

    def test_generation_bound_send_uses_old_identity_under_lock(self):
        e=engine()
        old=e.proc
        new=proc()
        class Replace:
            def __enter__(self):
                e.proc=new
                e.gen+=1
            def __exit__(self,*a):pass
        e.wlock=Replace()
        with self.assertRaises(server.EngineDied):
            e._send_for(1,"BSTOP 0")
        self.assertEqual(new.stdin.getvalue(),"")
        self.assertEqual(old.stdin.getvalue(),"")

    def test_done_receipt_atomic_and_new_finish_label(self):
        e=engine()
        e._parse_done("DONE 5 100 2.0 4.0 new_reason 1 2 99")
        previous=e.last
        for bad in ("DONE 1 2 nan 3 stop","DONE 1 -2 3 4 stop","DONE 1 2 3 stop","DONE 1 2 3 4 stop 1 -2 3"):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                e._parse_done(bad)
            self.assertIs(e.last,previous)
        e._apply_bdone("BDONE 0 11 stop nan read=inf".split())
        self.assertIsNone(e.last["decode_ms"])
        self.assertEqual(e.last["prompt_ms"],2.0)
        self.assertEqual(e.last["generated"],11)

    def test_malformed_done_terminates_bad_protocol_owner_only(self):
        for control in (False,True):
            e=engine()
            e._ctl_mode="solo"
            e.lines.put("DONE 1 2 nan 4 stop")
            with mock.patch.object(server.bias_api,"validate_request"),mock.patch.object(server,"refuse_for_split"):
                g=e._control(threading.Event(),lambda t:None) if control else e.generate([1],8,{},threading.Event())
                with self.assertRaisesRegex(server.EngineDied,"malformed engine DONE"):
                    list(g)
            self.assertTrue(e.ended)
            e.proc.kill.assert_called_once()

    def test_progress_receipt_optional_invalid_fields(self):
        self.assertEqual(server._prefill_progress("PP 10 20 nan bad"),((10,20),0.,None))
        self.assertEqual(server._prefill_progress("PP 10 20 1.5 240"),((10,20),1.5,240.))
        self.assertIsNone(server._prefill_progress("PP 30 20"))
        self.assertIsNone(server._prefill_progress("PP nope 20"))
        self.assertIsNone(server._prefill_progress("PP "+"9"*5000+" 20"))

    def test_stop_drain_when_replaced_without_eof(self):
        e=engine()
        e.lines.put("T 5")
        with mock.patch.object(server.bias_api,"validate_request"),mock.patch.object(server,"refuse_for_split"):
            g=e.generate([1],8,{},threading.Event())
            self.assertEqual(next(g),5)
            e.proc,e.lines=proc(),queue.Queue()
            g.close()
        self.assertEqual(e.proc.stdin.getvalue(),"")

    def test_running_old_generator_never_emits_tokens_after_replacement(self):
        e=engine()
        e.lines.put("T 5")
        e.lines.put("T 6")
        with mock.patch.object(server.bias_api,"validate_request"),mock.patch.object(server,"refuse_for_split"):
            g=e.generate([1],8,{},threading.Event())
            self.assertEqual(next(g),5)
            e.proc,e.lines=proc(),queue.Queue()
            with self.assertRaises(server.EngineDied):
                next(g)
        self.assertEqual(e.proc.stdin.getvalue(),"")
