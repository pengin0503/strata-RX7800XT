"""The resident engine protocol must receive one complete line or nothing."""
import io
import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server


class PromptWire(unittest.TestCase):
    def test_cancel_before_stale_miss_never_replays(self):
        e = self.engine()
        e._prompt_wire = server._PromptWire(e.proc)
        ids = [42] * 4096
        with mock.patch.object(server.bias_api, "validate_request"), mock.patch.object(server, "refuse_for_split"):
            e.lines.put("DONE 1 4096 1 1 stop 0 0 0")
            list(e.generate(ids, 8, {}, threading.Event()))
            cancel = threading.Event()
            cancel.set()
            e.lines.put("ERR idsuffix1 miss 2\n")
            self.assertEqual(list(e.generate(ids, 8, {}, cancel)), [])
            self.assertEqual(e.proc.stdin.getvalue().count("GEN "), 2)
            self.assertFalse(e._prompt_wire.previous)

    def test_no_retry_on_late_or_wrong_miss(self):
        for lines in (["T 7", "ERR idsuffix1 miss 2"], ["ERR idsuffix1 miss 99"]):
            e = self.engine()
            e._prompt_wire = server._PromptWire(e.proc)
            ids = [1] * 4096
            with mock.patch.object(server.bias_api, "validate_request"), mock.patch.object(server, "refuse_for_split"):
                e.lines.put("DONE 1 4096 1 1 stop 0 0 0")
                list(e.generate(ids, 8, {}, threading.Event()))
                for line in lines + ["DONE 1 4096 1 1 cancel 0 0 0"]:
                    e.lines.put(line)
                with self.assertRaisesRegex(ValueError, "idsuffix1 miss"):
                    list(e.generate(ids, 8, {}, threading.Event()))
                self.assertEqual(e.proc.stdin.getvalue().count("GEN "), 2)
                self.assertFalse(e._prompt_wire.previous)

    def test_delta_abandoned_generator_and_conversions(self):
        e = self.engine()
        wire = e._prompt_wire = server._PromptWire(e.proc)
        ids = [1] * 4096
        with mock.patch.object(server.bias_api, "validate_request"), mock.patch.object(server, "refuse_for_split"):
            e.lines.put("DONE 1 4096 1 1 stop 0 0 0")
            list(e.generate(ids, 8, {}, threading.Event()))
            e.lines.put("T 7")
            e.lines.put("DONE 1 4096 1 1 cancel 0 0 0")
            g = e.generate(ids, 8, {}, threading.Event())
            self.assertEqual(next(g), 7)
            g.close()
            self.assertTrue(e.proc.stdin.getvalue().endswith("@2:1:4096:\nSTOP\n"))
            self.assertFalse(wire.previous)
            for x in (ids + ["02"], ids + [2**32], ids + [True], [7] * 524289):
                self.assertEqual(wire.prepare(x), (server._prompt_csv(x), None, None))

    def test_negotiated_suffix_real_pipe(self):
        # A second process records actual wire frames. Evict its mirror once
        # and require a *single* legacy retry before any generation.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "fake.py"
            record = Path(tmp) / "frames"
            script.write_text("""import sys
print('READY 8192 stop idsuffix1', flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if not line.startswith('GEN'):
        continue
    with open(sys.argv[1], 'a') as f:
        f.write(line)
    if ' @3:2:' in line:
        print('ERR idsuffix1 miss 3', flush=True)
        continue
    print('T 7')
    print('DONE 1 4096 1 1 stop 0 0 0', flush=True)
""", encoding="utf8")
            popen = server.subprocess.Popen
            with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw:
                                   popen([sys.executable, str(script), str(record)], **kw)):
                e = server.StrataEngine("strata", [])
            ids = [1, 2, 3, 4] * 1024
            try:
                for x in (ids, ids + [8], ids + [8, 9], ids, ids, [0] + ids[1:], [7]):
                    self.assertEqual(list(e.generate(x, 8, {}, threading.Event())), [7])
            finally:
                e.close()
            payloads = [x.split()[-1] for x in record.read_text().splitlines()]
            full = server._prompt_csv(ids)
            self.assertEqual(payloads, ["@1:0:4096:" + full, "@2:1:4097:8", "@3:2:4098:9",
                                        full + ",8,9", "@4:0:4096:" + full, "@5:4:4096:",
                                        "@6:0:4096:0" + full[1:], "7"])

    def test_suffix_lifecycle(self):
        e = self.engine()
        e._prompt_wire = server._PromptWire(e.proc)
        ids = [1] * 4096

        def ask(finish="stop", **kw):
            e.proc.stdin = io.StringIO()
            e.lines.put(f"DONE 1 4096 1 1 {finish} 0 0 0")
            list(e.generate(ids, 0 if kw.get("prefill_only") else 8, {}, threading.Event(), **kw))
            return e.proc.stdin.getvalue().split()[-1]

        with mock.patch.object(server.bias_api, "validate_request"), mock.patch.object(server, "refuse_for_split"):
            self.assertTrue(ask().startswith("@1:0:"))
            self.assertEqual(ask("cancel"), "@2:1:4096:")
            self.assertTrue(ask().startswith("@3:0:"))
            self.assertEqual(ask(embeddings="x"), server._prompt_csv(ids))
            self.assertTrue(ask().startswith("@4:0:"))
            self.assertEqual(ask(prefill_only=True), server._prompt_csv(ids))
            self.assertTrue(ask().startswith("@5:0:"))
            e.proc = mock.Mock()
            self.assertEqual(ask(), server._prompt_csv(ids))
    def test_chunks_preserve_order_and_conversion(self):
        for n in (0, 1, 4095, 4096, 4097, 8192, 131073):
            ids = [(i * 104729) % 248320 for i in range(n)]
            expected = ",".join(str(int(t)) for t in ids)
            self.assertEqual(server._prompt_csv(iter(ids)), expected)
        self.assertEqual(server._prompt_csv([True, 0, "001", -1, 2.9, 2147483647]), "1,0,1,-1,2,2147483647")

    @staticmethod
    def engine():
        e = server.StrataEngine.__new__(server.StrataEngine)
        e.alive = lambda: True
        e.batch, e.multi, e.silence_s, e.can_stop = 0, 0, 0, True
        e.lines = queue.Queue()
        e.proc = mock.Mock(stdin=io.StringIO())
        e.sampling_keys = lambda *a, **kw: ""
        return e

    def test_generate_writes_one_line_and_fails_before_bad_id(self):
        e = self.engine()
        ids = [2, 3, 42, 248045] * 4097
        with mock.patch.object(server.bias_api, "validate_request"), mock.patch.object(server, "refuse_for_split"), \
                mock.patch.object(server, "ENGINE_STALL_S", 0):
            with self.assertRaises(ValueError):
                next(e.generate(ids + ["bad"], 8, {}, threading.Event()))
            self.assertEqual(e.proc.stdin.getvalue(), "")
            e.lines.put("T 7")
            gen = e.generate(ids, 8, {}, threading.Event())
            self.assertEqual(next(gen), 7)
            self.assertEqual(e.proc.stdin.getvalue(), "GEN 8 " + ",".join(map(str, ids)) + "\n")
            e.lines.put(None)
            gen.close()


if __name__ == "__main__":
    unittest.main()
