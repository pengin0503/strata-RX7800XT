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
    def test_wide_native_csv_formats_in_bounded_numeric_blocks(self):
        from array import array

        xs = [-2147483648, -19, 0, 2147483647] * 1024 + [17] * 4096 + [-5]
        view = memoryview(array("i", xs)).toreadonly()
        expected = "GEN 12 " + ",".join(map(str, xs)) + "\n"
        encoder = server._COMPACT_JSON_ENCODER
        with mock.patch.object(encoder, "encode", wraps=encoder.encode) as encode:
            self.assertEqual(server._prompt_csv(view, native=True, prefix="GEN 12 ", suffix="\n"), expected)
        self.assertEqual([len(c.args[0]) for c in encode.call_args_list], [4096, 4096])
        self.assertEqual(server._prompt_csv([True, "02", 3.5]), "1,2,3")
        self.assertEqual(server._prompt_csv(view[0:0], native=True, prefix="G", suffix="\n"), "G\n")

    def test_cancel_before_stale_miss_never_replays(self):
        e = self.engine()
        e._prompt_wire = server._PromptWire(e.proc)
        ids = [42] * 4096
        with mock.patch.object(server.bias_api, "validate_request"), mock.patch.object(server, "refuse_for_split"):
            e.lines.put("DONE 1 4096 1 1 stop 0 0 0")
            list(e.generate(ids, 8, {}, threading.Event()))
            cancel = threading.Event()
            e.lines.put("ERR idsuffix1 miss 2\n")
            get=e.lines.get
            def cancel_on_miss(*a,**kw):
                line=get(*a,**kw)
                cancel.set()
                return line
            with mock.patch.object(e.lines,"get",side_effect=cancel_on_miss):
                self.assertEqual(list(e.generate(ids,8,{},cancel)),[])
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

    def test_branch_prefix_scans_original_buffers_without_copying_chunks(self):
        class NoSlice(bytes):
            def __getitem__(self, item):
                if isinstance(item, slice):
                    raise AssertionError("prefix scanner copied a chunk")
                return super().__getitem__(item)

        root = b"\x12\x34\x56\x78" * 30000
        for token in (4095, 4096, 16384, 20480, 29999):
            for byte in range(4):
                bad = bytearray(root)
                bad[4 * token + byte] ^= 1
                self.assertEqual(server._PromptWire._shared_ids(NoSlice(root), NoSlice(bad)),
                                 token if token >= 4096 else 0)
        self.assertEqual(server._PromptWire._shared_ids(NoSlice(root), NoSlice(root[:-4])), 29999)

    def test_branch_frames_and_legacy_fallback(self):
        self.assertEqual(server._PromptWire._shared_ids(b"1234", b"1234"), 0)
        for capable in (False, True):
            wire = server._PromptWire(None, branch=capable)
            root = [i % 257 for i in range(4096)]
            ids = root + [0x123400, 42]
            _, wire.previous, _ = wire.prepare(ids)
            # Same low byte: never copy a partially equal int32 as a token.
            for i, prompt in enumerate([root + [0x223400, 7, 9], root], 2):
                frame, wire.previous, miss = wire.prepare(prompt)
                if capable:
                    self.assertEqual(frame, f"^{i}:{i-1}:{len(prompt)}:4096:" + server._prompt_csv(prompt[4096:]))
                    self.assertEqual(miss, f"ERR idprefix2 miss {i}")
                else:
                    self.assertEqual(frame, f"@{i}:0:{len(prompt)}:" + server._prompt_csv(prompt))
                    self.assertIsNone(miss)
            # Full extensions and early divergence retain exactly the v1 grammar.
            frame, wire.previous, _ = wire.prepare(root + [3])
            self.assertEqual(frame, "@4:3:4097:3")
            self.assertTrue(wire.prepare(root[:4095] + [8])[0].startswith("@5:0:4096:"))

    def test_branch_retry_only_before_work(self):
        for mode in ("miss", "late", "cancel", "wrong", "restart"):
            e = self.engine()
            wire = e._prompt_wire = server._PromptWire(e.proc, branch=True)
            ids = [5] * 4096
            with mock.patch.object(server.bias_api, "validate_request"), mock.patch.object(server, "refuse_for_split"):
                e.lines.put("DONE 1 4097 1 1 stop 0 0 0")
                list(e.generate(ids + [7], 8, {}, threading.Event()))
                cancel = threading.Event()
                if mode == "restart":
                    e.proc = mock.Mock(stdin=io.StringIO())
                else:
                    if mode == "late":
                        e.lines.put("T 7")
                    if mode=="cancel":
                        get=e.lines.get
                        def cancel_on_miss(*a,**kw):
                            line=get(*a,**kw)
                            cancel.set()
                            return line
                        e.lines.get=cancel_on_miss
                    e.lines.put("ERR idprefix2 miss 2" if mode != "wrong" else "ERR idsuffix1 miss 2")
                e.lines.put("DONE 1 4097 1 1 stop 0 0 0")
                gen = e.generate(ids + [9], 8, {}, cancel)
                if mode in ("wrong", "late"):
                    with self.assertRaises(ValueError):
                        list(gen)
                else:
                    self.assertEqual(list(gen), [])
                lines = e.proc.stdin.getvalue().splitlines()
                if mode == "restart":
                    self.assertEqual(lines, ["GEN 8 " + server._prompt_csv(ids + [9])])
                    continue
                self.assertEqual(lines[1], "GEN 8 ^2:1:4097:4096:9")
                self.assertEqual(len(lines), 3 if mode == "miss" else 2)
                if mode == "miss":
                    self.assertEqual(lines[2], "GEN 8 " + server._prompt_csv(ids + [9]))
                self.assertFalse(wire.previous)

    def test_branch_real_pipe_handshake(self):
        popen = server.subprocess.Popen
        for advertised in ("idsuffix1", "idprefix2", "idsuffix1 idprefix2"):
            script = """import sys
print('READY 8192 stop ' + sys.argv[1], flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if line.startswith('GEN '):
        print('T ' + str(ord(line.split()[-1][0])))
        print('DONE 1 4097 1 1 stop 0 0 0', flush=True)
"""
            with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw:
                                   popen([sys.executable, "-c", script, advertised], **kw)):
                e = server.StrataEngine("strata", [])
            try:
                markers = [list(e.generate([5] * 4096 + [i], 8, {}, threading.Event()))[0] for i in (7, 9)]
                self.assertEqual("".join(map(chr, markers)), {"idsuffix1": "@@", "idprefix2": "55",
                                                              "idsuffix1 idprefix2": "@^"}[advertised])
            finally:
                e.close()

    def test_long_wire_capacity_only_with_a_valid_explicit_advertisement(self):
        cap = "idwirecap1=1048576"
        self.assertEqual(server._PromptWire.negotiated_limit(["idsuffix1", cap], 1048576), 1048576)
        for tags, context in (([], 1048576), ([cap, cap], 1048576), ([cap], 917504),
                              (["idwirecap1=1048577"], 2097152), (["idwirecap1=+1048576"], 1048576),
                              (["idwirecap1=" + "9" * 5000], 1048576), (["idwirecap1=1"], 1048576)):
            self.assertEqual(server._PromptWire.negotiated_limit(tags, context), 524288)

    def test_long_wire_copies_only_the_modified_tail_on_a_real_pipe(self):
        script = """import sys
flags = sys.argv[1]
print('READY 1048576 stop ' + flags, flush=True)
for line in sys.stdin:
    if line.startswith('QUIT'):
        break
    if line.startswith('GEN '):
        payload = line.split(maxsplit=2)[2].strip()
        k = ord(payload[0])
        print('T ' + str(k))
        print('T ' + str(len(payload) & 0xffff))
        print('T ' + str(len(payload) >> 16))
        print('DONE 3 917504 1 1 stop 0 0 0', flush=True)
"""
        popen = server.subprocess.Popen
        prefix = [248319] * 917503
        for tag in ("", " idwirecap1=1048576"):
            with self.subTest(tag=tag), mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw:
                    popen([sys.executable, "-c", script, "idsuffix1 idprefix2" + tag], **kw)):
                e = server.StrataEngine("strata", [])
                try:
                    first = list(e.generate(prefix + [7], 8, {}, threading.Event()))
                    second = list(e.generate(prefix + [9], 8, {}, threading.Event()))
                    size = second[1] + (second[2] << 16)
                    if tag:
                        self.assertEqual(first[0], ord("@"))
                        self.assertEqual(second[0], ord("^"))
                        self.assertEqual(size, len("^2:1:917504:917503:9"))
                    else:
                        self.assertEqual(first[0], ord("2"))
                        self.assertEqual(second[0], ord("2"))
                        self.assertEqual(size, len(server._prompt_csv(prefix + [9])))
                finally:
                    e.close()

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

    def test_complete_command_reuses_the_same_csv_and_retry_snapshot(self):
        wire = server._PromptWire(None, branch=True)
        root = [9] * 4096
        ids = root + [1]
        with mock.patch.object(server, "_prompt_csv", wraps=server._prompt_csv) as csv:
            line, wire.previous, miss = wire.prepare(ids, command="GEN 7 top_k=2")
        self.assertEqual(line, "GEN 7 top_k=2 @1:0:4097:" + ",".join(map(str, ids)) + "\n")
        self.assertIsNone(miss)
        self.assertEqual(csv.call_count, 1)
        self.assertTrue(csv.call_args.kwargs["native"])
        self.assertEqual(csv.call_args.kwargs["prefix"], "GEN 7 top_k=2 @1:0:4097:")
        old = ids.copy()
        line, wire.previous, miss = wire.prepare(root + [7, 8], command="GEN 7")
        self.assertEqual(line, "GEN 7 ^2:1:4098:4096:7,8\n")
        ids[:] = []
        self.assertEqual(miss, "ERR idprefix2 miss 2")
        self.assertEqual(list(memoryview(wire.previous).cast("i")), old[:-1] + [7, 8])
        for values in ([], [True, "002", 3.9], root + [2**40]):
            line, snapshot, err = wire.prepare(values, command="GEN 7")
            self.assertEqual(line, "GEN 7 " + ",".join(str(int(t)) for t in values) + "\n")
            self.assertIsNone(snapshot)
            self.assertIsNone(err)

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
