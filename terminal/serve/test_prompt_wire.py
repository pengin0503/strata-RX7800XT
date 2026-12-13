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
