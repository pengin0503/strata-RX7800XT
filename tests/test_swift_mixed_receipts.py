"""Synthetic protocol transcripts, not physical GPU measurements."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import check_swift_mixed_receipts as check

HIP = "strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)\n"
CUDA = "strata generate: GPU 0: NVIDIA GeForce RTX 3060, compute capability 8.6\n"
PACK = "strata generate: native pack: /models/swift experts (largest blob 0.20 MB), token embedding Q6_K in VRAM (248 MiB, 0.1 s)\n"
INFO = "INFO logit_bias=1 context=40960 kv=int8 kv_resident=0 experts=10240 spec=2 mtp_max=1 lookup=0 prefill_cap=1024 prefill_stages=1 engine=current\n"
START = "strata serve: mixed split: front stage started (PID 29, /build cuda/strata): layers 0-13 there, 14-... here\n"
TAIL = "strata mixed split: role=hip-tail arch=gfx1101 layers=[14,40) chunk=1024 context=40960\n"
FRONT = "strata mixed split: role=cuda-prefix arch=sm_86 layers=[0,14) chunk=1024 context=40960\n"
HOST_HAND = "strata serve: mixed split: shared hand-off memory 64.6 MiB (8 window rows, 1024 prompt rows), the front stage has it\n"
FRONT_HAND = HOST_HAND.replace("the front stage has it", "attached")
HOST_READY = "strata serve: mixed split: the front stage is ready\n"
WORKER_READY = "strata serve: front stage: layers 0-13 ready, serving the link\n"
COMMIT = "strata mixed split: committed serial Swift T=1 front + tail\n"
READY = "READY 40960 stop hold holdb\n"
DONE = "DONE 3 1025 100.0 30.0 length 0 0 0 0 0 0 0 0.0 1025 0 chunk=1024 experts_streamed=9 prefill_expert_bytes=0\n"
HOST = HIP + PACK + START + HOST_HAND + TAIL + INFO + HOST_READY + READY + COMMIT + DONE
WORKER = CUDA + PACK + FRONT_HAND + FRONT + INFO + WORKER_READY
CONTROL = HIP + PACK + INFO + READY + DONE.replace("100.0 30.0", "200.0 40.0")


class MixedReceipt(unittest.TestCase):
    def parse(self, control=CONTROL, mixed=HOST, worker=WORKER, **kwargs):
        return check.inspect(control, mixed, worker, cut=14, chunk=1024, context=40960,
                             prompt_tokens=1025, max_new=3, **kwargs)

    def test_both_real_routes_and_protocol_contract(self):
        r = self.parse()
        self.assertEqual(r["status"], "route checked; not physical qualification")
        self.assertEqual(r["layout"], {"prefill_row_bytes": 32768, "verify_row_bytes": 40976,
                        "physical_pinned_bytes": 67780608, "pinned_bytes_per_process": 67780608,
                        "pools_vram": False})
        self.assertEqual(r["mixed"]["decode_tok_s"], 100)
        self.assertEqual(r["control"]["decode_tok_s"], 75)
        self.assertIsNone(r["comparison"])
        self.assertIsNone(r["output_ids_sha256"])
        self.assertEqual(self.parse(mixed=HOST+WORKER, worker=None), r)

    def test_wrong_route_missing_or_ambiguous_mixed_signals_block(self):
        for old, replacement in (
            (COMMIT, ""), (COMMIT, COMMIT*2), (START, START.replace("0-13", "0-14")),
            (TAIL, TAIL.replace("context=40960", "context=40959")),
            (HOST_READY, ""), (HIP, HIP.replace("gfx1101", "gfx1100")),
            (HOST_HAND, HOST_HAND.replace("64.6 MiB", "64.7 MiB")),
            (HOST_HAND, HOST_HAND.replace("8 window", "7 window")),
            (DONE, DONE.replace("length", "nonfinite")),
            (DONE, DONE.replace("length", "stop")),
            (DONE, DONE.replace("30.0", "nan")),
            (DONE, DONE.replace("0.0 1025", "0.1 1025")),
            (DONE, DONE.replace("expert_bytes=0", "expert_bytes=1")),
            (DONE, DONE.replace("chunk=1024", "chunk=512")),
            (DONE, DONE.replace("length 0 0 0", "length 1 2 0")),
            (DONE, DONE.replace("length 0 0 0", "length 0 0 1")),
            (DONE, DONE*2),
        ):
            with self.subTest(old=old, replacement=replacement), self.assertRaises(check.ReceiptError):
                self.parse(mixed=HOST.replace(old, replacement))
        for extra in ("ERR mixed split: timeout\n", "strata mixed split: falling back to solo\n",
                      "strata generate: mixed split: two local stages on one GPU (split at layer 14)\n",
                      "strata serve: front stage: the link ended: timeout\n"):
            with self.subTest(extra=extra), self.assertRaises(check.ReceiptError):
                self.parse(mixed=HOST+extra)
        with self.assertRaises(check.ReceiptError):
            self.parse(mixed=HOST + WORKER.replace(CUDA, HIP), worker=None)
        with self.assertRaises(check.ReceiptError):
            self.parse(worker=WORKER.replace(FRONT, FRONT.replace("chunk=1024", "chunk=2048")))
        with self.assertRaises(check.ReceiptError):
            self.parse(control=CONTROL.replace(PACK, PACK.replace("/models/swift ", "/models/another ")))
        with self.assertRaises(check.ReceiptError):
            self.parse(mixed=HOST.replace(READY, COMMIT + READY).replace(COMMIT + DONE, DONE))

    def test_matching_ids_gate_relative_comparison(self):
        prompt = [7]*1025
        out = [200, 209, 241]
        self.assertIsNotNone(self.parse(control_ids=out, mixed_ids=out)["output_ids_sha256"])
        r = self.parse(control_ids=out, mixed_ids=out, control_prompt=prompt, mixed_prompt=prompt)
        self.assertAlmostEqual(r["comparison"]["decode_latency_ratio"], .75)
        self.assertAlmostEqual(r["comparison"]["prompt_latency_ratio"], .5)
        self.assertAlmostEqual(r["comparison"]["reported_prompt_plus_decode_ratio"], 130/240)
        self.assertIsNone(self.parse(control_ids=out, mixed_ids=out)["comparison"])
        for right in ([1, 2, 3], [200, 209], [200, 209, 248046], [200, 209, 248320], None):
            with self.subTest(right=right), self.assertRaises(check.ReceiptError):
                self.parse(control_ids=out, mixed_ids=right)
        with self.assertRaises(check.ReceiptError):
            self.parse(control_prompt=prompt, mixed_prompt=[8]*1025)

    def test_native_T_stdout_and_optional_file_must_agree(self):
        def trace(log, last=241):
            return log.replace(DONE, f"T 200\nT 209\nT {last}\n" + DONE).replace(
                DONE.replace("100.0 30.0", "200.0 40.0"), f"T 200\nT 209\nT {last}\n" +
                DONE.replace("100.0 30.0", "200.0 40.0"))
        control, mixed = trace(CONTROL), trace(HOST)
        self.assertIsNotNone(self.parse(control=control, mixed=mixed)["output_ids_sha256"])
        with self.assertRaises(check.ReceiptError):
            self.parse(control=control, mixed=trace(HOST, 242))
        with self.assertRaises(check.ReceiptError):
            self.parse(control=control, mixed=mixed, control_ids=[1,2,3], mixed_ids=[1,2,3])

    def test_cli_consumes_files_and_returns_nonzero_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"solo").write_text(CONTROL)
            (p/"dual").write_text(HOST + WORKER)
            (p/"a.ids").write_text("200,209,241\n")
            (p/"b.ids").write_text("200 209 241\n")
            cmd = ["--control-log", str(p/"solo"), "--mixed-log", str(p/"dual"),
                   "--cut", "14", "--chunk", "1024", "--context", "40960",
                   "--prompt-tokens", "1025", "--max-new", "3", "--control-ids", str(p/"a.ids"),
                   "--mixed-ids", str(p/"b.ids")]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(check.main(cmd), 0)
            self.assertIsNotNone(json.loads(out.getvalue())["output_ids_sha256"])
            for bad in ("200,-1,241\n", "200,209,,241\n", "200,209,241,\n"):
                (p/"b.ids").write_text(bad)
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(check.main(cmd), 4)


if __name__ == "__main__":
    unittest.main()
