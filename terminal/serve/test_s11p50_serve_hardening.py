import os
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TERMINAL_DIR = REPO_ROOT / "terminal"
if str(TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(TERMINAL_DIR))

from serve import oomd_pacer, responses  # noqa: E402
from serve.server_parts import chat_api, engines, http_sampling  # noqa: E402
from strata_cli.launch import runner  # noqa: E402


class TestWaveS11P50ServeHardening(unittest.TestCase):
    def test_http_sampling_rejects_extreme_ints_and_non_string_preset(self):
        with self.assertRaises(ValueError):
            http_sampling.check_request_sampling({"seed": 10**30})
        with self.assertRaises(ValueError):
            http_sampling.check_request_sampling({"top_k": -(1 << 64)})
        with self.assertRaises(ValueError):
            http_sampling.clean_shared_defaults({"max_tokens": 1 << 63})
        with self.assertRaises(ValueError):
            http_sampling._parse_sampler_preset({"sampler_preset": [1, 2, 3]})

        # Explicit camelCase samplerPreset must not be overwritten by autotune hint
        req = {
            "samplerPreset": "balanced",
            "rx7800xtAutoTune": {"sampler_preset": "creative"},
        }
        out = http_sampling.apply_rx7800xt_autotune_request_overrides(req, {})
        self.assertNotIn("sampler_preset", out)

    def test_oomd_pacer_breaks_on_consecutive_unreadable_polls(self):
        reads = [None, float("nan"), None, 99.0]
        idx = {"i": 0}
        now_t = {"t": 0.0}

        def fake_read():
            i = idx["i"]
            idx["i"] += 1
            return reads[i] if i < len(reads) else None

        def fake_sleep(dt):
            now_t["t"] += dt

        p = oomd_pacer.Pacer(
            pid=999999,
            read=fake_read,
            limit=50.0,
            say=lambda _msg: None,
            alive=lambda: True,
            kill=lambda _pid, _sig: None,
            sleep=fake_sleep,
            now=lambda: now_t["t"],
        )
        p._pause(60.0, threading.Event())
        self.assertEqual(idx["i"], 3)
        self.assertLess(now_t["t"], oomd_pacer.PAUSE_MAX_S)
        self.assertFalse(p.stopped)

    def test_responses_rejects_huge_int_and_clears_json_text_on_failed(self):
        with self.assertRaises(responses.ResponsesError):
            responses.check_request({"temperature": 10**400})
        with self.assertRaises(responses.ResponsesError):
            responses.check_request({"max_output_tokens": 1 << 63})

        asm = responses.Assembler({}, "glimmer", 10, {}, False)
        asm.json_text.append('{"partial":')
        ev = asm.failed("boom")
        self.assertEqual(ev["type"], "response.failed")
        self.assertEqual(asm.json_text, [])

    def test_engines_profile_shape_validates_strp_header(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "bad_zero.strp")
            with open(p, "wb") as f:
                f.write(b"STRP" + struct.pack("<5I", 1, 0, 8, 0, 0))
            self.assertIsNone(engines.profile_shape(p))

            p2 = os.path.join(td, "bad_overflow.strp")
            with open(p2, "wb") as f:
                f.write(b"STRP" + struct.pack("<5I", 1, 2, 2, 0, 10) + b"\x00" * 40)
            self.assertIsNone(engines.profile_shape(p2))

            p3 = os.path.join(td, "good.strp")
            with open(p3, "wb") as f:
                f.write(b"STRP" + struct.pack("<5I", 1, 4, 8, 0, 2) + b"\x00" * 8)
            self.assertEqual(engines.profile_shape(p3), (4, 8))

    def test_chat_api_collect_handles_empty_and_out_of_order_streams(self):
        # Empty OpenAI stream must not crash with TypeError
        res_oa = chat_api.openai_collect([])
        self.assertEqual(res_oa["choices"][0]["message"]["content"], "")

        # Empty / out-of-order Anthropic stream must not crash
        res_an = chat_api.anthropic_collect([
            ("content_block_delta", {"delta": {"type": "signature_delta", "signature": "abc"}}),
            ("content_block_delta", {"delta": {"type": "text_delta", "text": "orphan"}}),
            ("message_delta", {"delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
        ])
        self.assertEqual(res_an["stop_reason"], "end_turn")
        self.assertEqual(res_an["content"], [])

    def test_runner_vram_oom_not_masked_by_hsa_error(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "engine.log"
            log_path.write_text(
                "HSA_STATUS_ERROR_OUT_OF_RESOURCES: failed to allocate\n"
                "cudaErrorMemoryAllocation: out of memory on GPU 0 (16384 MiB)\n",
                encoding="utf-8",
            )
            cfg_path = Path(td) / "run.json"
            cfg_path.write_text(f'{{"log": "{log_path}"}}', encoding="utf-8")
            result = {"state": "stopped", "error": "server_exited", "engine_exit_code": 1}
            text, nxt = runner.explain_engine_exit(result, cfg_path)
            self.assertNotIn("was not ready yet", nxt)


if __name__ == "__main__":
    unittest.main()
