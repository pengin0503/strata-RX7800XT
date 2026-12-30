"""Exercise reference replay with a tiny Strata-compatible subprocess."""
import tempfile
import unittest
from pathlib import Path

if __package__:
    from . import quality_advisor as qa
else:
    import quality_advisor as qa


class AdvisorTest(unittest.TestCase):
    def test_replay_aligns_answers_and_ignores_prompt_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "fixture"
            binary.write_text("""#!/usr/bin/env python3
import os, struct, sys
from pathlib import Path
args = sys.argv
ids = Path(args[args.index('--tokens-file')+1]).read_text().split()
print('prompt  :', *ids)
if '--spec-follow' in args:
    assert ids == ['0', '0']
    answer = Path(args[args.index('--spec-follow')+1]).read_text().split()
    print('output  :', *answer)
    print('speculation  3 rounds of 2, drafts accepted 0 of 2 (0.000), 1.00 tokens per round')
    print('follow  0 of 3 emitted tokens differ from the argmax')
    with open(os.environ['STRATA_LOGITS_DUMP'], 'wb') as f:
        for i, row in enumerate([(0,1), (1,0), (0,1)]):
            f.write(struct.pack('<4iq2f', 0x53474f4c, 1 if not i else 2, 2, i, 1+i, *row))
            if i:
                f.write(struct.pack('<2f', 100, -100))  # rejected suffix
elif '--dump-logits' not in args:
    print('output  : 1 0 1')
else:
    assert ids == ['0', '0', '1', '0']
    print('output  : 1')
    # Very large prompt-only drift, small answer-only drift.
    delta = 0.04 if '--other' in args else 0.
    data = struct.pack('<ii8f', 2, 4, 100*delta, 0, delta, 1, 1, 0, 0, 1)
    Path(args[args.index('--dump-logits')+1]).write_bytes(data)
""")
            binary.chmod(0o700)
            config = dict(prompts={"ja": [0, 0]}, reference=[], candidates={"b": ["--other"], "native": ["--spec", "2"]},
                          performance={"b": dict(decode_tps=10, peak_vram_mib=50),
                                       "native": dict(decode_tps=9, peak_vram_mib=50)})
            from unittest.mock import patch
            writes = []
            original = Path.write_text
            def track(path, text, *a, **kw):
                writes.append(text)
                return original(path, text, *a, **kw)
            with patch.object(Path, "write_text", track):
                report = qa.run(binary, config, tokens=3, repeats=2, scratch=Path(tmp))
            self.assertEqual(writes.count("0 0"), 1)
            self.assertEqual(writes.count("0 0 1 0"), 1)
            self.assertEqual(report["noise"]["kl_mean"], 0)
            self.assertEqual(report["cases"]["ja"]["anchor_mismatches"], [])
            self.assertEqual(report["quality_frontier"], ["native"])
            self.assertEqual(report["performance_frontier"], ["b", "native"])
            result = report["candidates"]["b"]["kl_mean"]
            self.assertTrue(0 < result["mean"] < 0.001)
            self.assertIsNone(result["delta_ci95"])
            self.assertEqual(result["status"], "INCONCLUSIVE")
            self.assertEqual(list(Path(tmp).iterdir()), [binary])

    def test_paired_noise_and_pareto(self):
        control = [[x, x] for x in range(6)]
        same = qa.diagnose(control, control)
        self.assertEqual(same["status"], "WITHIN_NOISE")
        higher = qa.diagnose([[x+1, x+1] for x in range(6)], control)
        self.assertEqual(higher["status"], "DETECTABLE")
        self.assertEqual(tuple(higher["delta_ci95"]), (1., 1.))
        self.assertEqual(qa.frontier({"a": (1, 2), "b": (2, 2), "c": (3, 1),
                                      "tie": (1, 2)}), ["a", "c", "tie"])

    def test_bad_history_is_not_evidence(self):
        for raw in ("prompt  : 1\noutput  : 2", "prompt  : 0\noutput  :",
                    "prompt  : 0\noutput  : 1\noutput  : 2"):
            with self.assertRaises(ValueError):
                qa.summary(raw, [0], 1)

    def test_long_dense_reference_does_not_pin_the_discarded_prefix(self):
        import math
        import struct
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "logits"
            prompt_rows, vocab, answers = 1025, 1024, 2
            prefix_bytes = (prompt_rows - 1) * vocab * 4
            full = struct.pack("<ii", vocab, prompt_rows - 1 + answers)
            tail = struct.pack("<" + "f" * vocab, *range(vocab)) * answers
            path.write_bytes(full + bytes(prefix_bytes) + tail)
            # Exercise the real replay orchestration, intercept only engine I/O.
            c = qa._answer_dump(path, prompt_rows, answers)
            def fake_run(cmd, **kwargs):
                ids = Path(cmd[cmd.index('--tokens-file')+1]).read_text()
                count = int(cmd[cmd.index('--max-new')+1])
                if '--dump-logits' in cmd:
                    Path(cmd[cmd.index('--dump-logits')+1]).write_bytes(path.read_bytes())
                from types import SimpleNamespace
                return SimpleNamespace(stdout=f"prompt  : {ids}\noutput  : " + " ".join([str(vocab-1)]*count))
            real_compare = qa.gate.compare_dumps
            def check_anchor(*a, **kw):
                anchor = a[2]
                self.assertEqual(bytes(anchor.raw_bytes), tail)
                self.assertEqual(tuple(anchor.values), tuple(c.values))
                self.assertLessEqual(len(anchor.raw_bytes.obj), len(tail) + 8)
                return real_compare(*a, **kw)
            with patch.object(qa.subprocess, 'run', side_effect=fake_run), patch.object(
                    qa.gate, 'compare_dumps', side_effect=check_anchor):
                report = qa._case(path, {'reference': [], 'candidate': []}, [0]*prompt_rows,
                                  answers, 1, Path(tmp), 3)
            self.assertEqual(report['anchor_mismatches'], [])
            # Discarding a prefix must not hide bad logits in it.
            with path.open('r+b') as f:
                f.seek(8); f.write(struct.pack('<f', math.nan))
            with self.assertRaisesRegex(ValueError, 'Non-finite prompt logits'):
                qa._answer_dump(path, prompt_rows, answers)
