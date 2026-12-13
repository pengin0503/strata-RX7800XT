"""Offline tests: C++ capture, NumPy training, C++ deployment and rejection paths."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtp_distill as m


class TestDistill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.work = Path(cls.temp.name)
        engine = HERE.parents[1] / "engine"
        cls.fixture = cls.work / "fixture"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I" + str(engine / "include"), str(engine / "tests/mtp_distill_fixture.cpp"),
                        "-o", cls.fixture], check=True)
        cls.path = cls.work / "train.capture"
        subprocess.run([cls.fixture, "write", cls.path], check=True)

    def test_kl_and_runtime(self):
        data = m.Capture(self.path)
        self.assertEqual(data.ids.tolist(), [6, 2, 4])
        self.assertLess(float(data.examples["teacher"].max()), 3)
        out = self.work / "trained.q4"
        start, end = m.train(data, out, epochs=12, lr=.035, batch=11, tile=2)
        self.assertGreater(start, 0.001)
        self.assertLess(end, start * 0.05)
        subprocess.run([self.fixture, "load", out], check=True)
        with self.assertRaises(FileExistsError):
            data.export(out, data.scales)
        raw = bytearray(out.read_bytes())
        bad = self.work / "bad"
        for payload in (raw[:-1], raw + b"x", raw[:19] + b"X" + raw[20:], raw[:-1] + bytes([raw[-1] ^ 1])):
            bad.write_bytes(payload)
            subprocess.run([self.fixture, "reject", bad], check=True)
        for index, value in ((1, 0x7c), (8, 0xf1)):
            payload = raw.copy()
            payload[m.HEADER.size + index] = value
            payload[24:28] = zlib.crc32(payload[m.HEADER.size:]).to_bytes(4, "little")
            bad.write_bytes(payload)
            subprocess.run([self.fixture, "reject", bad], check=True)

    def test_cli_separate_validation(self):
        val = self.work / "validation.cap"
        out = self.work / "cli.q4"
        subprocess.run([self.fixture, "validation", val], check=True)
        run = subprocess.run([sys.executable, HERE / "mtp_distill.py", self.path,
                              "--validation", val, "--out", out, "--epochs", "3", "--lr", ".03"],
                             check=True, capture_output=True, text=True)
        self.assertIn("train=64 validation=64", run.stdout)
        self.assertIn("saved", run.stdout)
        subprocess.run([self.fixture, "load", out], check=True)

    def test_sum_correction_and_gradient(self):
        data = m.Capture(self.path)
        ex = data.examples[:10].copy()
        ex["xq"][:, 0, 2:4] = [0, 0x38]  # stored sum 0.5, but q bytes sum to zero
        f = m.features(ex["xq"], data.base)
        self.assertEqual(f[0, 1, 0], -4.)
        _, grad = m.objective(data.base, data.scales, ex, 1.2, 2, True)
        for i in range(3):
            for b in range(2):
                delta = np.zeros_like(grad)
                delta[i, b] = .0005
                loss = lambda v: m.objective(data.base, v, ex, 1.2, 3)
                fd = (loss(data.scales + delta) - loss(data.scales - delta)) / .001
                self.assertAlmostEqual(float(grad[i, b]), fd, delta=.0001)

    def test_reject_bad_inputs(self):
        raw = self.path.read_bytes()
        bad = self.work / "corrupt"
        for payload in (b"bad", raw[:-1], raw[:30] + b"X" + raw[31:]):
            bad.write_bytes(payload)
            with self.assertRaises(ValueError):
                m.Capture(bad)
        data = m.Capture(self.path)
        out = self.work / "must-not-exist"
        with self.assertRaises(ValueError):
            m.train(data, out, validation=data)
        with self.assertRaisesRegex(ValueError, "no held-out"):
            m.train(data, out, epochs=1, lr=1e-12)
        invalid = data.examples[:2].copy()
        invalid["teacher"][0, 1] = np.nan
        with self.assertRaises(ValueError):
            m.objective(data.base, data.scales, invalid, 1, 1)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
