"""The serving Needle gate must not rewrite full LOGS verifier windows."""
import hashlib
import pathlib
import struct
import tempfile
import unittest
from unittest.mock import patch

from tools import swift_transfer as transfer


def window(seq, pos, *rows):
    return (struct.pack("<4iq", 0x53474F4C, len(rows), 2, seq, pos)
            + struct.pack("<" + "f" * (2 * len(rows)), *(x for row in rows for x in row)))


class SwiftTransferReceipts(unittest.TestCase):
    def test_scans_one_request_directly_without_tempfile(self):
        raw = (window(0, 0, [0, 1]) + window(1, 32767, [2, 1])
               + window(2, 32768, [2, 4], [7, 3], [99, 999])
               + window(3, 32770, [1, 2])
               + window(4, 34, [0, 0]))
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "raw"
            path.write_bytes(raw)
            with patch.object(transfer, "VOCAB", 2), patch.object(
                tempfile, "TemporaryDirectory", side_effect=AssertionError("verification must not copy")
            ):
                rows = list(transfer.needle_rows(path, {"accepted": 1, "offered": 2}, [0, 1, 0, 1], 3))
            self.assertEqual([list(r) for r in rows], [[2, 1], [2, 4], [7, 3], [1, 2]])

    def test_bounded_exact_hash_retains_original_headers_and_rejected_rows(self):
        warm = window(0, 0, [0, 1])
        request = window(1, 32767, [2, 1]) + window(2, 32768, [1, 2], [7, 3])
        later = window(3, 34, [0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "raw"
            path.write_bytes(warm + request + later)
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                rows = list(transfer.committed_stream(
                    stream, 32767, 2, 2, {"accepted": 0, "offered": 1, "rounds": 2, "width": 3},
                    digest=digest, start=len(warm), stop=len(warm) + len(request), first_seq=1))
            self.assertEqual([list(r) for r in rows], [[2, 1], [1, 2]])
            self.assertEqual(digest.hexdigest(), hashlib.sha256(request).hexdigest())

    def test_truncated_rejected_rows_and_invalid_warmup_are_not_ignored(self):
        good = (window(0, 0, [0, 1]) + window(1, 32767, [2, 1])
                + window(2, 32768, [2, 4], [7, 3]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(transfer, "VOCAB", 2):
            path = pathlib.Path(tmp) / "raw"
            for data in (good[:-1], window(0, 1, [0, 1]) + good[32:],
                         good[:32] + window(2, 32767, [2, 1]) + good[64:]):
                with self.subTest(size=len(data)):
                    path.write_bytes(data)
                    with self.assertRaises(ValueError):
                        list(transfer.needle_rows(path, {"accepted": 0, "offered": 1}, [0, 1], 3))

    def test_mismatch_in_final_counters(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(transfer, "VOCAB", 2):
            path = pathlib.Path(tmp) / "raw"
            path.write_bytes(window(0, 32767, [1, 0]) + window(1, 32768, [0, 1], [8, 0]))
            with self.assertRaises(ValueError):
                list(transfer.needle_rows(path, {"accepted": 0, "offered": 0}, [0, 1], 3))
