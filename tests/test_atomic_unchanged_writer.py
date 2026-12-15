import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from atomic_unchanged_writer import atomic_unchanged_writer


class AtomicUnchangedWriterTests(unittest.TestCase):
    def test_identical_never_creates_temp_or_syncs(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'data'
            data = b'a' * (2**20 + 19) + b'b' * 17
            path.write_bytes(data)
            before = path.stat()
            with patch('tempfile.NamedTemporaryFile', side_effect=AssertionError('unneeded temp')), patch('os.fsync', side_effect=AssertionError('unneeded sync')):
                with atomic_unchanged_writer(path, len(data)) as f:
                    self.assertEqual(f.write(memoryview(data)[:2**20+9]), 2**20+9)
                    f.write(data[2**20+9:])
                    f.flush()
                    self.assertEqual(os.fstat(f.fileno()).st_ino, before.st_ino)
            self.assertEqual(path.stat().st_ino, before.st_ino)
            self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
            self.assertEqual(path.read_bytes(), data)

    def test_changed_content_and_size(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'data'
            for old, new in [(b'abcDEF', b'abcXYZ'), (b'abc', b'abcd'), (b'abc', b'ab'), (b'abc', b''), (b'abc', b'xyz')]:
                path.write_bytes(old)
                with atomic_unchanged_writer(path, len(new)) as f:
                    for i in range(0, len(new), 3): f.write(new[i:i+3])
                self.assertEqual(path.read_bytes(), new)
                self.assertEqual(list(Path(td).iterdir()), [path])

    def test_late_mismatch_preserves_prefix(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'data'
            prefix = b'p' * (2**20 + 3)
            path.write_bytes(prefix + b'old')
            with atomic_unchanged_writer(path, len(prefix)+3) as f:
                f.write(prefix)
                f.write(b'new')
            self.assertEqual(path.read_bytes(), prefix+b'new')

    def test_failure_never_publishes_partial_output(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'data'
            path.write_bytes(b'original')
            for data in (b'ori', b'bad'):
                with self.assertRaises(RuntimeError):
                    with atomic_unchanged_writer(path, 8) as f:
                        f.write(data)
                        raise RuntimeError('conversion failed')
                self.assertEqual(path.read_bytes(), b'original')
                self.assertEqual(list(Path(td).iterdir()), [path])
            with self.assertRaises(ValueError):
                with atomic_unchanged_writer(path, 8) as f: f.write(b'bad')
            self.assertEqual(path.read_bytes(), b'original')

    def test_concurrent_replacement_is_not_reported_as_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'data'
            path.write_bytes(b'abc')
            with self.assertRaises(ValueError):
                with atomic_unchanged_writer(path, 3) as f:
                    f.write(b'abc')
                    replacement = path.with_suffix('.new')
                    replacement.write_bytes(b'xyz')
                    os.replace(replacement, path)
            self.assertEqual(path.read_bytes(), b'xyz')

    def test_symlink_is_replaced_not_followed(self):
        with tempfile.TemporaryDirectory() as td:
            target, path = Path(td)/'target', Path(td)/'data'
            target.write_bytes(b'abc')
            path.symlink_to(target)
            with atomic_unchanged_writer(path, 3) as f: f.write(b'abc')
            self.assertFalse(path.is_symlink())
            self.assertEqual(target.read_bytes(), b'abc')
            self.assertEqual(path.read_bytes(), b'abc')


if __name__ == '__main__': unittest.main()
