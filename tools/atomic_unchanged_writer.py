"""Atomic binary output, without rewriting an identical existing file."""
from contextlib import contextmanager
import os
from pathlib import Path
import stat
import tempfile

_CHUNK = 1 << 20


def _stamp(st):
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class _Writer:
    def __init__(self, path, size):
        self.path = path
        self.size = size
        self.pos = 0
        self.old = self.tmp = None
        self.identity = None

    def open(self):
        try:
            st = self.path.lstat()
        except FileNotFoundError:
            return
        if stat.S_ISREG(st.st_mode) and st.st_size == self.size:
            self.old = self.path.open('rb')
            self.identity = _stamp(st)
            self.check_old()

    def check_old(self):
        if self.old is not None:
            if (_stamp(os.fstat(self.old.fileno())) != self.identity or
                    _stamp(self.path.lstat()) != self.identity):
                raise ValueError('existing output changed during comparison')

    def materialize(self):
        if self.tmp is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.NamedTemporaryFile(mode='wb', dir=self.path.parent,
                                                prefix=f'.{self.path.name}.', suffix='.tmp', delete=False)
        if self.old is not None:
            self.check_old()
            self.old.seek(0)
            remaining = self.pos
            while remaining:
                data = self.old.read(min(remaining, _CHUNK))
                if not data:
                    raise ValueError('existing output truncated during comparison')
                self.tmp.write(data)
                remaining -= len(data)
            self.check_old()

    def write(self, data):
        data = memoryview(data).cast('B')
        n = len(data)
        if self.pos + n > self.size:
            raise ValueError('output exceeds expected size')
        for start in range(0, n, _CHUNK):
            chunk = data[start:start + _CHUNK]
            if self.tmp is None and self.old is not None:
                if self.old.read(len(chunk)) == chunk:
                    self.pos += len(chunk)
                    continue
            self.materialize()
            self.tmp.write(chunk)
            self.pos += len(chunk)
        return n

    def flush(self):
        if self.tmp is not None:
            self.tmp.flush()

    def fileno(self):
        if self.tmp is None and self.old is None:
            self.materialize()
        return (self.tmp if self.tmp is not None else self.old).fileno()

    def finish(self):
        if self.pos != self.size:
            raise ValueError('output shorter than expected size')
        self.check_old()
        if self.old is not None and self.tmp is None:
            return  # identical: no temporary file, write, fsync or replace
        self.materialize()
        self.tmp.flush()
        os.fsync(self.tmp.fileno())
        self.tmp.close()
        self.check_old()
        if self.old is not None:
            self.old.close()
            self.old = None
        os.replace(self.tmp.name, self.path)

    def close(self):
        if self.old is not None:
            self.old.close()
        if self.tmp is not None:
            self.tmp.close()
            Path(self.tmp.name).unlink(missing_ok=True)


@contextmanager
def atomic_unchanged_writer(path, expected_size):
    """Write exactly expected_size bytes; compare first, stage only on mismatch.

    The caller must serialize writers to the same destination, as with the
    original atomic replacement. Identity checks reject observed concurrent
    mutations. Comparison and matched-prefix replay use <= 1 MiB chunks.
    """
    if expected_size < 0:
        raise ValueError('negative output size')
    writer = _Writer(Path(path), expected_size)
    try:
        writer.open()
        yield writer
        writer.finish()
    finally:
        writer.close()
