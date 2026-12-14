import builtins
import pathlib
import statistics
import struct
import tempfile
import time
from unittest import mock

from strata_control import drafting, retired

def st(text):
    data = text.encode()
    return struct.pack("<Q", len(data)) + data

fields = [
    st("general.architecture") + struct.pack("<I", 8) + st("qwen4exp"),
    st("general.name") + struct.pack("<I", 8) + st("fixture"),
    st("qwen4exp.block_count") + struct.pack("<II", 4, 48),
    st("qwen4exp.embedding_length") + struct.pack("<II", 4, 2560),
    st("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 248320),
]
open_file = builtins.open
requests = []

class Counter:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.stream.close()

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def read(self, size=-1):
        out = self.stream.read(size)
        requests.append(len(out))
        return out

with tempfile.TemporaryDirectory(prefix="gguf-hint-probe-") as d:
    path = pathlib.Path(d) / "local.gguf"
    with path.open("wb") as stream:
        stream.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields)) + b"".join(fields))
        stream.truncate(16 << 20)
    def proc_read():
        return int(pathlib.Path("/proc/self/io").read_text().splitlines()[0].split()[1])

    for probe, expected in [(retired.gguf_arch, "qwen4exp"), (drafting.gguf_facts, {"arch": "qwen4exp", "layers": 48, "hidden": 2560, "vocab": 248320})]:
        assert probe(path) == expected
        requests.clear()
        with mock.patch("builtins.open", lambda *a, **k: Counter(open_file(*a, **k))):
            assert probe(path) == expected
        n = 200
        zero = proc_read()
        overhead = proc_read() - zero
        start = proc_read()
        for _ in range(n):
            assert probe(path) == expected
        process_read = (proc_read() - start - overhead) / n
        measures = []
        for _ in range(11):
            start = time.perf_counter_ns()
            for __ in range(n):
                assert probe(path) == expected
            measures.append((time.perf_counter_ns() - start) / (n * 1000))
        print(probe.__name__, sum(requests), f"{process_read:.0f}", f"{statistics.median(measures):.2f}", sep="\t")
