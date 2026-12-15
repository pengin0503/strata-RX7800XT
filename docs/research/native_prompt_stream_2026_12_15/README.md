# Native long prompt: remove text staging before prefill

`--tokens-file`, `--spec-oracle`, and `--spec-follow` now feed the same bounded
64 KiB decoder. The CLI before this change materialized the whole delimited
text and its growing string allocation before it built the token vector.
The decoder retains the vector but no full source string, even if an ID
contains a long sequence of leading zeros. Inline `--tokens` and the server
wire protocol are unchanged. Invalid/overflowing IDs and I/O failures leave
no partial ID list. Files with NUL bytes are rejected, including oracle/follow
files that previously could stop parsing at the first NUL.

Warm Linux CPU process, GCC `-O3`, alternating AB/BA 12 times, per sample
all IDs checked. Median wall includes file open, read and parse, not loading
weights, tokenization, TTFT, model execution, disk cold I/O or GPU prefill.
`VmHWM` is process peak, not model RAM.

| IDs | Input bytes | Old → bounded parser | Old → bounded peak RSS |
|---|---:|---:|---:|
| 8,192 | 53,680 | 0.404 → 0.229 ms | 1,900 → 1,828 KiB |
| 32,768 | 214,712 | 1.433 → 0.897 ms | 2,176 → 2,152 KiB |
| 1,048,576 | 6,870,850 | 39.907 → 24.762 ms | 16,600 → 10,088 KiB |

The 1,048,576-ID file is a parser stress case, **not** evidence the native
model can prefill that many IDs or generate beyond its context. A full
context run must reserve output headroom within the declared model context.

Reproduce from the repository root on Linux:

```sh
g++ -O3 -std=c++17 -Iengine/include \
  docs/research/native_prompt_stream_2026_12_15/probe.cpp -o /tmp/strata-prompt-probe
python3 - <<'PY'
import statistics
import subprocess
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as d:
    for n in (8192, 32768, 1048576):
        path = Path(d) / "prompt.ids"
        with path.open("w") as f:
            for i in range(0, n, 2048):
                f.write(",".join(str(j * 104729 % 248320) for j in range(i, min(n, i + 2048))) + "\n")
        with path.open("rb") as f:
            while f.read(65536):
                pass
        samples = {"old": [], "new": []}
        for order in (("old", "new"), ("new", "old")) * 6:
            for arm in order:
                out = subprocess.check_output(["/tmp/strata-prompt-probe", arm, path, str(n)], text=True)
                samples[arm].append(tuple(map(float, out.split())))
        print(n, path.stat().st_size,
              {arm: tuple(map(statistics.median, zip(*s))) for arm, s in samples.items()})
PY
```
