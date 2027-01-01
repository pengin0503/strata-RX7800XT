"""Native Swift long suite: synthetic GGUF headers and a real child, no GPU."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import bench_swift_long as suite
from tools import test_bench_swift_q4lite as fixtures

# Native stdout and STRATA_SPEC_TRACE. Quality windows are single rows;
# three-row timed bursts cross 1K boundaries and over-accept at max-new.
ENGINE = r'''#!/usr/bin/env python3
import os, struct, sys
from pathlib import Path

def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]

prompt = Path(arg('--tokens-file')).read_text().replace(',', ' ').split()
n = int(arg('--max-new'))
quality = os.environ.get('STRATA_LOGITS_DUMP')
trace = os.environ.get('STRATA_SPEC_TRACE')
assert '--stop-eos' in sys.argv and '--greedy' in sys.argv
assert int(arg('--max-context')) >= len(prompt) + n
assert not (trace and quality)
print('strata generate: native pack:', arg('--pack'), 'experts (largest blob 0.12 MB), token embedding Q6_K in VRAM (500 MiB, 0.1 s)', file=sys.stderr)
print('strata generate: PLE on, table 4 rows of', arg('--ple-gguf'), file=sys.stderr)
print('strata mtp: draft head over 95324 tokens (1.1 MiB)', file=sys.stderr)
if quality:
    assert n == 8
    with open(quality, 'wb') as stream:
        for i in range(n):
            stream.write(struct.pack('<4iq', 0x53474F4C, 1, 248320, i, len(prompt) - 1 + i))
            stream.write(bytes(248320 * 4))
treatment = os.environ['STRATA_VERIFY_FUSED_GUARD'] == '1'
rounds, drafts, emitted = 1, 0, 1
ms = 2 if treatment and prompt[0] == '1' else 1
lines = []
histogram = [1, 0, 0, 0, 0]
while emitted < n:
    width = 1 if quality else min(3, n - emitted + 1)
    emitted += width
    drafts += width - 1
    histogram[width - 1] += 1
    rounds += 1
    duration = 0.004 if treatment and trace and emitted > 1024 else 0.003
    # Same first-bin total: 341 x 3 us vs 170 x 2 + 170 x 4 + 3 us.
    # Accumulating binary floats in order used to flag a false slowdown.
    if treatment and trace and emitted < 1024:
        duration = 0.002 if emitted <= 511 else 0.004
    ms += duration
    lines.append(f'{width} {width-1} 0 {duration:.3f} 0.8 0.5 0.0 0.0\n')
if trace:
    Path(trace).write_text(''.join(lines))
print('prompt  :', *prompt)
print('output  :', *(str(i % 23) for i in range(n)))
ratio = 1.0 if drafts else 0.0
print(f'speculation  {rounds} rounds of 5, drafts accepted {drafts} of {drafts} ({ratio:.3f}), {emitted/rounds:.2f} tokens per round')
if arg('--suffix-draft') != '0':
    print('suffix drafts 0 windows, drafts accepted 0 of 0')
print('accepted per round', *(f'{i}:{v}' for i, v in enumerate(histogram)))
print('resident RAM  1 GiB, 0 blob reads from the file')
print('expert tiers  decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files')
print('prefill expert file bytes: 0')
print(f'decode  {n} tokens in {ms:.1f} ms  ->  {n*1000/ms:.2f} tok/s')
print(f'prefill  {len(prompt)-1} tokens in 1.0 ms  ->  {(len(prompt)-1)*1000}.00 tok/s  (time to first token 1.6 ms)')
'''


# Real subprocess; synthetic shape/counters, never physical GPU evidence.
MODE_ENGINE = ENGINE.replace(
    "print('strata mtp: draft head over 95324 tokens (1.1 MiB)', file=sys.stderr)",
    """plain = '--mtp' not in sys.argv
assert not any(k in os.environ for k in ('STRATA_SPEC_T_CYCLE', 'STRATA_SPEC_COST'))
assert int(arg('--lookup-max-t')) == 0
assert arg('--adapt-swaps') == '0' and arg('--adapt-every') == '0'
assert '--no-prefill-borrow' in sys.argv
if plain:
    assert arg('--spec') == '5' and arg('--mtp-max-t') == '1' and arg('--suffix-draft') == '0'
    assert '--mtp-draft-vocab' not in sys.argv
else:
    assert arg('--spec') == '3' and arg('--suffix-draft') == '3'
    print('strata mtp: draft head over 95324 tokens (1.1 MiB)', file=sys.stderr)
slots = int(arg('--expert-cache'))
print(f'strata generate: expert cache {slots} slots, 4.00 GiB of VRAM; policy is', file=sys.stderr)
print(f'strata generate: pre-filled {slots} of {slots} slots from the profile in 1.0 s (4000 MB/s); slot 0 verified', file=sys.stderr)
print(f'strata generate: resident RAM mode: 6.00 GiB of experts in RAM (page-locked), {slots} in the GPU cache; adaptive swaps off', file=sys.stderr)
print('strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)', file=sys.stderr)
print(f'strata generate: prefill {len(prompt)-1} tokens in {1} chunks, 1.0 ms ({(len(prompt)-1)*1000}.0 tok/s); experts fake', file=sys.stderr)
""").replace(
    "treatment = os.environ['STRATA_VERIFY_FUSED_GUARD'] == '1'", "treatment = not plain"
).replace(
    "width = 1 if quality else min(3, n - emitted + 1)",
    "width = 1 if plain or quality else min(3, n - emitted + 1)"
)



_REAL_SUBPROCESS_RUN = subprocess.run
_REAL_PERF_COUNTER = time.perf_counter
_VIRTUAL_CLOCK_OFFSET = 0.0
_ENGINE_CODE_CACHE: dict[str, object] = {}


def _virtual_perf_counter():
    return _REAL_PERF_COUNTER() + _VIRTUAL_CLOCK_OFFSET


def _run_python_script_inprocess(cmd, *, capture_output=False, stdout=None, stderr=None,
                                 text=False, encoding=None, env=None, check=False, **kwargs):
    exe = cmd[0] if isinstance(cmd, (list, tuple)) and cmd else None
    if exe and os.path.isfile(exe) and os.access(exe, os.X_OK):
        try:
            with open(exe, "rb") as f:
                head = f.read(32)
        except OSError:
            head = b""
        if head.startswith(b"#!/usr/bin/env python3"):
            global _VIRTUAL_CLOCK_OFFSET
            _VIRTUAL_CLOCK_OFFSET += 0.05
            src = Path(exe).read_text(encoding="utf-8")
            code = _ENGINE_CODE_CACHE.get(src)
            if code is None:
                code = compile(src, str(exe), "exec")
                _ENGINE_CODE_CACHE[src] = code
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            old_argv = sys.argv
            old_env = os.environ.copy()
            rc = 0
            try:
                sys.argv = [str(x) for x in cmd]
                if env is not None:
                    os.environ.clear()
                    os.environ.update(env)
                with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                    try:
                        exec(code, {"__name__": "__main__", "__file__": str(exe)})
                    except SystemExit as exc:
                        if exc.code is None:
                            rc = 0
                        elif isinstance(exc.code, int):
                            rc = exc.code
                        else:
                            err_buf.write(str(exc.code) + "\n")
                            rc = 1
                    except Exception:
                        import traceback
                        traceback.print_exc(file=err_buf)
                        rc = 1
            finally:
                sys.argv = old_argv
                os.environ.clear()
                os.environ.update(old_env)
            out_str = out_buf.getvalue()
            err_str = err_buf.getvalue()
            as_text = bool(text or encoding)
            enc = encoding or "utf-8"
            out_val = None
            err_val = None
            if stderr == subprocess.STDOUT:
                out_str = out_str + err_str
                err_str = ""
            if capture_output or stdout == subprocess.PIPE:
                out_val = out_str if as_text else out_str.encode(enc)
            elif stdout is None:
                sys.stdout.write(out_str)
            elif hasattr(stdout, "write"):
                stdout.write(out_str if "b" not in getattr(stdout, "mode", "") else out_str.encode(enc))
                stdout.flush()
            if stderr != subprocess.STDOUT:
                if capture_output or stderr == subprocess.PIPE:
                    err_val = err_str if as_text else err_str.encode(enc)
                elif stderr is None:
                    sys.stderr.write(err_str)
                elif hasattr(stderr, "write"):
                    stderr.write(err_str if "b" not in getattr(stderr, "mode", "") else err_str.encode(enc))
                    stderr.flush()
            res = subprocess.CompletedProcess(cmd, rc, out_val, err_val)
            if check and rc != 0:
                raise subprocess.CalledProcessError(rc, cmd, output=out_val, stderr=err_val)
            return res
    return _REAL_SUBPROCESS_RUN(cmd, capture_output=capture_output, stdout=stdout, stderr=stderr,
                                text=text, encoding=encoding, env=env, check=check, **kwargs)


def _invoke_suite_main_inprocess(argv, *, text=True, check=False):
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        try:
            rc = suite.main(list(argv))
        except SystemExit as exc:
            rc = 0 if exc.code is None else (exc.code if isinstance(exc.code, int) else 1)
    out_val = out_buf.getvalue() if text else out_buf.getvalue().encode("utf-8")
    err_val = err_buf.getvalue() if text else err_buf.getvalue().encode("utf-8")
    res = subprocess.CompletedProcess([sys.executable, "-B", suite.__file__, *argv], rc, out_val, err_val)
    if check and rc != 0:
        raise subprocess.CalledProcessError(rc, res.args, output=out_val, stderr=err_val)
    return res


class SwiftLong(fixtures.SwiftFiles):
    def test_standalone_prefill_and_forced_hit_arms_are_not_advertised(self):
        for arm in ("qsa-score-slab", "qsa-pair-reload", "kv-paged-prefill", "ple-compact-plan", "mtp-lookup-handoff"):
            self.assertNotIn(arm, suite.ARMS)
        self.assertNotIn("pf-draft-rows", suite.ARMS)
        self.assertNotIn("pf-draft-hc-view", suite.ARMS)
        for arm in ("gdn-commit-factors", "mmvf-tile2", "mmvf-index-kq", "qsa-wave-rank", "fetch-rebase"):
            self.assertIn(arm, suite.ARMS)

    def setUp(self):
        super().setUp()
        p = self.paths
        p["binary"].write_text(ENGINE)
        p["ja"] = p.pop("tokens")
        p["code"] = p["ja"].with_name("code.ids")
        p["code"].write_text("3 2 1")
        p["long"] = p["ja"].with_name("long.ids")
        p["long"].write_text("2 " * 32763 + "248045 74455 198 248068 198")
        p["vocab"].write_bytes(struct.pack("<95324i", *range(95324)))
        # Give the tiny fixture Qwen4's output shape. No real weights.
        native = p["native"]
        data = bytearray(native.read_bytes())
        struct.pack_into("<Q", data, data.index(b"output.weight") + len(b"output.weight") + 12, 248320)
        native.write_bytes(data)
        index = p["pack"] / "index.txt"
        index.write_text(index.read_text().replace(" 1024 4 ", " 1024 248320 "))
        for name in ("experts.bin.src.json", "conversions.json"):
            path = p["pack"] / name
            obj = json.loads(path.read_text())
            obj["source_sha256"] = [hashlib.sha256(data).hexdigest()]
            if "index_sha256" in obj:
                obj["index_sha256"] = hashlib.sha256(index.read_bytes()).hexdigest()
            path.write_text(json.dumps(obj))
        self.args = [arg for k, v in p.items() for arg in ("--" + k, str(v))]
        self.args += ["--arm", "guard"]
        _ep = patch.object(suite.bench.subprocess, "run", side_effect=_run_python_script_inprocess)
        _ep.start()
        self.addCleanup(_ep.stop)
        _tp = patch.object(suite.bench.time, "perf_counter", side_effect=_virtual_perf_counter)
        _tp.start()
        self.addCleanup(_tp.stop)
        # These tests run a synthetic engine; host swap counters must not leak
        # into the hardware-free suite (as with the individually patched cases).
        _sp = patch.object(suite.bench, "swap", return_value=(0, 0, 0))
        _sp.start()
        self.addCleanup(_sp.stop)
        _su = patch.object(suite.bench, "swap_used_kib", return_value=0)
        _su.start()
        self.addCleanup(_su.stop)

    def test_pinned_decode_arms_plan_distinct_short_and_full_long_untraced(self):
        args, _ = fixtures.SwiftBench.setup_inplace(self, 95324)
        opts = self.args[:-2] + list(args) + ["--expert-cache-slots", "40", "--decode-wall-receipt",
                                            "--max-context", "40963", "--dry-run"]
        for arm in sorted(suite.UNTRACED_FIXED_ARMS):
            with self.subTest(arm=arm):
                a = suite.argument_parser().parse_args(opts + ["--arm", arm])
                plan = suite.run(a)
                self.assertEqual([(x["name"], x["max_new"]) for x in plan["plan"]],
                                 [("ja", 256), ("code", 256), ("long_2048", 2048), ("long_8192", 8192)])
                self.assertIs(plan["launch_scope"]["late_bins_measured"], False)
                self.assertEqual(plan["expert_cache_slots_requested"], 40)
                self.assertIn(str(a.long), plan["input_sha256"])
                for case in plan["plan"]:
                    self.assertEqual(case["decode_bin_tokens"], 0)
                    self.assertEqual(case["commands"]["A"], case["commands"]["B"])
                    cmd = case["commands"]["A"]
                    self.assertEqual(cmd[cmd.index("--mtp-max-t") + 1],
                                     "1" if arm.startswith("q6") else "4" if arm in suite.bench.T4_PROB_ARMS else "3")
        for arm in ("qsa-page-wave", "qsa-page-wave-dense", "mtp-kv-no-inject", "qsa-merge-owner"):
            self.assertNotIn(arm, suite.ARMS)

    def test_pinned_long_requires_wall_assets_slots_and_full_t3_headroom(self):
        args, _ = fixtures.SwiftBench.setup_inplace(self, 95324)
        baseline = self.args[:-2] + list(args) + ["--max-context", "40962", "--arm", "mtp-share-q81", "--dry-run"]
        cases = [
            (baseline + ["--expert-cache-slots", "40"], "decode-wall-receipt"),
            (baseline + ["--decode-wall-receipt"], "expert-cache-slots"),
            (baseline + ["--expert-cache-slots", "40", "--decode-wall-receipt",
                         "--max-context", "40961"], "headroom"),
        ]
        for argv, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                suite.run(suite.argument_parser().parse_args(argv))
        self.assertFalse(self.paths["out"].exists())

    def test_pinned_q6_long_live_preserves_scope_and_rejects_changed_plan(self):
        args, _ = fixtures.SwiftBench.setup_inplace(self, 95324)
        binary = self.paths["binary"]
        binary.write_text(MODE_ENGINE.replace(
            "ms += duration", "ms += 0.0001") + """
assert not trace and plain
mode = int(os.environ["STRATA_RDNA3_Q6K_HEAD_WIDE"])
print("strata generate: the GGUF shards in place, no experts.bin", file=sys.stderr)
print(f"strata Q6 head wide: mode={mode} rows=248320 T=1", file=sys.stderr)
assert os.environ["STRATA_DECODE_WALL_RECEIPT"] == "1"
print(f"native decode wall: committed={n} rounds={rounds} wall_us={round(ms*1000)+101} final_drain_us=5")
""")
        cli = self.args[:-2] + list(args) + ["--arm", "q6-head-wide-pair", "--expert-cache-slots", "40",
                                           "--decode-wall-receipt"]
        parser = suite.argument_parser()
        plan = suite.run(parser.parse_args(cli + ["--dry-run"]))
        plan_file = binary.with_name("long-plan.json")
        plan_file.write_text(json.dumps(plan))
        result = suite.run(parser.parse_args(cli + ["--require-plan", str(plan_file)]))
        self.assertEqual(set(result["cases"]), {"ja", "code", "long_2048", "long_8192"})
        self.assertIs(result["screen"]["late_bins_measured"], False)
        self.assertEqual(len(result["verified_dry_run_sha256"]), 64)
        for case, metrics in result["cases"].items():
            self.assertNotIn("trace", metrics)
            self.assertIn("decode_wall_us", metrics["untraced"])
            raw = (self.paths["out"] / case / "report.json").read_bytes()
            details = json.loads(raw)
            self.assertEqual(len(details["runs"]), 6)
            self.assertEqual(metrics["case_report"], {
                "path": f"{case}/report.json",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "quality_all_windows_sha256": details["quality_all_windows_sha256"],
            })
            if case.startswith("long"):
                self.assertLess(details["runs"][0]["retained_stdout_bytes"], details["runs"][0]["captured_stdout_bytes"])
        binary.write_text(binary.read_text() + "\n# drift")
        with self.assertRaisesRegex(ValueError, "differ from the dry-run plan"):
            suite.run(parser.parse_args(cli + ["--require-plan", str(plan_file), "--out", str(binary.with_name("drift"))]))
        self.assertFalse(binary.with_name("drift").exists())

    def test_direct_mtp_rejects_unpinned_assets_even_in_long_preview(self):
        self.assertEqual(suite.main(self.args + ["--arm", "mtp-direct-rows", "--dry-run"]), 1)
        self.assertIn("pinned Session 3 native Q4_K", self.stderr.getvalue())
        self.assertFalse(self.paths["out"].exists())

    def test_inplace_heretic_binary_plan_has_same_matched_controls_on_both_sides(self):
        args, repin = fixtures.SwiftBench.setup_inplace(self)
        native = Path(args[1])
        data = bytearray(native.read_bytes())
        name = b"output.weight"
        struct.pack_into("<Q", data, data.index(name) + len(name) + 12, 248320)
        native.write_bytes(data)
        repin()
        a = self.paths["binary"]
        b = a.with_name("strata-candidate")
        b.write_text(a.read_text() + "\n# distinct build fixture\n")
        b.chmod(0o700)
        cli = self.args[:-2] + list(args) + ["--candidate-binary", str(b), "--session3-controls", "--dry-run"]
        self.assertEqual(suite.main(cli), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        self.assertEqual(plan["env"]["A"], plan["env"]["B"])
        self.assertEqual(plan["env"]["A"]["STRATA_VRAM_FIT_MODE"], "cap")
        self.assertEqual(len(plan["plan"]), 6)
        for case in plan["plan"]:
            c = case["commands"]
            self.assertEqual(c["A"][1:], c["B"][1:])
            self.assertEqual(c["A"][c["A"].index("--suffix-draft") + 1], "0")
            self.assertEqual(c["A"][c["A"].index("--vram-reserve-mib") + 1], "64")

    def test_queue_pins_shared_inputs_and_validates_real_child_reports(self):
        # Same Swift fixtures, but the campaign is a fixed 256-token screen,
        # not a long-thinking result. Exercise the real runner and subprocess.
        from tools import swift_experiment_queue as queue
        p = self.paths
        p['binary'].write_text(ENGINE.replace("'--stop-eos' in sys.argv", "'--stop-eos' not in sys.argv") + """
assert os.environ['STRATA_DECODE_WALL_RECEIPT'] == '1'
print('strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)', file=sys.stderr)
print('strata mtp: draft layer loaded (native Q4_0/Q4_0), 5 MiB', file=sys.stderr)
print(f'native decode wall: committed={n} rounds={rounds} wall_us={int(ms*1000)+101} final_drain_us=100')
""")
        manifest = p['out'].with_name('campaign.json')
        manifest.write_text(json.dumps({
            'arms': ['guard', 'gdn-rolling'], 'max_context': 40960,
            'assets': {k: str(p[k]) for k in queue.ASSETS},
            'prompts': {'ja': str(p['ja']), 'code': str(p['code']), 'needle': str(p['long'])},
        }))
        args = ['--root', str(p['out']), 'plan', '--manifest', str(manifest), '--machine', 'synthetic']
        with patch.object(suite.bench, 'sha', wraps=suite.bench.sha) as digest, \
                patch.object(suite.bench, 'GGUFFile', wraps=suite.bench.GGUFFile) as parsed:
            self.assertEqual(queue.main(args), 0, self.stderr.getvalue())
            self.assertCountEqual([c.args[0] for c in parsed.call_args_list], [p['native'], p['ple']])
            self.assertEqual(sum(c.args[0] == p['native'] for c in digest.call_args_list), 1)
        self.assertFalse(p['out'].exists())
        p['code'].write_text('1 2 3')
        self.assertEqual(queue.main(args), 4)  # same IDs as 1,2,3 despite a different raw file hash
        p['code'].write_text('3 2 1')
        # Replacing an asset after preflight, even with the same size and
        # mtime, must stop the plan; no live child can follow a stale stamp.
        original = suite.bench.run
        def replace(*args, **kwargs):
            result = original(*args, **kwargs)
            old = p['ple'].stat()
            other = p['ple'].with_name('replacement')
            other.write_bytes(p['ple'].read_bytes())
            os.utime(other, ns=(old.st_atime_ns, old.st_mtime_ns))
            other.replace(p['ple'])
            return result
        with patch.object(suite.bench, 'run', side_effect=replace):
            self.assertEqual(queue.main(args), 4)
        args[2] = 'run'
        queue_wrapper = p['out'].with_name('queue_wrapper.py')
        child_wrapper = p['out'].with_name('queue_child_wrapper.py')
        repo_root = Path(suite.__file__).resolve().parents[1]
        child_wrapper.write_text(
            "import sys\n"
            f"sys.path.insert(0, {str(repo_root)!r})\n"
            "from tools import bench_swift_q4lite as bench\n"
            "bench.swap = lambda *a, **k: (0, 0, 0)\n"
            "bench.swap_used_kib = lambda *a, **k: 0\n"
            "raise SystemExit(bench.main(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        queue_wrapper.write_text(
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(repo_root)!r})\n"
            "from tools import swift_experiment_queue as queue\n"
            "runner_sha = queue.runner_digest()\n"
            f"queue.RUNNER = Path({str(child_wrapper)!r})\n"
            "queue.runner_digest = lambda: runner_sha\n"
            "raise SystemExit(queue.main(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        result = subprocess.run([sys.executable, '-B', str(queue_wrapper), *args, '--max-arms', '1'],
                                text=True, capture_output=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        states = list(p['out'].glob('*/state.json'))
        self.assertEqual(len(states), 1)
        state = queue.read_json(states[0])
        self.assertEqual(state['state'], 'pending-needle')
        self.assertEqual(set(state['reports']), set(queue.CASES))
        self.assertFalse(list(p['out'].rglob('*.logs.bin')))

    def mode_args(self):
        p = self.paths
        p["binary"].write_text(MODE_ENGINE)
        prefill = p["ja"].with_name("prefill-8192.ids")
        prefill.write_text("1 " * 8191 + "2")
        args = self.args[:-2] + ["--plain-vs-spec", "--prefill-8k", str(prefill),
                                "--expert-cache-slots", "4000"]
        return prefill, args

    def test_plain_vs_spec_cli_keeps_single_row_and_8k_separate(self):
        prefill, args = self.mode_args()
        p = self.paths

        def invoke(*extra):
            return _invoke_suite_main_inprocess([*args, *extra], text=True)

        preview = invoke("--dry-run")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        plan = json.loads(preview.stdout)
        self.assertEqual(plan["arm"], "plain-vs-spec")
        self.assertEqual(plan["input_sha256"][str(prefill)], suite.bench.sha(prefill))
        self.assertEqual(plan["input_sha256"][str(p["mtp"] / "experts.bin")],
                         suite.bench.sha(p["mtp"] / "experts.bin"))
        pinned = prefill.with_name("preview.json")
        pinned.write_text(preview.stdout)
        ple = p["ple"].read_bytes()
        p["ple"].write_bytes(ple[:-1] + bytes([ple[-1] ^ 1]))
        blocked = invoke("--require-plan", str(pinned))
        self.assertIn("differ from the dry-run plan", blocked.stderr)
        self.assertFalse(p["out"].exists())
        p["ple"].write_bytes(ple)
        live = invoke("--require-plan", str(pinned))
        self.assertEqual(live.returncode, 0, live.stderr)
        data = json.loads((p["out"] / "suite.json").read_text())
        self.assertFalse(data["adoption"])
        self.assertEqual(data["launch_scope"]["prompt_state"], "fresh; no prompt or session reuse")
        self.assertIn("prefill_8192", data["cases"])
        evidence = data["cases"]["prefill_8192"]["untraced"]
        self.assertEqual(evidence["prompt_through_first_token_tok_s"]["A"]["median"], 8192 / 0.0016)
        self.assertEqual(evidence["prefill"]["A"]["median"], 8191000)
        self.assertEqual(data["runtime"]["expert_placement"]["slots"], 4000)
        for item in data["plan"]:
            log = json.loads((p["out"] / item["name"] / "report.json").read_text())
            self.assertEqual(log["quality_kl"], [0.0] * 8)
            a_spec = next(r["speculation"] for r in log["runs"] if r["side"] == "A")
            self.assertEqual((a_spec["rounds"], a_spec["drafts"], a_spec["accepted"]),
                             (item["max_new"], 0, 0))
            b_spec = next(r["speculation"] for r in log["runs"] if r["side"] == "B")
            self.assertGreater(b_spec["drafts"], 0)
            b_run = next(r for r in log["runs"] if r["side"] == "B")
            self.assertEqual(b_run["draft_sources"]["mtp"]["offered"], b_spec["drafts"])
            self.assertEqual(sum(b_run["accepted_per_round"]), b_spec["rounds"])
            if item["decode_bin_tokens"]:
                depth = b_run["traced_acceptance_by_depth"]
                self.assertEqual(depth[0]["conditional_acceptance"], 1.0)
                self.assertEqual(depth[1]["conditional_acceptance"], 1.0)
                self.assertIsNone(depth[2]["conditional_acceptance"])
        self.assertEqual(len(data["cases"]["long_8192"]["trace"]["bins"]), 8)
        self.assertFalse(list(p["out"].rglob("*.logs.bin")))

    def test_plain_vs_spec_blocks_incomplete_or_unmatched_evidence(self):
        prefill, args = self.mode_args()
        p = self.paths
        for old, new, reason in (
            ("expert cache {slots} slots", "expert cache {slots-1} slots", "expert cache"),
            ("(gfx1101)", "(gfx1100)", "RX 7800 XT"),
            ("min(3, n - emitted + 1)", "1", "draft proposals"),
            ("1 if plain or quality else", "1 if quality else", "plain"),
            ("prefill expert file bytes: 0", "old file counter", "swap / spill"),
            ("print('suffix drafts 0 windows, drafts accepted 0 of 0')",
             "print(f'suffix drafts {rounds} windows, drafts accepted {drafts} of {drafts}')", "suffix"),
            ("enumerate(histogram)", "enumerate([0, 0, 0, 0, 0])", "accepted per round"),
            ("in {1} chunks", "in {1 if plain else 2} chunks", "prefill chunk"),
            ("{width-1} 0 {duration", "{width-1} {0 if plain else 1} {duration", "trace disagrees"),
        ):
            with self.subTest(reason=reason):
                p["binary"].write_text(MODE_ENGINE.replace(old, new))
                self.assertNotEqual(p["binary"].read_text(), MODE_ENGINE)
                out = p["out"].with_name(reason.replace("/", "_"))
                trial = args.copy()
                trial[trial.index("--out") + 1] = str(out)
                self.stderr.seek(0)
                self.stderr.truncate()
                self.assertEqual(suite.main(trial), 1)
                self.assertFalse((out / "suite.json").exists())
                self.assertIn(reason, self.stderr.getvalue())
        prefill.write_text("1 " * 8191)
        self.assertEqual(suite.main(args + ["--dry-run"]), 1)
        self.assertIn("8192", self.stderr.getvalue())
        self.assertFalse(p["out"].exists())

    def with_context_metadata(self, cap, *, scaling=None):
        p = self.paths
        native = self.original_native
        entries = [("general.architecture", "qwen4exp")]
        if cap is not None:
            entries.append(("qwen4exp.context_length", cap))
        if scaling:
            entries.append(("qwen4exp.rope.scaling.type", scaling))
        data = bytearray(native[:24])
        struct.pack_into("<Q", data, 16, len(entries))
        for key, value in entries:
            data.extend(struct.pack("<Q", len(key)) + key.encode())
            if type(value) is int:
                data.extend(struct.pack("<II", 4, value))
            else:
                data.extend(struct.pack("<IQ", 8, len(value)) + value.encode())
        data.extend(native[24:])
        p["native"].write_bytes(data)
        for name in ("experts.bin.src.json", "conversions.json"):
            path = p["pack"] / name
            obj = json.loads(path.read_text())
            obj["source_sha256"] = [hashlib.sha256(data).hexdigest()]
            obj["shards" if name.startswith("experts") else "source_shards"][0]["size"] = len(data)
            path.write_text(json.dumps(obj))

    def test_at_cap_1m_cli_plan_binds_header_and_output_headroom(self):
        _, args = self.mode_args()
        p = self.paths
        self.original_native = p["native"].read_bytes()
        cap, n = 1048576, 131072

        def invoke(*extra):
            return _invoke_suite_main_inprocess([*args,
                                                 "--long-at-cap", "--long-max-new", str(n),
                                                 "--max-context", str(cap), "--dry-run", *extra],
                                                text=True)

        n_prompt = cap - n
        p["long"].write_text("2 " * (n_prompt - 4) + "248045 74455 198 248068")
        self.assertIn("qwen4exp GGUF architecture", invoke().stderr)
        for bad in (None, cap - 1, str(cap)):
            with self.subTest(context_length=bad):
                self.with_context_metadata(bad)
                self.assertIn("context_length", invoke().stderr)
        self.with_context_metadata(cap, scaling="yarn")
        self.assertIn("RoPE", invoke().stderr)
        self.with_context_metadata(cap)
        result = invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["context_at_cap"]["gguf_declared_context"], cap)
        self.assertEqual(plan["context_at_cap"]["max_new"], n)
        self.assertEqual(plan["context_at_cap"]["prompt_tokens"], n_prompt)
        self.assertEqual(plan["context_at_cap"]["input_plus_output"], cap)
        self.assertEqual(plan["status"], "dry-run")
        self.assertFalse(plan["adoption"])
        self.assertIn("long_131072_trace", [r["name"] for r in plan["plan"]])
        self.assertFalse(p["out"].exists())
        with p["long"].open("a") as file:
            file.write(" 198")
        result = invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("generation/context length", result.stderr)

    def test_at_cap_live_smaller_workload_binds_measured_tokens(self):
        _, args = self.mode_args()
        p = self.paths
        self.original_native = p["native"].read_bytes()
        self.with_context_metadata(1048576)
        cap, n = 49152, 8192
        p["long"].write_text("2 " * (cap - n - 4) + "248045 74455 198 248068")
        trial = args + ["--long-at-cap", "--max-context", str(cap)]
        result = _invoke_suite_main_inprocess(trial, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = json.loads((p["out"] / "suite.json").read_text())
        self.assertEqual(result["context_at_cap"]["input_plus_output"], cap)
        self.assertEqual(result["cases"]["long_8192"]["committed_output_tokens"], n)
        self.assertEqual(result["cases"]["long_8192"]["input_plus_output"], cap)
        self.assertEqual(len(result["cases"]["long_8192"]["trace"]["bins"]), 8)
        directory = p["out"] / "long_8192"
        report = json.loads((directory / "report.json").read_text())
        self.assertEqual(report["stdout_capture"], "tmpfs; prompt IDs verified before elision")
        logs = list(directory.glob("*.log"))
        self.assertEqual(len(logs), 2 + 2 * report["repeats"])
        for log in logs:
            with self.subTest(log=log.name):
                text = log.read_text()
                self.assertIn(f"prompt receipt: {cap - n} IDs sha256={report['prompt_ids_sha256']}", text)
                self.assertNotIn("prompt  :", text)
                self.assertIn("output  :", text)
                self.assertLess(log.stat().st_size, p["long"].stat().st_size)
        p["binary"].write_text(MODE_ENGINE +
            "\nprint('strata generate: rope scaling yarn, factor 4', file=sys.stderr)\n")
        alternate = trial.copy()
        blocked = p["out"].with_name("runtime-extension")
        alternate[alternate.index("--out") + 1] = str(blocked)
        self.assertEqual(suite.main(alternate), 1)
        self.assertIn("engine reported RoPE extension", self.stderr.getvalue())
        self.assertFalse((blocked / "suite.json").exists())
        # Even with compact evidence, the native echoed IDs are not trusted
        # from the input plan. One forged long ID must still block the run.
        p["binary"].write_text(MODE_ENGINE.replace(
            "print('prompt  :', *prompt)", "print('prompt  :', *(prompt if len(prompt) < 32768 else ['17', *prompt[1:]]))"))
        blocked = p["out"].with_name("wrong-prompt-echo")
        alternate[alternate.index("--out") + 1] = str(blocked)
        self.assertEqual(suite.main(alternate), 1)
        self.assertIn("prompt changed", self.stderr.getvalue())
        self.assertFalse((blocked / "suite.json").exists())
        stdout = (blocked / "long_2048" / "quality-A.log").read_text()
        self.assertIn("prompt echo omitted (not yet verified)", stdout)
        self.assertNotIn("prompt  :", stdout)

    def binary_pair(self):
        a = self.paths["binary"]
        b = a.with_name("candidate strata")
        for binary, treatment in ((a, False), (b, True)):
            binary.write_text(ENGINE.replace(
                "treatment = os.environ['STRATA_VERIFY_FUSED_GUARD'] == '1'",
                "assert 'STRATA_VERIFY_FUSED_GUARD' not in os.environ\n"
                "assert os.environ['STRATA_HC_Q8'] == os.environ['STRATA_KV_FP8'] == '0'\n"
                f"treatment = {treatment}"))
            binary.chmod(0o700)
        return a, b, self.args[:-2] + ["--candidate-binary", str(b)]

    def test_binary_mode_rejects_aliases_and_mixed_contrasts_before_launch(self):
        a, b, args = self.binary_pair()
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("launched")):
            with self.assertRaises(SystemExit):
                suite.main(args + ["--arm", "guard"])
            hidden_mix = b.with_name("strata-mix")
            b.rename(hidden_mix)
            b.symlink_to(hidden_mix)
            self.assertEqual(suite.main(args), 1)
            b.unlink()
            b.write_bytes(hidden_mix.read_bytes())
            self.assertEqual(suite.main(args), 1)  # non-executable candidate
            b.chmod(0o700)
            b.write_bytes(a.read_bytes())
            for path in (a, b):
                with self.subTest(path=path):
                    self.assertEqual(suite.main(args[:-1] + [str(path)]), 1)
            self.assertFalse(self.paths["out"].exists())

    def test_binary_suite_launches_distinct_executables_under_identical_conditions(self):
        a, b, args = self.binary_pair()
        p = self.paths
        # At the ordinary report's hashing cutoff, the binary contrast still
        # pins all MTP bytes. The fixture is a sparse file.
        with (p["mtp"] / "experts.bin").open("r+b") as f:
            f.truncate(128 << 20)
        preview = _invoke_suite_main_inprocess([*args, "--dry-run"], text=False, check=True)
        plan = p["out"].with_name("preview.json")
        plan.write_bytes(preview.stdout)
        self.assertFalse(p["out"].exists())
        expected = {side: hashlib.sha256(path.read_bytes()).hexdigest()
                    for side, path in (("A", a), ("B", b))}
        with patch.dict(os.environ, {"STRATA_VERIFY_FUSED_GUARD": "1"}), \
                patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                patch.object(suite.bench, "swap_used_kib", return_value=0), \
                patch.object(suite.bench, "sha", wraps=suite.bench.sha) as sha:
            self.assertEqual(suite.main(args + ["--require-plan", str(plan)]), 0, self.stderr.getvalue())
        result = json.loads((p["out"] / "suite.json").read_text())
        self.assertEqual(result["verified_dry_run_sha256"], hashlib.sha256(preview.stdout).hexdigest())
        self.assertEqual(result["arm"], "binary")
        self.assertEqual(result["binary_sha256_by_side"], expected)
        self.assertEqual(result["env"]["A"], result["env"]["B"])
        self.assertFalse(result["adoption"])
        self.assertFalse(result["launch_scope"]["storage_cold_measured"])
        self.assertFalse(result["launch_scope"]["warm_process_measured"])
        self.assertIsNone(result["runtime"]["engine_gpu"])
        self.assertIsNone(result["runtime"]["hip_version"])
        self.assertFalse(result["runtime"]["inner_prefill_reported"])
        self.assertNotIn("inner_prefill_ms", result["cases"]["ja"]["untraced"])
        self.assertEqual(result["screen"]["missing_native_diagnostics"], ["engine_gpu", "inner_prefill"])
        self.assertIn("ja.decode_ms", result["screen"]["untraced_regressions"])
        self.assertIn("long_8192@8192", result["screen"]["trace_slowdowns"])
        self.assertNotIn("long_8192@1024", result["screen"]["trace_slowdowns"])
        for path in (a, b, p["native"], p["ple"], p["mtp"] / "experts.bin",
                     p["profile"], p["vocab"], p["pack"] / "experts.bin", p["ja"], p["code"], p["long"]):
            self.assertEqual(sum(call.args[0] == path for call in sha.call_args_list), 1)
            self.assertEqual(result["input_sha256"][str(path)], suite.bench.sha(path))
        for item in result["plan"]:
            first, second = (item["commands"][side] for side in "AB")
            self.assertEqual((first[0], second[0]), (str(a), str(b)))
            self.assertEqual(first[1:], second[1:])
            report = json.loads((p["out"] / item["name"] / "report.json").read_text())
            self.assertEqual(report["commands"], item["commands"])
            self.assertEqual(report["quality_kl"], [0] * 8)
            self.assertEqual(result["quality_kl"][item["name"]], report["quality_kl"])
            self.assertEqual(report["gates"]["kld"]["limit"], 0.006)
            self.assertTrue(report["gates"]["zero_ssd"]["pass"])
            self.assertEqual("".join(r["side"] for r in report["runs"]), "ABBAAB")
            case = result["cases"][item["name"].removesuffix("_trace")]
            for run in report["quality_runs"] + report["runs"]:
                self.assertEqual(run["binary_sha256"], expected[run["side"]])
            for run in report["runs"]:
                self.assertEqual(run["output_sha256_le_i32"], case["output_sha256_le_i32"])

    def test_dry_run_pin_rejects_changed_inputs_builds_or_settings_before_launch(self):
        a, b, args = self.binary_pair()
        p = self.paths
        plan = a.with_name("preview.json")
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("launched")):
            self.assertEqual(suite.main(args + ["--dry-run"]), 0)
            plan.write_text(self.stdout.getvalue())
            pinned = args + ["--require-plan", str(plan)]
            for path in (a, b, p["ple"], p["code"], p["mtp"] / "dense.bin"):
                data = path.read_bytes()
                with self.subTest(path=path):
                    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                    self.assertEqual(suite.main(pinned), 1)
                    self.assertIn("dry-run plan", self.stderr.getvalue())
                    self.stderr.seek(0)
                    self.stderr.truncate()
                path.write_bytes(data)
            self.assertEqual(suite.main(pinned + ["--repeats", "4"]), 1)
            with patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "other"}):
                self.assertEqual(suite.main(pinned), 1)
            self.assertFalse(p["out"].exists())

    def test_binary_drift_and_same_size_input_edits_are_fatal(self):
        a, b, args = self.binary_pair()
        source = a.read_text()
        for name in ("binary", "ple", "long"):
            path = b if name == "binary" else self.paths[name]
            original = path.read_bytes()
            out = self.paths["out"].with_name("drift-" + name)
            a.write_text(source + f"\np=Path({str(path)!r})\n"
                         "s=p.stat()\np.write_bytes(b'X'+p.read_bytes()[1:])\n"
                         "os.utime(p, ns=(s.st_atime_ns,s.st_mtime_ns))\n")
            with self.subTest(name=name), patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                    patch.object(suite.bench, "swap_used_kib", return_value=0):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.assertEqual(suite.main(args + ["--out", str(out)]), 1)
                self.assertIn("input changed", self.stderr.getvalue())
                self.assertFalse((out / "ja" / "quality-B.log").exists())
                self.assertFalse((out / "suite.json").exists())
            path.write_bytes(original)

    def test_binary_kld_repeated_and_traced_output_divergence_abort(self):
        _, b, args = self.binary_pair()
        original = b.read_text()
        for i, (old, new, reason) in enumerate((
            ("bytes(248320 * 4)", "struct.pack('<f', 20) + bytes(248319 * 4)", "KL"),
            ("str(i % 23)", "str(42 if i == 255 and Path(__file__).with_suffix('.seen').exists() else i % 23)",
             "greedy output"),
            ("str(i % 23)", "str(42 if trace and i == 2047 else i % 23)", "tracing modes"),
        )):
            out = self.paths["out"].with_name(f"diverged{i}")
            b.write_text(original.replace(old, new) + "\nif not quality: Path(__file__).with_suffix('.seen').touch()\n")
            with self.subTest(reason=reason), patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                    patch.object(suite.bench, "swap_used_kib", return_value=0):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.assertEqual(suite.main(args + ["--out", str(out)]), 1)
                self.assertIn(reason, self.stderr.getvalue())
                if reason == "greedy output":
                    self.assertTrue((out / "ja" / "2-B.log").exists())
                self.assertFalse((out / "suite.json").exists())

    def test_explicit_256k_full_input_never_substitutes_32k(self):
        long=self.paths["long"]
        opts=self.args+["--max-context","262144","--long-prompt-tokens","247999","--dry-run"]
        with patch.object(suite.bench.subprocess,"run",side_effect=AssertionError("GPU launch")):
            with self.assertRaisesRegex(ValueError,"exactly 247999"):
                suite.run(suite.argument_parser().parse_args(opts))
            long.write_text("2 "*247994+"248045 74455 198 248068 198")
            result=suite.run(suite.argument_parser().parse_args(opts))
        self.assertEqual([r["prompt_tokens"] for r in result["plan"] if r["name"].startswith("long_")],[247999]*4)
        self.assertEqual(result["repeats"],3)
        self.assertFalse(result["adoption"])

    def test_preview_preserves_full_prompts_budgets_and_untraced_controls(self):
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("engine launched")):
            self.assertEqual(suite.main(self.args + ["--dry-run"]), 0, self.stderr.getvalue())
        plan = json.loads(self.stdout.getvalue())
        self.assertFalse(self.paths["out"].exists())
        self.assertEqual(plan["status"], "dry-run")
        self.assertEqual(plan["workload"], "thinking")
        self.assertEqual([(c["prompt_tokens"], c["max_new"], c["decode_bin_tokens"]) for c in plan["plan"]],
                         [(3, 256, 0), (3, 256, 0), (32768, 2048, 0), (32768, 2048, 1024),
                          (32768, 8192, 0), (32768, 8192, 1024)])
        for case in plan["plan"]:
            for cmd in case["commands"].values():
                self.assertEqual(cmd[cmd.index("--max-context") + 1], "40960")
                self.assertIn("--stop-eos", cmd)
                self.assertEqual(cmd[cmd.index("--max-new") + 1], str(case["max_new"]))

    def test_invalid_inputs_never_launch_or_create_partial_suite(self):
        p = self.paths
        with patch.object(suite.bench.subprocess, "run", side_effect=AssertionError("engine launched")):
            for args in (["--max-context", "40959"], ["--repeats", "2"], ["--long", str(p["ja"])]):
                self.assertNotEqual(suite.main(self.args + args), 0)
            p["long"].write_text("1 " * 32768)
            self.assertNotEqual(suite.main(self.args), 0)
            self.assertEqual(suite.main(self.args + ["--workload", "generation", "--dry-run"]), 0)
            p["code"].write_text("1 2 3")  # same IDs as JA with different separators
            self.assertNotEqual(suite.main(self.args + ["--workload", "generation"]), 0)
            self.assertFalse(p["out"].exists())

    def test_missing_native_marker_or_spill_counter_cannot_produce_verdict(self):
        p = self.paths
        for i, marker in enumerate(("strata generate: native pack:", "strata generate: PLE on,",
                                    "prefill expert file bytes:")):
            out = p["out"].with_name(f"blocked{i}")
            p["binary"].write_text(ENGINE.replace(marker, "absent:"))
            with self.subTest(marker=marker), patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                    patch.object(suite.bench, "swap_used_kib", return_value=0):
                self.assertEqual(suite.main(self.args + ["--out", str(out)]), 1)
                self.assertFalse((out / "suite.json").exists())

    def test_partial_or_drifting_native_diagnostics_stop_on_quality_pair(self):
        p = self.paths
        gpu = "strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)"
        chunk = "strata generate: prefill 2 tokens in 1 chunks, 0.8 ms (2500.0 tok/s); experts streamed 1"
        for i, candidate in enumerate(("", gpu.replace("gfx1101", "gfx1101:xnack-"), gpu)):
            out = p["out"].with_name(f"drift-{i}")
            control = gpu + ("\n" + chunk if i == 2 else "")
            p["binary"].write_text(ENGINE + f"\nprint({candidate!r} if treatment else {control!r}, file=sys.stderr)\n")
            with self.subTest(i=i), patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                    patch.object(suite.bench, "swap_used_kib", return_value=0):
                self.stderr.seek(0)
                self.stderr.truncate()
                self.assertEqual(suite.main(self.args + ["--out", str(out)]), 1)
                self.assertIn("native diagnostics changed", self.stderr.getvalue())
                self.assertFalse((out / "ja" / "1-A.log").exists())
                self.assertFalse((out / "suite.json").exists())

    def test_changed_files_cannot_borrow_same_size_cached_digest(self):
        p = self.paths["binary"]
        cache = {}
        stamp = suite.bench.input_stamp(p)
        self.assertEqual(suite.bench.input_hash(p, stamp, cache), hashlib.sha256(p.read_bytes()).hexdigest())
        p.write_bytes(bytes(p.stat().st_size))
        with self.assertRaises(ValueError):
            suite.bench.input_hash(p, suite.bench.input_stamp(p), cache)
        with self.assertRaises(ValueError):
            suite.bench.input_hash(p, stamp, cache)

    def test_live_suite_blocks_trace_from_same_ids_with_different_native_work(self):
        p = self.paths
        p["binary"].write_text(ENGINE.replace("min(3, n - emitted + 1)",
                                             "min(2 if trace else 3, n - emitted + 1)"))
        with patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                patch.object(suite.bench, "swap_used_kib", return_value=0):
            self.assertEqual(suite.main(self.args), 1)
        self.assertIn("native work differs between clean and traced runs", self.stderr.getvalue())
        self.assertFalse((p["out"] / "suite.json").exists())
        plain = json.loads((p["out"] / "long_2048" / "report.json").read_text())
        trace = json.loads((p["out"] / "long_2048_trace" / "report.json").read_text())
        self.assertEqual(plain["runs"][0]["output_sha256_le_i32"], trace["runs"][0]["output_sha256_le_i32"])
        self.assertNotEqual(plain["runs"][0]["speculation"], trace["runs"][0]["speculation"])

    def test_full_cli_keeps_spans_and_untraced_timings_separate(self):
        p = self.paths
        # Explicitly synthetic stderr. B has a lower inner timer, but the
        # enclosing prefill and TTFT are tied in the actual stdout.
        p["binary"].write_text(ENGINE + """
print('strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)', file=sys.stderr)
tokens = len(prompt) - 1
inner = 0.5 if treatment else 0.8
print(f'strata generate: prefill {tokens} tokens in {(tokens+16383)//16384} chunks, '
      f'{inner:.1f} ms ({tokens*1000/inner:.1f} tok/s); experts streamed 0', file=sys.stderr)
""")
        with patch.object(suite.bench, "swap", return_value=(0, 0, 0)), \
                patch.object(suite.bench, "swap_used_kib", return_value=0), \
                patch.object(suite.bench, "sha", wraps=suite.bench.sha) as sha, \
                patch.object(suite.bench, "prompt_identity", wraps=suite.bench.prompt_identity) as identity:
            self.assertEqual(suite.main(self.args), 0, self.stderr.getvalue())
        self.assertEqual(sum(len(call.args[0]) == 32768 for call in identity.call_args_list), 1)
        for path in (p["binary"], p["native"], p["pack"] / "experts.bin", p["pack"] / "dense.bin"):
            self.assertEqual(sum(call.args[0] == path for call in sha.call_args_list), 1)
        result = json.loads((p["out"] / "suite.json").read_text())
        self.assertFalse(result["adoption"])
        screen = result["screen"]
        self.assertEqual(result["runtime"]["engine_gpu"], "0: AMD Radeon RX 7800 XT (gfx1101)")
        self.assertEqual(result["runtime"]["kernel_release"], os.uname().release)
        self.assertIsNone(result["runtime"]["hip_version"])
        self.assertTrue(result["runtime"]["inner_prefill_reported"])
        self.assertEqual(screen["missing_native_diagnostics"], [])
        self.assertEqual(set(screen["prefill_direction_changed"]), set(result["cases"]))
        self.assertIn("ja.decode_ms", screen["untraced_regressions"])
        self.assertNotIn("code.decode_ms", screen["untraced_regressions"])
        self.assertNotIn("long_8192.decode_ms", screen["untraced_regressions"])
        self.assertIn("long_8192@8192", screen["trace_slowdowns"])
        self.assertNotIn("long_8192@1024", screen["trace_slowdowns"])
        # The child injects a tail slowdown *only* in traced B. Do not call
        # this an untraced regression or assume tracing caused the difference.
        self.assertIn("long_8192.decode_ms", screen["trace_direction_changed"])
        self.assertEqual(set(result["cases"]), {"ja", "code", "long_2048", "long_8192"})
        for key, n in (("long_2048", 2048), ("long_8192", 8192)):
            case = result["cases"][key]
            self.assertEqual(case["untraced"]["prefill_ms"]["A"]["median"], 1)
            self.assertEqual(case["untraced"]["ttft_ms"]["B"]["median"], 1.6)
            self.assertEqual(case["untraced"]["inner_prefill_ms"]["paired_B_over_A"]["median"], 0.625)
            self.assertEqual(case["untraced"]["inner_prefill_tok_s"]["B"]["median"], 65534000)
            self.assertEqual(case["untraced"]["prefill_chunks"]["A"]["raw"], [2] * 3)
            self.assertGreater(case["untraced"]["process_seconds"]["A"]["median"], 0)
            bins = case["trace"]["bins"]
            self.assertEqual(len(bins), n // 1024)
            self.assertEqual(bins[0]["A"]["last_token"], [1024] * 3)
            self.assertEqual(bins[1]["A"]["first_token"], [1025] * 3)
            self.assertEqual(bins[-1]["B"]["last_token"], [n] * 3)
            self.assertEqual(sum(b["A"]["tokens"][0] for b in bins), n - 1)
            self.assertEqual(bins[0]["tok_s"]["paired_B_over_A"]["median"], 1)
            self.assertEqual(bins[0]["tok_s"]["paired_B_over_A"]["raw"], [1.0] * 3)
            self.assertAlmostEqual(bins[0]["tok_s"]["A"]["median"], 1000000)
            self.assertAlmostEqual(bins[-1]["ms_per_round"]["paired_B_over_A"]["median"], 4 / 3)
            self.assertEqual(bins[-1]["tokens_per_round"]["paired_B_over_A"]["median"], 1)
            report = json.loads((p["out"] / (key + "_trace") / "report.json").read_text())
            for metric in ("decode_ms", "process_seconds"):
                comparison = case["trace"]["comparison"][metric]
                traced = comparison["traced"]
                for side in "AB":
                    self.assertEqual(traced[side]["raw"],
                                     [r[metric] for r in report["runs"] if r["side"] == side])
                for k in ("A", "B", "paired_B_over_A"):
                    self.assertEqual(comparison["traced_over_untraced_medians"][k],
                                     traced[k]["median"] / case["untraced"][metric][k]["median"])
            change = case["trace"]["comparison"]["decode_ms"]["traced_over_untraced_medians"]
            self.assertEqual(change["A"], 1)
            self.assertGreater(change["B"], 1)
        self.assertEqual(len(list(p["out"].rglob("*.trace"))), 12)
        self.assertFalse(list(p["out"].rglob("*.logs.bin")))


class TimingChecks(unittest.TestCase):
    def test_native_diagnostics_reject_mismatched_gpu_and_impossible_inner_timings(self):
        gpu = "strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101:sramecc-:xnack-)"
        chunks = "strata generate: prefill 2 tokens in 1 chunks, 0.8 ms (2500.0 tok/s); experts streamed 0"
        metrics = {"prefill_ms": 1.0}
        self.assertEqual(suite.native_diagnostics(gpu + "\n" + chunks, 3, metrics),
                         "0: AMD Radeon RX 7800 XT (gfx1101:sramecc-:xnack-)")
        self.assertEqual(metrics["inner_prefill_ms"], 0.8)
        for text in (gpu.replace("7800", "7700"), gpu.replace("gfx1101", "gfx11010"),
                     gpu.replace("0:", "1:"), gpu + "\n" + gpu, chunks + "\n" + chunks,
                     chunks.replace("2 tokens", "3 tokens"), chunks.replace("1 chunks", "0 chunks"),
                     chunks.replace("1 chunks", "3 chunks"), chunks.replace("0.8", "nan"),
                     chunks.replace("0.8", "2.0").replace("2500.0", "1000.0"),
                     chunks.replace("2500.0", "25000.0"), chunks.replace("2500.0", "9" * 400 + ".0")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                suite.native_diagnostics(text, 3, {"prefill_ms": 1.0})

    def test_equal_output_is_not_evidence_of_matched_trace_work(self):
        def receipt(side, altered=False):
            return {
                "side": side, "output_sha256_le_i32": "a" * 64,
                "speculation": {"rounds": 3, "width": 5, "accepted": 2, "drafts": 4},
                "accepted_per_round": [1, 2, 0, 0, 0] if altered else [2, 0, 1, 0, 0],
                "draft_sources": {"suffix": {"rounds": 0, "offered": 0, "accepted": 0},
                                  "mtp": {"offered": 4, "accepted": 2}},
                "prefill_chunks": 2,
            }
        clean = suite.trace_controls([receipt("A"), receipt("B")])
        self.assertEqual(clean, suite.trace_controls([receipt("B"), receipt("A")], clean))
        with self.assertRaisesRegex(ValueError, "work differs"):
            suite.trace_controls([receipt("A"), receipt("B", altered=True)], clean)
        with self.assertRaisesRegex(ValueError, "work differs"):
            suite.trace_controls([receipt("A"), receipt("A", altered=True), receipt("B")])
        with self.assertRaisesRegex(ValueError, "missing"):
            broken = receipt("B")
            broken.pop("accepted_per_round")
            suite.trace_controls([receipt("A"), broken], clean)

    def test_no_eos_or_changed_trace_or_silent_thinking_exit(self):
        for ids in ([1, 248044, 3], [1, 248046, 3], [1, 248069, 3], [1, 248068, 3]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                suite.check_ids(ids, 3, True, None)
        suite.check_ids([1, 248069, 3], 3, False, None)
        for ids in ([248046, 1, 2], [1, 2], [1, 3, 2]):
            with self.assertRaises(ValueError):
                suite.check_ids(ids, 3, False, [1, 2, 3])

    def test_incomplete_screens_and_impossible_engine_clocks_are_blocked(self):
        with self.assertRaises(ValueError):
            suite.screen({})
        metrics = dict(process_seconds=0.100, ttft_ms=55, prefill_ms=50, decode_ms=50)
        suite.check_times(metrics)
        for change in (dict(ttft_ms=101), dict(decode_ms=51), dict(prefill_ms=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                suite.check_times({**metrics, **change})
        # Only the part of decode *after* the first round is disjoint from
        # TTFT. Account for 0.05 ms TTFT and 0.0005 ms per trace row.
        trace = {"round_us": 45051, "rounds": 4}
        suite.check_times({**metrics, "decode_bins": [trace]})
        with self.assertRaisesRegex(ValueError, "TTFT"):
            suite.check_times({**metrics, "decode_bins": [{**trace, "round_us": 45053}]})

    def test_order_reversal_is_visible_even_with_zero_mad_and_an_odd_pair(self):
        # Constant multiplicative drift with no treatment effect: AB looks
        # faster for B, BA slower. Do not silently drop the third pair.
        runs = [dict(side=s, ms=v) for s, v in zip("ABBAABBA", [100, 80, 100, 80, 100, 80, 100, 80])]
        stat = suite.paired(runs[:6], lambda r: r["ms"])
        ratio = stat["paired_B_over_A"]
        self.assertEqual(ratio["raw"], [0.8, 1.25, 0.8])
        self.assertEqual(ratio["median"], 0.8)
        self.assertEqual(ratio["mad"], 0)
        self.assertEqual(ratio["order_medians"], {"AB": 0.8, "BA": 1.25})
        self.assertEqual(ratio["unblocked_pairs"], 1)
        self.assertEqual(len(ratio["abba_geomeans"]), 1)
        self.assertAlmostEqual(ratio["abba_geomeans"][0], 1)
        even = suite.paired(runs, lambda r: r["ms"])["paired_B_over_A"]
        self.assertEqual(even["unblocked_pairs"], 0)
        self.assertEqual(len(even["abba_geomeans"]), 2)
        self.assertAlmostEqual(even["mad"], 0.225)
        metrics = dict.fromkeys(("decode_ms", "ttft_ms", "prefill_ms", "process_seconds"), stat)
        cases = {k: {"untraced": metrics} for k in ("ja", "code", "long_2048", "long_8192")}
        for key in ("long_2048", "long_8192"):
            cases[key]["trace"] = {"bins": [{"target_end": 1024, "tok_s": stat}],
                                   "comparison": {m: {"traced": stat} for m in ("decode_ms", "process_seconds")}}
        screen = suite.screen(cases)
        self.assertFalse(screen["untraced_regressions"])
        self.assertFalse(screen["trace_direction_changed"])
        for label in ("ja.ttft_ms", "long_2048@1024", "long_8192.trace.decode_ms"):
            self.assertIn(label, screen["order_disagreement"])
            self.assertIn(label, screen["mixed_pairs"])

    def test_no_masking_regressions_and_no_invalid_times(self):
        # Median of paired ratios, not ratio of two medians.
        runs = [dict(side=s, value=v) for s, v in zip("ABBAAB", [10, 11, 22, 20, 21, 10])]
        result = suite.paired(runs, lambda r: r["value"])
        self.assertAlmostEqual(result["paired_B_over_A"]["median"], 1.1)
        self.assertEqual(result["A"]["median"], 20)
        self.assertEqual(result["B"]["median"], 11)
        for bad in (float("inf"), float("nan"), -1, 0, True):
            with self.assertRaises(ValueError):
                suite.paired([dict(runs[0], value=bad)] + runs[1:], lambda r: r["value"])
        for invalid in (runs[:-1], runs[:2] * 3):
            with self.assertRaises(ValueError):
                suite.paired(invalid, lambda r: r["value"])
        for a, b in ((1e-300, 1e300), (1e300, 1e-300)):
            with self.assertRaises(ValueError):
                suite.paired([dict(runs[0], value=a), dict(runs[1], value=b), *runs[2:]], lambda r: r["value"])

    def test_tail_cannot_overrun_context_even_if_accept_totals_agree(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace"
            path.write_text("5 4 1 10.0 0 0 0 0\n")
            text = "speculation  2 rounds of 5, drafts accepted 4 of 4 (1.000)"
            with self.assertRaisesRegex(ValueError, "context"):
                suite.bench.decode_bins(path, text, 3, 1024, 11, context_left=3)


if __name__ == "__main__":
    unittest.main()
