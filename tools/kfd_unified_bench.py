#!/usr/bin/env python3
"""Unified Codex + AGY KFD Benchmark & Gate Runner (gfx1101).

Enforces identical conditions across Codex and AGY so benchmark numbers never diverge:
  - Identical target + draft GGUF SHA-256 (aborts on mismatch)
  - Binary + HSACO SHA-256 recording
  - Identical fixed-length + chat + short Needle (+ optional SWA-wrap) prompts
  - Both individual-prompt and summed-stage tok/s reporting
  - Output text SHA-256 parity check against baseline JSON
  - Optional full-vocab KL=0 check via tools/verify_kld_gate.py:compute_row_kl
  - 50 ms device VRAM/GTT + process RSS peak sampling & /proc/vmstat swap delta (0 B swap)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import tempfile
import sys
import threading
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

try:
    from rx7800xt_glimmer_i8_quality_gate import NEEDLE_CASES  # noqa: E402
except ImportError:
    NEEDLE_CASES = []

try:
    from verify_kld_gate import compute_row_kl  # noqa: E402
except ImportError:
    compute_row_kl = None

EXPECTED_TARGET_SHA256 = "ba47aae11691b819069a15b79110d75e0d8444dddf0fa4d62d2155dbea3a4e50"
EXPECTED_DRAFT_SHA256 = "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2"
VOCAB_SIZE = 202048

PREFILL_RE = re.compile(r"Prefill:\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)")
DECODE_RE = re.compile(r"Decode\s*:\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s")
DFLASH_RE = re.compile(
    r"avg_accept=([\d.]+)\s+tok/r\s*\|\s*([\d.]+)\s+ms/r\s*\(draft=([\d.]+)\s+verify=([\d.]+)"
)

WRAP_PROMPT = (
    "The passphrase is STONE-4057. Retain it.\n"
    + "idle " * 2060
    + "\nWhat was the passphrase? Reply only with the passphrase."
)


def sha256_file(path: pathlib.Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def read_pswp() -> dict[str, int]:
    out: dict[str, int] = {"pswpin": 0, "pswpout": 0}
    try:
        for line in pathlib.Path("/proc/vmstat").read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] in out:
                out[parts[0]] = int(parts[1])
    except OSError:
        pass
    return out


def read_drm_bytes(card_glob: str, filename: str) -> int:
    for p in sorted(pathlib.Path("/sys/class/drm").glob(f"{card_glob}/device/{filename}")):
        try:
            return int(p.read_text().strip())
        except (OSError, ValueError):
            continue
    return 0


def read_proc_rss_bytes(pid: int) -> int:
    try:
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def run_with_telemetry(
    cmd: list[str],
    env: dict[str, str],
    card_glob: str = "card1",
    poll_s: float = 0.05,
) -> tuple[str, str, dict[str, int]]:
    pswp_before = read_pswp()
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak = {"vram_bytes": 0, "gtt_bytes": 0, "rss_bytes": 0}
    stop = threading.Event()

    def sampler() -> None:
        while not stop.is_set():
            peak["vram_bytes"] = max(peak["vram_bytes"], read_drm_bytes(card_glob, "mem_info_vram_used"))
            peak["gtt_bytes"] = max(peak["gtt_bytes"], read_drm_bytes(card_glob, "mem_info_gtt_used"))
            peak["rss_bytes"] = max(peak["rss_bytes"], read_proc_rss_bytes(proc.pid))
            time.sleep(poll_s)

    t = threading.Thread(target=sampler, daemon=True)
    t.start()
    stdout, stderr = proc.communicate()
    stop.set()
    t.join(timeout=1.0)
    pswp_after = read_pswp()

    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{stderr[-2000:]}")

    peak["pswpin_delta"] = pswp_after["pswpin"] - pswp_before["pswpin"]
    peak["pswpout_delta"] = pswp_after["pswpout"] - pswp_before["pswpout"]
    return stdout, stderr, peak


def parse_stats(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    marker = re.search(r"(?m)^[ \t]*Output[ \t]*: ?", stdout)
    if not marker:
        raise ValueError("Missing KFD output marker")
    for line in stdout[:marker.start()].splitlines():
        if m := re.search(r"Global KV budget=(\d+) fp16_rows=(\d+) compressed=([01])", line):
            out.update(global_budget_bytes=int(m[1]), fp16_rows=int(m[2]), compressed=bool(int(m[3])))
        if m := PREFILL_RE.search(line):
            out.update(prefill_tok=int(m.group(1)), prefill_ms=float(m.group(2)), prefill_tok_s=float(m.group(3)))
        elif m := DECODE_RE.search(line):
            out.update(decode_tok=int(m.group(1)), decode_ms=float(m.group(2)), decode_tok_s=float(m.group(3)))
        elif m := DFLASH_RE.search(line):
            out.update(
                avg_accept=float(m.group(1)),
                round_ms=float(m.group(2)),
                draft_ms=float(m.group(3)),
                verify_ms=float(m.group(4)),
            )
        elif m := re.search(r"amd_vram=([\d.]+)\s+MiB\s*\|\s*nv_vram=([\d.]+)\s+MiB", line):
            out.update(
                hetero_amd_vram_mib=float(m.group(1)),
                hetero_nv_vram_mib=float(m.group(2)),
            )
    body = stdout[marker.end():].removesuffix("\n")
    out["output_sha256"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    out["output_text"] = body
    return out


def aggregate_rates(records: list[dict[str, Any]]) -> dict[str, float]:
    p_tok = sum(r.get("prefill_tok", 0) for r in records)
    p_ms = sum(r.get("prefill_ms", 0.0) for r in records)
    d_tok = sum(r.get("decode_tok", 0) for r in records)
    d_ms = sum(r.get("decode_ms", 0.0) for r in records)
    return {
        "prefill_tok": p_tok,
        "prefill_ms": round(p_ms, 3),
        "prefill_summed_tok_s": round(p_tok / (p_ms / 1000.0), 3) if p_ms > 0 else 0.0,
        "decode_tok": d_tok,
        "decode_ms": round(d_ms, 3),
        "decode_summed_tok_s": round(d_tok / (d_ms / 1000.0), 3) if d_ms > 0 else 0.0,
        "total_stage_ms": round(p_ms + d_ms, 3),
    }


def load_prompt_suites(depth_json: pathlib.Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads(depth_json.read_text())
    fixed = [{"id": f"r{i}", "prompt": data["depth"][4 * i]["prompt"]} for i in range(4)]
    chat = [
        {"id": f"c{i}", "prompt": next(x["prompt"] for x in data["chat"] if x["run"] == f"chat-tree-{i}")}
        for i in range(6)
    ]
    return fixed, chat


def run_kl_probe(
    probe_dir: pathlib.Path,
    depth_json: pathlib.Path,
    cand_flags: list[str],
    kl_tol: float,
    require_exact_zero: bool,
) -> list[dict[str, Any]]:
    if compute_row_kl is None:
        raise RuntimeError("verify_kld_gate.compute_row_kl unavailable")
    import numpy as np  # local import so timing-only mode has zero numpy dependency

    data = json.loads(depth_json.read_text())
    results: list[dict[str, Any]] = []
    for case in data["quality"]:
        if "forced" not in case:
            continue
        prompt = next(x["prompt"] for x in data["chat"] if x["run"] == f"chat-tree-{case['case']}")
        seq = np.asarray(case["forced"], dtype="<i4")

        def run_one(flags: list[str], full_head: bool) -> Any:
            env = os.environ.copy()
            env.pop("FULL_HEAD", None)
            if full_head:
                env["FULL_HEAD"] = "1"
            cmd = [
                str(probe_dir / "runner"),
                "--hsaco-dir",
                str(probe_dir),
                "--chat",
                "--dflash2",
                "tree",
                "--max-tokens",
                "1",
                "--prompt",
                prompt,
                *flags,
            ]
            p = subprocess.run(cmd, env=env, input=seq.tobytes(), capture_output=True, check=True)
            arr = np.frombuffer(p.stderr, dtype="<f4").reshape(17, VOCAB_SIZE)
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite logits on case {case['case']}")
            return arr

        ref = run_one(["--prefill1"], full_head=True)
        cand = run_one(cand_flags, full_head=False)
        kls = [compute_row_kl(memoryview(a), memoryview(b)) for a, b in zip(ref, cand)]
        max_kl = max(kls)
        identical = int((ref == cand).all(axis=1).sum())
        passed = (max_kl == 0.0 and identical == 17) if require_exact_zero else (max_kl <= kl_tol)
        results.append(
            {
                "case": case["case"],
                "max_kl": max_kl,
                "identical_rows": identical,
                "argmax_match": int((ref.argmax(1) == cand.argmax(1)).sum()),
                "pass": passed,
            }
        )
    return results



def verify_sha256(path: pathlib.Path, expected_hex: str) -> tuple[bool, str]:
    actual = sha256_file(path)
    if not expected_hex:
        return True, actual
    return actual.lower() == expected_hex.lower(), actual


def evaluate_run_gates(
    runs: list[dict[str, Any]],
    *,
    max_vram_mib: float = 15872.0,
) -> dict[str, bool]:
    vram_ok = all(float(r.get("peak_vram_mib", 0.0)) <= max_vram_mib and bool(r.get("vram_ok", True)) for r in runs)
    swap_ok = all(int(r.get("swap_delta", 0)) == 0 and bool(r.get("swap_ok", True)) for r in runs)
    return {"vram_ok": vram_ok, "swap_ok": swap_ok}


def evaluate_report_gates(
    all_runs: list[dict[str, Any]],
    *,
    baseline_mismatches: list[str],
    kl_results: list[dict[str, Any]],
    max_vram_mib: float = 15872.0,
) -> dict[str, bool | None]:
    base = evaluate_run_gates(all_runs, max_vram_mib=max_vram_mib)
    return {
        **base,
        "hash_parity_ok": len(baseline_mismatches) == 0,
        "kl_ok": all(bool(r.get("pass", False)) for r in kl_results) if kl_results else None,
        "needle_ok": all(r["needle_ok"] for r in all_runs if "needle_ok" in r)
            if any("needle_ok" in r for r in all_runs) else None,
    }


def build_report(
    *,
    variant: str,
    dflash2: str,
    ctx: int,
    shortlist: int,
    hashes: dict[str, Any],
    kv_2bit: bool = False,
    gpu2: str = "off",
    ffn_split_nv: int = 0,
    fixed_runs: list[dict[str, Any]],
    chat_runs: list[dict[str, Any]],
    needle_runs: list[dict[str, Any]],
    wrap_runs: list[dict[str, Any]],
    kl_results: list[dict[str, Any]],
    baseline_mismatches: list[str],
    max_vram_mib: float = 15872.0,
) -> dict[str, Any]:
    all_runs = [*fixed_runs, *chat_runs, *needle_runs, *wrap_runs]
    return {
        "schema_version": 2,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "variant": variant,
        "dflash2": dflash2,
        "ctx": ctx,
        "shortlist": shortlist,
        "kv_2bit": kv_2bit,
        "gpu2": gpu2,
        "ffn_split_nv": ffn_split_nv,
        "hashes": hashes,
        "fixed": fixed_runs,
        "fixed_aggregate": aggregate_rates(fixed_runs),
        "chat": chat_runs,
        "chat_aggregate": aggregate_rates(chat_runs),
        "needle": needle_runs,
        "wrap": wrap_runs,
        "kl_probe": kl_results,
        "baseline_hash_mismatches": baseline_mismatches,
        "gates": evaluate_report_gates(
            all_runs,
            baseline_mismatches=baseline_mismatches,
            kl_results=kl_results,
            max_vram_mib=max_vram_mib,
        ),
    }


def run_self_test() -> int:
    """Hardware-free self-test exercising SHA-256, KL, rate aggregation, and VRAM/swap gates."""
    with tempfile.TemporaryDirectory(prefix="kfd_unified_bench_selftest_") as td:
        f = pathlib.Path(td) / "sample.bin"
        f.write_bytes(b"strata-rx7800xt-gfx1101")
        ok, digest = verify_sha256(f, "")
        assert ok and len(digest) == 64
        ok2, _ = verify_sha256(f, digest)
        ok3, _ = verify_sha256(f, "0" * 64)
        assert ok2 and not ok3

    # Exact-zero KL on identical logits, positive KL on shifted logits
    import array
    a = array.array("f", [1.0, 2.5, -0.5, 0.25])
    b = array.array("f", [1.0, 2.5, -0.5, 0.25])
    c = array.array("f", [0.1, 0.2, 3.0, -1.0])
    assert compute_row_kl(memoryview(a), memoryview(b)) == 0.0
    assert compute_row_kl(memoryview(a), memoryview(c)) > 0.1

    # Aggregate rates & gate evaluation (pass + fail cases)
    assert parse_stats("time 10\n  Output : a\nb\n")["output_text"] == "a\nb"
    assert parse_stats("Output: a\nb\n")["output_sha256"] == parse_stats("  Output : a\nb\n")["output_sha256"]
    failed = evaluate_report_gates([{"needle_ok": False}], baseline_mismatches=[], kl_results=[])
    assert failed["needle_ok"] is False and failed["kl_ok"] is None
    good_runs = [
        {
            "id": "p0",
            "prefill_tok": 128,
            "prefill_ms": 500.0,
            "decode_tok": 128,
            "decode_ms": 1600.0,
            "peak_vram_mib": 15837.04,
            "swap_delta": 0,
            "vram_ok": True,
            "swap_ok": True,
        },
        {
            "id": "p1",
            "prefill_tok": 128,
            "prefill_ms": 500.0,
            "decode_tok": 128,
            "decode_ms": 1600.0,
            "peak_vram_mib": 15100.0,
            "swap_delta": 0,
            "vram_ok": True,
            "swap_ok": True,
        },
    ]
    rep = build_report(
        variant="default",
        dflash2="tree",
        ctx=4096,
        shortlist=49152,
        hashes={"model": EXPECTED_TARGET_SHA256, "draft_model": EXPECTED_DRAFT_SHA256},
        fixed_runs=good_runs,
        chat_runs=[],
        needle_runs=[{"needle_ok": True}],
        wrap_runs=[],
        kl_results=[{"case": "c0", "max_kl": 0.0, "pass": True}],
        baseline_mismatches=[],
    )
    assert all(rep["gates"].values()), f"Expected all gates pass: {rep['gates']}"
    assert rep["fixed_aggregate"]["decode_tok"] == 256 and rep["fixed_aggregate"]["prefill_tok"] == 256

    bad_vram = [{**good_runs[0], "peak_vram_mib": 15900.0, "vram_ok": False}]
    bad_swap = [{**good_runs[0], "swap_delta": 4, "swap_ok": False}]
    assert not evaluate_run_gates(bad_vram)["vram_ok"]
    assert not evaluate_run_gates(bad_swap)["swap_ok"]
    assert not evaluate_report_gates(good_runs, baseline_mismatches=["p0"], kl_results=[])["hash_parity_ok"]
    assert not evaluate_report_gates(good_runs, baseline_mismatches=[], kl_results=[{"pass": False}])["kl_ok"]
    rep_w3 = build_report(
        variant="prefill64",
        dflash2="tree32",
        ctx=1048576,
        shortlist=49152,
        hashes={"model": EXPECTED_TARGET_SHA256, "draft_model": EXPECTED_DRAFT_SHA256},
        kv_2bit=True,
        gpu2="cuda",
        ffn_split_nv=26,
        fixed_runs=good_runs,
        chat_runs=[],
        needle_runs=[],
        wrap_runs=[],
        kl_results=[],
        baseline_mismatches=[],
    )
    assert rep_w3["variant"] == "prefill64" and rep_w3["dflash2"] == "tree32" and rep_w3["kv_2bit"] is True
    assert rep_w3["gpu2"] == "cuda" and rep_w3["ffn_split_nv"] == 26
    ps = parse_stats("[HETERO 2GPU STATS] amd_vram=12911.7 MiB | nv_vram=1851.5 MiB\nOutput: ok\n")
    assert ps["hetero_amd_vram_mib"] == 12911.7 and ps["hetero_nv_vram_mib"] == 1851.5
    print("[PASS] kfd_unified_bench.py --self-test (SHA-256, KL, aggregate_rates, VRAM/swap/hash/KL + Wave3 + 2GPU flags)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", type=pathlib.Path, default=REPO_ROOT / "build-kfd-native/strata-glimmer-kfd")
    ap.add_argument("--hsaco-dir", type=pathlib.Path, default=REPO_ROOT / "build-kfd-native-hsaco/hsaco")
    ap.add_argument("--self-test", action="store_true", help="Run hardware-free unit self-test and exit")
    ap.add_argument("--model", type=pathlib.Path, default=None)
    ap.add_argument("--draft-model", type=pathlib.Path, default=None)
    ap.add_argument("--expected-model-sha256", default=EXPECTED_TARGET_SHA256)
    ap.add_argument("--expected-draft-sha256", default=EXPECTED_DRAFT_SHA256)
    ap.add_argument(
        "--depth-json",
        type=pathlib.Path,
        default=REPO_ROOT / "docs/bench-results/kfd-depth-20261224/results.json",
    )
    ap.add_argument("--variant", default="default", choices=["default", "prefill1", "prefill16", "prefill32", "prefill64"])
    ap.add_argument("--dflash2", default="tree", choices=["off", "on", "tree", "tree-chain", "tree32"])
    ap.add_argument("--kv-2bit", action="store_true", help="Enable Wave D 2-bit global KV cache mode")
    ap.add_argument("--gpu2", default="off", choices=["off", "cuda", "auto"], help="Heterogeneous 2nd GPU mode (RTX 3060 sm_86)")
    ap.add_argument("--ffn-split-nv", type=int, default=0, help="FFN intermediate 256-blocks to offload to RTX 3060 (0=auto)")
    ap.add_argument("--gpu2-fp32-d2h", action="store_true", help="Use exact FP32 D2H instead of FP16 D2H on --gpu2")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--shortlist", type=int, default=49152)
    ap.add_argument("--card", default="card1")
    ap.add_argument("--include-wrap", action="store_true")
    ap.add_argument("--max-vram-mib", type=float, default=15872.0)
    ap.add_argument("--baseline-json", type=pathlib.Path, default=None)
    ap.add_argument("--probe-dir", type=pathlib.Path, default=None)
    ap.add_argument("--kl-tol", type=float, default=0.0)
    ap.add_argument("--output", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.model is None or args.draft_model is None or args.output is None:
        ap.error("--model, --draft-model, and --output are required unless --self-test is passed")

    if "GPU_MAX_HW_QUEUES" in os.environ:
        raise SystemExit(
            f"FORBIDDEN ENV: GPU_MAX_HW_QUEUES={os.environ['GPU_MAX_HW_QUEUES']} must be unset (see SSOT ledger)"
        )

    model_sha = sha256_file(args.model)
    draft_sha = sha256_file(args.draft_model)
    if args.expected_model_sha256 and model_sha != args.expected_model_sha256:
        raise SystemExit(f"TARGET SHA-256 MISMATCH: {model_sha} != {args.expected_model_sha256}")
    if args.expected_draft_sha256 and draft_sha != args.expected_draft_sha256:
        raise SystemExit(f"DRAFT SHA-256 MISMATCH: {draft_sha} != {args.expected_draft_sha256}")

    hashes = {
        "model": model_sha,
        "draft_model": draft_sha,
        "binary": sha256_file(args.binary),
        "hsaco": {p.name: sha256_file(p) for p in sorted(args.hsaco_dir.glob("*.hsaco"))},
    }

    variant_flags = [] if args.variant == "default" else [f"--{args.variant}"]
    if args.kv_2bit:
        variant_flags.append("--kv-2bit")
    if args.gpu2 != "off":
        variant_flags.extend(["--gpu2", args.gpu2])
    if args.ffn_split_nv > 0:
        variant_flags.extend(["--ffn-split-nv", str(args.ffn_split_nv)])
    if args.gpu2_fp32_d2h:
        variant_flags.append("--gpu2-fp32-d2h")
    fixed_prompts, chat_prompts = load_prompt_suites(args.depth_json)
    env = os.environ.copy()

    def run_case(cid: str, prompt: str, extra: list[str], expect_substr: str | None = None) -> dict[str, Any]:
        cmd = [
            str(args.binary),
            "--model",
            str(args.model),
            "--dflash2-model",
            str(args.draft_model),
            "--hsaco-dir",
            str(args.hsaco_dir),
            "--prompt",
            prompt,
            "--dflash2",
            args.dflash2,
            "--ctx",
            str(args.ctx),
            "--df2-shortlist",
            str(args.shortlist),
            *variant_flags,
            *extra,
        ]
        stdout, _, peak = run_with_telemetry(cmd, env=env, card_glob=args.card)
        stats = parse_stats(stdout)
        vram_mib = round(peak["vram_bytes"] / (1024 * 1024), 2)
        swap_delta = peak["pswpin_delta"] + peak["pswpout_delta"]
        rec: dict[str, Any] = {
            "id": cid,
            **{k: v for k, v in stats.items() if k != "output_text"},
            "peak_vram_mib": vram_mib,
            "peak_gtt_mib": round(peak["gtt_bytes"] / (1024 * 1024), 2),
            "peak_rss_mib": round(peak["rss_bytes"] / (1024 * 1024), 2),
            "swap_delta": swap_delta,
            "vram_ok": vram_mib <= args.max_vram_mib,
            "swap_ok": swap_delta == 0,
        }
        if expect_substr is not None:
            rec["needle_ok"] = expect_substr in stats.get("output_text", "")
        return rec

    if len(NEEDLE_CASES) != 3:
        raise RuntimeError("Expected all three Needle cases")
    fixed_runs = [run_case(p["id"], p["prompt"], ["--max-tokens", "129"]) for p in fixed_prompts]
    chat_runs = [run_case(p["id"], p["prompt"], ["--chat", "--max-tokens", "96"]) for p in chat_prompts]
    needle_runs = [
        run_case(
            f"needle_{i}",
            c["prompt"] if isinstance(c, dict) else c[2],
            ["--chat", "--max-tokens", "64"],
            expect_substr=c.get("expected") if isinstance(c, dict) else c[1],
        )
        for i, c in enumerate(NEEDLE_CASES)
    ]
    wrap_runs = [run_case("swa_wrap_2132", WRAP_PROMPT, ["--chat", "--max-tokens", "32"])] if args.include_wrap else []

    baseline_mismatches: list[str] = []
    if args.baseline_json:
        base = json.loads(args.baseline_json.read_text())
        if base.get("schema_version") != 2:
            raise ValueError("Regenerate baseline with output-only hashes (schema 2)")
        base_map = {r["id"]: r.get("output_sha256") for k in ("fixed", "chat", "needle", "wrap") for r in base.get(k, [])}
        for r in [*fixed_runs, *chat_runs, *needle_runs, *wrap_runs]:
            if base_map.get(r["id"]) != r["output_sha256"]:
                baseline_mismatches.append(r["id"])

    kl_results = (
        run_kl_probe(args.probe_dir, args.depth_json, variant_flags, args.kl_tol, args.kl_tol == 0.0)
        if args.probe_dir
        else []
    )

    report = build_report(
        variant=args.variant, dflash2=args.dflash2, ctx=args.ctx, shortlist=args.shortlist,
        kv_2bit=args.kv_2bit, gpu2=args.gpu2, ffn_split_nv=args.ffn_split_nv,
        hashes=hashes, fixed_runs=fixed_runs, chat_runs=chat_runs,
        needle_runs=needle_runs, wrap_runs=wrap_runs, kl_results=kl_results,
        baseline_mismatches=baseline_mismatches, max_vram_mib=args.max_vram_mib,
    )
    if not args.baseline_json:
        report["gates"]["hash_parity_ok"] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"fixed_aggregate": report["fixed_aggregate"], "chat_aggregate": report["chat_aggregate"], "gates": report["gates"]}, indent=2))
    return 0 if False not in report["gates"].values() else 1


if __name__ == "__main__":
    raise SystemExit(main())
