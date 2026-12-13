# SPDX-FileCopyrightText: 2026 MistVVK and the Strata / XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pytest suite for opt-in RX 7800 XT Dynamic Vision Loan policy.

Ports XeStrata ``serve/test_vision_dynamic.py`` (commits ``c2f0c25`` / ``a257b0f``)
behaviors and adds RX 7800 XT Dual-OS VRAM loan/unload/fallback and 0-SSD
invariant verification.

    python3 -m pytest terminal/serve/test_vision_dynamic_rx7800xt.py -v
"""

from __future__ import annotations

import contextlib
import io
import os
import queue
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from terminal.serve import vision_dynamic_policy as vdp  # noqa: E402

# Minimal valid 1x1 RGB PNG fixture (identical to XeStrata test_vision_dynamic.py).
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
    b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)

TINY_PNG_2 = TINY_PNG + b"\x00"


class FakeEngine:
    """In-memory mock of StrataEngine supporting ``encode_images``."""

    def __init__(
        self,
        *,
        dynamic: bool = True,
        media_cache: bool = True,
        fail_msg: Optional[str] = None,
        tokens_per_image: int = 16,
    ) -> None:
        self.proc = object()
        self.info = {
            "vision_dynamic": "1" if dynamic else "0",
            "media_cache": "1" if media_cache else "0",
        }
        self.fail_msg = fail_msg
        self.tokens_per_image = tokens_per_image
        self.calls: List[tuple[int, bool, int, int]] = []
        self._seq = 0

    def encode_images(
        self,
        jobs: List[tuple[Path, Path]],
        *,
        register: bool = False,
        max_tokens: int = 0,
        min_tokens: int = 0,
        timeout: Optional[float] = None,
    ) -> List[str]:
        self.calls.append((len(jobs), register, max_tokens, min_tokens))
        if self.fail_msg is not None:
            raise ValueError(self.fail_msg)
        out: List[str] = []
        for _, dst in jobs:
            self._seq += 1
            Path(dst).write_bytes(b"SVE1" + f"img{self._seq:04d}".encode("ascii").ljust(16, b"\x00"))
            suffix = f" media=1-{self._seq}" if register else ""
            out.append(f"OK {self.tokens_per_image} 4 4 2560{suffix}")
        return out


@pytest.fixture
def cpu_sidecar_script(tmp_path: Path) -> Path:
    """Create an executable mock CPU vision sidecar that also records its env."""
    env_dump = tmp_path / "sidecar_env.txt"
    script = tmp_path / "cpu_reader.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        + textwrap.dedent(
            f"""
            import os
            import sys
            from pathlib import Path

            dump = Path({str(env_dump)!r})
            dump.write_text(
                "\\n".join(f"{{k}}={{v}}" for k, v in sorted(os.environ.items())),
                encoding="utf-8",
            )
            print("READY 2560", flush=True)
            for line in sys.stdin:
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0] == "ENC" and len(parts) == 3:
                    Path(parts[2]).write_bytes(b"SVE1" + b"\\x00" * 16)
                    print("OK 12 3 4 2560", flush=True)
                elif parts[0] == "ENCB" and len(parts) == 5:
                    Path(parts[4]).write_bytes(b"SVE1" + b"\\x00" * 16)
                    print("OK 12 3 4 2560", flush=True)
                elif parts[0] == "QUIT":
                    break
            """
        ),
        encoding="utf-8",
    )
    script.chmod(0o755)
    return script


def _make_controller(
    tmp_path: Path,
    cpu_script: Path,
    *,
    os_profile: str = "ubuntu_2404_display",
    opt_in: bool = True,
    env: Optional[Dict[str, str]] = None,
) -> vdp.DynamicVisionController:
    cfg = {
        "mode": "dynamic",
        "exe": str(cpu_script),
        "mmproj": str(tmp_path / "mmproj.gguf"),
        "model": str(tmp_path / "model.gguf"),
        "gpu": True,
        "max_tokens": 1024,
        "min_tokens": 256,
        "fallback": {"exe": str(cpu_script), "gpu": False, "max_tokens": 300},
    }
    return vdp.DynamicVisionController(
        cfg,
        os_profile=os_profile,
        opt_in=opt_in,
        env=env,
        work_dir=tmp_path / "vision_work",
    )


# ---------------------------------------------------------------------------
# 1. Ported XeStrata test_vision_dynamic.py behaviors
# ---------------------------------------------------------------------------


def test_batch_encode_cache_reuse_and_manifest_handles(tmp_path: Path, cpu_sidecar_script: Path) -> None:
    ctrl = _make_controller(tmp_path, cpu_sidecar_script, opt_in=True)
    try:
        eng = FakeEngine()
        ctrl.attach(eng)
        res1 = ctrl.encode_all([TINY_PNG])
        assert len(res1) == 1
        assert res1[0][1] == 16
        assert len(eng.calls) == 1
        assert eng.calls[0] == (1, True, 0, 0)
        assert ctrl.loan_state == "idle"
        assert ctrl.active_loan_mib == 0.0
        assert ctrl.loan_count == 1
        assert ctrl.refill_count == 1

        handles = ctrl.manifest_handles([res1[0][0]])
        assert handles == ["1-1"]
        assert vdp.format_svm1_manifest(handles) == b"SVM1\n1-1\n"

        # Repeat request reuses cached embedding and handle without invoking encode_images again.
        res2 = ctrl.encode_all([TINY_PNG])
        assert res2 == res1
        assert len(eng.calls) == 1

        # Handle invalidation drops stale handle.
        ctrl.invalidate_handles(["1-1"])
        assert ctrl.manifest_handles([res1[0][0]]) is None

        # Engine process epoch change clears all handles.
        res3 = ctrl.encode_all([TINY_PNG_2])
        assert ctrl.manifest_handles([res3[0][0]]) == ["1-2"]
        eng.proc = object()
        assert ctrl.manifest_handles([res3[0][0]]) is None
    finally:
        ctrl.shutdown()


def test_svm1_media_cache_miss_transparent_sve1_fallback(tmp_path: Path, cpu_sidecar_script: Path) -> None:
    ctrl = _make_controller(tmp_path, cpu_sidecar_script, opt_in=True)
    try:
        eng = FakeEngine()
        ctrl.attach(eng)
        res = ctrl.encode_all([TINY_PNG, TINY_PNG_2])
        src_paths = [p for p, _ in res]
        handles = ctrl.manifest_handles(src_paths)
        assert handles == ["1-1", "1-2"]

        emb_file = tmp_path / "combined.emb"
        emb_file.write_bytes(vdp.format_svm1_manifest(handles))
        assert emb_file.read_bytes().startswith(b"SVM1\n")

        retried = ctrl.handle_media_cache_miss(emb_file, src_paths, handles)
        assert retried is True
        assert ctrl.manifest_handles(src_paths) is None
        expected_bytes = b"".join(p.read_bytes() for p in src_paths)
        assert emb_file.read_bytes() == expected_bytes
        assert emb_file.read_bytes().startswith(b"SVE1")
    finally:
        ctrl.shutdown()


def test_no_room_falls_back_to_cpu_sidecar(tmp_path: Path, cpu_sidecar_script: Path) -> None:
    ctrl = _make_controller(tmp_path, cpu_sidecar_script, opt_in=True)
    try:
        eng = FakeEngine(fail_msg="no_room: cannot borrow enough VRAM")
        ctrl.attach(eng)
        res = ctrl.encode_all([TINY_PNG])
        assert ctrl.on_cpu is True
        assert res[0][1] == 12
        assert "no_room" in (ctrl.fallback_why or "")
        assert ctrl.loan_state == "idle"
        assert ctrl.active_loan_mib == 0.0
    finally:
        ctrl.shutdown()


def test_engine_without_vision_dynamic_falls_back_to_cpu(tmp_path: Path, cpu_sidecar_script: Path) -> None:
    ctrl = _make_controller(tmp_path, cpu_sidecar_script, opt_in=True)
    try:
        eng = FakeEngine(dynamic=False)
        ctrl.attach(eng)
        res = ctrl.encode_all([TINY_PNG])
        assert ctrl.on_cpu is True
        assert res[0][1] == 12
        assert len(eng.calls) == 0
        assert "without dynamic vision support" in (ctrl.fallback_why or "")
    finally:
        ctrl.shutdown()


def test_setup_dynamic_config_and_budget(tmp_path: Path) -> None:
    assert vdp.VISION_MODE_DEFAULTS["dynamic"]["reserve_mib"] == 0
    budget = vdp.resolve_vision_budget("high", None, "dynamic", 131072)
    assert budget["max_tokens"] == 4096
    assert budget["min_tokens"] == 256
    assert budget["cpu_max_tokens"] == 1024

    cfg = vdp.build_vision_config(
        tmp_path,
        tmp_path / "mm.gguf",
        tmp_path / "m.gguf",
        "dynamic",
        {"pci": "0000:03:00.0"},
        budget,
    )
    assert cfg["mode"] == "dynamic"
    assert cfg["gpu"] is True
    assert cfg["reserve_mib"] == 0
    assert cfg["fallback"]["gpu"] is False
    assert vdp.vision_label(cfg) == "the dynamic GPU encoder"
    assert vdp.vision_elastic_on({"vision": cfg, "args": []}) is False
    assert vdp.vram_elastic_on({"vision": cfg, "args": []}) is False


def test_multi_budget_batching_and_token_limit_rollback(tmp_path: Path, cpu_sidecar_script: Path) -> None:
    ctrl = _make_controller(tmp_path, cpu_sidecar_script, opt_in=True)
    try:
        eng = FakeEngine(tokens_per_image=20)
        ctrl.attach(eng)
        # Two distinct detail tiers -> two separate ENCM/ENCMB batches.
        res = ctrl.encode_all([TINY_PNG, TINY_PNG_2], details=["low", "high"])
        assert len(res) == 2
        assert len(eng.calls) == 2
        # low matches default (1024, 256) -> max_tokens=0 (ENCM); high -> (4096, 256) (ENCMB).
        assert eng.calls[0] == (1, True, 0, 0)
        assert eng.calls[1] == (1, True, 4096, 256)

        # Exceeding max_new_tokens rolls back newly cached entries & handles.
        with pytest.raises(vdp.ImageTokenLimitError):
            ctrl.encode_all([TINY_PNG + b"\x01"], max_new_tokens=10)
        assert len(ctrl.cache) == 2
    finally:
        ctrl.shutdown()


def test_encode_images_wire_protocol(tmp_path: Path) -> None:
    class DummyProc:
        def __init__(self) -> None:
            self.stdin = io.StringIO()

        def poll(self) -> Optional[int]:
            return None

    proc = DummyProc()
    q: queue.Queue[Optional[str]] = queue.Queue()
    q.put("ENC OK 16 4 4 12.5 media=1-7")
    img = tmp_path / "a.img"
    out = tmp_path / "a.part"

    replies = vdp.encode_images_wire(proc, q, [(img, out)], register=True, max_tokens=4096, min_tokens=256)
    assert replies == ["OK 16 4 4 12.5 media=1-7"]
    assert proc.stdin.getvalue().startswith(f"ENCMB 4096 256 {img} {out}\n")

    # Space in path is rejected.
    with pytest.raises(ValueError, match="invalid image encode paths"):
        vdp.encode_images_wire(proc, q, [(tmp_path / "bad path.img", out)])

    # ENC ERR raises ValueError.
    q2: queue.Queue[Optional[str]] = queue.Queue()
    q2.put("ENC ERR no_room: cannot lend")
    with pytest.raises(ValueError, match="no_room"):
        vdp.encode_images_wire(proc, q2, [(img, out)], register=True)

    # EOF raises EngineDiedError.
    q3: queue.Queue[Optional[str]] = queue.Queue()
    q3.put(None)
    with pytest.raises(vdp.EngineDiedError):
        vdp.encode_images_wire(proc, q3, [(img, out)])


# ---------------------------------------------------------------------------
# 2. Strictly opt-in default OFF & CLI flag resolution
# ---------------------------------------------------------------------------


def test_strictly_opt_in_default_off(tmp_path: Path, cpu_sidecar_script: Path) -> None:
    cfg = {
        "args": ["--ctx", "32768"],
        "vision": {
            "mode": "dynamic",
            "mmproj": str(tmp_path / "mmproj.gguf"),
            "gpu": True,
            "max_tokens": 1024,
            "min_tokens": 256,
        },
    }
    # Default opt_in=False keeps dynamic vision OFF even if cfg has mode="dynamic".
    assert vdp.DEFAULT_VISION_DYNAMIC_ENABLED is False
    assert vdp.is_vision_dynamic_enabled(cfg) is False

    plan = vdp.resolve_dynamic_cli_flags(cfg, os_profile="ubuntu_2404_display")
    assert plan.enabled is False
    assert plan.mode == "off"
    assert plan.env["STRATA_VISION_DYNAMIC"] == "0"
    assert "--vision-mmproj" not in plan.args

    # Controller constructed without opt_in=True refuses encode_all.
    ctrl = _make_controller(tmp_path, cpu_sidecar_script, opt_in=False)
    try:
        assert ctrl.enabled is False
        assert ctrl.mode == "off"
        assert ctrl.env["STRATA_VISION_DYNAMIC"] == "0"
        with pytest.raises(RuntimeError, match="opt-in required"):
            ctrl.encode_all([TINY_PNG])
    finally:
        ctrl.shutdown()


def test_opt_in_cli_flag_resolution_zero_idle_reserve(tmp_path: Path) -> None:
    cfg = {
        "cwd": str(tmp_path),
        "args": ["--ctx", "131072"],
        "vision": {
            "mode": "dynamic",
            "mmproj": "models/mmproj.gguf",
            "gpu": True,
            "max_tokens": 4096,
            "min_tokens": 256,
        },
    }
    plan = vdp.resolve_dynamic_cli_flags(
        cfg,
        cli_vision="dynamic",
        os_profile="ubuntu_2404_headless",
    )
    assert plan.enabled is True
    assert plan.mode == "dynamic"
    assert plan.reserve_mib == 0
    assert plan.safe_cap_mib == 15872
    assert plan.usable_ceiling_mib == 15360
    assert "--vision" in plan.args
    assert "--vram-reserve-mib" not in plan.args
    mm_idx = plan.args.index("--vision-mmproj") + 1
    assert os.path.isabs(plan.args[mm_idx])
    assert Path(plan.args[mm_idx]).parts[-2:] == ("models", "mmproj.gguf")
    assert "--vision-max-tokens" in plan.args
    assert plan.args[plan.args.index("--vision-max-tokens") + 1] == "4096"
    assert "--vision-min-tokens" in plan.args
    assert plan.args[plan.args.index("--vision-min-tokens") + 1] == "256"
    assert plan.env["STRATA_VISION_DYNAMIC"] == "1"


# ---------------------------------------------------------------------------
# 3. RX 7800 XT Dual-OS VRAM caps (512 MiB margin), loan, unload & fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("os_profile", "expected_canonical", "expected_cap", "expected_ceiling"),
    [
        ("ubuntu_2404_display", "linux-display", 15360, 14848),
        ("ubuntu_2404_headless", "linux-headless", 15872, 15360),
        ("windows_11_wddm", "win11-wddm", 14848, 14336),
        ("unknown-os", "win11-wddm", 14848, 14336),
    ],
)
def test_rx7800xt_dual_os_vram_caps_and_512mib_margin(
    os_profile: str,
    expected_canonical: str,
    expected_cap: int,
    expected_ceiling: int,
) -> None:
    budget = vdp.evaluate_vram_loan(
        os_profile=os_profile,
        resident_vram_mib=13000.0,
        requested_loan_mib=1060.0,
        borrowable_tail_mib=1200.0,
    )
    assert budget.os_profile == expected_canonical
    assert budget.safe_cap_mib == expected_cap
    assert budget.margin_mib == 512
    assert budget.usable_ceiling_mib == expected_ceiling
    assert budget.can_loan is True
    assert budget.projected_peak_mib <= expected_ceiling


def test_rx7800xt_dual_os_loan_succeeds_headless_but_falls_back_win11(
    tmp_path: Path, cpu_sidecar_script: Path
) -> None:
    # 14600 MiB resident fits under ubuntu_2404_headless (ceiling 15360 MiB) with 600 MiB tail borrow,
    # but exceeds windows_11_wddm ceiling (14336 MiB) -> immediate CPU fallback without touching GPU.
    headless = _make_controller(tmp_path / "headless", cpu_sidecar_script, os_profile="ubuntu_2404_headless")
    win11 = _make_controller(tmp_path / "win11", cpu_sidecar_script, os_profile="windows_11_wddm")
    try:
        eng_headless = FakeEngine()
        headless.attach(eng_headless)
        res_h = headless.encode_all([TINY_PNG], resident_vram_mib=14600.0, borrowable_tail_mib=600.0)
        assert res_h[0][1] == 16
        assert headless.on_cpu is False
        assert headless.last_loan_budget is not None
        assert headless.last_loan_budget.can_loan is True
        assert headless.last_loan_budget.projected_peak_mib <= 15360
        assert headless.active_loan_mib == 0.0
        assert headless.loan_state == "idle"

        eng_win11 = FakeEngine()
        win11.attach(eng_win11)
        res_w = win11.encode_all([TINY_PNG], resident_vram_mib=14600.0, borrowable_tail_mib=600.0)
        assert res_w[0][1] == 12  # served by CPU sidecar
        assert win11.on_cpu is True
        assert len(eng_win11.calls) == 0  # pre-flight guard prevented GPU OOM
        assert win11.last_loan_budget is not None
        assert win11.last_loan_budget.can_loan is False
        assert "no_room" in (win11.fallback_why or "")
    finally:
        headless.shutdown()
        win11.shutdown()


def test_rx7800xt_display_insufficient_tail_triggers_cpu_fallback_and_unload_resets(
    tmp_path: Path, cpu_sidecar_script: Path
) -> None:
    ctrl = _make_controller(tmp_path, cpu_sidecar_script, os_profile="ubuntu_2404_display")
    try:
        eng = FakeEngine()
        ctrl.attach(eng)
        # Ceiling 14848 MiB; resident 14500 MiB -> headroom 348 MiB; loan ~1060 MiB needs ~712 MiB borrow,
        # but only 200 MiB tail is borrowable -> pre-flight no_room -> CPU fallback.
        res = ctrl.encode_all([TINY_PNG], resident_vram_mib=14500.0, borrowable_tail_mib=200.0)
        assert ctrl.on_cpu is True
        assert res[0][1] == 12
        assert len(eng.calls) == 0

        # Explicit unload releases CPU sidecar, clears handles, and guarantees 0 idle VRAM.
        ctrl.unload()
        assert ctrl.proc is None
        assert ctrl.on_cpu is False
        assert ctrl.active_loan_mib == 0.0
        assert ctrl.loan_state == "idle"
        assert ctrl.engine is None

        # Re-attaching an engine with enough headroom restores dynamic GPU loan.
        eng2 = FakeEngine()
        ctrl.attach(eng2)
        res2 = ctrl.encode_all([TINY_PNG_2], resident_vram_mib=13200.0, borrowable_tail_mib=1024.0)
        assert ctrl.on_cpu is False
        assert res2[0][1] == 16
        assert len(eng2.calls) == 1
        assert ctrl.active_loan_mib == 0.0
    finally:
        ctrl.shutdown()


# ---------------------------------------------------------------------------
# 4. 0-SSD & precision invariants (STRATA_HC_Q8=0, STRATA_KV_FP8=0, STRATA_DRIVE_TEMP unset)
# ---------------------------------------------------------------------------


def test_0ssd_and_precision_invariants_enforced_in_env_and_sidecar(
    tmp_path: Path, cpu_sidecar_script: Path
) -> None:
    poisoned_env = {
        "PATH": os.environ.get("PATH", ""),
        "STRATA_HC_Q8": "1",
        "STRATA_KV_FP8": "1",
        "STRATA_DRIVE_TEMP": "/mnt/nvme/ssd_spill_forbidden",
    }
    if os.name == "nt":
        for win_key in ("SYSTEMROOT", "COMSPEC"):
            if win_key in os.environ:
                poisoned_env[win_key] = os.environ[win_key]
    sanitized, unset_env = vdp.build_rx7800xt_vision_env(
        "ubuntu_2404_display",
        base_env=poisoned_env,
        dynamic_enabled=True,
    )
    assert sanitized["STRATA_HC_Q8"] == "0"
    assert sanitized["STRATA_KV_FP8"] == "0"
    assert sanitized["STRATA_HIP_SAFE_CAP_MIB"] == "15360"
    assert sanitized["STRATA_VISION_VRAM_MARGIN_MIB"] == "512"
    assert sanitized["STRATA_VISION_DYNAMIC"] == "1"
    assert "STRATA_DRIVE_TEMP" not in sanitized
    assert unset_env == ("STRATA_DRIVE_TEMP",)

    # Verify the spawned CPU fallback sidecar also inherits the sanitized 0-SSD env.
    ctrl = _make_controller(
        tmp_path,
        cpu_sidecar_script,
        os_profile="ubuntu_2404_display",
        opt_in=True,
        env=poisoned_env,
    )
    try:
        eng = FakeEngine(fail_msg="no_room: trigger sidecar spawn")
        ctrl.attach(eng)
        res = ctrl.encode_all([TINY_PNG])
        assert res[0][1] == 12
        env_dump_path = tmp_path / "sidecar_env.txt"
        assert env_dump_path.is_file()
        sidecar_env = dict(
            line.split("=", 1)
            for line in env_dump_path.read_text(encoding="utf-8").splitlines()
            if "=" in line
        )
        assert sidecar_env["STRATA_HC_Q8"] == "0"
        assert sidecar_env["STRATA_KV_FP8"] == "0"
        assert sidecar_env["STRATA_HIP_SAFE_CAP_MIB"] == "15360"
        assert "STRATA_DRIVE_TEMP" not in sidecar_env
    finally:
        ctrl.shutdown()
