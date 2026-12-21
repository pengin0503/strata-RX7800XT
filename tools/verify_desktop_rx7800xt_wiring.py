#!/usr/bin/env python3
"""Track 10: Desktop RX 7800 XT Wiring Readiness CI Gate.

Pure Python 3 standard-library audit verifying that the Linux Desktop App
optimization stack for pengin0503/strata-RX7800XT is wired end-to-end without
silent disconnects:
  1. `app/host/server/rx7800xt/router.mjs` exposes all 5 required routes.
  2. `app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx` mounts `Rx7800XtMixDesktopBar`.
  3. `app/host/src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx` mounts `Rx7800XtLinuxPreflightCard`.
  4. `app/host/src/lib/mixServeDesktopBridge.mjs` exports all 4 presets and never emits `--kv fp8`.
  5. `tools/RX7800XT-LINUX-ONECLICK-SETUP.sh` and `tools/LAUNCH-TAURI-DESKTOP-LINUX.sh`
     exist and enforce `STRATA_KV_FP8="0"` (directly or via launcher delegation).
  6. Optionally (`--check-git`), verifies `engine/include/strata/` is untouched.

Exit codes:
  0 if all executed checks (and self-tests when `--self-test` is passed) pass.
  1 otherwise.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Sequence

REQUIRED_ROUTES: tuple[str, ...] = (
    "/api/rx7800xt/optimized-presets",
    "/api/rx7800xt/optimized-presets/apply",
    "/api/rx7800xt/optimized-presets/preview-cli",
    "/api/rx7800xt/linux-preflight",
    "/api/rx7800xt/linux-models",
)

REQUIRED_PRESETS: tuple[str, ...] = (
    "qwen4_35b_k5v4_262k",
    "muse_glimmer_15_30b_dflash2_256k",
    "qwen4_35b_k5v4_512k_single",
    "nemochonk_95b_compact_16gb_hybrid",
)

ROUTER_REL_PATH = "app/host/server/rx7800xt/router.mjs"
DRAWER_REL_PATH = "app/host/src/components/rx7800xt/Rx7800XtDrawer.tsx"
BAR_REL_PATH = "app/host/src/components/rx7800xt/Rx7800XtMixDesktopBar.tsx"
BRIDGE_REL_PATH = "app/host/src/lib/mixServeDesktopBridge.mjs"
SETUP_SH_REL_PATH = "tools/RX7800XT-LINUX-ONECLICK-SETUP.sh"
LAUNCHER_SH_REL_PATH = "tools/LAUNCH-TAURI-DESKTOP-LINUX.sh"
UNTOUCHED_HEADERS_DIR = "engine/include/strata/"

_RE_KV_FP8_CLI = re.compile(
    r"""--kv(?:\s+|=|['"]\s*,\s*['"])fp8\b""",
    re.IGNORECASE,
)
_RE_KV_FP8_FIELD = re.compile(
    r"""\bkvFormat\s*:\s*['"]fp8['"]""",
    re.IGNORECASE,
)
_RE_STRATA_KV_FP8_ZERO = re.compile(
    r"""(?:^|\n)\s*(?:export\s+)?STRATA_KV_FP8\s*=\s*['"]?0['"]?(?:\s|#|$)""",
)
_RE_STRATA_KV_FP8_NONZERO = re.compile(
    r"""(?:^|\n)\s*(?:export\s+)?STRATA_KV_FP8\s*=\s*['"]?(?!0['"]?(?:\s|#|$))[^\s#'"]+""",
)


@dataclass
class CheckResult:
    id: str
    ok: bool
    summary: str
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _strip_js_comments(text: str) -> str:
    """Remove /* ... */ and // ... comments while roughly preserving strings."""
    pattern = re.compile(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\n]*)"""
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", text)


def _strip_sh_comments(text: str) -> str:
    """Drop full-line shell comments (preserving shebang and code lines)."""
    lines: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        lines.append(line)
    return "\n".join(lines)


def _read_text(path: Path) -> tuple[str | None, str | None]:
    if not path.is_file():
        return None, f"missing file: {path}"
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except OSError as exc:
        return None, f"unreadable file {path}: {exc}"


def check_router_routes(repo_root: Path) -> CheckResult:
    path = repo_root / ROUTER_REL_PATH
    raw, err = _read_text(path)
    if raw is None:
        return CheckResult("router_routes", False, "router missing", [err or "missing"])
    code = _strip_js_comments(raw)
    missing: list[str] = []
    for route in REQUIRED_ROUTES:
        pat = re.compile(rf"""['"`]{re.escape(route)}['"`]""")
        if not pat.search(code):
            missing.append(route)
    if missing:
        return CheckResult(
            "router_routes",
            False,
            f"routes={len(REQUIRED_ROUTES) - len(missing)}/{len(REQUIRED_ROUTES)}",
            [f"missing route(s) in {ROUTER_REL_PATH}: {', '.join(missing)}"],
        )
    return CheckResult(
        "router_routes",
        True,
        f"routes={len(REQUIRED_ROUTES)}/{len(REQUIRED_ROUTES)}",
    )


def check_component_mounts(repo_root: Path) -> CheckResult:
    errors: list[str] = []
    mounted = 0
    pairs = (
        (DRAWER_REL_PATH, "Rx7800XtMixDesktopBar"),
        (BAR_REL_PATH, "Rx7800XtLinuxPreflightCard"),
    )
    for rel_path, component in pairs:
        path = repo_root / rel_path
        raw, err = _read_text(path)
        if raw is None:
            errors.append(err or f"missing {rel_path}")
            continue
        code = _strip_js_comments(raw)
        has_import = bool(re.search(rf"""\bimport\b[^\n;]*\b{component}\b""", code))
        has_jsx_mount = bool(re.search(rf"""<{component}\b""", code))
        if not has_import:
            errors.append(f"{rel_path} does not import {component}")
        if not has_jsx_mount:
            errors.append(f"{rel_path} does not mount <{component}>")
        if has_import and has_jsx_mount:
            mounted += 1
    return CheckResult(
        "component_mounts",
        not errors,
        f"mounts={mounted}/{len(pairs)}",
        errors,
    )


def check_bridge_presets(repo_root: Path) -> CheckResult:
    path = repo_root / BRIDGE_REL_PATH
    raw, err = _read_text(path)
    if raw is None:
        return CheckResult("bridge_presets", False, "bridge missing", [err or "missing"])
    code = _strip_js_comments(raw)
    errors: list[str] = []
    if not re.search(r"""\bexport\s+const\s+RX7800XT_OPTIMIZED_PRESETS\b""", code):
        errors.append(f"{BRIDGE_REL_PATH} does not export RX7800XT_OPTIMIZED_PRESETS")

    found_presets = 0
    missing_presets: list[str] = []
    for preset in REQUIRED_PRESETS:
        if re.search(rf"""\b{re.escape(preset)}\s*:\s*Object\.freeze|\b{re.escape(preset)}\s*:\s*\{{""", code):
            found_presets += 1
        elif re.search(rf"""['"]{re.escape(preset)}['"]""", code):
            found_presets += 1
        else:
            missing_presets.append(preset)
    if missing_presets:
        errors.append(f"missing preset(s) in {BRIDGE_REL_PATH}: {', '.join(missing_presets)}")

    fp8_cli_hits = _RE_KV_FP8_CLI.findall(code)
    fp8_field_hits = _RE_KV_FP8_FIELD.findall(code)
    if fp8_cli_hits:
        errors.append(f"forbidden --kv fp8 emission in {BRIDGE_REL_PATH}: {fp8_cli_hits[:3]}")
    if fp8_field_hits:
        errors.append(f"forbidden kvFormat: fp8 in {BRIDGE_REL_PATH}: {fp8_field_hits[:3]}")

    fp8_status = "ok" if not (fp8_cli_hits or fp8_field_hits) else "VIOLATION"
    return CheckResult(
        "bridge_presets",
        not errors,
        f"presets={found_presets}/{len(REQUIRED_PRESETS)},fp8_ban={fp8_status}",
        errors,
    )


def check_linux_scripts(repo_root: Path) -> CheckResult:
    errors: list[str] = []
    notes: list[str] = []
    passed = 0

    launcher_path = repo_root / LAUNCHER_SH_REL_PATH
    setup_path = repo_root / SETUP_SH_REL_PATH

    launcher_raw, launcher_err = _read_text(launcher_path)
    launcher_enforces_fp8 = False
    if launcher_raw is None:
        errors.append(launcher_err or f"missing {LAUNCHER_SH_REL_PATH}")
    else:
        launcher_code = _strip_sh_comments(launcher_raw)
        if _RE_STRATA_KV_FP8_NONZERO.search(launcher_code):
            errors.append(f"{LAUNCHER_SH_REL_PATH} sets non-zero STRATA_KV_FP8")
        elif _RE_STRATA_KV_FP8_ZERO.search(launcher_code):
            launcher_enforces_fp8 = True
            passed += 1
        else:
            errors.append(f"{LAUNCHER_SH_REL_PATH} does not enforce STRATA_KV_FP8=\"0\"")

    setup_raw, setup_err = _read_text(setup_path)
    if setup_raw is None:
        errors.append(setup_err or f"missing {SETUP_SH_REL_PATH}")
    else:
        setup_code = _strip_sh_comments(setup_raw)
        if _RE_STRATA_KV_FP8_NONZERO.search(setup_code):
            errors.append(f"{SETUP_SH_REL_PATH} sets non-zero STRATA_KV_FP8")
        elif _RE_STRATA_KV_FP8_ZERO.search(setup_code):
            passed += 1
        elif "LAUNCH-TAURI-DESKTOP-LINUX.sh" in setup_code and launcher_enforces_fp8:
            passed += 1
            notes.append(
                f"{SETUP_SH_REL_PATH} enforces STRATA_KV_FP8=0 indirectly via {LAUNCHER_SH_REL_PATH}"
            )
        else:
            errors.append(
                f"{SETUP_SH_REL_PATH} neither sets STRATA_KV_FP8=\"0\" nor delegates to enforcing {LAUNCHER_SH_REL_PATH}"
            )

    return CheckResult(
        "linux_scripts",
        not errors,
        f"scripts={passed}/2",
        errors,
        notes,
    )


def check_git_headers_untouched(repo_root: Path) -> CheckResult:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--", UNTOUCHED_HEADERS_DIR],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return CheckResult(
            "engine_headers_untouched",
            False,
            "git_check=error",
            [f"failed to run git status on {UNTOUCHED_HEADERS_DIR}: {exc}"],
        )
    if proc.returncode != 0:
        return CheckResult(
            "engine_headers_untouched",
            False,
            "git_check=error",
            [f"git status exited {proc.returncode}: {proc.stderr.strip()}"],
        )
    dirty_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if dirty_lines:
        return CheckResult(
            "engine_headers_untouched",
            False,
            f"headers_dirty={len(dirty_lines)}",
            [f"{UNTOUCHED_HEADERS_DIR} modified: {dirty_lines[:5]}"],
        )
    return CheckResult("engine_headers_untouched", True, "headers=clean")


def run_audit(repo_root: Path, *, check_git: bool = False) -> list[CheckResult]:
    results = [
        check_router_routes(repo_root),
        check_component_mounts(repo_root),
        check_bridge_presets(repo_root),
        check_linux_scripts(repo_root),
    ]
    if check_git:
        results.append(check_git_headers_untouched(repo_root))
    return results


def _write_fixture(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")


def _make_passing_fixture() -> dict[str, str]:
    routes = "\n".join(f"  ['{r}', () => {{}}]," for r in REQUIRED_ROUTES)
    presets = "\n".join(
        f"  {p}: Object.freeze({{ id: '{p}', kvFormat: 'k5v4' }}),"
        for p in REQUIRED_PRESETS
    )
    return {
        ROUTER_REL_PATH: f"const routes = [\n{routes}\n];\n",
        DRAWER_REL_PATH: (
            "import { Rx7800XtMixDesktopBar } from './Rx7800XtMixDesktopBar';\n"
            "export const Drawer = () => <Rx7800XtMixDesktopBar />;\n"
        ),
        BAR_REL_PATH: (
            "import { Rx7800XtLinuxPreflightCard } from './Rx7800XtLinuxPreflightCard';\n"
            "export const Bar = () => <Rx7800XtLinuxPreflightCard />;\n"
        ),
        BRIDGE_REL_PATH: (
            f"export const RX7800XT_OPTIMIZED_PRESETS = Object.freeze({{\n{presets}\n}});\n"
            "export const env = { STRATA_KV_FP8: '0' };\n"
        ),
        LAUNCHER_SH_REL_PATH: "#!/usr/bin/env bash\nexport STRATA_KV_FP8=\"0\"\n",
        SETUP_SH_REL_PATH: (
            "#!/usr/bin/env bash\n"
            "LAUNCHER=\"${REPO_ROOT}/tools/LAUNCH-TAURI-DESKTOP-LINUX.sh\"\n"
            "bash -n \"${LAUNCHER}\"\n"
        ),
    }


def run_self_test() -> tuple[bool, list[str]]:
    errors: list[str] = []

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    with tempfile.TemporaryDirectory(prefix="rx7800xt_wiring_test_") as td:
        base = Path(td)

        # 1. Valid fixture passes (indirect setup delegation).
        ok_root = base / "ok"
        _write_fixture(ok_root, _make_passing_fixture())
        res_ok = run_audit(ok_root)
        expect(all(r.ok for r in res_ok), f"valid fixture failed: {res_ok}")

        # 2. Missing route fails.
        miss_route = _make_passing_fixture()
        miss_route[ROUTER_REL_PATH] = miss_route[ROUTER_REL_PATH].replace(
            "/api/rx7800xt/linux-models", "/api/rx7800xt/other"
        )
        r_root = base / "miss_route"
        _write_fixture(r_root, miss_route)
        res_r = check_router_routes(r_root)
        expect(not res_r.ok, "missing route should fail")

        # 3. Missing JSX mount fails even if imported.
        miss_mount = _make_passing_fixture()
        miss_mount[BAR_REL_PATH] = (
            "import { Rx7800XtLinuxPreflightCard } from './Rx7800XtLinuxPreflightCard';\n"
            "export const Bar = () => null;\n"
        )
        m_root = base / "miss_mount"
        _write_fixture(m_root, miss_mount)
        res_m = check_component_mounts(m_root)
        expect(not res_m.ok, "unmounted component should fail")

        # 4. Forbidden `--kv fp8` fails.
        bad_kv = _make_passing_fixture()
        bad_kv[BRIDGE_REL_PATH] += "\nexport const bad = ['--kv', 'fp8'];\n"
        k_root = base / "bad_kv"
        _write_fixture(k_root, bad_kv)
        res_k = check_bridge_presets(k_root)
        expect(not res_k.ok, "--kv fp8 emission should fail")

        # 5. Missing preset fails.
        miss_preset = _make_passing_fixture()
        miss_preset[BRIDGE_REL_PATH] = miss_preset[BRIDGE_REL_PATH].replace(
            "nemochonk_95b_compact_16gb_hybrid", "other_preset"
        )
        p_root = base / "miss_preset"
        _write_fixture(p_root, miss_preset)
        res_p = check_bridge_presets(p_root)
        expect(not res_p.ok, "missing preset should fail")

        # 6. Non-zero STRATA_KV_FP8 in launcher fails.
        bad_fp8 = _make_passing_fixture()
        bad_fp8[LAUNCHER_SH_REL_PATH] = "#!/usr/bin/env bash\nexport STRATA_KV_FP8=\"1\"\n"
        f_root = base / "bad_fp8"
        _write_fixture(f_root, bad_fp8)
        res_f = check_linux_scripts(f_root)
        expect(not res_f.ok, "non-zero STRATA_KV_FP8 should fail")

        # 7. Setup script neither setting STRATA_KV_FP8=0 nor referencing launcher fails.
        orphan_setup = _make_passing_fixture()
        orphan_setup[SETUP_SH_REL_PATH] = "#!/usr/bin/env bash\necho hi\n"
        o_root = base / "orphan_setup"
        _write_fixture(o_root, orphan_setup)
        res_o = check_linux_scripts(o_root)
        expect(not res_o.ok, "orphan setup script should fail")

    return not errors, errors


def format_summary_line(results: Sequence[CheckResult], *, self_test_ok: bool | None = None) -> str:
    passed = sum(1 for r in results if r.ok)
    total = len(results)
    all_ok = passed == total and (self_test_ok is not False)
    status = "PASS" if all_ok else "FAIL"
    parts = [r.summary for r in results]
    if self_test_ok is not None:
        parts.append(f"self_test={'ok' if self_test_ok else 'fail'}")
    line = f"{status} desktop_rx7800xt_wiring checks={passed}/{total} ({' '.join(parts)})"
    if not all_ok:
        failed_ids = [r.id for r in results if not r.ok]
        if self_test_ok is False:
            failed_ids.append("self_test")
        line += f" failed=[{','.join(failed_ids)}]"
    return line


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Desktop RX 7800 XT end-to-end wiring readiness (hardware-free CI gate)."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to strata-RX7800XT repository root",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in unit self-tests (if combined with --repo-root, both run)",
    )
    parser.add_argument(
        "--check-git",
        action="store_true",
        help="Verify engine/include/strata/ has no uncommitted changes in git",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report instead of single-line summary",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-check details and notes",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    self_test_ok: bool | None = None
    self_test_errors: list[str] = []
    if args.self_test:
        self_test_ok, self_test_errors = run_self_test()

    if args.repo_root is None and args.self_test:
        status = "PASS" if self_test_ok else "FAIL"
        if args.json:
            print(json.dumps({"ok": bool(self_test_ok), "self_test": {"ok": bool(self_test_ok), "errors": self_test_errors}}, indent=2))
        else:
            print(f"{status} desktop_rx7800xt_wiring self_test={'ok' if self_test_ok else 'fail'} (7/7 cases)" if self_test_ok else f"FAIL desktop_rx7800xt_wiring self_test=fail errors={self_test_errors}")
        return 0 if self_test_ok else 1

    repo_root = (args.repo_root or Path.cwd()).resolve()
    results = run_audit(repo_root, check_git=args.check_git)
    all_ok = all(r.ok for r in results) and (self_test_ok is not False)

    if args.json:
        payload: dict[str, Any] = {
            "ok": all_ok,
            "repo_root": str(repo_root),
            "checks_passed": sum(1 for r in results if r.ok),
            "checks_total": len(results),
            "summary": format_summary_line(results, self_test_ok=self_test_ok),
            "checks": [asdict(r) for r in results],
        }
        if self_test_ok is not None:
            payload["self_test"] = {"ok": self_test_ok, "errors": self_test_errors}
        print(json.dumps(payload, indent=2))
    else:
        print(format_summary_line(results, self_test_ok=self_test_ok))
        if args.verbose or not all_ok:
            for r in results:
                for note in r.notes:
                    print(f"  NOTE [{r.id}]: {note}")
                for err in r.errors:
                    print(f"  ERROR [{r.id}]: {err}")
            for err in self_test_errors:
                print(f"  ERROR [self_test]: {err}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
