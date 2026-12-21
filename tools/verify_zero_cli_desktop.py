#!/usr/bin/env python3
"""Track 10: Zero-CLI Desktop App Verification CI Gate.

Pure Python 3 standard-library audit verifying that the Zero-CLI Desktop App
workflow for pengin0503/strata-RX7800XT is wired end-to-end without regressions:
  (a) All Zero-CLI API routes (`/api/rx7800xt/gui-actions/*`,
      `/api/rx7800xt/jobs*`, `/api/rx7800xt/doctor/*`,
      `/api/rx7800xt/zero-cli/*`) exist in `app/host/server/rx7800xt/router.mjs`.
  (b) All 3 new Zero-CLI UI panels (`Rx7800XtZeroCliWizard`,
      `Rx7800XtZeroCliJobsPanel`, `Rx7800XtZeroCliDoctorPanel`) exist and
      are mounted in `Rx7800XtDrawer.tsx`, plus `pick-folder` / `fix-ttm` are
      wired in `Rx7800XtMixDesktopBar.tsx` / `Rx7800XtLinuxPreflightCard.tsx`.
  (c) `tools/STRATA-RX7800XT-GUI-INSTALLER.sh` and
      `tools/Strata-RX7800XT-Installer.desktop` exist, the installer passes
      `bash -n`, and `STRATA_KV_FP8=0` is enforced (no non-zero override).
  (d) Optionally (`--check-git`), verifies `engine/include/strata/` has 0 diff lines.
  (e) `--self-test` runs an internal synthetic repo self-test in a
      `tempfile.TemporaryDirectory()`.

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
import tempfile
from typing import Any, Sequence

ROUTER_REL_PATH = "app/host/server/rx7800xt/router.mjs"
COMPONENTS_DIR_REL = "app/host/src/components/rx7800xt"
DRAWER_REL_PATH = f"{COMPONENTS_DIR_REL}/Rx7800XtDrawer.tsx"
BAR_REL_PATH = f"{COMPONENTS_DIR_REL}/Rx7800XtMixDesktopBar.tsx"
PREFLIGHT_CARD_REL_PATH = f"{COMPONENTS_DIR_REL}/Rx7800XtLinuxPreflightCard.tsx"
INSTALLER_SH_REL_PATH = "tools/STRATA-RX7800XT-GUI-INSTALLER.sh"
INSTALLER_DESKTOP_REL_PATH = "tools/Strata-RX7800XT-Installer.desktop"
UNTOUCHED_HEADERS_DIR = "engine/include/strata/"

REQUIRED_ROUTE_GROUPS: dict[str, tuple[str, ...]] = {
    "gui-actions": (
        "/api/rx7800xt/gui-actions/fix-ttm",
        "/api/rx7800xt/gui-actions/pick-folder",
        "/api/rx7800xt/gui-actions/autostart",
    ),
    "jobs": (
        "/api/rx7800xt/jobs",
        "/api/rx7800xt/jobs/start",
    ),
    "doctor": (
        "/api/rx7800xt/doctor/report",
        "/api/rx7800xt/doctor/auto-repair",
        "/api/rx7800xt/doctor/export",
    ),
    "zero-cli": (
        "/api/rx7800xt/zero-cli/settings",
        "/api/rx7800xt/zero-cli/model-dirs",
    ),
}

REQUIRED_ZERO_CLI_PANELS: tuple[str, ...] = (
    "Rx7800XtZeroCliWizard",
    "Rx7800XtZeroCliJobsPanel",
    "Rx7800XtZeroCliDoctorPanel",
)

_RE_STRATA_KV_FP8_ZERO = re.compile(
    r"""(?:^|\n)\s*(?:export\s+)?STRATA_KV_FP8\s*=\s*['"]?0['"]?(?:\s|#|$)""",
)
_RE_STRATA_KV_FP8_NONZERO = re.compile(
    r"""(?:^|\n)\s*(?:export\s+)?STRATA_KV_FP8\s*=\s*['"]?(?!0['"]?(?:\s|#|$))[^\s#'"]+""",
)
_RE_DESKTOP_KV_FP8_ZERO = re.compile(r"""STRATA_KV_FP8\s*=\s*['"]?0['"]?""")
_RE_JOBS_ID_ROUTE = re.compile(r"""/api/rx7800xt/jobs/(?::id|\$\{|[^'"`\s]+)""")


@dataclass
class CheckResult:
    id: str
    ok: bool
    summary: str
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _strip_js_comments(text: str) -> str:
    pattern = re.compile(
        r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)|(/\*[\s\S]*?\*/|//[^\n]*)"""
    )
    return pattern.sub(lambda m: m.group(1) if m.group(1) is not None else "", text)


def _strip_sh_comments(text: str) -> str:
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


def check_zero_cli_routes(repo_root: Path) -> CheckResult:
    path = repo_root / ROUTER_REL_PATH
    raw, err = _read_text(path)
    if raw is None:
        return CheckResult("zero_cli_routes", False, "router missing", [err or "missing"])
    code = _strip_js_comments(raw)

    missing: list[str] = []
    total = 0
    found = 0
    for _group, routes in REQUIRED_ROUTE_GROUPS.items():
        for route in routes:
            total += 1
            if route == "/api/rx7800xt/jobs":
                pat = re.compile(r"""['"`]/api/rx7800xt/jobs(?:/|['"`])""")
                if pat.search(code) or _RE_JOBS_ID_ROUTE.search(code):
                    found += 1
                else:
                    missing.append(route)
            else:
                pat = re.compile(rf"""['"`]{re.escape(route)}['"`]""")
                if pat.search(code):
                    found += 1
                else:
                    missing.append(route)

    # Also verify dynamic job status route pattern (`/api/rx7800xt/jobs/` or `:id`).
    total += 1
    if re.search(r"""/api/rx7800xt/jobs/(?::id|\+|['"`])""", code) or re.search(
        r"""startsWith\(\s*['"`]/api/rx7800xt/jobs/['"`]\s*\)""", code
    ):
        found += 1
    else:
        missing.append("/api/rx7800xt/jobs/:id")

    errors: list[str] = []
    if missing:
        errors.append(f"missing Zero-CLI route(s) in {ROUTER_REL_PATH}: {', '.join(missing)}")
    return CheckResult(
        "zero_cli_routes",
        not errors,
        f"routes={found}/{total}",
        errors,
    )


def check_zero_cli_ui_panels(repo_root: Path) -> CheckResult:
    errors: list[str] = []
    notes: list[str] = []
    panels_ok = 0

    drawer_raw, drawer_err = _read_text(repo_root / DRAWER_REL_PATH)
    drawer_code = _strip_js_comments(drawer_raw) if drawer_raw is not None else ""
    if drawer_raw is None:
        errors.append(drawer_err or f"missing {DRAWER_REL_PATH}")

    for panel in REQUIRED_ZERO_CLI_PANELS:
        panel_path = repo_root / COMPONENTS_DIR_REL / f"{panel}.tsx"
        if not panel_path.is_file():
            errors.append(f"missing UI panel file: {COMPONENTS_DIR_REL}/{panel}.tsx")
            continue
        if drawer_raw is None:
            continue
        has_import = bool(re.search(rf"""\bimport\b[^\n;]*\b{panel}\b""", drawer_code))
        has_jsx_mount = bool(re.search(rf"""<{panel}\b""", drawer_code))
        if not has_import:
            errors.append(f"{DRAWER_REL_PATH} does not import {panel}")
        if not has_jsx_mount:
            errors.append(f"{DRAWER_REL_PATH} does not mount <{panel}>")
        if has_import and has_jsx_mount:
            panels_ok += 1

    # Check pick-folder and fix-ttm wiring in MixDesktopBar / LinuxPreflightCard.
    bar_raw, bar_err = _read_text(repo_root / BAR_REL_PATH)
    card_raw, card_err = _read_text(repo_root / PREFLIGHT_CARD_REL_PATH)
    combined_wiring = ""
    if bar_raw is not None:
        combined_wiring += "\n" + _strip_js_comments(bar_raw)
    else:
        errors.append(bar_err or f"missing {BAR_REL_PATH}")
    if card_raw is not None:
        combined_wiring += "\n" + _strip_js_comments(card_raw)
    else:
        errors.append(card_err or f"missing {PREFLIGHT_CARD_REL_PATH}")

    has_pick_folder = "pick-folder" in combined_wiring
    has_fix_ttm = "fix-ttm" in combined_wiring
    if not has_pick_folder:
        errors.append(f"neither {BAR_REL_PATH} nor {PREFLIGHT_CARD_REL_PATH} references pick-folder")
    if not has_fix_ttm:
        errors.append(f"neither {BAR_REL_PATH} nor {PREFLIGHT_CARD_REL_PATH} references fix-ttm")

    actions_ok = int(has_pick_folder) + int(has_fix_ttm)
    if bar_raw is not None and card_raw is not None:
        notes.append(f"gui_actions_wired={actions_ok}/2")

    return CheckResult(
        "zero_cli_ui_panels",
        not errors,
        f"panels={panels_ok}/{len(REQUIRED_ZERO_CLI_PANELS)},actions={actions_ok}/2",
        errors,
        notes,
    )


def check_gui_installer_assets(repo_root: Path) -> CheckResult:
    errors: list[str] = []
    notes: list[str] = []
    passed = 0

    sh_path = repo_root / INSTALLER_SH_REL_PATH
    sh_raw, sh_err = _read_text(sh_path)
    if sh_raw is None:
        errors.append(sh_err or f"missing {INSTALLER_SH_REL_PATH}")
    else:
        sh_code = _strip_sh_comments(sh_raw)
        syntax_ok = False
        try:
            proc = subprocess.run(
                ["bash", "-n", str(sh_path)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                syntax_ok = True
            else:
                errors.append(f"{INSTALLER_SH_REL_PATH} failed bash -n: {proc.stderr.strip()}")
        except (OSError, subprocess.SubprocessError) as exc:
            errors.append(f"failed to run bash -n on {INSTALLER_SH_REL_PATH}: {exc}")

        fp8_ok = False
        if _RE_STRATA_KV_FP8_NONZERO.search(sh_code):
            errors.append(f"{INSTALLER_SH_REL_PATH} sets non-zero STRATA_KV_FP8")
        elif _RE_STRATA_KV_FP8_ZERO.search(sh_code):
            fp8_ok = True
        else:
            errors.append(f"{INSTALLER_SH_REL_PATH} does not enforce STRATA_KV_FP8=0")

        if syntax_ok and fp8_ok:
            passed += 1

    desktop_path = repo_root / INSTALLER_DESKTOP_REL_PATH
    desktop_raw, desktop_err = _read_text(desktop_path)
    if desktop_raw is None:
        errors.append(desktop_err or f"missing {INSTALLER_DESKTOP_REL_PATH}")
    else:
        has_header = "[Desktop Entry]" in desktop_raw
        has_exec = bool(re.search(r"^Exec=", desktop_raw, re.MULTILINE))
        has_fp8_nonzero = bool(_RE_STRATA_KV_FP8_NONZERO.search(desktop_raw))
        has_fp8_zero = bool(_RE_DESKTOP_KV_FP8_ZERO.search(desktop_raw))
        if not has_header:
            errors.append(f"{INSTALLER_DESKTOP_REL_PATH} missing [Desktop Entry] header")
        if not has_exec:
            errors.append(f"{INSTALLER_DESKTOP_REL_PATH} missing Exec= entry")
        if has_fp8_nonzero:
            errors.append(f"{INSTALLER_DESKTOP_REL_PATH} sets non-zero STRATA_KV_FP8")
        elif not has_fp8_zero and passed == 1:
            notes.append(f"{INSTALLER_DESKTOP_REL_PATH} delegates STRATA_KV_FP8=0 to {INSTALLER_SH_REL_PATH}")
        if has_header and has_exec and not has_fp8_nonzero:
            passed += 1

    return CheckResult(
        "gui_installer_assets",
        not errors,
        f"installer={passed}/2",
        errors,
        notes,
    )


def check_git_headers_untouched(repo_root: Path) -> CheckResult:
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "diff", "--", UNTOUCHED_HEADERS_DIR],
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
            [f"failed to run git diff on {UNTOUCHED_HEADERS_DIR}: {exc}"],
        )
    if proc.returncode != 0:
        return CheckResult(
            "engine_headers_untouched",
            False,
            "git_check=error",
            [f"git diff exited {proc.returncode}: {proc.stderr.strip()}"],
        )
    diff_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if diff_lines:
        return CheckResult(
            "engine_headers_untouched",
            False,
            f"headers_diff_lines={len(diff_lines)}",
            [f"{UNTOUCHED_HEADERS_DIR} has {len(diff_lines)} diff line(s)"],
        )
    return CheckResult("engine_headers_untouched", True, "headers=clean(0)")


def run_audit(repo_root: Path, *, check_git: bool = False) -> list[CheckResult]:
    results = [
        check_zero_cli_routes(repo_root),
        check_zero_cli_ui_panels(repo_root),
        check_gui_installer_assets(repo_root),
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
    route_lines: list[str] = []
    for _group, routes in REQUIRED_ROUTE_GROUPS.items():
        for route in routes:
            route_lines.append(f"  ['{route}', () => {{}}],")
    route_lines.append("  if (path.startsWith('/api/rx7800xt/jobs/')) { return handleJob(path); }")

    imports = "\n".join(
        f"import {{ {p} }} from './{p}';" for p in REQUIRED_ZERO_CLI_PANELS
    )
    mounts = "\n".join(f"  <{p} />" for p in REQUIRED_ZERO_CLI_PANELS)

    files: dict[str, str] = {
        ROUTER_REL_PATH: "const routes = [\n" + "\n".join(route_lines) + "\n];\n",
        DRAWER_REL_PATH: f"{imports}\nexport const Drawer = () => (\n<>\n{mounts}\n</>\n);\n",
        BAR_REL_PATH: (
            "export const Rx7800XtMixDesktopBar = () => "
            "fetch('/api/rx7800xt/gui-actions/pick-folder');\n"
        ),
        PREFLIGHT_CARD_REL_PATH: (
            "export const Rx7800XtLinuxPreflightCard = () => "
            "fetch('/api/rx7800xt/gui-actions/fix-ttm');\n"
        ),
        INSTALLER_SH_REL_PATH: (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'export STRATA_KV_FP8="0"\n'
            'echo "installer ok"\n'
        ),
        INSTALLER_DESKTOP_REL_PATH: (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=Strata RX7800XT Installer\n"
            "Exec=env STRATA_KV_FP8=0 bash tools/STRATA-RX7800XT-GUI-INSTALLER.sh\n"
        ),
    }
    for p in REQUIRED_ZERO_CLI_PANELS:
        files[f"{COMPONENTS_DIR_REL}/{p}.tsx"] = f"export const {p} = () => null;\n"
    return files


def run_self_test() -> tuple[bool, list[str]]:
    errors: list[str] = []

    def expect(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    with tempfile.TemporaryDirectory(prefix="rx7800xt_zero_cli_verify_") as td:
        base = Path(td)

        # 1. Valid synthetic repo passes all static checks.
        ok_root = base / "ok"
        _write_fixture(ok_root, _make_passing_fixture())
        res_ok = run_audit(ok_root)
        expect(all(r.ok for r in res_ok), f"valid fixture failed: {res_ok}")

        # 2. Missing Zero-CLI route fails.
        miss_route = _make_passing_fixture()
        miss_route[ROUTER_REL_PATH] = miss_route[ROUTER_REL_PATH].replace(
            "/api/rx7800xt/doctor/export", "/api/rx7800xt/doctor/other"
        )
        r_root = base / "miss_route"
        _write_fixture(r_root, miss_route)
        expect(not check_zero_cli_routes(r_root).ok, "missing doctor/export route should fail")

        # 3. Unmounted Zero-CLI UI panel fails.
        miss_mount = _make_passing_fixture()
        miss_mount[DRAWER_REL_PATH] = miss_mount[DRAWER_REL_PATH].replace(
            "<Rx7800XtZeroCliDoctorPanel />", ""
        )
        m_root = base / "miss_mount"
        _write_fixture(m_root, miss_mount)
        expect(not check_zero_cli_ui_panels(m_root).ok, "unmounted panel should fail")

        # 4. Missing fix-ttm / pick-folder action wiring fails.
        miss_action = _make_passing_fixture()
        miss_action[PREFLIGHT_CARD_REL_PATH] = "export const Rx7800XtLinuxPreflightCard = () => null;\n"
        a_root = base / "miss_action"
        _write_fixture(a_root, miss_action)
        expect(not check_zero_cli_ui_panels(a_root).ok, "missing fix-ttm wiring should fail")

        # 5. Broken shell syntax in GUI installer fails bash -n.
        bad_sh = _make_passing_fixture()
        bad_sh[INSTALLER_SH_REL_PATH] = "#!/usr/bin/env bash\nexport STRATA_KV_FP8=0\nif true; then\n"
        s_root = base / "bad_sh"
        _write_fixture(s_root, bad_sh)
        expect(not check_gui_installer_assets(s_root).ok, "broken bash syntax should fail")

        # 6. Non-zero STRATA_KV_FP8 in GUI installer fails.
        bad_fp8 = _make_passing_fixture()
        bad_fp8[INSTALLER_SH_REL_PATH] = "#!/usr/bin/env bash\nexport STRATA_KV_FP8=1\n"
        f_root = base / "bad_fp8"
        _write_fixture(f_root, bad_fp8)
        expect(not check_gui_installer_assets(f_root).ok, "non-zero STRATA_KV_FP8 should fail")

        # 7. Missing [Desktop Entry] header fails.
        bad_desktop = _make_passing_fixture()
        bad_desktop[INSTALLER_DESKTOP_REL_PATH] = "Exec=true\n"
        d_root = base / "bad_desktop"
        _write_fixture(d_root, bad_desktop)
        expect(not check_gui_installer_assets(d_root).ok, "invalid desktop file should fail")

    return not errors, errors


def format_summary_line(results: Sequence[CheckResult], *, self_test_ok: bool | None = None) -> str:
    passed = sum(1 for r in results if r.ok)
    total = len(results)
    all_ok = passed == total and (self_test_ok is not False)
    status = "PASS" if all_ok else "FAIL"
    parts = [r.summary for r in results]
    if self_test_ok is not None:
        parts.append(f"self_test={'ok' if self_test_ok else 'fail'}")
    line = f"{status} zero_cli_desktop checks={passed}/{total} ({' '.join(parts)})"
    if not all_ok:
        failed_ids = [r.id for r in results if not r.ok]
        if self_test_ok is False:
            failed_ids.append("self_test")
        line += f" failed=[{','.join(failed_ids)}]"
    return line


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Zero-CLI Desktop App wiring and installer readiness for RX 7800 XT."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to strata-RX7800XT repository root",
    )
    parser.add_argument(
        "--check-git",
        action="store_true",
        help="Verify engine/include/strata/ has 0 diff lines in git",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic repo self-test in tempfile.TemporaryDirectory()",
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
            print(
                json.dumps(
                    {
                        "ok": bool(self_test_ok),
                        "self_test": {"ok": bool(self_test_ok), "errors": self_test_errors},
                    },
                    indent=2,
                )
            )
        else:
            if self_test_ok:
                print(f"{status} zero_cli_desktop self_test=ok (7/7 cases)")
            else:
                print(f"{status} zero_cli_desktop self_test=fail errors={self_test_errors}")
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
