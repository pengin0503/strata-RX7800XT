#!/usr/bin/env python3
"""Read/validate/replace the live Markdown handoff, offline; no secondary task database."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.parse import unquote

REL = "docs/NEXT_ACTION.md"
ARCHIVE = "docs/NEXT_ACTION_ARCHIVE_2027_01_01.md"
ARCHIVE_SHA = "93c4842aa83bece71471643a9ec2053916ba155767eca1d0313e21f24089c673"
RECEIPTS = "docs/history/next-action"
# A context budget for one human-readable page, not a model or project admission limit.
MAX_BYTES = 12 * 1024
TITLE = "# Next Action"
QUEUE, RECORDS, REFS = "## Next Action Queue", "## Current Records", "## References"
HEADERS = {
    QUEUE: "| 状態 | ID | 作業 | 完了条件 | 根拠・入口 |",
    RECORDS: "| 状態 | ID | 実装・観測済み | 制約・再開条件 | 根拠 |",
}
DIVIDER = "| --- | --- | --- | --- | --- |"
LINK = re.compile(r"\[[^\[\]\n]+\]\(([^()\s]+)\)")
REF = re.compile(r'- (?:<a id="[a-z0-9-]+"></a>)?\[[^\[\]\n]+\]\([^()\s]+\)')
ID = re.compile(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse(data: bytes):
    """Reject malformed/ambiguous handoffs, never guess which old queue is current."""
    if len(data) > MAX_BYTES:
        raise ValueError(f"active handoff exceeds {MAX_BYTES} bytes; link evidence/history instead")
    lines = [s.rstrip() for s in data.decode("utf-8").splitlines() if s.strip()]
    if len(lines) < 3 or lines[0] != TITLE or lines[2] != QUEUE or not lines[1].startswith("[AGENTS.md](../AGENTS.md) "):
        raise ValueError("expected title, one AGENTS.md intro line, then Next Action Queue")
    headings = [line for line in lines if line.startswith("#")]
    if headings != [TITLE, QUEUE, RECORDS, REFS]:
        raise ValueError("expected one ordered queue, records, references; move history elsewhere")
    cuts = [lines.index(x) for x in (QUEUE, RECORDS, REFS)]
    rows, seen = {QUEUE: [], RECORDS: []}, set()
    seen_actions = set()
    for section, lo, hi in zip((QUEUE, RECORDS), cuts, cuts[1:]):
        if lines[lo+1:lo+3] != [HEADERS[section], DIVIDER]:
            raise ValueError(f"{section}: wrong table schema")
        for line in lines[lo+3:hi]:
            cells = [x.strip() for x in line[1:-1].split("|")]
            if not line.startswith("|") or not line.endswith("|") or len(cells) != 5 or not all(cells):
                raise ValueError(f"{section}: expected a five-field card, not free text")
            state, key, action, gate, source = cells
            if not ID.fullmatch(key) or key in seen:
                raise ValueError(f"invalid or duplicated task/record ID: {key}")
            if state not in ({"NOW","NEXT","BOARD","WAIT"} if section == QUEUE else {"HOST","MEASURED","DONE"}):
                raise ValueError(f"{key}: status belongs in a different section or is unknown: {state}")
            if not LINK.fullmatch(source):
                raise ValueError(f"{key}: expected one source link")
            normalized = " ".join(action.split()).casefold()
            if normalized in seen_actions:
                raise ValueError(f"{key}: duplicate action/result under another ID")
            seen_actions.add(normalized)
            seen.add(key)
            rows[section].append((state, key, action, gate, source))
    states = [r[0] for r in rows[QUEUE]]
    if not states or states[0] not in ("NOW", "WAIT") or sum(x in ("NOW","WAIT") for x in states) != 1:
        raise ValueError("first row must be the only NOW (or WAIT with an unblock condition)")
    if states[0] == "WAIT" and "NEXT" in states:
        raise ValueError("WAIT cannot hide executable NEXT work")
    if "BOARD" in states and any(x != "BOARD" for x in states[states.index("BOARD"):]):
        raise ValueError("board-only work must follow executable tasks")
    refs = lines[cuts[-1]+1:]
    if not refs or any(not REF.fullmatch(x) for x in refs):
        raise ValueError("References accepts links only; do not append another plan")
    return rows


def transition(previous, current):
    """A current task cannot vanish silently; close its ID once before aging out evidence."""
    before, after = parse(previous), parse(current)
    new_queue = {r[1]: r for r in after[QUEUE]}
    new_records = {r[1] for r in after[RECORDS]}
    missing = {r[1] for r in before[QUEUE]} - new_queue.keys() - new_records
    if missing:
        raise ValueError(f"close or defer active IDs explicitly: {', '.join(sorted(missing))}")
    for _, key, *_ in before[RECORDS]:
        if key in new_queue and not new_queue[key][3].startswith("REOPEN: "):
            raise ValueError(f"{key} was recorded; explain the changed condition with REOPEN: in its gate")


def read_source(root, rel, staged):
    if not staged:
        return (root / rel).read_bytes()
    p = subprocess.run(["git", "show", ":" + rel], cwd=root, capture_output=True)
    if p.returncode:
        raise ValueError(f"not staged/tracked: {rel}")
    return p.stdout


def validate(data, root, staged=False, *, fragments=False):
    rows = parse(data)
    anchor_sets, checked = {}, set()
    card_targets = {LINK.fullmatch(r[4]).group(1) for sec in (QUEUE, RECORDS) for r in rows[sec]}
    for target in set(LINK.findall(data.decode("utf-8"))):
        path = unquote(target.split("#", 1)[0])
        if not path or path.startswith("/") or ":" in path:
            raise ValueError(f"expected a repository-relative source: {target}")
        dest = Path(os.path.normpath(root / "docs" / path)).relative_to(root)
        if dest not in checked:
            if staged:
                result = subprocess.run(["git", "cat-file", "-t", ":" + dest.as_posix()],
                                        cwd=root, capture_output=True)
                ok = result.returncode == 0 and result.stdout.strip() == b"blob"
            else:
                ok = (root / dest).is_file() and (root / dest).resolve().is_relative_to(root.resolve())
            if not ok:
                raise ValueError(f"missing source: {target}")
            checked.add(dest)
        if "#" in target and (fragments is True or (fragments == "cards" and target in card_targets)):
            fragment = unquote(target.partition("#")[2])
            if dest not in anchor_sets:
                if __package__:
                    from . import check_links
                else:
                    import check_links
                content = (data if dest.as_posix() == REL else read_source(root, dest.as_posix(), staged)).decode("utf-8")
                anchor_sets[dest] = (check_links.anchors_text(content), len(content.splitlines()))
            anchors, line_count = anchor_sets[dest]
            line = re.fullmatch(r"L([1-9]\d*)(?:-L([1-9]\d*))?", fragment)
            valid_line = line and (1 <= int(line[1]) <= int(line[2] or line[1]) <= line_count)
            if fragment not in anchors and not valid_line:
                raise ValueError(f"missing anchor: {target}")
    return rows


def receipt_path(key):
    return f"{RECEIPTS}/{key}.md"


def receipt_line(row):
    # The snapshot is in docs/history/next-action; rebase its local evidence link.
    state, key, work, outcome, source = row
    return f"- {state} | {work} | {outcome} | {source.replace('](', '](../../', 1)}\n".encode()


def existing_receipt(root, key, staged, revision=None):
    path = receipt_path(key)
    if staged or revision:
        res = subprocess.run(["git", "show", (revision or "") + ":" + path], cwd=root, capture_output=True)
        return res.stdout if res.returncode == 0 else b""
    file = root / path
    return file.read_bytes() if file.exists() else b""


def audit_receipts(root, rev, staged):
    """Only changed receipts are read; old experiment libraries are never enumerated at boot."""
    diff = ["git", "diff", "--no-renames", "--name-only", "-z"]
    if staged:
        diff.append("--cached")
    out = subprocess.run(diff + [rev, "--", RECEIPTS], cwd=root, capture_output=True, check=True)
    for raw in out.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode()
        old = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=root, capture_output=True)
        if old.returncode == 0 and not read_source(root, rel, staged).startswith(old.stdout):
            raise ValueError(f"closed task receipts are append-only: {rel}")


def check_receipts(root, before, after, staged, plan=None, *, revision=None):
    """Require durable evidence before a completed card ages out. Writers can plan missing rows."""
    planned = {} if plan is None else plan
    for row in (() if before is None else before[RECORDS]):
        key = row[1]
        if any(r[1] == key for r in after[RECORDS]):
            continue
        data = planned.get(key)
        if data is None:
            data = existing_receipt(root, key, staged, revision)
        line = receipt_line(row)
        if line not in data.splitlines(keepends=True):
            if plan is None:
                raise ValueError(f"{key}: save the closure receipt first (use --apply)")
            planned[key] = (data or f"# {key} closure evidence (not a queue)\n\n".encode()) + line
    for _, key, _, gate, _ in after[QUEUE]:
        if (key in planned or existing_receipt(root, key, staged, revision)) and not gate.startswith("REOPEN: "):
            raise ValueError(f"{key} already has a closure receipt; explain the changed condition with REOPEN:")


def latest_change_parent(root, rel):
    """First-parent transition even after unrelated commits (e.g. direct GitHub editing).

    No network, checkout or full history scan. Shallow snapshots cannot establish
    predecessor evidence; report that distinction while still validating structure.
    """
    out = subprocess.run(["git", "log", "--first-parent", "-1", "--format=%H %P", "HEAD", "--", rel],
                         cwd=root, capture_output=True, check=True).stdout.split()
    if not out:
        return None
    if len(out) == 1:
        shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=root,
                                 capture_output=True, check=True).stdout.strip() == b"true"
        if shallow:
            print(f"Note: previous committed {rel} transition unavailable in shallow checkout; local structure checked.", file=sys.stderr)
        return None
    return out[1].decode()


def validate_live(data, root, *, staged=False, fragments=False, base_rev=None, plan=None):
    """Offline author/read gate; check active and last committed transitions, never replay the ledger."""
    root = root.resolve()
    rows = validate(data, root, staged, fragments=fragments or "cards")
    rev = base_rev or ("HEAD" if staged or (root / ".git").exists() else None)
    if rev:
        if rev != "HEAD" and not re.fullmatch(r"[0-9a-fA-F]{7,64}", rev):
            raise ValueError("expected a commit SHA")
        old = subprocess.run(["git", "show", f"{rev}:{REL}"], cwd=root, capture_output=True)
        if old.returncode:
            raise ValueError(f"cannot read previous queue from {rev}")

        def compare(previous, current, current_rows, *, revision=None, planned=None):
            if previous == current:
                return
            if digest(previous) == ARCHIVE_SHA:
                if digest(read_source(root, ARCHIVE, staged)) != ARCHIVE_SHA:
                    raise ValueError("pre-migration runbook was not archived byte-for-byte")
            else:
                transition(previous, current)
                check_receipts(root, parse(previous), current_rows, staged, planned, revision=revision)

        repaired_committed = False
        if not base_rev:
            # A push via an API does not invoke local hooks. Audit the last
            # committed transition separately; a subsequent valid local closure
            # may age out a card that the older parent still had active.
            receipt_parent = latest_change_parent(root, RECEIPTS)
            if receipt_parent:
                audit_receipts(root, receipt_parent, staged)
            parent = latest_change_parent(root, REL)
            if parent:
                prior = subprocess.run(["git", "show", f"{parent}:{REL}"], cwd=root, capture_output=True)
                if prior.returncode == 0:
                    try:
                        compare(prior.stdout, old.stdout, parse(old.stdout), revision="HEAD")
                    except ValueError as exc:
                        if old.stdout == data:
                            raise ValueError(f"invalid committed handoff transition: {exc}") from exc
                        # A directly committed bad handoff can be repaired locally.
                        compare(prior.stdout, data, rows, planned=plan)
                        repaired_committed = True
        if not repaired_committed:
            compare(old.stdout, data, rows, planned=plan)
        audit_receipts(root, rev, staged)
    else:
        print("Note: no Git predecessor available; structure and present evidence checked.", file=sys.stderr)
    check_receipts(root, None, rows, staged, plan)
    linked_archive = ARCHIVE.split("/")[-1].encode() in data
    available_archive = (root / ARCHIVE).exists() if not staged else False
    tracked_archive = rev and subprocess.run(
        ["git", "cat-file", "-e", f"{rev}:{ARCHIVE}"], cwd=root, capture_output=True).returncode == 0
    if linked_archive or available_archive or tracked_archive:
        if not linked_archive:
            raise ValueError("link the preserved runbook in References")
        if digest(read_source(root, ARCHIVE, staged)) != ARCHIVE_SHA:
            raise ValueError("historical runbook differs from the preserved source")
    return rows


def view(row):
    state, key, action, gate, source = row
    return f"[{state}] {key}: {action} {gate} {source}"


def replace(root, candidate, expected):
    """Same-dir rename; serialize cooperating writers and reject stale base snapshots."""
    path = root / REL
    import fcntl  # Linux; lock lifetime follows the open descriptor, including process death.
    fd = os.open(path.parent, os.O_RDONLY)
    tmp = None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("another handoff update is in progress; reread before retrying")
        previous = path.read_bytes()
        if digest(previous) != expected:
            raise ValueError("stale handoff: reread current state and reconcile before replacement")
        transition(previous, candidate)
        planned = {}
        after = validate_live(candidate, root, fragments=True, plan=planned)
        check_receipts(root, parse(previous), after, False, planned)
        # Write immutable evidence first. An interrupted writer leaves only an
        # inert receipt; the old active queue stays intact and retry is harmless.
        for key, receipt in planned.items():
            target = root / receipt_path(key)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
                tmp = out.name
                os.fchmod(out.fileno(), 0o644)
                out.write(receipt)
            os.replace(tmp, target)
            tmp = None
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = out.name
            os.fchmod(out.fileno(), path.stat().st_mode & 0o777)
            out.write(candidate)
        os.replace(tmp, path)
        tmp = None
    finally:
        if tmp:
            Path(tmp).unlink(missing_ok=True)
        os.close(fd)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--base-rev", help="compare active IDs with a known previous Git revision")
    ap.add_argument("--links", action="store_true", help="also resolve source anchors at edit time")
    ap.add_argument("--staged", action="store_true", help="check the Git index instead of the worktree")
    ap.add_argument("--apply", type=Path, metavar="CANDIDATE", help="atomically replace after validation")
    ap.add_argument("--expect", metavar="SHA256", help="base printed by the last read; required with --apply")
    args = ap.parse_args(argv)
    root = args.repo.resolve()
    if bool(args.apply) != bool(args.expect) or (args.apply and args.staged):
        ap.error("--apply and --expect must be used together, never with --staged")
    try:
        if args.apply:
            replace(root, args.apply.read_bytes(), args.expect)
        data = read_source(root, REL, args.staged)
        rows = validate_live(data, root, staged=args.staged, fragments=args.links or args.staged, base_rev=args.base_rev)
        print(view(rows[QUEUE][0]))
        print(f"Base SHA256: {digest(data)}")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Invalid {REL}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
