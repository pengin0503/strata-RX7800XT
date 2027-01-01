"""Behavioural handoff contracts: source, writer, Git index and actual cold start."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(Path(__file__).resolve().parent)]
import next_action as na
from next_action_fixture import BASE, make

class Contract(unittest.TestCase):
    def test_schema_rejects_ambiguity_and_archival_append(self):
        record = next(x for x in BASE.splitlines() if x.startswith("| HOST"))
        current = next(x for x in BASE.splitlines() if x.startswith("| NOW"))
        for case in (
            BASE + "\n## History\n- stale task", BASE.replace("## Next Action Queue","## Priority"),
            BASE + "\n## Next Action Queue", BASE.replace("| NEXT |", "| NOW |"),
            BASE.replace("| NOW |", "| NEXT |"), BASE.replace("| NOW |", "| WAIT |"),
            BASE.replace("| FIX |", "| PLAN |"), BASE.replace("Run on board","Select the route"),
            BASE.replace("Compare exact output", ""), BASE.replace("| HOST |","| NOW |"),
            BASE.replace("[Evidence](source.md)", "no evidence"), BASE.replace(current,"    "+current),
            BASE.replace(record, record+"\n- Active priority: repeat it"), BASE + "x" * na.MAX_BYTES,
        ):
            with self.subTest(case=case[-64:]), self.assertRaises(ValueError):
                na.parse(case.encode())
        ok = BASE.replace("| NOW |", "| WAIT |").replace("| NEXT |", "| BOARD |")
        self.assertEqual(na.parse(ok.encode())[na.QUEUE][0][0], "WAIT")

    def test_validate_before_replacing_and_refuse_stale_base(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); make(root); path=root/na.REL; data=path.read_bytes()
            for old,new in [("source.md","missing.md"),("source.md#proof","source.md#absent")]:
                with self.assertRaises(ValueError): na.replace(root,data.replace(old.encode(),new.encode()),na.digest(data))
                self.assertEqual(path.read_bytes(),data)
            revised=data.replace(b"Select the route",b"Select a better route")
            na.replace(root,revised,na.digest(data))
            with self.assertRaisesRegex(ValueError,"stale"): na.replace(root,data,na.digest(data))
            self.assertEqual(path.read_bytes(),revised)
            self.assertFalse(path.with_name(path.name+".lock").exists())

    def test_closure_and_reopening_are_explicit(self):
        old=BASE.encode()
        now=next(s for s in BASE.splitlines() if s.startswith("| NOW"))
        removed=BASE.replace(now+"\n","").replace("| NEXT | YIELD", "| NOW | YIELD")
        with self.assertRaisesRegex(ValueError,"PLAN"): na.transition(old,removed.encode())
        closed=removed.replace("| HOST | FIX",now.replace("| NOW |","| DONE |")+"\n| HOST | FIX")
        na.transition(old,closed.encode())
        with self.assertRaisesRegex(ValueError,"REOPEN"): na.transition(closed.encode(),old)
        na.transition(closed.encode(),old.replace(b"Compare exact output",b"REOPEN: exact output changed"))

    def test_index_not_worktree_and_changed_anchor(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); make(root)
            def git(*args):
                return subprocess.run(["git","-c","user.name=test","-c","user.email=t@example.test",*args],
                             cwd=root,check=True,capture_output=True)
            git("init","-q"); git("add",".");git("commit","-qm","initial")
            page=root/na.REL
            page.write_text(BASE.replace("| NEXT |","| NOW |"));git("add",na.REL)
            page.write_text(BASE)
            def check(): return subprocess.run([sys.executable,str(ROOT/"tools/next_action.py"),"--repo",str(root),"--staged"],capture_output=True,text=True)
            self.assertIn("only NOW",check().stderr)
            git("add",na.REL); self.assertEqual(check().returncode,0)
            source=root/"docs/source.md";source.write_text("# Changed\n");git("add","docs/source.md");source.write_text("# Proof\n")
            self.assertIn("missing anchor",check().stderr)

    def test_source_and_snapshots_never_get_reinterpreted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);make(root)
            cli=[sys.executable,str(ROOT/"tools/agy_context_pack.py"),"--repo",str(root),"--simulate-os","linux-headless"]
            # A historical page and snapshot may contain a plausible NOW but can never win.
            for name in ("NEXT_ACTION_ARCHIVE_old.md","AGY_LAST_HANDOFF.md"):
                (root/"docs"/name).write_text(BASE.replace("Select the route","WRONG"))
            for args in (["--json"],["--compact"],["--write-handoff"]):
                p=subprocess.run(cli+args,capture_output=True,text=True); self.assertEqual(p.returncode,0,p.stderr)
                value=(root/".strata-local/AGY_LAST_HANDOFF.md").read_text() if args==["--write-handoff"] else p.stdout
                self.assertIn("Select the route",value); self.assertNotIn("WRONG",value)
                self.assertLess(value.index("Select the route"),value.index("Measure yield"))
            (root/na.REL).write_text(BASE+"\n## History\n- plausible old task\n")
            p=subprocess.run(cli+["--compact"],capture_output=True,text=True)
            self.assertNotEqual(p.returncode,0); self.assertEqual(p.stdout,"")

    def test_aged_out_id_cannot_be_silently_reopened_or_its_history_rewritten(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); make(root)
            def git(*args):
                return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=t@example.test", *args],
                                      cwd=root, check=True, capture_output=True)
            git("init", "-q"); git("add", "."); git("commit", "-qm", "base")
            data = (root / na.REL).read_bytes()
            aged = b"".join(line for line in data.splitlines(keepends=True) if not line.startswith(b"| HOST | FIX |"))
            with self.assertRaisesRegex(ValueError, "receipt"): na.validate_live(aged, root)
            na.replace(root, aged, na.digest(data))
            receipt = root / na.receipt_path("FIX")
            self.assertIn(b"../../source.md", receipt.read_bytes())
            git("add", "."); git("commit", "-qm", "age out")
            pos = aged.index(b"| BOARD |")
            rerun = aged[:pos] + b"| NEXT | FIX | Retry fix | Check again | [Evidence](source.md) |\n" + aged[pos:]
            with self.assertRaisesRegex(ValueError, "receipt"): na.validate_live(rerun, root)
            # Leave the other pending ID in place; explicitly reopen the documented scope.
            idx = aged.index(b"| BOARD |")
            row = b"| NEXT | FIX | Recheck the fix | REOPEN: backend changed | [Evidence](source.md) |\n"
            na.replace(root, aged[:idx] + row + aged[idx:], na.digest(aged))
            self.assertIn(b"REOPEN:", (root / na.REL).read_bytes())
            receipt.write_text("# wiped\n")
            with self.assertRaisesRegex(ValueError, "append-only"): na.validate_live((root / na.REL).read_bytes(),root)

    def test_direct_committed_removal_stays_visible_after_unrelated_commit(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); make(root)
            def git(*args):
                return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=t@example.test", *args],
                                      cwd=root, check=True, capture_output=True)
            git("init", "-q"); git("add", "."); git("commit", "-qm", "base")
            page = root / na.REL
            removed = "\n".join(x for x in BASE.split("\n") if not x.startswith("| NOW |"))
            removed = removed.replace("| NEXT | YIELD", "| NOW | YIELD")
            page.write_text(removed)
            git("add", na.REL); git("commit", "--no-verify", "-qm", "direct edit")
            (root / "unrelated.txt").write_text("change")
            git("add", "unrelated.txt"); git("commit", "-qm", "unrelated")
            cli = [sys.executable, str(ROOT / "tools/agy_context_pack.py"), "--repo", str(root), "--compact"]
            invalid = subprocess.run(cli, capture_output=True, text=True)
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("PLAN", invalid.stderr)
            self.assertEqual(invalid.stdout, "")
            # A deliberate restoration from the prior valid page repairs it.
            page.write_text(BASE)
            self.assertEqual(subprocess.run(cli, capture_output=True).returncode, 0)
            git("add", na.REL); git("commit", "-qm", "restore")
            # No Git fetch on depth=1/source snapshots. The missing transition is explicit.
            shallow = root / "shallow"
            git("clone", "--depth=1", root.as_uri(), str(shallow))
            check = subprocess.run([sys.executable, str(ROOT / "tools/next_action.py"), "--repo", str(shallow)],
                                   capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn("shallow checkout", check.stderr)
            self.assertIn("[NOW] PLAN", check.stdout)

    def test_aged_record_after_committed_closure_and_interrupted_writer(self):
        import fcntl
        import os
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); make(root)
            def git(*args):
                return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=t@example.test", *args],
                                      cwd=root, check=True, capture_output=True)
            git("init", "-q"); git("add", "."); git("commit", "-qm", "base")
            now = next(x for x in BASE.splitlines() if x.startswith("| NOW"))
            changed = BASE.replace(now + "\n", "").replace("| NEXT | YIELD", "| NOW | YIELD")
            closed = changed.replace("| HOST | FIX", now.replace("| NOW |", "| DONE |") + "\n| HOST | FIX")
            page = root / na.REL
            na.replace(root, closed.encode(), na.digest(BASE.encode()))
            git("add", na.REL); git("commit", "-qm", "close")
            aged = closed.replace(now.replace("| NOW |", "| DONE |") + "\n", "").encode()
            fd = os.open(page.parent, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "in progress"):
                    na.replace(root, aged, na.digest(closed.encode()))
            finally:
                os.close(fd)
            # Same as a killed writer: descriptor closes, no stale sentinel blocks progress.
            na.replace(root, aged, na.digest(closed.encode()))
            self.assertTrue((root / na.receipt_path("PLAN")).is_file())
            self.assertEqual(na.validate_live(aged, root)[na.QUEUE][0][1], "YIELD")
            git("add", "."); git("commit", "-qm", "age out")
            receipt = root / na.receipt_path("PLAN")
            receipt.write_text("# wiped\n"); git("add", str(receipt)); git("commit", "-qm", "direct wipe")
            with self.assertRaisesRegex(ValueError, "append-only"):
                na.validate_live(aged, root)

    def test_current_link_can_reference_valid_source_line_and_encoded_heading(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); make(root)
            source = root / "docs/source.md"
            source.write_text("# 証明\nsecond line\n")
            for frag in ("L1-L2", "%E8%A8%BC%E6%98%8E"):
                na.validate(BASE.replace("#proof", "#" + frag).encode(), root, fragments=True)
            for frag in ("L3", "L2-L1", "absent"):
                with self.assertRaisesRegex(ValueError, "missing anchor"):
                    na.validate(BASE.replace("#proof", "#" + frag).encode(), root, fragments=True)

    def test_migration_kept_the_runbook_exactly(self):
        archive=ROOT/na.ARCHIVE
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                   "93c4842aa83bece71471643a9ec2053916ba155767eca1d0313e21f24089c673")
        self.assertIn(archive.name,(ROOT/na.REL).read_text())
        na.validate((ROOT/na.REL).read_bytes(),ROOT,fragments=True)

if __name__ == "__main__":
    unittest.main()
