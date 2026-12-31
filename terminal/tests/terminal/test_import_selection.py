"""End-to-end file discovery: preserve an explicit model, separate PLE from model files."""
from pathlib import Path
import struct
from unittest import mock

import setup
from strata_cli.cli import _import_words
from strata_control import models
from strata_control.profiles import ProfileError
from tests.terminal.test_own_files import Base, Q2, gguf_bytes

PLE = "Qwen4-35B-A3B-PLE-Q8_0.gguf"


def mix_header(size=248,version=1,declared=None):
    """Physical MIX1 header only, not a claim the model graph is executable."""
    return struct.pack("<4sIQ",b"MIX1",version,size if declared is None else declared)+bytes(size-16)



class Discovery(Base):
    def test_named_second_shard_reports_absent_first_not_a_broken_header(self):
        folder = self.put(self.base, Q2[1:], ["Q2_0"])
        plan = models.plan_import(str(folder / Q2[1]))
        self.assertEqual(plan["issues"], ["incomplete_or_invalid_shard_set"])
        self.assertEqual(plan["missing_shards"], [Q2[0]])
        self.assertEqual(plan["plain_issues"], [Q2[0] + " is missing"])
        self.assertEqual(plan["file_count"], 1)

    def test_bad_shard_position_does_not_pick_an_unrelated_set(self):
        folder = self.put(self.base, Q2, ["Q2_0"])
        for i in ("00000", "00003"):
            bad = folder / Q2[0].replace("00001", i)
            bad.write_bytes(b"bad")
            with self.assertRaisesRegex(ProfileError, "shard"):
                models.plan_import(str(bad))

    def test_duplicate_ordinals_do_not_double_the_reported_shard_set(self):
        folder = self.put(self.base, Q2, ["Q2_0"])
        duplicate = folder / Q2[0].replace(".gguf", ".GGUF")
        if duplicate.exists():
            self.skipTest("case-insensitive filesystem")
        duplicate.write_bytes(gguf_bytes(["Q2_0"]))
        self.assertIn("incomplete_or_invalid_shard_set", models.plan_import(str(folder))["issues"])

    def test_file_lookalike_directory_and_auxiliaries_do_not_hide_nested_gguf(self):
        parent = self.base / "models.gguf"
        folder = self.put(parent / "Q2", Q2, ["Q2_0"])
        for name in (PLE, "mtp-q2_0.gguf", "mmproj.gguf"):
            (parent / name).write_bytes(b"sidecar")
        self.assertEqual(models.plan_import(str(self.base))["model_dir"], str(folder))
        self.assertEqual(models.plan_import(str(parent))["model_dir"], str(folder))

    def test_a_nested_model_folder_is_catalogued_once(self):
        folder = self.put(self.base / "Q2", Q2, ["Q2_0"])
        with mock.patch.object(models, "_list_gguf", wraps=models._list_gguf) as ls:
            self.assertEqual(models.plan_import(str(self.base))["issues"], [])
        self.assertEqual(ls.call_args_list.count(mock.call(folder)), 1)

    def test_many_unknown_sets_do_not_reparse_catalog_per_model(self):
        folder = self.put(self.base / "many", [f"unknown-{n}.gguf" for n in range(64)], ["Q2_0"])
        reads = []
        read = Path.read_text

        def record(path, *args, **kwargs):
            if path.name == "gguf_fingerprints.json":
                reads.append(path)
            return read(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", record):
            plan = models.plan_import(str(folder))
        self.assertIn("multiple_model_groups", plan["issues"])
        self.assertEqual(len(plan["folder_holds"]), 64)
        self.assertLessEqual(len(reads), 1)

    def test_incomplete_recursive_inventory_never_selects_a_subset_as_complete(self):
        folder=self.put(self.base/"a",Q2,["Q2_0"])
        self.put(self.base/"b",["custom.gguf"],["IQ3_S"])
        with mock.patch.object(models,"MAX_TREE_DIRS",2):
            self.assertIsNone(models.own_path_problem(str(self.base)))
            with self.assertRaisesRegex(ProfileError,"inventory|narrower"):
                models.plan_import(str(self.base))
            self.assertEqual(models.plan_import(str(folder/Q2[1]))["issues"],[])

    def test_truncated_directory_inventory_requires_explicit_file(self):
        self.put(self.base,Q2,[ "Q2_0" ])
        self.put(self.base,["something.gguf"],["IQ3_S"])
        with mock.patch.object(models,"MAX_LISTED",1):
            with self.assertRaisesRegex(ProfileError,"inventory|too many|choose"):
                models.plan_import(str(self.base))
            self.assertEqual(models.plan_import(str(self.base/Q2[0]))["issues"],[])

    def test_mix_preview_validates_physical_header_and_extent(self):
        p=self.base/"x.mix"
        for data in (b"MIX1",b"ZZZZ"+mix_header()[4:],mix_header(version=2),mix_header(declared=500)):
            with self.subTest(data=data[:16]):
                p.write_bytes(data)
                plan=models.plan_import(str(p))
                self.assertTrue(plan["issues"])
                self.assertIsNone(plan["candidate_selection"])
        p.write_bytes(mix_header())
        self.assertEqual(models.plan_import(str(p))["issues"],[])
        p.write_bytes(b"bad")
        with mock.patch.object(setup,"_OWN_FIRST",p),self.assertRaises(SystemExit):
            setup._own_model_file(self.base,"published.gguf",True)

    def test_mix1_suffix_uses_the_same_native_wire_header(self):
        p=self.base/"native.mix1"
        p.write_bytes(mix_header())
        self.assertEqual(models.plan_import(str(p))["file_kind"],"mix")
        self.assertEqual(models.plan_import(str(self.base))["file_kind"],"mix")
        (self.base/PLE).write_bytes(b"sidecar")
        chosen,ple=setup._own_model_file(self.base,"not-here.gguf",True)
        self.assertEqual((chosen,ple),(p,self.base/PLE))
        from strata_cli.launch.runner import _mix_inputs,files_present
        self.assertEqual(_mix_inputs({"model":str(p),"ple":str(self.base/PLE)}),(str(p),str(self.base/PLE)))
        self.assertEqual(files_present({"args":[str(self.base/"missing.mix1")]}),[str(self.base/"missing.mix1")])

    def test_mix_cannot_silently_override_native_files(self):
        folder = self.put(self.base, Q2, ["Q2_0"])
        (folder / "old.mix").write_bytes(b"old")
        plan = models.plan_import(str(folder))
        self.assertIn("multiple_model_groups", plan["issues"])
        self.assertIsNone(plan["candidate_selection"])
        self.assertEqual({h["file"] for h in plan["folder_holds"]}, {"old.mix", Q2[0]})
        self.assertEqual(models.plan_import(str(folder / Q2[0]))["issues"], [])

    def test_nested_mix_and_ple_are_not_mislabeled_gguf(self):
        folder = self.base / "mix"
        folder.mkdir()
        (folder / "legacy.mix").write_bytes(mix_header())
        (folder / PLE).write_bytes(b"sidecar")
        plan = models.plan_import(str(self.base))
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["file_kind"], "mix")
        self.assertIn(".mix file", _import_words(plan))
        self.assertEqual(plan["ignored_auxiliary_files"], [PLE])
        self.assertEqual(plan["model_dir"], str(folder))

    def test_two_mix_files_require_explicit_choice(self):
        for name in ("a.mix", "b.mix"):
            (self.base / name).write_bytes(mix_header())
        plan = models.plan_import(str(self.base))
        self.assertEqual(plan["issues"], ["multiple_model_groups"])
        self.assertIsNone(plan["candidate_selection"])
        choice = models.plan_import(str(self.base / "b.mix"))
        self.assertEqual(choice["issues"], [])
        self.assertEqual(choice["candidate_selection"]["suggested_label"], "b")

    def test_ple_match_is_not_an_arbitrary_substring(self):
        model = self.base / "Apple.gguf"
        model.write_bytes(gguf_bytes(["Q2_0"]))
        (self.base / PLE).write_bytes(b"sidecar")
        mix = self.base / "a.mix"
        mix.write_bytes(mix_header())
        self.assertEqual(models.plan_import(str(mix))["ignored_auxiliary_files"], [PLE])
        self.assertEqual(setup.own_path_gguf_in(self.base), model)
        with self.assertRaisesRegex(ProfileError, "PLE"):
            models.plan_import(str(self.base / PLE))

    def test_setup_prefers_the_exact_person_selected_file(self):
        native = self.base / "swift.gguf"
        native.write_bytes(gguf_bytes(["Q2_0"]))
        for name in ("a.mix", "z.mix", PLE):
            (self.base / name).write_bytes(mix_header() if name.endswith(".mix") else b"other")
        with mock.patch.object(setup, "_OWN_FIRST", native):
            self.assertEqual(setup._own_model_file(self.base, "published.gguf", True), (native, None))
        other = self.base / "z.mix"
        with mock.patch.object(setup, "_OWN_FIRST", other):
            self.assertEqual(setup._own_model_file(self.base, "published.gguf", True), (other, self.base / PLE))

    def test_fingerprint_cache_refreshes_and_does_not_share_mutable_plans(self):
        import json
        root = self.base / "catalog"
        (root / "data").mkdir(parents=True)
        file = root / "data" / "gguf_fingerprints.json"
        key = next(iter(sorted(models.SUPPORTED_SELECTIONS)))
        file.write_text(json.dumps({key: {"files": ["one.gguf"]}}))
        with mock.patch.object(models, "ROOT", root):
            first = models._candidate_selection([self.base / "one.gguf"])
            first["setup_args_hint"].append("--other")
            self.assertNotIn("--other", models._candidate_selection([self.base / "one.gguf"])["setup_args_hint"])
            file.write_text(json.dumps({key: {"files": ["another.gguf"]}}))
            self.assertIsNone(models._candidate_selection([self.base / "one.gguf"]))
            self.assertIsNotNone(models._candidate_selection([self.base / "another.gguf"]))

    def test_discovery_and_installed_list_take_one_snapshot(self):
        import os
        from strata_control import discovery
        from types import SimpleNamespace
        with mock.patch.dict(os.environ), mock.patch.object(discovery, "places", return_value=[
                SimpleNamespace(path=self.base, source="here")]) as places:
            os.environ.pop("STRATA_INSTALL_DIR", None)
            rows = models.list_installed()
            self.assertEqual((rows["install_dir"], rows["install_dir_source"]), (str(self.base), "here"))
            self.assertEqual(places.call_count, 1)

    def test_setup_finds_first_shard_without_changing_uppercase_suffix(self):
        shards = [self.base / ("my-swift-0000%d-OF-00002.GGUF" % i) for i in (1, 2)]
        for shard in shards:
            shard.write_bytes(gguf_bytes(["Q2_0"]))
        first = setup._picked_model_file(shards[1])
        self.assertEqual(first, shards[0])
        with mock.patch.object(setup, "_OWN_FIRST", first):
            self.assertEqual(setup.gguf_dir_shards(self.base, setup.FAMILIES["qwen"], "Q2_0"), shards)
        self.assertEqual(models.plan_import(str(shards[1]))["file_count"], 2)

    def test_legacy_mix_setup_uses_the_explicit_custom_source(self):
        mix = self.base / "b.MIX"
        mix.write_bytes(b"old")
        self.assertEqual(setup._picked_model_file(mix), mix)

    def test_legacy_and_native_configs_report_missing_paths_only_once(self):
        from strata_cli.launch.runner import files_present
        swift, mix, ple = (str(self.base / p) for p in ("swift.gguf", "old.mix", PLE))
        self.assertEqual(files_present({"args": ["--native", swift, "--ple-gguf", swift, "--mtp", "1"]}), [swift])
        self.assertEqual(files_present({"args": ["--native", mix], "model": mix, "ple": ple, "engine_kind": "strata-mix"}), [mix, ple])
        self.assertEqual(files_present({"mix_model": mix, "ple_path": ple, "arch": "qwen4exp_mix1"}), [mix, ple])

    def test_reuse_checks_primary_file_not_a_coincidental_sidecar(self):
        from strata_cli.launch import runner as run
        from types import SimpleNamespace
        want = self.base / "swift.gguf"
        want.touch()
        other = self.base / "other.gguf"
        other.touch()
        runner = SimpleNamespace(s=SimpleNamespace(model_path=str(want), data_dir=None))
        cfg = {"args": ["--native", str(other), "--ple-gguf", str(want)]}
        with mock.patch.object(run, "read_config", return_value=cfg):
            self.assertFalse(run.Runner.installed_serves_request(runner, self.base / "run.json"))
            cfg["args"] = ["--native", str(want), "--ple-gguf", str(other)]
            self.assertTrue(run.Runner.installed_serves_request(runner, self.base / "run.json"))

    def test_mix_uses_the_recorded_path_and_not_an_unrelated_config_argument(self):
        from strata_cli.launch import runner as run
        from types import SimpleNamespace
        want = self.base / "first.mix"
        want.touch()
        runner = SimpleNamespace(s=SimpleNamespace(model_path=str(want), data_dir=None))
        cfg = {"engine_kind": "strata-mix", "model": str(want)}
        with mock.patch.object(run, "read_config", return_value=cfg):
            self.assertTrue(run.Runner.installed_serves_request(runner, self.base / "run.json"))
            cfg["model"] = str(self.base / "other.mix")
            self.assertFalse(run.Runner.installed_serves_request(runner, self.base / "run.json"))

    def test_fallback_report_only_consults_the_bounded_tail(self):
        from strata_cli.launch import runner as run
        from types import SimpleNamespace
        log = self.base / "log"
        runner = SimpleNamespace(notices=[], config_path=self.base / "run.json", emit=mock.Mock())
        split = Path(str(log) + ".split-engine")
        split.write_bytes(b"sfnx: stale\n" + b"x" * 70000 + b"\nnew run\n")
        with mock.patch.object(run, "read_config", return_value={"log": str(log)}):
            run.Runner.report_split_fallback(runner, {"split_fallback": True})
            self.assertNotIn("stale", runner.notices[-1])
            with split.open("ab") as out:
                out.write(b"sfnx: current failure\n")
            run.Runner.report_split_fallback(runner, {"split_fallback": True})
            self.assertIn("current failure", runner.notices[-1])

    def test_split_log_cannot_report_the_last_launchs_error(self):
        from strata_cli.launch import runner as run
        from types import SimpleNamespace
        log = self.base / "run"
        runner = SimpleNamespace(notices=[], config_path=self.base / "run.json", emit=mock.Mock(), server_log_path=lambda: None)
        split = Path(str(log) + ".split-engine")
        split.write_text("sfnx: old failure\n")
        with mock.patch.object(run, "read_config", return_value={"log": str(log)}):
            runner._marks = run.Runner.log_marks(runner)
            with split.open("a") as out:
                out.write("new launch\n")
            run.Runner.report_split_fallback(runner, {"split_fallback": True})
            self.assertNotIn("old failure", runner.notices[-1])
            with split.open("a") as out:
                out.write("sfnx: current failure\n")
            run.Runner.report_split_fallback(runner, {"split_fallback": True})
            self.assertIn("current failure", runner.notices[-1])

    def test_split_swift_uses_chosen_set_not_ple_or_legacy_mix(self):
        import json
        from strata_cli.launch import runner as run
        from types import SimpleNamespace
        catalog = json.loads((models.ROOT / "data" / "gguf_fingerprints.json").read_text())
        names = catalog["swift/IQ3_XXS"]["files"]
        folder = self.put(self.base / "Swift", names, ["IQ3_XXS"])
        (folder / PLE).write_bytes(b"table")
        (folder / "mtp-q4_0.gguf").write_bytes(b"draft")
        (folder / "legacy.mix").write_bytes(b"legacy")
        plan = models.plan_import(str(folder / names[1]))
        self.assertEqual(plan["issues"], [])
        self.assertEqual(plan["candidate_selection"]["family"], "swift")
        self.assertEqual(plan["file_count"], 2)
        self.assertEqual(models.plan_import(str(folder))["issues"], ["multiple_model_groups"])
        runner = SimpleNamespace(s=SimpleNamespace(model_path=str(folder / names[1]), data_dir=None))
        cfg = {"args": ["--native", str(folder / names[0]), "--ple-gguf", str(folder / PLE)]}
        with mock.patch.object(run, "read_config", return_value=cfg):
            self.assertTrue(run.Runner.installed_serves_request(runner, self.base / "run.json"))
            cfg["args"][1] = str(folder / "legacy.mix")
            self.assertFalse(run.Runner.installed_serves_request(runner, self.base / "run.json"))
