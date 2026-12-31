"""Real local CMake fixture: skip only a still-valid configure, always build target."""
from pathlib import Path
import tempfile
import unittest
import shutil
from tools import cmake_target_loop as c

@unittest.skipUnless(shutil.which("cmake"),"requires host CMake")
class Incremental(unittest.TestCase):
    def make(self,root):
        src=root/"src";src.mkdir()
        (src/"CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.20)\nproject(probe NONE)\n"
            'option(FEATURE "test" OFF)\nfile(WRITE "${CMAKE_BINARY_DIR}/configured.txt" "${FEATURE}")\n'
            'add_custom_target(one COMMAND ${CMAKE_COMMAND} -E touch "${CMAKE_BINARY_DIR}/one")\n'
            'add_custom_target(two COMMAND ${CMAKE_COMMAND} -E touch "${CMAKE_BINARY_DIR}/two")\n')
        return src
    def test_relative_launcher_with_args_is_resolved(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            wrapper=root/"local-launcher";wrapper.write_text("#!/bin/sh\nexec \"$@\"\n");wrapper.chmod(0o755)
            opts=["FEATURE=ON","CMAKE_CXX_COMPILER_LAUNCHER:STRING=local-launcher;--arg"]
            with patch.dict(os.environ,{"PATH":str(root)+":"+os.environ["PATH"]}):
                c.run(src,build,opts,["one"],1)
                self.assertEqual(c.run(src,build,opts,["one"],1)["configure_runs"],0)
                wrapper.write_text("#!/bin/sh\n# revised\nexec \"$@\"\n")
                with self.assertRaisesRegex(ValueError,"toolchain"):
                    c.run(src,build,opts,["one"],1)

    def test_build_program_revision_forces_configure_not_fake_warm_build(self):
        import os, subprocess
        if not shutil.which("make"):self.skipTest("requires Make")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            ninja=shutil.which("make")
            wrapper=root/"ninja-wrapper"
            wrapper.write_text(f"#!/bin/sh\nexec {ninja} \"$@\"\n");wrapper.chmod(0o755)
            subprocess.run(["cmake","-G","Unix Makefiles","-S",str(src),"-B",str(build),f"-DCMAKE_MAKE_PROGRAM={wrapper}"],
                           capture_output=True,check=True)
            c.run(src,build,["FEATURE=ON"],["one"],1)
            wrapper.write_text(f"#!/bin/sh\n# new revision\nexec {ninja} \"$@\"\n")
            self.assertEqual(c.run(src,build,["FEATURE=ON"],["one"],1)["configure_runs"],1)
            self.assertEqual(c.run(src,build,["FEATURE=ON"],["one"],1)["configure_runs"],0)

    def test_nonregular_cache_or_lock_fails_without_launching_cmake(self):
        import os
        for name in ("CMakeCache.txt",c.LOCK):
            with self.subTest(name=name),tempfile.TemporaryDirectory() as d:
                root=Path(d);src=self.make(root);build=root/"build";build.mkdir()
                os.mkfifo(build/name)
                with self.assertRaises((OSError,ValueError)):
                    c.run(src,build,["FEATURE=ON"],["one"],1,
                          launch=lambda *_a,**_k:self.fail("nonregular metadata must not launch"))

    def test_unchanged_cache_skips_configure_and_dedups_targets(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            a=c.run(src,build,["FEATURE=ON"],["one","two","one"],2)
            self.assertEqual(a["configure_runs"],1)
            self.assertEqual(a["targets"],["one","two"])
            self.assertTrue((build/"one").exists() and (build/"two").exists())
            b=c.run(src,build,["FEATURE=ON"],["one"],2)
            self.assertEqual(b["configure_runs"],0)
            self.assertEqual(b["build_runs"],1)
            # Request changes are not silently ignored.
            d=c.run(src,build,["FEATURE=OFF"],["one"],2)
            self.assertEqual(d["configure_runs"],1)
            self.assertEqual((build/"configured.txt").read_text(),"OFF")
    def test_changed_top_level_defines_new_make_target_before_multi_target_build(self):
        import subprocess
        if not shutil.which("make"):self.skipTest("requires Unix Makefiles")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            subprocess.run(["cmake","-G","Unix Makefiles","-S",str(src),"-B",str(build)],
                           check=True,capture_output=True)
            c.run(src,build,["FEATURE=ON"],["one"],2)
            with (src/"CMakeLists.txt").open("a") as f:
                f.write('add_custom_target(three COMMAND ${CMAKE_COMMAND} -E touch "${CMAKE_BINARY_DIR}/three")\n')
            result=c.run(src,build,["FEATURE=ON"],["one","three"],2)
            self.assertEqual(result["configure_runs"],1)
            self.assertTrue((build/"three").exists())
            self.assertEqual(c.run(src,build,["FEATURE=ON"],["three"],2)["configure_runs"],0)

    def test_nested_and_external_configure_inputs_changed_without_top_level_edit(self):
        import os, subprocess
        if not shutil.which("make"):self.skipTest("requires Unix Makefiles")
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build";sub=src/"sub";sub.mkdir()
            external=root/"external.cmake";external.write_text('add_custom_target(alpha COMMAND ${CMAKE_COMMAND} -E touch "${CMAKE_BINARY_DIR}/alpha")\n')
            (sub/"CMakeLists.txt").write_text(f'include("{external}")\n')
            with (src/"CMakeLists.txt").open("a") as out:out.write("add_subdirectory(sub)\n")
            subprocess.run(["cmake","-G","Unix Makefiles","-S",str(src),"-B",str(build)],check=True,capture_output=True)
            c.run(src,build,["FEATURE=ON"],["alpha"],2)
            old=external.stat()
            external.write_text(external.read_text().replace("alpha","bravo"))
            os.utime(external,ns=(old.st_atime_ns,old.st_mtime_ns))
            result=c.run(src,build,["FEATURE=ON"],["one","bravo"],2)
            self.assertEqual(result["configure_runs"],1)
            self.assertTrue((build/"bravo").exists())
            self.assertEqual(c.run(src,build,["FEATURE=ON"],["bravo"],2)["configure_runs"],0)
            # Editing a nested CMakeLists, not the external include or root.
            with (sub/"CMakeLists.txt").open("a") as out:out.write('add_custom_target(nested)\n')
            self.assertEqual(c.run(src,build,["FEATURE=ON"],["one","nested"],2)["configure_runs"],1)

    def test_dependency_change_during_build_refuses_stamp(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            inc=src/"extra.cmake";inc.write_text("set(HELLO 1)\n")
            with (src/"CMakeLists.txt").open("a") as f:f.write("include(extra.cmake)\n")
            c.run(src,build,["FEATURE=ON"],["one"],1)
            def launch(argv,**kwargs):
                proc=subprocess.run(argv,**kwargs)
                if "--build" in argv:inc.write_text("set(HELLO 2)\n")
                return proc
            with self.assertRaisesRegex(ValueError,"configure input"):
                c.run(src,build,["FEATURE=ON"],["one"],1,launch=launch)

    def test_wrong_checkout_refused_and_manual_reconfigure_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            c.run(src,build,["FEATURE=ON"],["one"],2)
            path=build/"CMakeCache.txt";path.write_text(path.read_text().replace("FEATURE:BOOL=ON","FEATURE:BOOL=OFF"))
            self.assertEqual(c.run(src,build,["FEATURE=ON"],["one"],2)["configure_runs"],1)
            elsewhere=root/"other";elsewhere.mkdir()
            with self.assertRaisesRegex(ValueError,"source"):
                c.run(elsewhere,build,["FEATURE=ON"],["one"],2)
    def test_changed_compiler_refuses_old_objects_before_build(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            exe=root/"compiler";exe.write_bytes(b"first")
            opts=["FEATURE=ON",f"STRATA_OFFLINE_HIPCLANG:FILEPATH={exe}"]
            c.run(src,build,opts,["one"],2)
            exe.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError,"toolchain"):
                c.run(src,build,opts,["one"],2)

    def test_changed_compiler_launcher_refuses_previous_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);src=self.make(root);build=root/"build"
            wrapper=root/"launcher";wrapper.write_bytes(b"first")
            opts=["FEATURE=ON",f"CMAKE_CXX_COMPILER_LAUNCHER:STRING={wrapper};--arg"]
            c.run(src,build,opts,["one"],1)
            wrapper.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError,"toolchain"):
                c.run(src,build,opts,["one"],1)

if __name__=="__main__":
    unittest.main()
