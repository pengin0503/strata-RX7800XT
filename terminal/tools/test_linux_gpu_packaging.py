"""Exercise the live Linux packaging configure paths without CUDA, ROCm or a GPU.

The former Windows CUDA builder and .bat readers were deliberately retired in
this fork (see test_qwen4_35b_swift_gguf_r32). Record the actual cmake argv
from the Linux shell scripts, stopping before configure/build or packaging.
"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux GPU packages")
class LinuxRecipes(unittest.TestCase):
    def configure(self, name, variant, toolkit="13.0", **overrides):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for cmd, body in {
                "nvcc": 'echo "Cuda compilation tools, release $FAKE_CUDA, build fixture"',
                "cmake": 'pwd > "$CAPTURE"; printf "%s\\n" "$@" >> "$CAPTURE"; exit 77',
            }.items():
                path = tmp / cmd
                path.write_text("#!/bin/sh\n" + body + "\n")
                path.chmod(0o755)
            capture = tmp / "args"
            env = dict(PATH=d + os.pathsep + os.defpath, HOME=d, OUT=str(tmp/"out"),
                       HP=d, FAKE_CUDA=toolkit, CAPTURE=str(capture), VARIANT=variant, **overrides)
            completed = subprocess.run(["bash" if name == "build_hip_linux.sh" else "sh", str(ROOT/"tools"/"packaging"/name)], cwd=tmp, env=env,
                                       capture_output=True, text=True, timeout=10)
            self.assertNotEqual(completed.returncode, 0)
            return capture.read_text().splitlines() if capture.exists() else []

    def test_rtx3060_available_in_both_linux_packages(self):
        for variant, toolkit, legacy, last in (("cuda12","12.9","ON","89"), ("cuda13","13.0","OFF","120")):
            with self.subTest(variant=variant):
                args=self.configure("build_cuda_linux.sh",variant,toolkit)
                self.assertEqual(Path(args[0]).resolve(),ROOT)
                self.assertEqual(args[args.index("-S")+1],"engine")
                arch=next(a for a in args if a.startswith("-DCMAKE_CUDA_ARCHITECTURES="))
                self.assertIn("86-real",arch.split("=")[1].split(";"))
                self.assertTrue(arch.endswith(";"+last+"-virtual"))
                self.assertIn("-DSTRATA_EXPERIMENTAL_SM60="+legacy,args)
                self.assertIn("-DSTRATA_NATIVE_EXPERTS=ON",args)
                self.assertIn("-DCMAKE_BUILD_TYPE=Release",args)

    def test_linux_cuda_override_and_mismatch(self):
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86-real;86-virtual",
                      self.configure("build_cuda_linux.sh","cuda13",ARCHS="86"))
        self.assertEqual(self.configure("build_cuda_linux.sh","cuda13","12.9"),[])

    def test_rx7800xt_arch_configuration(self):
        args=self.configure("build_hip_linux.sh","rx7900")
        self.assertEqual(Path(args[0]).resolve(),ROOT)
        self.assertIn("-DSTRATA_ENABLE_HIP=ON",args)
        self.assertIn("-DSTRATA_ENABLE_CUDA=OFF",args)
        self.assertIn("gfx1101",next(a for a in args if a.startswith("-DCMAKE_HIP_ARCHITECTURES=")).split("=")[1].split(";"))
        self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1101",self.configure("build_hip_linux.sh","rx7900",ARCHS="gfx1101"))
