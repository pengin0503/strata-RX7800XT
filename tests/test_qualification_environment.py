"""Measurement process loader and profiler isolation."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from tools.qualification_environment import validate_execution_environment
from tools import model_kernel_plan as planner


class QualificationEnvironment(unittest.TestCase):
    def test_loader_controls_never_interpreted_as_boolean_zero(self):
        for key in ("LD_PRELOAD","LD_AUDIT","LD_TRACE_LOADED_OBJECTS",
                    "CUDA_INJECTION64_PATH","HSA_TOOLS_LIB","ROCP_TOOL_LIBRARIES"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,key):
                validate_execution_environment({key:"0"})
        with tempfile.TemporaryDirectory() as d:
            validate_execution_environment({"LD_LIBRARY_PATH":d})
            for value in (".",d+":",": "+d,d+";"+d,"$ORIGIN"):
                with self.assertRaisesRegex(ValueError,"LD_LIBRARY_PATH"):
                    validate_execution_environment({"LD_LIBRARY_PATH":value})

    def test_fixture_preflight_rejects_injection_before_gpu(self):
        with tempfile.TemporaryDirectory() as d:
            with patch.dict("os.environ",{"LD_AUDIT":"inject.so"}), \
                 patch.object(planner,"verify_fixture_devices") as probe, \
                 patch("tools.kfd_placement_screen.zero_swap_used",return_value=True), \
                 patch("tools.kfd_unified_bench.read_pswp",return_value={"pswpin":0,"pswpout":0}):
                with self.assertRaisesRegex(ValueError,"LD_AUDIT"):
                    planner.execute_steps({"fixture_commands":[]},Path(d),"hip","AMD",None,60)
                probe.assert_not_called()
