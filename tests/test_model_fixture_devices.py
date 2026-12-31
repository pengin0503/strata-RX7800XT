"""One backend never needs the other runtime just to execute synthetic fixtures."""
import unittest
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from unittest.mock import patch
from tools import model_kernel_plan as plan

class DeviceScope(unittest.TestCase):
    def test_single_backend_calls_one_verified_probe(self):
        with patch("tools.strata_mixed_native_config.verify_amd_gpu",return_value="amd") as amd, \
             patch("tools.strata_mixed_native_config.verify_nv_gpu",return_value=("nv","bdf")) as nv, \
             patch("tools.strata_mixed_native_config.gpu_pair") as pair:
            self.assertEqual(plan.verify_fixture_devices("hip","amd",None),("amd",None))
            amd.assert_called_once_with("amd");nv.assert_not_called();pair.assert_not_called()
            self.assertEqual(plan.verify_fixture_devices("cuda",None,"nv"),(None,"nv"))
            nv.assert_called_once_with("nv")
    def test_both_backend_uses_one_model_inventory_and_one_pair_probe(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=io.StringIO();visits=[]
            model=dict(dense=[],experts=[],unclassified=[],model_supported=False,release_gate_eligible=False)
            def run_backend(data,build,backend,args,devices):
                visits.append((backend,devices))
                data["status"]="SELECTED_SYNTHETIC_FIXTURES_PASS"
                data["current_board_execution_complete"]=True
                return 0
            with patch.object(plan,"inventory",return_value=model) as read, \
                 patch.object(plan,"verify_fixture_devices",return_value=("amd","nv")) as verify, \
                 patch.object(plan,"validate_backend"),patch.object(plan,"verify_no_swap"), \
                 patch.object(plan,"run_backend_plan",side_effect=run_backend),redirect_stdout(out):
                rc=plan.main([str(root/"model.gguf"),"--execute","--backend","both",
                     "--hip-build-dir",str(root/"hip"),"--cuda-build-dir",str(root/"cuda"),
                     "--amd-uuid","amd","--nvidia-uuid","nv"])
            self.assertEqual(rc,0)
            read.assert_called_once()
            verify.assert_called_once()
            self.assertEqual(visits,[("hip",("amd","nv")),("cuda",("amd","nv"))])
            self.assertTrue(json.loads(out.getvalue())["current_board_execution_complete"])

    def test_both_backend_requires_both_devices(self):
        with self.assertRaises(ValueError):plan.verify_fixture_devices("both","amd",None)

if __name__=="__main__":unittest.main()
