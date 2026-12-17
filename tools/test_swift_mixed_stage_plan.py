from copy import deepcopy
import unittest

from swift_mixed_stage_plan import InvalidPlan, plan


MIB = 1 << 20
GIB = 1 << 30


def request():
    def dev(backend, bdf, arch, total, free, cap, reserve, fixed):
        return dict(backend=backend, runtime_ordinal=0, pci_bdf=bdf, arch=arch, total_vram_bytes=total*MIB,
                    free_vram_bytes=free*MIB, cap_vram_bytes=cap*MIB, reserve_vram_bytes=reserve*MIB,
                    fixed_vram_bytes=fixed*MIB, pinned_budget_bytes=512*MIB)
    return dict(
        schema="strata.swift-mixed-stage.v1",
        model_sha256="1"*64, session_sha256="2"*64, max_context=32768,
        transport=dict(kind="host_staged", prefill_rows=4096, verify_rows=8, prefill_slots=2, verify_slots=2),
        host=dict(available_bytes=14*GIB, reserve_bytes=2*GIB, unassigned_pinned_bytes=512*MIB),
        prefix=dev("cuda", "0000:06:00.0", "sm_86", 12288, 11900, 12000, 512, 1024),
        suffix=dev("hip", "0000:03:00.0", "gfx1101", 16384, 15400, 15360, 1024, 2048),
        layers=[dict(index=i, **{arch: dict(dense_bytes=40*MIB, expert_bytes=380*MIB,
                    kv_bytes=32*MIB if i % 4 == 3 else 0, state_bytes=0 if i % 4 == 3 else 3*MIB)
                    for arch in ["cuda", "hip"]}) for i in range(40)],
        cut_layer=None,
    )


class CapacityTest(unittest.TestCase):
    def test_fits_with_independent_caps_and_bounce_bytes(self):
        inp = request()
        pristine = deepcopy(inp)
        p = plan(inp)
        self.assertEqual(inp, pristine)
        self.assertEqual(p["status"], "capacity_fit")
        self.assertFalse(p["native_mixed_execution"])
        self.assertNotIn("combined_usable_vram_bytes", str(p))
        self.assertEqual(p["transport"]["prefill_bytes_per_row"], 32768)
        self.assertEqual(p["transport"]["verify_bytes_per_row"], 40976)
        self.assertEqual(p["host"]["transport_pinned_bytes"], 2*(2*4096*32768 + 2*331776))
        a, b = p["stages"]
        self.assertEqual(a["layers"], [0, p["cut_layer"]])
        self.assertEqual(b["layers"], [p["cut_layer"], 40])
        self.assertEqual(a["runtime_ordinal"], b["runtime_ordinal"])
        self.assertEqual(a["bounded_vram_bytes"], (12000 - (12288 - 11900) - 512)*MIB)
        self.assertEqual(b["bounded_vram_bytes"], (15360 - (16384 - 15400) - 1024)*MIB)
        for d in (a, b):
            self.assertLessEqual(d["required_vram_bytes"], d["bounded_vram_bytes"])
        self.assertEqual(p, plan(deepcopy(inp)))

    def test_native_memfd_charges_both_worker_registrations_but_one_physical_region(self):
        i = request()
        i["transport"]["kind"] = "shared_memfd_serial"
        p = plan(i)
        host_bytes = 2 * (4096*32768 + 331776 + 4096)
        self.assertEqual(p["host"]["transport_pinned_bytes"], host_bytes)
        self.assertEqual(p["transport"]["host_pinned_bytes_per_worker"], host_bytes)
        self.assertTrue(all(s["transport_vram_bytes"] == 0 for s in p["stages"]))
        i["suffix"]["pinned_budget_bytes"] = host_bytes - 1
        self.assertEqual(plan(i)["status"], "no_fit")
        i["transport"]["prefill_slots"] = 1
        with self.assertRaises(InvalidPlan):
            plan(i)

    def test_fit_is_exact_at_cap_and_fails_one_byte_short(self):
        i = request()
        i["cut_layer"] = 18
        p = plan(i)
        self.assertEqual(p["status"], "capacity_fit")
        dev = i["prefix"]
        dev["cap_vram_bytes"] -= p["stages"][0]["remaining_vram_bytes"]
        self.assertEqual(plan(i)["stages"][0]["remaining_vram_bytes"], 0)
        dev["cap_vram_bytes"] -= 1
        pristine = deepcopy(i)
        p = plan(i)
        self.assertEqual(i, pristine)
        self.assertEqual(p["status"], "no_fit")
        self.assertNotIn("stages", p)
        self.assertTrue(p["best_rejected"]["stages"][0]["deficit_vram_bytes"] == 1)

    def test_total_free_bytes_cannot_replace_per_device_cut(self):
        i = request()
        # 13 GiB is too large for either device after local copies and
        # reserves even though the sum of the cards' capacity is greater.
        for backend in ("hip", "cuda"):
            i["layers"][12][backend]["dense_bytes"] = 13*GIB
        self.assertEqual(plan(i)["status"], "no_fit")

    def test_host_reservation_and_each_pinned_budget_fail_closed(self):
        i = request()
        for edit in (
            lambda x: x["host"].update(available_bytes=2*GIB),
            lambda x: x["prefix"].update(pinned_budget_bytes=1),
            lambda x: x["suffix"].update(pinned_budget_bytes=1),
        ):
            extra = deepcopy(i)
            edit(extra)
            p = plan(extra)
            self.assertEqual(p["status"], "no_fit")
            self.assertTrue(p["reasons"])
            self.assertNotIn("stages", p)

    def test_bad_input(self):
        for edit in (
            lambda x: x["transport"].update(kind="gpu_p2p"),
            lambda x: x["prefix"].update(pci_bdf=x["suffix"]["pci_bdf"]),
            lambda x: x["prefix"].update(backend="hip"),
            lambda x: x["prefix"].update(cap_vram_bytes=16*GIB),
            lambda x: x["prefix"].update(free_vram_bytes=True),
            lambda x: x["suffix"].update(fixed_vram_bytes=2**64),
            lambda x: x.update(cut_layer=1),          # PLE owner must retain layer 1
            lambda x: x.update(cut_layer=40),
            lambda x: x["layers"][2].update(index=3),
            lambda x: x["layers"][3]["cuda"].update(kv_bytes=0),
            lambda x: x["layers"][0]["cuda"].update(expert_bytes=1),
            lambda x: x["layers"].pop(),
            lambda x: x.update(model_sha256="unchecked"),
            lambda x: x.update(unrecognized_option=1),
        ):
            i = request()
            edit(i)
            with self.assertRaises(InvalidPlan, msg=str(edit)):
                plan(i)

    def test_roles_can_reverse_with_independent_runtime_ordinals(self):
        i = request()
        i["prefix"], i["suffix"] = i["suffix"], i["prefix"]
        i["prefix"]["runtime_ordinal"] = 1
        p = plan(i)
        self.assertEqual([(d["backend"], d["runtime_ordinal"]) for d in p["stages"]], [("hip", 1), ("cuda", 0)])


if __name__ == "__main__":
    unittest.main()
