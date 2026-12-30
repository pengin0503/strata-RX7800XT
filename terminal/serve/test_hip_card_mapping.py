"""X11 (v0.2.45/46): OS/UI card indices -> HIP runtime ordinals via strata-device PCI bus IDs / unique names.
Offline unit tests only (mocked probe subprocess; no GPU, no sockets)."""
from __future__ import annotations

import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import child_env  # noqa: E402
from serve.server_parts.engines import (  # noqa: E402
    _norm_pci_bus,
    explain_hip_device_map,
    map_hip_devices_by_cards,
    parse_hip_devices,
)


class NormPciBus(unittest.TestCase):
    def test_domain_padding_and_short_spellings(self):
        self.assertEqual(_norm_pci_bus("00000000:04:00.0"), "0000:04:00.0")
        self.assertEqual(_norm_pci_bus("0000:03:00.0"), "0000:03:00.0")
        self.assertEqual(_norm_pci_bus("03:00.0"), "0000:03:00.0")
        self.assertEqual(_norm_pci_bus(" 0000:0A:00 "), "0000:0a:00.0")
        self.assertEqual(_norm_pci_bus(""), "")
        self.assertEqual(_norm_pci_bus("not-a-bus"), "")


class ParseHipDevices(unittest.TestCase):
    def test_bus_id_on_arch_line_and_standalone_line(self):
        parsed = parse_hip_devices(
            "device 0: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32, pci 0000:04:00.0\n"
            "device 1: AMD Radeon RX 7900 XTX\n"
            "  arch gfx1100, 24.0 GiB, wave32\n"
            "  pci: 0000:03:00.0\n"
        )
        self.assertEqual([d["bus"] for d in parsed], ["0000:04:00.0", "0000:03:00.0"])
        self.assertEqual([d["index"] for d in parsed], [0, 1])


class MapHipDevicesByCards(unittest.TestCase):
    DEVICES = [
        {"index": 0, "name": "AMD Radeon RX 9060 XT", "arch": "gfx1200", "vram_gb": 15.9},
        {"index": 1, "name": "AMD Radeon RX 6700S", "arch": "gfx1032", "vram_gb": 8.0},
        {"index": 2, "name": "AMD Radeon(TM) Graphics", "arch": "gfx1035", "vram_gb": 19.7},
    ]
    CARDS = {"0": "RX 6700S", "1": "RX 9060 XT", "2": "Radeon(TM) Graphics"}

    def test_resolves_windows_order_mismatch(self):
        self.assertEqual(map_hip_devices_by_cards([1], self.CARDS, self.DEVICES), [0])
        self.assertEqual(map_hip_devices_by_cards([0], self.CARDS, self.DEVICES), [1])
        self.assertEqual(map_hip_devices_by_cards([0, 1], self.CARDS, self.DEVICES), [1, 0])
        cards_bus = {"0": "RX 6700S|0000:03:00.0", "1": "RX 9060 XT|0000:04:00.0"}
        self.assertEqual(map_hip_devices_by_cards([1], cards_bus, self.DEVICES), [0])

    def test_duplicate_names_are_unambiguous_only_with_pci_ids(self):
        dup_devs = [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX"},
        ]
        dup_cards = {"0": "RX 7900 XTX|0000:03:00.0", "1": "RX 7900 XTX|0000:04:00.0"}
        for sel in ([0], [1], [0, 1]):
            self.assertIsNone(map_hip_devices_by_cards(sel, dup_cards, dup_devs))
        mapped, reason = explain_hip_device_map([0], dup_cards, dup_devs)
        self.assertIsNone(mapped)
        self.assertIn("ambiguous duplicate card name", reason or "")

        dup_devs_pci = [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX", "bus": "0000:04:00.0"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX", "bus": "0000:03:00.0"},
        ]
        self.assertEqual(map_hip_devices_by_cards([1], dup_cards, dup_devs_pci), [0])
        self.assertEqual(map_hip_devices_by_cards([0], dup_cards, dup_devs_pci), [1])
        self.assertEqual(map_hip_devices_by_cards([0, 1], dup_cards, dup_devs_pci), [1, 0])
        dup_devs_mixed_bdf = [
            {"index": 0, "name": "AMD Radeon RX 7900 XTX", "bus": "00000000:04:00.0"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX", "bus": "03:00.0"},
        ]
        self.assertEqual(map_hip_devices_by_cards([0, 1], dup_cards, dup_devs_mixed_bdf), [1, 0])

    def test_mixed_rig_and_unknown_card(self):
        mixed_cards = {"0": "RX 7900 XTX", "1": "RX 7900 XTX", "2": "RX 9060 XT"}
        mixed_devs = [
            {"index": 0, "name": "AMD Radeon RX 9060 XT"},
            {"index": 1, "name": "AMD Radeon RX 7900 XTX"},
            {"index": 2, "name": "AMD Radeon RX 7900 XTX"},
        ]
        self.assertEqual(map_hip_devices_by_cards([2], mixed_cards, mixed_devs), [0])
        self.assertIsNone(map_hip_devices_by_cards([0], mixed_cards, mixed_devs))
        self.assertIsNone(map_hip_devices_by_cards([0, 2], mixed_cards, mixed_devs))
        self.assertIsNone(map_hip_devices_by_cards([1], {"0": "RX 6700S"}, self.DEVICES))

    def test_linux_rx7800xt_igpu_bdf_priority(self):
        cards = {"0": "Radeon(TM) Graphics|card0", "1": "NVIDIA GeForce RTX 3060", "2": "AMD Radeon RX 7800 XT|0000:03:00.0"}
        devices = [
            {"index": 0, "name": "AMD Radeon RX 7800 XT", "bus": "0000:03:00.0"},
            {"index": 1, "name": "AMD Radeon(TM) Graphics", "bus": "0000:07:00.0"},
        ]
        self.assertEqual(map_hip_devices_by_cards([0, 2], cards, devices), [1, 0])


class ChildEnvResolution(unittest.TestCase):
    PROBE_NO_PCI = (
        "device 0: AMD Radeon RX 7900 XTX\n"
        "  arch gfx1100, 24.0 GiB, wave32\n"
        "device 1: AMD Radeon RX 7900 XTX\n"
        "  arch gfx1100, 24.0 GiB, wave32\n"
    )
    PROBE_WITH_PCI = (
        "device 0: AMD Radeon RX 7900 XTX\n"
        "  arch gfx1100, 24.0 GiB, wave32, pci 0000:04:00.0\n"
        "device 1: AMD Radeon RX 7900 XTX\n"
        "  arch gfx1100, 24.0 GiB, wave32, pci 0000:03:00.0\n"
    )
    PROBE_MIXED = (
        "device 0: AMD Radeon RX 9060 XT\n"
        "  arch gfx1200, 15.9 GiB, wave32\n"
        "device 1: AMD Radeon RX 6700S\n"
        "  arch gfx1032, 8.0 GiB, wave32\n"
        "device 2: AMD Radeon(TM) Graphics\n"
        "  arch gfx1035, 19.7 GiB, wave32\n"
    )

    def _base(self, td, gpu_cards):
        exe = Path(td) / "strata"
        probe = Path(td) / "strata-device"
        exe.write_bytes(b"")
        probe.write_bytes(b"")
        return {"backend": "hip", "exe": str(exe), "gpu_cards": gpu_cards, "args": []}

    def test_ambiguous_probe_keeps_selection_with_plain_message(self):
        with tempfile.TemporaryDirectory() as td:
            base = self._base(td, {"0": "RX 7900 XTX|0000:03:00.0", "1": "RX 7900 XTX|0000:04:00.0"})
            buf = io.StringIO()
            with mock.patch("serve.server.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=self.PROBE_NO_PCI, stderr="")), \
                    redirect_stdout(buf):
                env = child_env({**base, "gpu_roles": {"0": "off", "1": "main"}})
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], "1")
            self.assertIn("cannot map OS [1] automatically", buf.getvalue())
            self.assertIn("hip_ordinal", buf.getvalue())
            with mock.patch("serve.server.subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout=self.PROBE_WITH_PCI, stderr="")):
                env_one = child_env({**base, "gpu_roles": {"0": "off", "1": "main"}})
                env_two = child_env({**base, "gpu_roles": {"0": "helper", "1": "main"}})
            self.assertEqual(env_one["HIP_VISIBLE_DEVICES"], "0")
            self.assertEqual(env_two["HIP_VISIBLE_DEVICES"], "1,0")

    def test_child_env_translates_gpu_cards_and_honors_explicit_overrides(self):
        with tempfile.TemporaryDirectory() as td:
            base = self._base(td, {"0": "RX 6700S", "1": "RX 9060 XT", "2": "Radeon(TM) Graphics"})
            seen_probe_envs: list[dict] = []

            def fake_run(cmd, **kw):
                seen_probe_envs.append(dict(kw.get("env") or {}))
                return subprocess.CompletedProcess(cmd, 0, stdout=self.PROBE_MIXED, stderr="")

            with mock.patch("serve.server.subprocess.run", side_effect=fake_run):
                env1 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}})
                self.assertEqual(env1["HIP_VISIBLE_DEVICES"], "0")
                self.assertNotIn("HIP_VISIBLE_DEVICES", seen_probe_envs[-1])
                env2 = child_env({**base, "gpu_roles": {"0": "helper", "1": "main", "2": "off"}})
                self.assertEqual(env2["HIP_VISIBLE_DEVICES"], "1,0")
                env3 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}, "env": {"HIP_VISIBLE_DEVICES": "1"}})
                self.assertEqual(env3["HIP_VISIBLE_DEVICES"], "1")
                env4 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}, "hip_ordinal": 2})
                self.assertEqual(env4["HIP_VISIBLE_DEVICES"], "2")
                env5 = child_env({**base, "gpu_roles": {"0": "off", "1": "main", "2": "off"}, "gpu": 0})
                self.assertEqual(env5["HIP_VISIBLE_DEVICES"], "0")


if __name__ == "__main__":
    unittest.main()
