"""CPU fixtures: no real DRM device or ROCm runtime needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import swift_vram_profile as vram
else:
    import swift_vram_profile as vram


class ProfileTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.drm = Path(root.name) / "drm"
        self.drm.mkdir()
        self.bdf = "0000:03:00.0"
        self.rx, self.igpu = self.card(10, self.bdf, "0x747e"), self.card(0, "0000:0e:00.0", "0x164e")
        self.conn(self.rx, "DP-1", "disconnected", "disabled")
        self.conn(self.igpu, "HDMI-A-1", "connected", "enabled")
        (self.rx / "device/mem_info_vram_total").write_text(str(16368 << 20))
        (self.rx / "device/boot_vga").write_text("0")

    def card(self, index, bdf, chip):
        card = self.drm / f"card{index}"
        card.mkdir()
        dev = self.drm.parent / bdf
        dev.mkdir()
        (card / "device").symlink_to(dev)
        (dev / "vendor").write_text("0x1002")
        (dev / "device").write_text(chip)
        return card

    def conn(self, card, name, state, active):
        con = card / f"{card.name}-{name}"
        con.mkdir(exist_ok=True)
        (con / "status").write_text(state)
        (con / "enabled").write_text(active)
        return con

    def profile(self):
        with patch.object(vram, "hip_zero", return_value=self.bdf):
            return vram.detect(self.drm)["cap_mib"]

    def test_strict_promotion_and_hotplug(self):
        self.assertEqual(self.profile(), 15872)
        for state, enabled in [("connected", "enabled"), ("unknown", "disabled"),
                               ("connected", "disabled"), ("disconnected", "enabled")]:
            with self.subTest(state=state, enabled=enabled):
                self.conn(self.rx, "HDMI-A-1", state, enabled)
                self.assertEqual(self.profile(), 15360)

    def test_sleep_not_active(self):
        self.conn(self.igpu, "HDMI-A-1", "connected", "disabled")
        self.assertEqual(self.profile(), 15360)

    def test_missing_status(self):
        con = self.conn(self.rx, "DP-2", "disconnected", "disabled")
        (con / "status").unlink()
        self.assertEqual(self.profile(), 15360)

    def test_wrong_card_or_hip_unknown(self):
        for bdf in ("0000:0e:00.0", None):
            with patch.object(vram, "hip_zero", return_value=bdf):
                self.assertEqual(vram.detect(self.drm)["cap_mib"], 15360)
        with patch.object(vram, "hip_zero", side_effect=OSError("no HIP")):
            self.assertEqual(vram.detect(self.drm)["cap_mib"], 15360)

    def test_low_vram_and_wrong_pci(self):
        (self.rx / "device/mem_info_vram_total").write_text(str(12288 << 20))
        self.assertEqual(self.profile(), 15360)
        (self.rx / "device/mem_info_vram_total").write_text(str(16384 << 20))
        (self.rx / "device/device").write_text("0x0000")
        self.assertEqual(self.profile(), 15360)

    def test_missing_rx_and_duplicate_targets(self):
        self.card(9, "0000:07:00.0", "0x747e")
        self.assertEqual(self.profile(), 15360)
        self.assertEqual(vram.detect(self.drm / "absent")["cap_mib"], 15360)


    def test_granite_ridge_igpu_and_virtual_writeback_connector(self):
        # Ryzen 7 9700X Granite Ridge iGPU (0x13c0) + Linux 6.8 virtual Writeback-1 (status=unknown)
        (self.igpu / "device/device").write_text("0x13c0")
        self.conn(self.rx, "Writeback-1", "unknown", "disabled")
        self.conn(self.igpu, "Writeback-2", "unknown", "disabled")
        self.assertEqual(self.profile(), 15872)

    def test_cap_constants_and_empty_hip_zero_returns_none(self):
        self.assertEqual(vram.DISPLAY_CAP_MIB, 15360)
        self.assertEqual(vram.HEADLESS_CAP_MIB, 15872)
        with patch.object(vram.subprocess, "run") as run_mock:
            run_mock.return_value.returncode = 0
            run_mock.return_value.stdout = "   \n"
            self.assertIsNone(vram.hip_zero())


if __name__ == "__main__":
    unittest.main()
