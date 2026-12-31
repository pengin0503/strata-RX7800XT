#!/usr/bin/env python3
"""Hardware-free unit tests for tools/rx7800xt_telemetry_common.py."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Tuple
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_telemetry_common as tc  # noqa: E402


class TestRx7800xtTelemetryCommon(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="rx7800xt_tel_test_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _create_fake_drm(self) -> Tuple[Path, Path]:
        drm = self.tmp / "drm"
        # card0: 512 MiB Ryzen iGPU (must be skipped!)
        igpu = drm / "card0" / "device"
        igpu.mkdir(parents=True)
        (igpu / "vendor").write_text("0x1002\n", encoding="utf-8")
        (igpu / "mem_info_vram_total").write_text(str(512 * 1024 * 1024), encoding="utf-8")
        (igpu / "mem_info_vram_used").write_text(str(128 * 1024 * 1024), encoding="utf-8")

        # card1: 16 GiB RX 7800 XT dGPU (must be selected!)
        dgpu = drm / "card1" / "device"
        hwmon = dgpu / "hwmon" / "hwmon2"
        hwmon.mkdir(parents=True)
        (dgpu / "vendor").write_text("0x1002\n", encoding="utf-8")
        (dgpu / "mem_info_vram_total").write_text(str(16 * 1024 * 1024 * 1024), encoding="utf-8")
        (dgpu / "mem_info_vram_used").write_text(str(13500 * 1024 * 1024), encoding="utf-8")
        (dgpu / "mem_info_gtt_used").write_text(str(256 * 1024 * 1024), encoding="utf-8")
        (dgpu / "gpu_busy_percent").write_text("97\n", encoding="utf-8")
        (dgpu / "pp_dpm_sclk").write_text("0: 500Mhz \n1: 2430Mhz *\n2: 2600Mhz \n", encoding="utf-8")
        (dgpu / "pp_dpm_mclk").write_text("0: 96Mhz \n1: 1218Mhz *\n", encoding="utf-8")
        (dgpu / "pp_power_profile_mode").write_text(
            "NUM        MODE_NAME     SCLK_UP_HYST\n"
            "  0   BOOTUP_DEFAULT:          -\n"
            "  5          COMPUTE*:         0\n",
            encoding="utf-8",
        )
        (hwmon / "temp1_label").write_text("edge\n", encoding="utf-8")
        (hwmon / "temp1_input").write_text("64500\n", encoding="utf-8")
        (hwmon / "temp2_label").write_text("junction\n", encoding="utf-8")
        (hwmon / "temp2_input").write_text("81200\n", encoding="utf-8")
        (hwmon / "temp3_label").write_text("mem\n", encoding="utf-8")
        (hwmon / "temp3_input").write_text("74000\n", encoding="utf-8")
        (hwmon / "power1_average").write_text("211500000\n", encoding="utf-8")
        (hwmon / "fan1_input").write_text("1850\n", encoding="utf-8")
        return drm, dgpu

    # ------------------------------------------------------------------
    # 1. dGPU discovery & sysfs/hwmon/DPM parsing
    # ------------------------------------------------------------------
    def test_missing_swap_fields_never_report_observed_zero(self):
        mem=self.tmp/"mem";vm=self.tmp/"vm";sw=self.tmp/"swaps"
        mem.write_text("MemTotal: 100 kB\nSwapTotal: 0 kB\n")
        vm.write_text("pswpin 1\npswpout 2\n")
        self.assertFalse(tc.read_swap_and_fault_snapshot(mem,vm,sw).zero_ssd_ok)
        mem.write_text("SwapTotal: 0 kB\nSwapFree: 0 kB\n")
        snap=tc.read_swap_and_fault_snapshot(mem,vm,sw)
        self.assertTrue(snap.observed)
        vm.write_text("pswpin 1\npswpin 0\npswpout 2\n")
        self.assertFalse(tc.read_swap_and_fault_snapshot(mem,vm,sw).observed)

    def test_hardware_sensor_inputs_read_once_and_skip_unused_clock_fallback(self):
        from unittest.mock import patch
        drm,dev=self._create_fake_drm();hw=dev/"hwmon/hwmon2"
        (hw/"temp1_label").unlink(); (hw/"temp2_label").unlink(); (hw/"temp3_label").unlink()
        (hw/"freq1_input").write_text("900000000")
        old=tc._read_int
        calls=[]
        def read(p):calls.append(Path(p).name);return old(p)
        with patch.object(tc,"_read_int",side_effect=read):
            sample=tc.read_gpu_telemetry_sample(dev,use_rocm_smi_fallback=False)
        self.assertEqual(sample.edge_temp_c,64.5)
        self.assertEqual(calls.count("temp1_input"),1)
        self.assertNotIn("freq1_input",calls)
        self.assertNotIn("freq2_input",calls)

    def test_large_log_json_last_record_and_packed_ids_exact(self):
        import tracemalloc
        text="".join(f'data: {{"timings":{{"completion_tokens":{i}}}}}\n' for i in range(30000))
        text+='data: {"timings":invalid}\n'
        tracemalloc.start();timings=tc._extract_nemochonk_timings_json(text);peak=tracemalloc.get_traced_memory()[1];tracemalloc.stop()
        self.assertEqual(timings,{"completion_tokens":29999})
        self.assertLess(peak,500000)
        self.assertEqual(tc._parse_int_list("0, 1\t2,abc,3"),[0,1,2,3])
        self.assertEqual(tc._parse_int_list("0 "*65535+"123456789 42"),[0]*65535+[123456789,42])

    def test_find_dgpu_skips_512mib_igpu_and_selects_rx7800xt(self) -> None:
        drm, dgpu = self._create_fake_drm()
        found = tc.find_dgpu_drm_device(drm)
        self.assertEqual(found, dgpu)

        sample = tc.read_gpu_telemetry_sample(drm_root=drm, use_rocm_smi_fallback=False)
        self.assertEqual(sample.source, "sysfs")
        self.assertEqual(sample.card, "card1")
        self.assertEqual(sample.gpu_busy_percent, 97.0)
        self.assertEqual(sample.vram_total_mib, 16384.0)
        self.assertEqual(sample.vram_used_mib, 13500.0)
        self.assertEqual(sample.vram_free_mib, 2884.0)
        self.assertEqual(sample.gtt_used_mib, 256.0)
        self.assertEqual(sample.edge_temp_c, 64.5)
        self.assertEqual(sample.junction_temp_c, 81.2)
        self.assertEqual(sample.mem_temp_c, 74.0)
        self.assertEqual(sample.power_w, 211.5)
        self.assertEqual(sample.fan_rpm, 1850)
        self.assertEqual(sample.sclk_mhz, 2430)
        self.assertEqual(sample.mclk_mhz, 1218)
        self.assertEqual(sample.power_profile, "COMPUTE")

    def test_rocm_smi_json_fallback_parsing(self) -> None:
        payload = json.dumps({
            "card0": {
                "VRAM Total Memory (B)": str(512 * 1024 * 1024),
                "VRAM Total Used Memory (B)": str(64 * 1024 * 1024),
            },
            "card1": {
                "VRAM Total Memory (B)": str(16 * 1024 * 1024 * 1024),
                "VRAM Total Used Memory (B)": str(14000 * 1024 * 1024),
                "GTT Total Used Memory (B)": str(128 * 1024 * 1024),
                "GPU use (%)": "96",
                "sclk clock speed:": "(2410Mhz)",
                "mclk clock speed:": "(1218Mhz)",
                "Temperature (Sensor edge) (C)": "62.0",
                "Temperature (Sensor junction) (C)": "79.5",
                "Temperature (Sensor memory) (C)": "72.0",
                "Average Graphics Package Power (W)": "208.4",
                "Fan speed (RPM)": "1720",
            },
        })
        sample = tc.read_gpu_rocm_smi(raw_json_text=payload)
        self.assertIsNotNone(sample)
        assert sample is not None
        self.assertEqual(sample.source, "rocm-smi")
        self.assertEqual(sample.card, "card1")
        self.assertEqual(sample.vram_used_mib, 14000.0)
        self.assertEqual(sample.vram_free_mib, 2384.0)
        self.assertEqual(sample.gtt_used_mib, 128.0)
        self.assertEqual(sample.gpu_busy_percent, 96.0)
        self.assertEqual(sample.sclk_mhz, 2410)
        self.assertEqual(sample.mclk_mhz, 1218)
        self.assertEqual(sample.edge_temp_c, 62.0)
        self.assertEqual(sample.junction_temp_c, 79.5)
        self.assertEqual(sample.mem_temp_c, 72.0)
        self.assertEqual(sample.power_w, 208.4)
        self.assertEqual(sample.fan_rpm, 1720)

    # ------------------------------------------------------------------
    # 2. /proc/meminfo, /proc/vmstat, /proc/swaps, and /proc/<pid>/status
    # ------------------------------------------------------------------
    def test_proc_swap_and_fault_snapshot_and_process_rss(self) -> None:
        meminfo = self.tmp / "meminfo"
        vmstat = self.tmp / "vmstat"
        swaps = self.tmp / "swaps"
        meminfo.write_text(
            "MemTotal:       32768000 kB\n"
            "MemAvailable:   24576000 kB\n"
            "SwapTotal:       2097152 kB\n"
            "SwapFree:        2097152 kB\n",
            encoding="utf-8",
        )
        vmstat.write_text(
            "pgpgin 1234\n"
            "pswpin 10\n"
            "pswpout 20\n"
            "pgmajfault 55\n",
            encoding="utf-8",
        )
        swaps.write_text("Filename\tType\tSize\tUsed\tPriority\n", encoding="utf-8")

        snap = tc.read_swap_and_fault_snapshot(meminfo, vmstat, swaps)
        self.assertEqual(snap.mem_total_mib, 32000.0)
        self.assertEqual(snap.mem_avail_mib, 24000.0)
        self.assertEqual(snap.mem_used_mib, 8000.0)
        self.assertEqual(snap.swap_used_kb, 0)
        self.assertTrue(snap.zero_ssd_ok)
        self.assertEqual(snap.pswpin, 10)
        self.assertEqual(snap.pswpout, 20)
        self.assertEqual(snap.pgmajfault, 55)
        self.assertEqual(snap.swaps_active_count, 0)

        proc_root = self.tmp / "proc"
        pid_dir = proc_root / "4242"
        pid_dir.mkdir(parents=True)
        (pid_dir / "status").write_text(
            "Name:\tstrata\n"
            "VmHWM:\t 4194304 kB\n"
            "VmRSS:\t 3145728 kB\n",
            encoding="utf-8",
        )
        rss, hwm = tc.read_process_rss_mib(4242, proc_root=proc_root)
        self.assertEqual(rss, 3072.0)
        self.assertEqual(hwm, 4096.0)
        self.assertEqual(tc.read_process_rss_mib(999999, proc_root=proc_root), (0.0, 0.0))

    # ------------------------------------------------------------------
    # 3. BackgroundTelemetrySampler live aggregation & thermal/GTT/swap deltas
    # ------------------------------------------------------------------
    def test_background_telemetry_sampler_aggregates_live_samples(self) -> None:
        gpu_seq = [
            tc.GpuTelemetrySample(
                source="sysfs", card="card1", gpu_busy_percent=10.0,
                vram_total_mib=16384.0, vram_used_mib=1000.0, vram_free_mib=15384.0,
                gtt_used_mib=100.0, edge_temp_c=45.0, junction_temp_c=52.0, mem_temp_c=50.0,
                power_w=35.0, fan_rpm=900, sclk_mhz=800, mclk_mhz=1218, power_profile="COMPUTE",
            ),
            tc.GpuTelemetrySample(
                source="sysfs", card="card1", gpu_busy_percent=96.0,
                vram_total_mib=16384.0, vram_used_mib=14200.0, vram_free_mib=2184.0,
                gtt_used_mib=612.0, edge_temp_c=71.0, junction_temp_c=96.5, mem_temp_c=82.0,
                power_w=212.0, fan_rpm=2200, sclk_mhz=2420, mclk_mhz=1218, power_profile="COMPUTE",
            ),
            tc.GpuTelemetrySample(
                source="sysfs", card="card1", gpu_busy_percent=98.0,
                vram_total_mib=16384.0, vram_used_mib=14500.0, vram_free_mib=1884.0,
                gtt_used_mib=740.0, edge_temp_c=73.0, junction_temp_c=94.0, mem_temp_c=84.0,
                power_w=210.0, fan_rpm=2300, sclk_mhz=2400, mclk_mhz=1218, power_profile="COMPUTE",
            ),
        ]
        swap_seq = [
            tc.SwapAndFaultSnapshot(mem_total_mib=32000.0, mem_avail_mib=24000.0, swap_used_kb=0, pswpin=10, pswpout=20, pgmajfault=100),
            tc.SwapAndFaultSnapshot(mem_total_mib=32000.0, mem_avail_mib=19500.0, swap_used_kb=4096, pswpin=10, pswpout=25, pgmajfault=107),
            tc.SwapAndFaultSnapshot(mem_total_mib=32000.0, mem_avail_mib=20000.0, swap_used_kb=4096, pswpin=12, pswpout=28, pgmajfault=112),
        ]
        idx = {"g": 0, "s": 0}

        def _next_gpu() -> tc.GpuTelemetrySample:
            i = min(idx["g"], len(gpu_seq) - 1)
            idx["g"] += 1
            return gpu_seq[i]

        def _next_swap() -> tc.SwapAndFaultSnapshot:
            i = min(idx["s"], len(swap_seq) - 1)
            idx["s"] += 1
            return swap_seq[i]

        sampler = tc.BackgroundTelemetrySampler(
            interval_s=0.02,
            gpu_probe=_next_gpu,
            swap_probe=_next_swap,
            rss_probe=lambda pid: (2500.0, 3100.0),
        )
        sampler.start(pid=1234)
        time.sleep(0.06)
        summary = sampler.stop()

        self.assertGreaterEqual(summary.sample_count, 3)
        self.assertGreater(summary.duration_s, 0.0)
        self.assertEqual(summary.gpu_busy_max_pct, 98.0)
        self.assertGreater(summary.gpu_busy_p95_pct, 90.0)
        self.assertEqual(summary.vram_peak_mib, 14500.0)
        self.assertEqual(summary.vram_delta_mib, 13500.0)
        self.assertEqual(summary.vram_min_free_mib, 1884.0)
        self.assertEqual(summary.gtt_peak_mib, 740.0)
        self.assertEqual(summary.gtt_delta_mib, 640.0)
        self.assertEqual(summary.edge_temp_max_c, 73.0)
        self.assertEqual(summary.junction_temp_max_c, 96.5)
        self.assertEqual(summary.mem_temp_max_c, 84.0)
        self.assertEqual(summary.power_max_w, 212.0)
        self.assertEqual(summary.sclk_min_mhz, 800)
        self.assertEqual(summary.mclk_mean_mhz, 1218.0)
        self.assertEqual(summary.fan_max_rpm, 2300)
        self.assertEqual(summary.ram_avail_min_mib, 19500.0)
        self.assertEqual(summary.swap_peak_kb, 4096)
        self.assertEqual(summary.swap_delta_in, 2)
        self.assertEqual(summary.swap_delta_out, 8)
        self.assertEqual(summary.pgmajfault_delta, 12)
        self.assertEqual(summary.process_max_rss_mib, 3100.0)
        self.assertTrue(summary.thermal_throttle_suspected)
        self.assertEqual(summary.power_profile, "COMPUTE")

    # ------------------------------------------------------------------
    # 4. parse_strata_inference_metrics across ALL 5 real Strata engines
    # ------------------------------------------------------------------
    def test_parse_format1_main_strata(self) -> None:
        stdout = (
            "strata generate: 12800 MiB of weights loaded from model.gguf in 1.45 s\n"
            "strata generate: token graph captured\n"
            "prefill 512 tokens in 105.2 ms  ->  4866.92 tok/s  (time to first token 112.4 ms)\n"
            "decode 128 tokens in 569.5 ms  ->  224.76 tok/s\n"
            "  per token 4.449 ms/token\n"
            "speculation 32 rounds of 4, drafts accepted 95 of 128 (0.742), 3.97 tokens per round\n"
            "  token graph wait for rings 0.012 pool 0.005 ms/token (2 flushes over 128 positions)\n"
            "R4 expert-cache hits 4096 of 4200 = 0.9752\n"
            "KV streaming: 99.4% of 512 block reads hit VRAM\n"
            "output  : 247327 52122 177474\n"
        )
        m = tc.parse_strata_inference_metrics(stdout, "")
        self.assertAlmostEqual(m["cold_load_warmup_s"], 1.45, places=2)
        self.assertAlmostEqual(m["prefill_tok_s"], 4866.92, places=2)
        self.assertAlmostEqual(m["ttft_ms"], 112.4, places=1)
        self.assertAlmostEqual(m["decode_tok_s"], 224.76, places=2)
        self.assertAlmostEqual(m["warm_steady_tok_s"], 224.76, places=2)
        self.assertAlmostEqual(m["tpot_ms"], 4.449, places=3)
        self.assertAlmostEqual(m["warm_steady_ms"], 4.449, places=3)
        self.assertAlmostEqual(m["mtp_accept_rate"], 0.742, places=3)
        self.assertAlmostEqual(m["spec_accept_len"], 3.97, places=2)
        self.assertEqual(m["hip_graph_hits"], 128)
        self.assertEqual(m["hip_graph_captures"], 1)
        self.assertEqual(m["hip_graph_flushes"], 2)
        self.assertAlmostEqual(m["expert_cache_hit_rate"], 0.9752, places=4)
        self.assertAlmostEqual(m["kv_vram_hit_pct"], 99.4, places=1)
        self.assertEqual(m["tokens_generated"], 128)
        self.assertEqual(m["tokens"], [247327, 52122, 177474])

    def test_parse_format2_strata_q4_lite(self) -> None:
        stdout = (
            "prompt 0 (512 tokens): prefill 0.14 s; plain decode 128 tokens 1.08 s (118.52 tok/s)\n"
            "  spec K=4: 128 tokens, 36 rounds (3.56 tok/round), decode 0.57 s "
            "(224.56 tok/s; verify 8.10 ms/round, mtp 2.40 ms/round, launch 0.60 ms/round)\n"
            "  acceptance per step: step1 0.850 (85/100) step2 0.750 (75/100)\n"
            "SUMMARY: 1 / 1 prompts identical; plain 118.52 tok/s, spec K=4 224.56 tok/s (x1.89); 3.56 tokens/round\n"
            "ids: 101 202 303\n"
        )
        m = tc.parse_strata_inference_metrics(stdout, "")
        self.assertAlmostEqual(m["decode_tok_s"], 224.56, places=2)
        self.assertAlmostEqual(m["warm_steady_tok_s"], 224.56, places=2)
        self.assertAlmostEqual(m["prefill_tok_s"], 512 / 0.14, places=1)
        self.assertAlmostEqual(m["ttft_ms"], 140.0, places=1)
        self.assertAlmostEqual(m["spec_accept_len"], 3.56, places=2)
        self.assertAlmostEqual(m["mtp_accept_rate"], 0.80, places=4)
        self.assertEqual(m["tokens_generated"], 128)
        self.assertEqual(m["tokens"], [101, 202, 303])

    def test_parse_format3_strata_q36(self) -> None:
        # Bench mode
        m_bench = tc.parse_strata_inference_metrics(
            "bench 0: pp512 4100.0 tok/s, tg128 140.5 tok/s\n", ""
        )
        self.assertAlmostEqual(m_bench["prefill_tok_s"], 4100.0, places=1)
        self.assertAlmostEqual(m_bench["decode_tok_s"], 140.5, places=1)
        self.assertEqual(m_bench["tokens_generated"], 128)

        # MTP generate mode
        m_mtp = tc.parse_strata_inference_metrics(
            "strata-q36: prompt 512 tokens in 125.0 ms, 128 generated in 910.0 ms (140.7 tok/s), "
            "MTP 4 drafts: 96 of 128 accepted (75.0%)\n"
            "gen: 7 8 9\n",
            "",
        )
        self.assertAlmostEqual(m_mtp["ttft_ms"], 125.0, places=1)
        self.assertAlmostEqual(m_mtp["decode_tok_s"], 140.7, places=1)
        self.assertAlmostEqual(m_mtp["mtp_accept_rate"], 0.75, places=4)
        self.assertEqual(m_mtp["tokens_generated"], 128)
        self.assertEqual(m_mtp["tokens"], [7, 8, 9])

    def test_parse_format4_strata_nemochonk_json_timings(self) -> None:
        payload = json.dumps({
            "id": "cmpl-1",
            "timings": {
                "ttft_first_token_ms": 120.0,
                "total_ms": 1120.0,
                "prompt_tokens": 240,
                "completion_tokens": 101,
                "mtp_ema_accept_rate": 0.685,
            },
        })
        stderr = "[strata-nemochonk] rdna3_wmma_warmup: warmed_up=true tiles=64 elapsed_ms=18.500\n"
        m = tc.parse_strata_inference_metrics(payload, stderr)
        self.assertAlmostEqual(m["cold_load_warmup_s"], 0.0185, places=4)
        self.assertAlmostEqual(m["ttft_ms"], 120.0, places=2)
        self.assertAlmostEqual(m["prefill_tok_s"], 2000.0, places=1)
        # (1120 - 120) / (101 - 1) = 10.0 ms/tok -> 100.0 tok/s
        self.assertAlmostEqual(m["tpot_ms"], 10.0, places=2)
        self.assertAlmostEqual(m["decode_tok_s"], 100.0, places=1)
        self.assertAlmostEqual(m["mtp_accept_rate"], 0.685, places=3)
        self.assertEqual(m["tokens_generated"], 101)

    def test_parse_format5_strata_inkling(self) -> None:
        stdout = (
            "[bench] backend=hip prompt=512 gen=128 | prefill=3200.5 ppts (0.16s) "
            "| decode=145.2 tps agg (145.2 tps/slot, 0.88s)\n"
            "[logits-hash] step 0 0123456789abcdef\n"
        )
        m = tc.parse_strata_inference_metrics(stdout, "")
        self.assertAlmostEqual(m["prefill_tok_s"], 3200.5, places=1)
        self.assertAlmostEqual(m["ttft_ms"], 160.0, places=1)
        self.assertAlmostEqual(m["decode_tok_s"], 145.2, places=1)
        self.assertEqual(m["tokens_generated"], 128)
        self.assertEqual(m["token_hash"], "0123456789abcdef")

    def test_parse_strata_inference_metrics_generic_and_derived_tpot(self) -> None:
        stdout = (
            "model_load: 1.82 s\n"
            "prefill: 4866.41 tok/s | TTFT 1.683 s\n"
            "decode: 224.76 tok/s (14.42 ms/r, tpr=3.56, acc=74.2%)\n"
            "hip_graph_hits=192 hip_graph_captures=2\n"
            "generated 256 tokens\n"
            "token_hash=51db8196917e tokens=[247327, 52122, 177474]\n"
            "kld=0.00042 free_vram=1566.5 MiB peak_vram=13793.5 MiB\n"
            "32K Needle 3/3 PASS\n"
        )
        m = tc.parse_strata_inference_metrics(stdout, "")
        self.assertAlmostEqual(m["cold_load_warmup_s"], 1.82, places=2)
        self.assertAlmostEqual(m["prefill_tok_s"], 4866.41, places=2)
        self.assertAlmostEqual(m["ttft_ms"], 1683.0, places=1)
        self.assertAlmostEqual(m["decode_tok_s"], 224.76, places=2)
        self.assertAlmostEqual(m["warm_steady_tok_s"], 224.76, places=2)
        self.assertAlmostEqual(m["tpot_ms"], 1000.0 / 224.76, places=3)
        self.assertAlmostEqual(m["warm_steady_ms"], 14.42, places=2)
        self.assertAlmostEqual(m["spec_accept_len"], 3.56, places=2)
        self.assertAlmostEqual(m["mtp_accept_rate"], 0.742, places=4)
        self.assertEqual(m["hip_graph_hits"], 192)
        self.assertEqual(m["hip_graph_captures"], 2)
        self.assertEqual(m["tokens_generated"], 256)
        self.assertEqual(m["token_hash"], "51db8196917e")
        self.assertEqual(m["tokens"], [247327, 52122, 177474])
        self.assertAlmostEqual(m["kld"], 0.00042, places=5)
        self.assertEqual(m["needle_passed"], 3)
        self.assertEqual(m["needle_total"], 3)
        self.assertAlmostEqual(m["free_vram_mib"], 1566.5, places=1)
        self.assertAlmostEqual(m["peak_vram_mib"], 13793.5, places=1)
        self.assertFalse(m["has_nan_or_inf"])
        self.assertFalse(m["vram_spill"])

    def test_parse_strata_inference_metrics_flags_nan_and_spill(self) -> None:
        m = tc.parse_strata_inference_metrics(
            "decode: 118.50 tok/s TPOT: 8.44 ms",
            "ERROR: NaN logit detected; GTT eviction / VRAM spill triggered",
        )
        self.assertAlmostEqual(m["tpot_ms"], 8.44, places=2)
        self.assertTrue(m["has_nan_or_inf"])
        self.assertTrue(m["vram_spill"])


    # ------------------------------------------------------------------
    # 5. Adversarial tests: multi-match (warmup vs steady), sci-notation,
    #    backtracking safety, sub-200ms & fault-tolerant sampler
    # ------------------------------------------------------------------
    def test_parse_prefers_last_match_over_warmup_across_all_5_engines(self) -> None:
        # 1. Main strata: warmup followed by steady-state
        strata_out = (
            "prefill 512 tokens in 250.0 ms  ->  2048.00 tok/s  (time to first token 260.0 ms)\n"
            "decode 32 tokens in 320.0 ms  ->  100.00 tok/s\n"
            "  per token 10.000 ms/token\n"
            "prefill 512 tokens in 105.2 ms  ->  4866.92 tok/s  (time to first token 112.4 ms)\n"
            "decode 128 tokens in 569.5 ms  ->  224.76 tok/s\n"
            "  per token 4.449 ms/token\n"
        )
        m1 = tc.parse_strata_inference_metrics(strata_out, "")
        self.assertAlmostEqual(m1["decode_tok_s"], 224.76, places=2)
        self.assertAlmostEqual(m1["prefill_tok_s"], 4866.92, places=2)
        self.assertAlmostEqual(m1["ttft_ms"], 112.4, places=1)
        self.assertAlmostEqual(m1["tpot_ms"], 4.449, places=3)

        # 2. strata-q4-lite: multi-prompt + SUMMARY authoritative
        q4_out = (
            "prompt 0 (512 tokens): prefill 0.20 s; plain decode 64 tokens 0.80 s (80.00 tok/s)\n"
            "  spec K=4: 64 tokens, 20 rounds (3.20 tok/round), decode 0.40 s (160.00 tok/s)\n"
            "  acceptance per step: step1 0.500 (50/100)\n"
            "prompt 1 (512 tokens): prefill 0.14 s; plain decode 128 tokens 1.08 s (118.52 tok/s)\n"
            "  spec K=4: 128 tokens, 36 rounds (3.56 tok/round), decode 0.57 s (224.56 tok/s)\n"
            "  acceptance per step: step1 0.850 (85/100) step2 0.750 (75/100)\n"
            "SUMMARY: 2 / 2 prompts identical; plain 105.00 tok/s, spec K=4 210.25 tok/s (x2.00); 3.45 tokens/round\n"
        )
        m2 = tc.parse_strata_inference_metrics(q4_out, "")
        self.assertAlmostEqual(m2["decode_tok_s"], 210.25, places=2)
        self.assertAlmostEqual(m2["spec_accept_len"], 3.45, places=2)
        self.assertAlmostEqual(m2["mtp_accept_rate"], 0.80, places=4)

        # 3. strata-q36: bench 0 (warmup) + bench 1 (steady)
        q36_out = (
            "bench 0: pp512 3100.0 tok/s, tg128 95.0 tok/s\n"
            "bench 1: pp512 4100.0 tok/s, tg128 140.5 tok/s\n"
        )
        m3 = tc.parse_strata_inference_metrics(q36_out, "")
        self.assertAlmostEqual(m3["prefill_tok_s"], 4100.0, places=1)
        self.assertAlmostEqual(m3["decode_tok_s"], 140.5, places=1)

        # 4. strata-nemochonk: two JSON timing lines -> last wins
        nemo_out = (
            json.dumps({"timings": {"ttft_first_token_ms": 200.0, "total_ms": 2200.0, "prompt_tokens": 100, "completion_tokens": 101}}) + "\n"
            + json.dumps({"timings": {"ttft_first_token_ms": 100.0, "total_ms": 1100.0, "prompt_tokens": 200, "completion_tokens": 101}}) + "\n"
        )
        m4 = tc.parse_strata_inference_metrics(nemo_out, "")
        self.assertAlmostEqual(m4["ttft_ms"], 100.0, places=1)
        self.assertAlmostEqual(m4["decode_tok_s"], 100.0, places=1)

        # 5. strata-inkling: two [bench] lines -> last wins
        ink_out = (
            "[bench] backend=hip prompt=512 gen=128 | prefill=2000.0 ppts (0.25s) | decode=90.0 tps agg (90.0 tps/slot, 1.42s)\n"
            "[bench] backend=hip prompt=512 gen=128 | prefill=3200.5 ppts (0.16s) | decode=145.2 tps agg (145.2 tps/slot, 0.88s)\n"
        )
        m5 = tc.parse_strata_inference_metrics(ink_out, "")
        self.assertAlmostEqual(m5["decode_tok_s"], 145.2, places=1)
        self.assertAlmostEqual(m5["prefill_tok_s"], 3200.5, places=1)

        # Generic fallback: warmup + steady
        m6 = tc.parse_strata_inference_metrics("decode: 88.0 tok/s\ndecode: 219.4 tok/s\n", "")
        self.assertAlmostEqual(m6["decode_tok_s"], 219.4, places=1)

    def test_parse_handles_scientific_notation_stray_dots_and_no_crossline_tokens(self) -> None:
        self.assertAlmostEqual(tc._extract_float("1.25e-4") or 0.0, 0.000125, places=7)
        self.assertIsNone(tc._extract_float(True))

        # Stray dots must not raise ValueError; sci notation parsed cleanly; tokens must not swallow next line
        noisy = (
            "decode 128 tokens in ... ms  ->  ... tok/s\n"
            "decode 128 tokens in 5.0e+02 ms  ->  2.56e+02 tok/s\n"
            "kld=1.25e-04\n"
            "output  : 10 20 30\n"
            "99999 88888\n"
        )
        m = tc.parse_strata_inference_metrics(noisy, "")
        self.assertAlmostEqual(m["decode_tok_s"], 256.0, places=2)
        self.assertAlmostEqual(m["kld"], 0.000125, places=7)
        self.assertEqual(m["tokens"], [10, 20, 30])

        # ReDoS sanity check on long line with repeated "logit" tokens
        t0 = time.monotonic()
        evil = ("logit " * 5000) + "ok\n"
        m_evil = tc.parse_strata_inference_metrics(evil, "")
        self.assertFalse(m_evil["has_nan_or_inf"])
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_slow_old_probe_cannot_publish_into_restarted_sampler(self):
        import threading
        entered=threading.Event();release=threading.Event();calls=0
        def gpu():
            nonlocal calls
            calls+=1
            if calls==2:
                entered.set();release.wait(4)
                return tc.GpuTelemetrySample(source="sysfs",gpu_busy_percent=99)
            return tc.GpuTelemetrySample(source="sysfs",gpu_busy_percent=7)
        sampler=tc.BackgroundTelemetrySampler(interval_s=.01,gpu_probe=gpu,swap_probe=tc.SwapAndFaultSnapshot)
        try:
            sampler.start();self.assertTrue(entered.wait(1))
            result=sampler.stop()
            self.assertFalse(result.swap_observed)
            self.assertEqual(result.gpu_busy_max_pct,7)
            sampler.start();release.set();time.sleep(.05)
            latest=sampler.stop()
            self.assertEqual(latest.gpu_busy_max_pct,7)
            self.assertTrue(latest.swap_observed)
        finally:
            release.set();sampler.stop()

    def test_background_sampler_sub200ms_probe_exceptions_and_idempotent_stop(self) -> None:
        # 1. stop() before start() must return duration_s == 0.0 (not system uptime)
        unstarted = tc.BackgroundTelemetrySampler(interval_s=0.5, gpu_probe=lambda: tc.GpuTelemetrySample())
        s0 = unstarted.stop()
        self.assertEqual(s0.sample_count, 0)
        self.assertEqual(s0.duration_s, 0.0)

        # 2. Sub-200ms process with slow interval (0.5s) still records >= 2 samples immediately
        fast = tc.BackgroundTelemetrySampler(
            interval_s=0.5,
            gpu_probe=lambda: tc.GpuTelemetrySample(source="sysfs", gpu_busy_percent=91.0, vram_used_mib=12000.0),
            swap_probe=lambda: tc.SwapAndFaultSnapshot(mem_total_mib=32000.0, mem_avail_mib=24000.0),
            rss_probe=lambda pid: (1024.0, 2048.0),
        )
        fast.start(pid=999999)
        s1 = fast.stop()
        self.assertGreaterEqual(s1.sample_count, 2)
        self.assertEqual(s1.gpu_busy_max_pct, 91.0)
        self.assertEqual(s1.process_max_rss_mib, 2048.0)
        # Idempotent second stop() does not add samples
        s2 = fast.stop()
        self.assertEqual(s2.sample_count, s1.sample_count)

        # 3. Transient exceptions in probes must not crash thread or stop()
        calls = {"n": 0}

        def _flaky_gpu() -> tc.GpuTelemetrySample:
            calls["n"] += 1
            if calls["n"] % 2 == 1:
                raise OSError("hwmon vanished")
            return tc.GpuTelemetrySample(source="sysfs", gpu_busy_percent=88.0)

        def _flaky_rss(pid: int) -> Tuple[float, float]:
            raise PermissionError("/proc/<pid>/status vanished")

        flaky = tc.BackgroundTelemetrySampler(
            interval_s=0.02,
            gpu_probe=_flaky_gpu,
            swap_probe=lambda: tc.SwapAndFaultSnapshot(),
            rss_probe=_flaky_rss,
        )
        flaky.start(pid=42)
        time.sleep(0.05)
        sf = flaky.stop()
        self.assertGreaterEqual(sf.sample_count, 2)
        self.assertEqual(sf.gpu_busy_max_pct, 88.0)

if __name__ == "__main__":
    unittest.main()
