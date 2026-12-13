#!/usr/bin/env python3
"""Unit tests for M1-M16 rocpd Compact Summarizer and M9 6-Axis JA LoRA Harness."""

from __future__ import annotations

import csv
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import m9_ja_lora_6axis_eval as m9  # noqa: E402
import rocpd_compact_summarizer as rocpd  # noqa: E402


def _create_synthetic_rocpd_db(
    db_path: Path,
    *,
    gl2c_hit: float = 8000.0,
    gl2c_miss: float = 2000.0,
    fetch_size_kib: float = 500000.0,
    write_size_kib: float = 124000.0,
    long_names: bool = False,
) -> None:
    """Create a synthetic rocprofv3 rocpd SQLite DB."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE rocpd_string (
                id INTEGER PRIMARY KEY,
                string TEXT NOT NULL
            );
            CREATE TABLE rocpd_kernel_dispatch (
                id INTEGER PRIMARY KEY,
                kernel_id INTEGER NOT NULL,
                start INTEGER NOT NULL,
                end INTEGER NOT NULL
            );
            CREATE TABLE rocpd_pmc_event (
                id INTEGER PRIMARY KEY,
                counter_name TEXT NOT NULL,
                counter_value REAL NOT NULL
            );
            CREATE TABLE rocpd_hip_api (
                id INTEGER PRIMARY KEY,
                name_id INTEGER NOT NULL,
                start INTEGER NOT NULL,
                end INTEGER NOT NULL
            );
            CREATE TABLE rocpd_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )

        suffix = ("_" + "x" * 240) if long_names else ""
        strings = [
            (1, f"flash_attn_rdna3_f16{suffix}"),
            (2, f"gemv_q4_k_m_gfx1101{suffix}"),
            (3, f"rmsnorm_f32{suffix}"),
            (4, f"rope_neox_f16{suffix}"),
            (10, "hipLaunchKernel"),
            (11, "hipStreamSynchronize"),
        ]
        conn.executemany("INSERT INTO rocpd_string (id, string) VALUES (?, ?)", strings)

        # Kernel dispatches across total span [0, 2_000_000 ns]:
        #   kernel 1 (flash_attn): 600_000 ns (2 calls: 300k + 300k)
        #   kernel 2 (gemv_q4_k_m): 500_000 ns (1 call)
        #   kernel 3 (rmsnorm): 300_000 ns (1 call)
        #   kernel 4 (rope_neox): 100_000 ns (1 call) -> excluded from Top-3
        # Total kernel duration = 1_500_000 ns; span = 2_000_000 ns -> dispatch gap = 25.0%
        dispatches = [
            (1, 1, 0, 300_000),
            (2, 2, 400_000, 900_000),
            (3, 1, 1_000_000, 1_300_000),
            (4, 3, 1_500_000, 1_800_000),
            (5, 4, 1_900_000, 2_000_000),
        ]
        conn.executemany(
            "INSERT INTO rocpd_kernel_dispatch (id, kernel_id, start, end) VALUES (?, ?, ?, ?)",
            dispatches,
        )

        pmc_rows = [
            ("GL2C_HIT", gl2c_hit),
            ("GL2C_MISS", gl2c_miss),
            ("FETCH_SIZE", fetch_size_kib),
            ("WRITE_SIZE", write_size_kib),
        ]
        conn.executemany(
            "INSERT INTO rocpd_pmc_event (counter_name, counter_value) VALUES (?, ?)",
            pmc_rows,
        )

        # 5 hipLaunchKernel calls + 2 hipStreamSynchronize stalls (1.25 ms + 0.75 ms = 2.0 ms)
        hip_rows = [
            (1, 10, 0, 5_000),
            (2, 10, 390_000, 395_000),
            (3, 10, 990_000, 995_000),
            (4, 10, 1_490_000, 1_495_000),
            (5, 10, 1_890_000, 1_895_000),
            (6, 11, 2_000_000, 3_250_000),
            (7, 11, 3_300_000, 4_050_000),
        ]
        conn.executemany(
            "INSERT INTO rocpd_hip_api (id, name_id, start, end) VALUES (?, ?, ?, ?)",
            hip_rows,
        )

        conn.execute("INSERT INTO rocpd_metadata (key, value) VALUES ('tokens', '2')")
        conn.commit()
    finally:
        conn.close()


def _clean_m9_responses() -> dict[str, str]:
    """Return 12 clean, high-quality responses matching the fixed 6-axis dataset."""
    return {
        "ja_01": "平素より大変お世話になっております。納期変更につき深くお詫び申し上げます。新しい納品日は来週水曜日を予定しております。",
        "ja_02": "宮崎県は温暖な気候と豊かな日照時間に恵まれています。チキン南蛮や地鶏の炭火焼きなど郷土料理が人気です。マンゴーなどの果物も名産です。",
        "ctx_01": "プロジェクトAの予算は480万円で、締切は12月20日です。",
        "ctx_02": "原因はDPMがAUTOのままでGL2Cカウンタがゼロ読みになっている点です。",
        "tech_01": "L2キャッシュヒット率と実効メモリ帯域幅を併せて見ることで、計算律速かメモリ帯域律速かを正確に切り分けられます。",
        "tech_02": "複数のLoRAを同時に重ねると重み更新が干渉し、日本語品質の劣化や推論スループットの低下を招きます。",
        "code_01": "```python\ndef top3(rows):\n    return sorted(rows, key=lambda r: r['duration_ns'], reverse=True)[:3]\n```\nこの関数は辞書のリストを`duration_ns`の降順で並べ替えて上位3件を返します。",
        "code_02": "```python\nimport sqlite3\nwith sqlite3.connect('db.sqlite') as conn:\n    conn.execute('SELECT 1')\n```\n`with`文を使うことで処理終了後に安全にトランザクションと接続を管理できます。",
        "json_01": '{"tool":"run_rocpd_summary","args":{"tokens":128,"profile":"STABLE_STD"}}',
        "json_02": '{"status":"ok","verdict":"KEEP_ENABLED","tok_s":112.5}',
        "think_01": "<think>17*20=340, 17*3=51, 340+51=391。</think>391です。",
        "think_02": "<think>A>BかつB>CなのでAが最速。</think>最も速いのはAです。AはBより速く、そのBがCより速いためです。",
    }


class TestRocpdCompactSummarizer(unittest.TestCase):
    def test_sqlite_top3_metrics_and_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "trace.rocpd"
            _create_synthetic_rocpd_db(db_path)

            summary = rocpd.summarize_rocpd(db_path)
            compact_json = rocpd.summarize_rocpd_json(db_path)

            self.assertEqual(summary["schema_version"], "1.4.0")
            self.assertEqual(summary["overhead_tier"], "tier1_on_demand_diagnostic")
            self.assertEqual(summary["bw_ceiling_gbs"], 624.0)
            self.assertFalse(summary["zero_read_trap"])
            self.assertEqual(summary["warnings"], [])

            # Top-3 kernels ordered by duration
            top3 = summary["top3_kernels"]
            self.assertEqual(len(top3), 3)
            self.assertEqual(
                [k["name"] for k in top3],
                ["flash_attn_rdna3_f16", "gemv_q4_k_m_gfx1101", "rmsnorm_f32"],
            )
            self.assertEqual(top3[0]["calls"], 2)
            self.assertAlmostEqual(top3[0]["dur_ms"], 0.6, places=4)
            self.assertAlmostEqual(top3[0]["share_pct"], 40.0, places=2)

            # Metrics verification
            m = summary["metrics"]
            # L2 hit rate: 100 * 8000 / (8000 + 2000) = 80.0%
            self.assertAlmostEqual(m["L2_hit_rate_pct"], 80.0, places=2)
            # effective_bw_gbs: (500000 + 124000) * 1024 / 1_500_000 = 425.984 GB/s -> 425.98
            self.assertAlmostEqual(m["effective_bw_gbs"], 425.98, places=2)
            self.assertAlmostEqual(m["bw_util_pct"], round(100.0 * 425.98 / 624.0, 2), places=2)
            # 5 HIP launches / 2 tokens = 2.5
            self.assertAlmostEqual(m["total_hip_launches_per_tok"], 2.5, places=2)
            # Span 2_000_000 ns, active 1_500_000 ns -> gap 25.0%
            self.assertAlmostEqual(m["host_dispatch_gap_pct"], 25.0, places=2)
            # Sync stalls: 1.25 + 0.75 = 2.0 ms
            self.assertAlmostEqual(m["hip_sync_stall_ms"], 2.0, places=4)

            # <= 1600 chars budget
            self.assertLessEqual(len(compact_json), 1600)
            self.assertEqual(json.loads(compact_json)["schema_version"], "1.4.0")

    def test_zero_read_trap_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "zero_read.rocpd"
            _create_synthetic_rocpd_db(db_path, gl2c_hit=0.0, gl2c_miss=0.0)

            summary = rocpd.summarize_rocpd(db_path)
            compact_json = rocpd.summarize_rocpd_json(db_path)

            self.assertTrue(summary["zero_read_trap"])
            self.assertEqual(len(summary["warnings"]), 1)
            warn = summary["warnings"][0]
            self.assertIn("profile_standard", warn)
            self.assertIn("STABLE_STD", warn)
            self.assertLessEqual(len(compact_json), 1600)

    def test_long_mangled_names_respect_1600_char_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "long_names.rocpd"
            _create_synthetic_rocpd_db(db_path, gl2c_hit=0.0, gl2c_miss=0.0, long_names=True)

            compact_json = rocpd.summarize_rocpd_json(db_path)
            self.assertLessEqual(len(compact_json), 1600)
            parsed = json.loads(compact_json)
            self.assertEqual(len(parsed["top3_kernels"]), 3)

    def test_csv_export_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "kernels.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(
                    fh,
                    fieldnames=[
                        "Kernel_Name",
                        "Start_Timestamp",
                        "End_Timestamp",
                        "GL2C_HIT",
                        "GL2C_MISS",
                        "FETCH_SIZE",
                        "WRITE_SIZE",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "Kernel_Name": "gemm_f16",
                        "Start_Timestamp": 0,
                        "End_Timestamp": 1_000_000,
                        "GL2C_HIT": 900,
                        "GL2C_MISS": 100,
                        "FETCH_SIZE": 200_000,
                        "WRITE_SIZE": 100_000,
                    }
                )
            summary = rocpd.summarize_rocpd(csv_path, tokens=4)
            self.assertAlmostEqual(summary["metrics"]["L2_hit_rate_pct"], 90.0, places=2)
            self.assertAlmostEqual(summary["metrics"]["effective_bw_gbs"], 307.2, places=2)
            self.assertAlmostEqual(summary["metrics"]["total_hip_launches_per_tok"], 0.25, places=2)


class TestM9JaLora6AxisHarness(unittest.TestCase):
    def test_dataset_structure_6_axes_12_prompts(self) -> None:
        self.assertEqual(len(m9.AXES), 6)
        self.assertEqual(len(m9.EVAL_DATASET), 12)
        axis_counts: dict[str, int] = {}
        for item in m9.EVAL_DATASET:
            axis_counts[item["axis"]] = axis_counts.get(item["axis"], 0) + 1
        for axis in m9.AXES:
            self.assertEqual(axis_counts.get(axis), 2)

    def test_keep_enabled_and_1000_char_budget(self) -> None:
        responses = _clean_m9_responses()
        result = m9.evaluate_m9_lora(
            responses,
            throughput_tok_s=112.4,
            adapters=["LPFchan"],
        )
        compact_json = m9.evaluate_m9_lora_json(
            responses,
            throughput_tok_s=112.4,
            adapters=["LPFchan"],
        )

        self.assertEqual(result["prompts_evaluated"], 12)
        self.assertEqual(result["axes"], 6)
        self.assertEqual(result["verdict"], m9.VERDICT_KEEP)
        self.assertEqual(result["metrics"]["leakage_per_1k_ja_chars"], 0.0)
        self.assertEqual(result["metrics"]["json_parse_rate_pct"], 100.0)
        self.assertEqual(result["metrics"]["think_loop_incidents"], 0)
        self.assertTrue(result["gates"]["tok_s_ge_100"])
        self.assertTrue(result["gates"]["no_stacking_ok"])
        self.assertLessEqual(len(compact_json), 1000)

    def test_throughput_gate_fallback(self) -> None:
        responses = _clean_m9_responses()
        result = m9.evaluate_m9_lora(
            responses,
            throughput_tok_s=94.8,
            adapters=["OS-Software"],
        )
        compact_json = m9.evaluate_m9_lora_json(
            responses,
            throughput_tok_s=94.8,
            adapters=["OS-Software"],
        )
        self.assertEqual(result["verdict"], m9.VERDICT_FALLBACK)
        self.assertFalse(result["gates"]["tok_s_ge_100"])
        self.assertTrue(any("tok_s" in r for r in result["fail_reasons"]))
        self.assertLessEqual(len(compact_json), 1000)

    def test_stray_leakage_json_failure_and_think_loop_detection(self) -> None:
        responses = _clean_m9_responses()
        # Inject Simplified Chinese + Cyrillic leakage
        responses["ja_01"] += " 这个问题让我们处理一下 привет"
        # Break JSON on json_01
        responses["json_01"] = '{"tool": "run_rocpd_summary", broken}'
        # Inject unclosed <think> loop on think_01 and repetitive loop on think_02
        responses["think_01"] = "<think>17*23を計算中...終わらない"
        responses["think_02"] = (
            "<think>同じ確認を繰り返します。同じ確認を繰り返します。同じ確認を繰り返します。</think>Aです。"
        )

        result = m9.evaluate_m9_lora(
            responses,
            throughput_tok_s=105.0,
            adapters=["LPFchan"],
        )
        self.assertEqual(result["verdict"], m9.VERDICT_FALLBACK)
        self.assertGreater(result["metrics"]["leakage_per_1k_ja_chars"], 2.0)
        self.assertAlmostEqual(result["metrics"]["json_parse_rate_pct"], 50.0, places=2)
        self.assertEqual(result["metrics"]["think_loop_incidents"], 2)

    def test_no_stacking_invariant_rejects_lpfchan_plus_os_software(self) -> None:
        responses = _clean_m9_responses()
        with self.assertRaises(m9.NoStackingViolationError):
            m9.evaluate_m9_lora(
                responses,
                throughput_tok_s=110.0,
                adapters=["LPFchan", "OS-Software"],
            )
        with self.assertRaises(m9.NoStackingViolationError):
            m9.validate_no_stacking(["os_software_v2", "lpfchan-ja-r16"])


if __name__ == "__main__":
    unittest.main()
