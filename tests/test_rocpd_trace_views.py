"""Public ROCm 10.2 trace views. Data are synthetic, not GPU measurements."""
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import benchmark_record_ledger as ledger
import rocpd_compact_summarizer as summary


class TraceViews(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "trace.db"
        self.c = sqlite3.connect(self.db)
        self.addCleanup(self.c.close)
        self.c.executescript("""
            CREATE TABLE r (guid, pid, category, name, start, end);
            CREATE VIEW regions AS SELECT *, end-start AS duration FROM r;
            CREATE TABLE k (guid, pid, agent_abs_index, event_id, name, start, end);
            CREATE VIEW kernels AS SELECT *, end-start AS duration FROM k;
            CREATE TABLE p (guid, event_id, counter_name, counter_value);
            CREATE VIEW pmc_events AS SELECT * FROM p;
            -- Lower-level views also exist and must not win or be counted twice.
            CREATE VIEW rocpd_kernel_dispatch AS SELECT event_id, start, end, 77 AS kernel_id FROM k;
            CREATE VIEW rocpd_pmc_event AS SELECT counter_value FROM p;
            INSERT INTO r VALUES ('a', 11, 'HIP_RUNTIME_API_EXT', 'hipGetDeviceCount', 100, 120);
        """)

    def get(self, tokens=None):
        self.c.commit()
        result = summary.summarize_rocpd_json(self.db, tokens=tokens)
        self.assertLessEqual(len(result), 1600)
        return json.loads(result)

    def test_cli_no_gpu_trace_is_not_a_power_warning(self):
        out = subprocess.check_output([sys.executable, str(TOOLS / "rocpd_compact_summarizer.py"), str(self.db)])
        s = json.loads(out)
        self.assertEqual(s["trace"]["hip_calls"], 1)
        self.assertEqual(s["trace"]["kernels"], 0)
        self.assertFalse(s["zero_read_trap"])
        self.assertNotIn("profile_standard", str(s))
        self.assertIsNone(s["metrics"]["L2_hit_rate_pct"])
        self.assertIsNone(s["metrics"]["host_dispatch_gap_pct"])
        self.assertIsNone(s["metrics"]["total_hip_launches_per_tok"])
        self.assertEqual(s["status"], "UNMEASURED")
        bundle = [(ledger.KIND_ROCPD, s)]
        self.assertEqual(ledger.audit_bundle(bundle)["verdict"], "BLOCKED")
        self.assertFalse(ledger.audit_bundle(bundle, profiling_claim=False)["gates"]["rocpd_ok"])
        self.assertEqual(ledger._extract_entry_summary(*bundle[0])["verdict"], "UNMEASURED")

    def paired(self):
        self.c.executescript("""
            INSERT INTO r VALUES ('a', 11, 'HIP_RUNTIME_API_EXT', 'hipGraphLaunch', 0, 100),
                                 ('a', 11, 'HIP_RUNTIME_API_EXT', 'hipStreamSynchronize', 0, 3000000),
                                 ('a', 11, 'HIP_RUNTIME_API_EXT', 'hipStreamWaitEvent', 0, 9000000),
                                 ('a', 11, 'HIP_RUNTIME_API_EXT', 'hipLaunchHostFunc', 0, 9000000),
                                 ('a', 11, 'MARKER_CORE_API', 'hipFakeLaunch', 0, 100);
            INSERT INTO k VALUES ('a',11,0,1,'verify',0,2000000),
                                 ('a',11,0,2,'parallel',500000,1000000),
                                 ('a',11,0,3,'sample',3000000,4000000);
        """)

    def test_trace_only_overlap_and_api_scope(self):
        self.paired()
        s = self.get(2)
        self.assertEqual(s["status"], "UNMEASURED")
        self.assertEqual(s["trace"]["hip_calls"], 5)
        self.assertEqual(s["metrics"]["total_hip_launches_per_tok"], 0.5)
        self.assertEqual(s["metrics"]["hip_sync_stall_ms"], 3.0)
        self.assertEqual(s["metrics"]["host_dispatch_gap_pct"], 25.0)
        self.assertEqual(s["trace"]["kernel_gap_ns"], 1000000)
        self.assertEqual(s["trace"]["verifier_to_sampler"], "UNMEASURED")
        self.assertEqual([x["name"] for x in s["top3_kernels"]], ["verify", "sample", "parallel"])
        self.assertIsNone(s["metrics"]["effective_bw_gbs"])
        self.assertIsNone(self.get()["metrics"]["total_hip_launches_per_tok"])

    def test_counter_coverage_and_real_zero(self):
        self.paired()
        for i in range(1, 4):
            for name, value in (("GL2C_HIT", 0), ("GL2C_MISS", 0), ("WRITE_SIZE", 500), ("FETCH_SIZE", 3000)):
                self.c.execute("INSERT INTO p VALUES ('a',?,?,?)", (i, name, value))
            s = self.get(2)
            self.assertEqual(s["zero_read_trap"], i == 3)
        self.c.execute("UPDATE p SET counter_value=10 WHERE counter_name='GL2C_MISS'")
        s = self.get(2)
        self.assertEqual(s["metrics"]["L2_hit_rate_pct"], 0)
        self.assertEqual(s["metrics"]["effective_bw_gbs"], 3.07)
        self.assertEqual(s["status"], "MEASURED")
        self.assertIn("not host attribution", s["trace"]["scope"])
        self.c.execute("UPDATE p SET counter_value=NULL WHERE counter_name='GL2C_MISS'")
        self.assertIsNone(self.get(2)["metrics"]["L2_hit_rate_pct"])

    def test_bad_time_or_unrelated_process_cannot_supply_evidence(self):
        self.paired()
        self.c.execute("UPDATE r SET pid=12")
        s = self.get(2)
        self.assertIsNone(s["metrics"]["total_hip_launches_per_tok"])
        self.assertIsNone(s["metrics"]["hip_sync_stall_ms"])
        self.c.execute("UPDATE k SET end=start-1 WHERE event_id=1")
        s = self.get(2)
        self.assertIsNone(s["trace"]["kernel_gap_ns"])
        s["status"] = "MEASURED"
        self.assertEqual(ledger.audit_bundle([(ledger.KIND_ROCPD, s)])["verdict"], "BLOCKED")

    def test_mixed_scopes_do_not_merge_clocks(self):
        self.paired()
        self.c.execute("UPDATE k SET agent_abs_index=2 WHERE event_id=2")
        s = self.get(2)
        self.assertIsNone(s["metrics"]["host_dispatch_gap_pct"])
        self.assertIsNone(s["trace"]["kernel_gap_ns"])

    def test_exact_integer_timestamp_legacy_and_stable_top3(self):
        self.assertEqual(summary._safe_int(9007199254740993),9007199254740993)
        self.assertEqual(summary._safe_int("9007199254740993"),9007199254740993)
        self.c.executescript("""INSERT INTO k VALUES ('a',11,0,1,'z',0,10),
            ('a',11,0,2,'b',12,22),('a',11,0,3,'x',23,33),('a',11,0,4,'a',34,44);""")
        self.assertEqual([x['name'] for x in self.get()['top3_kernels']], ['z','b','x'])

    def test_duplicate_or_unmatched_counter_rows_never_complete_coverage(self):
        self.paired()
        for event in range(1,4):
            for name in ('GL2C_HIT','GL2C_MISS','FETCH_SIZE','WRITE_SIZE'):
                self.c.execute("INSERT INTO p VALUES ('a',?,?,1)",(event,name))
        self.assertTrue(self.get(2)['trace']['bw'])
        self.c.execute("INSERT INTO p VALUES ('a',1,'FETCH_SIZE',1)")
        broken = self.get(2)
        self.assertFalse(broken['trace']['bw'])
        self.assertTrue(broken['trace']['l2'])
        self.c.execute("DELETE FROM p WHERE rowid=(SELECT max(rowid) FROM p)")
        self.c.execute("INSERT INTO p VALUES ('other',1,'GL2C_HIT',1)")
        self.assertFalse(self.get(2)['trace']['l2'])

    def test_readonly_open_does_not_fall_back_to_writable(self):
        from unittest.mock import patch
        with patch.object(summary.sqlite3,'connect',side_effect=sqlite3.OperationalError('denied')) as connect:
            with self.assertRaises(sqlite3.OperationalError):
                summary._open_sqlite_readonly(self.db)
            self.assertEqual(connect.call_count,1)


if __name__ == "__main__":
    unittest.main()
