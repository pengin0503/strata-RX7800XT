import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from ssd_write_budget import read_written_sectors, check_budget

class WriteBudgetTests(unittest.TestCase):
    def test_kernel_units_and_extra_fields(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'stat'
            p.write_text('1 2 3 4 5 6 2097152 8 9 10 11 12 13 14 15 16 17\n')
            self.assertEqual(read_written_sectors(p),2097152)
            for malformed in ('1 2 3','1 2 3 4 5 6 -1','1 2 3 4 5 6 nope 8 9 10 11'):
                p.write_text(malformed)
                with self.assertRaises(ValueError): read_written_sectors(p)
    def test_boundary_and_counter_reset(self):
        base=10**15
        self.assertEqual(check_budget(base,base+2097151,1),(1073741312,False))
        self.assertEqual(check_budget(base,base+2097152,1),(1073741824,True))
        self.assertEqual(check_budget(base,base+2097153,1),(1073742336,True))
        with self.assertRaises(ValueError): check_budget(base,base-1,1)
        with self.assertRaises(ValueError): check_budget(base,base,0)
    def test_large_values(self):
        self.assertEqual(check_budget(0,2**60,50),(2**69,True))

class StageGuardTests(unittest.TestCase):
    def run_guard(self, scenario):
        script = r"""
set -euo pipefail
source "$1"
SSD_WRITE_DEVICE=nvme0n1
SSD_WRITE_BUDGET_GIB=50
SSD_WRITE_BASELINE=''
SCRIPT_DIR=/unused
DRY_RUN=0
OVERALL_FAILED=0
CONTINUE_ON_ERROR=1
C_YELLOW='' C_RESET=''
record_stage() { printf 'record:%s:%s\n' "$1" "$3"; }
python3() {
    if [[ $# -eq 2 ]]; then echo 100; return 0; fi
    echo 'simulated device writes'
    return "$COUNTER_RC"
}
COUNTER_RC=0
stage_a() { echo stage_a; COUNTER_RC=3; }
stage_b() { echo stage_b; }
ssd_budget_start
""" + scenario
        return subprocess.run(['bash', '-c', script, 'guard-test', str(TOOLS/'agy_verify_stage_guard.sh')], capture_output=True, text=True)

    def test_stops_after_stage_even_with_continue_on_error(self):
        r = self.run_guard('run_stage_guarded stage_a && run_stage_guarded stage_b || :; echo failed=$OVERALL_FAILED')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('stage_a', r.stdout.splitlines())
        self.assertNotIn('stage_b', r.stdout.splitlines())
        self.assertIn('record:ssd_budget_after_stage_a:FAIL', r.stdout)
        self.assertIn('failed=1', r.stdout)

    def test_invalid_counter_prevents_start(self):
        r = self.run_guard('COUNTER_RC=2; run_stage_guarded stage_a || :; echo failed=$OVERALL_FAILED')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn('stage_a', r.stdout.splitlines())
        self.assertIn('record:ssd_budget_before_stage_a:FAIL', r.stdout)
        self.assertIn('failed=1', r.stdout)

    def test_dry_run_and_disabled_preserve_behavior(self):
        for mode in ('DRY_RUN=1', "SSD_WRITE_DEVICE=''"):
            r = self.run_guard(mode+'; COUNTER_RC=3; run_stage_guarded stage_b; echo failed=$OVERALL_FAILED')
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('stage_b', r.stdout.splitlines())
            self.assertIn('failed=0', r.stdout)

if __name__=='__main__': unittest.main()
