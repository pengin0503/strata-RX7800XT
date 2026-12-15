from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from rocm_measured_roofline import analyze


def evidence():
    trace = dict(agent='1', start_ns=1000000, end_ns=11000000, window_ns=10000000,
                 kernel_busy_ns=9000000, kernel_overlap_ns=1000000, uncovered_ns=1000000,
                 trace_sha256='a'*64)
    counters = dict(agent='1', start_ns=1000000, end_ns=11000000, trace_sha256='a'*64,
                    scope='full-window', source='measured counter report',
                    dram_bytes=4500000000, operations=50000000000, operation_kind='fp16-fma-2ops',
                    committed_tokens=2)
    calibration = dict(source='same clock and datatype microbench',
                       dram_bytes_per_s=500000000000, operations_per_s=50000000000000,
                       operation_kind='fp16-fma-2ops')
    return trace, counters, calibration


class MeasuredRooflineTest(unittest.TestCase):
    def test_memory_near_and_conditional_ceiling(self):
        r=analyze(*evidence())
        self.assertEqual(r['diagnosis'], 'near_memory_ceiling')
        self.assertAlmostEqual(r['memory_utilization'], 0.9)
        self.assertAlmostEqual(r['compute_utilization'], 0.1)
        self.assertAlmostEqual(r['roofline_minimum_ms'], 9)
        self.assertAlmostEqual(r['observed_tokens_per_s'], 200)
        self.assertAlmostEqual(r['conditional_tokens_per_s'], 2/0.009)
        self.assertAlmostEqual(r['trace_gap_fraction'], 0.1)

    def test_compute_both_and_unattributed(self):
        for dram, ops, diagnosis in [(500000000,450000000000,'near_compute_ceiling'),
                                     (4500000000,450000000000,'both_near_ceiling'),
                                     (500000000,50000000000,'headroom_unattributed')]:
            t,c,k=evidence(); c.update(dram_bytes=dram,operations=ops)
            self.assertEqual(analyze(t,c,k)['diagnosis'],diagnosis)

    def test_missing_and_inconsistent_evidence_never_claim_bound(self):
        t,c,k=evidence(); del c['operations']
        self.assertEqual(analyze(t,c,k)['diagnosis'],'insufficient_counters')
        self.assertIsNone(analyze(t,c,k)['conditional_tokens_per_s'])
        t,c,k=evidence(); c['dram_bytes']=6000000000
        self.assertEqual(analyze(t,c,k)['diagnosis'],'inconsistent_calibration_or_scope')
        self.assertIsNone(analyze(t,c,k)['conditional_tokens_per_s'])

    def test_rejects_wrong_scope_and_bad_numbers(self):
        for section, changes in [(0,{'window_ns':5}), (0,{'kernel_overlap_ns':9999999}),
                                 (1,{'trace_sha256':'b'*64}), (1,{'agent':'2'}),
                                 (1,{'scope':'kernel-only'}), (1,{'dram_bytes':0}),
                                 (1,{'operations':float('nan')}), (1,{'committed_tokens':True}),
                                 (2,{'operation_kind':'int8'}), (2,{'dram_bytes_per_s':0})]:
            args=list(evidence()); args[section].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                analyze(*args)

if __name__ == '__main__': unittest.main()
