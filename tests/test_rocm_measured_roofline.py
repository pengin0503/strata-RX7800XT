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

    def test_target_budget_uses_trace_not_memory_plus_compute(self):
        trace, counters, k = evidence()
        with self.assertRaises(ValueError):
            analyze(trace, counters, k, target_tok_s=1000)
        counters['clock_profile'] = '5 COMPUTE'
        k.update(agent='1', clock_profile='5 COMPUTE')
        with self.assertRaises(ValueError):
            analyze(trace, counters, dict(k, agent=None), target_tok_s=1000)
        r = analyze(trace, counters, k, target_tok_s=1000)
        self.assertEqual(r['token_basis'], 'committed_tokens')
        self.assertEqual(r['dram_bytes_per_token'], 2250000000)
        self.assertEqual(r['operations_per_token'], 25000000000)
        self.assertAlmostEqual(r['target']['window_ms'], 2.0)
        self.assertEqual(r['target']['dram_bytes_per_token'], 500000000)
        self.assertEqual(r['target']['dram_excess_per_token'], 1750000000)
        self.assertEqual(r['target']['ops_excess_per_token'], 0)
        counters.pop('operations')
        self.assertIsNone(analyze(trace, counters, k, target_tok_s=1000)['target'])
        counters['operations'] = 900000000000
        self.assertIsNone(analyze(trace, counters, k, target_tok_s=1000)['target'])
        with self.assertRaises(ValueError):
            analyze(trace, counters, k, target_tok_s=float('nan'))

    def test_prefill_never_counts_drafts_and_calibration_fails_on_device_mismatch(self):
        t, c, k = evidence()
        c['fresh_prefill_tokens'] = 8191
        with self.assertRaises(ValueError):
            analyze(t, c, k)
        del c['committed_tokens']
        result = analyze(t, c | {'clock_profile':'auto'}, k | {'agent':'1', 'clock_profile':'auto'}, target_tok_s=12000)
        self.assertEqual(result['token_basis'], 'fresh_prefill_tokens')
        self.assertAlmostEqual(result['target']['window_ms'], 8191/12)
        for bad in ({'agent':'wrong'}, {'clock_profile':'different'}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze(t, c, k | bad)
        with self.assertRaises(ValueError):
            analyze(t, c | {'clock_profile':'5 COMPUTE'}, k)
        self.assertEqual(analyze(t, c | {'clock_profile':'5 COMPUTE'}, k | {'clock_profile':'5 COMPUTE'})['clock_profile'], '5 COMPUTE')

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
