import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from test_swift_campaign import report
from swift_experiment_queue import fingerprint, execute_one, finalize, read_json, lock_root, check_no_unresolved_run, acknowledge


def plans():
    out = {}
    for c in ('ja', 'code', 'needle'):
        r = report(c)
        r['status'] = 'dry-run'
        r['gates']['needle'] = {'pass': None}
        out[c] = r
    return out


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plans = plans()
        self.calls = []

    def launch(self, case, dest):
        self.calls.append(case)
        dest.mkdir()
        r = copy.deepcopy(self.plans[case])
        r['status'] = 'measured; not a promotion gate'
        (dest / 'report.json').write_text(json.dumps(r))

    def test_serial_execution_and_no_repeat(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        result = execute_one(self.root, key, self.plans, self.launch)
        self.assertEqual(result['state'], 'pending-needle')
        self.assertEqual(self.calls, ['ja', 'code', 'needle'])
        self.assertEqual(execute_one(self.root, key, self.plans, self.launch)['state'], 'pending-needle')
        self.assertEqual(len(self.calls), 3)

    def test_failure_durable_and_no_repeat(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        def fail(case, dest):
            raise ValueError('OOM')
        self.assertEqual(execute_one(self.root, key, self.plans, fail)['state'], 'blocked')
        self.assertEqual(execute_one(self.root, key, self.plans, self.launch)['state'], 'blocked')
        self.assertFalse(self.calls)

    def test_key_changes_only_with_evidence(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        self.assertEqual(key, fingerprint(copy.deepcopy(self.plans), 'a'*64, 'machine'))
        self.assertNotEqual(key, fingerprint(self.plans, 'b'*64, 'machine'))
        self.plans['ja']['inputs']['/ja']['sha256'] = 'e'*64
        self.assertNotEqual(key, fingerprint(self.plans, 'a'*64, 'machine'))

    def test_finalize_bound_to_report_and_both_arms(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        result = execute_one(self.root, key, self.plans, self.launch)
        evidence = {'report_sha256':result['reports']['needle'], 'A':3, 'B':3, 'total':3}
        with self.assertRaises(ValueError):
            finalize(self.root, key, dict(evidence, report_sha256='0'*64))
        self.assertEqual(finalize(self.root, key, evidence)['state'], 'candidate')
        self.assertEqual(read_json(self.root/key/'state.json')['state'], 'candidate')
        self.assertEqual(read_json(self.root/key/'needle'/'report.json')['gates']['needle']['pass'], None)
        with self.assertRaises(ValueError):
            finalize(self.root, key, evidence)

    def test_tampered_report_and_failed_needle(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        result = execute_one(self.root, key, self.plans, self.launch)
        evidence = {'report_sha256':result['reports']['needle'], 'A':3, 'B':2, 'total':3}
        p = self.root/key/'ja'/'report.json'
        original = p.read_bytes(); p.write_bytes(original+b' ')
        with self.assertRaises(ValueError):
            finalize(self.root, key, evidence)
        p.write_bytes(original)
        self.assertEqual(finalize(self.root, key, evidence)['state'], 'blocked')

    def test_lock_and_traversal(self):
        with lock_root(self.root):
            with self.assertRaises(BlockingIOError):
                with lock_root(self.root): pass
        with self.assertRaises(ValueError):
            finalize(self.root, '../x', {})

    def test_unresolved_run_requires_acknowledgement(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        (self.root/key).mkdir()
        with self.assertRaises(ValueError):
            check_no_unresolved_run(self.root)
        self.assertEqual(acknowledge(self.root, key)['state'], 'interrupted')
        check_no_unresolved_run(self.root)
        self.assertEqual(execute_one(self.root, key, self.plans, self.launch)['state'], 'interrupted')
        self.assertFalse(self.calls)

    def test_incomplete_quality_blocks_before_next_case(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        def incomplete(case, dest):
            self.launch(case, dest)
            p=dest/'report.json'; r=read_json(p); r['quality_kl']=[0]; p.write_text(json.dumps(r))
        self.assertEqual(execute_one(self.root, key, self.plans, incomplete)['state'], 'blocked')
        self.assertEqual(self.calls, ['ja'])

    def test_swap_between_child_reports_blocks_before_needle(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        def changed(case, dest):
            self.launch(case, dest)
            if case == 'code':
                p = dest/'report.json'
                r = read_json(p)
                for sample in r['runs'] + r['quality_runs']:
                    sample['swap_before'] = sample['swap_after'] = [3, 4]
                p.write_text(json.dumps(r))
        self.assertEqual(execute_one(self.root, key, self.plans, changed)['state'], 'blocked')
        self.assertEqual(self.calls, ['ja', 'code'])

    def test_actual_plan_must_match(self):
        key = fingerprint(self.plans, 'a'*64, 'machine')
        def changed(case, dest):
            self.launch(case, dest)
            p=dest/'report.json'; r=read_json(p); r['env']['A']['X']='1'; p.write_text(json.dumps(r))
        self.assertEqual(execute_one(self.root, key, self.plans, changed)['state'], 'blocked')
        self.assertEqual(self.calls, ['ja'])

if __name__ == '__main__': unittest.main()
