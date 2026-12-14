import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from swift_campaign import evaluate


def report(case, a=100, b=80):
    prompt = {'ja': 29, 'code': 29, 'needle': 32511}[case]
    runs = [dict(side=side, prefill_ms=ms / 2, decode_ms=ms / 2, ttft_ms=ms / 3,
                 zero_ssd_pass=True, swap_used_kib_before=0, swap_used_kib_after=0)
            for pair in range(3)
            for side, ms in ([('A', a), ('B', b)] if pair % 2 == 0 else [('B', b), ('A', a)])]
    return dict(arm='guard', status='measured; not a promotion gate', repeats=3,
                prompt_tokens=prompt, draft_tokens=95324, target_vocab=248320,
                vram={'cap_mib': 15360}, profile='Linux-ROCm10.2-display',
                env={'A': {'STRATA_HIP_SAFE_CAP_MIB': '15360', 'STRATA_VERIFY_FUSED_GUARD': '0'},
                     'B': {'STRATA_HIP_SAFE_CAP_MIB': '15360', 'STRATA_VERIFY_FUSED_GUARD': '1'}},
                inputs={'/binary': {'bytes': 1, 'mtime_ns': 1, 'sha256': 'a' * 64},
                        '/' + case: {'bytes': 1, 'mtime_ns': 1,
                                     'sha256': {'ja': 'b', 'code': 'c', 'needle': 'd'}[case] * 64}},
                commands={s: ['/binary', '--tokens-file', '/' + case, '--max-new', '256'] for s in 'AB'},
                quality_kl=[0] * 8, quality_runs=copy.deepcopy(runs[:2]), runs=runs,
                gates={'kld': {'pass': True, 'max': 0, 'limit': 0.006},
                       'zero_ssd': {'pass': True, 'max_swap_used_kib': 0},
                       'needle': {'pass': True, 'passed': 3, 'total': 3} if case == 'needle' else {'pass': None}})


class CampaignTest(unittest.TestCase):
    def data(self):
        return {c: report(c) for c in ('ja', 'code', 'needle')}

    def test_candidate(self):
        self.assertEqual(evaluate(self.data())['verdict'], 'candidate')

    def test_missing_case(self):
        data = self.data()
        del data['needle']
        self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_needle_missing(self):
        data = self.data()
        data['needle']['gates']['needle']['pass'] = None
        self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_swap_and_nan_fail_closed(self):
        for key, value in [('zero_ssd_pass', False), ('decode_ms', float('nan'))]:
            data = self.data()
            data['ja']['runs'][0][key] = value
            self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_regression(self):
        data = self.data()
        data['ja'] = report('ja', 100, 110)
        self.assertEqual(evaluate(data)['verdict'], 'reject')

    def test_changed_binary_or_environment(self):
        for change in ('binary', 'env'):
            data = self.data()
            if change == 'binary':
                data['code']['inputs']['/binary']['sha256'] = 'f' * 64
            else:
                data['code']['env']['B']['STRATA_VERIFY_FUSED_GUARD'] = '2'
            self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_duplicates_and_incomplete(self):
        data = self.data()
        data['code'] = copy.deepcopy(data['ja'])
        self.assertEqual(evaluate(data)['verdict'], 'blocked')
        data = self.data()
        data['ja']['runs'].pop()
        self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_missing_binary_digest_and_short_quality(self):
        data = self.data()
        data['ja']['inputs']['/binary']['sha256'] = None
        self.assertEqual(evaluate(data)['verdict'], 'blocked')
        data = self.data()
        data['ja']['quality_kl'] = [0]
        self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_unbalanced_order_and_overflow(self):
        data = self.data()
        data['ja']['runs'][2:4] = reversed(data['ja']['runs'][2:4])
        self.assertEqual(evaluate(data)['verdict'], 'blocked')
        data = self.data()
        data['ja']['runs'][0]['prefill_ms'] = 1e-300
        data['ja']['runs'][1]['prefill_ms'] = 1e300
        self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_kld_and_quality_runs(self):
        data = self.data()
        data['ja']['quality_kl'][0] = 0.1
        self.assertEqual(evaluate(data)['verdict'], 'blocked')
        data = self.data()
        data['ja']['quality_runs'].clear()
        self.assertEqual(evaluate(data)['verdict'], 'blocked')


if __name__ == '__main__':
    unittest.main()
