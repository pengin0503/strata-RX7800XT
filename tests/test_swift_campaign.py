import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from swift_campaign import evaluate
from bench_swift_q4lite import arm_env, CAMPAIGN_FILTERS


def report(case, a=100, b=80):
    prompt = {'ja': 29, 'code': 29, 'needle': 32511}[case]
    runs = [dict(side=side, prefill_ms=ms / 2, decode_ms=ms / 2, ttft_ms=ms * 0.6, process_seconds=2,
                 expert_prefill_file_bytes=0, expert_file_reads=0,
                 expert_decode_file_reads=0, expert_decode_file_mb=0.0,
                 swap_before=[2, 3], swap_after=[2, 3],
                 speculation=dict(rounds=128, width=5, accepted=128, drafts=129),
                 zero_ssd_pass=True, swap_used_kib_before=0, swap_used_kib_after=0)
            for pair in range(3)
            for side, ms in ([('A', a), ('B', b)] if pair % 2 == 0 else [('B', b), ('A', a)])]
    for index, run in enumerate(runs):
        run.update(label=f"{index // 2 + 1}-{run['side']}",
                   prefill=(prompt-1)*1000/run['prefill_ms'], decode=256000/run['decode_ms'])
    quality = copy.deepcopy(runs[:2])
    for run in quality:
        run.update(label='quality-' + run['side'], decode=8000/run['decode_ms'])
        run['speculation'] = dict(rounds=8, width=5, accepted=0, drafts=0)
    for r in runs + quality:
        count = 8 if r['label'].startswith('quality-') else 256
        wall_us = round(r['decode_ms'] * 1000) + 100
        r.update(native_gpu='0: AMD Radeon RX 7800 XT (gfx1101)', decode_wall_us=wall_us,
                 final_drain_us=100, committed_per_wall_second=count * 1e6/wall_us,
                 output_sha256_le_i32='0'*64 if count == 8 else '1'*64,
                 prefix8_sha256_le_i32='0'*64, output_tokens=count, eos_tokens=0)
    env = dict(zip('AB', arm_env('guard')))
    for side in 'AB':
        env[side]['STRATA_DECODE_WALL_RECEIPT'] = '1'
    return dict(campaign_proof=1, campaign_gpu=runs[0]['native_gpu'], device_filters=dict.fromkeys(CAMPAIGN_FILTERS),
                asset_layout='packed-experts', mtp_expert_layout='Q4_0/Q4_0',
                session3_controls=False, arm='guard', decode_bin_tokens=0,
                prompt_ids_sha256={'ja': '1', 'code': '2', 'needle': '3'}[case] * 64,
                status='measured; not a promotion gate', repeats=3,
                prompt_tokens=prompt, draft_tokens=95324, target_vocab=248320,
                vram={'cap_mib': 15360}, profile='Linux-ROCm10.2-display',
                env=env,
                inputs={**{path: {'bytes': 1, 'mtime_ns': 1, 'sha256': 'a' * 64} for path in (
                            '/binary', '/profile', '/trunk', '/ple', '/vocab',
                            '/pack/index.txt', '/pack/dense.bin', '/pack/native_experts.txt',
                            '/pack/experts.bin', '/pack/experts.bin.src.json', '/pack/conversions.json',
                            '/mtp/dense.txt', '/mtp/dense.bin', '/mtp/experts.txt', '/mtp/experts.bin')},
                        '/' + case: {'bytes': 1, 'mtime_ns': 1,
                                     'sha256': {'ja': 'b', 'code': 'c', 'needle': 'd'}[case] * 64}},
                commands={s: ['/binary', '--pack', '/pack', '--native', '/trunk', '--ple-gguf', '/ple',
                              '--ple-io', 'direct', '--expert-profile', '/profile', '--expert-cache', 'auto',
                              '--expert-cache-per-layer', '--resident-experts', '--kv', 'int8',
                              '--mtp', '/mtp', '--mtp-draft-vocab', '/vocab',
                              '--spec', '3', '--suffix-draft', '3', '--prefill', '16384',
                              '--max-context', '32768', '--greedy',
                              '--tokens-file', '/' + case, '--max-new', '256'] for s in 'AB'},
                quality_kl=[0] * 8, quality_runs=quality, runs=runs,
                gates={'kld': {'pass': True, 'max': 0, 'limit': 0.006},
                       'zero_ssd': {'pass': True, 'prefill_measured': True, 'max_swap_used_kib': 0},
                       'needle': {'pass': True, 'passed': 3, 'total': 3} if case == 'needle' else {'pass': None}})


class CampaignTest(unittest.TestCase):
    def data(self):
        return {c: report(c) for c in ('ja', 'code', 'needle')}

    def test_candidate(self):
        self.assertEqual(evaluate(self.data())['verdict'], 'candidate')

    def test_gate_flags_do_not_override_contradictory_measurements(self):
        for key, value in [('expert_prefill_file_bytes', 1), ('expert_file_reads', 2),
                           ('expert_decode_file_reads', 1), ('expert_decode_file_mb', 0.5),
                           ('swap_after', [2, 4]), ('ttft_ms', 1), ('process_seconds', 0.001),
                           ('prefill', 1), ('decode', 1), ('label', '1-B')]:
            with self.subTest(key=key):
                data = self.data()
                data['ja']['quality_runs'][1][key] = value
                self.assertEqual(evaluate(data)['verdict'], 'blocked')
        data = self.data()
        data['needle']['gates']['zero_ssd']['prefill_measured'] = False
        self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_consistently_invalid_contrasts_cannot_pass(self):
        for change in ('binary', 'context', 'traced', 'same treatment', 'same tokens', 'missing asset', 'spec width'):
            with self.subTest(change=change):
                data = self.data()
                for r in data.values():
                    cmd = r['commands']['B']
                    if change == 'binary':
                        cmd[0] = '/different'
                    elif change == 'context':
                        for side in r['commands'].values():
                            side[side.index('--max-context')+1] = '32766'
                    elif change == 'traced':
                        r['decode_bin_tokens'] = 64
                    elif change == 'same treatment':
                        r['env']['B'] = r['env']['A']
                    elif change == 'missing asset':
                        del r['inputs']['/trunk']
                    elif change == 'same tokens':
                        r['prompt_ids_sha256'] = '1' * 64
                    else:
                        r['runs'][0]['speculation']['width'] = 3
                self.assertEqual(evaluate(data)['verdict'], 'blocked')

    def test_spec_dispatch_and_output_must_match_both_sides(self):
        data = self.data()
        for r in data.values():
            r['arm'] = 'spec-2'
            r['env'] = dict(zip('AB', arm_env('spec-2')))
            for side, cmd in r['commands'].items():
                r['env'][side]['STRATA_DECODE_WALL_RECEIPT'] = '1'
                cmd[cmd.index('--suffix-draft') + 1] = '0'
                cmd[cmd.index('--spec') + 1] = '3' if side == 'A' else '2'
            for group, n in [('quality_runs', 8), ('runs', 256)]:
                for run in r[group]:
                    run['speculation'] = dict(width=3 if run['side'] == 'A' else 2,
                                              rounds=n, accepted=0, offered=1,
                                              acceptance=0.0, tokens_per_round=1.0)
        self.assertEqual(evaluate(data)['verdict'], 'candidate')
        for key, value in [('width', 3), ('rounds', 2), ('accepted', 2),
                           ('offered', 256), ('acceptance', 1), ('tokens_per_round', 2)]:
            with self.subTest(key=key):
                bad = copy.deepcopy(data)
                bad['code']['runs'][1]['speculation'][key] = value
                self.assertEqual(evaluate(bad)['verdict'], 'blocked')

    def test_campaign_proof_rejects_incoherent_measurements_and_metadata(self):
        for key, val in [('native_gpu', '0: Radeon RX 7900 XT (gfx1100)'),
                         ('prefix8_sha256_le_i32', '2'*64), ('output_sha256_le_i32', 'f'*64),
                         ('eos_tokens', 1), ('output_tokens', 255), ('decode_wall_us', 40001),
                         ('final_drain_us', 300), ('committed_per_wall_second', 10000)]:
            with self.subTest(key=key):
                d = self.data()
                d['ja']['runs'][1][key] = val
                self.assertEqual(evaluate(d)['verdict'], 'blocked')
        for key, val in [('asset_layout','native-gguf-in-place'), ('mtp_expert_layout','Q4_K/Q4_K'),
                         ('session3_controls', True), ('campaign_proof', True),
                         ('profile','Linux-ROCm10.2-headless'), ('target_vocab', 248319)]:
            with self.subTest(key=key):
                d = self.data()
                for k in ('ja','code','needle') if key != 'mtp_expert_layout' else ('ja',):
                    d[k][key] = val
                self.assertEqual(evaluate(d)['verdict'], 'blocked')
        for change in ('between_launches', 'between_cases', 'no_ple_hash', 'needle_count', 'wrong_quality'):
            with self.subTest(change=change):
                d = self.data()
                if change == 'no_ple_hash':
                    for r in d.values():
                        r['inputs']['/ple'].update(bytes=10**10, sha256=None)
                elif change == 'needle_count':
                    d['needle']['gates']['needle']['total'] = 3.0
                elif change == 'wrong_quality':
                    d['ja']['quality_runs'][1]['output_sha256_le_i32'] = 'e'*64
                else:
                    for r in (d['code']['runs'] + d['code']['quality_runs'] if change == 'between_cases'
                              else d['code']['runs'][1:]):
                        r['swap_before'] = r['swap_after'] = [3, 4]
                self.assertEqual(evaluate(d)['verdict'], 'blocked')

    def test_fast_round_timer_cannot_hide_slow_final_drain(self):
        d = self.data()
        for r in d.values():
            for sample in r['runs']:
                if sample['side'] == 'B':
                    sample.update(decode_wall_us=100000, final_drain_us=60000, committed_per_wall_second=2560)
        self.assertEqual(evaluate(d)['verdict'], 'reject')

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
