"""Decision mechanics and native subprocess fixtures, not physical evidence."""
import copy
import itertools
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import swift_structural_search as search
from tools import test_bench_swift_q4lite as fixtures
if __package__:
    from .test_bench_swift_long import ENGINE
else:
    from test_bench_swift_long import ENGINE


# Real child with synthetic diagnostics and a fake GGUF. Exercise measure()
# and the pinned reader, never the CLI physical gate or a GPU speed verdict.
NATIVE_FIXTURE = ENGINE.replace("rounds of 5", "rounds of 3").replace(
    "treatment = os.environ['STRATA_VERIFY_FUSED_GUARD'] == '1'", '''treatment = os.environ['STRATA_MMVF_INDEX_KQ'] == '1'
if treatment:
    print('strata mmvf index KQ: 2048x(128+512) T=3 gfx1101', file=sys.stderr)
print('strata generate: cap-aware cache room 234 MiB after 123 MiB pending', file=sys.stderr)
print('strata generate: the GGUF shards in place, no experts.bin', file=sys.stderr)
print('strata mtp: draft layer loaded (native Q4_K/Q4_K), 5 MiB', file=sys.stderr)
print('strata generate: expert cache 8560 slots, 4.00 GiB of VRAM; policy is', file=sys.stderr)
print('strata generate: pre-filled 8560 of 8560 slots from the profile in 1.0 s (4000 MB/s); slot 0 verified', file=sys.stderr)
print('strata generate: resident RAM mode: 6.00 GiB of experts in RAM (page-locked), 8560 in the GPU cache; adaptive swaps off', file=sys.stderr)
print('strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)', file=sys.stderr)
print(f'strata generate: prefill {len(prompt)-1} tokens in 1 chunks, 1.0 ms ({(len(prompt)-1)*1000}.0 tok/s); experts fake', file=sys.stderr)
hist = [1, 0, 0]'''
).replace("emitted += width", "emitted += width\n    hist[width-1] += 1").replace(
    "print('resident RAM", '''assert os.environ['STRATA_DECODE_WALL_RECEIPT'] == '1'
print(f'native decode wall: committed={n} rounds={rounds} wall_us={int(ms*1000)+101} final_drain_us=100')
print('accepted per round', *(f'{i}:{v}' for i, v in enumerate(hist)))
print('resident RAM''')


def timing(ratios):
    rows = []
    for i, ratio in enumerate(ratios):
        for side in ('AB' if i % 2 == 0 else 'BA'):
            rows.append(dict(side=side, decode_wall_us=100_000 * (ratio if side == 'B' else 1), decode_ms=99,
                             prefill_ms=10, ttft_ms=11, process_seconds=1))
    return search.summarize(rows)


class WallReceipt(unittest.TestCase):
    def test_outer_wall_covers_rounds_and_final_drain(self):
        metrics = dict(speculation={'rounds': 123}, decode_ms=600, prefill_ms=800, process_seconds=1.51)
        receipt = 'native decode wall: committed=256 rounds=123 wall_us=700000 final_drain_us=99999'
        def parse(text):
            return search.bench.decode_wall_evidence(text, metrics, 256)
        good = parse(receipt)
        self.assertEqual(good['decode_wall_us'], 700000)
        self.assertEqual(good['final_drain_us'], 99999)
        self.assertAlmostEqual(good['committed_per_wall_second'], 256/0.7)
        for text in ('', receipt + '\n' + receipt, receipt + '\nnative decode wall: bad', receipt + ' extra',
                     receipt.replace('256', '257'), receipt.replace('123', '124'), receipt.replace('99999', '-1'),
                     receipt.replace('99999', '100052'), receipt.replace('700000', '710052')):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(text)

    def test_needle_depth_not_just_three_words_at_end(self):
        ids = [' '] * 32768
        records = ('東京の保管コードはTQ-81736です。', '大阪の保管コードはOX-49215です。', '札幌の保管コードはSZ-63084です。')
        for at, record in zip((3150, 15980, 29000), records):
            ids[at] = record
        ids[-1] = '東京、大阪、札幌の保管コードをこの順で正確に3個だけ書いてください。'
        search.check_needle_prompt(ids, ''.join)
        ids[3150], ids[-2] = ids[-2], ids[3150]
        with self.assertRaises(ValueError):
            search.check_needle_prompt(ids, ''.join)


class SearchPolicy(unittest.TestCase):
    def setUp(self):
        self.controls = {'ja': timing([0.9] * 4), 'code': timing([1] * 4), 'needle': {'passed': 3, 'total': 3}}
        self.cases = {**self.controls, 'fresh8': timing([1] * 4), 'long2': timing([0.94] * 4)}

    def test_cuts_only_after_complete_balanced_pairs(self):
        with self.assertRaises(ValueError):
            timing([0.9] * 3)
        with self.assertRaises(ValueError):
            search.decide({'ja': timing([1.2] * 4)}, 0)
        self.assertEqual(search.decide(self.controls, 0)['state'], 'continue')
        self.controls['code'] = timing([1.04] * 4)
        self.assertEqual(search.decide(self.controls, 0)['state'], 'eliminate')
        self.controls['code'] = timing([1.2, 0.8, 1.2, 0.8])
        self.assertEqual(search.decide(self.controls, 0)['state'], 'continue')
        self.controls['needle']['passed'] = 2
        with self.assertRaises(ValueError):
            search.decide(self.controls, 0)

    def test_require_repeated_decode_evidence_not_a_best_run_or_tracing_gain(self):
        self.assertEqual(search.decide(self.cases, 1)['state'], 'continue')
        self.cases['ja'] = timing([1] * 4)
        self.cases['long2'] = timing([0.7, 1.1, 0.7, 1.1])
        self.assertEqual(search.decide(self.cases, 1)['state'], 'hold')
        self.cases['long2'] = timing([0.94] * 4)
        self.cases['code'] = timing([1.01] * 4)
        self.assertEqual(search.decide(self.cases, 1)['state'], 'hold')
        self.cases['code'] = timing([1] * 4)
        self.cases['long8'] = timing([0.94] * 4)
        self.cases['trace8'] = {'slow_bins': [7168]}
        self.assertEqual(search.decide(self.cases, 2)['state'], 'hold')
        self.cases['trace8']['slow_bins'] = []
        self.assertEqual(search.decide(self.cases, 2)['state'], 'retest')

    def test_rejection_only_prefixes_keep_exactly_the_complete_policy_retests(self):
        # Independent dimensions: gain, tie, noisy order, hold, repeated harm.
        table = [timing(r) for r in ([0.94]*4, [1]*4, [1.2, 0.8]*2, [1.01]*4, [1.04]*4)]
        metrics = ('ja', 'code', 'fresh8', 'long2', 'long8')
        for choice in itertools.product(range(len(table)), repeat=len(metrics)):
            fixture = dict(zip(metrics, (table[i] for i in choice)))
            fixture['needle'] = self.controls['needle']
            for slow in ([], [7168]):
                fixture['trace8'] = {'slow_bins': slow}
                previous, measured = {}, {}
                for stage, names in enumerate(search.STAGES):
                    previous.update((k, fixture[k]) for k in names)
                    old = search.decide(previous, stage)
                    if old['state'] != 'continue':
                        break
                for stage in range(len(search.STAGES)):
                    new = search.run_stage(measured, stage, fixture.__getitem__)
                    if new['state'] != 'continue':
                        break
                self.assertEqual(new['state'] == 'retest', old['state'] == 'retest', (choice, slow))
                self.assertLessEqual(len(measured), len(previous))
                if new['state'] == 'retest':
                    self.assertEqual(set(measured), set(search.BUDGETS))
                elif new['state'] == 'pruned':
                    self.assertEqual(new['skipped_cases'], [k for k in search.BUDGETS if k not in measured])
                    self.assertTrue(new['slower_medians'])

    def test_one_abba_cannot_decide_and_every_retest_costs_70_launches(self):
        # One apparently decisive block in either direction is insufficient.
        for ratio in (0.50, 1.50):
            with self.assertRaisesRegex(ValueError, 'two complete ABBA'):
                search.run_stage({}, 0, lambda key: timing([ratio] * 2))
        # The second JA block cancels the first. Independent long2 gain,
        # Needle and all trace bins remain mandatory with either order.
        for first, second in ((1.50, 0.50), (0.50, 1.50)):
            fixture = {**self.cases, 'ja': timing([first, first, second, second]),
                       'long8': timing([1]*4), 'trace8': {'slow_bins': []}}
            launched, measured = [], {}
            def launch(key):
                launched.extend([key] * search.LAUNCHES)
                return fixture[key]
            for stage, state in enumerate(('continue', 'continue', 'retest')):
                self.assertEqual(search.run_stage(measured, stage, launch)['state'], state)
            self.assertEqual(launched, [k for k in search.BUDGETS for _ in range(10)])
            self.assertEqual(len(launched), 70)
            self.assertEqual(measured, fixture)

    def test_rejection_never_runs_or_credits_skipped_cases(self):
        # Simulate the new scheduling boundary separately from hardware gates.
        for key, metric, ratio, count in [('ja', 'process_seconds', 1.01, 10),
                                           ('code', 'prefill_ms', 1.04, 20),
                                           ('fresh8', 'ttft_ms', 1.01, 40),
                                           ('long8', 'decode_wall_us', 1.04, 60)]:
            fixture = {**self.cases, 'long8': timing([0.94]*4)}
            fixture[key] = dict(fixture[key])
            fixture[key][metric] = timing([ratio]*4)['decode_wall_us']
            launched, cases = [], {}
            def launch(name):
                launched.extend([name] * search.LAUNCHES)
                return fixture[name]
            for stage in range(len(search.STAGES)):
                decision = search.run_stage(cases, stage, launch)
                if decision['state'] != 'continue':
                    break
            self.assertEqual(len(launched), count)
            self.assertEqual(decision['state'], 'pruned')
            self.assertEqual(decision['stopped_after'], key)
            self.assertEqual(decision['slower_medians'], [f'{key}.{metric}'])
            self.assertEqual('needle' in cases, count >= 30)
            self.assertNotIn('trace8', cases)

    def test_incomplete_or_invalid_evidence_blocks_instead_of_pruning(self):
        with self.assertRaises(ValueError):
            search.run_stage({'ja': self.controls['ja']}, 1, self.fail)
        with self.assertRaises(ValueError):
            search.run_stage({}, 0, lambda key: {'passed': 2, 'total': 3}
                             if key == 'needle' else self.controls[key])
        for trace in ({}, {'slow_bins': None}, {'slow_bins': [8193]}, {'slow_bins': [1024, 1024]}):
            with self.assertRaises(ValueError):
                search.decide({**self.cases, 'long8': timing([1]*4), 'trace8': trace}, 2)
        with self.assertRaises(ValueError):
            search.decide({**self.cases, 'long8': timing([1]*4), 'trace8': {'slow_bins': [7168]}}, 3)
        def invalid(name):
            raise ValueError('invalid dispatch')
        with self.assertRaisesRegex(ValueError, 'invalid dispatch'):
            search.run_stage({}, 0, invalid)

    def test_needle_answers_must_be_exact_order_and_before_first_eos(self):
        answers = ['TQ-81736', 'OX-49215', 'SZ-63084']
        def decode(ids):
            return ', '.join(answers[i] for i in ids)
        self.assertTrue(search.needle_ok([0, 1, 2, 248046, 0], decode))
        for ids in ([0, 1, 248044, 2], [0, 1, 2, 0], [1, 0, 2]):
            self.assertFalse(search.needle_ok(ids, decode))
        self.assertFalse(search.needle_ok([0, 1, 2], lambda ids: decode(ids) + '0'))

    def test_unexercised_noncomparable_or_unmeasured_samples_cannot_advance(self):
        samples = [dict(side=s, speculation=dict(width=3, rounds=128, accepted=128, drafts=254),
                        measured_candidate_dispatch=[3] if s == 'B' else [], zero_ssd_pass=True,
                        output_sha256_le_i32='a' * 64, swap_before=[0, 0], swap_after=[0, 0],
                        expert_placement={'slots': 8560}, prefill_chunks=1, accepted_per_round=[1, 126, 1])
                   for s in 'ABBAABBA']
        search.check_samples('mmvf-index-kq', samples)
        for field, value in (('measured_candidate_dispatch', [1]), ('output_sha256_le_i32', 'b'*64),
                             ('expert_placement', {'slots': 8480}), ('zero_ssd_pass', False),
                             ('prefill_chunks', 2), ('accepted_per_round', [2, 124, 2]), ('swap_after', [1, 0]),
                             ('speculation', dict(width=3, rounds=128, accepted=128, drafts=192))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                data = copy.deepcopy(samples)
                data[1][field] = value
                search.check_samples('mmvf-index-kq', data)
        for r in samples:
            r['speculation']['drafts'] = 253
        with self.assertRaisesRegex(ValueError, 'width'):
            search.check_samples('mmvf-index-kq', samples)
        search.check_samples('mmvf-index-kq', samples, at_cap=True)
        for r in samples:
            r['speculation']['drafts'] = 252
        with self.assertRaisesRegex(ValueError, 'width'):
            search.check_samples('mmvf-index-kq', samples, at_cap=True)
        for r in samples:
            r['speculation'] = dict(width=3, rounds=256, accepted=0, drafts=0)
        with self.assertRaises(ValueError):
            search.check_samples('mmvf-index-kq', samples)


class SearchPlan(unittest.TestCase):
    def setUp(self):
        fixtures.SwiftFiles.setUp(self)
        args, self.repin = fixtures.SwiftBench.setup_inplace(self, 95324)
        p = self.paths
        p['native'] = Path(args[1])
        p['ja'] = p.pop('tokens')
        for name, text in [('code', '4 5 6'), ('fresh8', '1 ' * 8192), ('needle', '3 ' * 32768),
                           ('long', '2 ' * 32764 + '248045 74455 198 248068')]:
            p[name] = p['ja'].with_name(name + '.ids')
            p[name].write_text(text)
        self.cli = [arg for k, v in p.items() for arg in ('--' + k, str(v))]
        self.cli.extend([*args[2:-2], '--card', 'card1'])

    def preview(self):
        self.assertEqual(search.main(self.cli), 0, self.stderr.getvalue())
        self.assertFalse(self.paths['out'].exists())
        return json.loads(self.stdout.getvalue())

    def test_preview_pins_every_asset_and_budget_without_hardware_or_rank(self):
        with patch.object(search.bench, 'sha', wraps=search.bench.sha) as digest:
            plan = self.preview()
        self.assertEqual(sum(c.args[0] == self.paths['native'] for c in digest.call_args_list), 1)
        self.assertEqual(plan['status'], 'dry-run')
        self.assertEqual(plan['max_engine_launches'], 280)
        self.assertEqual(len(plan['inputs_sha256']), 18)
        self.assertEqual(set(plan['arms']), set(search.ARMS))
        for arm in plan['arms'].values():
            a, b = (arm['env'][s] for s in 'AB')
            self.assertEqual(len(a.items() ^ b.items()), 2)
            self.assertEqual(a['STRATA_HIP_GRAPH'], '1')
            self.assertEqual(a['STRATA_DECODE_WALL_RECEIPT'], '1')
            self.assertEqual(arm['commands']['long8'][-1], '8192')
            self.assertIn('--stop-eos', arm['commands']['long8'])
            self.assertNotIn('--stop-eos', arm['commands']['needle'])
        self.assertFalse(plan['adoption'])
        self.assertNotIn('decisions', plan)

    def test_parallel_hash_once_per_pinned_file_and_preview_requires_matching_mode(self):
        self.cli.append('--parallel-input-hash')
        with patch.object(search.bench, 'sha', wraps=search.bench.sha) as digest:
            plan = self.preview()
        for name in ('native', 'ple'):
            self.assertEqual(sum(c.args[0] == self.paths[name] for c in digest.call_args_list), 1)
        self.assertTrue(plan['parallel_input_hash'])
        path = self.paths['ja'].with_name('preview.json')
        path.write_text(json.dumps(plan))
        with patch.object(search.stability, 'physical_device', side_effect=AssertionError):
            self.assertEqual(search.main(self.cli[:-1] + ['--run-plan', str(path)]), 4)
        self.assertIn('preview', self.stderr.getvalue())
        self.assertFalse(self.paths['out'].exists())

    def test_reject_duplicate_prompt_and_non_95k_vocab(self):
        self.paths['code'].write_text('1 2 3')
        self.assertEqual(search.main(self.cli), 4)
        self.paths['code'].write_text('4 5 6')
        self.paths['vocab'].write_bytes(bytes(4))
        self.repin()
        self.assertEqual(search.main(self.cli), 4)
        self.assertFalse(self.paths['out'].exists())

    def test_stale_plan_never_reaches_hardware_or_launch(self):
        plan = self.preview()
        path = self.paths['ja'].with_name('preview.json')
        path.write_text(json.dumps(plan))
        self.paths['code'].write_text('6 4 5')
        with patch.object(search.stability, 'physical_device', side_effect=AssertionError):
            self.assertEqual(search.main(self.cli + ['--run-plan', str(path)]), 4)
        self.assertIn('preview', self.stderr.getvalue())
        self.assertFalse(self.paths['out'].exists())

    def test_real_child_receipts_and_missing_width_proof(self):
        arm = 'mmvf-index-kq'
        def run_one(out, source):
            self.paths['binary'].write_text(source)
            a = search.arguments(self.cli + ['--arm', arm])
            a.out = out
            plan, jobs, stamps, cache, ids = search.prepare(a)
            runtime = {'device': {'swap': search.bench.swap()[:2]}}
            return search.measure(jobs[arm]['code'], 'code', plan, stamps, cache, ids,
                                  None, runtime, {}, lambda: None)
        with patch.object(search.bench, 'swap_used_kib', return_value=0):
            out = self.paths['out']
            log_reads = []
            read_text = Path.read_text
            def counted(path, *args, **kwargs):
                if path.suffix == '.log' and path.is_relative_to(out):
                    log_reads.append(path)
                return read_text(path, *args, **kwargs)
            with patch.object(Path, 'read_text', counted):
                timing = run_one(out, NATIVE_FIXTURE)
            self.assertEqual(len(log_reads), 10)
            self.assertEqual(len(set(log_reads)), 10)
            self.assertEqual(timing['decode_wall_us']['paired_B_over_A']['raw'], [1]*4)
            r = json.loads((out / arm / 'code' / 'report.json').read_bytes())
            self.assertTrue(all(v['accepted_per_round'] == [1, 0, 85] for v in r['runs']))
            self.assertEqual(len(r['quality_runs']), 2)
            self.assertEqual(len(r['runs']), 8)
            with self.assertRaisesRegex(ValueError, 'T=3'):
                run_one(out.with_name('wrong'), NATIVE_FIXTURE.replace('T=3 gfx1101', 'T=1 gfx1101'))
            wrong = out.with_name('wrong') / arm / 'code'
            self.assertEqual(sorted(p.stem for p in wrong.glob('*.log')), ['1-A', '1-B', 'quality-A', 'quality-B'])
            self.assertEqual(json.loads((wrong / 'report.json').read_bytes())['status'], 'incomplete')
            with self.assertRaisesRegex(ValueError, 'GPU'):
                run_one(out.with_name('missing'), NATIVE_FIXTURE.replace('GPU 0:', 'CPU 0:'))

    def test_real_children_finish_both_abba_blocks_before_ja_prune(self):
        arm = 'mmvf-index-kq'
        self.paths['binary'].write_text(NATIVE_FIXTURE)
        a = search.arguments(self.cli + ['--arm', arm])
        plan, jobs, stamps, cache, ids = search.prepare(a)
        runtime = {'device': {'swap': search.bench.swap()[:2]}}
        def launch(name):
            return search.measure(jobs[arm][name], name, plan, stamps, cache, ids, None, runtime, {}, lambda: None)
        cases = {}
        with patch.object(search.bench, 'swap_used_kib', return_value=0):
            decision = search.run_stage(cases, 0, launch)
        self.assertEqual(decision['state'], 'pruned')
        self.assertIn('ja.decode_wall_us', decision['repeated_harm'])
        self.assertEqual(list(cases), ['ja'])
        self.assertEqual(len(list(a.out.rglob('*.log'))), 10)
        self.assertFalse((a.out / arm / 'needle').exists())

    def test_real_preview_pins_slate_order(self):
        self.cli += ['--arm', 'fetch-rebase', '--arm', 'mtp-direct-rows']
        plan = self.preview()
        path = self.paths['ja'].with_name('preview.json')
        path.write_text(json.dumps(plan))
        self.cli[-1], self.cli[-3] = self.cli[-3], self.cli[-1]
        with patch.object(search.stability, 'physical_device', side_effect=AssertionError):
            self.assertEqual(search.main(self.cli + ['--run-plan', str(path)]), 4)
        self.assertIn('preview', self.stderr.getvalue())

    def test_no_device_and_no_fake_binary_live_result(self):
        path = self.paths['ja'].with_name('preview.json')
        path.write_text(json.dumps(self.preview()))
        with patch.object(search.stability, 'physical_device', side_effect=OSError('no device')):
            self.assertEqual(search.main(self.cli + ['--run-plan', str(path)]), 4)
        self.assertFalse(self.paths['out'].exists())


if __name__ == '__main__':
    unittest.main()
