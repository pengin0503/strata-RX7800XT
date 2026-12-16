"""End-to-end receipt wiring with a synthetic child (no physical inference)."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import bench_swift_q4lite as bench
from tools import test_bench_swift_q4lite as fixtures

ENGINE = r'''#!/usr/bin/env python3
import os, struct, sys
from pathlib import Path

def arg(k):
    return sys.argv[sys.argv.index(k) + 1]

plain = '--mtp' not in sys.argv
prompt = Path(arg('--tokens-file')).read_text().replace(',', ' ').split()
n = int(arg('--max-new'))
quality = os.environ.get('STRATA_LOGITS_DUMP')
slots = int(arg('--expert-cache'))
assert os.environ['STRATA_AB_DECODE_PROBE'] == '1'
assert arg('--suffix-draft') == arg('--lookup-max-t') == arg('--adapt-swaps') == '0'
assert arg('--mtp-max-t') == ('1' if plain else '3')
assert '--no-prefill-borrow' in sys.argv
print('strata generate: GPU 0: AMD Radeon RX 7800 XT (gfx1101)', file=sys.stderr)
print('strata generate: the GGUF shards in place, no experts.bin', file=sys.stderr)
print(f'strata generate: expert cache {slots} slots, 4.00 GiB of VRAM; policy is', file=sys.stderr)
print(f'strata generate: pre-filled {slots} of {slots} slots from the profile in 1.0 s (4000 MB/s); slot 0 verified', file=sys.stderr)
print(f'strata generate: resident RAM mode: 6.00 GiB of experts in RAM (page-locked), {slots} in the GPU cache; adaptive swaps off', file=sys.stderr)
sizes = [1]
while sum(sizes) < n:
    sizes.append(1 if plain else min(3, n-sum(sizes)))
rounds = len(sizes)
drafts = n - rounds
if plain:
    if 'STRATA_VERIFY_QSA_PAGE_WAVE' in os.environ:
        mode, dense = os.environ['STRATA_VERIFY_QSA_PAGE_WAVE'], os.environ['STRATA_VERIFY_QSA_DENSE']
        print(f'strata verify: QSA page Wave32 mode={mode} dense={dense} rows=1 layers=10', file=sys.stderr)
    else:
        mode = os.environ['STRATA_RDNA3_Q6K_HEAD_WIDE']
        print(f'strata Q6 head wide: mode={mode} rows=248320 T=1', file=sys.stderr)
else:
    compact = int(os.environ['STRATA_MTP_COMPACT_BIND'])
    share = int(os.environ['STRATA_MTP_SHARE_Q81'])
    if os.environ['STRATA_MTP_RETAIN_SERIAL_TAIL'] == '1':
        print('strata mtp: retained serial residual with fused publication', file=sys.stderr)
    print('strata mtp: draft layer loaded (native Q4_K/Q4_K), 5 MiB', file=sys.stderr)
    print('strata mtp: draft head over 95324 tokens (1.1 MiB)', file=sys.stderr)
    print(f'strata mtp: compact bind mode={compact} rows=95324 logits={1143888 if compact else 2979840} borrowed_inverse=0', file=sys.stderr)
    print(f'strata mtp: shared routed Q8_1 mode={share} rows=1 completed={drafts} ineligible=0', file=sys.stderr)
if quality:
    pos = len(prompt) - 1
    with open(quality, 'wb') as stream:
        for i, width in enumerate(sizes):
            stream.write(struct.pack('<4iq', 0x53474F4C, width, 248320, i, pos))
            stream.write(bytes(248320 * 4 * width))
            pos += width
print('prompt  :', *prompt)
print('output  :', *range(n))
print(f'speculation  {rounds} rounds of {5 if plain else 3}, drafts accepted {drafts} of {drafts} (0.000), {n/rounds:.2f} tokens per round')
print('accepted per round', *(f'{k}:{sizes.count(k+1)}' for k in range(5 if plain else 3)))
print(f'native decode wall: committed={n} rounds={rounds} wall_us=1101 final_drain_us=100')
print('resident RAM  1 GiB, 0 blob reads from the file')
print('expert tiers  decode: RAM 2 blobs, files 0 blobs, 0.0 MB read from the files')
print('prefill expert file bytes: 0')
print(f'decode  {n} tokens in 1.0 ms  ->  {n*1000:.2f} tok/s')
print(f'prefill  {len(prompt)-1} tokens in 1.0 ms  ->  {(len(prompt)-1)*1000}.00 tok/s  (time to first token 1.6 ms)')
'''


class DecodeWiring(unittest.TestCase):
    setUp = fixtures.SwiftFiles.setUp

    def test_arms_require_pinned_controls_and_real_child_evidence(self):
        args, _ = fixtures.SwiftBench.setup_inplace(self, 95324)
        base = self.args + list(args) + ["--max-new", "8", "--expert-cache-slots", "8560", "--decode-wall-receipt"]
        self.paths["binary"].write_text(ENGINE)
        with patch.object(bench, "swap", return_value=(0, 0, 0)), patch.object(bench, "swap_used_kib", return_value=0):
            for arm in sorted(bench.R26_DECODE_ARMS):
                with self.subTest(arm=arm):
                    self.paths["tokens"].write_text("1 " * 2052 if arm == "qsa-page-wave" else "1 2 3")
                    cli = bench.parse_args(base + ["--arm", arm])
                    cli.out = self.paths["out"] / arm
                    report, ids = bench.run(cli)
                    self.assertEqual(ids, list(range(8)))
                    self.assertEqual(report["quality_kl"], [0.0] * 8)
                    self.assertTrue(report["quality_all_windows_sha256"])
                    self.assertEqual(len(report["runs"]), 6)
                    self.assertTrue(all("r26_decode_route" in r for r in report["runs"]))
                    for changed in (dict(inplace_receipt=None), dict(decode_wall_receipt=False),
                                    dict(expert_cache_slots=None), dict(decode_bin_tokens=8)):
                        with self.assertRaisesRegex(ValueError, "pinned assets, fixed expert slots and untraced decode-wall receipt"):
                            bench.validate(type(cli)(**(vars(cli) | changed)))

    def test_missing_route_or_rerouted_drafts_cannot_credit_q81(self):
        args, _ = fixtures.SwiftBench.setup_inplace(self, 95324)
        self.paths["binary"].write_text(ENGINE.replace("ineligible=0", "ineligible=1"))
        cli = bench.parse_args(self.args + list(args) + ["--max-new", "8", "--expert-cache-slots", "8560",
                              "--decode-wall-receipt", "--arm", "mtp-share-q81"])
        with patch.object(bench, "swap", return_value=(0, 0, 0)), patch.object(bench, "swap_used_kib", return_value=0):
            with self.assertRaisesRegex(ValueError, "eligible completed serial"):
                bench.run(cli)
        saved = json.loads((cli.out / "report.json").read_text())
        self.assertEqual(saved["status"], "incomplete")
