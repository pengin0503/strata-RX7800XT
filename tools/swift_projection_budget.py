#!/usr/bin/env python3
"""Structural Swift Heretic projection model. NOT DRAM counters or a speed measurement.

Run with no arguments for the pinned model, --header for an independent
check of the public shard, --route-log for actual layer-weighted route reuse.
See docs/research/SWIFT_ROOFLINE_R8_2026_12_16.md for assumptions.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .bench_swift_q4lite import check_rate, require, validate_counts
else:
    from bench_swift_q4lite import check_rate, require, validate_counts
from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, GGUFFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/research/swift_deep_device_2026_12_14/swift_header.json'
HEADER_SHA = 'd2c4988b56c1358e503a79285542a9aec42cccf75aac7ea907590e14b0bf7d61'
PEAK = 624_000_000_000  # nominal GDDR6 bytes/s, not empirical calibration
# Public first shard BEFORE qwen4_split_gguf: projection name, family, shape
# and GGML type ID -> multiplicity. No token embedding table or MTP block.
DENSE = [
    ('attn_qkv_gate', 'gdn', (2048, 12288), {23: 10, 12: 6, 13: 14}),
    ('ssm_out', 'gdn', (4096, 2048), {23: 4, 12: 3, 13: 16, 14: 7}),
    ('ssm_beta_alpha', 'gdn', (2048, 64), {30: 30}),
    ('attn_q', 'qsa', (2048, 8192), {23: 6, 12: 1, 13: 3}),
    ('attn_k', 'qsa', (2048, 512), {30: 10}),
    ('attn_v', 'qsa', (2048, 512), {30: 10}),
    ('attn_output', 'qsa', (4096, 2048), {12: 4, 13: 4, 14: 2}),
    ('indexer.k_proj', 'qsa', (2048, 128), {30: 10}),
    ('indexer.q_proj', 'qsa', (2048, 512), {30: 10}),
    ('ffn_gate_inp', 'router', (2048, 256), {0: 40}),
    ('ffn_gate_inp_shexp', 'shared', (2048,), {0: 40}),
    ('ffn_gate_shexp', 'shared', (2048, 512), {8: 40}),
    ('ffn_up_shexp', 'shared', (2048, 512), {8: 40}),
    ('ffn_down_shexp', 'shared', (512, 2048), {8: 40}),
    ('hc_attn_down_inject', 'hc', (8192, 260), {8: 40}),
    ('hc_attn_up', 'hc', (256, 8192), {8: 40}),
    ('hc_ffn_down_inject', 'hc', (8192, 260), {8: 40}),
    ('hc_ffn_up', 'hc', (256, 8192), {8: 40}),
    ('ple_key', 'ple', (2048, 8192), {30: 1}),
    ('ple_value', 'ple', (2048, 2048), {30: 1}),
    ('output_hc_down', 'output', (8192, 256), {30: 1}),
    ('output_hc_up', 'output', (256, 8192), {30: 1}),
    ('output', 'output', (2048, 248320), {14: 1}),
]


def expert_types():
    src = json.loads(SOURCE.read_text())
    require(src['first_shard_header_sha256'] == HEADER_SHA, 'wrong reference header')
    out = {}
    for key, layers in src['gate_up_down_type_to_layers'].items():
        kinds = tuple(map(int, key.split('/')))
        for layer in layers:
            require(len(kinds) == 3 and layer not in out, 'bad expert map')
            out[layer] = kinds
    require(set(out) == set(range(40)), 'incomplete expert map')
    return out


def check_header(path):
    with path.open('rb') as f:
        require(hashlib.sha256(f.read(11006688)).hexdigest() == HEADER_SHA,
                'expected the pinned public first-shard header, not a repacked trunk')
    tensors = GGUFFile(path).tensors
    expected = Counter({(name, shape, kind): n for name, _, shape, types in DENSE for kind, n in types.items()})
    actual = Counter()
    routed = {}
    for t in tensors:
        if t.name.startswith('blk.40.'):
            continue
        name = re.sub(r'^blk\.\d+\.', '', t.name).removesuffix('.weight')
        if name.endswith('_exps'):
            routed[t.name] = (tuple(t.shape), t.type_id)
        elif 'norm' not in name and 'conv' not in name and name not in ('ssm_a', 'ssm_dt.bias', 'token_embd'):
            actual[name, tuple(t.shape), t.type_id] += 1
    require(expected == actual, 'public projection histogram mismatch')
    require(routed == {
        f'blk.{layer}.ffn_{role}_exps.weight': ((512, 2048, 256) if role == 'down' else (2048, 512, 256), kind)
        for layer, kinds in expert_types().items() for role, kind in zip(('gate', 'up', 'down'), kinds)
    }, 'public expert geometry mismatch')


def weight_bytes(elements, kind):
    block, size = BLOCK_GEOMETRY[GGML_TYPES[kind]]
    require(elements % block == 0, 'incomplete quantization block')
    return elements // block * size


def blobs():
    kinds = expert_types()
    return [sum(weight_bytes(2048 * 512, t) for t in kinds[layer]) for layer in range(40)]


def inventory():
    sizes = Counter(routed=8 * sum(blobs()))
    ops = Counter(routed=2 * 40 * 8 * 3 * 2048 * 512)
    for name, family, shape, types in DENSE:
        for kind, count in types.items():
            # iq_pack --compat-bf16, STRATA_HC_Q8=0. Trunk splitting
            # changes only row boundaries, not the number of elements.
            runtime_type = 30 if family == 'hc' or name.startswith('ffn_gate_inp') else kind
            # NativeDense::load serves eligible BF16 K,V projections as
            # Q8_0. The retained canonical copy is not a second GEMV.
            if name in ('attn_k', 'attn_v') and kind == 30:
                runtime_type = 8
            sizes[family] += count * weight_bytes(math.prod(shape), runtime_type)
            ops[family] += count * 2 * math.prod(shape)
    hc_source_bytes = sum(weight_bytes(math.prod(shape), kind) * n
                          for _, family, shape, types in DENSE if family == 'hc' for kind, n in types.items())
    single = sum(sizes.values())
    common = single - sizes['routed']
    windows = {}
    for t in (1, 2, 3, 4, 8, 16):
        # Conditional alternatives, NOT the route history of a timed run.
        iid = common + sizes['routed'] * 32 * (1 - (31 / 32)**t)
        windows[t] = dict(iid_bytes=iid, iid_max_tok_s=t * PEAK / iid,
                          same_routes_max_tok_s=t * PEAK / single,
                          iid_required_commits_for_1000=1000 * iid / PEAK)
    return dict(header_sha256=HEADER_SHA, family_bytes=sizes, projection_ops=ops, hc_source_bytes=hc_source_bytes,
                single_row_weight_bytes=single, common_bytes_per_window=common,
                identity_qsa_weight_bytes=single - 10 * 2048 * 512 * 2,
                prefill_projection_ops_per_row=sum(ops.values()) - ops['output'],
                nominal=dict(gddr_bytes_per_s=PEAK, plain_byte_deficit=single - PEAK / 260,
                             prompt8192_rows=8191, prompt8192_budget_ms=8191 / 12, fresh8192_budget_ms=8192 / 12),
                idealized_windows=windows, note='Single stream per unique projection; not measured DRAM or throughput.')


def audit_hc():
    """Integer-only reconstruction vs the real Q8_0 -> BF16 packer, all finite scale/code pairs."""
    import numpy as np
    import iq_pack

    def integer_decode(half, codes):
        # Magnitude = |q| * significand * 2^(max(e,1)-25), exact in 18 bits.
        # Normalize to bit 17, then round to 8 significand bits nearest-even.
        e = (half >> 10) & 31
        require(not (e == 31).any(), 'non-finite Q8_0 scale')
        p = ((half & 1023) + (e != 0) * 1024) * np.abs(codes)
        k = np.maximum(0, np.searchsorted(1 << np.arange(18), p, side='right') - 1)
        norm = p << (17 - k)
        rounded = (norm + 511 + ((norm >> 10) & 1)) >> 10
        # Add the hidden bit to exponent-1; a rounding carry increments it.
        exp = (np.maximum(e, 1) + k + 101) << 7
        sign = (half & 32768) ^ ((codes < 0) * 32768)
        return (sign | np.where(p == 0, 0, exp + rounded)).astype('<u2')

    def blocks(half):
        # Eight blocks per scale, 32 signed codes per block; no model reads.
        raw = np.empty((len(half), 8, 34), dtype=np.uint8)
        raw[:, :, :2] = half.astype('<u2').view(np.uint8).reshape(-1, 1, 2)
        raw[:, :, 2:] = codes.astype(np.int8).view(np.uint8).reshape(8, 32)
        return raw.reshape(-1, 34)

    codes = np.arange(-128, 128, dtype=np.int32)
    scales = np.arange(65536, dtype=np.int32)
    finite = (scales & 0x7c00) != 0x7c00
    equal = rejected = truncation = 0
    for half in np.array_split(scales[finite], 124):
        raw = blocks(half)
        expected = np.frombuffer(iq_pack.bf16_bytes(raw, 'Q8_0'), dtype='<u2')
        result = integer_decode(half[:, None], codes).reshape(-1)
        require(np.array_equal(expected, result), 'integer decoder differs from packed BF16')
        equal += expected.size
        truncated = iq_pack.dequantize(raw, 'Q8_0').view('<u4') >> 16
        truncation += int(np.count_nonzero(expected != truncated))
    with np.errstate(invalid='ignore'):
        for half in scales[~finite]:
            h = np.array([half])
            try:
                iq_pack.bf16_bytes(blocks(h), 'Q8_0')
            except ValueError as exc:
                require('non-finite' in str(exc), 'unexpected pack rejection')
            else:
                raise ValueError('nonfinite scale passed the packer')
            try:
                integer_decode(h, codes)
            except ValueError:
                rejected += 1
            else:
                raise ValueError('nonfinite scale passed integer decode')
    return dict(equal_bf16_codes=equal, nonfinite_scales_rejected=rejected,
                truncation_disagreements=truncation)


def profile(text, common):
    """Consume one native, unmodified-top-8, single-request profiling run.

    verify_record_ffn.inl observes router selections before any dynamic
    truncation. Require full top-8 and default QSA indexer in the run plan;
    the route log alone cannot certify either.
    """
    lines = text.splitlines()

    def one(prefix, pattern):
        matches = [line for line in lines if line.startswith(prefix)]
        require(len(matches) == 1, 'missing or duplicate ' + prefix)
        m = re.fullmatch(pattern, matches[0])
        require(m, 'malformed ' + prefix)
        return m.groups()

    require('route stats unavailable' not in text, 'failed route counters')
    emitted, rounds, wall, drain = map(int, one('native decode wall:',
        r'native decode wall: committed=(\d+) rounds=(\d+) wall_us=(\d+) final_drain_us=(\d+)'))
    count, ms, speed = one('decode ', r'decode +(\d+) tokens in (\d+\.\d) ms +-> +(\d+\.\d\d) tok/s')
    require(int(count) == emitted and float(ms) > 0 and 0 <= drain < wall and wall - drain + 51 >= float(ms) * 1000,
            'inconsistent decode wall or committed rows')
    check_rate('decode', emitted, float(ms), float(speed))
    n, width, accepted, offered, rate, average = one('speculation ',
        r'speculation +(\d+) rounds of (\d+), drafts accepted (\d+) of (\d+) '
        r'\((\d+\.\d{3})\), (\d+\.\d\d) tokens per round')
    width, accepted, offered = map(int, (width, accepted, offered))
    validate_counts(rounds, width, accepted, offered, emitted)
    require(rounds == int(n) and width <= 16 and
            abs(float(rate) - accepted / max(offered, 1)) <= 0.000501 and
            abs(float(average) - (1 + accepted / rounds)) <= 0.005001, 'inconsistent draft summary')
    layout = blobs()
    windows = {}
    layers = {}
    for line in lines:
        if not line.startswith('route layer'):
            continue
        row = re.fullmatch(r'route layer: T=(\d+) windows=(\d+) layer=(\d+) blob=(\d+) fresh=(\d+(?:,\d+)*)', line)
        require(row, 'malformed route layer')
        t, k, layer, size = map(int, row.groups()[:4])
        fresh = list(map(int, row[5].split(',')))
        require(1 <= t <= width and 1 <= k <= rounds and 0 <= layer < 40 and layout[layer] == size,
                'wrong width, windows or native expert layout')
        require(len(fresh) == t and fresh[0] == 8 * k and max(fresh) <= 8 * k,
                'incomplete route coverage or altered top-k')
        require(windows.setdefault(t, k) == k and layer not in layers.setdefault(t, {}),
                'duplicate layer or inconsistent window count')
        layers[t][layer] = fresh
    require(1 in windows and sum(windows.values()) == rounds and
            sum(t * k for t, k in windows.items()) == rounds + offered, 'missing verification windows')
    unused = rounds + accepted - emitted
    require(unused < max(windows), 'impossible last acceptance')
    widths = {}
    total = 0
    for t, k in windows.items():
        require(len(layers[t]) == 40, 'incomplete layer set')
        weighted = [sum(layout[l] * layers[t][l][r] for l in range(40)) for r in range(t)]
        total += sum(weighted)
        widths[t] = dict(windows=k, new_routed_bytes_per_row=[n / k for n in weighted],
                         distinct_per_layer_window=sum(map(sum, layers[t].values())) / (40 * k))
    return dict(committed=emitted, verified_rows=rounds + offered, rounds=rounds, unused_accepts=unused,
                committed_per_round=emitted / rounds, widths=widths, host_wall_us=wall,
                wall_ms_per_round=wall / (1000 * rounds), verified_rows_per_committed=(rounds + offered) / emitted,
                final_drain_us=drain, native_loop_tok_s=float(speed), host_wall_tok_s=emitted * 1e6 / wall,
                distinct_routed_bytes_per_committed=total / emitted,
                projection_bytes_per_committed=(common * rounds + total) / emitted,
                note='Instrumented, unpruned router model; not executed traffic, PCIe or DRAM bytes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-hc', action='store_true', help='CPU-only exhaustive Q8_0 HC conversion (NumPy)')
    parser.add_argument('--header', type=Path, help='original first shard or just its pinned header')
    parser.add_argument('--route-log', type=Path, help='one native 1:layers + decode wall stdout')
    args = parser.parse_args()
    try:
        result = inventory()
        if args.audit_hc:
            result['hc_cpu_audit'] = audit_hc()
        if args.header:
            check_header(args.header)
            result['public_header_verified'] = True
        if args.route_log:
            raw = args.route_log.read_bytes()
            result['profile'] = profile(raw.decode('utf-8'), result['common_bytes_per_window'])
            result['profile']['stdout_sha256'] = hashlib.sha256(raw).hexdigest()
        print(json.dumps(result, allow_nan=False, indent=2))
        return 0
    except (ValueError, KeyError, OSError, OverflowError, ImportError) as exc:
        print(f'projection budget blocked: {exc}', file=sys.stderr)
        return 4


if __name__ == '__main__':
    sys.exit(main())
