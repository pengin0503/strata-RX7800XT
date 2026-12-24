# Row-parallel KFD prefill on gfx1101

See [implementation notes and source links](../../research/RX7800XT_RDNA3_PORTS_2026_12_24.md). Same stock headless device, immutable GGUF hashes and defaults as [Wave A/C](../kfd-wave-ac-20261224/results.json). Results on this host were collected with 4096 context, shortlist 65536 and greedy tree speculation, except suffix ar or lin means off or on. Rebuild both host and GPU binaries together because row and pack widths are encoded in the kernel symbols.

## Reproduce on the target

Run from the repository root, one process at a time. The default uses row-parallel prefill. --prefill1 is the scalar reference. --prefill16 explicitly selects the earlier WMMA experiment which failed the KL gate. The flags select prompt execution independently of the draft mode. Raw fixed-length output should be compared separately from chat, where EOS/EOT can stop generation early.

```bash
cmake --build build-kfd-native-hsaco --target glimmer_hsaco_offline
cmake --build build-kfd-native --target strata-glimmer-kfd test_kfd_native_cxx23
build-kfd-native/test_kfd_native_cxx23
grep pswp /proc/vmstat
python3 - <<'PY'
import json,subprocess,sys
sys.path.insert(0, 'tools')
from rx7800xt_glimmer_i8_quality_gate import NEEDLE_CASES
r=json.load(open('docs/bench-results/kfd-depth-20261224/results.json'))
def run(prompt,opts):
    subprocess.run(['build-kfd-native/strata-glimmer-kfd','--prompt',prompt,
                    '--dflash2','tree','--ctx','4096','--df2-shortlist','65536',*opts],check=True)
for i in range(4):
    prompt=r['depth'][4*i]['prompt']
    for flags in ([['--prefill1'],[]] if i%2==0 else [[],['--prefill1']]):
        run(prompt,['--bench-verify16','--max-tokens','129',*flags])
for i in range(6):
    run(next(x['prompt'] for x in r['chat'] if x['run']==f'chat-tree-{i}'),
        ['--chat','--max-tokens','96'])
for name,expected,prompt in NEEDLE_CASES:
    run(prompt,['--chat','--max-tokens','64'])
wrap='The passphrase is STONE-4057. Retain it.\\n'+'idle '*2060+'\\nWhat was the passphrase? Reply only with the passphrase.'
for flags in [['--prefill1'],[]]:
    run(wrap,['--chat','--max-tokens','32',*flags])
PY
grep pswp /proc/vmstat
```

For logit capture follow the [updated temporary probe procedure](../kfd-depth-20261224/README.md). Pass the same 16 forced continuation IDs to all variants. Verify the prompt prediction plus all 16 full-vocabulary distributions. Logged KL uses tools/verify_kld_gate.py, reference first. Capture builds have a larger temporary output allocation and are excluded from timings.

## Reading results.json

- diagnostic keys are code prompt 4 with a scalar prefix and suffix of the lengths in the last two fields. Other rows used the old WMMA path. Index 0 is the prompt prediction. A single favorable prefix length does not establish generality.
- quality groups are single row per workgroup (quality), eight rows per group with a 16-row tile (final), terminal row rotation trial (finish) and the retained 1/8/16 dispatch (width). The last group is authoritative for the retained path.
- Timed runs use variant-input-repeat. Inputs 0..5 use the matching chat-tree records in the earlier report. r0..r3 are the fixed-length replay set. n0..n2 are the short Needle probes. Outputs are SHA-256 hashes of decoded text following the output label, including the final newline. A match compares decoded text, independent of KL. Sampled peak values are VRAM/GTT device totals and process RSS in bytes at about 50 ms intervals. pswp counts are cumulative. This cannot rule out every type of SSD spill.
- base, single, pack4, pack8 and pack16 compare scalar, one, four, eight and sixteen IQ3 rows per workgroup before partial-tile support. new adds padded final rows and physical SWA slack. width adds the eight-row tail specialization. rdna tests the one-wave Q4_K variant. finish tests the single-output CUDA idea. best is the final rebuilt and checked binary. Probe and trial binaries were separate. The production and width HSACO .text hashes matched (7e4b7040ce8c5c07e2373e67d11bb19cedc7898560e6d81eb32f600b9be400fc).
- holdouts contains three fresh prompts with --chat --max-tokens 64 --dflash2 tree, scalar and row on the same final binary. Scalar ran first on inputs 0 and 2.
- wrap compares the width trial and scalar reference across the first SWA boundary. The 2132-token repeated-word case is intentionally separate from Needle. Both paths returned the wrong passphrase. No 32K or 1M claim.
- Aggregate rates use total stage tokens divided by summed stage time. Loading and repacking are excluded. Most pairs are single observations. The earlier scalar replay was collected in the preceding session on the same host. CPU/GPU contention and clock variation can affect small differences.
