# R20 Lane 08: Sub-Second Physical ABBA Receipt & Invariant Loop

**Target:** `pengin0503/strata-RX7800XT` (`rx7800xt-opt`, RX 7800 XT `gfx1101`, Ubuntu 24.04.5 LTS / ROCm 10.2)  
**Tool:** `tools/r20_fast_ab_receipt_verifier.py` (zero external dependencies, Python 3.10+, `< 5 ms` per verification)

## Purpose

Fast screening loops (`bench_swift_q4lite.py` and `swift_structural_search.py`) can waste hours promoting illusory wins caused by mismatched `--expert-cache-slots`, inactive B-only kernel flags, silent `Delta-KLD > 0` drift, unintended SSD/swap spill, or uncounted host stalls (`decode_wall_ms` vs `round_sum_ms`). This verifier runs immediately after every physical A/B/B/A block and gates promotion with deterministic exit codes.

## Hard Invariants Enforced (`INVALID_RECEIPT`, exit `2`)

| Check | Track A (Exact) | Track B (Structural/Quant) | Failure Code(s) |
| :--- | :--- | :--- | :--- |
| Paired A/B structure | Balanced pairs, `>= min_pairs` (default 2) | Same | `UNBALANCED_ARMS`, `INSUFFICIENT_PAIRS`, `ABBA_ORDER_MISMATCH` |
| `--expert-cache-slots` | Identical non-negative int across all runs | Same | `MISSING_EXPERT_CACHE_SLOTS`, `EXPERT_CACHE_SLOT_MISMATCH` |
| B-only dispatch receipt | `B > 0` and `A == 0` | Same | `MISSING_DISPATCH_RECEIPT`, `CONTAMINATED_BASELINE_RECEIPT` |
| Zero SSD spill & swap | `ssd_spill_bytes == 0` and `swap_bytes == 0` | Same | `SSD_SPILL_DETECTED`, `SWAP_DETECTED` |
| Decode-wall vs round-sum | `|wall - round_sum| / wall <= 5%` | Same | `WALL_ROUND_GAP_EXCEEDED` |
| Prompt token identity | Exact `prompt_token_ids` (or SHA-256) match | Same | `PROMPT_TOKEN_MISMATCH`, `MISSING_PROMPT_TOKENS` |
| Output correctness | Exact `output_token_ids` match & `delta_kld <= 0.0` | `delta_kld <= 0.01` & `needle_score >= 0.95` | `OUTPUT_TOKEN_MISMATCH`, `KLD_DRIFT`, `NEEDLE_BELOW_THRESHOLD` |

## Statistical Verdict & Exit Codes

Once all hard invariants pass, the verifier computes paired `B / A` geometric mean, paired median ratio, sign-consistency (`wins / pairs`), and a zero-dependency exact Mann-Whitney U test (with rank-biserial correlation `r_rb`):

- **`0` — `PROMOTE_CANDIDATE`**: `geomean >= 1.02x`, `median >= 1.02x`, sign-consistent positive (`100%` for `<= 3` pairs, `>= 75%` for `>= 4` pairs), and `r_rb > 0`.
- **`1` — `REJECT_SLOWER`**: `geomean <= 0.99x` (or `median <= 0.99x` with consistent negative signs and `r_rb < 0`).
- **`2` — `INVALID_RECEIPT`**: One or more hard invariants failed; discard measurement and inspect harness/env flags.
- **`3` — `HOLD`**: Valid receipt in the noise band (`0.99x–1.02x`) or mixed signs; collect another ABBA block (`4+` pairs) before deciding.

## Ubuntu Fast Screening Loop Integration

### 1. Gate a Single `bench_swift_q4lite.py` ABBA Run

```bash
python3 tools/r20_fast_ab_receipt_verifier.py \
  /tmp/strata_abba_receipt.json \
  --track A \
  --require-abba-order \
  --json
```

### 2. Gate Multi-File Per-Run Receipts in a Bash Screening Loop

```bash
#!/usr/bin/env bash
set -uo pipefail

python3 tools/r20_fast_ab_receipt_verifier.py \
  runs/A1.json runs/B1.json runs/B2.json runs/A2.json \
  --track A \
  --require-abba-order
rc=$?

case "$rc" in
  0) echo "[GATE] PROMOTE_CANDIDATE -> queue full confirmation ABBA" ;;
  3) echo "[GATE] HOLD -> append 2 more ABBA pairs" ;;
  1) echo "[GATE] REJECT_SLOWER -> prune candidate from search frontier" ;;
  2) echo "[GATE] INVALID_RECEIPT -> abort candidate & inspect telemetry" ; exit 2 ;;
esac
```

### 3. Track B Structural Search (`swift_structural_search.py`)

```bash
python3 tools/r20_fast_ab_receipt_verifier.py \
  /tmp/swift_search_cand07_abba.json \
  --track B \
  --max-kld 0.01 \
  --min-needle 0.95 \
  --max-wall-round-gap 0.05 \
  --json
```

## Minimal Expected Receipt Schema

```json
{
  "track": "A",
  "runs": [
    {
      "run_id": "A1",
      "arm": "A",
      "pair_id": 0,
      "decode_tok_s": 50.1,
      "decode_wall_ms": 2554.9,
      "round_sum_ms": 2530.1,
      "expert_cache_slots": 32,
      "b_only_dispatch_receipts": 0,
      "ssd_spill_bytes": 0,
      "swap_bytes": 0,
      "prompt_token_ids": [1, 42, 108],
      "output_token_ids": [11, 22, 33],
      "delta_kld": 0.0
    }
  ]
}
```

Nested keys (`config.expert_cache_slots`, `timing.decode_wall_ms`, `timing.round_times_ms`, `memory.ssd_spill_bytes`, `quality.delta_kld`, `dispatch_receipts`) and `{"baseline": [...], "candidate": [...]}` payloads are also normalized automatically.

## Verification Self-Test

```bash
python3 -m unittest discover -s tools -p "test_r20_fast_ab_receipt_verifier.py" -v
```
