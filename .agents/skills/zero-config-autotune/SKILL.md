---
name: zero-config-autotune
description: Automatically tune temperature, dynamic 0-SSD context size, prompt-length-adaptive batch size, acceptance-rate-adaptive MTP drafter n, and min-p/top-p/repeat-penalty via tools/strata_zero_config_autotuner.py.
---

# Zero-Config Auto-Tuner ("おまかせ / Auto" Inference Mode)

Use this skill when configuring Strata's automatic inference tuning so users never need to manually adjust `temperature`, `n_ctx`, `n_batch`, `draft_n`, or `min_p`/`top_p`/`repeat_penalty`.

## Five Automatic Pillars

1. **Content-Adaptive `temperature`**: Zero-latency intent classification (`code_math`, `translation`, `factual_qa`, `reasoning_analysis`, `general_chat`, `creative_roleplay`).
2. **Dynamic Context Size (`n_ctx`)**: Starts compact (`8K`) and grows in 0-SSD-safe tiers (`8K → 32K → 64K → 96K → 192K → 256K`) capped by Ubuntu 24.04.5 LTS VRAM (`15872 MiB` RX 7800 XT headless default / `15360 MiB` display fallback; up to `28 GB` combined when `--gpu2` RTX 3060 12 GB `sm_86` hetero relay is active, with `ΔKLD <= 0.005` / hard cap `0.006`).
3. **Prompt-Length-Adaptive Batch (`n_batch` / `n_ubatch`)**: Scales from `512/256` (short) to `4096/1024` (long prefill) for RX 7800 XT 64 MiB MALL efficiency.
4. **Acceptance-Rate-Adaptive Drafter `n` (MTP)**: Scales `draft_n` (`0..6`) dynamically from EWMA acceptance rate `alpha`, auto-pausing below `0.25`.
5. **Zero-Jargon Sampling (`min_p`, `top_p`, `repeat_penalty`)**: Automatically paired per intent without exposing complex sampler math.

## Usage

```bash
python3 tools/strata_zero_config_autotuner.py \
  --prompt "Pythonで非同期キャッシュを実装して" \
  --prompt-tokens 4096 \
  --conversation-tokens 16000 \
  --accept-rate 0.85 \
  --os-profile linux-headless \
  --format markdown
```

See `docs/STRATA_ZERO_CONFIG_AUTOTUNER_SPEC.md` for Desktop UI and server integration guidelines.
