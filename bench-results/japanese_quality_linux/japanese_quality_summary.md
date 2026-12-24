# Japanese + Coding Dual-Use Quality Benchmark Summary

- **Timestamp (UTC)**: `2026-12-12T09:53:57.637020+00:00`
- **Server URL**: `http://127.0.0.1:8080/v1`
- **Model**: `qwen4-35b-a3b`
- **Hardware**: AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM)
- **OS / Stack**: Ubuntu 24.04.5 LTS + ROCm 10.2.0
- **Target Stack**: Qwen4-35B-A3B (IQ3_XXS + Q5_1 PLE + output-head-ja-cond-a20-q6_k.gguf)
- **Sampling**: `temperature=0.6`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`
- **Overall Verdict**: **FAIL** (0/6 prompts passed)
- **Total Leakage Counts**: Simplified Chinese=`0`, Cyrillic=`0`, Hangul=`0`
- **MTP Draft Acceptance (`timings.draft_n_accepted / timings.draft_n`)**: not reported by server

## Per-Prompt Results

| Prompt ID | Category | Status | SC Leak | Cyrillic | Hangul | Kana Ratio | Code OK | MTP Accept | Latency (s) | tok/s |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_ja_tech_explain` | `japanese_prose` | **ERROR** | - | - | - | - | No | - | - | - |
| `02_ja_business_email` | `japanese_business` | **ERROR** | - | - | - | - | No | - | - | - |
| `03_code_cpp_rust_bugfix` | `coding_bugfix` | **ERROR** | - | - | - | - | No | - | - | - |
| `04_code_python_ja_comments` | `coding_python` | **ERROR** | - | - | - | - | No | - | - | - |
| `05_ja_json_summary` | `structured_json` | **ERROR** | - | - | - | - | No | - | - | - |
| `06_ja_multilingual_trap` | `multilingual_trap` | **ERROR** | - | - | - | - | No | - | - | - |

