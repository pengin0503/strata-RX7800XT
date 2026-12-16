"""strata-mix launch preparation, ROCm LD_LIBRARY_PATH, Track 1-4 env, and ByteTokenizer.

Split from serve/server_parts/engines.py; re-exported there for 100% symbol compatibility.
"""
from __future__ import annotations

import math
import os
import re
import sys


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    ALWAYS = ()                                     # specials matched without parse_special (type 4, as <think>)

    @property
    def max_special_len(self):
        return max(len(s) for s in self.SPECIALS)

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=()):
        return self.encode_marked(text, parse_special, plain)[0]

    def encode_marked(self, text, parse_special=False, plain=()):
        """encode() and its resume points (after each special), as strata_tokenizer's for PromptEncoder."""
        specials = [(k, s) for k, s in enumerate(self.SPECIALS) if s and (parse_special or s in self.ALWAYS)]
        if not specials:
            return list(text.encode("utf-8")), []
        starts = re.compile("[" + re.escape("".join(dict.fromkeys(s[0] for _, s in specials))) + "]")
        out, marks, i = [], [], 0
        while (m := starts.search(text, i)) is not None:
            pos = m.start()
            if pos > i:
                out.extend(text[i:pos].encode("utf-8"))
            for k, s in specials:
                if text.startswith(s, pos) and not any(a <= pos < b for a, b in plain):
                    out.append(256 + k)
                    i = pos + len(s)
                    marks.append((i, len(out)))
                    break
            else:
                # A suppressed or partial match can overlap another one.
                i = pos + 1
                out.extend(text[pos:i].encode("utf-8"))
        if i < len(text):
            out.extend(text[i:].encode("utf-8"))
        return out, marks

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            if t < 256:
                raw.append(t)
            else:
                raw.extend(self.SPECIALS[t - 256].encode())
        return raw.decode("utf-8", errors=errors)


def is_mix_serve_config(cfg: dict, exe: str | None = None) -> bool:
    """Return True when the run config targets ``strata-mix`` (any MIX1 v1 ``*_mix1`` arch or binary)."""
    if not isinstance(cfg, dict):
        return False
    arch = str(cfg.get("arch") or "").strip().lower()
    if arch == "qwen4exp_mix1" or arch.endswith("_mix1") or cfg.get("engine_kind") == "strata-mix":
        return True
    candidate = str(exe or cfg.get("exe") or "")
    return os.path.basename(candidate).lower().startswith("strata-mix")


def prepare_mix_serve_launch(
    cfg: dict,
    exe: str,
    base_env: dict | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Build sanitized ``strata-mix --serve`` args (without leading binary/--serve) and env."""
    from serve import mix_serve_adapter

    model_path = str(cfg.get("model") or cfg.get("mix_model") or "")
    ple_path = str(cfg.get("ple") or cfg.get("ple_path") or "")
    raw_ctx = cfg.get("n_ctx") or cfg.get("ctx") or cfg.get("max_context") or 32768
    n_ctx = 32768 if isinstance(raw_ctx, bool) else int(raw_ctx)
    kv_format = str(cfg.get("kv_format") or cfg.get("kv") or "auto")
    os_profile = str(
        cfg.get("os_profile")
        or ("win11-wddm" if sys.platform == "win32" else "linux-headless")
    )
    frspec_profile = str(cfg.get("frspec_profile") or "default")
    sampling = cfg.get("sampling") if isinstance(cfg.get("sampling"), dict) else {}
    raw_temp = sampling.get("temperature", cfg.get("temperature", 0.6))
    if isinstance(raw_temp, bool) or raw_temp is None:
        temperature = 0.6
    else:
        try:
            temperature = float(raw_temp)
            if not math.isfinite(temperature) or temperature < 0.0:
                temperature = 0.6
        except (TypeError, ValueError):
            temperature = 0.6
    default_chunk = (
        4096
        if mix_serve_adapter.normalize_os_profile(os_profile) in ("linux-headless", "linux-display")
        else 2048
    )
    raw_chunk = cfg.get("prefill_chunk")
    requested_chunk = default_chunk if (raw_chunk is None or isinstance(raw_chunk, bool) or raw_chunk == 0) else int(raw_chunk)
    raw_hip_graph = cfg.get("use_hip_graph")
    use_hip_graph = (sys.platform != "win32") if raw_hip_graph is None else bool(raw_hip_graph)

    plan = mix_serve_adapter.build_mix_serve_plan(
        binary_path=exe,
        model_path=model_path,
        ple_path=ple_path,
        n_ctx=n_ctx,
        kv_format=kv_format,
        os_profile=os_profile,
        frspec_profile=frspec_profile,
        temperature=temperature,
        enable_mtp_rejection_sampling=bool(cfg.get("mtp_rejection_sampling", True)),
        requested_prefill_chunk=requested_chunk,
        use_hip_graph=use_hip_graph,
        base_env=base_env,
    )
    # StrataEngine prepends `[exe, "--serve", *args]`, so strip the leading binary and "--serve".
    args = [a for a in plan.argv[1:] if a != "--serve"]
    env = dict(plan.env)
    for k in plan.unset_env:
        env.pop(k, None)
    env = apply_mix_track1_4_env(cfg, env)
    env = ensure_rocm_ld_library_path(env, exe=exe)
    return args, env


TRACK14_BOOL_FLAG_MAP: dict[str, str] = {
    "enable_lossless_sampler": "STRATA_MIX_ENABLE_LOSSLESS_SAMPLER",
    "enable_composite_drafter": "STRATA_MIX_ENABLE_COMPOSITE_DRAFTER",
    "enable_quality_guards": "STRATA_MIX_ENABLE_QUALITY_GUARDS",
    "enable_serve_session": "STRATA_MIX_ENABLE_SERVE_SESSION",
    "enable_yarn_leansparse": "STRATA_MIX_ENABLE_YARN_LEANSPARSE",
    "enable_json_grammar_mask": "STRATA_MIX_ENABLE_JSON_MASK",
    "enable_json_mask": "STRATA_MIX_ENABLE_JSON_MASK",
}
TRACK14_SAMPLER_PRESETS: tuple[str, ...] = (
    "exact_greedy",
    "code_json",
    "ja_chat",
    "think_reasoning",
)
TRACK14_YARN_TARGET_CTXS: tuple[int, ...] = (262144, 524288, 1048576)


def _parse_track14_bool(raw: object, key: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("", "0", "false", "off", "no"):
            return False
        if low in ("1", "true", "on", "yes"):
            return True
    raise ValueError(f"Invalid boolean value for {key}: {raw!r}.")


def _has_lpfchan_os_software_conflict(adapters: list[str]) -> bool:
    has_lpfchan = any("lpfchan" in a.lower() for a in adapters)
    has_os_software = any("os-software" in a.lower() for a in adapters)
    return has_lpfchan and has_os_software


def _validate_sampler_preset(raw: object) -> str:
    preset = str(raw).strip().lower()
    if preset not in TRACK14_SAMPLER_PRESETS:
        raise ValueError(
            f"Invalid sampler preset {raw!r}; expected one of {TRACK14_SAMPLER_PRESETS}."
        )
    return preset


def _validate_yarn_ctx(raw: object) -> int:
    if isinstance(raw, bool):
        raise ValueError("Invalid YaRN target context: boolean is not allowed.")
    if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
        raise ValueError(
            f"Invalid YaRN target context {raw!r}; expected 262144, 524288, or 1048576."
        )
    try:
        ctx_val = int(raw.strip() if isinstance(raw, str) else raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Invalid YaRN target context {raw!r}; expected 262144, 524288, or 1048576."
        ) from exc
    if ctx_val not in TRACK14_YARN_TARGET_CTXS:
        raise ValueError(
            f"Invalid YaRN target context {raw!r}; expected 262144, 524288, or 1048576."
        )
    return ctx_val


def _validate_lora_adapters(raw: object) -> list[str]:
    if isinstance(raw, str):
        adapters = [a.strip() for a in raw.split(",") if a.strip()]
    elif isinstance(raw, (list, tuple)):
        adapters = [str(a).strip() for a in raw if str(a).strip()]
    else:
        raise ValueError("lora_adapters must be a comma-separated string or list of names.")
    if _has_lpfchan_os_software_conflict(adapters):
        raise ValueError(
            "Hard lock violation: LoRA stacking of LPFchan + OS-Software is forbidden."
        )
    if len(adapters) > 1:
        raise ValueError(
            "Hard lock violation: single-LoRA invariant violated (at most 1 adapter allowed)."
        )
    return adapters


def apply_mix_track1_4_env(cfg: dict, env: dict[str, str]) -> dict[str, str]:
    """Validate Track 1-4 invariants and pass through strictly opt-in Track 1-4 flags."""
    out = dict(env)
    cfg = cfg if isinstance(cfg, dict) else {}

    raw_track = cfg.get("track1_4") if "track1_4" in cfg else cfg.get("mix_track1_4")
    if raw_track is not None and not isinstance(raw_track, dict):
        raise ValueError("track1_4 config section must be a dict when provided.")
    track_cfg: dict = raw_track or {}

    def _lookup(*keys: str) -> tuple[bool, object]:
        for source in (track_cfg, cfg):
            for k in keys:
                if k in source:
                    return True, source[k]
        return False, None

    # 1. Hard-lock rejections for explicit config requests.
    for keys, env_name, msg in (
        (("hc_q8", "hc_q8_requested"), "STRATA_HC_Q8",
         "Hard lock violation: STRATA_HC_Q8=1 is rejected (must remain 0)."),
        (("kv_fp8", "kv_fp8_requested"), "STRATA_KV_FP8",
         "Hard lock violation: STRATA_KV_FP8=1 is rejected (must remain 0)."),
        (("tree_verify", "tree_verify_requested", "enable_tree_verify"), "STRATA_MIX_TREE_VERIFY",
         "Hard lock violation: Tree-Verify is rejected for 30-layer GDN (61.4 MiB state)."),
    ):
        found, val = _lookup(*keys)
        if found and _parse_track14_bool(val, env_name):
            raise ValueError(msg)

    found, val = _lookup("drive_temp", "drive_temp_path")
    if found and val is not None and str(val).strip():
        raise ValueError("Hard lock violation: STRATA_DRIVE_TEMP must be unset/empty (strict 0-SSD on mix-s).")

    # 2. Validate any Track 1-4 environment variables already present in base_env.
    for env_name, msg in (
        ("STRATA_HC_Q8", "Hard lock violation: STRATA_HC_Q8=1 is rejected (must remain 0)."),
        ("STRATA_KV_FP8", "Hard lock violation: STRATA_KV_FP8=1 is rejected (must remain 0)."),
        ("STRATA_MIX_TREE_VERIFY", "Hard lock violation: STRATA_MIX_TREE_VERIFY=1 is rejected."),
    ):
        if env_name in out and _parse_track14_bool(out[env_name], env_name):
            raise ValueError(msg)
    if out.get("STRATA_DRIVE_TEMP") is not None and str(out.get("STRATA_DRIVE_TEMP")).strip():
        raise ValueError("Hard lock violation: STRATA_DRIVE_TEMP must be unset/empty (strict 0-SSD on mix-s).")

    for env_key in set(TRACK14_BOOL_FLAG_MAP.values()):
        if env_key in out:
            _parse_track14_bool(out[env_key], env_key)

    if out.get("STRATA_MIX_SAMPLER_PRESET", "").strip():
        out["STRATA_MIX_SAMPLER_PRESET"] = _validate_sampler_preset(out["STRATA_MIX_SAMPLER_PRESET"])
    if out.get("STRATA_MIX_YARN_TARGET_CTX", "").strip():
        _validate_yarn_ctx(out["STRATA_MIX_YARN_TARGET_CTX"].strip())
    if out.get("STRATA_LORA_ADAPTERS", "").strip():
        _validate_lora_adapters(out["STRATA_LORA_ADAPTERS"])

    # 3. Opt-in Track 1-4 feature flags (default OFF: leave env untouched unless enabled).
    for cfg_key, env_key in TRACK14_BOOL_FLAG_MAP.items():
        found, raw_bool = _lookup(cfg_key)
        if not found or raw_bool is None:
            continue
        if _parse_track14_bool(raw_bool, cfg_key):
            out[env_key] = "1"
        elif env_key in out:
            out[env_key] = "0"

    found, raw_preset = _lookup("sampler_preset")
    if found and raw_preset is not None and str(raw_preset).strip():
        out["STRATA_MIX_SAMPLER_PRESET"] = _validate_sampler_preset(raw_preset)

    found, raw_yarn_ctx = _lookup("yarn_target_ctx")
    if found and raw_yarn_ctx is not None:
        out["STRATA_MIX_YARN_TARGET_CTX"] = str(_validate_yarn_ctx(raw_yarn_ctx))

    found, raw_adapters = _lookup("lora_adapters")
    if found and raw_adapters is not None:
        adapters = _validate_lora_adapters(raw_adapters)
        if adapters:
            out["STRATA_LORA_ADAPTERS"] = ",".join(adapters)

    return out


def matching_tokens(a, b, limit: int, block: int = 4096) -> int:
    """Exact common ID prefix for checkpoints, pinning and RESUME.

    A bounded slice enters the native list/tuple equality loop. At most
    one differing block needs scalar checks, even for mixed types.
    """
    n = min(limit, len(a), len(b))
    if n <= 0 or a is b:
        return n
    if a[0] != b[0]:
        return 0
    if n == len(a) == len(b) and a == b:
        return n
    for start in range(0, n, block):
        end = min(start + block, n)
        left, right = a[start:end], b[start:end]
        if type(left) is not type(right):
            left, right = list(left), list(right)
        if left != right:
            for i in range(start, end):
                if a[i] != b[i]:
                    return i
    return n


def validate_resume_prefix_extension(
    prev_tokens: list[int] | tuple[int, ...] | None,
    prompt_tokens: list[int] | tuple[int, ...] | None,
    reported_reused: int,
) -> int:
    """Enforce strict prefix-extension check for ``RESUME n`` before trusting reused count."""
    if isinstance(reported_reused, bool) or reported_reused <= 0 or not prev_tokens or not prompt_tokens:
        return 0
    if reported_reused > len(prev_tokens) or reported_reused > len(prompt_tokens):
        return 0
    if matching_tokens(prompt_tokens, prev_tokens, reported_reused) != reported_reused:
        return 0
    return int(reported_reused)


def ensure_rocm_ld_library_path(env: dict[str, str], exe: str | None = None) -> dict[str, str]:
    """Ensure Linux ROCm ``$ROCM_PATH/lib`` (or ``/opt/rocm/lib``) is present in ``LD_LIBRARY_PATH``."""
    out = dict(env)
    if not sys.platform.startswith("linux"):
        return out
    rocm_path = (out.get("ROCM_PATH") or os.environ.get("ROCM_PATH") or "").strip()
    candidates: list[str] = []
    if rocm_path and ":" not in rocm_path and "\0" not in rocm_path and os.path.isabs(rocm_path):
        candidates.append(os.path.join(rocm_path, "lib"))
        lib64 = os.path.join(rocm_path, "lib64")
        if os.path.isdir(lib64):
            candidates.append(lib64)
    elif os.path.isdir("/opt/rocm/lib"):
        candidates.append("/opt/rocm/lib")
        if os.path.isdir("/opt/rocm/lib64"):
            candidates.append("/opt/rocm/lib64")
    if exe:
        exe_dir = os.path.dirname(os.path.abspath(exe)) if os.path.sep in exe else ""
        if exe_dir and os.path.isdir(exe_dir):
            candidates.append(exe_dir)
    if not candidates:
        return out
    existing = [p for p in out.get("LD_LIBRARY_PATH", "").split(":") if p]
    merged: list[str] = []
    for p in [*candidates, *existing]:
        if p and p not in merged:
            merged.append(p)
    out["LD_LIBRARY_PATH"] = ":".join(merged)
    return out
