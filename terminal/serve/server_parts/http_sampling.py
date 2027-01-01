"""HTTP config/sampling validation, model card defaults, history tools, and Track 1-4 request options.

Split from serve/server_parts/http_api.py; re-exported there for 100% symbol compatibility.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import json
import math
import os
import re
from pathlib import Path


SHARED_KEYS = ("reasoning_effort", "reasoning_budget_tokens", "temperature", "top_p", "top_k", "seed", "max_tokens",
               "preserve_thinking", "experimental_speed_projection")
_EFFORT_STD = frozenset(("none", "low", "medium", "high"))
_FLOAT32_MAX = 3.4028234663852886e38
_INT64_MAX = (1 << 63) - 1
_EFFORT_HY4 = _EFFORT_STD | {"max"}


def _is_finite_number(value) -> bool:
    vt = type(value)
    if vt is float:
        return math.isfinite(value)
    if vt is int:
        if value.bit_length() <= 1023:
            return True
        try:
            return math.isfinite(value)
        except OverflowError:  # JSON integers can exceed the floating point range of the engine.
            return False
    if vt is bool or isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # JSON integers can exceed the floating point range of the engine.
        return False


def _is_finite_int(value) -> bool:
    vt = type(value)
    if vt is int:
        return _is_finite_number(value)
    if vt is float:
        return math.isfinite(value) and value.is_integer()
    return _is_finite_number(value) and value == int(value)


def load_shared_settings(path, warn=print, *, hy4: bool = False) -> dict:
    """The Chat settings kept next to a config between starts, read so that one bad key cannot erase the others.

    The strict reader below belongs to POST /settings, where a client is there to be told which key is wrong and can
    fix it.  At start-up nobody is there: the old code called the same strict reader and caught its ValueError with
    `svc.shared = {}`, so a single unknown key - a typo, a key from a newer version, or a setting the server does not
    know - discarded every OTHER setting in the file, `reasoning_effort` included, without a word in the log (#4933).

    So the two failures are told apart here: a file that cannot be read, or is not a JSON object, is still ignored as
    a whole (nothing in it can be trusted); a file that IS an object keeps every key the server understands, and each
    key it does not is named on one line and skipped."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}                   # no file yet: the normal case on a first start, nothing to report
    except (OSError, ValueError) as e:
        warn(f"[strata] the Chat settings in {path} are ignored ({e}); other apps use their own settings")
        return {}
    if not isinstance(doc, dict):
        warn(f"[strata] the Chat settings in {path} are ignored (a JSON object was expected, found "
             f"{type(doc).__name__}); other apps use their own settings")
        return {}
    out = {}
    for key, value in doc.items():
        try:
            out.update(clean_shared_defaults({key: value}, hy4=hy4))
        except ValueError as e:
            warn(f"[strata] one Chat setting in {path} is skipped ({e}); the others still apply")
    return out


def clean_shared_defaults(d, hy4: bool = False) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = _is_finite_number(value)
        if key == "reasoning_effort":
            if hy4 and value == "xhigh":
                value = "max"
            elif hy4 and value == "no_think":
                value = "none"
            if not isinstance(value, str) or value not in (_EFFORT_HY4 if hy4 else _EFFORT_STD):    # Hy4's template also has max
                raise ValueError("reasoning_effort: none, low, medium, high or max" if hy4
                                 else "reasoning_effort: none, low, medium or high")
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "top_k":
            if not _is_finite_int(value) or not 0<=value<=2147483647:
                raise ValueError("top_k: a nonnegative int32 (0: no filter when supported)")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not _is_finite_int(value) or value<=0 or value>(1<<(64 if key=="seed" else 63))-1:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "reasoning_budget_tokens":                 # #123: 0 means no budget, so 0 is allowed here
            if not _is_finite_int(value) or value < 0 or value > _INT64_MAX:
                raise ValueError("reasoning_budget_tokens: a whole number of tokens (0: no budget)")
            value = int(value)
        elif key == "preserve_thinking":
            if not isinstance(value, bool):
                raise ValueError("preserve_thinking: true or false")
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p") else value
    return out


_JOINED_ARG_RE = re.compile(r"^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$")
_FLAG_ONLY_RE = re.compile(r"^--[A-Za-z0-9][A-Za-z0-9-]*$")
_INT_STR_RE = re.compile(r"\s*[+-]?\d+\s*")


def split_joined_args(cfg: dict) -> None:
    """#2267: an engine option written as ONE element of the config's "args" - "--ple-io mmap" or "--ple-io=mmap" - reaches
    the engine as a single argument ("unknown argument: --ple-io mmap"; the usual form is two elements, "--ple-io",
    "mmap").  Recommend, never force: such an element is split into the flag and its value, and said at startup.  Only an
    element that starts with a flag name (--letters-digits-dashes) followed by a space or "=" is touched, and never one
    that sits in the value place of the flag before it."""
    if not isinstance(cfg, dict):
        return
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, changed = [], []
    for a in args:
        m = _JOINED_ARG_RE.match(a) if isinstance(a, str) else None
        prev = out[-1] if out else None
        in_value_place = isinstance(prev, str) and _FLAG_ONLY_RE.match(prev) is not None
        if m is None or in_value_place:
            out.append(a)
            continue
        out += [m.group(1), m.group(2).strip()]
        changed.append(a)
    if changed:
        cfg["args"] = out
        print("[strata] the config's args hold " + ", ".join(repr(c) for c in changed) + " as one element each: split into the "
              'flag and its value (write them as two elements, e.g. "--ple-io", "mmap")', flush=True)


def read_config(path) -> dict:
    """The run config's JSON.  A mistake in it (a missing comma between two args, a trailing comma) is said with its
    place in the file instead of a traceback (#2267: editing "args" by hand is where it happens)."""
    return parse_config_text(Path(path).read_text(encoding="utf-8-sig"), path)   # Notepad adds a BOM


def parse_config_text(text: str, path) -> dict:
    """read_config on text already read (the owner-launched server hashes the bytes it parses, launch attestation)."""
    if not isinstance(text, str) or not text.strip():
        raise SystemExit(f"[strata] {path} is empty (expected a JSON object).")
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"[strata] {path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}. Check the commas "
                         'between the entries of "args" (each option and each value is its own quoted entry, e.g. '
                         '"--ple-io", "mmap",) and that no entry is followed by a comma at the end of a list.') from None
    if not isinstance(doc, dict):
        raise SystemExit(f"[strata] {path} must be a JSON object, not {type(doc).__name__}.")
    return doc


def lift_reasoning_effort_arg(cfg: dict) -> None:
    """#1641: "--reasoning-effort high" in a config's "args" is meant for the thinking level, which is not an engine
    option (the engine stopped at the unknown flag).  It is the config's "reasoning_effort" (none, low, medium or high:
    the level for requests that name none), so the flag is taken out of the engine's arguments and becomes that key
    unless the config already has one; said at startup."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, value, i = [], None, 0
    while i < len(args):
        a = args[i]
        if a == "--reasoning-effort" and i + 1 < len(args):
            value, i = args[i + 1], i + 2
        elif isinstance(a, str) and a.startswith("--reasoning-effort="):
            value, i = a.partition("=")[2], i + 1
        else:
            out.append(a)
            i += 1
    if value is None:
        return
    cfg["args"] = out
    if cfg.get("reasoning_effort") is None:
        cfg["reasoning_effort"] = value
    print("[strata] '--reasoning-effort' in the config's args is not an engine option: taken out of them. The thinking "
          "level is the config's 'reasoning_effort' key (outside 'args'); it is used as " +
          f"{cfg['reasoning_effort']!r}", flush=True)


# #1819: llama.cpp clients call the repetition penalty and its window repeat_penalty / repeat_last_n; they are the
# same settings as repetition_penalty / penalty_last_n (the /props answer already reports them under those names)
SAMPLING_ALIASES = {"repeat_penalty": "repetition_penalty", "repeat_last_n": "penalty_last_n"}


def apply_saved_tuning(cfg: dict, *, say=None) -> dict:
    """The run config with the active saved tuning for its choices put on top (strata_control/presets.py), with no measurement.
    Every start path runs this (the Terminal, `runtime start`, the app's load, a restart of the app, an unload and a load), so the
    tuning is applied every time and never re-measured. A tune's own worker sets STRATA_NO_PRESET so that it measures the
    configuration it was given. Never fails a start: a store that cannot be read means the configuration as it is."""
    if os.environ.get("STRATA_NO_PRESET"):
        return cfg
    say = say or (lambda line: print(line, flush=True))
    try:
        from strata_control import presets as _presets
        out, applied = _presets.overlay(cfg)
        preset_name = (applied.get("preset") or {}).get("name", "?")
        if applied.get("applied"):
            changes = {**(applied.get("args") or {}), **(applied.get("env") or {})}
            note = applied.get("notice") or ""
            say(f"[strata] saved tuning '{preset_name}' applied: "
                f"{' '.join(f'{k} {v}' for k, v in changes.items()) or 'the standard settings (nothing to change)'}"
                f"{'; ' + note if note and 'identical' not in note else ''}")
            for warning in applied.get("warnings") or []:   # #3844: outside the range the tuner tries, kept
                say(f"[strata] warning: {warning}")
            if applied.get("state") == "soft":
                say("[strata] this PC or engine changed since it was saved (" + "; ".join(applied.get("reasons") or []) +
                    "): a short re-check is available (strata presets recheck)")
        elif applied.get("why_not"):
            say(f"[strata] saved tuning '{preset_name}' {applied['why_not']}; re-tune with strata tune auto")
        return out
    except Exception as e:  # noqa: BLE001
        say(f"[strata] saved tuning could not be read ({type(e).__name__}); starting with the configuration as it is")
        return cfg


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty (also written repeat_penalty), frequency_penalty, penalty_last_n (also
    repeat_last_n), seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    raw_sampling = cfg.get("sampling")
    if raw_sampling is not None and not isinstance(raw_sampling, dict):
        raise SystemExit(f"[strata] config sampling: expected a JSON object, not {type(raw_sampling).__name__}")
    block = dict(raw_sampling or {})
    for alias, canon in SAMPLING_ALIASES.items():      # #1819: llama.cpp's names for the same two fields
        if block.get(alias) is not None:
            if block.get(canon) is not None:
                raise SystemExit(f"[strata] config sampling: both {alias!r} and {canon!r} are set; they are the same "
                                 f"setting, keep one")
            block[canon] = block.pop(alias)
    for key, value in block.items():
        if value is None:
            continue
        number = _is_finite_number(value)
        if key == "temperature":
            if not number or value < 0 or float(value) > _FLOAT32_MAX:
                raise SystemExit(f"[strata] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[strata] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[strata] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not _is_finite_int(value) or not 0<=value<=2147483647:
                raise SystemExit(f"[strata] config sampling.top_k={value!r}: expected a nonnegative int32")
            out[key] = int(value)
        elif key in ("presence_penalty", "frequency_penalty"):
            if not number or value < 0 or float(value) > _FLOAT32_MAX:
                raise SystemExit(f"[strata] config sampling.{key}={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0 or float(value) > _FLOAT32_MAX:
                raise SystemExit(f"[strata] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not _is_finite_int(value) or value < -1 or value > _INT64_MAX:
                raise SystemExit(f"[strata] config sampling.penalty_last_n={value!r}: expected -1 (full) or a non-negative integer")
            out[key] = int(value)
        elif key == "seed":
            if not _is_finite_int(value) or value <= 0 or value > (1<<64)-1:
                raise SystemExit(f"[strata] config sampling.seed={value!r}: expected a positive uint64")
            out[key] = int(value)
        elif key == "strata_tune":           # a saved tuning's per-request settings (strata_control/presets.py)
            if not isinstance(value, dict):
                raise SystemExit(f"[strata] config sampling.strata_tune={value!r}: expected an object")
            out[key] = {k: v for k, v in value.items() if k in ("pcie_frac", "spec_min_p", "aux_cpus")}
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"[strata] config sampling.experimental_speed_projection={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        else:
            print(f"[strata] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


SPLIT_KEYS = ("split_fallback", "split_engine_note")


_REQUEST_SAMPLING_FIELDS = (
    ("temperature", False),
    ("top_p", False),
    ("min_p", False),
    ("presence_penalty", False),
    ("frequency_penalty", False),
    ("repetition_penalty", False),
    ("top_k", True),
    ("penalty_last_n", True),
    ("seed", True),
)


def check_request_sampling(req) -> None:
    """A request's invalid sampling field ("temperature": "bad", "top_k": 40.0, "seed": true) is a 400
    that names the field, as the same value is through POST /settings or the run config.  Unchecked, the value
    replaced the configured default in run()'s merge and sampling_keys dropped it, so the reply was greedy.  Only
    types are checked: a number (int or float, never bool) for temperature, top_p, min_p and the three penalties; an
    integer (never bool or float) for top_k, penalty_last_n and seed.  Ranges are negotiated at the native engine (temperature <= 0 is greedy,
    top_k 0 means unfiltered when advertised, a seed <= 0 is unset), and an absent or null field is not checked."""
    if not isinstance(req, dict):
        return
    req_get = req.get
    # #1819: llama.cpp's names; the OpenAI-style field wins when both are sent
    if req_get("repeat_penalty") is not None and req_get("repetition_penalty") is None:
        req["repetition_penalty"] = req["repeat_penalty"]
    for key, integer in _REQUEST_SAMPLING_FIELDS:
        alias = key == "penalty_last_n" and req_get(key) is None
        source = "repeat_last_n" if alias else key
        value = req_get(source)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():      # some clients send numbers as strings: read and used
            try:
                # Preserve exact decimal seed strings instead of rounding through a double.
                if _INT_STR_RE.fullmatch(value):
                    num = int(value)
                elif integer:
                    # An integral decimal/exponent must also be exact, including
                    # fractions that round to an integer when cast to double.
                    decimal = Decimal(value)
                    if not decimal.is_finite() or decimal.adjusted() > 308 or decimal != decimal.to_integral_value():
                        raise ValueError
                    num = int(decimal)
                else:
                    num = float(value)
            except (ValueError, OverflowError, InvalidOperation):
                raise ValueError(f"{source}: {'an integer' if integer else 'a number'}") from None
            value = num
        if not _is_finite_number(value) or (integer and not isinstance(value, int)):
            raise ValueError(f"{source}: {'an integer' if integer else 'a number'}")
        # Seed is unsigned on engines advertising seed_u641. Keep the
        # established negative/unset sentinel semantics on legacy clients,
        # but do not truncate or reject the newly representable positive IDs.
        integer_max = (1 << 64) - 1 if key == "seed" else _INT64_MAX
        if integer and (value < -(1 << 63) or value > integer_max):
            raise ValueError(f"{source}: integer out of range")
        if not integer and abs(float(value)) > _FLOAT32_MAX:
            raise ValueError(f"{source}: float out of range")
        if not alias or value > 0:  # repeat_last_n 0/-1 preserve the default window
            req[key] = value


# the API's model name per model family (the GGUF architecture, "arch" in the config) when the config names none
FAMILY_MODEL_NAMES = {"qwen4exp": "qwen3.8-flash-next", "qwen35moe": "qwen3.6-35b-a3b", "hy4-flash": "hy4-flash", "plamo3": "plamo-3-translate"}


# The sampling each model card recommends ("Best Practices"), used when neither the request, the Chat settings nor the
# run config's `sampling` block says otherwise.  Greedy is only for a request or config that asks for temperature 0.
# min_p 0, repetition_penalty 1 and presence_penalty 0 are the engine's own "off", so they are not listed.
MODEL_CARD_SAMPLING = {
    # Qwen3.8-Flash-Next (and Gyro, the same base model)
    "qwen4exp": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                 "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
    # Qwen3.6-35B-A3B: the general-task sets (the card's precise-coding set is temperature 0.6, presence_penalty 0)
    "qwen35moe": {"thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},
                  "instruct": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}},
    # Hy4-Flash (HY-4-Flash-200B): HuggingFace model card defaults when request/config omits sampling
    "hy4flash": {"thinking": {"temperature": 0.9, "top_p": 1.0},
                 "instruct": {"temperature": 0.9, "top_p": 1.0}},
}
# Inkling-2-Mini (#7092): the model card's own sampling is the generation_config.json of thinkingmachines/Inkling-2-Mini (read 2026-11-25):
# {"do_sample": true, "temperature": 1.0}.  The README names no other sampling value (no top_p, top_k, min_p or penalty), so only the temperature is set here and the
# engine keeps its own top_k 64 / top_p 1.0.  Before, a request that named nothing got the engine's temperature 0 (greedy), which can loop.
MODEL_CARD_SAMPLING.update({arch: {"thinking": {"temperature": 1.0}, "instruct": {"temperature": 1.0}}
                            for arch in ("inkling2_loop", "inkling2", "inkling2_loop_text")})
# Meta Muse-Glimmer 1.5 30B (strata_control/glimmer_family.py SAMPLING_DEFAULTS): temperature 1.0, top_p 0.95, top_k 64.
MODEL_CARD_SAMPLING["muse-glimmer"] = {
    "thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "instruct": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
}
# Preferred Networks PLaMo 3 Translate: greedy deterministic decoding for highest translation fidelity.
MODEL_CARD_SAMPLING["plamo3"] = {
    "thinking": {"temperature": 0.0, "top_p": 1.0, "top_k": 0},
    "instruct": {"temperature": 0.0, "top_p": 1.0, "top_k": 0},
}


# The card's penalties: a greedy request must not get them (see model_card_sampling)
CARD_PENALTIES = ("presence_penalty", "frequency_penalty", "repetition_penalty")
SAMPLING_PARAM_KEYS = (
    "temperature", "top_p", "top_k", "min_p",
    "presence_penalty", "frequency_penalty", "repetition_penalty",
)


def request_asks_sampling(*layers) -> bool:
    """True when any layer explicitly specifies any sampling or penalty parameter."""
    for layer in layers:
        if isinstance(layer, dict):
            for k in SAMPLING_PARAM_KEYS:
                if layer.get(k) is not None:
                    return True
    return False


# #3354: the families whose engine drafts only for a strictly greedy request, so the model card's sampling (Qwen3.6's presence_penalty 1.5)
# switches the MTP drafts off ("drafts accepted 0 of 0").  Flash-Next (qwen4exp: Qwen3.8, Gyro) and Hy4-Flash verify the drafts of sampled
# requests, so for them the card stays the default of a request that names no sampling (#7070: Gyro-S solved far fewer tasks when it ran greedy).
GREEDY_FOR_DRAFTS = frozenset({"qwen35moe"})


def mtp_greedy_default(arch, has_mtp, *layers) -> bool:
    """True when a request that names no sampling should run greedy instead of with the model card's sampling: the engine has an MTP
    drafter, its family drafts only greedy requests (GREEDY_FOR_DRAFTS), and no layer (request, Chat settings, config block) names any."""
    return bool(has_mtp) and arch in GREEDY_FOR_DRAFTS and not request_asks_sampling(*layers)


def model_card_sampling(arch, thinking, greedy=False) -> dict:
    """The model card's sampling for the family `arch` and the thinking state ({} for an unknown or unset family).
    `greedy` (temperature 0 asked for, see asks_greedy): without the card's penalties, so a greedy request stays greedy.
    A penalty makes the engine sample from its logits: the answer is no longer the greedy one, and the MTP drafts
    (greedy requests only) never run - with Qwen3.6's presence_penalty 1.5, 0 drafts on every temperature-0 request."""
    sets = MODEL_CARD_SAMPLING.get(arch) if arch else None
    if sets is None and isinstance(arch, str) and arch:
        norm = arch.strip().lower()
        if norm.endswith("_mix1"):
            sets = MODEL_CARD_SAMPLING.get(norm[:-5])
        if sets is None:
            compact = norm.replace("-", "").replace("_", "")
            sets = MODEL_CARD_SAMPLING.get(compact)
    card = dict(sets["thinking" if thinking else "instruct"]) if sets else {}
    if greedy:
        for k in CARD_PENALTIES:
            card.pop(k, None)
    return card


def asks_greedy(*layers) -> bool:
    """True when greedy is asked for: the first of `layers` (highest precedence first - the request, the shared Chat
    settings, the config's `sampling` block) that sets a temperature sets 0."""
    for layer in layers:
        t = (layer or {}).get("temperature")
        if t is not None:
            return _is_finite_number(t) and float(t) <= 0.0
    return False


def default_model_name(cfg: dict) -> str:
    """The config's "model_name", else its family's name ("arch"), else the local model file stem when present, else Flash-Next's."""
    if cfg.get("model_name"):
        return cfg["model_name"]
    arch = cfg.get("arch")
    if arch in FAMILY_MODEL_NAMES:
        return FAMILY_MODEL_NAMES[arch]
    model_path = cfg.get("model") or cfg.get("mix_model")
    if isinstance(model_path, str) and model_path.strip():
        stem = Path(model_path.strip()).stem
        if stem:
            return stem
    return FAMILY_MODEL_NAMES.get(arch or "qwen4exp", "qwen3.8-flash-next")


_HISTORY_OUTPUT_TYPES = frozenset(("function_call_output", "custom_tool_call_output"))
_HISTORY_CALL_TYPES = frozenset(("function_call", "custom_tool_call"))


def _history_call_names(req) -> list:
    """The tool names a request's own conversation called, in order, on any of the three routes: Chat Completions (an assistant
    message's tool_calls), Anthropic (an assistant message's tool_use blocks) and Responses (function_call / custom_tool_call
    input items, a namespace in front as `namespace.name`).  #6120: a name every call of which the client REFUSED (its result says the tool does not
    exist: `AI_NoSuchToolError: Model tried to call unavailable tool 'edit'`) is not a tool the client has and is left out."""
    calls = []          # (name, call id)
    results = {}        # Keep references; extract result text only for names still in doubt.
    calls_append = calls.append
    messages = req.get("messages")
    if messages:
        for message in messages:
            if not isinstance(message, dict):
                continue
            role, content = message.get("role"), message.get("content")
            if role == "tool":
                results[message.get("tool_call_id")] = content
            elif role == "assistant":
                # Preserve Chat call order ahead of content blocks even for a mixed transcript.
                tcs = message.get("tool_calls")
                if tcs:
                    for call in tcs:
                        if isinstance(call, dict):
                            fn = call.get("function")
                            if isinstance(fn, dict):
                                calls_append((fn.get("name"), call.get("id")))
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "tool_result":
                        results[block.get("tool_use_id")] = block.get("content")
                    elif role == "assistant" and btype == "tool_use":
                        calls_append((block.get("name"), block.get("id")))
    items = req.get("input")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype in _HISTORY_OUTPUT_TYPES:
                results[item.get("call_id")] = item.get("output")
            elif itype in _HISTORY_CALL_TYPES:
                name = item.get("name")
                ns = item.get("namespace")
                if isinstance(name, str) and name and isinstance(ns, str) and ns:
                    name = f"{ns}.{name}"
                calls_append((name, item.get("call_id")))
    if not calls:
        return []
    # Dict insertion order is first mention, even if that first call was refused.
    # A single accepted call is enough; do not re-scan prior names or later tool outputs.
    kept = {}
    for name, call_id in calls:
        if not isinstance(name, str) or not name or kept.get(name):
            continue
        kept[name] = not (call_id is not None and call_id in results and _refusal(_result_text(results[call_id])))
    return [name for name, accepted in kept.items() if accepted]


def _result_text(content) -> str:
    """The text of a tool result in any of the routes' shapes (a string, or a list of text parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text") or "") if isinstance(p, dict) else str(p) for p in content)
    return ""


_REFUSAL = re.compile(r"NoSuchTool|rejected before execution|unavailable tool|unknown tool|no such tool|tool '?[\w.:-]+'? (?:does not exist|is not available|not found)",
                      re.IGNORECASE)


def _refusal(text: str) -> bool:
    """#6120: a tool result in which the client says the tool called does not exist (so the call never ran)."""
    return bool(_REFUSAL.search(text or ""))


def with_history_tools(tools, req) -> list:
    """#4663: an agent's tool set changes between turns (deferred tools, MCP servers, a compacted history), and the model calls a tool it used
    earlier in this conversation that this turn's `tools` no longer lists.  That call came back as raw text with finish_reason "stop", and the
    client took it for prose and stopped.  A name the conversation's own assistant turns called is a tool the client has, so it counts as
    declared (the call comes back as a tool call; the client says what it does with it) - on Chat Completions, Anthropic and Responses.
    Nothing is added when the request declared no tools at all, or for a name that is already declared."""
    if not tools or not isinstance(req, dict):
        return tools
    try:
        history_names = _history_call_names(req)
        if not history_names:
            return tools
        have = {t.get("name") for t in tools if isinstance(t, dict)}
        extra = []
        for name in history_names:
            if isinstance(name, str) and name and name not in have:
                have.add(name)
                extra.append({"name": name, "parameters": {"type": "object", "properties": {}}})
        return [*tools, *extra] if extra else tools
    except Exception:
        return tools



_TRACK14_SAMPLER_PRESETS = ("exact_greedy", "code_json", "ja_chat", "think_reasoning")
_TRACK14_SAMPLER_PRESET_SET = frozenset(_TRACK14_SAMPLER_PRESETS)
from strata_control.rx7800xt_budget import TRACK14_YARN_TARGET_CTXS as _TRACK14_YARN_TARGET_CTXS
_TRACK14_YARN_TARGET_CTX_SET = frozenset(_TRACK14_YARN_TARGET_CTXS)
_TRACK14_BOOL_KEYS = (
    "enable_lossless_sampler",
    "enable_composite_drafter",
    "enable_quality_guards",
    "enable_serve_session",
    "enable_yarn_leansparse",
    "enable_json_grammar_mask",
)
_TRACK14_HARD_LOCKS = (
    ("hc_q8", "Hard lock violation: STRATA_HC_Q8=1 is rejected (must remain 0)."),
    ("kv_fp8", "Hard lock violation: STRATA_KV_FP8=1 is rejected (must remain 0)."),
    ("tree_verify", "Hard lock violation: Tree-Verify is rejected for 30-layer GDN (61.4 MiB state)."),
    ("enable_tree_verify", "Hard lock violation: Tree-Verify is rejected for 30-layer GDN (61.4 MiB state)."),
)


def _parse_sampler_preset(container: dict) -> str | None:
    raw_preset = container.get("sampler_preset") if "sampler_preset" in container else container.get("samplerPreset")
    if raw_preset is None:
        return None
    if not isinstance(raw_preset, str):
        raise ValueError(f"Invalid sampler preset {raw_preset!r}; expected a string.")
    if not raw_preset.strip():
        return None
    preset = raw_preset.strip().lower()
    if preset not in _TRACK14_SAMPLER_PRESET_SET:
        raise ValueError(f"Invalid sampler preset {raw_preset!r}; expected one of {_TRACK14_SAMPLER_PRESETS}.")
    return preset


def apply_rx7800xt_autotune_request_overrides(req: dict, sampling: dict) -> dict:
    """Apply bounded Desktop ``rx7800xtAutoTune`` request hints without overriding explicit caller fields."""
    out = dict(sampling or {})
    if not isinstance(req, dict):
        return out
    hint = req.get("rx7800xtAutoTune")
    if not isinstance(hint, dict):
        return out
    if out.get("temperature") is None and req.get("temperature") is None:
        raw_temp = hint.get("temperature")
        if _is_finite_number(raw_temp):
            out["temperature"] = max(0.0, min(2.0, float(raw_temp)))
    if out.get("sampler_preset") is None and req.get("sampler_preset") is None and req.get("samplerPreset") is None:
        preset = _parse_sampler_preset(hint)
        if preset is not None:
            out["sampler_preset"] = preset
    return out


def extract_mix_track1_4_request_options(req: dict) -> dict:
    """Extract and validate strictly opt-in Track 1-4 options from an HTTP request payload.

    Returns an empty dict when no Track 1-4 options are provided (preserving exact baseline behavior).
    Raises ValueError on hard-lock violations or invalid flag values.
    """
    if not isinstance(req, dict):
        return {}
    if "rx7800xtAutoTune" not in req and "mixTrack14" not in req and "track1_4" not in req:
        return {}

    sources: list[dict] = []
    for key in ("rx7800xtAutoTune", "mixTrack14", "track1_4"):
        val = req.get(key)
        if val is not None:
            if not isinstance(val, dict):
                if key != "rx7800xtAutoTune":
                    raise ValueError(f"{key} must be an object when provided.")
                continue
            sources.append(val)

    if not sources:
        return {}

    # Wave s11p56 P0: enforce hard-locks on every source dict BEFORE merging so later dicts cannot overwrite violations.
    for src_dict in sources:
        for lock_key, msg in _TRACK14_HARD_LOCKS:
            if lock_key in src_dict and src_dict[lock_key] is not None:
                raw_lock = src_dict[lock_key]
                if not isinstance(raw_lock, bool):
                    raise ValueError(f"{lock_key} must be a boolean.")
                if raw_lock:
                    raise ValueError(msg)
        if "drive_temp" in src_dict and src_dict["drive_temp"] is not None:
            if str(src_dict["drive_temp"]).strip():
                raise ValueError("Hard lock violation: STRATA_DRIVE_TEMP must be unset/empty (strict 0-SSD on mix-s).")

    merged = sources[0] if len(sources) == 1 else {}
    if len(sources) > 1:
        for src_dict in sources:
            merged.update(src_dict)

    out: dict = {}
    for bkey in _TRACK14_BOOL_KEYS:
        if bkey in merged and merged[bkey] is not None:
            val = merged[bkey]
            if not isinstance(val, bool):
                raise ValueError(f"{bkey} must be a boolean.")
            if val:
                out[bkey] = True

    preset = _parse_sampler_preset(merged)
    if preset is not None:
        out["sampler_preset"] = preset

    raw_ctx = merged.get("yarn_target_ctx") if "yarn_target_ctx" in merged else merged.get("yarnTargetCtx")
    if raw_ctx is not None:
        from strata_control.rx7800xt_budget import validate_yarn_target_ctx
        out["yarn_target_ctx"] = validate_yarn_target_ctx(raw_ctx)

    raw_adapters = merged.get("lora_adapters") if "lora_adapters" in merged else merged.get("loraAdapters")
    if raw_adapters is not None:
        if isinstance(raw_adapters, str):
            adapters = [a.strip() for a in raw_adapters.split(",") if a.strip()]
        elif isinstance(raw_adapters, (list, tuple)):
            adapters = [str(a).strip() for a in raw_adapters if a is not None and str(a).strip()]
        else:
            raise ValueError("lora_adapters must be a comma-separated string or list of names.")
        has_lpf = False
        has_os = False
        for a in adapters:
            al = a.lower()
            if "lpfchan" in al:
                has_lpf = True
            if "os-software" in al:
                has_os = True
            if has_lpf and has_os:
                raise ValueError("Hard lock violation: LoRA stacking of LPFchan + OS-Software is forbidden.")
        if adapters:
            out["lora_adapters"] = adapters

    return out
