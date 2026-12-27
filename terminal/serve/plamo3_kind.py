"""Serve-layer adapter for PLaMo 3 Translate (arch 'plamo3')."""
from __future__ import annotations

ARCH = "plamo3"
END_TEXTS = ("<|plamo:tag|>", "<|plamo:bos|>")
MODEL_IDS = (
    "plamo3",
    "plamo-3-translate",
    "plamo-3-translate-0.8b",
    "plamo-3-translate-2b",
    "plamo-3-translate-8b",
    "plamo-3-translate-31b",
)


def is_plamo3(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    arch = str(cfg.get("arch") or cfg.get("architecture") or "").strip().lower()
    if arch == ARCH:
        return True
    fam = str(cfg.get("family") or cfg.get("base_family") or "").strip().lower()
    return fam in ("plamo3", "plamo3-translate")


def end_ids(tokenizer) -> set[int]:
    ids: set[int] = set()
    for marker in END_TEXTS:
        got = tokenizer.encode(marker, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    eos = (getattr(tokenizer, "special_ids", None) or {}).get("eos")
    if eos is not None:
        ids.add(int(eos))
    return ids


def format_pfml3_chat(messages: list[dict], *, target_lang: str | None = None,
                      source_lang: str | None = None, ja_form: str | None = None) -> str:
    """Format standard OpenAI chat messages into canonical PLaMo 3 Translate PFML3."""
    parts = ["<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation"]
    system_texts = [str(m.get("content") or "").strip() for m in messages if m.get("role") == "system"]
    context = "\n".join(t for t in system_texts if t)
    if context:
        parts.append(f"<|plamo:tag|>context<|plamo:msg|>{context}")

    turns = [m for m in messages if m.get("role") in ("user", "assistant")]
    if not turns:
        return "".join(parts)

    def _lang_kv(lang: str | None) -> str:
        return f"<|plamo:key|>lang<|plamo:val|>{lang}" if lang else ""

    for msg in turns[:-1]:
        text = str(msg.get("content") or "")
        if msg.get("role") == "user":
            parts.append(f"<|plamo:tag|>input{_lang_kv(source_lang)}<|plamo:msg|>{text}")
        else:
            parts.append(f"<|plamo:tag|>output{_lang_kv(target_lang)}<|plamo:msg|>{text}")

    last_text = str(turns[-1].get("content") or "")
    parts.append(f"<|plamo:tag|>input{_lang_kv(source_lang)}<|plamo:msg|>{last_text}")
    out_meta = _lang_kv(target_lang)
    if target_lang == "ja" and ja_form in ("polite", "plain"):
        out_meta += f"<|plamo:key|>form<|plamo:val|>{ja_form}"
    parts.append(f"<|plamo:tag|>output{out_meta}<|plamo:msg|>")
    return "".join(parts)
