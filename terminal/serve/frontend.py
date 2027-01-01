"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    the template's XML form (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`),
    never emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import io
import json
import unicodedata
import math
import logging
import os
import re
import sys
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2 import nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

LOGGER = logging.getLogger(__name__)


from strata_control.json_helpers import (
    reject_json_constant as _reject_json_constant,
    strict_json_loads as _json_loads,
)

_JSON_UTF8_ENCODER = json.JSONEncoder(ensure_ascii=False)


# ------------------------------------------------------------------------------------------------ template
class _GenerationExtension(jinja2.ext.Extension):
    """No-op Jinja2 `{% generation %}...{% endgeneration %}` tag used by HuggingFace chat templates (e.g. Inkling-2-Mini)."""
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the request's messages (e.g. "No user query found in messages."): a ValueError, so the
    client gets a 400 with the template's message instead of a dropped connection (#365)."""


def _static_generation_suffix(ast):
    """Recognize only a final literal prompt branch, independent of the history."""
    if not ast.body:
        return None
    branch = ast.body[-1]
    if (not isinstance(branch, nodes.If) or branch.else_ or branch.elif_
            or not isinstance(branch.test, nodes.Name) or branch.test.name != "add_generation_prompt"
            or not branch.body or not isinstance(branch.body[-1], nodes.If)):
        return None
    if any((n is not branch.test and n.name == "add_generation_prompt")
           or (n.name == "enable_thinking" and n.ctx != "load")
           or n.name in ("self", "super") for n in ast.find_all(nodes.Name)):
        return None
    # An imported/inherited template may read otherwise invisible context.
    if next(ast.find_all((nodes.Include, nodes.Import, nodes.FromImport, nodes.Extends,
                          nodes.ContextReference, nodes.DerivedContextReference, nodes.EvalContextModifier)), None) is not None:
        return None
    mode = branch.body[-1]
    if mode.elif_ or not isinstance(mode.test, nodes.And):
        return None
    for condition, expected in ((mode.test.left, "defined"), (mode.test.right, "false")):
        if (not isinstance(condition, nodes.Test) or condition.name != expected or condition.args
                or condition.kwargs or condition.dyn_args is not None or condition.dyn_kwargs is not None
                or not isinstance(condition.node, nodes.Name) or condition.node.name != "enable_thinking"):
            return None

    def literal(body):
        parts = []
        for output in body:
            if not isinstance(output, nodes.Output):
                return None
            for value in output.nodes:
                if isinstance(value, nodes.TemplateData):
                    parts.append(value.data)
                elif isinstance(value, nodes.Const) and isinstance(value.value, str):
                    parts.append(value.value)
                else:
                    return None
        return "".join(parts)

    head, off, on = literal(branch.body[:-1]), literal(mode.body), literal(mode.else_)
    if head is None or off is None or on is None:
        return None
    return head + on, head + off


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols", _GenerationExtension])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = Path(path).read_text(encoding="utf-8", errors="replace")
        self._is_hy4 = "<tool_calls{}>" in self.source or "<\uff5creasoning_mode" in self.source
        self._is_inkling2 = "<|content_invoke_tool_json|>" in self.source or "tool_declare<|content_xml|>" in self.source
        self._dialect_mod = None
        ast = env.parse(self.source)
        self._generation_suffix = _static_generation_suffix(ast)
        self.template = env.from_string(ast)
        self.caps = self._detect_caps()

    def generation_suffix(self, kwargs: dict) -> str | None:
        tails = self._generation_suffix
        return None if tails is None else tails[kwargs.get("enable_thinking") is False]

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        # Do not use completed empty assistant turns as examples for the next reply. Keep the final message.
        # (#843.  STRATA_KEEP_EMPTY_TURNS=1 renders them as before.)
        if len(messages) > 1 and os.environ.get("STRATA_KEEP_EMPTY_TURNS") != "1":
            retained = None
            for i in range(len(messages) - 1):
                m = messages[i]
                omit = False
                if isinstance(m, dict) and m.get("role") == "assistant":
                    content = m.get("content")
                    text = _text_of(content)
                    omit = (not text or text.isspace()) and not _has_image(content) and not m.get("tool_calls")
                if omit:
                    if retained is None:
                        retained = list(messages[:i])
                elif retained is not None:
                    retained.append(m)
            if retained is not None:
                retained.append(messages[-1])
                messages = retained
        if self._is_hy4 and kwargs:
            mod = self._dialect_mod
            if mod is None:
                from serve import hy4_dialect as mod
                self._dialect_mod = mod
            kwargs = mod.template_kwargs(kwargs)
        elif self._is_inkling2:
            mod = self._dialect_mod
            if mod is None:
                from serve import inkling_dialect as mod
                self._dialect_mod = mod
            messages = mod.prepare_messages(messages)
            kwargs = mod.template_kwargs(kwargs)
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)

    def uses_qwen4_effort(self) -> bool:
        """Detect the Qwen4 dialect (high is the default and distinct from xhigh).
        Some fine-tunes export an older template with the same tokenizer.
        """
        probe = [{"role": "user", "content": "hello"}]
        try:
            default = self.render(probe)
            high = self.render(probe, reasoning_effort="high")
            xhigh = self.render(probe, reasoning_effort="xhigh")
        except Exception as exc:                         # an optional capability hint, never a launch failure
            LOGGER.debug("Qwen4 effort probe failed: %s", exc, exc_info=True)
            return False
        if default != high or high == xhigh:
            return False
        try:
            self.render(probe, reasoning_effort="medium")
        except TemplateRequestError:                     # explicitly refused, not a rendering/fixture error
            return True
        except Exception as exc:
            LOGGER.debug("Qwen4 medium effort probe failed: %s", exc, exc_info=True)
        return False

    def _detect_caps(self) -> dict[str, bool]:
        """llama.cpp's capability names, checked at load time against this template and Strata's tool-call format.
        These are rendering hints, not a guarantee that the model will follow a request."""
        def render(messages, tools=None):
            try:
                return self.render(messages, tools=tools)
            except Exception as exc:                # noqa: BLE001 - a hint only: never stop the server for a probe
                # A template may reject a role or feature (a custom one may fail in any way): the feature is off,
                # discovery still answers for the others, and the start-up goes on.
                LOGGER.debug("chat template capability probe failed: %s", exc, exc_info=True)
                return ""

        user = {"role": "user", "content": "strata_caps_user"}
        tools = [{"name": f"strata_caps_call_{i}", "description": "strata_caps_description",
                  "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}
                 for i in range(2)]
        tool_prompt = render([user], tools)

        def calls_supported(count):
            calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}}
                     for i in range(count)]
            messages = [user, {"role": "assistant", "content": "",
                               "tool_calls": [{"function": call} for call in calls]}]
            replies = [f"strata_caps_result_{i}" for i in range(count)]
            messages += [{"role": "tool", "content": reply} for reply in replies] + [user]
            prompt = render(messages, tools)
            # Instructions include example XML and literal tag names, which are not model output. Parse only
            # complete calls to our probe functions, using the same body parser as OutputParser.
            bodies = _CAPS_CALL_RE.findall(prompt)
            try:
                parsed = [parse_tool_call(body) for body in bodies]
            except ValueError:
                return False
            return [{"name": call.name, "arguments": call.arguments} for call in parsed] == calls \
                and all(reply in prompt for reply in replies)

        history = [user, {"role": "assistant", "content": "strata_caps_answer",
                          "reasoning_content": "strata_caps_reasoning"}, user]
        if "<|content_invoke_tool_json|>" in self.source or "tool_declare<|content_xml|>" in self.source:
            def inkling_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "name": f"strata_caps_call_{i}", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f"<|message_model|>strata_caps_call_{i}<|content_invoke_tool_json|>" in prompt
                           and f"strata_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "tool_declare<|content_xml|>")),
                    "supports_tool_calls": inkling_calls(1),
                    "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": inkling_calls(2),
                    "supports_preserve_reasoning": False}
        if "<tool_calls{}>" in self.source:      # Hy4-Flash (serve/hy4_dialect.py): its own spelling of the same capabilities
            def hy4_calls(count):
                calls = [{"name": f"strata_caps_call_{i}", "arguments": {"arg": f"strata_caps_arg_{i}"}} for i in range(count)]
                messages = [user, {"role": "assistant", "content": "", "tool_calls": [{"function": call} for call in calls]}]
                messages += [{"role": "tool", "content": f"strata_caps_result_{i}"} for i in range(count)] + [user]
                prompt = render(messages, tools)
                return all(f"<tool_call:opensource>strata_caps_call_{i}<arg_key:opensource>arg</arg_key:opensource><arg_value:opensource>strata_caps_arg_{i}" in prompt
                           and f"strata_caps_result_{i}" in prompt for i in range(count))
            return {"supports_tools": all(s in tool_prompt for s in ("strata_caps_call_0", "strata_caps_description", "<tool_calls:opensource>")),
                    "supports_tool_calls": hy4_calls(1),
                    "supports_system_role": "strata_caps_system" in render([{"role": "system", "content": "strata_caps_system"}, user]),
                    "supports_parallel_tool_calls": hy4_calls(2),
                    "supports_preserve_reasoning": "strata_caps_reasoning" in render(history, tools)}
        return {"supports_tools": all(s in tool_prompt for s in
                                      ("strata_caps_call_0", "strata_caps_description", "<tool_call>", "<function=")),
                "supports_tool_calls": calls_supported(1),
                "supports_system_role": "strata_caps_system" in render(
                    [{"role": "system", "content": "strata_caps_system"}, user]),
                "supports_parallel_tool_calls": calls_supported(2),
                "supports_preserve_reasoning": "strata_caps_reasoning" in render(history)}


# ------------------------------------------------------------------------------------------------ requests
# The content-part types the readers take as text (a part with no type that has a "text" field reads as text too)
TEXT_PARTS = ("text", "input_text", None)
_TEXT_PARTS_SET = frozenset(TEXT_PARTS)


def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   _TEXT_PARTS_SET)


IMAGE_PARTS = ("image_url", "input_image", "image")
_IMAGE_PARTS_SET = frozenset(IMAGE_PARTS)
_TEXT_OR_IMAGE_PARTS_SET = _TEXT_PARTS_SET | _IMAGE_PARTS_SET
_MEDIA_ROLES = frozenset(("user", "tool", "assistant"))
_CTK_EFFORT_KEYS = frozenset(("reasoning_effort", "thinking_mode"))

# Thinking levels.  The model's template knows low, medium and xhigh (its default; "high" means xhigh), and
# enable_thinking=false for none.  Clients spell these many ways; everything maps onto those four.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


EFFORT_HY4_FLASH = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
              "no_think": None,
              "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max",
              "maximum": "max"}
_OFF_KWARGS = {"enable_thinking": False}
_EFFORT_QWEN = dict(EFFORT)
_EFFORT_QWEN4 = {**_EFFORT_QWEN, "medium": "high", "high": "high"}
_FAMILY: str | None = None


def use_family(family: str | None) -> None:
    """The reasoning-effort words of the model family this server runs (module state, like ENV_TO_USER): Qwen, Hy4-Flash, or Inkling-2-Mini."""
    global _FAMILY, _OFF_KWARGS
    _FAMILY = family
    _OFF_KWARGS = {"reasoning_effort": "no_think"} if family == "hy4-flash" else {"enable_thinking": False}
    EFFORT.clear()
    if family == "hy4-flash":
        EFFORT.update(EFFORT_HY4_FLASH)
        return
    if family == "hy4":
        from serve import hy4_dialect
        EFFORT.update(hy4_dialect.EFFORT)
        return
    if family == "inkling2":
        from serve import inkling_dialect
        EFFORT.update(inkling_dialect.EFFORT)
        return
    EFFORT.update(_EFFORT_QWEN)


def effort_kwargs(value, *, qwen4_effort: bool = False) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs."""
    if value is None or value == "":
        return {}
    if qwen4_effort:
        key = "none" if value is False else str(value).strip().lower()
        if key not in _EFFORT_QWEN4:
            raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high")
        qwen4_level = _EFFORT_QWEN4[key]
        return {"enable_thinking": False} if qwen4_level is None else {"reasoning_effort": qwen4_level}
    if value is False:
        return {"reasoning_effort": "none"} if _FAMILY == "inkling2" else dict(_OFF_KWARGS)
    if _FAMILY == "hy4":
        from serve import hy4_dialect
        mode = hy4_dialect.normalize_effort(value)
        return {"enable_thinking": False} if mode == "no_think" else {"reasoning_effort": mode}
    if _FAMILY == "inkling2":
        from serve import inkling_dialect
        return {"reasoning_effort": inkling_dialect.normalize_effort(value)}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high")
    level = EFFORT[key]
    return dict(_OFF_KWARGS) if level is None else {"reasoning_effort": level}


#: Claude Code's default thinking budget on /v1/messages (`thinking: {type: enabled, budget_tokens: 31999}`; its maximum output tokens, 32,000, less one). Only this exact
#: number marks a request as "the client's default" (#7133); any other budget is a number somebody chose.
CLIENT_DEFAULT_THINKING_BUDGET = 31999


def budget_effort(tokens, *, qwen4_effort: bool = False) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K low, under 8K medium, else high (clamped through EFFORT for Hy4-Flash)."""
    if isinstance(tokens, bool) or (isinstance(tokens, float) and not math.isfinite(tokens)):
        return {}
    try:
        n = int(tokens)
    except (TypeError, ValueError, OverflowError):
        return {}
    levels = _EFFORT_QWEN4 if qwen4_effort else EFFORT
    level = levels.get("low", "low") if n < 2048 else levels.get("medium", "medium") if n < 8192 else levels["high"]
    return {"reasoning_effort": level}


def thinking_enabled(kwargs: dict) -> bool:
    """The parser's initial state must match the model's rendered generation prefix."""
    return kwargs.get("enable_thinking") is not False and not (_FAMILY == "hy4-flash" and kwargs.get("reasoning_effort") == "no_think")


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in _IMAGE_PARTS_SET for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no image (unchanged behaviour), otherwise the
    template's list form - text items and image items, in order - whose image items carry their source."""
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in _IMAGE_PARTS_SET:
            items.append({"type": "image", "source": _image_source(part)})
        elif ptype in _TEXT_PARTS_SET and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


# The blocks a messages request may carry: text, the image parts, thinking, tool_use and tool_result.
# redacted_thinking is allowed only to be dropped without an error: another server's encrypted reasoning, which
# carries nothing this server can read - the same reason responses.py's _reasoning_text gives for another server's
# encrypted_content.
ANTHROPIC_BLOCKS = ("text",) + IMAGE_PARTS + ("thinking", "tool_use", "tool_result", "redacted_thinking",
                                               "tool_addition")
_ANTHROPIC_BLOCKS_SET = frozenset(ANTHROPIC_BLOCKS)


def _check_parts(content, path: str, kinds):
    """A request's content parts (on chat) or content blocks (on messages), looked at while the request is converted.
    A part whose type this server does not read (a file, audio, a document, Anthropic's tool_reference,
    search_result, server_tool_use / web_search_tool_result blocks, ...) is left out of the prompt exactly as it always
    was, with a debug line: real clients (Claude Code, Codex, opencode, Cline, Continue, Open WebUI) send such parts
    next to text the model can answer from, so refusing them would break requests that work.  A "refusal" part is read
    as its text, as /v1/responses does.  A part that is not an object inside the array passes through unchanged.
    Content itself must be a string or an array of parts, and a text part's "text" a string: another shape (a number,
    a boolean, an object, a non-string text) is a 400 naming the field, as messages (#460) and tools (#592) are,
    instead of a TypeError later in _text_of / the messages join, caught by the generic malformed-request handler."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError(f"{path} must be a string or an array of content parts")
    out = content
    for j, part in enumerate(content):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in _TEXT_PARTS_SET and "text" in part and not isinstance(part["text"], str):
            raise ValueError(f"{path}[{j}].text must be a string")
        if kind == "refusal":
            if out is content:
                out = list(content)
            refusal = part.get("refusal") or ""
            if not isinstance(refusal, str):
                raise ValueError(f"{path}[{j}].refusal must be a string")
            out[j] = {"type": "text", "text": refusal}
        elif kind not in kinds:
            LOGGER.debug("%s[%d].type: content part of type %r is not read by this server; left out of the prompt",
                         path, j, kind)
    return out


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


# #537: a literal <think> / </think> inside a message's text is plain text, not the model's reasoning markers.  The
# tokenizer matches those two strings as their special tokens everywhere (GGUF token type 4, as llama.cpp does), so
# a user quoting "</think>" used to hand the model a real end-of-reasoning token.  Before the template is rendered
# they are swapped for these private-use characters, and the server encodes the spans they mark as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# #554: the vision markers the same way.  They are special tokens only where the template writes them for an image
# item; the same strings in a message's text (an agent reading chat_template.jinja, a tool result quoting it) became
# the same special ids, so text with <|vision_start|><|image_pad|> before a picture took that picture's embeddings
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# #2026: `</tool_call>` the same way.  A user asking for the string verbatim handed the model the real end-of-call token
# (type 4, matched everywhere); it copied that token into its answer and the reply came back empty.  An assistant
# message keeps its own: a client replaying the model's raw call text sends the tokens the model wrote.
# 0.1.44: `<tool_call>`, `<tool_response>` and `</tool_response>` are type 4 too (ids 248058, 248066, 248070), so a quoted
# one handed the model the real call / tool-result marker in the same way (found by 47Hunter47 in #2026).  The template
# writes the tool-result markers around a tool message itself; only the text inside a message is marked.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
THINK_MARKS = {v: k for k, v in LITERAL_TAGS.items()}
CONTROL_MARK0 = 0xF0E10      # the control tokens' marks start here, clear of the two sets above


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text (`controls`: the tokenizer's CONTROL literals,
    <|im_start|>, <|im_end|>, <|endoftext|>, ...).  The rendered prompt is encoded with those literals parsed, so one
    written inside a message - a file an agent reads, a pasted chat template - opened or ended a turn there.  Longest
    first, as the tokenizer matches them: a literal inside a longer one is not marked before it."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)
                               if CONTROL_MARK0 + k < 0x10FFFE}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _tag_first_chars(tags: dict[str, str]) -> tuple[str, ...]:
    # The control literals come from the tokenizer, so they are not all '<'-prefixed.  Check the first characters of
    # the tags in use instead of assuming a prefix.
    return tuple({tag[0] for tag in tags if tag})


@lru_cache(maxsize=16)
def _literal_tag_pattern(keys: tuple[str, ...]):
    return re.compile("|".join(map(re.escape, keys)))


class _LiteralMarker:
    def __init__(self, tags: dict[str, str]):
        self.tags = tags
        self.first_chars = _tag_first_chars(tags)
        self.has_empty = "" in tags
        pattern = (_literal_tag_pattern(tuple(tags))
                       if not self.has_empty and 12 <= len(tags) <= 256 and sum(map(len, tags)) <= 8192
                       else None)
        self.search = pattern.search if pattern else None
        # If '<' occurs only at the start, matches cannot overlap at
        # different positions. Disjoint sentinels cannot form another tag.
        self.sub = None
        if (pattern and all(t.startswith("<") and "<" not in t[1:] for t in tags)
                and all(len(m) == 1 for m in tags.values())
                and set(tags.values()).isdisjoint("".join(tags))):
            self.sub = pattern.subn

    def may_contain(self, text: str) -> bool:
        return self.has_empty or any(c in text for c in self.first_chars)

    def mark(self, text: str) -> str:
        if not self.may_contain(text):
            return text
        if self.search is not None and len(text) >= 512:
            if self.sub is not None and text.count("<") * 64 <= len(text):
                out, count = self.sub(lambda m: self.tags[m[0]], text)
                return out if count else text
            if self.search(text) is None:
                return text
        for tag, mark in self.tags.items():
            text = text.replace(tag, mark)
        return text

    def deep(self, value):
        if isinstance(value, str):
            return self.mark(value)
        if isinstance(value, dict):
            out = None
            for k, x in value.items():
                marked = self.deep(x)
                if marked is not x:
                    if out is None:
                        out = value.copy()
                    out[k] = marked
            return value if out is None else out
        if isinstance(value, list):
            out = None
            for i, x in enumerate(value):
                marked = self.deep(x)
                if marked is not x:
                    if out is None:
                        out = value.copy()
                    out[i] = marked
            return value if out is None else out
        return value

    def has(self, value) -> bool:
        if isinstance(value, str):
            if not self.may_contain(value):
                return False
            if self.search is not None and len(value) >= 512:
                return self.search(value) is not None
            return self.has_empty or any(tag in value for tag in self.tags)
        if isinstance(value, dict):
            return any(self.has(x) for x in value.values())
        if isinstance(value, list):
            return any(self.has(x) for x in value)
        return False


_DEFAULT_LITERAL_MARKER = _LiteralMarker(LITERAL_TAGS)
_DEFAULT_ASSISTANT_MARKER = _LiteralMarker({t: v for t, v in LITERAL_TAGS.items() if t not in TOOL_LITERAL_TAGS})


@lru_cache(maxsize=16)
def _cached_literal_marker(items: tuple[tuple[str, str], ...]) -> _LiteralMarker:
    return _LiteralMarker(dict(items))


@lru_cache(maxsize=16)
def _cached_assistant_marker(items: tuple[tuple[str, str], ...]) -> _LiteralMarker:
    return _LiteralMarker({t: v for t, v in items if t not in TOOL_LITERAL_TAGS})


def _get_literal_marker(tags: dict[str, str]) -> _LiteralMarker:
    if tags is LITERAL_TAGS:
        return _DEFAULT_LITERAL_MARKER
    return _cached_literal_marker(tuple(tags.items()))


def _get_assistant_marker(tags: dict[str, str]) -> _LiteralMarker:
    if tags is LITERAL_TAGS:
        return _DEFAULT_ASSISTANT_MARKER
    return _cached_assistant_marker(tuple(tags.items()))


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    return _get_literal_marker(tags).mark(text)


def _mark_deep(v, tags: dict[str, str] = LITERAL_TAGS):
    return _get_literal_marker(tags).deep(v)


def _has_tag(v, tags: dict[str, str] = LITERAL_TAGS) -> bool:
    return _get_literal_marker(tags).has(v)


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, marker: _LiteralMarker):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does for a tool message) keeps that outer pair as the markers - the template tells such a turn from a
    real question by exactly that pair - and only the text inside is marked.  None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = marker.mark(text[:i - len(o)]) + o if first else ""
        tail = c + marker.mark(text[j + len(c):]) if last else ""
        return head + marker.mark(text[i:j]) + tail

    if isinstance(content, str):
        # Avoid stripping/copying an arbitrary huge message that never
        # contains the boundary delimiters.
        if o in content and c in content:
            body = content.strip()
            if len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c):
                return wrap(content, True, True)
        return None
    if not (isinstance(content, list) and content):
        return None
    first = content[0].get("text") if isinstance(content[0], dict) else None
    last = content[-1].get("text") if isinstance(content[-1], dict) else None
    if (not isinstance(first, str) or not isinstance(last, str) or o not in first or c not in last):
        return None
    if not all(isinstance(x, dict) and "text" in x for x in content):
        return None
    texts = [x["text"] for x in content]
    if not all(isinstance(t, str) for t in texts):
        return None
    if not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split across parts: mark it all, as before
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [marker.deep(x) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """#537: (messages, tools) with every literal <think> / </think> (#554: and vision marker) in their text swapped for
    LITERAL_TAGS' marks (or `tags`': literal_tags() adds the control tokens' texts), and
    whether there was one (None: no change, the same objects back - a prompt without them renders as it always did).
    An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline) keeps that one block as the model's markers, as before."""
    marker = _get_literal_marker(tags)
    if not marker.has(messages) and not marker.has(tools):
        return messages, tools, False
    out = None
    own = None
    for i, message in enumerate(messages):
        content, role = message.get("content"), message.get("role")
        mine = marker
        if role == "assistant":
            if own is None:
                own = _get_assistant_marker(tags)
            mine = own
        kept = _keep_tool_result_wrap(content, marker) if role == "user" else None
        if role == "assistant" and isinstance(content, str) and "<think>" in content \
                and "</think>" in content and content.lstrip().startswith("<think>"):
            lo, hi = content.index("<think>") + len("<think>"), content.index("</think>")
            kept = (content[:lo] + mine.mark(content[lo:hi]) + "</think>" +
                    mine.mark(content[hi + len("</think>"):]))
        changed = None
        for k, v in message.items():
            if k == "role":
                continue
            x = kept if k == "content" and kept is not None else mine.deep(v)
            if x is not v:
                if changed is None:
                    changed = message.copy()
                changed[k] = x
        if changed is not None:
            if out is None:
                out = list(messages)
            out[i] = changed
    return messages if out is None else out, marker.deep(tools), True


_THINK_MARK_RE = re.compile("|".join(THINK_MARKS))


@lru_cache(maxsize=16)
def _cached_unmark_spec(items: tuple[tuple[str, str], ...]):
    marks = {v: k for k, v in items}
    return marks, re.compile("|".join(map(re.escape, marks)))


_PRIVATE_SCALAR_RE = re.compile(r"[\U000F0000-\U000FFFFD\U00100000-\U0010FFFD]")


def _private_scalars(value, used):
    if isinstance(value, str):
        # CPython's compact Unicode representation uses four bytes per
        # scalar iff any supplementary code point is present. A strict
        # lower bound on storage suffices to exclude supplementary private
        # sentinels without scanning 1M-token BMP/ASCII conversations.
        # Other runtimes, subclasses and ambiguous short strings use regex.
        if value.isascii() or (type(value) is str and sys.implementation.name == "cpython"
                               and sys.getsizeof(value) < 4 * len(value)):
            return
        used.update(_PRIVATE_SCALAR_RE.findall(value))
    elif isinstance(value, dict):
        for k, v in value.items():
            _private_scalars(k, used)
            _private_scalars(v, used)
    elif isinstance(value, (tuple, list)):
        for part in value:
            _private_scalars(part, used)


def mark_prompt_literals(messages, tools, tags, template_source=""):
    """Request-local sentinel collision protection for generated model prompts.

    Preserve existing private-use characters in files and chat text, even when
    another part quotes model control tokens. Use the same mapping for unmark.
    """
    marked, marked_tools, changed = mark_think_literals(messages, tools, tags)
    if not changed:
        return marked, marked_tools, changed, tags
    used = set()
    _private_scalars(messages, used)
    _private_scalars(tools, used)
    _private_scalars(template_source, used)
    _private_scalars(tuple(tags), used)
    if used.isdisjoint(tags.values()):
        return marked, marked_tools, changed, tags
    occupied = used | set(tags.values())
    free = (chr(c) for start, end in ((0xF0000, 0xFFFFE), (0x100000, 0x10FFFE))
            for c in range(start, end) if chr(c) not in occupied)
    revised = {tag: next(free, None) if mark in used else mark for tag, mark in tags.items()}
    if None in revised.values():
        raise ValueError("prompt contains every reserved private-use marker; cannot preserve literal control tokens")
    marked, marked_tools, changed = mark_think_literals(messages, tools, revised)
    return marked, marked_tools, changed, revised


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with THINK_TAGS' marks turned back into the tags' text, and the (start, end) spans of those
    tags in it: the server encodes them as ordinary text (the tokenizer's encode_plain_spans)."""
    if tags is LITERAL_TAGS:
        marks, mark_re = THINK_MARKS, _THINK_MARK_RE
    else:
        marks, mark_re = _cached_unmark_spec(tuple(tags.items()))
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


# Config "env_to_user" (opt-in): opencode writes its <env> block (working directory, today's date) near the START of
# the system message, before ~40K characters of instructions and tool definitions that are the same in every session.
# The prefix cache only reuses a prompt's start, so a new folder or a new day read all of it again (~14K tokens, 8-11 s).
# Moved to the front of the first user message, the system turn (and the tools the template writes into it) is the same
# for every session and the disk prefix cache restores it.  The model still sees the same lines, one turn later.
ENV_TO_USER = False
_ENV_INTRO = "Here is some useful information about the environment you are running in:\n"


def _env_to_user(messages: list[dict]) -> list[dict]:
    if not ENV_TO_USER or not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content")
    if not isinstance(sys_text, str):
        return messages
    # Search once for each delimiter. Retrying a greedy line prefix at
    # every character was quadratic on long, unwrapped system prompts.
    start = sys_text.find("<env>\n")
    if start < 0:
        return messages
    close = sys_text.find("\n</env>", start + len("<env>\n"))
    if close < 0:
        return messages
    end = close + len("\n</env>")
    if sys_text.startswith("\n", end):
        end += 1
    intro = start - len(_ENV_INTRO)
    if intro >= 0 and (intro == 0 or sys_text[intro - 1] == "\n") and sys_text.startswith(_ENV_INTRO, intro):
        start = intro
    for i in range(1, len(messages)):
        if messages[i].get("role") != "user":
            continue
        block = sys_text[start:end].rstrip("\n")
        c = messages[i].get("content")
        if isinstance(c, str):
            nc = block + "\n\n" + c
        elif isinstance(c, list):
            nc = [{"type": "text", "text": block + "\n\n"}] + c
        else:
            return messages
        out = list(messages)
        out[0] = dict(messages[0], content=sys_text[:start] + sys_text[end:])
        out[i] = dict(messages[i], content=nc)
        return out
    return messages


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    out = None
    for i, m in enumerate(messages):
        if i and m.get("role") == "system":
            if out is None:
                out = messages.copy()
            out[i] = dict(m, role="user")
    return messages if out is None else out


def _object_list(value, name: str) -> list[dict]:
    """#460: a request's "messages" (or a message's "tool_calls") as a list of objects.  Some clients send the array
    double-encoded, as a JSON string, which used to be iterated character by character and crashed on m.get: such a
    string is decoded.  Anything that is still not a list of objects is a ValueError, which the server answers with
    a 400 naming the field.  None (or no field) is an empty list, as a missing field always was."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = _json_loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def _stable_tool_order(tools: list[dict], names: tuple[str, ...]) -> list[dict]:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list before the system prompt: one swap moves the shared prefix back thousands of
    tokens and the whole conversation is read again (opencode issue 23571).  A request's first sight of a tool set
    is untouched (so its prompt is byte for byte what the client sent); later requests with the same names in
    another order are put back in that first order.  Duplicate names, or a single tool: left as sent."""
    if len(tools) < 2:
        return tools
    key = frozenset(names)
    if len(key) != len(names):
        return tools
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = names
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    if names == order:
        return tools
    by_name = dict(zip(names, tools))
    return [by_name[name] for name in order]


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """#592: a request's "tools" as a list of tool objects, each with a name - in the OpenAI shape
    {"type": "function", "function": {"name": ...}} (`wrapper` "function"; a bare {"name": ...} is still taken), or
    in the Anthropic shape {"name": ...} (`wrapper` None).  A value that is not (a string such as "auto", a list of
    names, an object without a name) is a ValueError - a 400 naming the field - where it used to take the request
    thread down with no reply at all.  No value (or an empty one) is no tools, as always.  A tool's schema -
    "parameters" in the OpenAI shape, "input_schema" in the Anthropic one - is an object when it is there, for the
    same reason: a string or a list passed and raised later instead, on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    names: list[str] = []
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            # it reached parse_tool_call and the stream parser as the tool's schema, whose .get("properties") raised
            # AttributeError in the request thread - after the 200 and whatever the model had said before the call
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
        names.append(fn["name"])
    return _stable_tool_order(tools, tuple(names))


def declared_parameters(tools, name):
    """The parameter names a request declares for the tool `name` (the OpenAI, Anthropic and Responses tool shapes, a
    Responses namespace included): a set, empty when the tool declares none; None when the request does not declare it."""
    if not isinstance(name, str) or not name or not isinstance(tools, list):
        return None
    def declarations(group, prefix=""):
        for tool in group:
            if not isinstance(tool, dict):
                continue
            fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
            leaf = fn.get("name")
            members = tool.get("tools")
            if isinstance(members, list):
                nested = f"{prefix}{leaf}." if isinstance(leaf, str) and leaf else prefix
                yield from declarations(members, nested)
            elif isinstance(leaf, str) and leaf:
                yield prefix + leaf, leaf, fn

    fallback = None
    ambiguous = False
    for full, leaf, fn in declarations(tools):
        if full == name:
            fallback = fn
            ambiguous = False
            break
        if leaf == name or name.endswith("." + leaf):
            if fallback is not None:
                ambiguous = True
            fallback = fn
    if ambiguous or fallback is None:
        return None
    schema = fallback.get("parameters") or fallback.get("input_schema")
    props = schema.get("properties") if isinstance(schema, dict) else None
    return set(props) if isinstance(props, dict) else set()


def tool_arguments(raw, declared=None, *, tools=None, name=None) -> dict:
    """A call's arguments from a client's history -> the mapping the template renders (all three APIs).  A JSON object
    (as text or already parsed) is used as it is; empty is {}.  Text that starts like an object but is not valid JSON, a
    call max_tokens cut short, gives the members it still holds (cut_arguments): the model sees the call it wrote, with
    its parameters, not a parameter called "arguments" it would then write itself (soak 11-17: after a dozen cut calls in
    a history the model wrote {"arguments": "<json>"} calls).  `declared` = the tool's parameter names
    (declared_parameters), None when unknown: a tool that really has a parameter "arguments" keeps the old form.
    Anything else (a list, a number, prose) is kept as text under "arguments" instead of refusing the whole
    conversation (#510)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = _json_loads(raw)
        except ValueError:
            # Valid history never consults the schema. A long agent session
            # should not walk every declaration once per completed call.
            if declared is None and tools:
                declared = declared_parameters(tools, name)
            if declared is None or "arguments" not in declared:
                cut = cut_arguments(raw)
                if cut is not None:
                    return cut
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": _JSON_UTF8_ENCODER.encode(raw)}


def require_messages(messages: list) -> None:
    """A chat request with no message at all is a 400 (OpenAI: "empty array. Expected an array with minimum length 1"); the
    template would otherwise render just the assistant turn and the model would answer nothing."""
    if not messages:
        raise ValueError("messages must be a non-empty list: send at least one message")


def _name_tool_results(messages: list[dict]) -> None:
    """Give each tool result the name of the function whose call it answers (#7051), while the call ids are still here.

    Inkling's template writes the header `<|message_tool|>NAME<|content_text|>` from `message.name` (its fallback by
    `tool_call_id` can never match: the ids are private to this conversion).  The calls are those of the assistant message
    before the whole run of results; a result whose id matches no call, or more than one, stays unnamed.  Other families'
    templates do not read a tool message's name, so only Inkling gets it (their renders stay as they were)."""
    if _FAMILY != "inkling2":
        return
    prev_assistant = None
    call_map = None
    for m in messages:
        role = m["role"]
        if role != "tool":
            prev_assistant = m if role == "assistant" else None
            call_map = None
            continue
        if m.get("name") or prev_assistant is None:
            continue
        cid = m.get("_call_id")
        if not cid:
            continue
        if call_map is None:
            call_map = {}
            ambiguous = set()
            for c in prev_assistant.get("tool_calls") or ():
                ccid = c.get("_call_id")
                if ccid in ambiguous:
                    continue
                if ccid in call_map:
                    del call_map[ccid]
                    ambiguous.add(ccid)
                else:
                    call_map[ccid] = (c.get("function") or {}).get("name")
        name = call_map.get(cid)
        if isinstance(name, str) and name:
            m["name"] = name


def _order_chat_tool_results(messages: list[dict]) -> None:
    """The template pairs results by position, so restore call order while IDs are still available.

    Only a complete, unambiguous run of results is reordered. Legacy or incomplete histories keep their
    received order. IDs are private to this conversion and never reach the template.
    """
    _name_tool_results(messages)
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        if j - i > 1 and i and messages[i - 1]["role"] == "assistant":
            previous_calls = messages[i - 1].get("tool_calls") or ()
            if len(previous_calls) == j - i:
                calls = [c.get("_call_id") for c in previous_calls]
                results = [messages[k].get("_call_id") for k in range(i, j)]
                if (all(isinstance(cid, str) and cid for cid in calls + results)
                        and calls != results):
                    by_id = {cid: messages[k] for k, cid in enumerate(results, i)}
                    call_ids = set(calls)
                    if len(call_ids) == len(calls) and len(by_id) == len(calls) and call_ids == by_id.keys():
                        messages[i:j] = [by_id[cid] for cid in calls]
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            call.pop("_call_id", None)


def openai_to_messages(req: dict, *, qwen4_effort: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    has_tool_links = False
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        role = m.get("role")
        if role == "developer":
            role = "system"
        # an image is read in a user, tool or assistant message; the system prompt takes text only, as _text_of reads
        content = m.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            images = role in _MEDIA_ROLES
            content = _check_parts(content, f"messages[{i}].content",
                                   _TEXT_OR_IMAGE_PARTS_SET if images else _TEXT_PARTS_SET)
            content = _parts_of(content) if images else _text_of(content)
        # Late system messages still use system content rules above, but
        # enter the template as user turns without a second pass.
        out = {"role": "user" if i and role == "system" else role, "content": content}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
            has_tool_links = True
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            has_tool_links = True
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                calls.append({"function": {"name": fn.get("name"),
                                           "arguments": tool_arguments(fn.get("arguments"), tools=req.get("tools"), name=fn.get("name"))},
                              "_call_id": c.get("id")})
            out["tool_calls"] = calls
        messages.append(out)
    if has_tool_links:
        _order_chat_tool_results(messages)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    given = req.get("reasoning_effort")
    # `false` is a level (thinking off, effort_kwargs): an `or` between the two fields dropped it
    kwargs.update(effort_kwargs(given if given is not None and given != "" else reasoning.get("effort"),
                                qwen4_effort=qwen4_effort))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    # A truthy non-object ("x", 5, [1]) has no .items(): name the field as a 400, as messages (#460) and tools (#592)
    # do, instead of an AttributeError caught by the generic malformed-request handler. Falsy values stay ignored.
    ctk = req.get("chat_template_kwargs") or {}
    if not isinstance(ctk, dict):
        raise ValueError("chat_template_kwargs must be an object")
    for k, v in ctk.items():
        if k == "enable_thinking" and not v:
            kwargs = dict(_OFF_KWARGS)
        elif k in _CTK_EFFORT_KEYS and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v, qwen4_effort=qwen4_effort))
    if ctk.get("enable_thinking") is False:
        kwargs = dict(_OFF_KWARGS)
    pt = req.get("preserve_thinking")
    if pt is None:
        pt = ctk.get("preserve_thinking")
    if pt is not None:
        if not isinstance(pt, bool):
            raise ValueError("preserve_thinking must be true or false")
        kwargs["preserve_thinking"] = pt
    return _env_to_user(messages), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Claude Code starts its system prompt with `x-anthropic-billing-header: cc_version=2.1.170.bf4;
    cc_entrypoint=sdk-cli; cch=b145e;`.  cch changes on EVERY request and the version's 4th part on every session, so
    the prompt changed ~22K tokens in (after the tool list) on every turn and the conversation cache could only reuse
    up to its last 16K checkpoint: half of every agent prompt was read again.  Both stamps are pinned to f's, as
    llama.cpp does (ggml-org/llama.cpp#21793); only a header at the very start of the system text is touched, and
    only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    # The latest valid field starts at 160 and has at most 64
    # characters before its semicolon. Never expand the body into a list.
    header = system[:160 + len("cc_version=") + 64 + 1]
    s = list(header)
    cch = header.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, header.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = header.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), header.find(";", cv)
        if v < end and end - v <= 64:
            parts = header[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    pinned = "".join(s)
    return system if pinned == header else system.replace(header, pinned, 1)


def _anthropic_tool(t: dict) -> dict:
    """An Anthropic tool -> the template's form of it (also what the output parser reads its schema from)."""
    return {"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}


def anthropic_tools(req: dict) -> tuple[list[dict] | None, bool]:
    """#4663, Anthropic's tool search: (every tool the request declared, the `defer_loading` ones included, whether any
    tool is deferred).  A deferred tool is callable although the prompt does not list it.  A client that defers tools
    (Claude Code) holds back more than it declares - it names the rest in the conversation and runs a call for any of
    them - so with one deferred tool a call for an undeclared name is a call too (OutputParser's `deferred`)."""
    tools = _anthropic_callables(req)
    return [_anthropic_tool(t) for t in tools] or None, any(t.get("defer_loading") for t in tools)


def _anthropic_callables(req: dict, declared=None) -> list[dict]:
    """#5952: the request's callable tools, each name once where it comes from a tool_addition: the top-level `tools`
    first (as declared, `defer_loading` ones included), then each name a system message's tool_addition adds, its
    FIRST definition.  A name the top level declares keeps the top-level definition (a later addition of it adds
    nothing).  The prompt shows an added tool with this same definition (anthropic_to_messages), so what the model
    reads and what the parser takes a call against are one schema."""
    tools = list(declared if declared is not None else _tool_list(req.get("tools"), None))
    names = {t["name"] for t in tools}
    for d in _tool_additions(req):
        if d["name"] not in names:
            names.add(d["name"])
            tools.append(d)
    return tools


def _tool_addition(block) -> dict | None:
    """#5952: a `tool_addition` block's tool definition ({"name", "description", "input_schema"}), or None when the
    block does not carry one in that shape.  Claude Code sends some tools (MCP servers that connect after the session
    started) this way, in a system message inside `messages`, instead of in the top-level `tools`:
    {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": ..., "input_schema": ...}}}.
    The outer `tool` must say "tool_definition"; the name a non-empty string; a description, when there, a string; a
    schema, when there, an object."""
    tool = block.get("tool") if isinstance(block, dict) else None
    if not isinstance(tool, dict) or tool.get("type") != "tool_definition":
        return None
    d = tool.get("definition")
    if (isinstance(d, dict) and isinstance(d.get("name"), str) and d["name"]
            and isinstance(d.get("input_schema", {}), dict) and isinstance(d.get("description", ""), str)):
        return d
    return None


def _tool_additions(req: dict) -> list[dict]:
    """#5952: every tool definition a SYSTEM message of the conversation adds with a `tool_addition` block, in order.
    The block is the client's (Claude Code puts it in a system message); one in a user or assistant turn - text a
    user pasted, a tool's output echoed back - adds no tool."""
    out = []
    messages = req.get("messages")
    for m in messages if isinstance(messages, list) else []:
        if not isinstance(m, dict) or m.get("role") != "system":
            continue
        content = m.get("content")
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_addition":
                d = _tool_addition(block)
                if d is not None:
                    out.append(d)
    return out


def _tool_references(content, deferred: dict, rendered: dict):
    """A tool_result's tool_reference blocks (a tool search's results) -> the referenced deferred tools' definitions,
    in the form the prompt lists tools: the model sees a tool where it was loaded, and the prompt's start (its tool
    list) stays the same, so the prompt cache does too.  Any other reference is left out as before (_check_parts): a
    listed tool is in the prompt already, and an old one (its MCP server gone) must not fail the rest of the session."""
    if not deferred or not isinstance(content, list):
        return content
    out = content
    for i, part in enumerate(content):
        if not isinstance(part, dict) or part.get("type") != "tool_reference":
            continue
        name = part.get("tool_name")
        if not isinstance(name, str) or name not in deferred:
            continue
        if name not in rendered:
            rendered[name] = "<tools>\n" + _JSON_UTF8_ENCODER.encode(deferred[name]) + "\n</tools>"
        if out is content:
            out = list(content)
        out[i] = {"type": "text", "text": rendered[name]}
    return out


def anthropic_to_messages(req: dict, think_unasked: bool = True, *, qwen4_effort: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  `think_unasked`: a request
    without "thinking", an effort or a budget gets the template's default (it thinks), as through 0.1.31; False
    renders it without thinking (#278, the config's "anthropic_thinking": "on_request")."""
    declared = _tool_list(req.get("tools"), None)
    # #4663: a `defer_loading` tool stays out of the prompt's tool list until a tool_reference loads it
    deferred = {t["name"]: _anthropic_tool(t) for t in declared if t.get("defer_loading")}
    rendered_references = {}  # request-local: a later turn can redefine the same name
    # #5952: the names the prompt already shows the model (its tool list); a tool_addition of one of them adds nothing.
    # An added name is shown with its one callable definition (_anthropic_callables: a deferred top-level tool's own,
    # else the first addition's), where the first addition of it stands.
    shown = {t["name"] for t in declared if t["name"] not in deferred}
    callable_defs = {}
    for t in _anthropic_callables(req, declared):
        callable_defs.setdefault(t["name"], t)
    messages = []
    has_tool_links = False
    system = req.get("system")
    if system:
        messages.append({"role": "system",
                         "content": pin_billing_stamp(_text_of(_check_parts(system, "system", _TEXT_PARTS_SET)))})
    for i, m in enumerate(_object_list(req.get("messages"), "messages")):
        content = _check_parts(m.get("content"), f"messages[{i}].content", _ANTHROPIC_BLOCKS_SET)
        if isinstance(content, str):
            messages.append({"role": m.get("role"), "content": content})
            continue
        if m.get("role") == "user" and _has_image(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls, parts = [], [], [], []
        for j, block in enumerate(content or []):
            if not isinstance(block, dict):       # a non-object block is skipped leniently, as _text_of / _check_parts
                continue                          # do on OpenAI; it used to raise AttributeError here (a generic 400)
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
                parts.append(block)
            elif kind in _IMAGE_PARTS_SET:
                parts.append(block)
            elif kind == "thinking":
                thinking = block.get("thinking", "")
                if not isinstance(thinking, str):     # a non-string value crashed "".join(reasoning) below; name the
                    raise ValueError(f"messages[{i}].content[{j}].thinking must be a string")   # field, as text (#6098)
                reasoning.append(thinking)
            elif kind == "tool_addition":
                # #5952: the added tool's definition where the client added it, in the form a tool_reference loads
                # one (_tool_references): the prompt's start (its tool list) stays the same, and so does its cache
                d = _tool_addition(block)
                if d is None or m.get("role") != "system":
                    LOGGER.debug("messages[%d].content[%d]: tool_addition %s; left out of the prompt", i, j,
                                 "without a tool definition" if d is None else f"in a {m.get('role')} message")
                elif d["name"] not in shown:
                    shown.add(d["name"])
                    added = ("<tools>\n" + _JSON_UTF8_ENCODER.encode(_anthropic_tool(callable_defs[d["name"]])) +
                             "\n</tools>")
                    text.append(added)
                    parts.append({"type": "text", "text": added})
            elif kind == "tool_use":
                has_tool_links = True
                calls.append({"function": {"name": block.get("name"),
                                           "arguments": tool_arguments(block.get("input"), tools=req.get("tools"), name=block.get("name"))},
                              "_call_id": block.get("id")})
            elif kind == "tool_result":
                has_tool_links = True
                # A tool's image (Claude Code's Read of a picture) reaches the encoder like a user's, as the OpenAI
                # path's tool messages already do; a text-only result is one string, as before.
                messages.append({"role": "tool", "content": _parts_of(_check_parts(
                    _tool_references(block.get("content"), deferred, rendered_references),
                    f"messages[{i}].content[{j}].content", _TEXT_OR_IMAGE_PARTS_SET)),
                                 "_call_id": block.get("tool_use_id")})
        if text or calls or reasoning or parts:
            # an image sent beside tool results stays in this turn instead of being dropped
            out = {"role": m.get("role"), "content": _parts_of(parts) if _has_image(parts) else "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    # A client may send results in the order its tools finished (Claude Code does for parallel calls)
    if has_tool_links:
        _order_chat_tool_results(messages)
    tools = [_anthropic_tool(t) for t in declared if t["name"] not in deferred] or None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    # 0.1.45: Anthropic's budget_tokens is a real budget, not only a level: the thinking is closed (wrap-up, </think>,
    # the answer) after that many tokens.  A reasoning_budget_tokens of the request's own wins.
    bt = thinking.get("budget_tokens") if isinstance(thinking, dict) and thinking.get("type") != "disabled" else None
    if isinstance(bt, int) and not isinstance(bt, bool) and bt > 0 and req.get("reasoning_budget_tokens") is None:
        req["reasoning_budget_tokens"] = bt
        if bt == CLIENT_DEFAULT_THINKING_BUDGET:
            req["strata_default_thinking_budget"] = True       # #7133: Claude Code's own default, not a number somebody chose (Service.reasoning_budget caps only this one)
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs.update(_OFF_KWARGS)
    elif effort:
        kwargs.update(effort_kwargs(effort, qwen4_effort=qwen4_effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"], qwen4_effort=qwen4_effort))
    elif thinking is None and not req.get("reasoning_budget_tokens") and not think_unasked:
        # Opt-in (the config's "anthropic_thinking": "on_request"; the default thinks as 0.1.31 did, since a
        # client that never asks would otherwise lose the thinking on every turn).  Anthropic's thinking is
        # opt-in there. Claude Code's helper calls (a session title, a topic check) ask for none
        # and allow a few dozen tokens, which the model otherwise spent thinking and answered with no text at all.
        # A config's reasoning_effort still applies: Service.with_shared sets output_config before this runs.  A
        # request that gives its own reasoning_budget_tokens (#123) asks for thinking, so it thinks as before.
        kwargs.update(_OFF_KWARGS)
    pt = req.get("preserve_thinking")
    if pt is not None:
        if not isinstance(pt, bool):
            raise ValueError("preserve_thinking must be true or false")
        kwargs["preserve_thinking"] = pt
    return _env_to_user(_late_system_to_user(messages)), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNCTION_CALLS_START = "<function_calls>"     # #6022: Claude's dialect's wrapper around its `<invoke>` calls (recover)
FUNCTION_CALLS_END = "</function_calls>"


PARAM_END = "</parameter>"
FUNC_START = "<function="
FUNC_END = "</function>"
# #3441: the opener a model writes when it drifts by a token inside the envelope the template documents:
# `<=NAME>` (the word `function` dropped), `<function:NAME>`, `<function =NAME>`, or the bare `<NAME>`
_LOOSE_OPEN = re.compile(r"<\s*(?:function\s*[=:]\s*|=\s*)?([A-Za-z0-9_.\-]+)\s*>")
# A live Pi turn omitted only the opening angle bracket: `function=write>`.
# Recovery accepts it only immediately inside an explicit wrapper and only for
# a declared tool; the ordinary content path never scans for this spelling.
_MISSING_FUNC_OPEN = re.compile(r"function\s*=\s*([A-Za-z0-9_.\-]+)\s*>")
_PREFIX_LOOKBACK = 256     # how far before a new delta a prefixed name or a misspelt opener can start (see OutputParser._prefixed)
# #5409: `<function=tools actio>` / `<function=tools>`; the prefixes are the ones of #4751
_PREFIX_SPACED = re.compile(r"(<function=\s*(?:tools|functions|default_api)[ \t]+)([^<>\s]+)\s*>")
_PREFIX_PART = re.compile(r"<function=\s*(?:tools|functions|default_api)[ \t]+[^<>\s]{0,80}\s*$")
_PREFIX_BARE = re.compile(r"(<tool_call>\s*)<function=\s*(tools|functions|default_api)\s*>(.*?)</function>", re.S)
_PREFIX_BARE_OPEN = re.compile(r"<tool_call>\s*<function=\s*(tools|functions|default_api)\s*>(?!.*</function>)", re.S)
# #5276: `<toolcall>` / `<tool-call>` as the opener (then whitespace, `<function=NAME>`), and such an opener still arriving
_MISSPELT_OPEN = re.compile(r"<tool-?call>(\s*)<function=(\s*[^<>\s]+\s*)>")
_MISSPELT_PART = re.compile(r"<tool-?call>\s*<function=[^<>]{0,80}$|<tool-?call>\s*(?:<(?:f(?:u(?:n(?:c(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?)?)?$")
# #5969 (recover): Claude's `<invoke name="NAME"><parameter name="K">V</parameter></invoke>` dialect inside the wrapper
_INVOKE_OPEN = re.compile(r'<invoke\s+name="([^"<>\n]+)"\s*>')
_INVOKE_PART = re.compile(r'<(?:i(?:n(?:v(?:o(?:k(?:e(?:\s+(?:n(?:a(?:m(?:e(?:=(?:"[^"<>\n]*"?)?)?)?)?)?)?)?)?)?)?)?)?)?\s*$')
_INVOKE_PARAM = re.compile(r'((?:<invoke\s+name="[^"<>\n]+"\s*>|</parameter>)\s*)<parameter\s+name="([^"<>\n]+)"\s*>')
# the call's end: `</invoke>` right after a value's `</parameter>` or the opener (a value may hold the words)
_INVOKE_END = re.compile(r'(?:</parameter>|<invoke\s+name="[^"<>\n]+"\s*>)\s*</invoke>')


def invoke_to_template(raw: str) -> str:
    """#5969: an `<invoke ...>` call body (up to its `</invoke>`) in the template's form: `<function=T>`,
    `<parameter=K>`, `</function>`; the tags are rewritten only where the call's structure has them."""
    m = _INVOKE_OPEN.match(raw.lstrip())
    body = raw.lstrip()
    body = _INVOKE_PARAM.sub(lambda p: p.group(1) + PARAM_START + p.group(2) + ">", body)
    body = _INVOKE_PARAM.sub(lambda p: p.group(1) + PARAM_START + p.group(2) + ">", body)   # (overlapping neighbours)
    body = FUNC_START + m.group(1) + ">" + body[m.end():]
    return body[:len(body) - len("</invoke>")] + FUNC_END if body.endswith("</invoke>") else body


_LOOSE_PART = re.compile(r"<\s*(?:function[ \t]*[=:]?\s*|=\s*)?[A-Za-z0-9_.\-]*\s*$")


# a quoted call's opener in a value: `<function=NAME>` and its first parameter or close; a bare FUNC_START is text
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")
_CAPS_CALL_RE = re.compile(r"<tool_call>\s*(<function=strata_caps_call_\d+>.*?</function>)\s*</tool_call>", re.S)
_CLOSE_VERDICT_RE = re.compile(r"(?:</function>)?\s*</tool_call>")
_DAMAGED_OPENER_PART_RE = re.compile(r"<=[^<>\s]*")
_STRAY_CLOSER_PART_RE = re.compile(r"</(?!parameter>|function>|tool_call>)[^<>\s=/]*")
_STUB_PART_RE = re.compile(r"</?[ \t]*|<[/=]?[^<>\s=/]*>?[ \t]*")
_PARAM_SPLIT_RE = re.compile(r"[\s<>]")
_JSON_ARGS_TAIL_RE = re.compile(r"\s*(?:</arguments>|" + re.escape(PARAM_END) + r")?")
_COLON_TAIL_RE = re.compile(r"\s*" + re.escape(PARAM_END))
_BARE_OPENER_PART_RE = re.compile(r"<[/=]?[^<>\s=/]*")
_HEX4_RE = re.compile(r"[0-9a-fA-F]{4}")
_HEX_STAR_RE = re.compile(r"[0-9a-fA-F]*")
_COERCE_INT_RE = re.compile(r"[+-]?[0-9]+")
_COERCE_NUM_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_OPT_FUNC_END_RE = re.compile(r"\s*(?:</function>)?\s*")
_FOLLOWER_FUNC_PART_RE = re.compile(r"function\s*=\s*([A-Za-z0-9_.\-]*)")
_BARE_OPENER_WS_RE = re.compile(r"\s*[^<>\s]*\s*")
_CALL_NAME_LEAD_RE = re.compile(r"\s*<function=([^<>\n]*)>")
_PARAM_FIND_RE = re.compile(r"<parameter=\s*([^<>\s]+?)\s*>")
_NEXT_CALL_OPEN_RE = re.compile(r"<tool_call>\s*<function=\s*[^<>\s]+\s*>")
_CUT_FUNC_OPEN_RE = re.compile(r"<function=([^<>\s]+)[ \t]*\n")
_IS_FUNC_CALL_RE = re.compile(r"<function=(\s*[^<>\s]+\s*)>")
_IS_FUNC_PARTIAL_RE = re.compile(r"<function=\s*[^<>\s]*\s*")
_JSON_DECODER = json.JSONDecoder()


#: #4701: how much text after a closing sequence is looked at before the value is taken as ended there (a call followed by a long sentence)
CLOSE_LOOKAHEAD_CHARS = 1500


def _close_verdict(after: str, final: bool) -> str:
    """`after` starts with `</function>` and/or `</tool_call>` right after a `</parameter>`.  A file that documents the call format has those
    three tags on lines of its own inside a value (#4701), so the sequence only ends the value when what follows is the end of the turn, another
    call, or prose with no closing tag after it.  "end": the value ends here; "continue": it goes on to the next `</parameter>`; "hold": not
    decidable yet (streaming): wait for more text.  Bounded: the end of the turn (`final`), a new `<tool_call>`, or CLOSE_LOOKAHEAD_CHARS of
    text decide, so a call is never held longer than that."""
    m = _CLOSE_VERDICT_RE.match(after)
    if not m:
        tail = after[len(FUNC_END):].lstrip() if after.startswith(FUNC_END) else after
        if not final and CALL_END.startswith(tail):
            return "hold"                                  # #5040: `</tool_call>` is still arriving: a streamed view must not end the value yet
        if not after.startswith(FUNC_END) or tail.startswith((CALL_START, FUNC_START)):
            return "end"                                   # the call is cut, or the next call follows without this one's `</tool_call>`
        if not final and (CALL_START.startswith(tail) or FUNC_START.startswith(tail)):
            return "hold"                                  # that next opener is still arriving
        # A file in a value (an XML file, a test of a parser) can have `</parameter>` and then `</function>` on the next line, and then
        # its own next element: the wrapped call goes on, so the sequence is part of the value when closing tags follow later (#4701's rule)
        if PARAM_END in tail or FUNC_END in tail or CALL_END in tail:
            return "continue"
        if final or len(tail) > CLOSE_LOOKAHEAD_CHARS:
            return "end"                                   # the call is cut, or its `</tool_call>` was left out before prose: as before
        return "hold"
    rest = after[m.end():].lstrip()
    if not rest:
        return "end" if final else "hold"                  # the usual call: the turn ends right after it
    if rest.startswith(CALL_START):
        return "end"
    if not final and CALL_START.startswith(rest):
        return "hold"                                      # `<tool_c` of a second call is arriving
    if CALL_START in rest:
        return "end"                                       # prose, then another call: this one is complete
    if PARAM_END in rest or CALL_END in rest or FUNC_END in rest:
        return "continue"                                  # prose, then closing tags again: the text was part of the value
    if final or len(rest) > CLOSE_LOOKAHEAD_CHARS:
        return "end"
    return "hold"



def param_end(text: str, final: bool = False, name: str | None = None, hold: bool = True,
              allow_reopen: bool = False, names=None, closer: str | None = None) -> int:
    """Where a parameter value in `text` ends: the first PARAM_END followed (after whitespace) by the next
    PARAM_START or FUNC_END, or by the wrapper's CALL_END when the call's `</function>` was left out (#4427) - the
    same text inside a value (a file that documents the call format, #210) is
    part of the value.  #4078: a close inside a call the value itself quotes (more _QUOTED_OPEN than FUNC_END before
    it), or one followed by the same string parameter `name` again, is part of the value too.  `text` starts at the value.
    #6032 R4: `closer` (`</NAME>` of a value opened as the element `<NAME>`) ends it too, under the same follower rule;
    close_len() says which closer stands at the answer.
    -1: none yet; -2: a candidate whose follower has not arrived (streaming; `final` accepts it)."""
    def nxt(start):
        a = text.find(PARAM_END, start)
        b = text.find(closer, start) if closer else -1
        return a if b < 0 or 0 <= a < b else b
    at = nxt(0)
    if at < 0:
        return -1
    # Incremental prefix counters avoid O(M * N) rescans when a long parameter value holds many `</parameter>` tags.
    q_iter = None
    q_next = None
    q_count = 0
    fe_pos = 0
    fe_count = 0
    fe_len = len(FUNC_END)
    ps_pos = 0
    ps_count = 0
    ps_len = len(PARAM_START)
    pe_pos = 0
    pe_count = 0
    pe_len = len(PARAM_END)
    while at >= 0:
        if q_iter is None:
            q_iter = _QUOTED_OPEN.finditer(text)
            q_next = next(q_iter, None)
        while q_next is not None and q_next.end() <= at:
            q_count += 1
            q_next = next(q_iter, None)
        while True:
            p = text.find(FUNC_END, fe_pos, at)
            if p < 0:
                fe_pos = max(fe_pos, at - fe_len + 1)
                break
            fe_count += 1
            fe_pos = p + fe_len
        if q_count <= fe_count:
            if hold and text.startswith(PARAM_END, at):
                while True:
                    p = text.find(PARAM_START, ps_pos, at)
                    if p < 0:
                        ps_pos = max(ps_pos, at - ps_len + 1)
                        break
                    ps_count += 1
                    ps_pos = p + ps_len
                while True:
                    p = text.find(PARAM_END, pe_pos, at)
                    if p < 0:
                        pe_pos = max(pe_pos, at - pe_len + 1)
                        break
                    pe_count += 1
                    pe_pos = p + pe_len
                if ps_count > pe_count and text.find("\n", text.rfind(PARAM_START, 0, at), at) < 0:
                    # #5756: this `</parameter>` closes a `<parameter=X>` the value itself holds (a file that documents the format) on the same
                    # line, so it is value text.  The model often skips the value's own closer after such a pair: then the call's end (or the
                    # next declared parameter) follows the nested closer, and the value ends AFTER it (close_len is 0 there).
                    skip_to = at + pe_len
                    nafter = text[skip_to:].lstrip()
                    if nafter.startswith((FUNC_END, CALL_END)):
                        verdict = _close_verdict(nafter, final)
                        if verdict == "end":
                            return skip_to
                        if verdict == "hold":
                            return -2
                    elif nafter.startswith(PARAM_START):
                        gt = nafter.find(">")
                        if gt < 0:
                            return skip_to if final else -2
                        if not names or param_name(nafter[ps_len:gt]) in names:
                            return skip_to
                    elif not final and (not nafter or FUNC_END.startswith(nafter) or CALL_END.startswith(nafter) or PARAM_START.startswith(nafter)):
                        return -2                                   # what follows has not arrived
                    at = nxt(at + 1)
                    continue
            after = text[at + close_len(text, at, closer):].lstrip()
            if after.startswith(PARAM_START):
                gt = after.find(">")
                if gt < 0:
                    return at if final else -2
                if not allow_reopen or name is None or after[ps_len:gt].strip() != name:
                    return at
            elif after.startswith((FUNC_END, CALL_END)):          # #4427: the model left out its `</function>`
                verdict = _close_verdict(after, final) if hold else "end"      # hold=False: a call inside the reasoning keeps its old rule
                if verdict == "end":
                    return at
                if verdict == "hold":
                    return -2
            elif after.startswith(FOLLOWERS):                     # #6032 R1: the damaged followers
                return at
            else:
                ff = _follower_form(after)
                if ff:
                    return at
                oa = opener_at(after, names, final) if names else None
                if names and oa not in (None, "pending"):
                    return at                       # #6032 R2: `<NAME>` / `</NAME>` of a declared parameter not set yet
                sf = _stub_follows(after) if names is not None else False
                if names is not None and sf:
                    return at                       # #6032 R5 (recover): the model's empty stub, or a repeated closer
                if not after or PARAM_START.startswith(after) or FUNC_END.startswith(after) or CALL_END.startswith(after) \
                        or any(t.startswith(after) for t in FOLLOWERS) or ff is None \
                        or (names and oa == "pending") \
                        or (names is not None and sf is None):
                    return at if final else -2
        at = nxt(at + 1)
    return -1


def _nested_close(text: str, at: int) -> bool:
    """#5756: the `</parameter>` at `at` closes a `<parameter=` opener inside the value that is still open, on the same line (`<parameter=limit>25</parameter>`).
    The value's own closer comes after a line break, so a closer on the opener's own line is the nested pair's."""
    if text.count(PARAM_START, 0, at) <= text.count(PARAM_END, 0, at):
        return False
    last_open = text.rfind(PARAM_START, 0, at)
    return text.find("\n", last_open, at) < 0


def close_len(text: str, at: int, closer: str | None = None) -> int:
    """#6032 R4: the length of the value closer param_end found at `at`: `</parameter>`, or the element's `</NAME>`.  0 where no closer stands (#5756:
    the value ended after a nested pair whose own closer the model left out)."""
    if text.startswith(PARAM_END, at):
        return len(PARAM_END)
    if closer and text.startswith(closer, at):
        return len(closer)
    return 0


# #6032 R1: what else ends a value after its `</parameter>` (Gyro / Coder-L recordings): the Anthropic XML form's
# `</invoke>` and `<parameter name=` written in place of the call format's own tags, and a garbled `</<`
FOLLOWERS = ("</<", "</invoke>", "<parameter name=")
_DAMAGED_OPENER = re.compile(r"<=[^<>\s]+>")          # `<=NAME>`: a damaged parameter opener
_STRAY_CLOSER = re.compile(r"</(?!parameter>|function>|tool_call>)[^<>\s=/]+>\s*")


def _follower_form(after: str):
    """#6032 R1: `after` (what follows a `</parameter>`, no leading whitespace) starts with a damaged opener `<=NAME>`,
    or with a stray closer `</NAME>` standing where `</function>` belongs (then `</tool_call>`): True; None while it
    may still become one (streaming); False otherwise (a tag of the value itself: the value goes on)."""
    if _DAMAGED_OPENER.match(after):
        return True
    if _DAMAGED_OPENER_PART_RE.fullmatch(after):
        return None
    m = _STRAY_CLOSER.match(after)
    if m:
        rest = after[m.end():]
        if rest.startswith(CALL_END):
            return True
        return None if not rest or CALL_END.startswith(rest) else False
    return None if _STRAY_CLOSER_PART_RE.fullmatch(after) else False


# #6032 R5: the model's empty stub after a value (Gyro / Coder-L recordings): a lone `<` or `</` line, a line of one tag
# (`</head_after>`), either closed by a `</parameter>` or followed by the next opener; and a closer written again
_STUB = re.compile(r"(?:</?[ \t]*\n|<[/=]?[^<>\s=/]+>[ \t]*\n)\s*")
_STUB_NEXT = (PARAM_END, "<parameter=", "</function>", "</tool_call>") + ("</<", "</invoke>", "<parameter name=")


def _stub_follows(after: str):
    """#6032 R5: `after` (what follows a value's `</parameter>`, no leading whitespace) is a closer written again, or
    an empty stub line followed by a closer or an opener: True; None while it may still become one; False otherwise."""
    if after.startswith(PARAM_END):
        return True
    m = _STUB.match(after)
    if m:
        rest = after[m.end():]
        if rest.startswith(_STUB_NEXT):
            return True
        return None if not rest or any(t.startswith(rest) for t in _STUB_NEXT) else False
    return None if _STUB_PART_RE.fullmatch(after) else False


NOT_PARAMS = ("function", "think", "parameter")
_NOT_PARAMS_SET = frozenset(NOT_PARAMS)
_NOT_PARAM_LOWER_SET = frozenset(("null", "none"))


def param_name(opener: str, declared=None) -> str | None:
    """#6032 R1: the parameter a `<parameter=` opener names (`opener`: what follows `=` up to the `>` found): the name
    cut at its first whitespace, `<` or `>` (the model ran a closer or `</think>` into it, or put a space before the
    `>`); None - the value is read and dropped - when that leaves nothing, a placeholder (null / none) or one of the
    call format's own tag names."""
    name = _PARAM_SPLIT_RE.split(opener.lstrip(), maxsplit=1)[0]
    if declared and name in declared:        # #6461: a tool may declare a parameter called `function` (Playwright's browser_evaluate)
        return name
    if not name or name in _NOT_PARAMS_SET or name.lower() in _NOT_PARAM_LOWER_SET:
        return None
    return name


ARGS_START = "<arguments>"


def json_args(s: str, props=None, notes: list | None = None):
    """#6032 R3 (recover): `s` starts with `<arguments>` + a JSON object (Gyro / Coder-L wrote the call's arguments so,
    instead of `<parameter=` tags), closed by `</arguments>`, by the stray `</parameter>` the model wrote, or by
    nothing.  -> (arguments, length read) with each string value of a declared non-string parameter read by its type
    (coerce_value); None while the object is not whole (a call cut inside it is never run with partial strings)."""
    t = s[len(ARGS_START):]
    body = t.lstrip()
    try:
        obj, end = _JSON_DECODER.raw_decode(body)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    tail = _JSON_ARGS_TAIL_RE.match(body, end)
    args = {}
    for k, v in obj.items():
        declared = declared_type((props or {}).get(k))
        if isinstance(v, str) and declared is not None and not _declares(declared, "string"):
            v = coerce_value(v, declared, notes)
            if v is _SKIP:
                continue
        args[k] = v
    return args, len(ARGS_START) + len(t) - len(body) + tail.end()


_COLON_OPENER = re.compile(r"<parameter=([^<>\s:=]+):[ \t]*([^\n<>]*)\n")
_BARE_OPENER = re.compile(r"<(?:/|=)?([^<>\s=/]+)>")
# #5969: the Anthropic XML form's parameter opener written inside the call format's `<function=NAME>` (a declared parameter)
_NAMED_OPENER = re.compile(r'<parameter\s+name\s*=\s*"?([^"<>\s]+)"?\s*>')


def opener_at(s: str, names=None, final: bool = False):
    """#6032 R2: the parameter opener `s` starts with (no leading whitespace), at a point where one may begin (after
    the function opener or a value's `</parameter>`).  -> (name, length, inline value): name None = read and dropped;
    inline value: the colon form's own value, the rest None.  "pending": it may still become one (streaming; `final`
    decides); None: no opener here.
      `<parameter=NAME>`: the call format's own (the name as param_name reads it);
      `<parameter=NAME: value` + line break (no `>` on the line): NAME with that value, quotes around it dropped,
          then its `</parameter>` (Gyro / Coder-L, recorded);
      `<NAME>`, `</NAME>`, `<=NAME>`: an opener of NAME when NAME is in `names` (the call's declared parameters not
          set yet); any other such tag is no opener (a tag of the text, or one R1 drops)."""
    if s.startswith(PARAM_START):
        line = s.split("\n", 1)[0]
        gt = line.find(">")
        if gt >= 0:
            return param_name(s[len(PARAM_START):gt], names), gt + 1, None
        m = _COLON_OPENER.match(s)
        if m:
            value = m.group(2).strip()
            if value.startswith('"'):
                value = value[1:]
                value = value[:-1] if value.endswith('"') else value
            tail = _COLON_TAIL_RE.match(s, m.end())
            if tail is None and not final and PARAM_END.startswith(s[m.end():].lstrip()):
                return "pending"
            return param_name(m.group(1), names), (tail.end() if tail else m.end()), value
        if "\n" not in s:
            # the `>` still arriving, or a long name: held, except that the call's own scan reads it as before when
            # the line ends (a `<parameter=` line with neither `>` nor a colon form is no opener)
            if s.find(">") < 0 and not final:
                return "pending"
            gt = s.find(">")
            return (param_name(s[len(PARAM_START):gt], names), gt + 1, None) if gt >= 0 else None
        return None, len(line), None        # #6032 R5: an opener cut before its `>` (its line ends first): dropped
    if names:
        m = _NAMED_OPENER.match(s)
        if m:                                # #5969: `<parameter name="NAME">` inside a `<function=` call
            return (m.group(1), m.end(), None) if m.group(1) in names else None
        if not final and any(f'<parameter name="{n}">'.startswith(s) or f"<parameter name={n}>".startswith(s)
                             for n in names):
            return "pending"
        m = _BARE_OPENER.match(s)
        if m:
            return (m.group(1), m.end(), None) if m.group(1) in names else None
        if not final and _BARE_OPENER_PART_RE.fullmatch(s) and any(
                n.startswith(s.lstrip("</=")) for n in names):
            return "pending"
    return None


def call_end(text: str, final: bool = False, hold: bool = True, names=None) -> int:
    """Where a tool call's body ends (#210): the `</tool_call>` after the call's own `</function>`, found by walking
    its parameters with param_end, so a value may contain either tag.  -1: not complete yet.  A body that is not in
    the call format ends at the first `</tool_call>`, as before.  #6032 R4 (recover): `names` - the declared
    parameters of the call's tool - lets the walk step over damaged openers and elements as parse_tool_call reads them."""
    remaining = set(names) if names else None
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        # #6032 R2-R5 (recover, the tool's names known): every opener as parse_tool_call reads it - a damaged one, an
        # element, the colon form, one cut before its `>` - so the walk never runs one call's end into the next call
        got = opener_at(s, remaining, final) if remaining is not None and not s.startswith(FUNC_END) else None
        if got == "pending":
            return -1
        if got is not None and got[2] is not None:            # the colon form: its value and closer are read
            if remaining is not None:
                remaining.discard(got[0])
            pos += got[1]
        elif s.startswith("<parameter=") and got is None:
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            pname = param_name(text[pos:gt].split("=", 1)[1], names)
            sub = text[gt + 1:]
            end = param_end(sub, final, pname, hold, allow_reopen=True,
                            names=(remaining - {pname}) if remaining is not None else None)
            if end < 0:
                return -1
            if remaining is not None:
                remaining.discard(pname)
            pos = gt + 1 + end + close_len(sub, end)
        elif got is not None:                                 # #6032 R2 / R4 / R5: any opener, an element too
            pname, length, _ = got
            closer = "</%s>" % pname if pname and s.startswith("<%s>" % pname) else None
            sub = text[pos + length:]
            end = param_end(sub, final, pname, hold, allow_reopen=True,
                            names=(remaining - {pname}) if remaining is not None else None, closer=closer)
            if end < 0:
                return -1
            if remaining is not None:
                remaining.discard(pname)
            pos = pos + length + end + close_len(sub, end, closer)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


_TOOL_CHOICE_STR = frozenset(("auto", "none", "required"))
_TOOL_CHOICE_DIRECT = frozenset(("auto", "none"))
_TOOL_CHOICE_REQ = frozenset(("any", "required"))
_TOOL_CHOICE_NAMED = frozenset(("function", "tool"))


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in either API's shape -> ("auto" | "none" | "required" | "named", name).  OpenAI:
    "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat {"type": "function",
    "name": N}; Anthropic: {"type": "auto" | "any" | "none"} and {"type": "tool", "name": N}.  A value it does not
    know is ("unknown", None)."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        return (tool_choice, None) if tool_choice in _TOOL_CHOICE_STR else ("unknown", None)
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if not isinstance(kind, str):
            return "unknown", None
        if kind in _TOOL_CHOICE_DIRECT:
            return kind, None
        if kind in _TOOL_CHOICE_REQ:
            return "required", None
        if kind in _TOOL_CHOICE_NAMED:
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                return "named", name
    return "unknown", None


def forced_call(tool_choice, tools: list[dict] | None, callable_tools: list[dict] | None = None) -> str | None:
    """`tool_choice` -> the text that opens the call the reply must make, or None (the model decides).
    There is no grammar here: the server writes this opening itself, so the model can only go on with a call.
    "required" / Anthropic "any": any of the tools; a named function: that one.  A value it cannot honour (an
    unknown shape, a name that is not one of the tools, "required" with no tools) is logged and acts as "auto",
    not a 400: a client's odd choice must not stop its request.  "none" is handled by the caller (no tools).
    `callable_tools` (Anthropic: the tools added in the conversation and the deferred ones as well, #5952): a name
    among them may be named too; "required" still picks from the prompt's own list."""
    kind, name = tool_choice_of(tool_choice)
    if kind in ("auto", "none"):
        return None
    names = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if kind == "named" and name not in names and any(
            isinstance(t, dict) and t.get("name") == name for t in callable_tools or []):
        return CALL_START + f"\n<function={name}>\n"
    if kind == "required" and len(names) == 1:     # one tool to call: name it, the model cannot invent another
        kind, name = "named", next(iter(names))
    if kind == "required" and names:               # the model writes "<function=NAME>": from a written "<function=", Qwen3.8 went on with names no tool has
        return CALL_START + "\n"
    if kind == "named" and name in names:
        return CALL_START + f"\n<function={name}>\n"
    print(f"[strata] tool_choice {json.dumps(tool_choice)[:200]} is not supported here (or names no tool of the "
          "request): the model decides, as with \"auto\"", flush=True)
    return None


PARAM_START = "<parameter="


def function_end(text: str) -> int:
    """Where a `<function=NAME>...</function>` at the start of `text` ends (just past `</function>`), walking its
    parameters with param_end like call_end does; -1: not complete (or not in the call format)."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith(FUNC_START):
        return -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(PARAM_START):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:], name=param_name(text[pos:gt].split("=", 1)[1]), hold=False, allow_reopen=True)   # a bare or unwrapped call: the old rule
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            return pos + len(FUNC_END)
        else:
            return -1


_JSON_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)


def json_tool_call(body: str, schemas: dict) -> ToolCall | None:
    """`{"name": N, "arguments": {...}}` (or "parameters", or the arguments as a JSON string) of a declared tool -> its
    call; anything else -> None.  #2037: the object may sit in a Markdown fence (```json ... ```)."""
    body = body.strip()
    m = _JSON_FENCE.match(body)
    if m:
        body = body[m.end():].rstrip()
        body = body[:-3] if body.endswith("```") else body
    try:
        obj = _json_loads(body)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or obj["name"] not in schemas:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = _json_loads(args)
        except ValueError:
            return None
    if args is None:
        args = {}
    return ToolCall(name=obj["name"], arguments=args) if isinstance(args, dict) else None


LENIENT_MAX = 1 << 20           # the longest value lenient_json will try (it is a python loop)


class _Lenient:
    """A JSON reader for the slips a model makes inside an array or object argument (#4427): a trailing or doubled comma,
    single quotes and Python's True/False/None, a bare string between two members of an object (`"status": "pending",
    "in_progress", "pending": false`), brackets left open at the end, extra closers at the end.  It is only asked about
    text json.loads has refused.  It never guesses at a value: a string cut short, an unknown word, a missing colon
    after a key, anything else raises ValueError."""

    _WORDS = {"true": True, "false": False, "null": None, "True": True, "False": False, "None": None}
    _ESC = {'"': '"', "'": "'", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    _TOKEN = re.compile(r"[^\s,\]}:]+")
    _WS_RE = re.compile(r"[ \t\r\n]+")
    _STR_DQ_RE = re.compile(r'[^"\\]+')
    _STR_SQ_RE = re.compile(r"[^'\\]+")

    def __init__(self, text: str):
        self.s, self.i = text, 0
        self.cut_ok = False        # cut_arguments: a string the text ends inside is returned as far as it goes (and `cut` says so)
        self.cut = False

    def peek(self) -> str:
        s = self.s
        m = self._WS_RE.match(s, self.i)
        if m is not None:
            self.i = m.end()
        return s[self.i:self.i + 1]

    def string(self) -> str:
        s, q = self.s, self.s[self.i]
        self.i += 1
        chunk_re = self._STR_DQ_RE if q == '"' else self._STR_SQ_RE
        n = len(s)
        out = []
        while self.i < n:
            m = chunk_re.match(s, self.i)
            if m is not None:
                out.append(m.group(0))
                self.i = m.end()
                if self.i >= n:
                    break
            c = s[self.i]
            if c == q:
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                e = s[self.i:self.i + 1]
                if self.cut_ok and (not e or (e == "u" and n - self.i - 1 < 4 and _HEX_STAR_RE.fullmatch(s, self.i + 1))):
                    self.i = n                      # cut inside an escape: the half escape is not text
                    self.cut = True
                    return "".join(out)
                if e == "u" and _HEX4_RE.fullmatch(s, self.i + 1, self.i + 5):
                    out.append(chr(int(s[self.i + 1:self.i + 5], 16)))
                    self.i += 5
                    continue
                if e not in self._ESC:
                    raise ValueError("bad escape")
                out.append(self._ESC[e])
            else:
                out.append(c)
            self.i += 1
        if self.cut_ok:
            self.cut = True
            return "".join(out)
        raise ValueError("string not closed")

    def value(self, depth: int = 0):
        if depth > 64:
            raise ValueError("too deep")
        c = self.peek()
        if c == "{":
            return self.obj(depth + 1)
        if c == "[":
            return self.arr(depth + 1)
        if c in ('"', "'"):
            return self.string()
        m = self._TOKEN.match(self.s, self.i)
        if not m:
            raise ValueError("no value")
        self.i = m.end()
        if m.group() in self._WORDS:
            return self._WORDS[m.group()]
        return _json_loads(m.group())            # a number, or ValueError

    def obj(self, depth: int):
        self.i += 1
        out: dict = {}
        while True:
            c = self.peek()
            if not c or c == "}":               # (no closer: the brackets were left open at the end)
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            if c not in ('"', "'"):
                raise ValueError("object member")
            key = self.string()
            if self.peek() == ":":
                self.i += 1
                out[key] = self.value(depth)
            elif self.peek() not in (",", "}", ""):     # a bare string where a member belongs is dropped
                raise ValueError("object member")

    def arr(self, depth: int):
        self.i += 1
        out: list = []
        while True:
            c = self.peek()
            if not c or c == "]":
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            out.append(self.value(depth))
            if self.peek() not in (",", "]", ""):
                raise ValueError("array element")


def lenient_json(text: str):
    """The JSON array or object `text` was meant to be, read past the slips of _Lenient; ValueError for anything else
    (and for text that is not an array or object).  Valid JSON is not its business: callers try json.loads first."""
    t = text.strip()
    m = _JSON_FENCE.match(t)
    if m:
        t = t[m.end():].rstrip()
        t = t[:-3].rstrip() if t.endswith("```") else t
    if not t.startswith(("[", "{")) or len(t) > LENIENT_MAX:
        raise ValueError("not an array or object")
    r = _Lenient(t)
    v = r.value()
    if t[r.i:].strip("]}) \t\r\n"):
        raise ValueError("text after the value")
    return v


def cut_arguments(text: str):
    """The members a call's JSON-object arguments got before the output ended inside them (a client replays what it was
    sent, and max_tokens cuts a call short), as a dict: every complete `"key": value` pair, and a string value the text
    ends inside as far as it goes.  A value that is cut short and is not a string (a number, an array, an object) and a
    cut key are left out.  {} when nothing is recoverable (`{`, `{"pa`); None when the text is not an object cut short
    (it does not start with `{` and then a key or the end: `{cut`, prose, a list).
    It reads with _Lenient, so the slips that class forgives (single quotes, a trailing comma) are forgiven here too."""
    t = text.strip()
    if not t.startswith("{") or len(t) > LENIENT_MAX:
        return None
    r = _Lenient(t)
    r.cut_ok = True
    r.i = 1
    first = r.peek()
    if first and first not in ('"', "'"):
        return None                             # `{cut`, `{malformed_json`: not a JSON object cut short, kept as text (#510)
    out: dict = {}
    while True:
        c = r.peek()
        if not c or c == "}":
            break
        if c == ",":
            r.i += 1
            continue
        if c not in ('"', "'"):
            break
        try:
            key = r.string()
            if r.cut or r.peek() != ":":
                break
            r.i += 1
            value = r.value()
        except (ValueError, RecursionError):
            break
        if r.cut:
            if isinstance(value, str):
                out[key] = value
            break
        if r.i >= len(t) and not isinstance(value, str):
            break                               # a number or word the text ends in: it may be cut
        out[key] = value
    return out


def declared_type(prop, depth: int = 0):
    """#2371: a parameter's declared JSON type(s) for coerce_value: its "type", or the union of its anyOf / oneOf
    branches' types (["boolean", "null"] for {"anyOf": [{"type": "boolean"}, {"type": "null"}]}, a nested branch
    included).  None when a branch names no type (a $ref, an open schema): the value is then read as with no schema.
    Callers used to read the top-level "type" only, so a boolean declared through anyOf / oneOf stayed the text "True"."""
    if not isinstance(prop, dict) or depth > 8:
        return None
    t = prop.get("type")
    if t is not None:
        return t
    for key in ("anyOf", "oneOf"):
        branches = prop.get(key)
        if isinstance(branches, list) and branches:
            out = []
            for b in branches:
                bt = declared_type(b, depth + 1)
                if bt is None:
                    return None
                for x in bt if isinstance(bt, list) else [bt]:
                    if x not in out:
                        out.append(x)
            return out[0] if len(out) == 1 else out
    return None


_SKIP = object()          # #5493: coerce_value's "leave this parameter out"
_BOOL_STRS = frozenset(("true", "false"))
_ALIAS_PREFIXES = ("tools.", "functions.", "default_api.")
_MISSPELT_OPENERS = ("<toolcall>", "<tool-call>")
_QUOTE_CHARS = frozenset(('"', "'", "`"))
_OPEN_QUOTE_PREV = frozenset("([{<=:,;")
_REASONING_STATES = frozenset(("reasoning", "content"))
_END_STATES = frozenset(("call", "rcall", "invoke"))
_RECOVER_BODY_STATES = frozenset(("rcall", "json", "invoke"))
_STOP_REASONS = frozenset((None, "stop"))


def _declares(declared, kind: str) -> bool:
    return declared == kind or (isinstance(declared, list) and kind in declared)


def coerce_value(value: str, declared, notes: list | None = None):
    """A non-string parameter's text -> its value by the tool's declared type: JSON when it parses; else an array or an
    object read with lenient_json (a note says so in `notes`); else the text itself, as before.  An array or object that
    arrived as a JSON string of itself is decoded once more.  #5493: a declared non-string parameter written empty or as
    a null placeholder (null / None) is null when its type allows null, else _SKIP (left out, not sent as the text)."""
    if declared == "string" or declared == ["string"]:
        return value
    s = value.strip()
    sl = s.lower() if s else ""
    boolean = declared == "boolean" or (isinstance(declared, list) and "boolean" in declared and "string" not in declared)
    if boolean and sl in _BOOL_STRS:
        return sl == "true"                            # #5979: the model's Python spelling (True / False) of a declared boolean is the boolean
    if declared is not None and not _declares(declared, "string") and (not s or sl in _NOT_PARAM_LOWER_SET):
        return None if _declares(declared, "null") else _SKIP
    try:
        v = _json_loads(value)
    except ValueError:
        if not _declares(declared, "string"):
            # Python-form numbers JSON refuses (+10, 010, .5) are the declared integer / number
            if _declares(declared, "integer") and _COERCE_INT_RE.fullmatch(s):
                return int(s)
            if _declares(declared, "number") and _COERCE_NUM_RE.fullmatch(s):
                n = float(s)
                if math.isfinite(n):
                    return n
        if not value.lstrip().startswith(("[", "{", "`")) or _declares(declared, "string"):
            return value
        try:
            v = lenient_json(value)
        except (ValueError, RecursionError):
            return value
        if notes is not None:
            notes.append("a damaged JSON " + ("array" if isinstance(v, list) else "object") + " argument was read as written")
        return v
    if isinstance(v, str) and (_declares(declared, "array") or _declares(declared, "object")) and v.lstrip().startswith(("[", "{")):
        try:
            return _json_loads(v)
        except ValueError:
            return coerce_value(v, declared, notes)
    return v


def parse_tool_call(body: str, schema: dict | None = None, notes: list | None = None, recover: bool = False) -> ToolCall:
    """`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>` -> ToolCall. Values are JSON-decoded
    when the tool's schema says the parameter is not a string (or, without a schema, when they parse as JSON
    objects/arrays/numbers/booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")].strip()      # `<function= capture>`: the model's stray space
    rest = body[body.index(">") + 1:]
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    args = {}
    if recover:
        rest_s = rest.lstrip()
        if rest_s.startswith(ARGS_START):     # #6032 R3: the arguments as one JSON object
            got = json_args(rest_s, props, notes)
            if got is None:
                raise ValueError("malformed tool call: " + body[:80])
            args.update(got[0])
            rest = rest_s[got[1]:]
        elif rest_s.startswith("{"):
            # #6022 (recover): `<function=T>{"k": v}</function>` - a JSON object as the body is the call's arguments (it was run with none)
            got = json_args(ARGS_START + rest_s, props, notes)
            if got is not None and _OPT_FUNC_END_RE.fullmatch(rest_s, got[1] - len(ARGS_START)):
                args.update(got[0])
                rest = ""
    openers = dropped = 0
    while True:
        # #6032 R2 (recover): where a parameter may begin, a damaged opener of a declared parameter not set yet
        # counts (opener_at); anything else is skipped to the next `<parameter=`, as before
        unset = {n for n in props if n not in args} if recover else None
        s = rest.lstrip()
        got = opener_at(s, unset, final=True) if (recover and not s.startswith(PARAM_START)) else None
        if got is None:
            if "<parameter=" not in rest:
                break
            rest = rest[rest.index("<parameter="):]
            if recover:
                got = opener_at(rest, unset, final=True)
            if got is None:                                  # the old reading (a `<parameter=` with no `>` raises)
                got = (param_name(rest[len(PARAM_START):rest.index(">")], props), rest.index(">") + 1, None)
            s = rest
        pname, length, inline = got
        openers += 1
        dropped += pname is None
        closer = "</%s>" % pname if recover and pname and s.startswith("<%s>" % pname) else None   # #6032 R4: an element
        rest = s[length:]
        declared = declared_type(props.get(pname)) if pname else None
        if inline is not None:                               # the colon form carries its value on the opener's line
            value = inline
        else:
            # #5493: a close followed by the same name again is part of a STRING value (#4078); a non-string parameter
            # written twice is two writes of it, and the later one counts
            end = param_end(rest, final=True, name=pname, allow_reopen=(declared is None or _declares(declared, "string")),
                            names={n for n in props if n not in args and n != pname} if recover else None, closer=closer)
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + close_len(rest, end, closer):] if end >= 0 else ""
            if value.startswith("\n"):
                value = value[1:]
            if value.endswith("\n"):
                value = value[:-1]
        v = coerce_value(value, declared, notes) if pname else _SKIP
        if v is not _SKIP:
            args[pname] = v
    if recover and openers and dropped == openers and not args:
        # #6032 R5: every parameter the model began was unreadable (an opener cut before its `>`, a stub): the call is
        # not run with no arguments at all - it goes back as the text it is
        raise ValueError("malformed tool call: no readable parameter: " + body[:80])
    if recover and unwrap_arguments(args, props):
        args = args["arguments"]
    return ToolCall(name=name, arguments=args)


def unwrap_arguments(args: dict, props: dict) -> bool:
    """#5804 (recover): the model wrote the whole argument object as one `<parameter=arguments>` (a JSON object) and the tool has no parameter of that
    name: that object is the call's arguments.  True when `args` is exactly that one parameter."""
    return list(args) == ["arguments"] and isinstance(args["arguments"], dict) and "arguments" not in props


RCALL_MAX = 32768        # the most of a `<tool_call>` inside the reasoning that is held while waiting for its end (#804)



class _AliasMap(dict):
    """#5904 + #10785 + #10919: tool-name alias map that normalizes invisible Unicode format characters
    (category Cf, e.g. U+200B ZERO WIDTH SPACE) on lookup while rejecting ambiguous collisions."""
    _INVISIBLE_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff\u00ad")

    def __init__(self, mapping=(), *, declared=()):
        super().__init__(mapping)
        self._declared = frozenset(k for k in declared if isinstance(k, str))

    @classmethod
    def _is_invisible(cls, ch: str) -> bool:
        return ch in cls._INVISIBLE_CHARS or unicodedata.category(ch) == "Cf"

    @classmethod
    def _candidates(cls, name):
        if not isinstance(name, str):
            return (name,)
        if not any(cls._is_invisible(c) for c in name):
            return (name,)
        stripped = "".join(c for c in name if not cls._is_invisible(c))
        out = [name]
        if stripped not in out:
            out.append(stripped)
        for sep in (".", "_", " "):
            parts: list[str] = []
            in_cf = False
            for ch in name:
                if cls._is_invisible(ch):
                    if not in_cf:
                        parts.append(sep)
                        in_cf = True
                else:
                    parts.append(ch)
                    in_cf = False
            cand = "".join(parts)
            if cand not in out:
                out.append(cand)
        return tuple(out)

    def _resolve_invisible(self, name):
        if not isinstance(name, str):
            return None
        if name in self._declared:
            return name
        exact = dict.get(self, name, None)
        if exact is not None:
            return exact
        cands = self._candidates(name)
        if len(cands) <= 1:
            return None
        targets: set[str] = set()
        for c in cands[1:]:
            if c in self._declared:
                targets.add(c)
            else:
                value = dict.get(self, c, None)
                if value is not None:
                    targets.add(value)
        return next(iter(targets)) if len(targets) == 1 else None

    def get(self, name, default=None):
        resolved = self._resolve_invisible(name)
        return resolved if resolved is not None else default

    def __contains__(self, name):
        return self._resolve_invisible(name) is not None


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    display_filter = None
    parse_tools = True

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        self._final = False
        self._special_think_tail: int | None = None
        self.schemas = {t.get("name"): t for t in tools or []}
        # #4663: the request defers tools (Anthropic's tool search, see anthropic_tools): the client holds back more tools
        # than it declares, so a call for an undeclared name is a call too - Claude Code runs it, where text ended the turn.
        self.deferred = deferred
        # #804/#3075: in the answer too, a call counts only for a tool the request declared.  With tools declared a
        # call for another name stays text (the Responses spelling `namespace__tool` of a `namespace.tool` counts as
        # that tool); `declared_only` extends the rule to a request that declared none (Chat Completions, Anthropic:
        # the client has no tool to run).  The Responses route leaves it off: a Codex compaction request keeps its
        # conversation's tools in the prompt only, and its calls come back as before.
        self.declared_only = declared_only
        # A declared namespace.member tool is also accepted as namespace__member (PR #3556),
        # namespace=member (Qwen writes the <function= tag's equals sign into the name),
        # namespace_member (one underscore dropped), and the bare member when exactly one
        # declared tool has it. Only an unambiguous alias counts, and an exactly declared
        # name always wins over an alias.
        aliases = {}
        schema_names = []
        for name in self.schemas:
            if not isinstance(name, str):
                continue
            schema_names.append(name)
            has_dot = "." in name
            has_dunder = "__" in name
            if has_dot:
                namespace, member = name.rsplit(".", 1)
                for alias in (f"{namespace}__{member}", f"{namespace}={member}",
                              f"{namespace}_{member}", member):
                    aliases.setdefault(alias, set()).add(name)
            if has_dunder:
                # #3796: collapsed `__` -> `_`, and #5281: last segment only
                aliases.setdefault(name.replace("__", "_"), set()).add(name)
                last = name.rsplit("__", 1)[1]
                if last:
                    aliases.setdefault(last, set()).add(name)
            if name:
                # #4751: PTC harness prefixes
                for prefix in _ALIAS_PREFIXES:
                    aliases.setdefault(prefix + name, set()).add(name)
                if not has_dot:
                    if name.startswith("mcp__"):
                        rest = name[5:]
                        if "__" in rest:
                            aliases.setdefault(rest, set()).add(name)
                            aliases.setdefault("mcp__" + rest.rsplit("__", 1)[1], set()).add(name)
                    elif not has_dunder:
                        aliases.setdefault("mcp__" + name, set()).add(name)
        # Upstream #11406: accept a complete underscore-delimited prefix only
        # if it resolves uniquely. Existing namespace aliases and exact names win.
        prefixes = {}
        for name in schema_names:
            if "." in name or "__" in name:
                continue
            for index, ch in enumerate(name):
                if ch == "_" and index >= 3:
                    prefix = name[:index]
                    if prefix not in aliases and prefix not in self.schemas:
                        prefixes.setdefault(prefix, set()).add(name)
        aliases.update(prefixes)
        self.aliases = _AliasMap({alias: next(iter(names)) for alias, names in aliases.items()
                        if len(names) == 1 and alias not in self.schemas}, declared=self.schemas)
        self._schema_names = tuple(schema_names)
        self._callable_names = self._schema_names + tuple(self.aliases)
        self.unread = 0              # #3441: `<tool_call>` blocks that opened like a call and were returned as text
        self.unread_names: list[str] = []   # the names (first few) of those that named a tool the request did not declare
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        # #804/#1058: calls found inside the reasoning wait here as [raw text, ToolCall | None] until the turn shows
        # they were acts: only whitespace (or more calls) after them, then the end of the turn or `</think>`.  The
        # reasoning text before them is tracked (code fence, inline code, current line) to tell an act from a quote.
        self.pending: list[list] = []  # [raw call, parsed call or None, optional whitespace buffer]
        self.rescued = 0             # calls delivered from the reasoning
        self.notes: list[str] = []   # #4427: what was repaired in the arguments of the calls (a damaged JSON array or object)
        self.after_think = False     # #4077: the reasoning ended at a bare `</think>` (a second one in the answer is a stray)
        self.stray_think = 0         # ... and the strays of that kind dropped from the answer
        self.refused = 0             # declared calls kept as reasoning text (quoted, or the turn was cut)
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False   # #4703: the line before was blank / this is inside an indented (4-space) code block
        # recover (on in the server since 0.2.8, off for a bare OutputParser; the config's "tool_call_recovery": false turns it off): a declared tool's call written next to the template's
        # form is the call - `<parameter=NAME>` as the opener, JSON inside <tool_call>, a bare <function=NAME> at the
        # start of a line outside code, or a second call in the same <tool_call> (which otherwise merges into one).
        self.recover = recover
        self.bare = False            # the call being read opened with <function= alone (no <tool_call> around it)
        self.rbare = False           # #5804: the call held in the reasoning ("rcall") opened with <function= alone
        self.batch = False           # the call being finished is followed by another in the same wrapper
        self._final = False          # #4701: the turn has ended: a call held for what might follow it is decided now
        self._body_tail = None       # plain fragments of an opaque call; self.buf holds its non-empty prefix
        self._held = ""              # #5276/#5409: the end of a misspelt opener or a prefixed name still arriving (see _prefixed)
        self._reset_scan()

    @property
    def clean(self) -> bool:
        """Nothing is held back: a clean point to stop the thinking at (a parser that rewrites the model's text also counts
        what it holds; #4686: so does a call body moved out of the buffer while it streams)."""
        return not self.buf and not self._held and not self._scan_parts

    def _ok_at(self, p: int) -> bool:
        """self.buf[p] would open a call: at the start of a line, outside a code fence and inline code."""
        snap = self._snap()
        self._track(self.buf[:p])
        ok = self._opener_ok()
        self._restore(snap)
        return ok

    def _opens_at(self, p: int) -> bool:
        """self.buf[p] would open a call as `<tool_call>` does: in the reasoning at the start of a line outside code, in the answer
        anywhere outside code (a fence, inline code, an indented block)."""
        if self.state == "reasoning":
            return self._ok_at(p)
        snap = self._snap()
        self._track(self.buf[:p])
        ok = not self._in_code()
        self._restore(snap)
        return ok

    def _callable(self, name: str) -> bool:
        """#3075: may a call for `name` be a call?  A tool the request declared (or its Responses spelling); with
        none declared, only where `declared_only` is off."""
        if not self.schemas:
            return not self.declared_only
        return name in self.schemas or name in self.aliases or self.deferred

    def _loose_open(self, after: str):
        """#3441: `after` (text after a `<tool_call>`, whitespace dropped) opens a call in a drifted form that names a
        declared tool -> (name, length of the opener); "wait" while it may still become one; None otherwise."""
        m = _LOOSE_OPEN.match(after)
        if m:
            name = m.group(1)
            return (name, m.end()) if self._callable(name) else None
        if ">" in after or "\n" in after or not after.startswith("<"):
            return None
        if _LOOSE_PART.match(after):
            bare = after[1:].strip().lstrip("=").strip()
            if after[1:].lstrip().startswith(("=", "function")):
                return "wait"
            if any(k.startswith(bare) for k in self._callable_names):
                return "wait"
        return None

    def _follower(self, after: str) -> str:
        """recover: what a `<tool_call>` followed (after whitespace) by `after` opens: "call" (`<function=`), "param"
        (a declared tool's name written as `<parameter=NAME>`), "json" (`{`), "wait" (not decided yet) or "text"."""
        if after.startswith(FUNC_START):
            return "call"
        missing = _MISSING_FUNC_OPEN.match(after)
        if missing:
            return "missing" if self._callable(missing.group(1)) else "text"
        if "\n" not in after:
            partial = after.strip()
            if partial and "function=".startswith(partial):
                return "wait"
            m = _FOLLOWER_FUNC_PART_RE.fullmatch(partial)
            if m and any(name.startswith(m.group(1)) for name in self._schema_names):
                return "wait"
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                return "wait" if "\n" not in after else "text"
            return "param" if after[len(PARAM_START):gt] in self.schemas else "text"
        if after.startswith("{"):
            return "json" if self.schemas else "text"
        if after.startswith("```") or (after and "```".startswith(after)):
            # #2037: the JSON call inside a Markdown fence (```json ... ```) in the explicit wrapper
            m = _JSON_FENCE.match(after)
            if m:
                rest = after[m.end():]
                if rest.startswith("{"):
                    return "json" if self.schemas else "text"
                return "wait" if not rest else "text"
            return "wait" if "\n" not in after else "text"
        if not after or FUNC_START.startswith(after) or PARAM_START.startswith(after):
            return "wait"
        return "text"

    def _bare_opener(self) -> tuple[int, bool]:
        """recover: the first `<function=` in self.buf that opens a call without the wrapper (start of a line, outside
        code, a declared tool) -> (position, decided); (-1, False) for none.  A name still arriving is undecided."""
        p = self.buf.find(FUNC_START)
        while p >= 0:
            if self._ok_at(p):
                gt = self.buf.find(">", p)
                raw_name = self.buf[p + len(FUNC_START):gt if gt >= 0 else len(self.buf)]
                name = raw_name.strip()
                name = self.aliases.get(name, name)
                if gt < 0 and _BARE_OPENER_WS_RE.fullmatch(raw_name):
                    return p, False
                if gt >= 0 and name in self.schemas:
                    return p, True
            p = self.buf.find(FUNC_START, p + 1)
        return -1, False

    def _dialect_opener(self):
        """#6022 (recover): where Claude's dialect starts without the template's wrapper in the answer: `<function_calls>` followed by an `<invoke name="T">` of a
        declared tool (outside code), or such an `<invoke name="T">` alone at the start of a line that ends its line.  -> (position, "fc" | "invoke" | "hold") or None;
        "hold": the opener or its name is still arriving."""
        found = None
        for tag in (FUNCTION_CALLS_START, "<invoke "):
            p = self.buf.find(tag)
            while p >= 0 and (found is None or p < found[0]):
                if tag == "<invoke ":
                    ok = self._ok_at(p)
                    rest = self.buf[p:]
                else:
                    ok = self._opens_at(p)
                    rest = self.buf[p + len(tag):].lstrip()
                    if ok and not rest:
                        found = (p, "hold")
                        break
                if ok:
                    m = _INVOKE_OPEN.match(rest)
                    if m:
                        line_end = rest[m.end():].lstrip(" \t")[:1]
                        if tag == "<invoke ":
                            if not line_end:
                                found = (p, "hold")
                                break
                            if line_end == "\n" and self._callable(m.group(1)):
                                found = (p, "invoke")
                                break
                        elif self._callable(m.group(1)):
                            found = (p, "fc")
                            break
                    elif _INVOKE_PART.match(rest) and "\n" not in rest:
                        found = (p, "hold")
                        break
                p = self.buf.find(tag, p + 1)
        return found

    def _bare_in_reasoning(self):
        """#5804 (recover): a `<function=NAME>` of a declared tool that opens a call in the reasoning without its wrapper (start of a line, outside code)
        -> (position, decided), None for none; a name still arriving is undecided."""
        b, decided = self._bare_opener()
        return (b, decided) if b >= 0 else None

    @property
    def line(self) -> str:
        """Materialize the current line only for a decision, newline, or state snapshot."""
        if self._line_blocks is not None:
            self._line_blocks.extend(self._line_parts)
            self._line_parts = ["".join(self._line_blocks)]
            self._line_blocks = None
        elif len(self._line_parts) > 1:
            self._line_parts = ["".join(self._line_parts)]
        return self._line_parts[0] if self._line_parts else ""

    @line.setter
    def line(self, text: str):
        self._line_parts = [text] if text else []
        self._line_blocks = None

    def _track(self, text: str) -> str:
        """Follow the reasoning text that has gone out: the open code fence, the current line and the inline-code
        parity of the paragraph.  Returns the text."""
        # Most token fragments stay on the current line. Fence and line
        # bookkeeping happens only when a newline completes that line.
        if "\n" not in text:
            if text:
                self._line_parts.append(text)
                if len(self._line_parts) == 64:
                    # Release small fragment objects in bounded groups. Completed
                    # blocks are never recopied until the full line is requested.
                    if self._line_blocks is None:
                        self._line_blocks = []
                    self._line_blocks.append("".join(self._line_parts))
                    self._line_parts.clear()
            return text
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line = self.line + part if self._line_parts or self._line_blocks else part
                self._line_parts.clear()
                self._line_blocks = None
                s = line.lstrip()
                was_fenced = bool(self.fence)
                if self.fence:
                    # #4702: a fence is closed only by a line of at least as many of the same character as opened it (CommonMark), so a
                    # ``` example inside a ```` file stays inside it
                    run = len(s) - len(s.lstrip(self.fence[0]))
                    if run >= len(self.fence):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0] * (len(s) - len(s.lstrip(s[0])))
                elif not s:
                    self.ticks = 0
                elif self.ticks % 2:
                    self.ticks = (self.ticks + line.count("`")) % 2      # a span opened at a line's end goes on until closed
                else:
                    # #4923 (the app lane's and FIX-ENG's fixes were the same rule; one form is kept): an unmatched backtick
                    # followed by prose on its line ("Let me use `run_commands to check.") is a stray marker, not the opening
                    # of a code span that goes on into the next line and hides every later call.  A span does go on from a
                    # backtick at the end of its line ("Use `" and the example on the next line) or one immediately followed
                    # by a tag ("Use `<tool_call>`"), the two shapes #804/#1058 keep as text.
                    # #4923: the odd count of a line with one unpaired backtick in its text ("use `run_commands to check") was carried to the end
                    # of the paragraph, so every `<tool_call>` after it read as quoted inline code and the turn ended with no call.  Only a
                    # backtick that ends its line, or is followed on it by markup (`<tool_call>`), opens a span that goes on to the next line
                    # (the quote "`" + line break + call + "`").
                    self.ticks = 1 if line.count("`") % 2 and line[line.rfind("`") + 1:].strip()[:1] in ("", "<") else 0
                # #4703: an indented (4 spaces or a tab) code block starts after a blank line and goes on until a line that is not indented
                if was_fenced or self.fence:
                    self._prev_blank = self._indented = False
                elif not s:
                    self._prev_blank = True
                elif line.startswith(("    ", "\t")):
                    self._indented = self._prev_blank or self._indented
                    self._prev_blank = False
                else:
                    self._prev_blank = self._indented = False
            else:
                if part:
                    self._line_parts.append(part)
        return text

    def _opener_ok(self) -> bool:
        """The reasoning text so far puts a `<tool_call>` at the start of a line, outside a code fence and outside
        inline code (`_in_code`)."""
        return not self.fence and not self.line.strip() and self.ticks % 2 == 0 and not self._in_indented_block()

    def _in_indented_block(self) -> bool:
        """#4703: the current line is part of an indented code block: four spaces or a tab, after a blank line or another such line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.ticks, self._prev_blank, self._indented)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.ticks, self._prev_blank, self._indented = snap

    def _reset_track(self) -> None:
        self.fence, self.line, self.ticks = "", "", 0
        self._prev_blank = self._indented = False

    def _in_code(self) -> bool:
        """The text so far leaves the next character inside a code fence, inline code or an indented code block."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1 or self._in_indented_block()

    def _quoted_think_end(self, i: int) -> bool | None:
        """#537: the `</think>` at self.buf[i] is the model quoting the tag while it thinks, not the end of the
        thinking: written right after an OPENING quote or backtick and followed by anything but a line break, as in
        `</think>` or "</think>...", or closed by the same quote right after it.  A quote that closes a sentence
        (`...number only."</think>2`) is no quoting of the tag: GLM ends short reasoning that way and answers on the
        same line, which the old test kept as reasoning, leaving the answer empty.  None while the character after the
        tag has not arrived."""
        head = self.line + self.buf[:i]
        before = self.buf[i - 1] if i else self.line[-1:]
        after = self.buf[i + len(THINK_END):]
        if before not in _QUOTE_CHARS:
            # #6218 + v0.2.38 (046799b2): a backtick span the model opened (an odd count in the paragraph so far) that
            # the tag sits inside; never swallow a fenced code block (```) starting right after </think>.
            if (head.rstrip().endswith("`") or not head.strip()) and (self.ticks + head.count("`")) % 2 == 1:
                after_s = after.lstrip()
                if not after_s:
                    return None
                if not self._final and after_s in ("`", "``"):
                    return None
                return after_s.startswith("`") and not after_s.startswith("```")
            return False
        # #5605 + v0.2.38 (046799b2): a quote that CLOSES a sentence is not the opening of a quotation the tag is in,
        # and a fenced code block (```) right after </think> is always the start of the answer, never a closing backtick.
        if not after:
            return None
        after_s = after.lstrip(" \t")
        if before == "`":
            if not self._final and after_s in ("`", "``"):
                return None
            if after_s.startswith("```"):
                return False
        def _count_unescaped(s: str, ch: str) -> int:
            n = 0
            i = 0
            while i < len(s):
                if s[i] == "\\":
                    i += 2
                    continue
                if s[i] == ch:
                    n += 1
                i += 1
            return n

        # A closing quote after a space still closes the quotation, not the tag.
        if before == '"' and _count_unescaped(head.rsplit("\n", 1)[-1], before) % 2 == 0:
            return False
        if before == "`":
            run = len(head) - len(head.rstrip("`"))
            code_closed = after_s.startswith("`" * run) and not after_s.startswith("```")
            if run == 2 and after_s.startswith("``") and after_s.count("`") > run:
                code_closed = False
            if code_closed:
                return True
        if after[0] == before:                       # "</think>" / `</think>`: the tag inside a pair of quotes
            if before in ('"', "'") and _count_unescaped(head, before) % 2 == 0:
                return False
            return True
        prev = head[-2:-1]
        is_str_prefix = (before in ('"', "'") and prev.lower() in ("r", "u", "b", "f") and (len(head) < 3 or not head[-3].isalnum()))
        if prev and not is_str_prefix and not prev.isspace() and prev not in _OPEN_QUOTE_PREV:
            return False
        return after[0] not in "\r\n"

    def _stray_think_at(self) -> int:
        """#4077: where self.buf has a `</think>` at the start of a line, in the answer of a turn whose reasoning
        already ended at one; -1 for none.  A fence or backtick is no reason to keep it: the reasoning may have left
        one open, and the answer's own tracking of code is wrong from there on."""
        buf = self.buf
        k = buf.find(THINK_END)
        while k >= 0:
            nl = buf.rfind("\n", 0, k)
            if nl >= 0:
                if not buf[nl + 1:k].strip():
                    return k
            elif not self.line.strip() and not buf[:k].strip():
                return k
            k = buf.find(THINK_END, k + 1)
        return -1

    def _release(self, deliver: bool) -> list[Event]:
        """Settle the calls waiting in self.pending: events for real calls, or all of it back as reasoning text."""
        out = []
        for raw, call, space in self.pending:
            if call is not None and deliver:
                out.append(self._emit_call(call))
                self.rescued += 1
            elif call is None or not deliver:
                if call is not None:
                    self.refused += 1
                if space is not None:
                    raw = "".join((raw, space.getvalue()))
                if raw:
                    out.append(Event("reasoning", self._track(raw)))
        self.pending = []
        return out

    def _reset_scan(self):
        self._call_end_checked = 0   # closing-tag search progress for the current wrapped call
        self._function_end_checked = 0
        self._scan_parts = []        # consumed call body, kept in chunks until the final call needs the whole text
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> function_done -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.sheld: dict = {}        # #5493: the non-string parameters, sent when the call closes (a later write wins)
        self.sset: set = set()       # #6032 R2: the parameters set so far (a damaged opener counts only for the others)
        self.snames = None           # ... the declared ones not set yet, for the current value's end (recover only)
        self.scloser = None          # #6032 R4: `</NAME>` when the current value was opened as the element `<NAME>`
        self.spname = None
        self.sraw_pname = ""
        self.svstart = 0
        self._sstream = None
        self._sstream_prefix = ""
        self.sraw_checked = 0        # characters of the current raw value checked for an end tag

    def _restore_scan_body(self) -> None:
        """Put compacted call text back before a structural walk or the final parse."""
        if not self._scan_parts:
            return
        prefix = "".join(self._scan_parts)
        shift = len(prefix)
        self.buf = prefix + self.buf
        self.sp += shift
        if self.ss == "str" and self.sval_started:
            self.svstart += shift
        if self._call_end_checked >= 0:
            self._call_end_checked += shift
        if self._function_end_checked >= 0:
            self._function_end_checked += shift
        self._scan_parts.clear()

    def _compact_scan_body(self) -> None:
        """Move streamed, consumed call text out of the string that grows on every token."""
        cut = self.sp
        if self.ss == "str" and self.sval_started:
            # the open string value is walked from its start (param_end over buf[svstart:]) each time a closer may have arrived: its text stays in
            # self.buf, so only what lies before it can move out (cutting at sp left svstart negative: buf[svstart:] then read the end of the
            # buffer, and the value's </parameter> was not seen once the scan position passed 4096)
            cut = min(cut, self.svstart)
        if cut < 4096:
            return
        self._scan_parts.append(self.buf[:cut])
        self.buf = self.buf[cut:]
        self.sp -= cut
        if self.ss == "str" and self.sval_started:
            self.svstart -= cut
        if self._call_end_checked >= 0:
            self._call_end_checked = max(0, self._call_end_checked - cut)
        if self._function_end_checked >= 0:
            self._function_end_checked = max(0, self._function_end_checked - cut)

    def _function_end(self) -> int:
        """Run the full function walk only when newly appended text contains a possible closer."""
        start = max(0, self._function_end_checked - len(FUNC_END) + 1)
        if self.buf.find(FUNC_END, start) < 0:
            self._function_end_checked = len(self.buf)
            return -1
        self._restore_scan_body()
        end = function_end(self.buf)
        self._function_end_checked = -1 if end >= 0 else len(self.buf)
        return end

    def _call_names(self):
        """#6032 R4 (recover): the declared parameters of the tool the call in self.buf names, for call_end's walk."""
        if not self.recover:
            return None
        m = _CALL_NAME_LEAD_RE.match(self.buf)
        if not m:
            return None
        name = m.group(1).strip()
        name = self.aliases.get(name, name)
        props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
        return set(props) or None

    def _wrapped_call_end(self) -> int:
        # Without a closing tag the structural walk cannot finish. Search only
        # newly appended text plus enough overlap for a tag split across feeds.
        # A literal closing tag inside a value needs structural disambiguation:
        # once a candidate appears, restore compacted text for the structural walk. If it was a literal tag in a
        # value, wait for another newly appended candidate instead of walking the unchanged body for every token.
        if self._call_end_checked >= 0:
            start = max(0, self._call_end_checked - len(CALL_END) + 1)
            if self.buf.find(CALL_END, start) < 0:
                self._call_end_checked = len(self.buf)
                return -1
        self._restore_scan_body()
        names = self._call_names()
        end = call_end(self.buf, self._final, names=names)
        # #4701: a complete closing sequence may be waiting for lookahead or finish(), not another closing tag.
        pending = end < 0 and not self._final and call_end(self.buf, final=True, names=names) >= 0
        self._call_end_checked = -1 if end >= 0 or pending else len(self.buf)
        return end

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            # The raw scanner can rule out a closer in the new tail before
            # copying the held value. Other states already need the suffix.
            rest = self.buf[self.sp:] if self.ss != "raw" else ""
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                raw_name = rest[a + 10:b]
                name = raw_name.strip()
                name = self.aliases.get(name, name)
                if raw_name != raw_name.strip() and name not in self.schemas:
                    return out
                self.scall = ToolCall(name=name, arguments={})
                props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                self.sdeclared = {k: declared_type(v) for k, v in props.items()}
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                got = None
                if self.recover and stripped.startswith("{") and not self.sset:
                    # #6022: `<function=T>{"k": v}</function>`: the JSON object is the call's arguments (as parse_tool_call reads it), held until whole
                    props = ((self.schemas.get(self.scall.name) or {}).get("parameters") or {}).get("properties") or {}
                    whole = json_args(ARGS_START + stripped, props)
                    if whole is None:
                        return out
                    tail = stripped[whole[1] - len(ARGS_START):].strip()
                    if tail == "" or tail.startswith(FUNC_END) or FUNC_END.startswith(tail):
                        for k, v in whole[0].items():
                            self.sheld.pop(k, None)
                            self.sheld[k] = v
                            self.sset.add(k)
                        self.sp += whole[1] - len(ARGS_START)
                        continue
                if self.recover and (stripped.startswith(ARGS_START) or (stripped and ARGS_START.startswith(stripped))):
                    # #6032 R3: the arguments as one JSON object: held until it is whole, then sent with the call's
                    # other non-string values when it closes (as parse_tool_call reads it); a cut one sends nothing
                    props = ((self.schemas.get(self.scall.name) or {}).get("parameters") or {}).get("properties") or {}
                    whole = json_args(stripped, props) if stripped.startswith(ARGS_START) else None
                    if whole is None:
                        return out
                    for k, v in whole[0].items():
                        self.sheld.pop(k, None)
                        self.sheld[k] = v
                        self.sset.add(k)
                    self.sp += whole[1]
                    continue
                if self.recover and not stripped.startswith(FUNC_END):
                    # #6032 R2: the opener parse_tool_call reads here (a damaged one of a declared parameter not set
                    # yet, or the colon form); other text up to the next `<parameter=` is skipped, as there
                    got = opener_at(stripped, set(self.sdeclared) - self.sset, self._final)
                    if got == "pending":
                        return out
                    if got is None and not stripped.startswith("<parameter="):
                        k = stripped.find("<parameter=")
                        if k < 0:
                            return out          # trailing text, or a tag still arriving: wait
                        self.sp += k
                        continue
                if got is not None or stripped.startswith("<parameter="):
                    if got is None:
                        b = stripped.find(">")
                        if b < 0:
                            return out
                        got = (param_name(stripped[11:b], self.sdeclared), b + 1, None)  # #6032 R1: as parse_tool_call names it
                    pname, length, inline = got
                    self.sp += length
                    self.sraw_pname = pname
                    self.spname = pname
                    self.snames = (set(self.sdeclared) - self.sset - {pname}) if self.recover else None
                    # #6032 R4: a value opened as the element `<NAME>` may end at `</NAME>` (as parse_tool_call reads it)
                    self.scloser = "</%s>" % pname if self.recover and pname and stripped.startswith("<%s>" % pname) else None
                    if inline is not None:      # the colon form: its value is on the opener's line
                        declared = self.sdeclared.get(pname) if pname else None
                        v = coerce_value(inline, declared) if pname else _SKIP
                        if v is not _SKIP and declared == "string":
                            if self.display_filter is not None:
                                v = self.display_filter.convert_value(pname, v)
                            args(("" if self.sfirst else ",") + _JSON_UTF8_ENCODER.encode(pname) + ":"
                                 + _JSON_UTF8_ENCODER.encode(v))
                            self.sfirst = False
                            self.sset.add(pname)
                        elif v is not _SKIP:
                            self.sheld.pop(pname, None)
                            self.sheld[pname] = v
                            self.sset.add(pname)
                        continue
                    if pname is not None and self.sdeclared.get(pname) == "string":
                        self.sset.add(pname)
                        args(("" if self.sfirst else ",") + _JSON_UTF8_ENCODER.encode(pname) + ':"')
                        self.sfirst = False
                        self.ss, self.sval_started = "str", False
                        self._sstream = (self.display_filter.new_stream()
                                         if self.display_filter is not None and self.display_filter.is_display_field(pname)
                                         else None)
                        self._sstream_prefix = ""
                    else:
                        self.ss = "raw"
                        self.sraw_checked = 0
                elif stripped.startswith("</function>"):
                    self.sp += len("</function>")
                    self.ss = "function_done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                # the walk starts at the value (a quoted call's opener counts); only a close in the new text can end it
                closers = (PARAM_END, self.scloser) if self.scloser else (PARAM_END,)
                end = param_end(self.buf[self.svstart:], self._final, name=self.spname, allow_reopen=True,
                                names=self.snames, closer=self.scloser) if any(c in rest for c in closers) else -1
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    piece = self._stream_display_finish(value) if self._sstream is not None else value
                    args(_JSON_UTF8_ENCODER.encode(piece)[1:-1] + '"')
                    self.sp += end + close_len(rest, end, self.scloser)
                    self.ss = "between"
                    continue
                # an undecided </parameter> (-2) is held from its start, like a tag still arriving
                safe = min((k for k in (rest.find(c) for c in closers) if k >= 0), default=0) if end == -2 \
                    else len(rest) - self._hold(rest, closers)
                if safe > 0 and rest[safe - 1] == "\n":   # may be the trailing newline before </parameter>
                    safe -= 1
                if safe > 0:
                    chunk = rest[:safe]
                    if self._sstream is not None:
                        chunk = self._stream_display_feed(chunk)
                    if chunk:
                        args(_JSON_UTF8_ENCODER.encode(chunk)[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                declared = self.sdeclared.get(self.sraw_pname)
                closers = (PARAM_END, self.scloser) if self.scloser else (PARAM_END,)
                if not self._final:
                    # A raw (non-string) value is held until its end tag. Check only the new
                    # tail (with enough overlap for a split tag); a candidate runs the full
                    # structural walk below, so ambiguous nesting and finish behave as before.
                    overlap = max(len(c) for c in closers) - 1
                    search_from = self.sp + max(0, self.sraw_checked - overlap)
                    if all(self.buf.find(c, search_from) < 0 for c in closers):
                        self.sraw_checked = len(self.buf) - self.sp
                        return out
                rest = self.buf[self.sp:]
                end = param_end(rest, self._final, name=self.spname,         # the rule of parse_tool_call (#5493)
                                allow_reopen=(declared is None or _declares(declared, "string")), names=self.snames,
                                closer=self.scloser)
                if end < 0:
                    if not self._final:
                        if end == -2:
                            positions = [p for c in closers if (p := self.buf.find(c, self.sp)) >= 0]
                            self.sraw_checked = max(0, min(positions) - self.sp) if positions else 0
                        else:
                            self.sraw_checked = len(self.buf) - self.sp
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                v = coerce_value(value, declared) if self.sraw_pname is not None else _SKIP   # the note comes with the final call
                if v is not _SKIP:
                    # #5493: held until the call closes, so a parameter the model writes again (anywhere later in the
                    # call) streams once, with the value the final call has (the later write), not as two JSON keys
                    self.sheld.pop(self.sraw_pname, None)
                    self.sheld[self.sraw_pname] = v
                    self.sset.add(self.sraw_pname)
                self.sp += end + close_len(rest, end, self.scloser)
                self.ss = "between"
                self.sraw_checked = 0
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """Close streamed JSON only after its call boundary has been confirmed."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        parts = []
        if self.ss == "str":
            if self._sstream is not None:
                flushed = self._stream_display_finish("")
                if flushed:
                    parts.append(_JSON_UTF8_ENCODER.encode(flushed)[1:-1])
            parts.append('"')
        elif self.ss == "raw" and self.sraw_pname is not None:   # a value the output ended inside: its text, as before
            self.sheld.pop(self.sraw_pname, None)
            self.sheld[self.sraw_pname] = self.buf[self.sp:].strip("\n")
        held = self.sheld
        if self.recover and self.sfirst and unwrap_arguments(held, self.sdeclared):   # #5804: a lone `<parameter=arguments>` object is the call's arguments
            held = held["arguments"]
        for k, v in held.items():               # #5493: the non-string parameters, each once, the later write
            if self.display_filter is not None:
                v = self.display_filter.convert_value(k, v)
            parts.append(("" if self.sfirst else ",") + json.dumps(k) + ":" + _JSON_UTF8_ENCODER.encode(v))
            self.sfirst = False
        self.sheld = {}
        parts.append("}")
        out.append(Event("tool_args", "".join(parts), call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        size = len(text)
        for tag in tags:
            if len(tag) <= 1:
                continue
            # Only a suffix beginning with the tag's first character can match.
            # Ordinary token deltas contain no '<': one C-level search replaces
            # checking every possible prefix. Earliest candidate is the longest.
            start = text.find(tag[0], max(0, size - len(tag) + 1))
            while start >= 0 and size - start > best:
                if tag.startswith(text[start:]):
                    best = size - start
                    break
                start = text.find(tag[0], start + 1)
        return best

    def _prefixed(self, fresh: int) -> str:
        """#5409: a call written `<function=tools NAME>` (a space for the dot of `tools.NAME`) is the call NAME, and one written
        `<function=tools>` (the bare prefix) is the one declared tool that takes the call's parameters.  Rewrites the complete
        ones in self.buf to `<function=NAME>` and returns the tail of a call still arriving, which feed() holds back until the next
        delta.  Only a declared name is ever the result; with none, or with two that fit, the text is left as it was.
        `fresh`: the length of the text just added; only the end of the buffer (that and a little before it) can hold a new match,
        so a long call is not scanned again with every token."""
        held = self._opener(fresh)
        start = max(0, len(self.buf) - fresh - _PREFIX_LOOKBACK)
        if self.buf.find("<function=", start) >= 0:
            orig = self.buf[start:]
            buf = orig
            def spaced(m):
                name = m.group(2).strip()
                return f"<function={name}>" if name in self.schemas else m.group(0)
            buf = _PREFIX_SPACED.sub(spaced, buf)
            m = _PREFIX_PART.search(buf)
            if m and not held:
                held, buf = buf[m.start():], buf[:m.start()]
            if self.recover:
                def bare(m):
                    body = m.group(3)
                    names = _PARAM_FIND_RE.findall(body)
                    tool = None if m.group(2) in self.schemas else self._tool_by_params(names)
                    return f"{m.group(1)}<function={tool}>{body}</function>" if tool else m.group(0)
                buf = _PREFIX_BARE.sub(bare, buf)
                m = _PREFIX_BARE_OPEN.search(buf)
                if m and m.group(1) not in self.schemas and not held and len(buf) - m.start() <= RCALL_MAX:
                    held, buf = buf[m.start():], buf[:m.start()]
            if buf != orig:
                self.buf = self.buf[:start] + buf
        return held

    def _opener(self, fresh: int) -> str:
        """#5276: `<toolcall>` / `<tool-call>` (the opener written as text, misspelled) followed by `<function=NAME>` of a declared
        tool is `<tool_call>`, where a `<tool_call>` would open a call (in the reasoning the start of a line, outside code; in the
        answer outside code).  Prose that names the misspelled tag, or any other follower, is left as it was.  Returns the tail of
        an opener still arriving (held back by feed)."""
        start = max(0, len(self.buf) - fresh - _PREFIX_LOOKBACK)
        if self.buf.find("<tool", start) < 0:
            return ""
        buf = self.buf
        pos, out = start, []
        for m in _MISSPELT_OPEN.finditer(buf, start):
            name = m.group(2).strip()
            name = self.aliases.get(name, name)
            if name in self.schemas and self._opens_at(m.start()):
                out.append(buf[pos:m.start()] + CALL_START + m.group(1) + FUNC_START + m.group(2) + ">")
                pos = m.end()
        buf = buf[:start] + "".join(out) + buf[pos:] if out else buf
        held = ""
        m = _MISSPELT_PART.search(buf, start)
        tail = buf[m.start():] if m else ""
        if not tail:                                        # the opener itself still arriving: a prefix of `<toolcall>`
            for k in range(min(len(buf), 11), 5, -1):
                if any(w.startswith(buf[-k:]) for w in _MISSPELT_OPENERS) and buf[-k:] != "<tool_":
                    tail = buf[-k:]
                    break
        if tail:
            held, buf = tail, buf[:len(buf) - len(tail)]
        self.buf = buf
        return held

    def _tool_by_params(self, names: list[str]) -> str | None:
        """The one declared tool whose properties hold every one of `names` and whose required parameters are all in them."""
        if not names:
            return None
        name_set = set(names)
        found = []
        for tname, schema in self.schemas.items():
            params = (schema or {}).get("parameters") or {}
            props = params.get("properties") or {}
            if all(n in props for n in name_set) and all(r in name_set for r in params.get("required") or ()):
                found.append(tname)
                if len(found) > 1:
                    return None
        return found[0] if len(found) == 1 else None

    def _restore_body_tail(self):
        if self._body_tail is not None:
            self.buf += self._body_tail.getvalue()
            self._body_tail = None

    def feed_token(self, piece: str, *, is_special: bool = False) -> list[Event]:
        """v0.2.38 (046799b2): fast path when the tokenizer emits </think> as its dedicated special token."""
        prev = self._special_think_tail
        if is_special and THINK_END in piece:
            self._special_think_tail = len(piece) - piece.index(THINK_END)
        try:
            return self.feed(piece)
        finally:
            self._special_think_tail = prev

    def feed(self, delta: str) -> list[Event]:
        # A clean text token with no markup or line breaks cannot make a
        # state transition. Keep potential indented bare-call tails in the
        # full parser, and track every emitted fragment as usual.
        state = self.state
        if (delta and not self.buf and not self._held and not self.pending
                and state in _REASONING_STATES and "<" not in delta and "\n" not in delta
                and (state == "reasoning" or not self.recover or not self.schemas or delta[-1] not in " \t")):
            if state == "content":
                self.lead = False
            return [Event(state, self._track(delta))]
        if self._body_tail is not None:
            # A reasoning call stops waiting on the *same* over-limit delta,
            # even when no closer arrives. Count characters, excluding its wrapper.
            if "<" not in delta and (state != "rcall" or
                    len(self.buf) + self._body_tail.tell() + len(delta)
                    <= RCALL_MAX + (0 if self.rbare else len(CALL_START))):
                self._body_tail.write(delta)
                return []
            self._restore_body_tail()
        if self._held:
            delta, self._held = self._held + delta, ""
        self.buf += delta
        if self.schemas and delta:
            raw_len = len(self.buf)
            self._held = self._prefixed(len(delta))
            if self.ss == "raw" and len(self.buf) != raw_len:
                self.sraw_checked = 0          # a rewritten prefix moved the raw value's tail
        out = self._feed()
        # Probe once when a held body first reaches 512 chars. No closing
        # marker anywhere, no partial alias in the rewrite lookback, and no
        # streamed string: plain deltas cannot advance this state. Keep them
        # out of the growing string and parser until the next '<' or finish.
        if (self.buf and len(self.buf) - len(delta) < 512 <= len(self.buf)
                and not self._held and not self._final and not self._scan_parts
                and (self.state in _RECOVER_BODY_STATES or
                     self.state == "call" and (not self.stream_tools or self.ss == "raw"))
                and "</" not in self.buf and self.buf.find("<", -_PREFIX_LOOKBACK) < 0):
            self._body_tail = io.StringIO()
        return out

    def _feed(self) -> list[Event]:
        out: list[Event] = []
        while True:
            if self.state == "rcall":
                # #804: a `<tool_call>` inside the reasoning, with tools declared.  It is held whole (never streamed
                # as a call) until it ends: a declared name is then a tool call, anything else stays reasoning text.
                lead = 0 if self.rbare else len(CALL_START)   # #5804: a bare `<function=` call in the reasoning has no wrapper
                body = self.buf[lead:]
                end, think = call_end(body, hold=False), body.find(THINK_END)
                drop = len(CALL_END)
                f = function_end(body)               # #4427: as in the answer, a following call opener confirms an omitted closer
                if f >= 0 and (end < 0 or f < end) and _NEXT_CALL_OPEN_RE.match(body[f:].lstrip()):
                    end, drop = f, 0
                if self.rbare:
                    end, drop = f, 0                 # ... it ends at its own `</function>`
                if end >= 0 and (think < 0 or think >= end):
                    call = None
                    try:
                        name = body[:end].strip()[len("<function="):].split(">", 1)[0].strip()
                        name = self.aliases.get(name, name)
                        if self._callable(name):
                            call = parse_tool_call(body[:end], self.schemas.get(name), self.notes, recover=self.recover)
                            call.name = name
                    except ValueError:
                        pass
                    raw = self.buf[:lead + end + drop]
                    if call is not None or self.pending:
                        self.pending.append([raw, call, None])    # settled by what follows it (see __init__)
                    else:
                        out.append(Event("reasoning", self._track(raw)))
                    self.buf = body[end + drop:]
                    self.state, self.rbare = "reasoning", False
                elif think >= 0:                     # the thinking ended inside it: it never was a call
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf[:lead + think])))
                    self.buf = body[think:]
                    self.state, self.rbare = "reasoning", False
                elif len(body) > RCALL_MAX:          # a tag in the prose that never closes: stop holding the thinking back
                    out += self._release(False)
                    out.append(Event("reasoning", self._track(self.buf)))
                    self.buf = ""
                    self.state, self.rbare = "reasoning", False
                else:
                    return out
            elif self.state == "reasoning":
                if self.pending:
                    # calls wait for what follows: more calls or whitespace keep them, `</think>` makes them acts,
                    # any other text means they were quoted
                    stripped = self.buf.lstrip()
                    if len(stripped) < len(self.buf):
                        pending = self.pending[-1]
                        if pending[2] is None:
                            pending[2] = io.StringIO()
                        pending[2].write(self.buf[:len(self.buf) - len(stripped)])
                        self.buf = stripped
                    if not self.buf:
                        return out
                    bare = self._bare_in_reasoning() if self.recover and self.schemas else None
                    if self.buf.startswith(CALL_START):
                        self.state = "rcall"
                    elif bare is not None and bare[0] == 0:          # #5804: a bare `<function=` call after a call
                        if not bare[1]:
                            return out
                        self.state, self.rbare = "rcall", True
                    elif self.buf.startswith(THINK_END):
                        out += self._release(True)
                    elif CALL_START.startswith(self.buf) or THINK_END.startswith(self.buf) \
                            or (bare is None and self.recover and self.schemas and FUNC_START.startswith(self.buf)):
                        return out
                    else:
                        out += self._release(False)
                    continue
                i = self.buf.find(THINK_END)
                tool = self.buf.find(CALL_START) if self.schemas else -1
                bare = self._bare_in_reasoning() if self.recover and self.schemas else None
                if bare is not None and (i < 0 or bare[0] < i) and (tool < 0 or bare[0] < tool):
                    # #5804 (recover): a declared tool's `<function=NAME>` at the start of a line, outside code, is a call in the reasoning too
                    if bare[0]:
                        out.append(Event("reasoning", self._track(self.buf[:bare[0]])))
                        self.buf = self.buf[bare[0]:]
                    if not bare[1]:                  # the name has not arrived: held
                        return out
                    self.state, self.rbare = "rcall", True
                    continue
                if tool >= 0 and (i < 0 or tool < i):
                    if tool:
                        out.append(Event("reasoning", self._track(self.buf[:tool])))
                    if self._opener_ok():
                        self.buf = self.buf[tool:]
                        self.state = "rcall"
                    else:                            # mid-sentence, in a fence or in inline code: a quote
                        out.append(Event("reasoning", self._track(CALL_START)))
                        self.buf = self.buf[tool + len(CALL_START):]
                    continue
                if i < 0:
                    keep = self._hold(self.buf, ((THINK_END, CALL_START, FUNC_START) if self.recover else (THINK_END, CALL_START))
                                      if self.schemas else (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self._track(self.buf[:len(self.buf) - keep])))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                is_special_end = self._special_think_tail is not None and (len(self.buf) - i) == self._special_think_tail
                quoted = False if is_special_end else self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(Event("reasoning", self._track(self.buf[:i])))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # #537: a quoted `</think>` is reasoning text
                    out.append(Event("reasoning", self._track(self.buf[:i + len(THINK_END)])))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(Event("reasoning", self._track(self.buf[:i])))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead, self.after_think = "content", True, True
                self._reset_track()                               # the answer's own text starts here
            elif self.state == "content":
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START) if self.parse_tools else -1
                stray = self._stray_think_at() if self.after_think else -1
                if stray >= 0 and (i < 0 or stray < i):
                    # #4077: the reasoning ended at a `</think>` the model wrote while thinking (quoting the format on a
                    # line of its own), and this is the one that ends it.  What came between was reasoning, already sent
                    # as the answer; the tag is dropped and the text after it starts over, so a call that follows is
                    # not taken for a quote by the code fence or backtick the reasoning left open.
                    if stray:
                        out.append(Event("content", self._track(self.buf[:stray])))
                    self.buf = self.buf[stray + len(THINK_END):]
                    self._reset_track()
                    self.lead = True
                    self.stray_think += 1
                    continue
                b, decided = self._bare_opener() if self.recover and self.schemas else (-1, False)
                if b >= 0 and (i < 0 or b < i):
                    # recover: <function=NAME> alone at the start of a line - the call without its <tool_call>.
                    # Until the name has arrived it is held.
                    j = b
                    while j > 0 and self.buf[j - 1] in "\n \t":     # the line break and an indent before the opener
                        j -= 1
                    if j > 0 and self.buf[:j].strip():
                        out.append(Event("content", self._track(self.buf[:j])))
                    if not decided:
                        self.buf = self.buf[j:]
                        return out
                    self.buf = self.buf[b:]
                    self.state, self.bare = "call", True
                    continue
                dialect = self._dialect_opener() if self.recover and self.schemas else None
                if dialect is not None and (i < 0 or dialect[0] < i):
                    # #6022 (recover): Claude's dialect without the template's wrapper - `<function_calls>` around `<invoke>`, or a bare `<invoke name="T">`
                    # alone at the start of a line (a declared tool): the wrapper is put in front and the "invoke" state reads it
                    p, what = dialect
                    if what == "hold":
                        j = p
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                        return out
                    if what == "fc":
                        self.buf = self.buf[:p] + CALL_START + self.buf[p + len(FUNCTION_CALLS_START):]
                        q = self.buf.find(FUNCTION_CALLS_END, p)
                        if q >= 0:
                            self.buf = self.buf[:q] + CALL_END + self.buf[q + len(FUNCTION_CALLS_END):]
                    else:
                        self.buf = self.buf[:p] + CALL_START + "\n" + self.buf[p:]
                    continue
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    tags = (CALL_START,) if self.parse_tools else ()
                    if self.after_think:
                        tags += (THINK_END,)
                    if self.recover and self.schemas:
                        tags += (FUNCTION_CALLS_START, "<invoke ")
                    j = len(self.buf) - self._hold(self.buf, tags)
                    if self.recover and self.schemas:            # a line that may be becoming a bare <function=
                        k = self.buf.rfind("\n") + 1
                        tail = self.buf[k:]
                        opener = tail.lstrip(" \t")         # indented like _opener_ok allows: whole parsing takes it
                        if tail and FUNC_START.startswith(opener) and self._ok_at(k + len(tail) - len(opener)):
                            j = min(j, k)
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # #1058: an opener inside a code fence or inline code is text (a quoted example), never a call.  The
                # text before it decides, so streamed and whole outputs agree.  Mid-sentence openers still count.
                snap = self._snap()
                self._track(self.buf[:i])
                in_code = self._in_code()
                self._restore(snap)
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                # A call is `<tool_call>` and then (after whitespace) `<function=`; the tag with anything else after
                # it is prose that names the format ("I'll use a <tool_call> block") - content, not a malformed call
                # that ends the request.  Until its follower has arrived it is held, like a partial tag.
                after = self.buf[i + len(CALL_START):].lstrip()
                if self.recover and self.schemas and after.startswith("<i"):
                    # #5969 (recover): Claude's `<invoke name="NAME">` dialect for a declared tool, its opener ending its
                    # line: held whole as the "invoke" state reads it (a cut one, an undeclared name, or prose that only
                    # names the tag - more text on the opener's line - stays the text it is)
                    m = _INVOKE_OPEN.match(after)
                    line_end = after[m.end():].lstrip(" \t")[:1] if m else ""
                    if m and not line_end:
                        return out                       # what follows the opener decides
                    if m and line_end == "\n" and self._callable(m.group(1)):
                        if i and self.buf[:i].strip():
                            out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                        self.buf = self.buf[i + len(CALL_START):]
                        self.state = "invoke"
                        continue
                    if not m and _INVOKE_PART.match(after) and "\n" not in after:
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                if self.schemas and not after.startswith(FUNC_START):
                    loose = self._loose_open(after)
                    if loose == "wait":                  # may still become one: held like a partial tag
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if loose:                            # #3441: `<=NAME>` etc. is `<function=NAME>`
                        at = len(self.buf) - len(after)
                        self.buf = self.buf[:at] + FUNC_START + loose[0] + ">" + after[loose[1]:]
                        continue
                kind = self._follower(after) if self.recover else None
                if (after.startswith("<") and kind is None and not FUNC_START.startswith(after)
                        and not after.startswith(FUNC_START)):
                    self.unread += 1
                if kind in ("param", "json", "missing"):
                    raw_lead = self.buf[:i]
                    if i and raw_lead.strip():
                        stripped = raw_lead.rstrip("\n")
                        self._json_lead = raw_lead[len(stripped):] if kind == "json" else ""
                        out.append(Event("content", self._track(stripped)))
                    else:
                        self._json_lead = raw_lead if kind == "json" else ""
                    rest = self.buf[i + len(CALL_START):]
                    if kind == "param":                  # <parameter=NAME> as the opener: the call's <function=NAME>
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + after[len(PARAM_START):]
                    elif kind == "missing":              # `function=NAME>`: the opening angle bracket was dropped
                        match = _MISSING_FUNC_OPEN.match(after)
                        at = len(rest) - len(after)
                        rest = rest[:at] + FUNC_START + match.group(1) + ">" + after[match.end():]
                    self.buf = rest
                    self.state = "json" if kind == "json" else "call"
                    continue
                if kind == "wait":
                    after = ""
                cut = _CUT_FUNC_OPEN_RE.match(after) if self.recover else None
                if cut and self.aliases.get(cut.group(1), cut.group(1)) in self.schemas:
                    # #6032 R6 (recover): `<function=NAME` + line break - the `>` left out - of a declared tool
                    at = len(self.buf) - len(after)
                    self.buf = self.buf[:at] + FUNC_START + cut.group(1) + ">\n" + after[cut.end():]
                    continue
                is_call = _IS_FUNC_CALL_RE.match(after)
                if is_call:
                    raw_name = is_call.group(1)
                    name = raw_name.strip()
                    name = self.aliases.get(name, name)
                    if raw_name != raw_name.strip() and name not in self.schemas:
                        is_call = None     # only declared names gain whitespace normalization
                is_partial = FUNC_START.startswith(after) or _IS_FUNC_PARTIAL_RE.fullmatch(after)
                if not is_call and not is_partial:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if not is_call:
                    j = i
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                if self.schemas or self.declared_only:
                    # #3075: a call counts only for a declared tool; the name must be complete to tell
                    gt = after.find(">")
                    nl = after.find("\n")
                    if gt < 0 and nl < 0:
                        j = i
                        while j > 0 and self.buf[j - 1] == "\n":
                            j -= 1
                        if j > 0:
                            out.append(Event("content", self._track(self.buf[:j])))
                            self.buf = self.buf[j:]
                        return out
                    if gt >= 0 and (nl < 0 or gt < nl) and not self._callable(after[len(FUNC_START):gt].strip()):
                        self.unread += 1                 # logged by the server: otherwise "the model ignored my tool" is the only clue
                        if len(self.unread_names) < 5:
                            self.unread_names.append(after[len(FUNC_START):gt].strip()[:80])
                        out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                        self.buf = self.buf[i + len(CALL_START):]
                        continue
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
            elif self.state == "json":
                # recover: `{"name": ..., "arguments": {...}}` inside the wrapper is the call once its </tool_call> has
                # arrived and it names a declared tool; anything else is the text it is
                i = self.buf.find(CALL_END)
                if i < 0:
                    return out
                call = json_tool_call(self.buf[:i].strip(), self.schemas)
                lead_nl, self._json_lead = getattr(self, "_json_lead", ""), ""
                if call is None:
                    self.unread += 1
                    out.append(Event("content", self._track(lead_nl + CALL_START + self.buf[:i + len(CALL_END)])))
                else:
                    out.append(self._emit_call(call))
                self.buf = self.buf[i + len(CALL_END):]
                self.state, self.lead = "content", call is not None
            elif self.state == "invoke":
                # #5969 (recover): `<invoke name="T">` + `<parameter name="K">V</parameter>` ... `</invoke>`, its
                # `</tool_call>` after it or left out at the end of the output: read in the template's form; a body that
                # does not read, or one the output ends inside, is the text it is
                m = _INVOKE_END.search(self.buf)
                if m is None:
                    return out                          # not whole yet; at the end, finish() returns it as text
                rest = self.buf[m.end():]
                tail = rest.lstrip()
                if not tail and not self._final:
                    return out                          # its `</tool_call>` may still come
                if tail and (CALL_END.startswith(tail) or FUNCTION_CALLS_END.startswith(tail)) and not self._final:
                    return out
                closer = CALL_END if tail.startswith(CALL_END) else FUNCTION_CALLS_END if tail.startswith(FUNCTION_CALLS_END) else None   # #6022: `</function_calls>` too
                drop = len(rest) - len(tail) + len(closer) if closer else 0
                raw = self.buf[:m.end()]
                call = None
                try:
                    name = _INVOKE_OPEN.match(raw.lstrip()).group(1)
                    name = self.aliases.get(name, name)
                    call = parse_tool_call(invoke_to_template(raw), self.schemas.get(name), self.notes, recover=True)
                    call.name = name
                except (ValueError, AttributeError):
                    call = None
                if call is None:
                    out.append(Event("content", self._track(CALL_START + raw + (CALL_END if drop else ""))))
                else:
                    out.append(self._emit_call(call))
                self.buf = self.buf[m.end() + drop:]
                self.state, self.lead = "content", call is not None
            else:
                drop = None
                if self.bare:                       # no wrapper: the call ends at its </function>; a stray
                    i = self._function_end()        # </tool_call> after it is the wrapper's closer, dropped
                    if i >= 0:
                        after = self.buf[i:].lstrip()
                        if after.startswith(CALL_END):
                            drop = len(self.buf[i:]) - len(after) + len(CALL_END)
                        elif after and not CALL_END.startswith(after):
                            drop = 0
                else:
                    i = self._wrapped_call_end()
                    if i >= 0:
                        drop = len(CALL_END)
                    # Only a following call opener confirms an omitted wrapper closer.
                    f = self._function_end()
                    nxt = self.buf[f:].lstrip() if f >= 0 else ""
                    if _NEXT_CALL_OPEN_RE.match(nxt):
                        i, drop = f, 0
                    if self.recover:                # a batch in one wrapper: the next call follows </function>
                        if nxt.startswith(PARAM_START) and self._follower(nxt) == "param":
                            at = len(self.buf) - len(nxt)
                            self.buf = self.buf[:at] + FUNC_START + nxt[len(PARAM_START):]
                            nxt = self.buf[at:]
                        if nxt.startswith(FUNC_START):
                            i, drop, self.batch = f, 0, True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        final, self._final = self._final, True       # #5040: its end is known, so no closing tag is still arriving
                        out += self._scan()
                        out += self._close_scan()
                        self.buf, self._final = whole, final
                    else:
                        out += self._scan()
                if i < 0 or drop is None:
                    if self.stream_tools:
                        self._compact_scan_body()
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + drop:]
                batch, self.batch = self.batch, False
                out += self._finish_call(body)
                if batch and out[-1].kind == "tool_call":
                    self.state, self.lead = "call", False

    def finish(self, reason: str | None = None) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content; one that was
        already announced stays unfinished: its JSON is not closed and no "tool_call" follows it, #211).  `reason` is
        how the turn ended: calls waiting from the reasoning become real calls only on a natural stop (None = stop);
        a turn cut by max tokens (or cancelled, or failed) keeps them as reasoning text (#1058)."""
        out = []
        self._restore_body_tail()
        self._restore_scan_body()               # #4686: the call body moved out while it streamed comes back first
        if self._held:
            self.buf, self._held = self.buf + self._held, ""
        if self.buf and self.state in _END_STATES:
            self._final = True                  # #4701: a call held after its closing tags (could a file's text go on?) is whole now
            out += self.feed("")
        # The final feed may compact a still-incomplete streamed call again.
        self._restore_scan_body()
        if self.state == "rcall" and reason in _STOP_REASONS:
            # #4427: a call in the reasoning whose `</function>` is the end of the output (the `</tool_call>` left out)
            # is as whole as one in the answer: it waits for the turn's end like the others
            body = self.buf[0 if self.rbare else len(CALL_START):]
            f = function_end(body)
            name = body.lstrip()[len(FUNC_START):].split(">", 1)[0].strip() if f >= 0 else ""
            name = self.aliases.get(name, name)
            if f >= 0 and not body[f:].strip() and self._callable(name):
                try:
                    call = parse_tool_call(body[:f], self.schemas.get(name), self.notes, recover=self.recover)
                    call.name = name
                    self.pending.append([self.buf, call, None])
                    self.buf, self.state, self.rbare = "", "reasoning", False
                except ValueError:
                    pass
        if self.pending:
            out += self._release(reason in _STOP_REASONS and self.state == "reasoning" and not self.buf)
        if self.state == "call" and self.bare and (i := function_end(self.buf)) >= 0:
            # recover: a bare call is whole at its </function>
            body, rest = self.buf[:i], self.buf[i:].strip()
            self.buf = ""
            out += self._finish_call(body)
            if rest and not CALL_END.startswith(rest):
                out.append(Event("content", self._track(rest)))
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if self.ss == "function_done" and not self.buf[self.sp:].strip() and reason in _STOP_REASONS:
                # A natural end immediately after </function> retains native streaming recovery.
                out += self._close_scan()
                call = self.scall
                try:            # the final event carries the call's arguments, as the one _finish_call sends does
                    call = parse_tool_call(self.buf, self.schemas.get(call.name), self.notes, recover=self.recover)
                    call.name, call.id = self.scall.name, self.scall.id
                except ValueError as e:
                    if "no readable parameter" in str(e):
                        call = None             # #6032 R5: never run with no arguments (it stays announced, unfinished)
                if call is not None:
                    out.append(self._emit_call(call))
            elif self.ss == "function_done":
                out.append(Event("content", self._track(CALL_START + self.buf)))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == THINK_END:   # the output ends on a held `</think>`: its end
            self.buf, self.state = "", "content"
        if self.buf:
            # an unfinished call inside the reasoning (#804) is reasoning text, never a call
            kind = {"reasoning": "reasoning", "rcall": "reasoning", "content": "content"}.get(self.state, "content")
            text = CALL_START + self.buf if self.state in ("call", "json", "invoke") and not self.bare else self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out

    def _finish_call(self, body: str) -> list[Event]:
        """A whole call body in the template's form -> its tool_call event.  With recover, one that still does not
        parse is the text it is instead of an error that ends the request."""
        raw_name = body.strip()[len(FUNC_START):].split(">", 1)[0]
        name = raw_name.strip()
        name = self.aliases.get(name, name)
        bare, self.bare = self.bare, False
        try:
            if raw_name != raw_name.strip() and name not in self.schemas:
                raise ValueError("whitespace tool name is not declared")
            call = parse_tool_call(body, self.schemas.get(name), self.notes, recover=self.recover)
            call.name = name
        except ValueError:
            if not self.recover:
                raise
            self._reset_scan()
            self.state = "content"
            return [Event("content", self._track(body if bare else CALL_START + body + CALL_END))]
        if self.scall is not None:
            call.id = self.scall.id
        self._reset_scan()
        self.state, self.lead = "content", True
        return [self._emit_call(call)]

    def _stream_display_feed(self, chunk: str) -> str:
        from serve.server_parts.opencc_filter import _looks_like_path
        if self._sstream_prefix is not None:
            buf = self._sstream_prefix + chunk
            if len(buf) < 8 and buf.isascii() and not _looks_like_path(buf) and " " not in buf:
                self._sstream_prefix = buf
                return ""
            self._sstream_prefix = None
            if _looks_like_path(buf):
                self._sstream = None
                return buf
            return self._sstream.feed(buf)
        return self._sstream.feed(chunk)

    def _stream_display_finish(self, tail: str) -> str:
        from serve.server_parts.opencc_filter import _looks_like_path
        filt = self._sstream
        prefix = self._sstream_prefix
        self._sstream = None
        self._sstream_prefix = None
        if prefix is not None:
            whole = prefix + tail
            if _looks_like_path(whole):
                return whole
            return filt.feed(whole) + filt.flush()
        return filt.feed(tail) + filt.flush()

    def _emit_call(self, call: ToolCall) -> Event:
        if self.display_filter is not None and call is not None and isinstance(call.arguments, dict):
            call.arguments = self.display_filter.convert_obj(call.arguments)
        return Event("tool_call", call=call)


class JsonOutputParser(OutputParser):
    """The parser for a model whose chat template tells it to write each call as JSON inside the wrapper:
    `<tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>` (Qwen3, Hermes).  OutputParser already reads that form, but only
    as a recovery for a model that drifted off the XML form; for a JSON template it is the form itself, so it is read whether or
    not the server's tool_call_recovery is on.  Everything else (reasoning, code fences, declared-tool rules) is OutputParser's."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred)


class Hy4OutputParser(OutputParser):
    """The parser for Hy4-Flash: the model writes its reasoning and its calls with tagged tokens (`<think:opensource>`, `<tool_calls:opensource>`, `<arg_key:opensource>` ...);
    serve/hy4_dialect.py turns them into the form OutputParser reads as the text arrives, and everything else (reasoning, content, declared-tool rules, recovery) is
    OutputParser's.  A call is in the declared-tool form once translated, so the recovery that reads a drifted opener is on, as for the JSON form."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools, recover=recover,
                         declared_only=declared_only, deferred=deferred)
        from serve import hy4_dialect
        self._dialect = hy4_dialect.Hy4Dialect()

    def feed(self, delta: str) -> list[Event]:
        return super().feed(self._dialect.feed(delta))

    def finish(self, reason: str | None = None) -> list[Event]:
        tail = self._dialect.feed("", final=True)
        out = super().feed(tail) if tail else []
        return out + super().finish(reason)


class InklingOutputParser(JsonOutputParser):
    """The parser for Inkling-2-Mini: translates `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`,
    `<|content_invoke_tool_text|>`, and `<|content_xml|>` channels via serve/inkling_dialect.py.
    Starts in content mode (`thinking=False`) because Inkling-2-Mini opens and closes thinking explicitly with `<|content_thinking|>`,
    so `reasoning_effort=none`, interleaved thinking, and direct tool calls all parse cleanly."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred)
        from serve import inkling_dialect
        self._dialect = inkling_dialect.InklingDialect()
        self.wrap_up = inkling_dialect.REASONING_WRAP_UP       # what closes the thinking when its budget is spent (#6734)
        self.wrap_up_short = inkling_dialect.END_MSG          # ... and when the room left to answer is short: just the block's end

    @property
    def reasoning_now(self) -> bool:
        """#6734: the model is inside a `<|content_thinking|>` block.  The base parser starts in content mode (the dialect hides the
        thinking and sends only a truncated one as an event), so its own `state` never says "reasoning"; the server's thinking
        budget reads this instead."""
        return self._dialect.state in ("think", "think_end")

    @property
    def clean(self) -> bool:
        """A clean point to close the thinking at: nothing held in the base parser, the dialect holds no half tag, and the
        block's end is not waiting to be confirmed (`think_end`: the next token decides whether `<|end_message|>` was quoted)."""
        return super().clean and not self._dialect.buf and self._dialect.state != "think_end"

    def _dispatch(self, chunks: list[tuple[str, str]]) -> list[Event]:
        out: list[Event] = []
        for kind, chunk in chunks:
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            elif chunk:
                out.extend(super().feed(chunk))
        return out

    def feed(self, delta: str) -> list[Event]:
        return self._dispatch(self._dialect.feed_channels(delta))

    def feed_token(self, piece: str, *, is_special: bool) -> list[Event]:
        return self._dispatch(self._dialect.feed_token(piece, is_special=is_special))

    def finish(self, reason: str | None = None) -> list[Event]:
        out = self._dispatch(self._dialect.feed_channels("", final=True, reason=reason))
        return out + super().finish(reason)


def parser_for_template(source: str | None):
    """The OutputParser class for a chat template's text, by the tool-call form the template documents (serve/toolformat.py):
    the JSON form gets JsonOutputParser; the XML form every Strata model ships with, templates without tools, and forms nothing
    here reads keep OutputParser (the same class as before this existed)."""
    from serve import toolformat
    kind = toolformat.tool_format(source or "")
    if kind == "hy4":
        return Hy4OutputParser
    if kind == "inkling2":
        return InklingOutputParser
    return JsonOutputParser if kind == "json" else OutputParser
