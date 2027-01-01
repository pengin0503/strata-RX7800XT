"""serve/responses.py - #451: OpenAI's Responses API (POST /v1/responses), stateless, on the chat path.

A Responses request becomes the same template messages, tools and kwargs a Chat Completions request does, runs through
the same Service.run, and its events (reasoning, text, tool calls) come back as Responses output items and typed SSE
events.  Nothing is stored: the client sends the whole conversation in `input` every time (`store: false`, as Codex CLI
does), including the reasoning, message and function_call items of earlier answers.

Codex CLI is the first client.  What it needs, and what this does:
  * `instructions` and `developer` messages -> the system message (leading ones merged, so the prompt start is stable
    and the conversation cache holds across turns);
  * function tools, also inside `namespace` tools (Codex's MCP and agent tools: the model sees `namespace.name`) and
    `custom` tools (a free-form `input` string); hosted tools (web search, ...) are left out, the model cannot run them;
  * Codex's client-side `tool_search` (#1917): the model gets it as the function `tool_search` and its call goes back
    as a `tool_search_call`; the tools the client then finds are declared in that search's tool result, so the
    prompt before it (the tool list included) stays as it was and the conversation cache holds;
  * reasoning items: the model's thinking is returned as `reasoning_text` content (no summaries: this model does not
    write them, see docs/DETAILS.md) and, when `include` asks for `reasoning.encrypted_content`, also as an opaque
    `encrypted_content` string (base64, not encrypted: the client already holds the text).  Either form sent back is
    put into the conversation again, so the prompt matches what the model wrote and the cache is reused;
  * the official event order: response.created, response.in_progress, response.output_item.added, deltas,
    ...done events, response.output_item.done, and response.completed / response.incomplete / response.failed.

Based on #630 by CC-David-CC (the item/event assembler, namespace tools, call_id ordering of tool results).
"""
from __future__ import annotations

import base64
import copy
import json
import math
import re
import time
import uuid
import threading
from collections import OrderedDict

from serve.server_parts.core import usage_counts
from serve.frontend import Event, _late_system_to_user, _name_tool_results, _image_source, cut_arguments, declared_parameters, effort_kwargs

ENCRYPTED_PREFIX = "strata.r1:"                   # our own reasoning replay strings; others' are ignored
HOSTED_TOOLS = ("web_search", "web_search_preview", "file_search", "computer_use_preview", "computer_use",
                "code_interpreter", "image_generation", "local_shell", "mcp", "tool_search")
CLIENT_TOOL_SEARCH = "tool_search"                # the template name of a client-side tool_search (it has none)
CALL_ITEMS = ("function_call", "custom_tool_call", "tool_search_call")
_HOSTED_TOOLS_SET = frozenset(HOSTED_TOOLS)
_CALL_ITEMS_SET = frozenset(CALL_ITEMS)
_TEXT_PART_TYPES = frozenset(("input_text", "output_text", "text", "summary_text", "reasoning_text"))
_IMAGE_PART_TYPES = frozenset(("input_image", "image_url"))
_AGENT_TEXT_TYPES = frozenset(("input_text", "output_text", "text"))
_VALID_ROLES = frozenset(("user", "assistant", "system", "developer"))
_CALL_INPUT_TYPES = frozenset(("function_call", "custom_tool_call", "multi_agent_call"))
_OUTPUT_INPUT_TYPES = frozenset(("function_call_output", "custom_tool_call_output", "multi_agent_call_output", "tool_search_output"))
_HELD_KEEP_TYPES = _OUTPUT_INPUT_TYPES | frozenset(("agent_message",))
_REASONING_TEXT_TYPES = frozenset(("reasoning_text", "text"))
_FUNC_OR_SEARCH_TYPES = frozenset(("function", "tool_search"))
_DECLARED_TOOL_TYPES = frozenset(("function", "custom"))
_JSON_SCHEMA_KEYS = ("name", "schema", "strict", "description")
_FLOAT_PARAMS = ("temperature", "top_p")
_TITLE_LINES = re.compile(r"[^\n\r\v\f\x1c-\x1e\x85\u2028\u2029]+")
_TITLE_TRAILING_PUNCT = ".。!！?？,，;；:："
_JSON_ENCODE = json.JSONEncoder(ensure_ascii=False).encode
_JSON_STRICT_ENCODE = json.JSONEncoder(allow_nan=False).encode
_JSON_SCALAR_TYPES = frozenset((str, int, float, bool, type(None)))


from strata_control.json_helpers import clone_json_value as _clone_json_value


from strata_control.json_helpers import (
    reject_json_constant as _reject_json_constant,
    strict_json_loads as _json_loads,
)

_JSON_STRICT_DECODE = json.JSONDecoder(parse_constant=_reject_json_constant).decode


def _decode_encrypted_text(enc: str) -> str:
    obj = _json_loads(base64.b64decode(enc[len(ENCRYPTED_PREFIX):], validate=True).decode("utf-8"))
    if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
        raise ValueError("invalid encrypted reasoning payload")
    return obj["text"]


class ResponsesError(ValueError):
    """A request error in the Responses format: {"error": {"message", "type", "param", "code"}}."""

    def __init__(self, message, param=None, code=None, status=400, kind="invalid_request_error"):
        super().__init__(message)
        self.param, self.code, self.status, self.kind = param, code, status, kind

    def body(self):
        return error_body(str(self), self.kind, self.param, self.code)


def error_body(message, kind="invalid_request_error", param=None, code=None) -> dict:
    return {"error": {"message": message, "type": kind, "param": param, "code": code}}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


# ------------------------------------------------------------------------------------------------ request -> chat
def _content(content, param):
    """A message's (or a tool output's) content -> the template's form: a string, or text and image parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ResponsesError("expected a string or an array of content parts", param)
    # Avoid building temporary part dicts and rescanning them merely to
    # rejoin a text-only message. On the first image switch to the exact
    # mixed prompt representation; keep text/image order and empty parts.
    texts = []
    parts = None
    for j, part in enumerate(content):
        if isinstance(part, str):
            text = part
        elif not isinstance(part, dict):
            raise ResponsesError("expected a content part object", f"{param}[{j}]")
        else:
            kind = part.get("type")
            if not isinstance(kind, str):
                raise ResponsesError("expected a text content-part type", f"{param}[{j}].type")
            if kind in _IMAGE_PART_TYPES:
                if not part.get("image_url"):
                    raise ResponsesError("only images given as image_url (a data: or http(s) URL) are supported; "
                                         "this server keeps no files", f"{param}[{j}]", "unsupported_parameter")
                if parts is None:
                    parts = [{"type": "text", "text": t} for t in texts]
                    texts = None
                parts.append({"type": "image", "source": _image_source(part)})
                continue
            if kind not in _TEXT_PART_TYPES and kind != "refusal":
                raise ResponsesError(f"content parts of type {kind!r} are not supported (text and images are)",
                                     f"{param}[{j}].type", "unsupported_parameter")
            field = "refusal" if kind == "refusal" else "text"
            text = part.get(field)
            if text is None:
                text = ""
            elif not isinstance(text, str):
                raise ResponsesError(f"{field} must be text", f"{param}[{j}].{field}")
        if parts is None:
            texts.append(text)
        else:
            parts.append({"type": "text", "text": text})
    return "".join(texts) if parts is None else parts


def _reasoning_text(item, param) -> str:
    """The thinking a reasoning item carries: its reasoning_text content, else our own encrypted_content.  A summary
    alone, or another server's encrypted_content, carries none that can go back into the prompt."""
    content = item.get("content")
    if content is not None and not isinstance(content, list):
        raise ResponsesError("reasoning content must be an array", param + ".content")
    texts = []
    for j, part in enumerate(content or ()):
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if not isinstance(kind, str) or kind not in _REASONING_TEXT_TYPES:
            continue
        value = part.get("text")
        if value is not None and not isinstance(value, str):
            raise ResponsesError("reasoning text must be text", f"{param}.content[{j}].text")
        texts.append(value or "")
    if texts:
        return "".join(texts)
    enc = item.get("encrypted_content")
    if isinstance(enc, str) and enc.startswith(ENCRYPTED_PREFIX):
        try:
            return _decode_encrypted_text(enc)
        except (ValueError, KeyError, TypeError, UnicodeError):
            raise ResponsesError("this reasoning item's encrypted_content is damaged", param + ".encrypted_content",
                                 "invalid_encrypted_content") from None
    return ""


def _arguments(raw, param, declared=None, *, tools=None, name=None) -> dict:
    """A function_call's arguments (a JSON string) -> the mapping the template renders.  Arguments that are not a JSON
    object are kept as text rather than refusing the whole conversation; a call the output ended inside (text that
    starts like an object) gives the members it still holds, as frontend.tool_arguments says (`declared` = the tool's
    parameter names, None when unknown)."""
    if isinstance(raw, dict):
        return raw
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if not isinstance(raw, str):
        raise ResponsesError("function_call arguments must be a JSON string", param)
    try:
        value = _json_loads(raw)
    except ValueError:
        if declared is None and tools:
            declared = declared_parameters(tools, name)
        if declared is None or "arguments" not in declared:
            cut = cut_arguments(raw)
            if cut is not None:
                return cut
        return {"arguments": raw}
    return value if isinstance(value, dict) else {"arguments": value}


def _tool_output(item, param):
    out = item.get("output")
    if isinstance(out, dict):                        # some clients send a JSON result as an object
        return _JSON_ENCODE(out)
    return out if isinstance(out, str) else _content(out, param + ".output")


#: An encrypted payload of another server (OpenAI's are Fernet tokens: "gAAAAA" + url-safe base64) cannot be read here.
_FOREIGN_CIPHERTEXT = re.compile(r"gAAAAA[A-Za-z0-9_\-]{60,}={0,2}")
_UNREADABLE_PAYLOAD = "[this part was encrypted by another server and cannot be read here]"


def _agent_payload(enc) -> str:
    """One `encrypted_content` part of an agent_message -> text.  Codex builds these parts itself and, with the agents
    running on this server, they hold the plain text of the task or answer; a payload sealed by this server (reasoning's
    ENCRYPTED_PREFIX form) is opened; another server's ciphertext is named as unreadable, never passed off as text."""
    if not isinstance(enc, str):
        return _UNREADABLE_PAYLOAD
    if enc.startswith(ENCRYPTED_PREFIX):
        try:
            return _decode_encrypted_text(enc)
        except (ValueError, KeyError, TypeError, UnicodeError):
            return _UNREADABLE_PAYLOAD
    if _FOREIGN_CIPHERTEXT.fullmatch(enc.strip()):
        return _UNREADABLE_PAYLOAD
    return enc


def _agent_message(item, param) -> str:
    """#4210 #5244: an `agent_message` item (Codex multi-agent v2: the task a parent agent sends a worker, the worker's
    answer) -> the text of a user message.  Codex writes the attribution itself (an input_text header: "Message Type",
    "Task name", "Sender", "Payload:"), followed by the payload in an `encrypted_content` part; both are kept as they are.
    A message without such a header gets one line naming its author and recipient, so who said it is not lost."""
    raw = item.get("content")
    parts = [{"type": "input_text", "text": raw}] if isinstance(raw, str) else raw if isinstance(raw, list) else []
    texts = []
    for j, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ResponsesError("expected a content part object", f"{param}.content[{j}]")
        kind = part.get("type")
        if kind in _AGENT_TEXT_TYPES:
            text = part.get("text")
            texts.append(text if isinstance(text, str) else "")
        elif kind == "encrypted_content":
            texts.append(_agent_payload(part.get("encrypted_content")))
        else:
            raise ResponsesError(f"agent_message parts of type {kind!r} are not supported (text and encrypted_content are)",
                                 f"{param}.content[{j}].type", "unsupported_parameter")
    body = "".join(texts)
    if body.startswith("Message Type:"):
        return body
    author = item.get("author") if isinstance(item.get("author"), str) and item.get("author") else "another agent"
    recipient = item.get("recipient") if isinstance(item.get("recipient"), str) and item.get("recipient") else "this agent"
    return f"Message from {author} to {recipient}:\n{body}"


def _call_id(item, param):
    value = item.get("call_id")
    if value is not None and not isinstance(value, str):
        raise ResponsesError("call_id must be text", param + ".call_id")
    return value


def input_messages(req: dict) -> list[dict]:
    """`instructions` + `input` -> the chat template's messages."""
    messages = []
    instructions = req.get("instructions")
    if instructions not in (None, ""):
        messages.append({"role": "system", "content": _content(instructions, "instructions")
                         if not isinstance(instructions, str) else instructions})
    items = req.get("input")
    if items is None:
        raise ResponsesError("input is required: a string or an array of input items", "input", "missing_required_parameter")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    if not isinstance(items, list):
        raise ResponsesError("input must be a string or an array of input items", "input")
    thinking = []                                    # reasoning waiting for the assistant turn it belongs to
    commentary = []                                  # fragments attached to a tool turn
    open_turn = None                                 # the assistant message the next function_call joins
    unanswered = set()                               # call ids of the last turn's calls whose outputs have not come yet
    held = []                                        # agent messages that arrived while calls were unanswered

    def flush_held():
        # #4210 #5244: an agent_message that arrives between a turn's calls and their outputs follows those outputs,
        # so the template still sees each call's result right after the call
        messages.extend(held)
        held.clear()

    def close_commentary():
        if commentary:
            open_turn["content"] = "\n".join(commentary)
            commentary.clear()

    def turn(content=""):
        nonlocal open_turn
        close_commentary()
        unanswered.clear()
        open_turn = {"role": "assistant", "content": content}
        if thinking:
            open_turn["reasoning_content"] = "".join(thinking)
            thinking.clear()
        messages.append(open_turn)
        return open_turn

    req_tools = req.get("tools")
    has_tool_records = has_found = has_system_message = False
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ResponsesError("expected an input item object", f"input[{i}]")
        kind = item.get("type") or ("message" if "role" in item else None)
        if not isinstance(kind, str):
            raise ResponsesError(f"input items of type {kind!r} are not supported", f"input[{i}].type",
                                 "unsupported_parameter")
        if held and kind not in _HELD_KEEP_TYPES:
            flush_held()                             # the calls' outputs stopped coming: the held messages go here
            unanswered.clear()
        if kind == "message":
            role = item.get("role")
            if not isinstance(role, str) or role not in _VALID_ROLES:
                raise ResponsesError(f"unknown message role {role!r}", f"input[{i}].role")
            raw_content = item.get("content")
            if isinstance(raw_content, str):
                content = raw_content
            elif raw_content is None:
                content = ""
            else:
                content = _content(raw_content, f"input[{i}].content")
            if role == "assistant":
                text = content if isinstance(content, str) else "".join(
                    p.get("text", "") for p in content if p.get("type") == "text")
                # Some adapters emit the commentary after the calls. Keep the
                # results adjacent to their calls for name lookup and sorting.
                if open_turn is not None and open_turn.get("tool_calls") and not thinking:
                    if text:
                        if not commentary and open_turn["content"]:
                            commentary.append(open_turn["content"])
                        commentary.append(text)
                else:
                    turn(text)
            else:
                close_commentary()
                open_turn = None
                thinking.clear()
                unanswered.clear()
                if role in ("developer", "system"):
                    has_system_message = True
                messages.append({"role": "system" if role == "developer" else role, "content": content})
        elif kind == "reasoning":
            text = _reasoning_text(item, f"input[{i}]")
            if text:
                if open_turn is not None and (open_turn.get("tool_calls") or open_turn["content"]):
                    close_commentary()
                    open_turn = None                 # thinking starts a new model turn
                thinking.append(text)
        elif kind in _CALL_INPUT_TYPES:
            has_tool_records = True
            # #5244: Codex multi-agent v2 also sends its agent calls as multi_agent_call items (the name may be "action")
            field = "action" if kind == "multi_agent_call" and "name" not in item else "name"
            name = item.get(field)
            if not isinstance(name, str) or not name:
                raise ResponsesError(f"a {kind} needs a {field}", f"input[{i}].{field}")
            ns = item.get("namespace")
            if ns is not None and not isinstance(ns, str):
                raise ResponsesError("a tool namespace must be text", f"input[{i}].namespace")
            if ns:
                name = f"{ns}.{name}"
            if kind != "custom_tool_call":
                raw_args = item.get("arguments")
                if isinstance(raw_args, dict):
                    args = raw_args
                elif raw_args is None:
                    args = {}
                else:
                    args = _arguments(raw_args, f"input[{i}].arguments", tools=req_tools, name=name)
            else:
                raw_in = item.get("input")
                args = {"input": raw_in if isinstance(raw_in, str) else ""}
            target = open_turn if open_turn is not None and not thinking else turn()
            call_id = _call_id(item, f"input[{i}]")
            target.setdefault("tool_calls", []).append({"function": {"name": name, "arguments": args},
                                                        "_call_id": call_id})
            if call_id:
                unanswered.add(call_id)
        elif kind == "tool_search_call":
            has_tool_records = True
            # #4621: the model wrote it as the function `tool_search`, so it goes back as that call
            target = open_turn if open_turn is not None and not thinking else turn()
            call_id = _call_id(item, f"input[{i}]")
            target.setdefault("tool_calls", []).append({
                "function": {"name": CLIENT_TOOL_SEARCH, "arguments": _arguments(item.get("arguments"),
                                                                               f"input[{i}].arguments")},
                "_call_id": call_id})
            if call_id:
                unanswered.add(call_id)
        elif kind in _OUTPUT_INPUT_TYPES:
            has_tool_records = True
            call_id = _call_id(item, f"input[{i}]")
            if kind == "tool_search_output":         # declared below, once the results are in the model's order
                has_found = True
                messages.append({"role": "tool", "content": "", "_found": (item, f"input[{i}]"), "_call_id": call_id})
            else:
                raw_out = item.get("output")
                if isinstance(raw_out, str):
                    out_content = raw_out
                elif isinstance(raw_out, dict):
                    out_content = _JSON_ENCODE(raw_out)
                else:
                    out_content = _tool_output(item, f"input[{i}]")
                messages.append({"role": "tool", "content": out_content, "_call_id": call_id})
            close_commentary()
            open_turn = None
            thinking.clear()
            unanswered.discard(call_id)
            if held and not unanswered:
                flush_held()
        elif kind == "agent_message":
            message = {"role": "user", "content": _agent_message(item, f"input[{i}]")}
            close_commentary()
            open_turn = None
            thinking.clear()
            (held if unanswered else messages).append(message)
        elif kind == "additional_tools":
            continue                                 # #782 (Codex): tools the client adds as an input item; see request_tools
        elif kind == "compaction_trigger":
            # #6459 (Codex): remote compaction trigger input item; accept cleanly instead of HTTP 400 so long sessions
            # can compact without aborting. Preserve any explicit prompt/content if supplied, otherwise ignore the marker.
            if item.get("content") not in (None, "", []):
                close_commentary()
                open_turn = None
                thinking.clear()
                messages.append({"role": "user", "content": _content(item.get("content"), f"input[{i}].content")})
            else:
                text = item.get("prompt") or item.get("text")
                if isinstance(text, str) and text.strip():
                    close_commentary()
                    open_turn = None
                    thinking.clear()
                    messages.append({"role": "user", "content": text})
            continue
        elif kind == "item_reference":
            raise ResponsesError("item references need stored responses, and this server keeps none: send the items "
                                 "themselves", f"input[{i}]", "unsupported_parameter")
        else:
            raise ResponsesError(f"input items of type {kind!r} are not supported", f"input[{i}].type",
                                 "unsupported_parameter")
    flush_held()
    close_commentary()
    if has_tool_records:
        _order_tool_results(messages)
    if has_found:
        searched = set()                             # use final (model) order, not arrival order
        for m in messages:
            found = m.pop("_found", None)
            if found is not None:
                m["content"] = _found_declarations(*found, searched)
    if not has_system_message:
        # At most one system turn, the separate leading instructions.
        return messages
    # leading system/developer messages (Codex: instructions, then its developer message) become one system message
    # at the start; later ones become user messages in place, as on the chat path
    lead = 0
    while lead < len(messages) and messages[lead]["role"] == "system" and isinstance(messages[lead]["content"], str):
        lead += 1
    if lead > 1:
        messages[:lead] = [{"role": "system", "content": "\n\n".join(m["content"] for m in messages[:lead])}]
    return _late_system_to_user(messages)


def _order_tool_results(messages):
    """The template places tool results by position: each run of tool messages is put in the order of the calls of
    the assistant turn before it (a client may send the results in the order they finished), then the private call
    ids are dropped (Inkling: after each result has been given the name of its call, #7051)."""
    _name_tool_results(messages)
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        if i and j - i > 1:
            calls = messages[i - 1].get("tool_calls") or ()
            rank = {c["_call_id"]: k for k, c in enumerate(calls) if c.get("_call_id")}
            if rank:
                unknown = len(calls)
                previous = -1
                for k in range(i, j):
                    current = rank.get(messages[k].get("_call_id"), unknown)
                    if current < previous:
                        messages[i:j] = sorted(messages[i:j], key=lambda m: rank.get(m.get("_call_id"), unknown))
                        break
                    previous = current
        i = j
    for m in messages:
        m.pop("_call_id", None)
        for c in m.get("tool_calls") or []:
            c.pop("_call_id", None)


def _declare(tool, param, tools, names, namespace=None, ns_description=""):
    """One function, custom or client-side tool_search tool -> its template declaration in `tools` and its template
    name in `names` ({template name: (namespace, name, kind)})."""
    kind = tool.get("type")
    name = CLIENT_TOOL_SEARCH if kind == "tool_search" else tool.get("name")   # Codex's search has no name
    if not isinstance(name, str) or not name:
        raise ResponsesError("a tool needs a name", param + ".name")
    flat = f"{namespace}.{name}" if namespace else name
    description = tool.get("description") or ""
    if not isinstance(description, str):
        raise ResponsesError("a tool description must be text", param + ".description")
    if ns_description:
        description = ns_description + ("\n\n" + description if description else "")
    if kind in _FUNC_OR_SEARCH_TYPES:
        params = tool.get("parameters")
        if params is not None and not isinstance(params, dict):
            raise ResponsesError("parameters must be a schema object", param + ".parameters")
        if not params:
            params = {"type": "object", "properties": {}}
    else:                                            # custom: free-form text, maybe in a grammar the model reads
        fmt = tool.get("format") or {}
        if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
            description += f"\n\nThe input must follow this {fmt.get('syntax', '')} grammar:\n{fmt['definition']}"
        params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
                  "required": ["input"]}
    tools.append({"name": flat, "description": description, "parameters": params})
    names[flat] = (namespace, name, kind)


def _declare_tools(given, prefix, tools, names, skipped, ns_descriptions=None):
    """A `tools` array (the request's, or what a tool search found) -> declarations; hosted tools go to `skipped`.
    A namespace's description starts each of its tools' descriptions, unless `ns_descriptions` collects it
    ({namespace: description}) to be said once."""
    for i, tool in enumerate(given):
        param = f"{prefix}[{i}]"
        if not isinstance(tool, dict):
            raise ResponsesError("expected a tool object", param)
        kind = tool.get("type")
        if not isinstance(kind, str):
            raise ResponsesError("a tool needs a type", param + ".type")
        if kind in _DECLARED_TOOL_TYPES:
            _declare(tool, param, tools, names)
        elif kind == "namespace":
            ns_name = tool.get("name")
            ns_description = tool.get("description") or ""
            if not isinstance(ns_name, str) or not ns_name:
                raise ResponsesError("a namespace needs a name", param + ".name")
            if not isinstance(ns_description, str):
                raise ResponsesError("a namespace description must be text", param + ".description")
            members = tool.get("tools")
            if members is not None and not isinstance(members, list):
                raise ResponsesError("namespace tools must be an array", param + ".tools")
            if ns_descriptions is not None:
                if ns_description and isinstance(ns_name, str) and ns_name:
                    ns_descriptions.setdefault(ns_name, ns_description)
                ns_description = ""
            for j, member in enumerate(members or ()):
                if not isinstance(member, dict) or member.get("type", "function") not in ("function", "custom"):
                    raise ResponsesError("a namespace holds function tools", f"{param}.tools[{j}]")
                _declare({"type": "function", **member}, f"{param}.tools[{j}]", tools, names, tool.get("name"),
                         ns_description)
        elif kind == "tool_search" and tool.get("execution") == "client":
            # #1917: the client runs this search itself, so the model gets an ordinary function to call; one is enough
            if CLIENT_TOOL_SEARCH not in names:
                _declare(tool, param, tools, names)
        else:
            skipped.append(kind)                     # the model cannot run OpenAI's hosted tools: left out


def request_tools(req: dict, *, keep_prompt_tools=False):
    """-> (template tools or None, {template name: (namespace, name, kind)}, names of hosted tools left out)."""
    tools, names, skipped = [], {}, []
    given = req.get("tools") or []
    if not isinstance(given, list):
        raise ResponsesError("tools must be an array", "tools")
    # #782 (Codex v0.160): `additional_tools` input items carry more tool definitions (a `tools` array, as the request
    # has); they join the request's own, and an item without a usable array adds nothing
    req_input = req.get("input")
    _declare_tools(given, "tools", tools, names, skipped)
    if isinstance(req_input, list):
        for i, item in enumerate(req_input):
            if isinstance(item, dict) and item.get("type") == "additional_tools" and isinstance(item.get("tools"), list):
                _declare_tools(item["tools"], f"input[{i}].tools", tools, names, skipped)
    choice = req.get("tool_choice")
    if choice == "none" and not keep_prompt_tools:
        return None, names, skipped
    return tools or None, names, skipped


def _found_tools(item, param):
    """A `tool_search_output` item -> (the declarations of the tools it found, their names, {namespace: its
    description})."""
    tools, names, ns_descriptions = [], {}, {}
    found = item.get("tools")
    _declare_tools(found if isinstance(found, list) else [], param + ".tools", tools, names, [], ns_descriptions)
    return tools, names, ns_descriptions


def _found_declarations(item, param, searched: set) -> str:
    """A tool search's result as the model reads it, at the place the search answered: the tools no earlier search
    declared, as the template declares tools (one JSON object per line in <tools>), each namespace's description said
    once in the conversation, before its first tools.  A tool found again is only named.  `searched` holds what
    earlier searches declared: tool names, and ("namespace", name) for the namespaces they described."""
    tools, names, ns_descriptions = _found_tools(item, param)
    if not tools:
        return "No tools matched this search."
    new = []
    again = []
    again_seen = set()
    new_namespaces = set()
    for t in tools:
        tname = t["name"]
        if tname not in searched:
            new.append(t)
            searched.add(tname)
            new_namespaces.add(names[tname][0])
        elif tname not in again_seen:
            again.append(tname)
            again_seen.add(tname)
    parts = []
    if new:
        notes = []
        for ns, text in ns_descriptions.items():
            if isinstance(ns, str) and ns and ("namespace", ns) not in searched:
                if ns in new_namespaces:
                    notes.append(f"{ns}: {text}")
                    searched.add(("namespace", ns))
        lines = "\n".join(_JSON_ENCODE(t) for t in new)
        head = "\n\n".join(["These functions can be called from now on:", *notes])
        parts.append(f"{head}\n<tools>\n{lines}\n</tools>")
    if again:
        parts.append("Already available: " + ", ".join(again))
    return "\n".join(parts)


def client_found_tools(req: dict):
    """#4621: the request-scoped list of the tools Codex's client-side tool searches found in this request's input
    (`tool_search_output` items) -> (declarations in request_tools' template form, {template name: (namespace, name,
    kind)} as request_tools' `names`).  A tool found twice is listed once; a request with no search returns ([], {}).
    The prompt has them where each search answered (input_messages), never in its tool list: adding them there would
    change the prompt's start and drop the conversation cache with every search.  Whether the tool-call parser and the
    response accept these names is decided where the request's tools and names reach them (serve/server.py's
    /v1/responses handler, after the prompt is made): that eligibility change is separate (ENG-SERVE)."""
    tools, names = [], {}
    req_input = req.get("input")
    for i, item in enumerate(req_input if isinstance(req_input, list) else ()):
        if isinstance(item, dict) and item.get("type") == "tool_search_output":
            found, found_names, _ = _found_tools(item, f"input[{i}]")
            for t in found:                                        # a tool found twice is declared once
                k = t["name"]
                if k not in names:
                    tools.append(t)
                    names[k] = found_names[k]
    return tools, names


def _turn_body(req: dict):
    meta = req.get("client_metadata")
    raw = meta.get("x-codex-turn-metadata") if isinstance(meta, dict) else None
    try:
        turn = _json_loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return None
    return turn if isinstance(turn, dict) else None


def _title_text(req: dict) -> str:
    """The user line Codex asked to name, cut to the schema's 36 characters."""
    items = req.get("input")
    def texts():
        if isinstance(items, str):
            yield items
        elif isinstance(items, list):
            for item in items:
                if not isinstance(item, dict) or item.get("role") != "user":
                    continue
                content = item.get("content")
                if isinstance(content, str):
                    yield content
                elif isinstance(content, list):
                    for piece in content:
                        if isinstance(piece, dict) and isinstance(piece.get("text"), str):
                            yield piece["text"]

    # A marker anywhere overrides earlier commentary. Since parts are joined
    # with newlines, neither the marker nor a candidate line can span parts.
    first = ""
    marked = False
    marker = "User prompt:"
    for part in texts():
        pos = -1 if marked else part.find(marker)
        if pos >= 0:
            marked = True
            first = ""
            start = pos + len(marker)
        elif first:
            continue
        else:
            start = 0
        # Same Unicode line breaks as splitlines(), without splitting the
        # entire history or successively slicing a long punctuation suffix.
        for m in _TITLE_LINES.finditer(part, start):
            lo, hi = m.span()
            while lo < hi and part[lo].isspace():
                lo += 1
            if lo == hi:
                continue
            while hi > lo and part[hi-1].isspace():
                hi -= 1
            while lo < hi and part[lo] in " \"'`":
                lo += 1
            while hi > lo and part[hi-1] in " \"'`":
                hi -= 1
            while hi > lo and part[hi-1] in _TITLE_TRAILING_PUNCT:
                hi -= 1
                while hi > lo and part[hi-1].isspace():
                    hi -= 1
            first = part[lo:min(hi,lo+36)].rstrip() or "Untitled"
            break
        if marked and first:
            break
    return first or "Untitled"


def thread_title_events(req: dict, model: str):
    """Codex's thread-title turn, answered here. None when this request is not one.

    Codex 0.160 sends this beside the user turn: another session, no tools, the full instructions. Running it on the
    one prefix cache replaces the conversation.
    """
    if (_turn_body(req) or {}).get("thread_source") != "thread_title":
        return None
    check_request(req)
    text = _JSON_ENCODE({"title": _title_text(req)})
    asm = Assembler(req, model, 0, {}, False, json_mode=False)
    events = asm.start()
    events += asm._open({"id": new_id("msg"), "type": "message", "status": "in_progress", "role": "assistant",
                         "content": []})
    asm.item["content"][0]["text"] = text
    events.append(asm.event("response.output_text.delta", item_id=asm.item["id"], output_index=asm.index,
                            content_index=0, delta=text, logprobs=[]))
    events += asm.close()
    asm.response["usage"] = {
        "input_tokens": 0, "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 0, "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 0}
    asm.response["status"] = "completed"
    asm.response["completed_at"] = int(time.time())
    events.append(asm.event("response.completed", response=asm.snapshot()))
    return events


# Codex's local compaction (the context is full, or /compact) sends its conversation again with `tools: []`
# (codex-rs/core/src/compact.rs: `Prompt { input, base_instructions, ..Default::default() }`).  The template writes
# the tools at the top of the prompt, so that prompt shares almost nothing with the one the engine holds and the whole
# conversation is read again, at its longest.  So the tools a Codex conversation's last prompt was rendered with are
# kept, and that conversation's compaction prompt is rendered with them.  Only the prompt: the parser and the response
# get the request's own tools, which are none.  Codex says what a request is and whose it is in
# client_metadata["x-codex-turn-metadata"] (a JSON string, Codex 0.140 and later): `request_kind` and the
# conversation's `session_id` and `thread_id` (a sub-agent shares its parent's session, not its thread; a fork gets
# its own).  `prompt_cache_key` is not used: it groups requests for caching, and Codex gives sub-agents and ephemeral
# forks their parent's. Do not share schema history between separately served models or API principals.
class PromptToolCache:
    """Bounded, service-local schema snapshots, only used by opt-in Codex compaction."""
    def __init__(self, max_entries=4, max_bytes=1 << 20):
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.entries = OrderedDict()
        self.size = 0
        self.lock = threading.Lock()

    @staticmethod
    def _key(turn, principal):
        if not turn:
            return None
        sid, tid = turn.get("session_id"), turn.get("thread_id")
        if not all(isinstance(k, str) and 0 < len(k) <= 512 for k in (sid, tid)):
            return None
        return principal, sid, tid

    def lookup(self, req, tools, principal=None):
        if tools is not None or req.get("tools"):
            return tools
        turn = _turn_body(req)
        key = self._key(turn, principal)
        if key is None or turn.get("request_kind") != "compaction":
            return tools
        with self.lock:
            saved = self.entries.get(key)
            if saved is not None:
                self.entries.move_to_end(key)
        return _json_loads(saved) if saved is not None else tools

    def remember(self, req, tools, principal=None):
        turn = _turn_body(req)
        key = self._key(turn, principal)
        if key is None or turn.get("request_kind") == "compaction" or turn.get("thread_source") == "thread_title":
            return
        try:
            data = _JSON_STRICT_ENCODE(tools).encode("utf-8") if tools else b""
        except (TypeError, ValueError, UnicodeError, RecursionError):
            data = b""
        with self.lock:
            self.size -= len(self.entries.pop(key, b""))
            if data and len(data) <= self.max_bytes:
                self.entries[key] = data
                self.size += len(data)
            while self.size > self.max_bytes or len(self.entries) > self.max_entries:
                self.size -= len(self.entries.popitem(last=False)[1])


# Standalone/offline tools need no service. Keep their historical one-slot policy;
# the server never uses this module cache.
_offline_prompt_tools = PromptToolCache(max_entries=1)


def prompt_tools(req, tools):
    return _offline_prompt_tools.lookup(req, tools)


def prompt_made(req, tools):
    _offline_prompt_tools.remember(req, tools)


def text_format(req: dict):
    """`text.format` -> the chat path's response_format (None: plain text)."""
    text = req.get("text")
    if text is None:
        return None
    if not isinstance(text, dict):
        raise ResponsesError("text must be an object", "text")
    fmt = text.get("format")
    if fmt is None:
        return None
    if not isinstance(fmt, dict):
        raise ResponsesError("text.format must be an object", "text.format")
    kind = fmt.get("type")
    if kind in (None, "text"):
        return None
    extra = {"repair_latex_escapes": True} if fmt.get("repair_latex_escapes") is True else {}   # #2893, opt-in
    if fmt.get("directive_position") == "end":
        extra["directive_position"] = "end"
    if kind == "json_object":
        return {"type": "json_object", **extra}
    if kind == "json_schema":
        spec = {k: fmt[k] for k in _JSON_SCHEMA_KEYS if k in fmt}
        return {"type": "json_schema", "json_schema": spec, **extra}
    raise ResponsesError("text.format.type must be text, json_object or json_schema", "text.format.type")


def check_request(req: dict) -> None:
    """What this stateless server cannot do, refused before anything runs."""
    if req.get("previous_response_id"):
        raise ResponsesError("this server keeps no responses (stateless): send the whole conversation in input "
                             "instead of previous_response_id", "previous_response_id", "unsupported_parameter")
    if req.get("conversation"):
        raise ResponsesError("this server keeps no conversations (stateless): send the whole conversation in input",
                             "conversation", "unsupported_parameter")
    if req.get("background"):
        raise ResponsesError("background responses are not supported: use stream or wait for the answer",
                             "background", "unsupported_parameter")
    if req.get("prompt"):
        raise ResponsesError("stored prompt templates are not supported: send instructions and input",
                             "prompt", "unsupported_parameter")
    n = req.get("max_output_tokens")
    # -1 and 0 mean no cap, as max_tokens does on the chat path (docs/DETAILS.md); anything lower is a mistake
    # (a whole number sent as a float, 4096.0, is one: some clients write their JSON numbers that way, #4037)
    if n is not None and (isinstance(n, bool) or not isinstance(n, (int, float)) or
                          (isinstance(n, float) and (not math.isfinite(n) or not n.is_integer())) or
                          n < -1 or n > (1 << 63) - 1):
        raise ResponsesError("max_output_tokens must be a whole number, 1 or more, or -1 or 0 for no cap",
                             "max_output_tokens")
    for fp_name in _FLOAT_PARAMS:
        fp_val = req.get(fp_name)
        if fp_val is not None:
            if isinstance(fp_val, bool) or not isinstance(fp_val, (int, float)):
                raise ResponsesError(f"{fp_name} must be a finite number", fp_name)
            try:
                fp_f = float(fp_val)
            except OverflowError:
                raise ResponsesError(f"{fp_name} must be a finite number", fp_name) from None
            if not math.isfinite(fp_f):
                raise ResponsesError(f"{fp_name} must be a finite number", fp_name)
    reasoning = req.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ResponsesError("reasoning must be an object", "reasoning")


def template_kwargs(req: dict, shared: dict, *, qwen4_effort: bool = False) -> dict:
    reasoning = req.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    if effort is None:
        effort = shared.get("reasoning_effort")      # the Chat settings shared with apps, as on the chat path
    try:
        return effort_kwargs(effort, qwen4_effort=qwen4_effort)
    except ValueError as e:
        raise ResponsesError(str(e), "reasoning.effort") from None


# ------------------------------------------------------------------------------------------------ output
class Assembler:
    """One response: its output items and its typed events, built from Service.run's events.  The non-streaming
    answer is the `response` of the last event, so both modes are the same items."""
    __slots__ = ("names", "encrypted", "json_mode", "emit_intermediate", "prompt_tokens", "seq",
                 "_output_index", "item", "_fragments", "json_text", "called", "response")

    def __init__(self, req: dict, model: str, prompt_tokens: int, names: dict, encrypted: bool,
                 json_mode: bool = False, *, emit_intermediate: bool = True):
        self.names, self.encrypted, self.json_mode = names, encrypted, json_mode
        self.emit_intermediate = emit_intermediate
        self.prompt_tokens = prompt_tokens
        self.seq = 0
        self._output_index = -1
        self.item = None                             # the open output item
        self._fragments = None                      # open item fragments list, not yet materialized for the wire
        self.json_text = []                          # structured output: the answer, held until it is checked
        self.called = False                          # a tool call was made: this turn is not the final answer
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        self.response = {
            "id": new_id("resp"), "object": "response", "created_at": int(time.time()), "status": "in_progress",
            "background": False, "error": None, "incomplete_details": None,
            "instructions": req.get("instructions"), "max_output_tokens": req.get("max_output_tokens"),
            "model": model, "output": [], "parallel_tool_calls": req.get("parallel_tool_calls", True),
            "previous_response_id": None,
            "reasoning": {"effort": reasoning.get("effort"), "summary": reasoning.get("summary")},
            "store": False, "temperature": req.get("temperature"),
            "text": req.get("text") if isinstance(req.get("text"), dict) else {"format": {"type": "text"}},
            "tool_choice": req.get("tool_choice", "auto"), "tools": req.get("tools") or [],
            "top_p": req.get("top_p"), "truncation": "disabled", "usage": None, "user": None,
            "metadata": req.get("metadata") or {}}

    # --- events
    def event(self, kind, **data) -> dict:
        e = {"type": kind, "sequence_number": self.seq, **data}
        self.seq += 1
        return e

    def _materialize(self):
        # Only snapshots (including keep-alives and failure) and closing
        # need the full item. A delta must not recopy every previous one.
        frags = self._fragments
        if frags is not None:
            text = frags[0] if len(frags) == 1 else "".join(frags)
            if len(frags) > 1:
                self._fragments = [text]
            if self.item["type"] == "function_call":
                self.item["arguments"] = text
            else:
                self.item["content"][0]["text"] = text

    @staticmethod
    def _clone_part(part: dict) -> dict:
        cloned = dict(part)
        for key in ("annotations", "logprobs"):
            if isinstance(cloned.get(key), list):
                cloned[key] = list(cloned[key])
        return cloned

    @classmethod
    def _clone_item(cls, item: dict) -> dict:
        cloned = dict(item)
        if isinstance(cloned.get("content"), list):
            cloned["content"] = [cls._clone_part(p) if isinstance(p, dict) else p for p in cloned["content"]]
        if isinstance(cloned.get("summary"), list):
            cloned["summary"] = [dict(p) if isinstance(p, dict) else p for p in cloned["summary"]]
        if isinstance(cloned.get("arguments"), dict):
            cloned["arguments"] = _clone_json_value(cloned["arguments"])
        return cloned

    def snapshot(self) -> dict:
        self._materialize()
        snap = dict(self.response)
        snap["output"] = [self._clone_item(it) if isinstance(it, dict) else it for it in self.response["output"]]
        for key in ("reasoning", "error", "incomplete_details", "usage"):
            val = self.response.get(key)
            if isinstance(val, (dict, list)):
                snap[key] = _clone_json_value(val)
        return snap

    def start(self) -> list[dict]:
        if not self.emit_intermediate:
            return []
        return [self.event("response.created", response=self.snapshot()),
                self.event("response.in_progress", response=self.snapshot())]

    def in_progress(self) -> dict:
        """A keep-alive a client counts as activity (SSE comments are not events: Codex's idle timer ignores them)."""
        return self.event("response.in_progress", response=self.snapshot())

    def _open(self, item) -> list[dict]:
        output = self.response["output"]
        output.append(item)
        idx = len(output) - 1
        self._output_index = idx
        self.item = item
        out = []
        if self.emit_intermediate:
            out.append(self.event("response.output_item.added", output_index=idx, item=self._clone_item(item)))
        if item["type"] == "message":
            part = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
            item["content"].append(part)
            if self.emit_intermediate:
                out.append(self.event("response.content_part.added", item_id=item["id"], output_index=idx,
                                      content_index=0,
                                      part={"type": "output_text", "text": "", "annotations": [], "logprobs": []}))
        return out

    @property
    def index(self) -> int:
        return len(self.response["output"]) - 1

    def close(self, status=None) -> list[dict]:
        self._materialize()
        self._fragments = None
        item, self.item = self.item, None
        if item is None:
            return []
        itype = item["type"]
        item["status"] = status or ("incomplete" if itype in _CALL_ITEMS_SET else "completed")
        if itype == "reasoning" and self.encrypted:
            content = item.get("content") or []
            item["encrypted_content"] = ENCRYPTED_PREFIX + base64.b64encode(
                _JSON_ENCODE({"text": content[0]["text"] if content else ""}).encode("utf-8")).decode("ascii")
        if not self.emit_intermediate:
            return []
        output = self.response["output"]
        at, out = (len(output) - 1 if output and output[-1] is item else output.index(item)), []
        if itype == "message":
            content = item.get("content") or []
            if content:
                part = content[0]
                out += [self.event("response.output_text.done", item_id=item["id"], output_index=at, content_index=0,
                                   text=part["text"], logprobs=[]),
                        self.event("response.content_part.done", item_id=item["id"], output_index=at, content_index=0,
                                   part=self._clone_part(part))]
        elif itype == "reasoning":
            content = item.get("content") or []
            text = content[0]["text"] if content else ""
            out.append(self.event("response.reasoning_text.done", item_id=item["id"], output_index=at,
                                  content_index=0, text=text))
        elif itype == "function_call":
            out.append(self.event("response.function_call_arguments.done", item_id=item["id"], output_index=at,
                                  name=item["name"], arguments=item["arguments"]))
        elif itype == "custom_tool_call":
            out.append(self.event("response.custom_tool_call_input.done", item_id=item["id"], output_index=at,
                                  input=item["input"]))
        out.append(self.event("response.output_item.done", output_index=at, item=self._clone_item(item)))
        return out

    def _append(self, text):
        frags = self._fragments
        if frags is None:
            self._fragments = [text]
        else:
            frags.append(text)

    def feed(self, ev: Event) -> list[dict]:
        kind = ev.kind
        if kind == "content":
            text = ev.text
            if not text:
                return []
            if self.json_mode:                       # sent once it is checked (finish)
                out = self.close()
                self.json_text.append(text)
                return out
            item = self.item
            if item is not None and item["type"] == "message":
                frags = self._fragments
                if frags is None:
                    self._fragments = [text]
                else:
                    frags.append(text)
                if not self.emit_intermediate:
                    return []
                seq = self.seq
                self.seq = seq + 1
                return [{"type": "response.output_text.delta", "sequence_number": seq,
                         "item_id": item["id"], "output_index": self._output_index,
                         "content_index": 0, "delta": text, "logprobs": []}]
            out = self.close()
            out += self._open({"id": new_id("msg"), "type": "message", "status": "in_progress",
                               "role": "assistant", "content": []})
            self._append(text)
            if self.emit_intermediate:
                seq = self.seq
                self.seq = seq + 1
                out.append({"type": "response.output_text.delta", "sequence_number": seq,
                            "item_id": self.item["id"], "output_index": self._output_index,
                            "content_index": 0, "delta": text, "logprobs": []})
            return out
        if kind == "reasoning":
            text = ev.text
            if not text:
                return []
            item = self.item
            if item is not None and item["type"] == "reasoning":
                frags = self._fragments
                if frags is None:
                    self._fragments = [text]
                else:
                    frags.append(text)
                if not self.emit_intermediate:
                    return []
                seq = self.seq
                self.seq = seq + 1
                return [{"type": "response.reasoning_text.delta", "sequence_number": seq,
                         "item_id": item["id"], "output_index": self._output_index,
                         "content_index": 0, "delta": text}]
            out = self.close()
            out += self._open({"id": new_id("rs"), "type": "reasoning", "status": "in_progress", "summary": [],
                               "content": [{"type": "reasoning_text", "text": ""}]})
            self._append(text)
            if self.emit_intermediate:
                seq = self.seq
                self.seq = seq + 1
                out.append({"type": "response.reasoning_text.delta", "sequence_number": seq,
                            "item_id": self.item["id"], "output_index": self._output_index,
                            "content_index": 0, "delta": text})
            return out
        if kind == "tool_args":
            item = self.item
            if item is None or ev.call is None or item.get("call_id") != ev.call.id:
                return []
            delta = ev.text or ""
            if not delta:
                return []
            if item["type"] == "function_call":         # a custom tool's input is sent whole, at its end
                frags = self._fragments
                if frags is None:
                    self._fragments = [delta]
                else:
                    frags.append(delta)
                if not self.emit_intermediate:
                    return []
                seq = self.seq
                self.seq = seq + 1
                return [{"type": "response.function_call_arguments.delta", "sequence_number": seq,
                         "item_id": item["id"], "output_index": self._output_index, "delta": delta}]
            return []
        out = []
        if kind == "tool_start":
            out += self.close()
            out += self._call_started()
            out += self._open(self._call_item(ev))
        elif kind == "tool_call":
            if ev.call is None:
                return out
            item = self.item
            if item is None or item.get("call_id") != ev.call.id:     # a call that was not announced while written
                out += self.close()
                out += self._call_started()
                out += self._open(self._call_item(ev))
                item = self.item
            # Some dialects announce a call, then yield only its final object.
            # Do not publish an empty argument string in that valid sequence.
            if item["type"] == "function_call" and not self._fragments:
                item["arguments"] = _JSON_ENCODE(ev.call.arguments)
                if self.emit_intermediate:
                    out.append(self.event("response.function_call_arguments.delta", item_id=item["id"],
                                          output_index=self._output_index, delta=item["arguments"]))
            if item["type"] == "custom_tool_call":
                value = ev.call.arguments.get("input") if isinstance(ev.call.arguments, dict) else None
                item["input"] = value if isinstance(value, str) else _JSON_ENCODE(ev.call.arguments)
                if self.emit_intermediate:
                    out.append(self.event("response.custom_tool_call_input.delta", item_id=item["id"],
                                          output_index=self._output_index, delta=item["input"]))
            elif item["type"] == "tool_search_call":    # the client reads an object, sent whole: no argument deltas
                item["arguments"] = ev.call.arguments if isinstance(ev.call.arguments, dict) else {}
            out += self.close("completed")
        return out

    def _release(self, text: str, status=None) -> list[dict]:
        """A held structured answer (or the words written beside a tool call) as one message item."""
        if not text.strip():
            return []
        out = self._open({"id": new_id("msg"), "type": "message", "status": "in_progress", "role": "assistant",
                          "content": []})
        self.item["content"][0]["text"] = text
        if self.emit_intermediate:
            out.append(self.event("response.output_text.delta", item_id=self.item["id"], output_index=self._output_index,
                                  content_index=0, delta=text, logprobs=[]))
        out.extend(self.close(status))
        return out

    def _call_started(self) -> list[dict]:
        """The first tool call of a JSON-format turn: this turn is not the final answer, so what the model wrote
        before the call goes out as it is, ahead of the call, and the schema is checked on the turn that ends in
        text (#782)."""
        out = []
        if self.json_mode and not self.called:
            out = self._release("".join(self.json_text))
            self.json_text = []
        self.called = True
        return out

    def _call_item(self, ev: Event) -> dict:
        namespace, name, kind = self.names.get(ev.call.name, (None, ev.call.name, "function"))
        if kind == "custom":
            item = {"id": new_id("ctc"), "type": "custom_tool_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "input": ""}
        elif kind == "tool_search":                  # Codex's item: no name, and the client runs the search
            item = {"id": new_id("tsc"), "type": "tool_search_call", "status": "in_progress", "call_id": ev.call.id,
                    "execution": "client", "arguments": {}}
        else:
            item = {"id": new_id("fc"), "type": "function_call", "status": "in_progress", "call_id": ev.call.id,
                    "name": name, "arguments": ""}
        if namespace:
            item["namespace"] = namespace
        return item

    def finish(self, done: dict, validate=None) -> list[dict]:
        """The end: close what is open, then response.completed (or .incomplete when max_output_tokens ran out).
        `validate(text, finish)` checks a structured answer and returns its text (or raises)."""
        length = done.get("finish") == "length"
        # a call still open was cut off (its tool_call never came, #211): incomplete, whatever the finish
        unfinished = self.item is not None and self.item["type"] in _CALL_ITEMS_SET
        out = self.close("incomplete" if length or unfinished else "completed")
        if self.json_mode:
            text = "".join(self.json_text)
            self.json_text = []
            if self.called:
                out += self._release(text)           # beside a tool call: as written (#782)
            elif length:
                out += self._release(text, "incomplete")   # cut short: the check takes only finish stop, so ended as plain text is
            else:
                out += self._release(validate(text, done.get("finish")) if validate is not None else text)
        prompt, n, reused, reasoning_n = usage_counts(done, self.prompt_tokens)
        self.response["usage"] = {
            "input_tokens": prompt, "input_tokens_details": {"cached_tokens": reused},
            "output_tokens": n, "output_tokens_details": {"reasoning_tokens": reasoning_n},
            "total_tokens": prompt + n}
        # #3796 / (a): the markers /v1/chat/completions carries, at the top level of the response object
        if done.get("rejected_tool_calls"):
            self.response["strata_rejected_tool_calls"] = done["rejected_tool_calls"]
        if done.get("unread_tool_markup"):
            self.response["strata_unread_tool_markup"] = done["unread_tool_markup"]
        if length:
            self.response["status"] = "incomplete"
            self.response["incomplete_details"] = {"reason": "max_output_tokens"}
            out.append(self._with_timings(self.event("response.incomplete", response=self.snapshot()), done))
            return out
        self.response["status"] = "completed"
        self.response["completed_at"] = int(time.time())
        out.append(self._with_timings(self.event("response.completed", response=self.snapshot()), done))
        return out

    @staticmethod
    def _with_timings(event: dict, done: dict) -> dict:
        """Top-level `timings` on the final event, as /v1/chat/completions has them (#107)."""
        if done.get("timings"):
            event["timings"] = done["timings"]
        return event

    def failed(self, message: str, code: str = "server_error") -> dict:
        """response.failed: an error after the stream started (the HTTP status is already sent)."""
        if self.item is not None:
            self._materialize()
            self._fragments = None
            self.item["status"] = "incomplete"
            self.item = None
        self.json_text.clear()
        self.response["status"] = "failed"
        self.response["error"] = {"code": code, "message": message}
        return self.event("response.failed", response=self.snapshot())


def collect(events) -> dict:
    """The non-streaming answer: the final response object."""
    last = None
    for e in events:
        if e is not None:
            last = e
    if last is None:
        return {}
    resp = last.get("response") or {}
    if last.get("timings"):                          # as on a whole /v1/chat/completions reply (#107)
        return {**resp, "timings": last["timings"]}
    return resp
