"""JSON response formats at the HTTP boundary: prompt once, validate before delivery.

The native engine has no grammar decoder. Failed generations are errors, never
silently retried or returned as successful structured output.

`jsonschema` is optional (no new hard dependency of the server): json_object needs only the standard library, and
json_schema is checked against its schema when the package is installed - without it, only that the answer is one
JSON object, and the server says so once.
"""
from collections import OrderedDict
import json
import re
import sys
import threading


class StructuredOutputError(RuntimeError):
    pass


class _ObjectError:
    absolute_path = ()
    message = "the answer is not a JSON object"


_OBJECT_ERROR = _ObjectError()


class _ObjectOnly:
    """The validator for json_object, and for json_schema without jsonschema: one JSON object."""

    def iter_errors(self, value):
        if not isinstance(value, dict):
            yield _OBJECT_ERROR


_OBJECT_ONLY = _ObjectOnly()


class _Repairing:
    """A validator that also tells validated_json to retry once, after a strict parse failed, with the backslashes that
    are not valid JSON escapes doubled (response_format "repair_latex_escapes": true, #2893)."""
    repair_escapes = True

    def __init__(self, inner):
        self.inner = inner

    def iter_errors(self, value):
        return self.inner.iter_errors(value)


_HEX = "0123456789abcdefABCDEF"
_LATEX_ESCAPE_RE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')
_JSON_SCAN_RE = re.compile(r'"(?:[^"\\]+|\\.)*(?:"|\\?$)|[{}]', re.DOTALL)
_JSON_DECODER = json.JSONDecoder()

_DIRECTIVE_PREFIX = (
    "OUTPUT FORMAT REQUIREMENT: Return exactly one JSON object matching the JSON Schema below. "
    "No Markdown, headings, code fences, commentary, or text outside the JSON. "
    "Use every required field, correct types, and only allowed fields. "
    "Put all requested writing inside the appropriate JSON string fields.\nJSON Schema:\n"
)
_WITH_TOOLS_SUFFIX = (
    "\nThis applies only to your final answer. To use a tool, call it as usual; the JSON object is "
    "what you write once you are done with the tools."
)
_JSON_OBJECT_DIRECTIVE = _DIRECTIVE_PREFIX + '{"type":"object"}'
_JSON_OBJECT_DIRECTIVE_TOOLS = _JSON_OBJECT_DIRECTIVE + _WITH_TOOLS_SUFFIX

# Bounded thread-safe LRU cache for compiled json_schema validators and serialized schema directives.
_SCHEMA_CACHE_MAX = 128
# Entry count alone allows arbitrarily large schema text and validators to be
# retained across requests. This limits serialized key storage, not total RSS.
_SCHEMA_CACHE_MAX_KEY_BYTES = 64 * 1024
_SCHEMA_CACHE_LOCK = threading.Lock()
_SCHEMA_CACHE: OrderedDict[tuple[str, object], tuple[object, str]] = OrderedDict()


def _repair_escape_match(match: re.Match) -> str:
    token = match.group(0)
    return token if len(token) > 1 else "\\\\"


def repair_latex_escapes(text: str) -> str:
    r"""Double every backslash that does not start a valid JSON escape, so \alpha and \gamma read as text.
    The valid escapes (\b \f \n \r \t \/ \" and a well-formed \uXXXX) stay as they are: a model cannot be told
    from LaTeX there, so a \beta next to a \alpha comes back with a backspace. Pairs of backslashes are skipped."""
    if "\\" not in text:
        return text
    return _LATEX_ESCAPE_RE.sub(_repair_escape_match, text)


_jsonschema = None                     # (validators, SchemaError, Registry, NoSuchResource), False when not installed
_jsonschema_lock = threading.Lock()


def jsonschema_modules():
    """jsonschema, imported on first use; None when it is not installed (said once, in the server window)."""
    global _jsonschema
    with _jsonschema_lock:
        if _jsonschema is None:
            try:
                from jsonschema import validators
                from jsonschema.exceptions import SchemaError
                from referencing import Registry
                from referencing.exceptions import NoSuchResource
                _jsonschema = (validators, SchemaError, Registry, NoSuchResource)
            except ImportError:
                _jsonschema = False
                print('[strata] response_format json_schema: the Python package jsonschema is not installed, so '
                      'answers are only checked to be one JSON object (python -m pip install "jsonschema>=4.23,<5")',
                      flush=True)
        return _jsonschema or None


def _only_objects(node, root, refs=()):
    """True when every value `node` accepts is a JSON object, so "return one JSON object" stays true.

    `type: object`, an anyOf/oneOf whose branches all qualify (e.g. a root union of object shapes, which llama.cpp's
    grammar path accepts and apps send), an allOf with a qualifying member, or a local `$ref` to one of these.
    Anything that can also be an array, string, number, boolean or null (including `type: ["object", "null"]`) is
    not, and a `$ref` cycle never qualifies.
    """
    if not isinstance(node, dict):
        return False
    if node.get("type") == "object":
        return True
    ref = node.get("$ref")
    if isinstance(ref, str) and ref.startswith("#") and ref not in refs:
        target = root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                return False
            target = target[part]
        return _only_objects(target, root, refs + (ref,))
    for key in ("anyOf", "oneOf"):
        branches = node.get(key)
        if isinstance(branches, list) and branches and all(_only_objects(b, root, refs) for b in branches):
            return True
    branches = node.get("allOf")
    return isinstance(branches, list) and any(_only_objects(b, root, refs) for b in branches)


def _check_refs(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in ("$ref", "$dynamicRef") and isinstance(value, str) and not value.startswith("#"):
                raise ValueError("response_format supports only local schema references (#...)")
            _check_refs(value)
    elif isinstance(node, list):
        for value in node:
            _check_refs(value)


def _compile_schema(schema, modules):
    try:
        schema_json = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError):
        schema_json = None

    cache_key = ((schema_json, modules) if schema_json is not None
                 and sys.getsizeof(schema_json) <= _SCHEMA_CACHE_MAX_KEY_BYTES else None)
    if cache_key is not None:
        with _SCHEMA_CACHE_LOCK:
            cached = _SCHEMA_CACHE.get(cache_key)
            if cached is not None:
                _SCHEMA_CACHE.move_to_end(cache_key)
                return cached

    if not _only_objects(schema, schema):
        raise ValueError("response_format schema must accept only JSON objects at its root "
                         "(type object, or anyOf/oneOf of object schemas)")
    _check_refs(schema)
    if modules is None:
        validator = _OBJECT_ONLY
    else:
        validators, SchemaError, Registry, NoSuchResource = modules

        def no_remote(uri):
            raise NoSuchResource(ref=uri)

        try:
            if cache_key is not None:
                # The compiled validator retains its schema: never publish a
                # validator backed by mutable request-owned dicts/lists.
                schema = _JSON_DECODER.decode(schema_json)
            cls = validators.validator_for(schema)
            cls.check_schema(schema)
            validator = cls(schema, registry=Registry(retrieve=no_remote))
        except SchemaError as exc:
            raise ValueError(f"invalid response_format schema: {exc.message}") from exc

    if schema_json is None:
        schema_json = json.dumps(schema, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    directive = _DIRECTIVE_PREFIX + schema_json
    compiled = (validator, directive)
    if cache_key is not None:
        with _SCHEMA_CACHE_LOCK:
            _SCHEMA_CACHE[cache_key] = compiled
            _SCHEMA_CACHE.move_to_end(cache_key)
            if len(_SCHEMA_CACHE) > _SCHEMA_CACHE_MAX:
                _SCHEMA_CACHE.popitem(last=False)
    return compiled


def prepare_format(response_format, messages, with_tools=False):
    if response_format is None:
        return messages, None
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    kind = response_format.get("type")
    if kind == "text":
        return messages, None
    if kind == "json_object":
        validator = _OBJECT_ONLY
        directive = _JSON_OBJECT_DIRECTIVE_TOOLS if with_tools else _JSON_OBJECT_DIRECTIVE
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema needs a schema object")
        if not isinstance(spec.get("name"), str) or not spec["name"]:
            raise ValueError("response_format.json_schema needs a name")
        if "strict" in spec and not isinstance(spec["strict"], bool):
            raise ValueError("response_format.json_schema.strict must be boolean")
        schema = spec["schema"]
        modules = jsonschema_modules()
        validator, directive = _compile_schema(schema, modules)
        if with_tools:
            # /v1/responses (#782): the schema is for the final answer; a turn that calls a tool is not an answer
            directive += _WITH_TOOLS_SUFFIX
    else:
        raise ValueError("response_format.type must be text, json_object or json_schema")

    if response_format.get("repair_latex_escapes") is True:
        validator = _Repairing(validator)
    messages = [dict(message) for message in messages]
    target = None
    if response_format.get("directive_position") == "end":
        target = next((m for m in reversed(messages) if m.get("role") == "user"), None)
    if target is None and messages and messages[0].get("role") == "system":
        target = messages[0]
    if target is not None:
        content = target.get("content") or ""
        target["content"] = (content + [{"type": "text", "text": directive}] if isinstance(content, list)
                             else content + "\n\n" + directive)
    else:
        messages.insert(0, {"role": "system", "content": directive})
    return messages, validator


def extract_json(text: str) -> str:
    """The first JSON object in `text`: a ```-fenced block's inside when there is one, else the text
    from its first `{`.  Empty when there is nothing to take.  The server's json_schema logprobs
    alignment reads the model's own JSON form with it."""
    s = (text or "").strip()
    if not s:
        return ""
    if s.startswith("```"):
        first = s.find("\n")
        if first != -1:
            end = s.find("```", first + 1)
            if end != -1:
                s = s[first + 1:end].strip()
    start = s.find("{")
    if start == -1:
        return s
    if start > 0:
        pos = s.find("[", 0, start)
        # Compute the suffix of only '[' and whitespace once. Replaying the
        # same slice for every earlier bracket made prose before JSON quadratic.
        lead = start
        if pos != -1:
            while lead > pos and (s[lead - 1] == "[" or s[lead - 1].isspace()):
                lead -= 1
        while pos != -1:
            if pos >= lead:
                return s[pos:]
            try:
                value, end = _JSON_DECODER.raw_decode(s, pos)
            except (ValueError, RecursionError):
                pos = s.find("[", pos + 1, start)
                continue
            if isinstance(value, list) and end > start:
                return s[pos:end]
            pos = s.find("[", pos + 1, start)
    depth = 0
    for m in _JSON_SCAN_RE.finditer(s, start):
        tok = m.group(0)
        if tok == "{":
            depth += 1
        elif tok == "}":
            depth -= 1
            if depth == 0:
                return s[start:m.end()]
    return s[start:]


def _no_duplicate_pairs(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


from strata_control.json_helpers import reject_json_constant as _reject_json_constant


def validated_json(text, validator, finish):
    if finish != "stop":
        raise StructuredOutputError(f"structured output was incomplete (finish_reason={finish}); increase the output budget")
    extracted = extract_json(text)
    try:
        value = json.loads(extracted, object_pairs_hook=_no_duplicate_pairs, parse_constant=_reject_json_constant)
        canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, RecursionError) as exc:
        value = None
        if getattr(validator, "repair_escapes", False):      # opt-in (#2893); only after the strict parse failed
            try:
                value = json.loads(repair_latex_escapes(extracted), object_pairs_hook=_no_duplicate_pairs,
                                   parse_constant=_reject_json_constant)
                canonical = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                print("[strata] structured output: repaired backslashes that were not valid JSON escapes", flush=True)
            except (ValueError, TypeError, RecursionError):
                value = None
        if value is None:
            raise StructuredOutputError(f"model did not return valid JSON: {exc}") from exc
    try:
        error = next(validator.iter_errors(value), None)
    except Exception as exc:
        raise StructuredOutputError(f"could not validate structured output: {exc}") from exc
    if error is not None:
        path = "/" + "/".join(str(part) for part in error.absolute_path)
        raise StructuredOutputError(f"model output failed the JSON Schema at {path}: {error.message}")
    return canonical
