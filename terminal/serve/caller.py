"""Bounded, opt-in client hints for /metrics, adapted from upstream b2dfc5f3.
Labels are not credentials. Never read local processes, prompt text, paths or peer addresses.
"""
import hashlib
import os

_SALT = os.urandom(16)
_KNOWN = (("codex", "Codex"), ("claude", "Claude"), ("opencode", "OpenCode"),
          ("antigravity", "Antigravity"), ("open-webui", "Open WebUI"), ("curl/", "curl"))

def request_hint(path, headers, req):
    ua = str(headers.get("User-Agent") or "")[:256].casefold()
    result = {"client": next((name for tag, name in _KNOWN if tag in ua), "other"),
              "dialect": path.rsplit("/", 1)[-1]}
    metadata = req.get("metadata")
    session = (headers.get("X-Session-Id") or req.get("prompt_cache_key")
               or (metadata.get("user_id") if isinstance(metadata, dict) else None))
    if isinstance(session, str) and 0 < len(session) <= 256:
        result["thread"] = hashlib.blake2b(session.encode("utf-8", "surrogatepass"),
                                            key=_SALT, digest_size=12).hexdigest()
    return result
