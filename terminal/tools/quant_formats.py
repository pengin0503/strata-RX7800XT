#!/usr/bin/env python3
"""Per-layer tensor formats of a (sharded) GGUF, read from the headers only (docs/QUANTS.md).

    python tools/quant_formats.py PATH-OR-GLOB [...]           local shards (any shard; all are read)
    python tools/quant_formats.py --hf REPO REV DIR [--json OUT] Hugging Face: HTTP range requests on each shard's
                                                                header, nothing else is downloaded

Prints, per role (routed gate / up / down, shared expert, attention, SSM, hyper-connections, indexer, PLE, embedding,
head): the formats and the layers each one covers, and the bytes; then the routed experts layer by layer.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import pathlib
import re
import sys
import tempfile
import urllib.parse
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gguf_reader as G  # noqa: E402

ROLES = [
    ("routed gate", r"ffn_gate_exps"), ("routed up", r"ffn_up_exps"), ("routed down", r"ffn_down_exps"),
    ("shared expert", r"ffn_(gate|up|down)_shexp\.weight"), ("router", r"ffn_gate_inp"),
    ("attention", r"attn_(q|k|v|qkv|gate|output)\.weight"), ("SSM", r"ssm_(alpha|beta|out)\.weight"),
    ("hyper-connections", r"hc_(attn|ffn)_(up|down|inject)\.weight"), ("indexer", r"indexer\.(q|k)_proj"),
    ("PLE key/value", r"ple_(key|value)\.weight"), ("PLE table", r"^per_layer_token_embd"),
    ("token embedding", r"^token_embd"), ("output head", r"^output(_hc_(up|down))?\.weight"),
]


class RangeFile(io.RawIOBase):
    """Bounded forward/random read of header bytes, never a full download.

    A server ignoring Range is rejected before its body is read. Start with a
    small window and grow only for contiguous reads. Skips need not fetch the
    intervening metadata (e.g. huge unused numeric arrays).
    """

    FIRST_CHUNK = 64 << 10
    CHUNK = 4 << 20
    HEADER_LIMIT = 256 << 20

    def __init__(self, url: str, size: int):
        super().__init__()
        if urllib.parse.urlsplit(url).scheme != "https" or type(size) is not int or size < 0:
            raise ValueError("invalid HTTPS range source or size")
        self.url, self.size, self.limit = url, size, min(size, self.HEADER_LIMIT)
        self.pos, self.buf, self.buf_at = 0, b"", 0
        self.downloaded = 0

    def _fill(self) -> None:
        start = self.pos
        if start >= self.limit:
            raise ValueError("header exceeds bounded range inspection")
        sequential = bool(self.buf) and start == self.buf_at + len(self.buf)
        want = min(self.CHUNK, len(self.buf) * 2 if sequential else self.FIRST_CHUNK)
        end = min(start + want, self.limit) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}",
                                                        "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            # Do not read a 200 response from a server that ignores the range.
            if getattr(resp, "status", None) != 206:
                raise ValueError("range request did not return HTTP 206")
            final_url=getattr(resp,"geturl",lambda:self.url)()
            if urllib.parse.urlsplit(final_url).scheme!="https":
                raise ValueError("range response redirected outside HTTPS")
            expected = f"bytes {start}-{end}/{self.size}"
            if resp.headers.get("Content-Range") != expected:
                raise ValueError("range response Content-Range differs from request or tree size")
            if resp.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("range response is not identity encoded")
            length = end - start + 1
            # One extra byte detects a dishonest response without reading it all.
            data = resp.read(length + 1)
            self.downloaded += len(data)
            if len(data) != length:
                raise ValueError("range response body length differs from Content-Range")
        self.buf, self.buf_at = data, start

    def read(self, n: int = -1) -> bytes:
        if n < 0 or self.pos + n > self.limit:
            raise ValueError("unbounded or oversized header range read")
        if not n:
            return b""
        parts = []
        while n:
            if not self.buf_at <= self.pos < self.buf_at + len(self.buf):
                self._fill()
            off = self.pos - self.buf_at
            take = min(n, len(self.buf) - off)
            parts.append(self.buf[off:off + take])
            self.pos += take
            n -= take
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.pos
        elif whence != io.SEEK_SET:
            raise ValueError("unsupported range seek origin")
        if not 0 <= offset <= self.limit:
            raise ValueError("header seek exceeds bounded range inspection")
        self.pos = offset
        return self.pos

    def tell(self) -> int:
        return self.pos


HEADER_KEYS = frozenset({"general.alignment", "general.architecture", "general.name", "general.type",
                         "split.count", "split.no", "split.tensors.count"})

def keep_header_key(k):
    return k in HEADER_KEYS or k.endswith((".expert_count", ".expert_used_count", ".block_count"))


class Header(G.GGUFFile):
    def __init__(self, name: str, fh, size: int):
        self.path = pathlib.Path(name)
        self.metadata, self.tensors, self.version, self.alignment = {}, [], 0, 32
        self._size, self._pos = size, 0
        try:
            self._parse(fh, keep_header_key)
            self.data_start = self._data_start
            extent, self.exact_extent = self.minimum_payload_extent()
            if extent > self._size:
                raise ValueError("GGUF tensor payload exceeds the declared remote file size")
        except (ValueError, EOFError, OSError) as e:
            raise ValueError(f"{self.path.name}: {e}") from None


def _hf_path(value, *, empty=False):
    value = value.strip("/")
    if not value and empty:
        return ""
    parts = value.split("/")
    if not value or any(p in ("", ".", "..") or "\x00" in p for p in parts):
        raise ValueError("invalid Hugging Face repository path")
    return "/".join(urllib.parse.quote(p, safe="") for p in parts)


def _bounded_json(resp, limit=8 << 20):
    raw = resp.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Hugging Face metadata page exceeds size limit")
    return json.loads(raw)


def _revision(repo, rev):
    if re.fullmatch(r"[0-9a-fA-F]{40}", rev):
        return rev.lower()
    url = f"https://huggingface.co/api/models/{repo}/revision/{urllib.parse.quote(rev, safe='')}"
    with urllib.request.urlopen(url, timeout=60) as resp:
        info = _bounded_json(resp)
    sha = info.get("sha") if isinstance(info, dict) else None
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
        raise ValueError("Hugging Face did not resolve a pinned revision")
    return sha.lower()


def _tree_pages(url):
    """Follow only cursor links on the same origin and immutable tree path."""
    initial = urllib.parse.urlsplit(url)
    seen = set()
    while url:
        if url in seen or len(seen) >= 1024:
            raise ValueError("invalid or cyclic Hugging Face tree pagination")
        seen.add(url)
        with urllib.request.urlopen(url, timeout=60) as resp:
            page = _bounded_json(resp)
            link = resp.headers.get("Link", "")
        if not isinstance(page, list):
            raise ValueError("invalid Hugging Face tree page")
        yield from page
        match = re.search(r'<([^>]+)>\s*;\s*rel="?next"?', link)
        url = urllib.parse.urljoin(url, match.group(1)) if match else None
        if url:
            target = urllib.parse.urlsplit(url)
            if ((target.scheme, target.netloc, urllib.parse.unquote(target.path)) !=
                    (initial.scheme, initial.netloc, urllib.parse.unquote(initial.path)) or target.fragment):
                raise ValueError("Hugging Face pagination attempted to change the pinned tree")


def hf_headers(repo: str, rev: str, d: str) -> list[Header]:
    from concurrent.futures import ThreadPoolExecutor
    repo, folder = _hf_path(repo), _hf_path(d, empty=True)
    sha = _revision(repo, rev)
    suffix = "/" + folder if folder else ""
    entries = {}
    for e in _tree_pages(f"https://huggingface.co/api/models/{repo}/tree/{sha}{suffix}"):
        if not isinstance(e, dict) or e.get("type") != "file":
            continue
        path = e.get("path")
        if not isinstance(path, str) or not path.lower().endswith(".gguf"):
            continue
        encoded = _hf_path(path)
        size = e.get("size")
        if type(size) is not int or size < 0 or path in entries:
            raise ValueError("invalid or duplicate Hugging Face GGUF file entry")
        if folder and not encoded.startswith(folder + "/"):
            raise ValueError("Hugging Face returned a file outside the selected model folder")
        entries[path] = (encoded, size)
        if len(entries) > 256:
            raise ValueError("too many GGUF files; choose a narrower model folder")
    def read_entry(pair):
        path, (encoded, size) = pair
        url = f"https://huggingface.co/{repo}/resolve/{sha}/{encoded}"
        with RangeFile(url, size) as source:
            header = Header(path, source, size)
            header.resolved_revision = sha
            header.downloaded_header_bytes = source.downloaded
            return header
    if not entries:
        return []
    _check_named_shards(pathlib.PurePosixPath(p) for p in entries)
    with ThreadPoolExecutor(max_workers=min(4, len(entries))) as pool:
        return list(pool.map(read_entry, sorted(entries.items())))


_SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$",re.I)


def _check_named_shards(paths):
    groups={}
    for p in paths:
        m=_SHARD.fullmatch(p.name)
        if m:
            base,ordinal,total,ext=m.groups();ordinal,total=int(ordinal),int(total)
            if not 1<=ordinal<=total<=256:
                raise ValueError(f"invalid GGUF shard name: {p.name}")
            groups.setdefault((p.parent,base,total,ext),set()).add(ordinal)
    for (_,base,total,_),members in groups.items():
        if members!=set(range(1,total+1)):
            raise ValueError(f"incomplete GGUF shard set: {base}")


def local_headers(paths):
    """Selecting any shard expands its lexical sibling set; no weight reads."""
    selected=set()
    for expression in paths:
        for file in glob.glob(expression):
            p=pathlib.Path(os.path.abspath(file))
            match=_SHARD.fullmatch(p.name)
            if not match:
                selected.add(p)
                continue
            base,ordinal,count,ext=match.groups()
            count,ordinal=int(count),int(ordinal)
            if not 1<=ordinal<=count<=256:
                raise ValueError(f"invalid GGUF shard name: {p.name}")
            selected.update(p.with_name(f"{base}-{i:05d}-of-{count:05d}{ext}") for i in range(1,count+1))
    if not selected:
        raise ValueError("no GGUF files match the supplied paths")
    # Missing siblings are discovered before any large directory is parsed.
    for p in sorted(selected):
        if not p.is_file():
            raise ValueError(f"missing GGUF shard: {p.name}")
    out=[]
    for p in sorted(selected):
        h=G.GGUFFile(p,keep_metadata=keep_header_key)
        extent,h.exact_extent=h.minimum_payload_extent()
        if extent>h.current_size():
            raise ValueError(f"{p.name}: GGUF payload is shorter than its directory")
        out.append(h)
    return out


def validate_groups(heads):
    if not heads:
        raise ValueError("no GGUF headers found")
    groups={}
    names=set()
    for h in heads:
        m=_SHARD.fullmatch(h.path.name)
        if m:
            base,num,total,ext=m.groups();num,total=int(num),int(total)
            if not 1<=num<=total<=256:
                raise ValueError(f"invalid GGUF shard name: {h.path.name}")
            key=(h.path.parent,base,total,ext)
        else:
            num,total=1,1;key=(h.path.parent,h.path.name,1,"")
        members=groups.setdefault(key,{})
        if num in members:
            raise ValueError(f"duplicate GGUF shard: {h.path.name}")
        members[num]=h
        count_meta,no_meta=h.metadata.get("split.count",total),h.metadata.get("split.no",num-1)
        if type(count_meta) is not int or type(no_meta) is not int or count_meta!=total or no_meta!=num-1:
            raise ValueError(f"GGUF shard filename/metadata mismatch: {h.path.name}")
        for t in h.tensors:
            if t.name in names:
                raise ValueError(f"duplicate tensor across selected GGUFs: {t.name}; choose one model set")
            names.add(t.name)
    for key,members in groups.items():
        total=key[2]
        if set(members)!=set(range(1,total+1)):
            raise ValueError(f"incomplete GGUF shard set: {key[1]}")
        declared=members[1].metadata.get("split.tensors.count")
        actual=sum(len(h.tensors) for h in members.values())
        if declared is not None and (type(declared) is not int or declared!=actual):
            raise ValueError(f"GGUF split tensor count mismatch: {key[1]}")
        for member in members.values():
            other=member.metadata.get("split.tensors.count")
            if other is not None and (type(other) is not int or not 0<=other<=actual):
                raise ValueError(f"GGUF split tensor count mismatch: {member.path.name}")
        arch=members[1].metadata.get("general.architecture")
        if any(h.metadata.get("general.architecture",arch)!=arch for h in members.values()):
            raise ValueError(f"GGUF split architecture mismatch: {key[1]}")
    return groups


def ranges(layers: list[int]) -> str:
    layers = sorted(layers)
    out, i = [], 0
    while i < len(layers):
        j = i
        while j + 1 < len(layers) and layers[j + 1] == layers[j] + 1:
            j += 1
        out.append(str(layers[i]) if i == j else f"{layers[i]}-{layers[j]}")
        i = j + 1
    return ", ".join(out)


_ROLE_PATTERNS = [(role,re.compile(pattern)) for role,pattern in ROLES]
_ROUTED = ("routed gate","routed up","routed down")


def summarize(heads: list[Header]) -> dict:
    groups=validate_groups(heads)
    roles: dict[str, dict[str, dict]] = {}
    layer_types={}
    routing={}
    all_exact=True
    # Keep declared routing geometry only when consistent across the supplied set.
    arch=next((h.metadata.get("general.architecture") for h in heads if h.metadata.get("general.architecture")),None)
    decl_key=arch+".expert_used_count" if isinstance(arch,str) else ""
    declared=[h.metadata[decl_key] for h in heads if decl_key in h.metadata]
    used=declared[0] if declared and all(v==declared[0] for v in declared) else None
    for h in heads:
        for t in h.tensors:
            m = re.match(r"blk\.(\d+)\.", t.name)
            layer = int(m.group(1)) if m else -1
            role=next((role for role,pat in _ROLE_PATTERNS if pat.search(t.name)),"unclassified")
            n=t.expected_bytes()
            all_exact=all_exact and n is not None
            r=roles.setdefault(role,{}).setdefault(t.type_name,{"layers":set(),"bytes":0,"n":0,"unknown_tensors":0})
            r["layers"].add(layer);r["bytes"]+=n or 0;r["n"]+=1;r["unknown_tensors"]+=n is None
            if role in _ROUTED:
                layer_types.setdefault(layer,{}).setdefault(role.split()[1],set()).add(t.type_name)
                layer_info=routing.setdefault(layer,{"roles":set(),"expert_roles":set(),"experts":set(),"routed_wire_bytes":0,"wire_exact":True})
                layer_info["roles"].add(role)
                if t.name.endswith("_exps.weight") and len(t.shape)==3:
                    layer_info["experts"].add(t.shape[-1])
                    layer_info["expert_roles"].add(role)
                layer_info["routed_wire_bytes"]+=n or 0
                layer_info["wire_exact"] &= n is not None
    per_layer={i:{role:"+".join(sorted(types)) for role,types in fields.items()} for i,fields in layer_types.items()}
    routing_layers={}
    for layer,r in routing.items():
        count=next(iter(r["experts"])) if len(r["experts"])==1 else None
        active=used[layer] if isinstance(used,list) and 0<=layer<len(used) else used
        if type(active) is not int or count is None or not 1<=active<=count:
            active=None
        complete=layer>=0 and r["roles"]==set(_ROUTED) and r["expert_roles"]==set(_ROUTED) and count is not None and active is not None and r["wire_exact"]
        routing_layers[layer]={"expert_count":count,"experts_used":active,"routed_wire_bytes":r["routed_wire_bytes"],"complete":complete}
    revisions={getattr(h,"resolved_revision",None) for h in heads}
    return {"roles": roles, "per_layer": per_layer, "routing_layers":routing_layers,
            "wire_exact":all_exact,"model_groups":len(groups),
            "resolved_revision":next(iter(revisions)) if len(revisions)==1 else None,
            "header_transfer_bytes":sum(getattr(h,"downloaded_header_bytes",0) for h in heads)}


def render(name: str, s: dict) -> str:
    lines = [f"### {name}", "", "| Role | Format | Layers | Tensors | GiB |", "|---|---|---|---:|---:|"]
    for role in [r for r,_ in ROLES]+["unclassified"]:
        for ty, r in sorted(s["roles"].get(role, {}).items(), key=lambda kv: -kv[1]["bytes"]):
            lay = "-" if r["layers"] == {-1} else ranges([x for x in r["layers"] if x >= 0])
            size=f"{r['bytes'] / 2**30:.2f}" if not r["unknown_tensors"] else f"≥{r['bytes'] / 2**30:.2f} + ?"
            lines.append(f"| {role} | {ty} | {lay} | {r['n']} | {size} |")
    exp = sum(r["bytes"] for role in _ROUTED for r in s["roles"].get(role, {}).values())
    lines += ["", f"Routed experts: {'known portion ≥' if not s['wire_exact'] else ''}{exp / 2**30:.1f} GiB.", ""]
    combos: dict[tuple, list[int]] = {}
    for layer, d in s["per_layer"].items():
        combos.setdefault((d.get("gate"), d.get("up"), d.get("down")), []).append(layer)
    lines += ["| Routed gate / up / down | Layers |", "|---|---|"]
    for (g, u, dn), lay in sorted(combos.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {g} / {u} / {dn} | {ranges(lay)} |")
    if not s["wire_exact"]:
        lines += ["", "Some wire formats have unknown extent; byte totals are lower bounds, not capacity claims."]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--hf", nargs=3, metavar=("REPO", "REV", "DIR"))
    ap.add_argument("--name")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.hf:
        if a.paths:
            ap.error("choose either local paths or --hf, not both")
        heads = hf_headers(*a.hf)
        name = a.name or a.hf[2]
    else:
        heads = local_headers(a.paths)
        name = a.name or heads[0].path.parent.name
    s = summarize(heads)
    sys.stdout.write(render(name, s))
    if a.json:
        js = {"roles": {r: {t: {"layers": sorted(v["layers"]), "bytes": v["bytes"], "n": v["n"], "unknown_tensors":v["unknown_tensors"]}
                            for t, v in d.items()} for r, d in s["roles"].items()},
              "per_layer": {str(k): v for k, v in sorted(s["per_layer"].items())},
              "routing_layers":s["routing_layers"],"wire_exact":s["wire_exact"],"model_groups":s["model_groups"],
              "resolved_revision":s["resolved_revision"],"header_transfer_bytes":s["header_transfer_bytes"]}
        out_path = pathlib.Path(a.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp", delete=False) as fh:
                tmp_path = fh.name
                fh.write(json.dumps(js, indent=1))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, out_path)
        except BaseException:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
            raise
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as exc:
        print(f"quant_formats: {exc}",file=sys.stderr)
        raise SystemExit(2) from None
