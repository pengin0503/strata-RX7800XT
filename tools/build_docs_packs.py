#!/usr/bin/env python3
"""Zero-Docker offline technical documentation pack builder for Strata.

Generates read-only / immutable-ready SQLite `.pack.db` files under:
    %LOCALAPPDATA%\\Strata\\packs\\<pack>.pack.db

Supported sources:
    1. DevDocs `db.json` (`{slug: html}`)
    2. NeoForge Markdown documentation directories (`*.md`)
    3. RimWorld XML definition directories (`Defs/**/*.xml`)
    4. ROCm / HIP documentation directories (`*.md`, `*.rst`, `*.txt`)

Uses only the Python 3 standard library.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any, Iterable, Mapping, Sequence
import xml.etree.ElementTree as ET

SCHEMA_VERSION = "1"
BUILDER_NAME = "strata-docs-pack-builder"

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)
_MD_H1_RE = re.compile(r"^\s*#\s+(.+?)\s*#*\s*$", re.MULTILINE)
_RST_ADORNMENT_RE = re.compile(r"^([=\-`:\'\"~^_*+#<>])\1{2,}\s*$")
_RST_DIRECTIVE_RE = re.compile(r"^\.\.\s+[a-zA-Z0-9_:-]+::")
_BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
    "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
    "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
    "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul",
})
_SKIP_TAGS = frozenset({"script", "style", "noscript", "template"})


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0
        self._in_heading: str | None = None
        self._heading_chunks: list[str] = []
        self.first_h1: str | None = None
        self.first_h2: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lower in _BLOCK_TAGS:
            self._chunks.append("\n")
        if lower == "h1" and self.first_h1 is None:
            self._in_heading = "h1"
            self._heading_chunks = []
        elif lower == "h2" and self.first_h2 is None and self._in_heading is None:
            self._in_heading = "h2"
            self._heading_chunks = []

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lower == self._in_heading:
            heading_text = _normalize_inline("".join(self._heading_chunks))
            if heading_text:
                if lower == "h1" and self.first_h1 is None:
                    self.first_h1 = heading_text
                elif lower == "h2" and self.first_h2 is None:
                    self.first_h2 = heading_text
            self._in_heading = None
            self._heading_chunks = []
        if lower in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        self._chunks.append(data)
        if self._in_heading is not None:
            self._heading_chunks.append(data)

    def get_text(self) -> str:
        return _normalize_multiline("".join(self._chunks))


def _normalize_inline(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.replace("\n", " ")).strip()


def _normalize_multiline(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


def strip_html(raw_html: str) -> tuple[str, str | None]:
    parser = _HTMLTextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.get_text(), parser.first_h1 or parser.first_h2


def _slug_to_title(slug: str) -> str:
    cleaned = slug.strip().strip("/")
    if not cleaned:
        return "Untitled"
    parts = [p.replace("_", " ").replace("-", " ").strip() for p in cleaned.split("/") if p.strip()]
    return " / ".join(parts) if parts else cleaned


def _extract_markdown_frontmatter(text: str) -> tuple[dict[str, str], str]:
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        key, value = key.strip().lower(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            meta[key] = value
    return meta, text[match.end():]


def _extract_markdown_title_and_body(raw_text: str, fallback_title: str) -> tuple[str, str]:
    meta, body = _extract_markdown_frontmatter(raw_text)
    title = meta.get("title") or meta.get("sidebar_label")
    if not title:
        h1_match = _MD_H1_RE.search(body)
        if h1_match:
            title = _normalize_inline(h1_match.group(1))
    return title or fallback_title, _normalize_multiline(body)


def _extract_rst_title_and_body(raw_text: str, fallback_title: str) -> tuple[str, str]:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    title: str | None = None
    i, n = 0, len(lines)
    while i < n:
        line = lines[i].strip()
        if not line or _RST_DIRECTIVE_RE.match(line):
            i += 1
            continue
        if _RST_ADORNMENT_RE.match(line) and i + 2 < n and lines[i + 1].strip() and _RST_ADORNMENT_RE.match(lines[i + 2].strip()):
            title = _normalize_inline(lines[i + 1])
            break
        if i + 1 < n and _RST_ADORNMENT_RE.match(lines[i + 1].strip()):
            title = _normalize_inline(line)
            break
        i += 1
    return title or fallback_title, _normalize_multiline(text)


def _extract_txt_title_and_body(raw_text: str, fallback_title: str) -> tuple[str, str]:
    body = _normalize_multiline(raw_text)
    title = next((line.strip()[:120] for line in body.split("\n") if line.strip()), fallback_title)
    return title, body


def _make_unique_doc_id(base_id: str, seen: set[str]) -> str:
    if base_id not in seen:
        seen.add(base_id)
        return base_id
    counter = 2
    while f"{base_id}#{counter}" in seen:
        counter += 1
    unique_id = f"{base_id}#{counter}"
    seen.add(unique_id)
    return unique_id


def parse_devdocs_json(json_path: str | Path, pack_name: str) -> list[dict[str, str]]:
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"DevDocs JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object mapping slug -> html in {path}")
    docs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for slug in sorted(data.keys(), key=str):
        raw_html = data[slug]
        if not isinstance(slug, str) or not isinstance(raw_html, str):
            continue
        body, heading = strip_html(raw_html)
        if not body:
            continue
        docs.append({
            "doc_id": _make_unique_doc_id(f"{pack_name}:{slug}", seen_ids),
            "pack": pack_name,
            "title": heading or _slug_to_title(slug),
            "url": f"https://devdocs.io/{pack_name}/{slug.lstrip('/')}",
            "body": body,
        })
    return docs


def parse_neoforge_markdown_dir(dir_path: str | Path, pack_name: str = "neoforge") -> list[dict[str, str]]:
    root = Path(dir_path)
    if not root.is_dir():
        raise FileNotFoundError(f"NeoForge docs directory not found: {root}")
    docs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    md_files = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".md"), key=lambda p: p.relative_to(root).as_posix())
    for md_file in md_files:
        raw_text = md_file.read_text(encoding="utf-8", errors="replace")
        rel_posix = md_file.relative_to(root).as_posix()
        rel_no_ext = md_file.relative_to(root).with_suffix("").as_posix()
        title, body = _extract_markdown_title_and_body(raw_text, _slug_to_title(md_file.stem))
        if not body:
            continue
        docs.append({"doc_id": _make_unique_doc_id(f"{pack_name}:{rel_no_ext}", seen_ids), "pack": pack_name, "title": title, "url": rel_posix, "body": body})
    return docs


def _strip_xml_namespace(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _summarize_rimworld_element(elem: ET.Element, depth: int = 0, max_depth: int = 2) -> list[str]:
    lines: list[str] = []
    for child in elem:
        tag = _strip_xml_namespace(child.tag)
        if tag in ("defName", "label", "description"):
            continue
        if len(child) == 0:
            val = _normalize_inline(child.text or "")
            if val:
                lines.append(f"{tag}: {val}")
        elif depth < max_depth:
            sub_items: list[str] = []
            for sub in child:
                sub_tag = _strip_xml_namespace(sub.tag)
                if len(sub) == 0:
                    sub_val = _normalize_inline(sub.text or "")
                    if sub_val:
                        sub_items.append(sub_val if sub_tag == "li" else f"{sub_tag}={sub_val}")
                elif sub.attrib.get("Class"):
                    sub_items.append(sub.attrib["Class"])
            if sub_items:
                lines.append(f"{tag}: {', '.join(sub_items)}")
    return lines


def parse_rimworld_defs_dir(dir_path: str | Path, pack_name: str = "rimworld") -> list[dict[str, str]]:
    root_dir = Path(dir_path)
    if not root_dir.is_dir():
        raise FileNotFoundError(f"RimWorld Defs directory not found: {root_dir}")
    docs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    xml_files = sorted((p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".xml"), key=lambda p: p.relative_to(root_dir).as_posix())
    for xml_file in xml_files:
        rel_posix = xml_file.relative_to(root_dir).as_posix()
        try:
            tree = ET.parse(xml_file)
        except (ET.ParseError, OSError) as exc:
            print(f"[warn] Skipping malformed XML {rel_posix}: {exc}", file=sys.stderr)
            continue
        xml_root = tree.getroot()
        if _strip_xml_namespace(xml_root.tag) != "Defs":
            continue
        for def_elem in xml_root:
            def_type = _strip_xml_namespace(def_elem.tag)
            def_name = _normalize_inline(def_elem.findtext("defName") or "")
            attr_name = _normalize_inline(def_elem.attrib.get("Name", ""))
            parent_name = _normalize_inline(def_elem.attrib.get("ParentName", ""))
            is_abstract = _normalize_inline(def_elem.attrib.get("Abstract", ""))
            identifier = def_name or attr_name
            if not identifier:
                continue
            label = _normalize_inline(def_elem.findtext("label") or "")
            description = _normalize_multiline(html.unescape(def_elem.findtext("description") or ""))
            body_parts = [f"DefType: {def_type}"]
            if def_name:
                body_parts.append(f"defName: {def_name}")
            if attr_name:
                body_parts.append(f"Name: {attr_name}")
            if parent_name:
                body_parts.append(f"ParentName: {parent_name}")
            if is_abstract:
                body_parts.append(f"Abstract: {is_abstract}")
            if label:
                body_parts.append(f"label: {label}")
            if description:
                body_parts.append(f"description: {description}")
            body_parts.extend(_summarize_rimworld_element(def_elem))
            docs.append({
                "doc_id": _make_unique_doc_id(f"{pack_name}:{def_type}:{identifier}", seen_ids),
                "pack": pack_name,
                "title": f"{label} ({identifier})" if label else identifier,
                "url": f"{rel_posix}#{identifier}",
                "body": "\n".join(body_parts),
            })
    return docs


def parse_rocm_docs_dir(dir_path: str | Path, pack_name: str = "rocm") -> list[dict[str, str]]:
    root = Path(dir_path)
    if not root.is_dir():
        raise FileNotFoundError(f"ROCm docs directory not found: {root}")
    supported_exts = {".md", ".rst", ".txt"}
    docs: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    doc_files = sorted((p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in supported_exts), key=lambda p: p.relative_to(root).as_posix())
    for doc_file in doc_files:
        raw_text = doc_file.read_text(encoding="utf-8", errors="replace")
        rel_posix = doc_file.relative_to(root).as_posix()
        fallback = _slug_to_title(doc_file.stem)
        ext = doc_file.suffix.lower()
        if ext == ".md":
            title, body = _extract_markdown_title_and_body(raw_text, fallback)
        elif ext == ".rst":
            title, body = _extract_rst_title_and_body(raw_text, fallback)
        else:
            title, body = _extract_txt_title_and_body(raw_text, fallback)
        if not body:
            continue
        docs.append({"doc_id": _make_unique_doc_id(f"{pack_name}:{rel_posix}", seen_ids), "pack": pack_name, "title": title, "url": rel_posix, "body": body})
    return docs


def build_pack_db(docs: Iterable[Mapping[str, Any]], out_db_path: str | Path, *, enable_fts5: bool = True) -> dict[str, Any]:
    out_path = Path(out_db_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    rows = [(str(d["doc_id"]), str(d["pack"]), str(d["title"]), str(d.get("url", "")), str(d["body"])) for d in docs]
    packs = sorted({r[1] for r in rows if r[1]})
    pack_meta = packs[0] if len(packs) == 1 else (",".join(packs) if packs else "")
    tmp_path.unlink(missing_ok=True)
    fts5_enabled = False
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(str(tmp_path))
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        with conn:
            conn.execute("CREATE TABLE docs (doc_id TEXT PRIMARY KEY, pack TEXT, title TEXT, url TEXT, body TEXT)")
            conn.execute("CREATE INDEX idx_docs_pack ON docs(pack)")
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
            conn.executemany("INSERT OR REPLACE INTO docs (doc_id, pack, title, url, body) VALUES (?, ?, ?, ?, ?)", rows)
            if enable_fts5:
                try:
                    conn.execute("CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, title, body, tokenize='unicode61')")
                    conn.execute("INSERT INTO docs_fts (doc_id, title, body) SELECT doc_id, title, body FROM docs")
                    conn.execute("INSERT INTO docs_fts(docs_fts) VALUES('optimize')")
                    fts5_enabled = True
                except sqlite3.OperationalError:
                    fts5_enabled = False
            built_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            conn.executemany(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                [("schema_version", SCHEMA_VERSION), ("builder", BUILDER_NAME), ("pack", pack_meta),
                 ("doc_count", str(len(rows))), ("fts5_enabled", "1" if fts5_enabled else "0"), ("built_at", built_at)],
            )
        conn.isolation_level = None
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("VACUUM;")
        conn.execute("ANALYZE;")
        conn.close()
        conn = None
        os.replace(tmp_path, out_path)
    except BaseException:
        if conn is not None:
            conn.close()
        tmp_path.unlink(missing_ok=True)
        raise
    return {"out_db_path": str(out_path), "pack": pack_meta, "doc_count": len(rows), "fts5_enabled": fts5_enabled}


def default_packs_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "Strata" / "packs"
    return Path.home() / ".local" / "share" / "Strata" / "packs"


def default_pack_db_path(pack_name: str, packs_dir: str | Path | None = None) -> Path:
    base = Path(packs_dir) if packs_dir is not None else default_packs_dir()
    safe_pack = re.sub(r"[^A-Za-z0-9._-]+", "_", pack_name.strip()) or "pack"
    return base / f"{safe_pack}.pack.db"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Zero-Docker offline Strata documentation packs (.pack.db).")
    parser.add_argument("--source", required=True, choices=("devdocs", "neoforge", "rimworld", "rocm"))
    parser.add_argument("--input", required=True)
    parser.add_argument("--pack", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--packs-dir", default=None)
    parser.add_argument("--no-fts5", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    pack_name = args.pack or (
        (input_path.parent.name if input_path.stem == "db" and input_path.parent.name else input_path.stem)
        if args.source == "devdocs" else args.source
    )
    if args.source == "devdocs":
        docs = parse_devdocs_json(input_path, pack_name=pack_name)
    elif args.source == "neoforge":
        docs = parse_neoforge_markdown_dir(input_path, pack_name=pack_name)
    elif args.source == "rimworld":
        docs = parse_rimworld_defs_dir(input_path, pack_name=pack_name)
    else:
        docs = parse_rocm_docs_dir(input_path, pack_name=pack_name)

    out_db_path = Path(args.output) if args.output else default_pack_db_path(pack_name, packs_dir=args.packs_dir)
    summary = build_pack_db(docs, out_db_path, enable_fts5=not args.no_fts5)
    if args.json_output:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(f"Built pack '{summary['pack']}' -> {summary['out_db_path']} (docs={summary['doc_count']}, fts5={summary['fts5_enabled']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
