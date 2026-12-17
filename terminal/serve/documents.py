# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Document extraction helpers for Office Open XML (.docx/.pptx/.xlsx) and PDFs.

Office formats are parsed using only the Python standard library (``zipfile`` and
``xml.etree.ElementTree``) with strict archive entry, XML part, per-part size,
and cumulative unpacked-byte caps to guard against zip bombs and repeated
relationship loops.

PDF helpers support 1-based ``pages`` range selection (e.g. ``"1-5,8"``),
selective embedded-image extraction restricted to textless or sparse-text pages,
and a Poppler fallback (``_pdf_poppler``) that enforces the sparse-text page
limit before invoking ``pdftoppm``.
"""
from __future__ import annotations

import base64
import io
import logging
import posixpath
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

OFFICE_TYPES: dict[str, str] = {
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "Word (.docx)",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "PowerPoint (.pptx)",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "Excel (.xlsx)",
}

MAX_OFFICE_ENTRIES = 10000
MAX_OFFICE_PARTS = 1000
MAX_PART_BYTES = 64 << 20
MAX_OFFICE_BYTES = 64 << 20

PDF_PAGES_MAX = 600
PDF_SPARSE_TEXT = 200
PDF_MIN_SCAN_PIXELS = 64 * 64
PDF_MIN_PICTURE_PIXELS = 512 * 512
# Default PDF page long side (px) for the 1024-token low tier: 32 * floor(sqrt(1024 * sqrt(2))).
PDF_PAGE_SIDE = 1216
PDF_TOOL_S = 120

TEXT_TYPES = (
    "application/json",
    "application/xml",
    "application/x-yaml",
    "application/yaml",
    "application/csv",
    "application/javascript",
    "application/x-sh",
    "application/sql",
    "application/toml",
)
_TEXT_TYPES_SET = frozenset(TEXT_TYPES)
_EMPTY_OR_OCTET = frozenset(("", "application/octet-stream"))
_PIL_DIRECT_MODES = frozenset(("RGB", "L", "RGBA", "LA"))
_OFFICE_MARKERS = (
    ("word/document.xml", "docx"),
    ("ppt/presentation.xml", "pptx"),
    ("xl/workbook.xml", "xlsx"),
)

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_S = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_PR = "{http://schemas.openxmlformats.org/package/2006/relationships}"

_W_BODY, _W_P, _W_TBL, _W_TR, _W_TC = f"{_W}body", f"{_W}p", f"{_W}tbl", f"{_W}tr", f"{_W}tc"
_W_T, _W_TAB, _W_BR_CR = f"{_W}t", f"{_W}tab", frozenset((f"{_W}br", f"{_W}cr"))
_A_P, _A_T = f"{_A}p", f"{_A}t"
_S_ROW, _S_C, _S_V, _S_T, _S_SI = f"{_S}row", f"{_S}c", f"{_S}v", f"{_S}t", f"{_S}si"
_R_ID, _PR_REL = f"{_R}id", f"{_PR}Relationship"

_RE_MULTI_NL = re.compile(r"\n{3,}")
_RE_PAGE_PIECE = re.compile(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?")
_RE_XML_ENTITY = re.compile(rb"<!entity\b", re.IGNORECASE)
_PYPDF_LOG_CONFIGURED = False


def clean_text(text: str) -> str:
    """Normalize line endings, strip NULs, trailing whitespace, and excessive blank lines."""
    if not text:
        return ""
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\0" in text:
        text = text.replace("\0", "")
    text = "\n".join([line.rstrip() for line in text.split("\n")])
    if "\n\n\n" in text:
        text = _RE_MULTI_NL.sub("\n\n", text)
    return text.strip()


# ------------------------------------------------------------------------------------------------ PDF helpers
def _page_spec_usage(label: str, want: Any) -> str:
    return f'{label}: pages must name pages and ranges such as "1-5,8", not {want!r}'


def parse_page_spec(want: Any, total: int, label: str) -> tuple[list[int], str | None]:
    """Parse a 1-based page specification (e.g. ``"1-5,8"`` or ``3``) into sorted 0-based indices."""
    if want is None:
        return list(range(total)), None
    if isinstance(want, int) and not isinstance(want, bool):
        want = str(want)
    if not isinstance(want, str) or not want.strip():
        raise ValueError(_page_spec_usage(label, want))
    chosen: set[int] = set()
    for piece in want.split(","):
        m = _RE_PAGE_PIECE.fullmatch(piece)
        if not m:
            raise ValueError(_page_spec_usage(label, want))
        first = int(m.group(1))
        last = int(m.group(2) or m.group(1))
        if first < 1 or last < first:
            raise ValueError(_page_spec_usage(label, want))
        if last > total:
            raise ValueError(f"{label}: page {last} is past its end ({total} pages)")
        chosen.update(range(first - 1, last))
    pages = sorted(chosen)
    runs: list[str] = []
    it = iter(pages)
    start = prev = next(it)
    for p in it:
        if p != prev + 1:
            runs.append(f"{start + 1}" if start == prev else f"{start + 1}-{prev + 1}")
            start = p
        prev = p
    runs.append(f"{start + 1}" if start == prev else f"{start + 1}-{prev + 1}")
    return pages, ",".join(runs)


def extract_page_image(page: Any, min_pixels: int) -> str | None:
    """Return the largest embedded image on a ``pypdf`` page as a ``data:`` URL, or None if below ``min_pixels``."""
    try:
        images = list(page.images)
    except Exception:  # noqa: BLE001 - image filter pypdf cannot decode
        return None
    best: tuple[Any, Any] | None = None
    best_pixels = 0
    for img in images:
        try:
            pil = img.image
        except Exception:  # noqa: BLE001
            continue
        if pil is None:
            continue
        pixels = int(pil.width) * int(pil.height)
        if pixels > best_pixels:
            best, best_pixels = (img, pil), pixels
    if best is None or best_pixels < min_pixels:
        return None
    img, pil = best
    if (pil.format or "").upper() == "JPEG" and getattr(img, "data", b"")[:2] == b"\xff\xd8":
        return f"data:image/jpeg;base64,{base64.b64encode(img.data).decode('ascii')}"
    with io.BytesIO() as out:
        if pil.mode not in _PIL_DIRECT_MODES:
            pil = pil.convert("RGB")
        pil.save(out, format="PNG")
        return f"data:image/png;base64,{base64.b64encode(out.getbuffer()).decode('ascii')}"


def read_pdf_embedded(
    data: bytes,
    label: str,
    vision: bool,
    *,
    pages: Any = None,
    max_pages: int = PDF_PAGES_MAX,
    max_images: int | None = None,
) -> tuple[int, str | None, list[tuple[int, str, str | None]]]:
    """Read a PDF with ``pypdf``: text layer plus embedded images only on textless or sparse-text pages."""
    global _PYPDF_LOG_CONFIGURED
    import pypdf

    if not _PYPDF_LOG_CONFIGURED:
        logging.getLogger("pypdf").setLevel(logging.ERROR)
        _PYPDF_LOG_CONFIGURED = True
    try:
        reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError(f"{label}: the PDF is encrypted")
        total = len(reader.pages)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{label}: the PDF could not be read ({type(e).__name__}: {e})") from None

    chosen, read_range = parse_page_spec(pages, total, label)
    if len(chosen) > max_pages:
        raise ValueError(
            f"{label}: {len(chosen)} pages; at most {max_pages} are read per document "
            '(name the ones to read with "pages")'
        )

    rows: list[tuple[int, str, str | None]] = []
    image_count = 0
    for k in chosen:
        try:
            page = reader.pages[k]
            body = clean_text(page.extract_text() or "")
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"{label}: page {k + 1} could not be read ({type(e).__name__}: {e})") from None
        image: str | None = None
        if vision and len(body) < PDF_SPARSE_TEXT:
            min_px = PDF_MIN_PICTURE_PIXELS if body else PDF_MIN_SCAN_PIXELS
            image = extract_page_image(page, min_px)
            if image is not None:
                image_count += 1
                if max_images is not None and image_count > max_images:
                    raise ValueError(
                        f"{label}: the PDF has more than {max_images} scanned/image pages; "
                        'at this image detail setting lower image detail or select a subset with "pages"'
                    )
        rows.append((k + 1, body, image))
    return total, read_range, rows


def _pdf_poppler(
    data: bytes,
    label: str,
    vision: bool,
    page_side: int | None = None,
    max_pages: int | None = None,
    pages: Any = None,
) -> tuple[int, str | None, list[tuple[int, str, str | None]]]:
    """Fallback PDF reader using poppler's ``pdftotext``/``pdftoppm``.

    Extracts text for selected pages and renders only textless or sparse-text
    pages to PNG. Enforces the sparse-text page cap *before* invoking
    ``pdftoppm`` to prevent runaway rasterization.
    """
    side = page_side if page_side is not None else PDF_PAGE_SIDE
    if isinstance(side, bool) or not isinstance(side, int) or side < 1:
        raise ValueError(f"{label}: page_side must be a positive integer, not {side!r}")
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "in.pdf"
        src.write_bytes(data)
        r = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", str(src), "-"],
            capture_output=True,
            timeout=PDF_TOOL_S,
        )
        if r.returncode != 0:
            why = r.stderr.decode(errors="replace").strip().splitlines()
            raise ValueError(f"{label}: the PDF could not be read ({why[-1] if why else 'pdftotext failed'})")
        all_pages = r.stdout.decode("utf-8", errors="replace").split("\f")[:-1]
        total = len(all_pages)
        chosen, read_range = parse_page_spec(pages, total, label)
        if len(chosen) > PDF_PAGES_MAX:
            raise ValueError(
                f"{label}: {len(chosen)} pages; at most {PDF_PAGES_MAX} are read per document "
                '(name the ones to read with "pages")'
            )
        cleaned = [(k, clean_text(all_pages[k])) for k in chosen]
        sparse_count = sum(1 for _, body in cleaned if len(body) < PDF_SPARSE_TEXT) if vision else 0
        if vision and max_pages is not None and sparse_count > max_pages:
            raise ValueError(
                f"{label}: the PDF has {sparse_count} scanned/image pages; at this image detail setting at most "
                f'{max_pages} pages fit in one request (lower image detail or select a subset with "pages")'
            )
        has_ppm = vision and sparse_count > 0 and shutil.which("pdftoppm") is not None
        rows: list[tuple[int, str, str | None]] = []
        for k, body in cleaned:
            picture: str | None = None
            if has_ppm and len(body) < PDF_SPARSE_TEXT:
                pno = k + 1
                stem = Path(d) / f"p_{pno}"
                rr = subprocess.run(
                    [
                        "pdftoppm",
                        "-png",
                        "-scale-to",
                        str(side),
                        "-f",
                        str(pno),
                        "-l",
                        str(pno),
                        str(src),
                        str(stem),
                    ],
                    capture_output=True,
                    timeout=PDF_TOOL_S,
                )
                drawn = sorted(Path(d).glob(f"p_{pno}-*.png"))
                if rr.returncode == 0 and drawn:
                    picture = "data:image/png;base64," + base64.b64encode(drawn[0].read_bytes()).decode("ascii")
                for p_png in drawn:
                    p_png.unlink(missing_ok=True)
            rows.append((k + 1, body, picture))
    return total, read_range, rows


# ------------------------------------------------------------------------------------------------ Office (OOXML)
def _detect_office_kind_zip(z: zipfile.ZipFile) -> str | None:
    name_map = z.NameToInfo
    for part, kind in _OFFICE_MARKERS:
        if part in name_map:
            return kind
    return None


def office_kind(data: bytes) -> str | None:
    """Sniff a ZIP payload for ``docx``, ``pptx``, or ``xlsx``; raises ``ValueError`` on entry-count bomb."""
    if not data.startswith(b"PK\x03\x04"):
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if len(z.infolist()) > MAX_OFFICE_ENTRIES:
                raise ValueError(f"an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})")
            return _detect_office_kind_zip(z)
    except zipfile.BadZipFile:
        return None
    except ValueError as e:
        if "too many entries" in str(e):
            raise
        return None


def _xml(z: zipfile.ZipFile, path: str, state: list[int]) -> ElementTree.Element:
    state[1] += 1
    if state[1] > MAX_OFFICE_PARTS:
        raise ValueError(f"an Office file has more than {MAX_OFFICE_PARTS} XML parts")
    info = z.getinfo(path)
    if info.file_size > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    remaining = MAX_OFFICE_BYTES - state[0]
    if info.file_size > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    cap = min(MAX_PART_BYTES, remaining)
    with z.open(info) as f:
        raw = f.read(cap + 1)
    if len(raw) > MAX_PART_BYTES:
        raise ValueError(f"an Office part is larger than {MAX_PART_BYTES >> 20} MiB unpacked")
    if len(raw) > remaining:
        raise ValueError(f"an Office file is larger than {MAX_OFFICE_BYTES >> 20} MiB unpacked")
    state[0] += len(raw)
    if b"<!" in raw and _RE_XML_ENTITY.search(raw):
        raise ValueError("an Office XML part contains forbidden DTD entity declarations")
    return ElementTree.fromstring(raw)


def _resolve_ooxml_target(base: str, target: str) -> str:
    """Resolve an OOXML relationship target against ``base`` safely within the archive."""
    if "\0" in target:
        return ""
    if "\\" in target:
        target = target.replace("\\", "/")
    raw = target.lstrip("/") if target.startswith("/") else base + target
    norm = posixpath.normpath(raw).lstrip("/")
    if norm in ("", ".", "..") or norm.startswith("../"):
        return ""
    return norm


def _targets(
    z: zipfile.ZipFile, state: list[int], main: str, rels: str, base: str, rel_tag: str, list_tag: str,
) -> list[tuple[str, str]]:
    links = {
        r.get("Id"): r.get("Target", "")
        for r in _xml(z, rels, state).iter(rel_tag)
        if (r.get("TargetMode") or "").lower() != "external"
    }
    suffix = "}" + list_tag
    container = next(
        (n for n in _xml(z, main, state).iter() if n.tag.endswith(suffix)),
        ElementTree.Element("x"),
    )
    out: list[tuple[str, str]] = []
    for node in container:
        target = links.get(node.get(_R_ID), "")
        if target:
            resolved = _resolve_ooxml_target(base, target)
            if resolved:
                out.append((node.get("name") or "", resolved))
    return out


def _text_of_node(node: ElementTree.Element, tag: str) -> str:
    return "".join([t.text for t in node.iter(tag) if t.text])


def _paragraphs(root: ElementTree.Element, p_tag: str, t_tag: str) -> str:
    return "\n".join([line for p in root.iter(p_tag) if (line := _text_of_node(p, t_tag)).strip()])


def _docx_para(p: ElementTree.Element) -> str:
    out: list[str] = []
    w_t = _W_T
    w_tab = _W_TAB
    w_br_cr = _W_BR_CR
    for node in p.iter():
        tag = node.tag
        if tag == w_t:
            if node.text:
                out.append(node.text)
        elif tag == w_tab:
            out.append("\t")
        elif tag in w_br_cr:
            out.append("\n")
    return "".join(out)


def _docx(root: ElementTree.Element) -> str:
    body = root.find(_W_BODY)
    if body is None:
        return ""
    lines: list[str] = []
    append = lines.append
    w_p = _W_P
    w_tbl = _W_TBL
    w_tr = _W_TR
    w_tc = _W_TC
    for block in body:
        tag = block.tag
        if tag == w_p:
            append(_docx_para(block))
        elif tag == w_tbl:
            for row in block.iter(w_tr):
                append(" | ".join([
                    " ".join([_docx_para(p) for p in cell.iter(w_p)]).strip()
                    for cell in row.iter(w_tc)
                ]))
    return clean_text("\n".join(lines))


def _sheet(root: ElementTree.Element, shared: list[str]) -> str:
    n_shared = len(shared)
    rows: list[str] = []
    s_c = _S_C
    s_v = _S_V
    s_t = _S_T
    for row in root.iter(_S_ROW):
        cells: list[str] = []
        has_nonempty = False
        for c in row.iter(s_c):
            kind = c.get("t")
            if kind == "inlineStr":
                val = _text_of_node(c, s_t)
            else:
                v = c.find(s_v)
                v_text = (v.text or "") if v is not None else ""
                if kind == "s" and v_text.isascii() and v_text.isdigit():
                    idx = int(v_text)
                    val = shared[idx] if idx < n_shared else v_text
                elif kind == "b" and v is not None:
                    val = "TRUE" if v_text == "1" else "FALSE"
                else:
                    val = v_text
            if val:
                has_nonempty = True
            cells.append(val)
        if has_nonempty:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _read_office_zip(z: zipfile.ZipFile, label: str, kind: str) -> tuple[str, str]:
    try:
        name_map = z.NameToInfo
        state = [0, 0]  # [cumulative unpacked bytes, XML parts read]
        if kind == "docx":
            return _docx(_xml(z, "word/document.xml", state)), ""
        if kind == "pptx":
            slides = _targets(
                z, state, "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels",
                "ppt/", _PR_REL, "sldIdLst",
            )
            body = "\n\n".join([
                f"[slide {k}]\n" + _paragraphs(_xml(z, path, state), _A_P, _A_T)
                for k, (_, path) in enumerate(slides, 1)
            ])
            return body, f"{len(slides)} slides"
        sheets = _targets(
            z, state, "xl/workbook.xml", "xl/_rels/workbook.xml.rels",
            "xl/", _PR_REL, "sheets",
        )
        shared = (
            [_text_of_node(si, _S_T) for si in _xml(z, "xl/sharedStrings.xml", state).iter(_S_SI)]
            if "xl/sharedStrings.xml" in name_map else []
        )
        body = "\n\n".join([
            f"[sheet {title}]\n" + _sheet(_xml(z, path, state), shared)
            for title, path in sheets
        ])
        return body, f"{len(sheets)} sheets"
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - damaged archive or XML part
        raise ValueError(f"{label}: could not be read as a {kind} file ({e})") from None


def read_office(data: bytes, label: str, kind: str) -> tuple[str, str]:
    """Extract text and count summary from a ``docx``, ``pptx``, or ``xlsx`` archive."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if len(z.infolist()) > MAX_OFFICE_ENTRIES:
                raise ValueError(f"{label}: too many entries in the {kind} archive (limit {MAX_OFFICE_ENTRIES})")
            return _read_office_zip(z, label, kind)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - damaged archive or XML part
        raise ValueError(f"{label}: could not be read as a {kind} file ({e})") from None


# ------------------------------------------------------------------------------------------------ High-level file reader
def read_file(
    data: bytes,
    mime: str | None,
    name: str,
    vision: bool,
    *,
    page_side: int | None = None,
    max_pages: int | None = None,
    pages: Any = None,
) -> list[dict[str, Any]]:
    """Convert raw document bytes into structured content items (text and optional page images).

    Supports PDFs (text layer + sparse-text embedded images or Poppler fallback),
    Office Open XML (.docx, .pptx, .xlsx) under zip-bomb caps, and UTF-8 text.
    """
    label = f"File: {name}" if name else "File"
    clean_mime = (mime or "").partition(";")[0].strip().lower()
    is_pdf = data[:1024].lstrip().startswith(b"%PDF-")
    if clean_mime == "application/pdf" or (is_pdf and clean_mime in _EMPTY_OR_OCTET):
        if not is_pdf:
            raise ValueError(f"{label}: the file is not a PDF (it does not start with %PDF-)")
        try:
            try:
                total, read_range, rows = read_pdf_embedded(
                    data, label, vision, pages=pages, max_pages=PDF_PAGES_MAX, max_images=max_pages,
                )
            except ImportError:
                if shutil.which("pdftotext") is None:
                    raise ValueError(
                        "reading a PDF needs the Python package pypdf or poppler's pdftotext (Linux: poppler-utils)"
                    ) from None
                total, read_range, rows = _pdf_poppler(
                    data, label, vision, page_side=page_side, max_pages=max_pages, pages=pages,
                )
        except subprocess.TimeoutExpired:
            raise ValueError(f"{label}: reading the PDF took more than {PDF_TOOL_S} s") from None
        head = f"{label} ({total} pages" + (f", read {read_range}" if read_range else "") + ")\n"
        items: list[dict[str, Any]] = [{"type": "text", "text": head}]
        for pno, body, picture in rows:
            if picture is not None:
                tag = f"[page {pno}, with its image]\n{body}\n" if body else f"[page {pno}: scanned, as an image]\n"
                items.append({"type": "text", "text": f"\n{tag}"})
                items.append({"type": "image", "source": picture})
            else:
                tag = f"[page {pno}]\n{body}\n" if body else f"[page {pno}: no text]\n"
                items.append({"type": "text", "text": f"\n{tag}"})
        return items
    if pages is not None:
        raise ValueError(f"{label}: pages are supported for PDF documents only")
    if (clean_mime in OFFICE_TYPES or clean_mime in _EMPTY_OR_OCTET) and data.startswith(b"PK\x03\x04"):
        office: str | None = None
        office_result: tuple[str, str] | None = None
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                if len(z.infolist()) > MAX_OFFICE_ENTRIES:
                    raise ValueError(f"an Office archive has too many entries (more than {MAX_OFFICE_ENTRIES})")
                office = _detect_office_kind_zip(z)
                if office:
                    office_result = _read_office_zip(z, label, office)
        except zipfile.BadZipFile:
            office = None
        except ValueError as e:
            if office is not None or "too many entries" in str(e):
                raise
            office = None
        if office_result is not None:
            body, meta = office_result
            head = f"{label} ({meta})" if meta else label
            return [{"type": "text", "text": f"{head}\n\n{body}\n"}]
    if clean_mime in OFFICE_TYPES:
        raise ValueError(f"{label}: the file is not a valid {OFFICE_TYPES[clean_mime]} archive")
    if clean_mime and not (
        clean_mime.startswith("text/") or clean_mime in _TEXT_TYPES_SET or clean_mime == "application/octet-stream"
    ):
        raise ValueError(
            f"{label}: files of type {clean_mime} are not read (PDF, Word, PowerPoint, Excel and text files are)"
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(
            f"{label}: the file is not UTF-8 text (PDF, Word, PowerPoint, Excel and text files are read)"
        ) from None
    return [{"type": "text", "text": f"{label}\n\n{text}\n"}]
