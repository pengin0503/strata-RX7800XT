# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for OOXML/PDF document ingestion, _pdf_poppler sparse-text pre-check,
and image/document source security policy.
"""
from __future__ import annotations

import base64
import io
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

try:
    from terminal.serve import documents, image_source
except ImportError:
    try:
        from serve import documents, image_source  # type: ignore[no-redef]
    except ImportError:
        import documents  # type: ignore[no-redef]
        import image_source  # type: ignore[no-redef]


def _zip_bytes(entries: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, body in entries.items():
            z.writestr(name, body)
    return buf.getvalue()


class DocumentIngestion(unittest.TestCase):
    def test_ooxml_docx_pptx_xlsx_and_zip_bomb_limits(self):
        docx = _zip_bytes({
            "word/document.xml": (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>Hello Word</w:t></w:r></w:p>'
                '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>A1</w:t></w:r></w:p></w:tc>'
                '<w:tc><w:p><w:r><w:t>B1</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'
            ),
        })
        items = documents.read_file(docx, None, "doc.docx", vision=False)
        self.assertIn("Hello Word", items[0]["text"])
        self.assertIn("A1 | B1", items[0]["text"])

        pptx = _zip_bytes({
            "ppt/presentation.xml": (
                '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<p:sldIdLst><p:sldId r:id="r1"/></p:sldIdLst></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="r1" Target="slides/slide1.xml"/></Relationships>'
            ),
            "ppt/slides/slide1.xml": (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                '<a:p><a:r><a:t>Slide One</a:t></a:r></a:p></p:sld>'
            ),
        })
        items = documents.read_file(pptx, None, "deck.pptx", vision=False)
        self.assertIn("1 slides", items[0]["text"])
        self.assertIn("[slide 1]\nSlide One", items[0]["text"])

        xlsx = _zip_bytes({
            "xl/workbook.xml": (
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Sales" r:id="r1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>'
            ),
            "xl/sharedStrings.xml": (
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<si><t>Widget</t></si></sst>'
            ),
            "xl/worksheets/sheet1.xml": (
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                '<row><c t="s"><v>0</v></c><c><v>42</v></c><c t="b"><v>1</v></c></row>'
                '</sheetData></worksheet>'
            ),
        })
        items = documents.read_file(xlsx, None, "sheet.xlsx", vision=False)
        self.assertIn("1 sheets", items[0]["text"])
        self.assertIn("Widget | 42 | TRUE", items[0]["text"])

        with mock.patch.object(documents, "MAX_OFFICE_ENTRIES", 2):
            with self.assertRaisesRegex(ValueError, "too many entries"):
                documents.read_file(xlsx, None, "bomb.xlsx", vision=False)
        with mock.patch.object(documents, "MAX_PART_BYTES", 32):
            with self.assertRaisesRegex(ValueError, "larger than"):
                documents.read_file(docx, None, "big.docx", vision=False)
        with self.assertRaisesRegex(ValueError, "PDF"):
            documents.read_file(docx, None, "doc.docx", vision=False, pages="1")

    def test_pdf_pages_selection_and_sparse_embedded_image_extraction(self):
        try:
            import pypdf
            from PIL import Image
        except ImportError:
            self.skipTest("pypdf or Pillow not installed")

        img_pdf = io.BytesIO()
        Image.new("RGB", (128, 128), (12, 34, 56)).save(img_pdf, format="PDF")
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.add_blank_page(width=200, height=200)
        writer.add_page(pypdf.PdfReader(io.BytesIO(img_pdf.getvalue())).pages[0])
        buf = io.BytesIO()
        writer.write(buf)
        pdf_bytes = buf.getvalue()

        items = documents.read_file(pdf_bytes, "application/pdf", "scan.pdf", vision=True, pages="1,3")
        self.assertIn("3 pages, read 1,3", items[0]["text"])
        images = [it for it in items if it["type"] == "image"]
        self.assertEqual(len(images), 1)

        with self.assertRaisesRegex(ValueError, "past its end"):
            documents.read_file(pdf_bytes, "application/pdf", "scan.pdf", vision=False, pages="1-4")

    def test_pdf_poppler_aborts_before_pdftoppm_when_sparse_pages_exceed_limit(self):
        calls: list[list[str]] = []

        def fake_run(cmd, capture_output=True, timeout=None):
            calls.append(list(cmd))
            if cmd[0] == "pdftotext":
                # 5 sparse pages (each well below PDF_SPARSE_TEXT=200 chars)
                stdout = b"p1\fp2\fp3\fp4\fp5\f"
                return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr=b"")
            raise AssertionError(f"pdftoppm must not be invoked when sparse pages exceed max_pages: {cmd}")

        with mock.patch.object(documents.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(documents.shutil, "which", return_value="/usr/bin/pdftoppm"):
            with self.assertRaisesRegex(ValueError, r"5 scanned/image pages.*at most 2 pages"):
                documents._pdf_poppler(
                    b"%PDF-1.4\n",
                    "File: huge_scan.pdf",
                    vision=True,
                    max_pages=2,
                )

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "pdftotext")

    def test_pdf_poppler_renders_only_sparse_pages_within_limit(self):
        calls: list[list[str]] = []
        dense_text = ("This is a dense text page with plenty of characters. " * 10).encode("utf-8")

        def fake_run(cmd, capture_output=True, timeout=None):
            calls.append(list(cmd))
            if cmd[0] == "pdftotext":
                stdout = dense_text + b"\fshort\f" + dense_text + b"\f"
                return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr=b"")
            if cmd[0] == "pdftoppm":
                stem = Path(cmd[-1])
                stem.with_name(stem.name + "-2.png").write_bytes(b"\x89PNGFAKE")
                return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
            raise AssertionError(f"unexpected command: {cmd}")

        with mock.patch.object(documents.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(documents.shutil, "which", return_value="/usr/bin/pdftoppm"):
            total, read_range, rows = documents._pdf_poppler(
                b"%PDF-1.4\n",
                "File: mixed.pdf",
                vision=True,
                max_pages=1,
            )

        self.assertEqual(total, 3)
        self.assertIsNone(read_range)
        self.assertEqual([c[0] for c in calls], ["pdftotext", "pdftoppm"])
        self.assertIsNone(rows[0][2])
        self.assertIsNotNone(rows[1][2])
        self.assertTrue(rows[1][2].startswith("data:image/png;base64,"))
        self.assertIsNone(rows[2][2])


class ImageSourcePolicy(unittest.TestCase):
    def test_remote_reason_and_windows_path_and_ip_checks(self):
        self.assertEqual(image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095"}), "")
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "localhost:8095", "Sec-Fetch-Site": "none"}), "",
        )
        self.assertEqual(image_source.remote_reason(("10.0.0.5", 1), {"Host": "127.0.0.1:8095"}), "peer")
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095", "X-Forwarded-For": "1.2.3.4"}),
            "forwarded",
        )
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095", "Origin": "http://127.0.0.1:8095"}),
            "origin",
        )
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095", "Sec-Fetch-Site": "same-origin"}),
            "origin",
        )
        self.assertEqual(image_source.remote_reason(("127.0.0.1", 1), {"Host": "example.com"}), "host")

        for bad_nt in (r"C:\a\CON.png", r"C:\a\COM1", r"C:\a\x.png:ads", r"\\host\share\x.png", r"C:\a\bad."):
            self.assertTrue(image_source.windows_path_refused(bad_nt), bad_nt)
        self.assertFalse(image_source.windows_path_refused(r"C:\a\good.png"))

        self.assertFalse(image_source.is_public_address("127.0.0.1"))
        self.assertFalse(image_source.is_public_address("10.0.0.1"))
        self.assertFalse(image_source.is_public_address("169.254.169.254"))
        self.assertFalse(image_source.is_public_address("::1"))
        self.assertFalse(image_source.is_public_address("::ffff:8.8.8.8"))
        self.assertFalse(image_source.is_public_address("2001:db8::1"))
        self.assertTrue(image_source.is_public_address("8.8.8.8"))
        self.assertTrue(image_source.is_public_address("2606:4700:4700::1111"))

    def test_image_dir_remote_only_and_fifo_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "allowed"
            root.mkdir()
            ok_file = root / "ok.bin"
            ok_file.write_bytes(b"PAYLOAD")
            outside = Path(td) / "secret.bin"
            outside.write_bytes(b"SECRET")
            escape = root / "escape.bin"
            if hasattr(os, "symlink"):
                try:
                    os.symlink(outside, escape)
                except OSError:
                    if os.name != "nt":
                        raise
            fifo = root / "pipe"
            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo)

            base = image_source.image_sources_of(dirs=[str(root)], remote_only=True)
            req = image_source.policy_for_request(base, ("127.0.0.1", 1), {"Host": "127.0.0.1:8095"})
            self.assertFalse(req.local)
            self.assertEqual(image_source.load_image(str(ok_file), req), b"PAYLOAD")

            refused = [str(outside), "http://127.0.0.1:8095/x"]
            if escape.is_symlink():
                refused.append(str(escape))
            if fifo.exists():
                refused.append(str(fifo))
            for src in refused:
                with self.subTest(src=src), self.assertRaises(image_source.ImageRefused):
                    image_source.load_image(src, req)

            if fifo.exists():
                local_req = image_source.policy_for_request(
                    image_source.image_sources_of(), ("127.0.0.1", 1), {"Host": "127.0.0.1:8095"},
                )
                with self.assertRaises(image_source.ImageRefused):
                    image_source.load_image(str(fifo), local_req)

    def test_scheme_validation_data_url_and_ssrf_dns_guard(self):
        # data: URLs always work regardless of remote policy
        payload = b"hello-image"
        data_url = "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
        self.assertEqual(image_source.load_image(data_url), payload)

        with self.assertRaisesRegex(ValueError, "base64"):
            image_source.load_image("data:text/plain,not-base64")
        with self.assertRaisesRegex(ValueError, "must be a data: URL"):
            image_source.load_image("ftp://example.com/a.png")
        with self.assertRaisesRegex(ValueError, "must be a data: URL"):
            image_source.load_image("gopher://127.0.0.1:70/_")

        # Allowed host that resolves to a private/loopback IP must be refused (SSRF / DNS rebinding guard)
        base = image_source.image_sources_of(hosts=["cdn.example.com"], remote_only=True)
        req = image_source.policy_for_request(base, ("127.0.0.1", 1), {"Host": "127.0.0.1:8095"})
        with mock.patch.object(image_source, "_resolve", return_value=["127.0.0.1"]):
            with self.assertRaisesRegex(image_source.ImageRefused, "non-public address"):
                image_source.load_image("https://cdn.example.com/pic.png", req)

        # Unlisted host is refused before DNS resolution
        with mock.patch.object(image_source, "_resolve") as resolve_mock:
            with self.assertRaises(image_source.ImageRefused):
                image_source.load_image("https://evil.example.com/pic.png", req)
            resolve_mock.assert_not_called()

        # Thread-local sources_context
        self.assertIsNone(image_source.current_sources())
        with image_source.sources_context(req):
            self.assertEqual(image_source.current_sources(), req)
        self.assertIsNone(image_source.current_sources())


if __name__ == "__main__":
    unittest.main()
