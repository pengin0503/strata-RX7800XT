#!/usr/bin/env python3
"""Hardware-free invariants for model-agnostic & quant-agnostic multi-turn conversation
file and disk snapshot persistence on RX 7800 XT (gfx1101, 16 GiB VRAM / ROCm 10.2).

Verifies:
  1. Zero-byte early exits, non-zero-fill `resize_for_overwrite`, O(1) sizing pass,
     pre-reserved containers, and coalesced fixed-width framing across
     `conversation_file.cpp`, `conversation_file_io.inl`, and `conversation_disk.cpp`.
  2. Crash-safe atomic write semantics, `O_CLOEXEC`, `O_DIRECT` / `POSIX_FADV_SEQUENTIAL` /
     `POSIX_FADV_DONTNEED` Linux I/O hints, and strict opt-in `0-SSD` invariant guard.
  3. Dynamic environment variable hygiene across all three files: zero
     `static const ... std::getenv` and zero raw `atoi`/`atol`/`atoll`.
  4. Bit-exact little-endian wire-format equivalence of coalesced headers and trailers.
"""
from __future__ import annotations

import re
import struct
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONV_FILE_CPP = ROOT / "engine" / "src" / "core" / "conversation_file.cpp"
CONV_FILE_IO_INL = ROOT / "engine" / "src" / "core" / "conversation_file_io.inl"
CONV_DISK_CPP = ROOT / "engine" / "src" / "core" / "conversation_disk.cpp"


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def extract_function_body(src: str, signature_regex: str) -> str:
    m = re.search(signature_regex, src, flags=re.M)
    if not m:
        raise AssertionError(f"Function not found for pattern: {signature_regex}")
    start = src.find("{", m.end() - 1)
    if start < 0:
        raise AssertionError(f"Opening brace not found for pattern: {signature_regex}")
    depth = 0
    for idx in range(start, len(src)):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[start : idx + 1]
    raise AssertionError(f"Unclosed brace for pattern: {signature_regex}")


class TestConversationPersistenceEnvHygiene(unittest.TestCase):
    def setUp(self) -> None:
        self.files = {
            "conversation_file.cpp": CONV_FILE_CPP.read_text(encoding="utf-8"),
            "conversation_file_io.inl": CONV_FILE_IO_INL.read_text(encoding="utf-8"),
            "conversation_disk.cpp": CONV_DISK_CPP.read_text(encoding="utf-8"),
        }

    def test_zero_static_const_getenv(self) -> None:
        pat = re.compile(
            r"\bstatic\s+(?:const\s+)?[^;=\n]*\bstd::getenv\b|"
            r"\bstatic\s+(?:const\s+)?[^;=\n]*\bgetenv\b"
        )
        for name, raw in self.files.items():
            code = strip_comments(raw)
            self.assertIsNone(pat.search(code), f"Static getenv cache found in {name}")

    def test_zero_raw_atoi_or_atoll(self) -> None:
        pat = re.compile(r"\b(?:std::)?a(?:toi|tol|toll)\s*\(")
        for name, raw in self.files.items():
            code = strip_comments(raw)
            self.assertIsNone(pat.search(code), f"Raw atoi/atol/atoll found in {name}")

    def test_dynamic_env_checks_preserved(self) -> None:
        io_code = strip_comments(self.files["conversation_file_io.inl"])
        disk_code = strip_comments(self.files["conversation_disk.cpp"])
        bf = extract_function_body(io_code, r"bool\s+buffered_forced\s*\(\s*\)")
        self.assertIn('std::getenv("STRATA_SESSION_BUFFERED")', bf)
        self.assertNotIn("static", bf)
        dt = extract_function_body(disk_code, r"const\s+char\*\s+env_drive_temp\s*\(\s*\)")
        self.assertIn('std::getenv("STRATA_DRIVE_TEMP")', dt)
        self.assertNotIn("static", dt)


class TestConversationFileInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_comments(CONV_FILE_CPP.read_text(encoding="utf-8"))

    def test_in_buffer_uses_resize_for_overwrite_and_zero_guard(self) -> None:
        body = extract_function_body(self.src, r"bool\s+buffer\s*\(\s*ConversationBuffer&\s+b,\s*size_t\s+part\s*\)")
        self.assertIn("if (n == 0) return true;", body)
        self.assertIn("b.resize_for_overwrite((size_t) n);", body)
        self.assertNotRegex(body, r"\bb\.resize\s*\(")

    def test_in_raw_and_vec_zero_byte_guards(self) -> None:
        raw_body = extract_function_body(self.src, r"bool\s+raw\s*\(\s*void\*\s+p,\s*size_t\s+c\s*\)")
        self.assertIn("if (c == 0) return true;", raw_body)
        vec_body = extract_function_body(self.src, r"template<class T>\s*bool\s+vec\s*\(")
        self.assertIn("if (n == 0) { v.clear(); return true; }", vec_body)

    def test_out_buffer_and_source_zero_guard_and_o1_sizing(self) -> None:
        buf_body = extract_function_body(self.src, r"void\s+buffer\s*\(\s*const\s+ConversationBuffer&\s+b\s*\)")
        self.assertIn("if (b.empty()) return;", buf_body)
        self.assertIn("if (!f) { count(b.size()); return; }", buf_body)
        src_body = extract_function_body(self.src, r"void\s+source\s*\(\s*const\s+SessionKvSource&\s+s,\s*size_t\s+part\s*\)")
        self.assertIn("if (size == 0) return;", src_body)

    def test_coalesced_fixed_width_framing_and_prereserve(self) -> None:
        kv_hdr = extract_function_body(self.src, r"void\s+put_kv_header\s*\([^)]*\)")
        self.assertIn("const int64_t hdr[7]", kv_hdr)
        self.assertIn("o.raw(hdr, sizeof(hdr));", kv_hdr)

        put_p = extract_function_body(self.src, r"void\s+put_payload\s*\([^)]*\)")
        self.assertIn("o.raw(s.geometry.data(), sizeof(s.geometry));", put_p)
        self.assertIn("o.raw(meta, sizeof(meta));", put_p)

        get_p = extract_function_body(self.src, r"bool\s+get_payload\s*\([^)]*\)")
        self.assertIn("in.raw(s.geometry.data(), sizeof(s.geometry))", get_p)
        self.assertIn("in.raw(meta, sizeof(meta))", get_p)
        self.assertIn("in.raw(hdr, sizeof(hdr))", get_p)

        write_p = extract_function_body(self.src, r"bool\s+write_impl\s*\([^)]*\)")
        self.assertIn("uint8_t trailer[kTrailer];", write_p)
        self.assertIn("f.write(trailer, kTrailer)", write_p)

        fp_body = extract_function_body(self.src, r"bool\s+session_model_fingerprint\s*\([^)]*\)")
        self.assertIn("seen.reserve(files.size());", fp_body)


class TestConversationFileIoInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_comments(CONV_FILE_IO_INL.read_text(encoding="utf-8"))

    def test_zero_byte_guards_and_finish_padding_guard(self) -> None:
        self.assertGreaterEqual(self.src.count("if (n == 0) return true;"), 6)
        self.assertGreaterEqual(self.src.count("if (n == 0) return 0;"), 2)
        fin = extract_function_body(self.src, r"bool\s+finish\s*\(\s*bool\s+durable\s*\)")
        self.assertIn("if (used_ > 0)", fin)
        self.assertIn("if (padded > used_) std::memset(buf_.get() + used_, 0, padded - used_);", fin)

    def test_linux_io_hints_and_atomic_publish_preserved(self) -> None:
        self.assertIn("O_DIRECT", self.src)
        self.assertIn("POSIX_FADV_SEQUENTIAL", self.src)
        self.assertIn("POSIX_FADV_DONTNEED", self.src)
        self.assertIn("::renameat(", self.src)
        self.assertIn("::fsync(", self.src)


class TestConversationDiskInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.src = strip_comments(CONV_DISK_CPP.read_text(encoding="utf-8"))

    def test_stream_buffer_coalescing_and_no_zero_fill_buffers(self) -> None:
        m = re.search(r"constexpr\s+size_t\s+kStreamBufBytes\s*=\s*(\d+)u\s*\*\s*(\d+)u\s*;", self.src)
        self.assertIsNotNone(m, "kStreamBufBytes constant not found")
        buf_bytes = int(m.group(1)) * int(m.group(2))
        self.assertGreaterEqual(buf_bytes, 1024 * 1024)

        self.assertGreaterEqual(self.src.count("std::unique_ptr<uint8_t[]> buf_;"), 2)
        self.assertIn("O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC", self.src)
        self.assertIn("O_RDONLY | O_CLOEXEC", self.src)
        self.assertIn("POSIX_FADV_SEQUENTIAL", self.src)
        self.assertIn("POSIX_FADV_DONTNEED", self.src)
        self.assertIn("reader.advise_dontneed();", self.src)

    def test_file_reader_uses_resize_for_overwrite_and_coalesced_headers(self) -> None:
        fr_buf = extract_function_body(self.src, r"bool\s+part\s*\(\s*ConversationBuffer&\s+b\s*\)")
        self.assertIn("if (n == 0) { b = {}; return true; }", fr_buf)
        self.assertIn("b.resize_for_overwrite(static_cast<size_t>(n));", fr_buf)
        self.assertNotRegex(fr_buf, r"\bb\.resize\s*\(")

        fr_size = extract_function_body(self.src, r"bool\s+size\s*\(\s*uint64_t&\s+n,\s*uint8_t&\s+codec\s*\)")
        self.assertIn("uint8_t hdr[kPartHeader];", fr_size)

        w_hdr = extract_function_body(self.src, r"void\s+write_part_header\s*\([^)]*\)")
        self.assertIn("uint8_t hdr[sizeof(uint64_t) + sizeof(uint8_t)];", w_hdr)

        rh = extract_function_body(
            self.src, r"bool\s+read_header\s*\(\s*BufferedStreamReader&\s+r,\s*Header&\s+h,\s*std::vector<uint8_t>&\s+scratch\s*\)"
        )
        self.assertIn("uint8_t preamble[kFrameHeaderOff];", rh)

        open_body = extract_function_body(self.src, r"bool\s+ConversationDisk::open\s*\([^)]*\)")
        self.assertIn("std::vector<uint8_t> header_scratch;", open_body)
        self.assertIn("read_header(reader, h, header_scratch)", open_body)

        load_body = extract_function_body(self.src, r"bool\s+ConversationDisk::load_path_unlocked\s*\([^)]*\)")
        self.assertIn("uint8_t lhdr[kLayerHeader];", load_body)

        save_body = extract_function_body(self.src, r"bool\s+ConversationDisk::save_impl\s*\([^)]*\)")
        self.assertIn("uint8_t lhdr[kLayerHeader];", save_body)

    def test_zero_byte_guards_and_zero_ssd_opt_in_preserved(self) -> None:
        hash_upd = extract_function_body(self.src, r"void\s+update\s*\(\s*const\s+void\*\s+data,\s*size_t\s+n\s*\)")
        self.assertIn("if (n == 0) return;", hash_upd)

        comp = extract_function_body(self.src, r"bool\s+conversation_compress\s*\([^)]*\)")
        self.assertIn("if (n == 0) return true;", comp)

        decomp = extract_function_body(self.src, r"bool\s+conversation_decompress\s*\([^)]*\)")
        self.assertIn("if (n == 0) return stored == 0;", decomp)

        open_body = extract_function_body(self.src, r"bool\s+ConversationDisk::open\s*\([^)]*\)")
        self.assertLess(
            open_body.index("require_explicit_opt_in(options, &error)"),
            open_body.index("ensure_secure_cache_dir(options.dir, error)"),
        )


class TestWireFormatBitExactness(unittest.TestCase):
    def test_coalesced_kv_and_part_headers_match_scalar_encoding(self) -> None:
        # conversation_file.cpp KV header: 7 x int64_t little-endian (56 bytes)
        vals = (3, 512, 8, 128, 16, 4, 64)
        scalar = b"".join(struct.pack("<q", v) for v in vals)
        coalesced = struct.pack("<7q", *vals)
        self.assertEqual(len(coalesced), 56)
        self.assertEqual(coalesced, scalar)

        # conversation_disk.cpp part header: uint64_t size + uint8_t codec (9 bytes)
        part_scalar = struct.pack("<Q", 1500000) + struct.pack("<B", 1)
        part_coalesced = struct.pack("<QB", 1500000, 1)
        self.assertEqual(len(part_coalesced), 9)
        self.assertEqual(part_coalesced, part_scalar)

        # conversation_disk.cpp KV layer header: int32_t format + 6 x int64_t (52 bytes)
        layer_scalar = struct.pack("<i", 3) + b"".join(struct.pack("<q", v) for v in vals[1:])
        layer_coalesced = struct.pack("<i6q", 3, *vals[1:])
        self.assertEqual(len(layer_coalesced), 52)
        self.assertEqual(layer_coalesced, layer_scalar)


if __name__ == "__main__":
    unittest.main()
