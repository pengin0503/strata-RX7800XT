"""Scoped fast paths compare against the existing tokenizer, not a new oracle."""
import random
import struct
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import strata_tokenizer as ST


def model(*, pre="qwen4", name="Swift", architecture="qwen4exp", blocks=41, digit_special=False, leading=0):
    tokens = [f"unused{i}@" for i in range(leading)] + list(ST.BYTE_TO_UNICODE.values()) + ["<|im_end|>", "123"]
    types = [1] * len(tokens)
    types[leading + 256] = 3
    if digit_special:
        types[leading + 257] = 4
    md = {"general.name": name, "general.architecture": architecture,
          "qwen4exp.block_count": blocks, "qwen4exp.nextn_predict_layers": 1,
          "tokenizer.ggml.pre": pre, "tokenizer.ggml.model": "gpt2",
          "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.merges": [],
          "tokenizer.ggml.token_type": types}
    with mock.patch.object(ST, "_SWIFT_QWEN4_VOCAB", len(tokens), create=True):
        return ST.Tokenizer._from_gguf_metadata(md)


class SwiftDecimal(unittest.TestCase):
    def test_decimal_paths_skip_regex_and_do_not_warm_piece_cache(self):
        tok = model()
        ref = model(name="other")
        text = "9876543210" * 12000
        want = ref.encode(text, True)
        with mock.patch.object(tok, "_split", side_effect=AssertionError("regex used on ASCII decimal run")):
            self.assertEqual(tok.encode(text, True), want)
            self.assertEqual(tok.encode_marked(text, False), (want, []))
            self.assertEqual(tok.encode_count(text, True), len(want))
        self.assertEqual(tok._piece_ids, {})

    def test_mixed_runs_and_quoted_markers_keep_exact_ids_and_resume_marks(self):
        for pre in ("qwen4", "qwen35"):
            tok, ref = model(pre=pre), model(pre=pre, name="other")
            digits = "12345" * 20
            text = "東京<|im_end|>" + digits + "<|im_end|>٣１２\n\u0301" + digits
            plain = [(2, 5)]
            for quoted in ((), plain):
                self.assertEqual(tok.encode_marked(text, True, quoted), ref.encode_marked(text, True, quoted))
                self.assertEqual(tok.encode_count(text, True, quoted), len(ref.encode(text, True, quoted)))

    def test_long_ascii_number_payloads_keep_exact_punctuation_and_ids(self):
        tok, ref = model(), model(name="other")
        rng = random.Random(401)
        chunks = ("0123456789", '"', "'", "  ", "[]", ":", ",", "abc", "\r", "\n", "_", "+", "\x00")
        for _ in range(120):
            text = "0123456789".join("".join(rng.choice(chunks) for _ in range(70)) for _ in range(9))
            want = ref.encode(text)
            with mock.patch.object(tok, "_split", side_effect=AssertionError("single-digit regex used")):
                self.assertEqual(tok.encode(text), want)
                self.assertEqual(tok.encode_count(text), len(want))

    def test_new_vocab_decimal_capability_without_model_identity(self):
        tok=model(name="not-swift",architecture="other",leading=300)
        self.assertIsNone(tok._swift_digits)
        ref=model(name="not-swift",architecture="other",leading=300)
        self.assertTrue(tok.enable_decimal_fast())
        self.assertIsNone(tok._swift_digit_table)
        text=("hello 1234567 / 東京 ٣１２ <|im_end|>\n"*10000)
        self.assertGreater(len(text),262144)
        self.assertEqual(tok.encode(text,True),ref.encode(text,True))
        self.assertEqual(tok.encode_count(text,True),len(ref.encode(text,True)))
        self.assertFalse(model(name="other",architecture="other",digit_special=True).enable_decimal_fast())
        self.assertFalse(model(pre="qwen2",name="other").enable_decimal_fast())

    def test_current_swift_decimal_ids_use_byte_translation(self):
        tok, ref = model(), model(name="other")
        text = "9075" * 512
        want = ref.encode(text, True)
        self.assertLessEqual(max(want), 255)
        with mock.patch.object(ST, "map", side_effect=AssertionError("per-digit map used"), create=True):
            self.assertEqual(tok.encode(text, True), want)
            self.assertEqual(tok._encode_plain(text), want)
        wide, wide_ref = model(leading=256), model(leading=256, name="other")
        wide_ids = wide_ref.encode(text, True)
        self.assertGreater(min(wide_ids), 255)
        self.assertEqual(wide.encode(text, True), wide_ids)

    def test_japanese_numeric_payload_uses_grouped_split_without_rewriting_unicode_numbers(self):
        tok, ref = model(), model(name="other")
        bits = ("あ", "é", "１２３４５６７８", "٣٤٥٦٧٨٩٠", "Ⅶ", "²", "\u0301", "✨", " ")
        rng = random.Random(7800)
        for _ in range(32):
            text = "1234567890".join("".join(rng.choice(bits) for _ in range(80)) for _ in range(9))
            want = ref.encode_marked(text, True)
            with mock.patch.object(tok, "_split", side_effect=AssertionError("single-digit regex used")):
                self.assertEqual(tok.encode_marked(text, True), want)
                self.assertEqual(tok.encode_count(text, True), len(want[0]))

    def test_swift_marker_round_trips_through_tokenizer_pack_only(self):
        tok = model()
        # An empty merges.txt is not a pack format. Use a valid rule, without
        # changing the vocabulary or decimal results exercised here.
        tok.ranks[("a", "b")] = 0
        with tempfile.TemporaryDirectory() as out:
            config = ST._write_tokenizer_pack(out, tok, "synthetic Swift")
            self.assertIs(config.get("swift_gguf_decimal_v1"), True)
        with tempfile.TemporaryDirectory() as out:
            config = ST._write_tokenizer_pack(out, model(name="not Swift"), "synthetic other model")
            self.assertNotIn("swift_gguf_decimal_v1", config)

    def test_legacy_pack_is_enabled_only_by_the_matching_native_header(self):
        def string(s):
            v = s.encode()
            return struct.pack("<Q", len(v)) + v

        def header(kv):
            values = [string(k) + (struct.pack("<I", 8) + string(v) if isinstance(v, str)
                                   else struct.pack("<II", 4, v))
                      for k, v in kv.items()]
            return b"GGUF" + struct.pack("<IQQ", 3, 0, len(values)) + b"".join(values)

        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "renamed.gguf"
            values = {**ST._SWIFT_GGUF_FIELDS, "tokenizer.ggml.pre": "qwen4"}
            p.write_bytes(header(values) + b" " * 8192)
            tok = model(name="legacy")
            with mock.patch.object(ST, "_SWIFT_QWEN4_VOCAB", len(tok.tokens)):
                self.assertTrue(ST.enable_swift_legacy_pack(tok, p))
                self.assertEqual(tok.encode_count("2701" * 1000, True), 4000)
                p.write_bytes(header({**values, "general.name": "Not Swift"}))
                self.assertFalse(ST.enable_swift_legacy_pack(model(name="legacy"), p))
                p.write_bytes(header({"ahead": "x" * 8192, **values}))
                self.assertFalse(ST.enable_swift_legacy_pack(model(name="legacy"), p))
                p.write_bytes(header({**values, "tokenizer.ggml.pre": "qwen35"}))
                self.assertFalse(ST.enable_swift_legacy_pack(model(name="legacy"), p))

    def test_non_swift_and_digit_specials_do_not_select_the_candidate(self):
        for options in ({"name": "Swift-like"}, {"architecture": "qwen4"},
                        {"blocks": 40}, {"digit_special": True}):
            tok = model(**options)
            self.assertIsNone(tok._swift_digits)
            with mock.patch.object(tok, "_split", wraps=tok._split) as split:
                text = "123" * 40 if not options.get("digit_special") else "321" * 40
                self.assertEqual(tok.encode_count(text, True), len(text))
                self.assertTrue(split.called)


if __name__ == "__main__":
    unittest.main()
