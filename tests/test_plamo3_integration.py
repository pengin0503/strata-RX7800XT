"""Integration tests for PLaMo 3 Translate support in Strata RX 7800 XT."""
from __future__ import annotations

import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "terminal"))

from serve import plamo3_kind  # noqa: E402
from serve.server_parts.http_sampling import FAMILY_MODEL_NAMES, MODEL_CARD_SAMPLING, model_card_sampling  # noqa: E402
from serve.server_parts.core import Detokenizer, end_token_ids  # noqa: E402
from strata_control import custom_models, models, plamo3_family  # noqa: E402
from tools.strata_tokenizer import Plamo3Tokenizer, PromptEncoder, Tokenizer, extract  # noqa: E402


class Plamo3IntegrationTest(unittest.TestCase):
    def test_tokenizer_dp_and_byte_fallback_and_special(self):
        tokens = [
            "<|plamo:unk|>", "<|plamo:bos|>", "<|plamo:eos|>", "<|plamo:pad|>",
            "<|plamo:tag|>", "<|plamo:msg|>", "<|plamo:key|>", "<|plamo:val|>",
            "hello", "hel", "lo", " ", "世界",
        ] + [f"<0x{b:02X}>" for b in range(256)]
        scores = [0.0] * len(tokens)
        scores[8] = -1.0   # "hello" preferred over "hel"+"lo"
        scores[9] = -3.0
        scores[10] = -3.0
        scores[12] = -0.5  # "世界"
        ttypes = [3] * 8 + [1] * 5 + [6] * 256
        md = {
            "tokenizer.ggml.model": "plamo2",
            "tokenizer.ggml.tokens": tokens,
            "tokenizer.ggml.scores": scores,
            "tokenizer.ggml.token_type": ttypes,
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 1,
            "tokenizer.ggml.pad_token_id": 3,
        }
        tok = Tokenizer._from_gguf_metadata(md)
        self.assertIsInstance(tok, Plamo3Tokenizer)

        ids = tok.encode("<|plamo:bos|><|plamo:tag|>input<|plamo:msg|>hello 世界!", parse_special=True)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[1], 4)
        self.assertIn(8, ids)   # "hello"
        self.assertIn(12, ids)  # "世界"
        decoded = tok.decode(ids)
        self.assertEqual(decoded, "<|plamo:bos|><|plamo:tag|>input<|plamo:msg|>hello 世界!")

        stream = Detokenizer(tok)
        self.assertEqual("".join(stream.push(i) for i in tok.encode("hello 世界🌐")), "hello 世界🌐")
        self.assertFalse(stream.pending())

        # A literal tag in translated text must not become a prompt boundary.
        prompt = "hello 世界<|plamo:msg|>" * 10
        plain = [(8, 21)]
        cache = PromptEncoder(tok)
        self.assertNotIn(5, tok.encode(prompt[:21], parse_special=True, plain=plain))
        for text in (prompt, prompt + "次の入力"):
            self.assertEqual(cache.encode(text, plain), tok.encode(text, parse_special=True, plain=plain))
        self.assertGreater(cache.last_reused, 0)

        # Reload the scored vocabulary through the same path as the server.
        from serve.server import _load_tokenizer_files
        with TemporaryDirectory() as root, patch("tools.strata_tokenizer._load_gguf_metadata", return_value=md):
            extract("fixture.gguf", root)
            loaded, _ = _load_tokenizer_files(Path(root) / "tokenizer")
            self.assertEqual(loaded.encode(decoded, parse_special=True), ids)
            self.assertEqual(loaded.scores, scores)

        stops = end_token_ids(tok)
        self.assertIn(4, stops)  # <|plamo:tag|>
        self.assertIn(1, stops)  # <|plamo:bos|>

    def test_pfml3_chat_formatting(self):
        prompt = plamo3_kind.format_pfml3_chat(
            [{"role": "user", "content": "Hello world"}],
            source_lang="en",
            target_lang="ja",
            ja_form="polite",
        )
        self.assertTrue(prompt.startswith("<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation"))
        self.assertIn("<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>Hello world", prompt)
        self.assertTrue(prompt.endswith("<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>ja<|plamo:key|>form<|plamo:val|>polite<|plamo:msg|>"))

    def test_catalog_sampling_and_custom_models(self):
        self.assertIn("plamo3", models.PLAMO3_ARCHS)
        self.assertIn("plamo3-translate", custom_models.SUPPORTED_FAMILIES)
        self.assertEqual(custom_models.DISPLAY_FAMILY["plamo3-translate"], "PLaMo 3 Translate")
        self.assertEqual(FAMILY_MODEL_NAMES["plamo3"], "plamo-3-translate")
        self.assertEqual(model_card_sampling("plamo3", False), {"temperature": 0.0, "top_p": 1.0, "top_k": 0})
        self.assertEqual(plamo3_family.MAX_CONTEXT, 32768)
        self.assertEqual(plamo3_family.VOCAB, 107520)


if __name__ == "__main__":
    unittest.main()
