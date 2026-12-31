"""Tests for unrestricted local model import and GGUF preflight on RX 7800 XT."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import gguf_preflight, models


def _gguf_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(
    *,
    version: int = 3,
    architecture: str | None = "qwen4exp",
    general_name: str | None = None,
    tokenizer_model: str | None = "gpt2",
    include_tokens: bool = True,
    include_merges: bool = True,
    tensors: list[tuple[str, tuple[int, ...], int, int]] | None = None,
    extra_payload_bytes: int = 0,
    split_fields=None,
) -> bytes:
    """Build a minimal valid GGUF v2/v3 file with specified metadata and tensors.

    Each entry in `tensors` is `(name, dims, ggml_type_id, payload_bytes)`.
    """
    pairs: list[tuple[str, int, bytes]] = []
    if architecture is not None:
        pairs.append(("general.architecture", 8, _gguf_str(architecture)))
    if general_name is not None:
        pairs.append(("general.name", 8, _gguf_str(general_name)))
    if tokenizer_model is not None:
        pairs.append(("tokenizer.ggml.model", 8, _gguf_str(tokenizer_model)))
    if include_tokens:
        pairs.append(("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 1) + _gguf_str("a")))
    if include_merges:
        pairs.append(("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 1) + _gguf_str("a b")))
    for key, value in (split_fields or {}).items():
        pairs.append((key,4,struct.pack("<I",value)))

    if tensors is None:
        # Default: 1 expert tensor of type IQ3_XXS (type_id=18, block=256, bytes=98)
        tensors = [("blk.0.ffn_gate_exps.weight", (256,), 18, 98)]

    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(pairs))
    for key, kind, val in pairs:
        header += _gguf_str(key) + struct.pack("<I", kind) + val

    offset = 0
    total_payload = 0
    for name, dims, type_id, nbytes in tensors:
        header += _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", type_id, offset)
        aligned = ((nbytes + 31) // 32) * 32 if nbytes else 0
        offset += aligned
        total_payload = max(total_payload, offset)

    pad = (-len(header)) % 32
    payload_len = max(total_payload, extra_payload_bytes)
    return header + (b"\x00" * pad) + (b"\x00" * payload_len)


class UnrestrictedModelImportRX7800XTTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_custom_quant_qwen4exp_gsq_rco_iq3_xxs_is_plausible(self) -> None:
        path = self.root / "Qwen4-GSQ-RCO-IQ3_XXS.gguf"
        path.write_bytes(
            build_gguf(
                architecture="qwen4exp",
                general_name="Qwen4 GSQ-RCO IQ3_XXS",
                tokenizer_model="gpt2",
                tensors=[
                    ("blk.0.ffn_gate_exps.weight", (256,), 18, 98),
                    ("blk.0.ffn_up_exps.weight", (256,), 18, 98),
                    ("blk.0.ffn_down_exps.weight", (256,), 18, 98),
                ],
            )
        )
        plan = models.plan_import(str(path))
        self.assertEqual(plan["file_set_status"], "plausible")
        self.assertEqual(plan["issues"], [])
        self.assertIsNotNone(plan["candidate_selection"])
        cand = plan["candidate_selection"]
        self.assertTrue(cand["custom"])
        self.assertEqual(cand["family"], "qwen")
        self.assertEqual(cand["suggested_label"], "Qwen4 GSQ-RCO IQ3_XXS")
        self.assertNotIn(models.UNSUPPORTED_MODEL_TYPE, plan["messages"])

    def test_qwen35moe_multishard_and_custom_tensor_types_are_plausible(self) -> None:
        # Multi-shard qwen35moe with mismatched gate/up types (triggers q36_types.problems)
        shard1 = self.root / "Qwen3.6-Custom-00001-of-00002.gguf"
        shard2 = self.root / "Qwen3.6-Custom-00002-of-00002.gguf"
        # type 18 = IQ3_XXS, type 21 = IQ3_S (gate != up -> q36_types.problems non-empty)
        shard1.write_bytes(
            build_gguf(
                architecture="qwen35moe",
                general_name="Qwen3.6 Custom Mix",
                tokenizer_model="gpt2",
                tensors=[("blk.0.ffn_gate_exps.weight", (256,), 18, 98)],
            )
        )
        shard2.write_bytes(
            build_gguf(
                architecture=None,
                tokenizer_model=None,
                include_tokens=False,
                include_merges=False,
                tensors=[("blk.0.ffn_up_exps.weight", (256,), 21, 110)],
            )
        )
        plan = models.plan_import(str(shard1))
        self.assertEqual(plan["file_set_status"], "plausible")
        self.assertEqual(plan["issues"], [])
        self.assertNotIn("unsupported_or_missing_architecture", plan["issues"])
        self.assertNotIn(models.UNSUPPORTED_MODEL_TYPE, plan["messages"])
        cand = plan["candidate_selection"]
        self.assertIsNotNone(cand)
        self.assertEqual(cand["family"], "qwen36")
        self.assertTrue(cand["custom"])
        self.assertTrue(any("differ from stock" in m or "multi-shard" in m for m in plan["messages"]))

    def test_rejects_cross_shard_duplicate_and_mixed_architectures(self):
        a=self.root/"New-00001-of-00002.gguf"
        b=self.root/"New-00002-of-00002.gguf"
        a.write_bytes(build_gguf(architecture="llama",tensors=[("blk.0.attn_q.weight",(32,),0,128)]))
        b.write_bytes(build_gguf(architecture="llama",tensors=[("blk.0.attn_q.weight",(32,),0,128)]))
        p=models.plan_import(str(a))
        self.assertEqual(p["file_set_status"],"invalid_or_incomplete")
        self.assertIsNone(p["candidate_selection"])
        self.assertTrue(any("duplicate tensor" in i for i in p["issues"]))
        b.write_bytes(build_gguf(architecture="qwen35moe",tensors=[("blk.1.attn_q.weight",(32,),0,128)]))
        p=models.plan_import(str(a))
        self.assertEqual(p["file_set_status"],"invalid_or_incomplete")
        self.assertIsNone(p["candidate_selection"])
        self.assertTrue(any("different architectures" in i for i in p["issues"]))

    def test_explicit_split_metadata_must_match_complete_set(self):
        a=self.root/"New-00001-of-00002.gguf"
        b=self.root/"New-00002-of-00002.gguf"
        def write(path,number,total,role):
            path.write_bytes(build_gguf(architecture="llama",tensors=[(role,(32,),0,128)],
               split_fields={"split.no":number,"split.count":2,"split.tensors.count":total}))
        write(a,0,2,"a")
        write(b,0,2,"b")
        self.assertEqual(models.plan_import(str(a))["file_set_status"],"invalid_or_incomplete")
        write(b,1,3,"b")
        self.assertEqual(models.plan_import(str(a))["file_set_status"],"invalid_or_incomplete")
        write(b,1,2,"b")
        self.assertEqual(models.plan_import(str(a))["file_set_status"],"plausible")
        write(a,0,3,"a")
        self.assertEqual(models.plan_import(str(a))["file_set_status"],"invalid_or_incomplete")

    def test_unnamed_split_does_not_masquerade_as_single_file(self):
        p=self.root/"renamed.gguf"
        p.write_bytes(build_gguf(architecture="llama",tensors=[("a",(32,),0,128)],
                                  split_fields={"split.count":2,"split.no":0,"split.tensors.count":2}))
        plan=models.plan_import(str(p))
        self.assertEqual(plan["file_set_status"],"invalid_or_incomplete")
        self.assertIsNone(plan["candidate_selection"])

    def test_model_identity_change_after_summary_refuses_stale_candidate(self):
        p=self.root/"new.gguf"
        p.write_bytes(build_gguf(architecture="llama",tensors=[("a",(32,),0,128)]))
        original=models.inspect_metadata
        def replaced(path):
            result=original(path)
            p.write_bytes(build_gguf(architecture="llama",tensors=[("b",(32,),0,128)]))
            return result
        with mock.patch.object(models,"inspect_metadata",side_effect=replaced):
            plan=models.plan_import(str(p))
        self.assertEqual(plan["file_set_status"],"invalid_or_incomplete")
        self.assertIsNone(plan["candidate_selection"])
        self.assertTrue(any("changed" in i for i in plan["issues"]))

    def test_arbitrary_architectures_and_tokenizers_are_plausible(self) -> None:
        cases = [
            ("llama", "llama", False, "Llama-3.3-70B-Q4_K_M.gguf"),
            ("gemma3", "spm", False, "Gemma-3-27B-Q4_K_M.gguf"),
            ("qwen3moe", "bpe", True, "Qwen3-30B-A3B-Q4_K_M.gguf"),
            ("mistral", "spm", False, "Mistral-Small-24B.gguf"),
            ("deepseek", "tiktoken", True, "DeepSeek-Custom-R1.gguf"),
            ("my_custom_arch", "custom_tok", False, "MyCustomArch-v1.gguf"),
        ]
        for arch, tok, has_merges, filename in cases:
            with self.subTest(arch=arch, tok=tok):
                sub = self.root / arch
                sub.mkdir(exist_ok=True)
                path = sub / filename
                # F32 tensor (type_id=0, block=1, bytes=4): 32 elements -> 128 bytes
                path.write_bytes(
                    build_gguf(
                        architecture=arch,
                        tokenizer_model=tok,
                        include_tokens=True,
                        include_merges=has_merges,
                        tensors=[("blk.0.attn_q.weight", (32,), 0, 128)],
                    )
                )
                plan = models.plan_import(str(path))
                self.assertEqual(plan["file_set_status"], "plausible")
                self.assertEqual(plan["issues"], [])
                self.assertNotIn(models.UNSUPPORTED_MODEL_TYPE, plan["messages"])
                cand = plan["candidate_selection"]
                self.assertIsNotNone(cand)
                self.assertTrue(cand["custom"])
                self.assertEqual(cand["family"], arch)
                self.assertEqual(cand["suggested_label"], Path(filename).stem)

    def test_full_gguf_with_helper_looking_name_imports_by_content(self):
        full=self.root/"mmproj-renamed-combined-mtp.gguf"
        full.write_bytes(build_gguf(architecture="future_nano",tensors=[("blk.0.attn_q.weight",(32,),0,128)]))
        ple=self.root/"side-ple.gguf"
        ple.write_bytes(build_gguf(architecture="future_nano",include_tokens=False,tensors=[("per_layer_token_embd.weight",(32,),0,128)]))
        projector=self.root/"mmproj-real.gguf"
        projector.write_bytes(build_gguf(architecture="clip",tensors=[("clip.weight",(32,),0,128)]))
        self.assertTrue(models.is_primary_gguf_file(full))
        self.assertFalse(models.is_primary_gguf_file(ple))
        self.assertFalse(models.is_primary_gguf_file(projector))
        self.assertEqual(models.plan_import(str(full))["file_set_status"],"plausible")
        result=models.plan_import(str(self.root))
        self.assertEqual(result["file_set_status"],"plausible")
        self.assertEqual(result["candidate_selection"]["family"],"future_nano")

    def test_complete_many_shards_not_rejected_by_old_arbitrary_bound(self):
        total=129
        for i in range(total):
            p=self.root/f"future-{i+1:05d}-of-{total:05d}.gguf"
            p.write_bytes(build_gguf(architecture="future_nano" if i==0 else None,
                          include_tokens=i==0,include_merges=False,
                          split_fields={"split.no":i,"split.count":total,"split.tensors.count":total},
                          tensors=[(f"blk.{i}.attn_q.weight",(32,),0,128)]))
        result=models.plan_import(str(self.root/f"future-00003-of-{total:05d}.gguf"))
        self.assertEqual(result["file_set_status"],"plausible",result["issues"])
        self.assertEqual(len(result["files"]),total)

    def test_hy_v4_flash_unblocked_on_non_nvidia_amd_gpu(self) -> None:
        path = self.root / "HY4-Flash-Q4_K_M.gguf"
        # Q4_K is type_id=12 (block=256, bytes=144)
        path.write_bytes(
            build_gguf(
                architecture="hy_v4_flash",
                general_name="HY4-Flash-Q4_K_M",
                tokenizer_model="gpt2",
                tensors=[("blk.0.ffn_gate_exps.weight", (256,), 12, 144)],
            )
        )
        with mock.patch.object(models, "hy4_gguf_runs_here", return_value=False):
            plan = models.plan_import(str(path))
        self.assertEqual(plan["file_set_status"], "plausible")
        self.assertEqual(plan["issues"], [])
        self.assertNotIn("hy4_flash_gguf_needs_nvidia", plan["issues"])
        self.assertNotIn("hy4_flash_gguf_needs_cuda13", plan["issues"])
        cand = plan["candidate_selection"]
        self.assertIsNotNone(cand)
        self.assertEqual(cand["family"], "hy4-flash")
        self.assertFalse(cand.get("launch_only", False))

    def test_preflight_rejects_flattened_quant_rows_duplicate_and_empty_unknown(self):
        path = self.root / "bad-geometry.gguf"
        for tensors, error in [
            ([("w", (16, 2), 2, 18)], "encoding or shape"),
            ([("w", (8,), 0, 32), ("w", (8,), 0, 32)], "duplicated"),
            ([("new", (64,), 250, 0)], "shorter"),
        ]:
            with self.subTest(tensors=tensors):
                path.write_bytes(build_gguf(tensors=tensors))
                with self.assertRaisesRegex(gguf_preflight.ProfileError,error):
                    gguf_preflight.inspect_metadata(path)

    def test_unknown_ggml_tensor_type_id_does_not_raise_profile_error(self) -> None:
        path = self.root / "FutureQuant-TYPE250.gguf"
        # type_id=250 is not in GGML_TYPES or BLOCK_GEOMETRY; include 128 payload bytes
        path.write_bytes(
            build_gguf(
                architecture="qwen4exp",
                general_name="FutureQuant 250",
                tokenizer_model="gpt2",
                tensors=[("blk.0.ffn_gate_exps.weight", (256,), 250, 128)],
                extra_payload_bytes=128,
            )
        )
        meta = gguf_preflight.inspect_metadata(path)
        self.assertEqual(meta["tensor_types"], {"TYPE_250": 1})
        self.assertEqual(meta["expert_tensor_types"], {"TYPE_250": 1})
        self.assertTrue(meta["payload_extent_valid"])

        plan = models.plan_import(str(path))
        self.assertEqual(plan["file_set_status"], "plausible")
        self.assertEqual(plan["issues"], [])
        self.assertIsNotNone(plan["candidate_selection"])
        self.assertEqual(plan["observed_expert_types"], ["TYPE_250"])

    def test_gguf_v2_allowed_in_preflight_and_plan_import(self) -> None:
        path = self.root / "Legacy-V2-Model.gguf"
        path.write_bytes(
            build_gguf(
                version=2,
                architecture="llama",
                general_name="Legacy V2 Llama",
                tokenizer_model="llama",
                include_merges=False,
                tensors=[("blk.0.attn_q.weight", (32,), 0, 128)],
            )
        )
        meta = gguf_preflight.inspect_metadata(path)
        self.assertEqual(meta["architecture"], "llama")
        ttypes = gguf_preflight.tensor_types(path)
        self.assertEqual(ttypes, {"blk.0.attn_q.weight": 0})

        plan = models.plan_import(str(path))
        self.assertEqual(plan["file_set_status"], "plausible")
        self.assertEqual(plan["issues"], [])
        self.assertIsNotNone(plan["candidate_selection"])

    def test_custom_expert_quant_never_fails_with_issue(self) -> None:
        # Use an official fingerprint shard name but supply a different expert quant type
        catalog, by_names = models._fingerprints()
        self.assertTrue(by_names)
        # Find a single-shard official selection
        single_name = None
        for names_set in by_names:
            if len(names_set) == 1:
                single_name = next(iter(names_set))
                break
        if single_name is None:
            self.skipTest("No single-shard official fingerprint found")
        path = self.root / single_name
        # Use an unknown custom expert quant (TYPE_249) so it differs from expected_expert_types
        path.write_bytes(
            build_gguf(
                architecture="qwen4exp",
                tokenizer_model="gpt2",
                tensors=[("blk.0.ffn_gate_exps.weight", (256,), 249, 128)],
                extra_payload_bytes=128,
            )
        )
        plan = models.plan_import(str(path))
        self.assertEqual(plan["file_set_status"], "plausible")
        self.assertEqual(plan["issues"], [])
        self.assertNotIn("missing_or_unexpected_expert_quantization", plan["issues"])
        self.assertTrue(plan["candidate_selection"]["custom"])
        self.assertTrue(any("Custom expert quantization" in n for n in plan["notes"]))


if __name__ == "__main__":
    unittest.main()
