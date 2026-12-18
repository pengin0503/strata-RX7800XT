#!/usr/bin/env python3
"""Comprehensive unit tests for tools/nemochonk_quant_transcoder.py."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import nemochonk_quant_transcoder as transcoder
import nemochonk_rx7800xt_planner as planner


def _create_synthetic_checkpoint(
    root: Path,
    *,
    params_override: dict | None = None,
    extra_weight_map: dict | None = None,
    include_qscale: bool = True,
) -> Path:
    """Create a realistic synthetic NemoChonk-Nano checkpoint directory."""
    ckpt = root / "nemochonk_synthetic_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)

    params = {
        "model_name": planner.MODEL_NAME,
        "dim": planner.DIM,
        "hidden_dim": planner.HIDDEN_DIM,
        "vocab_size": planner.VOCAB_SIZE,
        "n_layers": planner.NUM_SUBLAYERS,
        "hybrid_pattern": planner.HYBRID_PATTERN,
        "max_position_embeddings": planner.MAX_POSITION_EMBEDDINGS,
        "rope_theta": planner.ROPE_THETA,
        "moe": {
            "num_experts": planner.MOE_NUM_ROUTED_EXPERTS,
            "num_experts_per_tok": planner.MOE_TOP_K,
            "num_shared_experts": planner.MOE_NUM_SHARED_EXPERTS,
            "expert_hidden_dim": planner.MOE_EXPERT_HIDDEN_DIM,
            "expert_latent_dim": planner.MOE_EXPERT_LATENT_DIM,
        },
        "mtp": {
            "num_mtp_layers": planner.NUM_MTP_LAYERS,
        },
        "quantization": {
            "trunk_dtype": "bfloat16",
            "scale_mode": "E4M3GridRoundOnly",
            "routed_experts_dtype": "mxfp4",
        },
    }
    if params_override:
        params.update(params_override)

    # Find representative sublayers of each kind from HYBRID_PATTERN
    sublayers = transcoder.parse_hybrid_pattern(planner.HYBRID_PATTERN)
    gdp_idx = next(sl.index for sl in sublayers if sl.kind == "GdpLinear")
    dsa_idx = next(sl.index for sl in sublayers if sl.kind == "DsaSparse")
    dense_idx = next(sl.index for sl in sublayers if sl.kind == "DenseFfn")
    moe_indices = [sl.index for sl in sublayers if sl.kind == "MoeFfn"]
    first_moe_idx = moe_indices[0]
    last_moe_idx = moe_indices[-1]

    weight_map = {
        # Embeddings, final norm, lm_head (trunk)
        "tok_embeddings.weight": "consolidated-00001-of-00004.safetensors",
        "norm.weight": "consolidated-00001-of-00004.safetensors",
        "output.weight": "consolidated-00004-of-00004.safetensors",
        # GDP sublayer (trunk)
        f"layers.{gdp_idx}.attention.wq.weight": "consolidated-00001-of-00004.safetensors",
        f"layers.{gdp_idx}.attention.wo.weight": "consolidated-00001-of-00004.safetensors",
        # DSA sublayer (trunk)
        f"layers.{dsa_idx}.attention.wq.weight": "consolidated-00001-of-00004.safetensors",
        f"layers.{dsa_idx}.attention.indexer.weight": "consolidated-00001-of-00004.safetensors",
        # Dense FFN sublayer
        f"layers.{dense_idx}.feed_forward.w1.weight": "consolidated-00002-of-00004.safetensors",
        f"layers.{dense_idx}.feed_forward.w2.weight": "consolidated-00002-of-00004.safetensors",
        # MoE sublayer: router, shared expert, hot & cold routed experts
        f"layers.{first_moe_idx}.feed_forward.gate.weight": "consolidated-00002-of-00004.safetensors",
        f"layers.{first_moe_idx}.feed_forward.shared_expert.w1.weight": "consolidated-00002-of-00004.safetensors",
        f"layers.{first_moe_idx}.feed_forward.experts.0.w1.weight": "consolidated-00003-of-00004.safetensors",
        f"layers.{first_moe_idx}.feed_forward.experts.5.w1.weight": "consolidated-00003-of-00004.safetensors",
        f"layers.{first_moe_idx}.feed_forward.experts.500.w1.weight": "consolidated-00003-of-00004.safetensors",
        f"layers.{last_moe_idx}.feed_forward.gate.weight": "consolidated-00003-of-00004.safetensors",
        f"layers.{last_moe_idx}.feed_forward.experts.511.w2.weight": "consolidated-00003-of-00004.safetensors",
        # MTP speculative drafter layer
        "mtp.layer.0.attention.wq.weight": "consolidated-00004-of-00004.safetensors",
        "mtp.layer.0.feed_forward.w1.weight": "consolidated-00004-of-00004.safetensors",
    }
    if include_qscale:
        weight_map[f"layers.{gdp_idx}.attention.wq.qscale_weight"] = "consolidated-00001-of-00004.safetensors"
        weight_map[f"layers.{dsa_idx}.attention.wq.qscale_weight"] = "consolidated-00001-of-00004.safetensors"
        weight_map[f"layers.{dense_idx}.feed_forward.w1.qscale_weight"] = "consolidated-00002-of-00004.safetensors"

    if extra_weight_map:
        weight_map.update(extra_weight_map)

    index_payload = {
        "metadata": {
            "format": "safetensors",
            "total_size": 95200000000,
        },
        "weight_map": weight_map,
    }

    (ckpt / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (ckpt / "consolidated.safetensors.index.json").write_text(
        json.dumps(index_payload, indent=2), encoding="utf-8"
    )
    return ckpt


class TestSyntheticCheckpointInspectionAndManifest(unittest.TestCase):
    def test_inspect_and_generate_manifest_roles_and_72_sublayers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _create_synthetic_checkpoint(Path(td))
            manifest = transcoder.generate_quant_manifest(
                ckpt,
                profile_name="ubuntu_rocm102",
                context_tokens=131072,
            )

            self.assertEqual(manifest["manifest_type"], "nemochonk_quant_manifest")
            self.assertEqual(manifest["model"], planner.MODEL_NAME)
            self.assertEqual(manifest["architecture"]["num_sublayers"], 72)
            self.assertEqual(manifest["architecture"]["num_moe_layers"], 28)
            self.assertEqual(len(manifest["architecture"]["moe_sublayer_indices"]), 28)

            # Hard 0-SSD invariant
            res = manifest["zero_ssd_residency"]
            self.assertTrue(res["zero_ssd_feasible"])
            self.assertTrue(res["fits_vram"])
            self.assertTrue(res["fits_ram"])
            self.assertEqual(res["ssd_spill_bytes"], 0)
            self.assertEqual(res["hot_experts_per_layer"] + res["cold_experts_per_layer"], 512)

            # Hard qscale_weight verification
            qv = manifest["qscale_verification"]
            self.assertEqual(qv["scale_mode"], "E4M3GridRoundOnly")
            self.assertFalse(qv["multiply_by_qscale_weight"])
            self.assertEqual(qv["forbidden_scale_mode"], "InvalidMultiplyScale")
            self.assertEqual(qv["e4m3_max_val"], 448.0)
            self.assertEqual(qv["qscale_weight_tensors_found"], 3)
            self.assertEqual(len(qv["paired_bf16_trunk_tensors"]), 3)
            self.assertEqual(qv["orphaned_qscale_tensors"], [])

            # All 7 canonical roles present
            rc = manifest["role_codecs"]
            for role in transcoder.TENSOR_ROLES:
                self.assertIn(role, rc)
            self.assertEqual(rc["router"]["target_codec"], "BF16")
            self.assertEqual(rc["hot_vram_routed_experts"]["placement"], "VRAM")
            self.assertEqual(rc["cold_ddr5_routed_experts"]["placement"], "DDR5_RAM")
            self.assertEqual(rc["mtp"]["placement"], "VRAM")

            # Per-sublayer placement rules across all 72 sublayers (28 MoE)
            placements = manifest["sublayer_placements"]
            self.assertEqual(len(placements), 72)
            moe_rules = [p for p in placements if p["kind"] == "MoeFfn"]
            self.assertEqual(len(moe_rules), 28)
            for rule in moe_rules:
                self.assertFalse(rule["ssd_spill_allowed"])
                comps = rule["components"]
                self.assertEqual(comps["router"]["placement"], "VRAM")
                self.assertEqual(comps["shared_expert"]["placement"], "VRAM")
                self.assertEqual(comps["hot_vram_routed_experts"]["placement"], "VRAM")
                self.assertEqual(comps["cold_ddr5_routed_experts"]["placement"], "DDR5_RAM")
                self.assertEqual(
                    comps["hot_vram_routed_experts"]["expert_count"]
                    + comps["cold_ddr5_routed_experts"]["expert_count"],
                    512,
                )

            # Verify per-tensor role classification & qscale markers
            by_name = {t["tensor_name"]: t for t in manifest["tensors"]}
            self.assertEqual(by_name["tok_embeddings.weight"]["role"], "trunk")
            self.assertEqual(by_name["mtp.layer.0.attention.wq.weight"]["role"], "mtp")
            self.assertEqual(by_name["layers.1.feed_forward.w1.weight"]["role"], "dense_ffn")

            first_moe = manifest["architecture"]["moe_sublayer_indices"][0]
            self.assertEqual(by_name[f"layers.{first_moe}.feed_forward.gate.weight"]["role"], "router")
            self.assertEqual(
                by_name[f"layers.{first_moe}.feed_forward.shared_expert.w1.weight"]["role"],
                "shared_expert",
            )
            self.assertEqual(
                by_name[f"layers.{first_moe}.feed_forward.experts.500.w1.weight"]["role"],
                "cold_ddr5_routed_experts",
            )
            self.assertEqual(
                by_name[f"layers.{first_moe}.feed_forward.experts.500.w1.weight"]["placement"],
                "DDR5_RAM",
            )
            self.assertEqual(
                by_name["layers.0.attention.wq.qscale_weight"]["role"],
                "qscale_marker",
            )
            self.assertEqual(
                by_name["layers.0.attention.wq.qscale_weight"]["scale_mode"],
                "E4M3GridRoundOnly",
            )
            self.assertFalse(by_name["layers.0.attention.wq.qscale_weight"]["multiply_by_qscale_weight"])

    def test_rejects_invalid_multiply_scale_in_params_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _create_synthetic_checkpoint(
                Path(td),
                params_override={
                    "quantization": {
                        "scale_mode": "InvalidMultiplyScale",
                    }
                },
            )
            with self.assertRaises(transcoder.QScaleRescalingBugError):
                transcoder.inspect_checkpoint(ckpt)

    def test_rejects_bad_hybrid_pattern(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _create_synthetic_checkpoint(
                Path(td),
                params_override={"hybrid_pattern": "M" * 72},
            )
            with self.assertRaises(transcoder.TranscoderError):
                transcoder.inspect_checkpoint(ckpt)


class TestCustomFutureQuantCodecManifest(unittest.TestCase):
    def test_custom_future_quant_codecs_for_all_roles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _create_synthetic_checkpoint(Path(td))
            manifest = transcoder.generate_quant_manifest(
                ckpt,
                profile_name="ubuntu_rocm102",
                context_tokens=131072,
                custom_quants=[
                    "FutureTrunk_3_6b:3.60:64:0:true",
                    "FutureHot_3_1b:3.10:64:0:true",
                    "FutureCold_2_65b:2.65:128:0:true",
                ],
                trunk_codec="FutureTrunk_3_6b",
                hot_expert_codec="FutureHot_3_1b",
                cold_expert_codec="FutureCold_2_65b",
                shared_expert_codec="FutureTrunk_3_6b",
                dense_ffn_codec="FutureTrunk_3_6b",
                mtp_codec="FutureTrunk_3_6b",
            )

            self.assertEqual(manifest["zero_ssd_residency"]["ssd_spill_bytes"], 0)
            self.assertTrue(manifest["zero_ssd_residency"]["zero_ssd_feasible"])
            self.assertEqual(manifest["role_codecs"]["trunk"]["target_codec"], "FutureTrunk_3_6b")
            self.assertEqual(
                manifest["role_codecs"]["hot_vram_routed_experts"]["target_codec"], "FutureHot_3_1b"
            )
            self.assertEqual(
                manifest["role_codecs"]["cold_ddr5_routed_experts"]["target_codec"], "FutureCold_2_65b"
            )
            self.assertEqual(len(manifest["custom_codecs_registered"]), 3)

            # Verify hot vs cold expert tensor assignment matches resolved hot_experts_per_layer
            hot_n = manifest["zero_ssd_residency"]["hot_experts_per_layer"]
            self.assertGreater(hot_n, 5)
            first_moe = manifest["architecture"]["moe_sublayer_indices"][0]
            by_name = {t["tensor_name"]: t for t in manifest["tensors"]}
            self.assertEqual(
                by_name[f"layers.{first_moe}.feed_forward.experts.0.w1.weight"]["target_codec"],
                "FutureHot_3_1b",
            )
            self.assertEqual(
                by_name[f"layers.{first_moe}.feed_forward.experts.0.w1.weight"]["placement"],
                "VRAM",
            )
            self.assertEqual(
                by_name[f"layers.{first_moe}.feed_forward.experts.500.w1.weight"]["target_codec"],
                "FutureCold_2_65b",
            )
            self.assertEqual(
                by_name[f"layers.{first_moe}.feed_forward.experts.500.w1.weight"]["placement"],
                "DDR5_RAM",
            )

    def test_custom_quant_json_registry_and_windows_profile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = _create_synthetic_checkpoint(root)
            reg_path = root / "future_codecs.json"
            reg_path.write_text(
                json.dumps(
                    {
                        "codecs": [
                            {
                                "name": "SpinQuant_2_7b",
                                "bits_per_weight": 2.7,
                                "block_size": 64,
                                "scale_bytes_per_block": 0,
                                "reasoning_quality_safe": True,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            manifest = transcoder.generate_quant_manifest(
                ckpt,
                profile_name="windows_wddm",
                context_tokens=131072,
                quant_registry_json=reg_path,
                trunk_codec="BlockGTQ_3_0b",
                hot_expert_codec="SpinQuant_2_7b",
                cold_expert_codec="SpinQuant_2_7b",
            )
            self.assertEqual(manifest["hardware_profile"]["name"], "windows_wddm")
            self.assertEqual(manifest["zero_ssd_residency"]["ssd_spill_bytes"], 0)
            self.assertEqual(
                manifest["role_codecs"]["cold_ddr5_routed_experts"]["target_codec"],
                "SpinQuant_2_7b",
            )


class TestQScaleE4M3GridVerification(unittest.TestCase):
    def test_valid_e4m3_grid_rounding_preserves_magnitude(self) -> None:
        # Typical BF16 trunk weights with max|W| = 0.109375 -> qscale = 0.109375 / 448 = 1/4096
        qscale = 1.0 / 4096.0
        max_w = 448.0 * qscale  # 0.109375
        weights = [max_w, -0.5 * max_w, 0.25 * max_w, 0.0, 0.0123, -0.0456]

        res = transcoder.verify_e4m3_grid_rounding(weights, qscale)
        self.assertTrue(res.ok)
        self.assertEqual(res.scale_mode, "E4M3GridRoundOnly")
        self.assertFalse(res.rescaling_bug_detected)
        self.assertAlmostEqual(res.max_abs_over_qscale, 448.0, places=4)
        self.assertAlmostEqual(max(abs(w) for w in res.grid_rounded_weights), max_w, places=6)

        # Auditing the grid-rounded weights as candidate_weights must pass
        audit = transcoder.verify_e4m3_grid_rounding(
            weights, qscale, candidate_weights=res.grid_rounded_weights
        )
        self.assertTrue(audit.ok)
        self.assertEqual(audit.scale_mode, "E4M3GridRoundOnly")
        self.assertFalse(audit.rescaling_bug_detected)
        self.assertIsNotNone(audit.candidate_magnitude_ratio)
        self.assertAlmostEqual(audit.candidate_magnitude_ratio or 0.0, 1.0, places=4)

    def test_catches_1_over_4096_rescaling_bug_in_candidate_weights(self) -> None:
        qscale = 1.0 / 4096.0
        max_w = 448.0 * qscale  # 0.109375
        weights = [max_w, -0.75 * max_w, 0.33 * max_w, 0.05]
        # Buggy loader multiplies BF16 weights by qscale_weight (~1/4096)
        buggy_rescaled = [w * qscale for w in weights]

        audit = transcoder.verify_e4m3_grid_rounding(
            weights, qscale, candidate_weights=buggy_rescaled
        )
        self.assertFalse(audit.ok)
        self.assertTrue(audit.rescaling_bug_detected)
        self.assertEqual(audit.scale_mode, "InvalidMultiplyScale")
        self.assertIsNotNone(audit.candidate_magnitude_ratio)
        self.assertAlmostEqual(audit.candidate_magnitude_ratio or 0.0, qscale, places=7)
        self.assertIn("InvalidMultiplyScale", audit.reason)

    def test_catches_pre_applied_1_over_4096_rescaling_bug_on_weights(self) -> None:
        qscale = 1.0 / 4096.0
        max_w = 448.0 * qscale
        already_buggy = [w * qscale for w in (max_w, -0.5 * max_w, 0.25 * max_w)]

        res = transcoder.verify_e4m3_grid_rounding(already_buggy, qscale)
        self.assertFalse(res.ok)
        self.assertTrue(res.rescaling_bug_detected)
        self.assertEqual(res.scale_mode, "InvalidMultiplyScale")
        self.assertLess(res.max_abs_over_qscale, 1.0)

    def test_rejects_nan_inf_and_invalid_qscale(self) -> None:
        with self.assertRaises(transcoder.TranscoderError):
            transcoder.verify_e4m3_grid_rounding([float("nan"), 0.1], 1.0 / 4096.0)
        with self.assertRaises(transcoder.TranscoderError):
            transcoder.verify_e4m3_grid_rounding([float("inf"), 0.1], 1.0 / 4096.0)
        with self.assertRaises(transcoder.TranscoderError):
            transcoder.verify_e4m3_grid_rounding([0.1, -0.1], float("nan"))
        with self.assertRaises(transcoder.TranscoderError):
            transcoder.verify_e4m3_grid_rounding([0.1, -0.1], 0.0)
        with self.assertRaises(transcoder.TranscoderError):
            transcoder.verify_e4m3_grid_rounding([0.1, -0.1], -0.001)
        with self.assertRaises(transcoder.TranscoderError):
            transcoder.verify_e4m3_grid_rounding([], 1.0 / 4096.0)
        with self.assertRaises(transcoder.TranscoderError):
            transcoder.verify_e4m3_grid_rounding([0.0, 0.0], 1.0 / 4096.0)


class TestZeroSsdSpillRejection(unittest.TestCase):
    def test_rejects_bf16_trunk_spill_on_rx7800xt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _create_synthetic_checkpoint(Path(td))
            with self.assertRaises(transcoder.ZeroSsdSpillError):
                transcoder.generate_quant_manifest(
                    ckpt,
                    profile_name="ubuntu_rocm102",
                    context_tokens=131072,
                    trunk_codec="BF16",
                    hot_expert_codec="MXFP4",
                    cold_expert_codec="MXFP4",
                )

    def test_rejects_ram_spill_on_tight_custom_budget(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _create_synthetic_checkpoint(Path(td))
            with self.assertRaises(transcoder.ZeroSsdSpillError):
                transcoder.generate_quant_manifest(
                    ckpt,
                    profile_name="ubuntu_rocm102",
                    vram_gib=14.5,
                    ram_gib=12.0,  # Too small for 512 routed experts even at IQ3_XXS
                    context_tokens=131072,
                    trunk_codec="Q4_K_M",
                    hot_expert_codec="IQ3_XS",
                    cold_expert_codec="IQ3_XXS",
                    hot_experts_per_layer=0,
                )

    def test_custom_vram_ram_override_succeeds_with_zero_spill(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ckpt = _create_synthetic_checkpoint(Path(td))
            manifest = transcoder.generate_quant_manifest(
                ckpt,
                profile_name="ubuntu_rocm102",
                vram_gib=20.0,
                ram_gib=40.0,
                context_tokens=262144,
            )
            self.assertEqual(manifest["zero_ssd_residency"]["ssd_spill_bytes"], 0)
            self.assertEqual(manifest["hardware_profile"]["vram_usable_gib"], 20.0)
            self.assertEqual(manifest["hardware_profile"]["ram_usable_gib"], 40.0)


class TestSecurityAndAtomicWriteGuards(unittest.TestCase):
    def test_path_traversal_and_null_byte_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(transcoder.PathTraversalError):
                transcoder.validate_safe_path("../escape.json", base_dir=root)
            with self.assertRaises(transcoder.PathTraversalError):
                transcoder.validate_safe_path("foo\x00bar.json", base_dir=root)
            with self.assertRaises(transcoder.PathTraversalError):
                transcoder.validate_shard_filename("../outside.safetensors", checkpoint_dir=root)
            with self.assertRaises(transcoder.PathTraversalError):
                transcoder.validate_shard_filename("/etc/passwd", checkpoint_dir=root)
            with self.assertRaises(transcoder.PathTraversalError):
                transcoder.validate_shard_filename("sub/shard.safetensors", checkpoint_dir=root)
            with self.assertRaises(transcoder.PathTraversalError):
                transcoder.validate_shard_filename("sub\\shard.safetensors", checkpoint_dir=root)

            # Malicious shard in consolidated.safetensors.index.json is rejected
            ckpt = _create_synthetic_checkpoint(
                root,
                extra_weight_map={"evil.weight": "../../etc/shadow"},
            )
            with self.assertRaises(transcoder.PathTraversalError):
                transcoder.inspect_checkpoint(ckpt)

    def test_rejects_nan_in_params_json_and_atomic_write(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = _create_synthetic_checkpoint(root)
            # Inject raw NaN into params.json
            (ckpt / "params.json").write_text('{"rope_theta": NaN}', encoding="utf-8")
            with self.assertRaises(transcoder.TranscoderError):
                transcoder.inspect_checkpoint(ckpt)

            # atomic_write_json rejects NaN/Inf
            out_path = root / "bad_manifest.json"
            with self.assertRaises(transcoder.TranscoderError):
                transcoder.atomic_write_json(out_path, {"bad": float("nan")})
            self.assertFalse(out_path.exists())

            # atomic_write_json writes cleanly with zero leftover temp files
            good_path = root / "nemochonk_quant_manifest.json"
            transcoder.atomic_write_json(good_path, {"ok": True, "ssd_spill_bytes": 0})
            self.assertTrue(good_path.exists())
            leftovers = list(root.glob(".tmp_nemochonk_manifest_*"))
            self.assertEqual(leftovers, [])
            loaded = json.loads(good_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, {"ok": True, "ssd_spill_bytes": 0})


class TestCliEndToEnd(unittest.TestCase):
    def test_cli_generates_manifest_file_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = _create_synthetic_checkpoint(root)
            out_file = root / "out" / "nemochonk_quant_manifest.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS_DIR / "nemochonk_quant_transcoder.py"),
                    "--checkpoint-dir",
                    str(ckpt),
                    "--output",
                    str(out_file),
                    "--profile",
                    "ubuntu_rocm102",
                    "--context",
                    "128K",
                    "--custom-quant",
                    "FutureQ_2_85b:2.85:64:0:true",
                    "--cold-expert-codec",
                    "FutureQ_2_85b",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
            self.assertTrue(out_file.exists())
            self.assertIn("ssd_spill_bytes=0", proc.stdout)
            self.assertIn("scale_mode=E4M3GridRoundOnly", proc.stdout)

            manifest = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(manifest["zero_ssd_residency"]["ssd_spill_bytes"], 0)
            self.assertEqual(
                manifest["role_codecs"]["cold_ddr5_routed_experts"]["target_codec"],
                "FutureQ_2_85b",
            )
            self.assertEqual(manifest["qscale_verification"]["scale_mode"], "E4M3GridRoundOnly")
            self.assertEqual(len(manifest["sublayer_placements"]), 72)

    def test_cli_rejects_spill_and_writes_no_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = _create_synthetic_checkpoint(root)
            out_file = root / "should_not_exist.json"

            stderr_buf = io.StringIO()
            with contextlib.redirect_stderr(stderr_buf):
                rc = transcoder.main(
                    [
                        "--checkpoint-dir",
                        str(ckpt),
                        "--output",
                        str(out_file),
                        "--profile",
                        "ubuntu_rocm102",
                        "--trunk-codec",
                        "BF16",
                        "--hot-expert-codec",
                        "BF16",
                        "--cold-expert-codec",
                        "BF16",
                    ]
                )
            self.assertEqual(rc, 2)
            self.assertFalse(out_file.exists())
            self.assertIn("0-SSD spill violation", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
