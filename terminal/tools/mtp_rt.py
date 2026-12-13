"""tools/mtp_rt.py - plan v0.3 P6: the MTP draft layer's runtime files, from the packed MTP GGUF.

    python tools/mtp_rt.py --gguf <Strata>/mtp-bf16/mtp-q2_0.gguf --out <Strata>/mtp-bf16/rt
    python tools/mtp_rt.py --gguf <Strata>/mtp-bf16/mtp-q4_0.gguf --out <Strata>/mtp-bf16/rt-q4

Writes
  experts.bin   512 routed experts:
                  * Q2_0 GGUF: the engine's S2 blob layout (`include/strata/kernels/cpu/expert.hpp`), gate/up rows
                    interleaved (2r = gate r, 2r+1 = up r), then down rows; codes plane then fp16 scales plane.
                    Backward-compatible with existing `rt/` packs (no `experts.txt` written).
                  * Native GGUF (Q4_0, IQ4_NL, Q8_0, etc.): raw GGUF blocks in `NativeExpertLayout` order
                    ([gate rows | up rows | down rows] per expert), paired with `experts.txt` so `MtpDrafter`
                    dispatches `native_expert_grouped`.
  experts.txt   written for native expert packs: format, gu_type, d_type, n_expert, n_embd, n_ff, blob_bytes.
  dense.bin     every other tensor: the large projections quantized to Q8_0 (ggml's reference rounding) so the
                engine's multi-column MMVQ can run them; the hyper-connection and router weights kept BF16; the
                RMSNorm weights as F32 with the Gemma "+1" applied (vLLM GemmaRMSNorm scales by 1 + w).
  dense.txt     one line per tensor: name kind rows cols offset bytes   (kind = q8_0 | bf16 | f32)
"""
from __future__ import annotations
import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()

H, FF, NE = 2560, 640, 512
BLOB = 3 * (H * FF * 18 // 64)
Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight",
      "nextn.eh_proj.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
      "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}


def q8_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q8_0_ref over rows of a 2-D float32 array: 32-value blocks, fp16 d = amax / 127."""
    b = x.reshape(-1, 32).astype(np.float32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def dequant_q8_0(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Dequantize raw Q8_0 uint8 bytes to float32 (rows, cols)."""
    b = np.ascontiguousarray(raw).view(np.uint8).reshape(rows * (cols // 32), 34)
    d = b[:, :2].view(np.float16).astype(np.float32)
    q = b[:, 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(rows, cols)


def quant_q4_0(x: np.ndarray) -> bytes:
    """ggml quantize_row_q4_0_ref: 32-value blocks, fp16 d = max_signed / -8, 18 bytes/block."""
    b = x.reshape(-1, 32).astype(np.float32)
    idx = np.argmax(np.abs(b), axis=1)
    amax = b[np.arange(b.shape[0]), idx]
    d = amax / -8.0
    inv = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.floor(b * inv[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(x.astype(np.float32)).view(np.uint32)
    u32 = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return (u32 >> np.uint32(16)).astype(np.uint16).tobytes()


def blob_of(gu: np.ndarray, dn: np.ndarray, h: int = H, ff: int = FF) -> bytes:
    """gu: (2*ff, h//64*18) Q2_0 rows; dn: (h, ff//64*18)."""
    gub = gu.reshape(2 * ff, h // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:ff]
    inter[1::2] = gub[ff:]
    dnb = dn.reshape(h, ff // 64, 18)
    parts = [inter[:, :, 2:].tobytes(), dnb[:, :, 2:].tobytes(), inter[:, :, :2].tobytes(), dnb[:, :, :2].tobytes()]
    out = b"".join(parts)
    exp_blob = 3 * (h * ff * 18 // 64)
    assert len(out) == exp_blob, len(out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts-q4", action="store_true", help="re-quantize routed experts to Q4_0 (~half VRAM)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    arch = r.fields["general.architecture"].contents() if "general.architecture" in r.fields else ""
    is_q4exp = (arch == "qwen4exp")
    tens = {t.name: t for t in r.tensors}

    exp_meta = out / "experts.txt"
    q2_0_id = int(gguf.GGMLQuantizationType.Q2_0)
    q4_0_id = int(gguf.GGMLQuantizationType.Q4_0)
    q8_0_id = int(gguf.GGMLQuantizationType.Q8_0)

    if is_q4exp:
        # Find the MTP blk.<N>. prefix dynamically (prefer the block holding nextn.eh_proj.weight, e.g. blk.40.)
        nextn_keys = [k for k in tens if k.endswith(".nextn.eh_proj.weight")]
        if nextn_keys:
            blk_prefix = nextn_keys[-1][: -len("nextn.eh_proj.weight")]
        else:
            gate_keys = [k for k in tens if k.endswith(".ffn_gate_exps.weight")]
            blk_prefix = gate_keys[-1][: -len("ffn_gate_exps.weight")]
        gt, ut, dt = tens[blk_prefix + "ffn_gate_exps.weight"], tens[blk_prefix + "ffn_up_exps.weight"], tens[blk_prefix + "ffn_down_exps.weight"]
        h, ff, ne = int(gt.shape[0]), int(gt.shape[1]), int(gt.shape[2])
        gu_type, d_type = int(gt.tensor_type), int(dt.tensor_type)
        g_arr, u_arr, d_arr = np.asarray(gt.data), np.asarray(ut.data), np.asarray(dt.data)
        if a.experts_q4 and gu_type == q8_0_id and d_type == q8_0_id:
            gu_type, d_type = q4_0_id, q4_0_id
            gu_row = (h // 32) * 18
            d_row = (ff // 32) * 18
            blob_bytes = 2 * ff * gu_row + h * d_row
            with open(out / "experts.bin", "wb") as f:
                for e in range(ne):
                    part = (quant_q4_0(dequant_q8_0(g_arr[e], ff, h))
                            + quant_q4_0(dequant_q8_0(u_arr[e], ff, h))
                            + quant_q4_0(dequant_q8_0(d_arr[e], h, ff)))
                    assert len(part) == blob_bytes, len(part)
                    f.write(part)
            exp_desc = "native Q4_0/Q4_0 (requant from Q8_0)"
        else:
            gu_enum = gguf.GGMLQuantizationType(gu_type)
            d_enum = gguf.GGMLQuantizationType(d_type)
            gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
            d_blk, d_bsz = gguf.GGML_QUANT_SIZES[d_enum]
            gu_row = (h // gu_blk) * gu_bsz
            d_row = (ff // d_blk) * d_bsz
            blob_bytes = 2 * ff * gu_row + h * d_row
            with open(out / "experts.bin", "wb") as f:
                for e in range(ne):
                    part = (np.ascontiguousarray(g_arr[e]).tobytes()
                            + np.ascontiguousarray(u_arr[e]).tobytes()
                            + np.ascontiguousarray(d_arr[e]).tobytes())
                    assert len(part) == blob_bytes, len(part)
                    f.write(part)
            exp_desc = f"native {gu_enum.name}/{d_enum.name}"
        exp_meta.write_text(
            f"format native\ngu_type {gu_type}\nd_type {d_type}\nn_expert {ne}\nn_embd {h}\nn_ff {ff}\nblob_bytes {blob_bytes}\n",
            encoding="utf-8",
        )
        exp_bytes = ne * blob_bytes
    else:
        gu_t = tens["mtp.layers.0.mlp.experts.gate_up_proj"]
        dn_t = tens["mtp.layers.0.mlp.experts.down_proj"]
        h, ff, ne = int(dn_t.shape[1]), int(gu_t.shape[1]) // 2, int(gu_t.shape[2])
        gu_type, d_type = int(gu_t.tensor_type), int(dn_t.tensor_type)
        gu, dn = np.asarray(gu_t.data), np.asarray(dn_t.data)
        if gu_type == q2_0_id and d_type == q2_0_id:
            gu_row, d_row = (h // 64) * 18, (ff // 64) * 18
            assert gu.shape == (ne, 2 * ff, gu_row) and dn.shape == (ne, h, d_row), (gu.shape, dn.shape)
            with open(out / "experts.bin", "wb") as f:
                for e in range(ne):
                    f.write(blob_of(gu[e], dn[e], h, ff))
            if exp_meta.exists():
                exp_meta.unlink()
            exp_bytes = ne * (3 * (h * ff * 18 // 64))
            exp_desc = "q2_0 (s2)"
        else:
            gu_enum = gguf.GGMLQuantizationType(gu_type)
            d_enum = gguf.GGMLQuantizationType(d_type)
            gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
            d_blk, d_bsz = gguf.GGML_QUANT_SIZES[d_enum]
            gu_row, d_row = (h // gu_blk) * gu_bsz, (ff // d_blk) * d_bsz
            blob_bytes = 2 * ff * gu_row + h * d_row
            with open(out / "experts.bin", "wb") as f:
                for e in range(ne):
                    part = np.ascontiguousarray(gu[e]).tobytes() + np.ascontiguousarray(dn[e]).tobytes()
                    assert len(part) == blob_bytes, len(part)
                    f.write(part)
            exp_meta.write_text(
                f"format native\ngu_type {gu_type}\nd_type {d_type}\nn_expert {ne}\nn_embd {h}\nn_ff {ff}\nblob_bytes {blob_bytes}\n",
                encoding="utf-8",
            )
            exp_bytes = ne * blob_bytes
            exp_desc = f"native {gu_enum.name}/{d_enum.name}"

    Q4EXP_MAP = {
        "nextn.hc_head_norm.weight": "hyper_connection_mixer.hc_norm.weight",
        "nextn.hc_head_down.weight": "hyper_connection_mixer.input_mix_weight_down.weight",
        "nextn.hc_head_up.weight": "hyper_connection_mixer.input_mix_weight_up.weight",
        "nextn.enorm.weight": "pre_fc_norm_embedding.weight",
        "nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
        "hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
        "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
        "hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
        "hc_ffn_up.weight": "mlp_hyper_connection.input_mix_weight_up.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
        "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
    }
    Q4EXP_BF16_F32 = {"mlp.gate.weight", "mlp.shared_expert_gate.weight"}

    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        def emit(out_name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
            nonlocal off
            pad = (-off) % 256
            f.write(b"\0" * pad)
            off += pad
            f.write(raw)
            lines.append(f"{out_name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)

        for name, t in tens.items():
            if "experts." in name or "_exps." in name or name in ("token_embd.weight", "output.weight"):
                continue
            if is_q4exp:
                if not name.startswith(blk_prefix):
                    continue
                short = name[len(blk_prefix):]
            else:
                short = name[len("mtp."):]
                short = short[len("layers.0."):] if short.startswith("layers.0.") else short
            data = np.asarray(t.data)
            tt = int(t.tensor_type)
            bf16_id = int(gguf.GGMLQuantizationType.BF16)
            if is_q4exp and short == "nextn.eh_proj.weight":
                # Split [4096, 2048] along input cols into fc_embedding [2048, 2048] and fc_hidden [2048, 2048] (q8_0)
                cols, rows = int(t.shape[0]), int(t.shape[1])
                half_cols = cols // 2
                if tt == q8_0_id:
                    row_bytes = (cols // 32) * 34
                    half_bytes = (half_cols // 32) * 34
                    u8 = np.ascontiguousarray(data).view(np.uint8).reshape(rows, row_bytes)
                    emit("fc_embedding.weight", "q8_0", rows, half_cols, np.ascontiguousarray(u8[:, :half_bytes]).tobytes())
                    emit("fc_hidden.weight", "q8_0", rows, half_cols, np.ascontiguousarray(u8[:, half_bytes:]).tobytes())
                else:
                    f32 = gguf.quants.dequantize(data, t.tensor_type).astype(np.float32).reshape(rows, cols)
                    emit("fc_embedding.weight", "q8_0", rows, half_cols, q8_0(np.ascontiguousarray(f32[:, :half_cols])))
                    emit("fc_hidden.weight", "q8_0", rows, half_cols, q8_0(np.ascontiguousarray(f32[:, half_cols:])))
                continue
            if is_q4exp and short in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
                # Split [8192, lr+hc] into down [lr, 8192] and inject [hc, 8192] as bf16
                cols, rows = int(t.shape[0]), int(t.shape[1])
                hc = int(r.fields["qwen4exp.hyper_connection.count"].contents()) if "qwen4exp.hyper_connection.count" in r.fields else 4
                lr = rows - hc
                if tt == q8_0_id:
                    f32 = dequant_q8_0(data, rows, cols)
                elif tt == 0:
                    f32 = data.astype(np.float32).reshape(rows, cols)
                else:
                    f32 = gguf.quants.dequantize(data, t.tensor_type).astype(np.float32).reshape(rows, cols)
                pref = "attn_hyper_connection" if short.startswith("hc_attn") else "mlp_hyper_connection"
                emit(f"{pref}.input_mix_weight_down.weight", "bf16", lr, cols, f32_to_bf16_bytes(f32[:lr]))
                emit(f"{pref}.block_inject_weight.weight", "bf16", hc, cols, f32_to_bf16_bytes(f32[lr:]))
                continue
            if is_q4exp:
                if short not in Q4EXP_MAP:
                    continue
                short = Q4EXP_MAP[short]
            if tt == 0:        # F32: apply Gemma +1.0 ONLY for non-qwen4exp (qwen4exp already folded +1)
                arr = data.astype(np.float32) if is_q4exp else (data.astype(np.float32) + 1.0)
                if arr.ndim == 2:
                    rows, cols = int(arr.shape[0]), int(arr.shape[1])
                else:
                    rows, cols = 1, int(arr.size)
                if is_q4exp and short in Q4EXP_BF16_F32:
                    raw, kind = f32_to_bf16_bytes(arr), "bf16"
                else:
                    raw, kind = arr.tobytes(), "f32"
            elif tt == q8_0_id:
                cols, rows = int(t.shape[0]), (int(t.shape[1]) if len(t.shape) > 1 else 1)
                if short in Q8:
                    raw, kind = np.ascontiguousarray(data).tobytes(), "q8_0"
                else:
                    f32 = dequant_q8_0(data, rows, cols)
                    raw, kind = f32_to_bf16_bytes(f32), "bf16"
            elif tt == bf16_id:  # BF16
                u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
                u16 = u16.reshape(data.shape[0], -1)
                rows, cols = u16.shape
                if short in Q8:
                    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = u16.tobytes(), "bf16"
            else:              # Quantized GGML dense tensor (e.g. Q4_K in in-file blk.40)
                cols, rows = int(t.shape[0]), (int(t.shape[1]) if len(t.shape) > 1 else 1)
                f32 = gguf.quants.dequantize(data, t.tensor_type).astype(np.float32).reshape(rows, cols)
                if short in Q8:
                    raw, kind = q8_0(f32), "q8_0"
                else:
                    raw, kind = f32_to_bf16_bytes(f32), "bf16"
            emit(short, kind, rows, cols, raw)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"experts.bin {exp_bytes} B [{exp_desc}], dense.bin {off} B, {len(lines)} tensors -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
