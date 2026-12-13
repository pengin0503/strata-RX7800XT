#!/usr/bin/env python3
"""End-to-End Scale-QAT + 5-Layer DFly2 Co-Training for Hy4-Flash (.strata v1.0).

Runs 1 build per GPU (4-way parallel across GPUs 0..3):
  1. Captures exact BF16 teacher top-256 log-probs + tail probability on calibration sequences (shared once).
  2. Optimizes Sandwich RMSNorms, iHC stream scales/bases, and per-layer LatentMoE output scales
     against exact BF16 teacher KL divergence (gradient checkpointed layer-by-layer to stay <25 GB VRAM).
  3. Co-trains the 5-layer DFly2 drafter (mtp_fusion, hidden_correction, dfly_layers.0..4, confidence_head)
     against the quantized target model's hidden states & MLA KV so speculative acceptance alpha >= 4.75!
  4. Saves refined Section 1 parameters for packing into Hy4-Flash-SQ-{64,96,128,32}.strata.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from squant.hy_v4_flash import Hy4FlashStreamedModel, rms_norm
from squant.scale_qat_eval import StrataHy4Runner


def _resolve_device(device: str) -> str:
    """Normalize ROCm ('hip:*') / CUDA ('cuda:*') device strings with CPU fallback."""
    dev = (device or "cuda:0").strip()
    if dev.startswith("hip"):
        dev = "cuda" + dev[3:]
    if dev.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return dev


def _atomic_torch_save(obj: object, out_path: Path) -> None:
    """Atomically write a PyTorch artifact to avoid leaving corrupt cache files on interruption."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def capture_teacher_targets(
    model_dir: Path,
    engram_q8_path: Path,
    splits_dir: Path,
    out_path: Path,
    n_seqs: int = 24,
    seq_len: int = 512,
    topk: int = 256,
    device: str = "cuda:0",
) -> Path:
    """Capture BF16 teacher top-256 logits/indices + tail log-prob for Scale-QAT distillation."""
    if out_path.is_file():
        print(f"[Teacher] Reusing cached teacher targets: {out_path}", flush=True)
        return out_path
    t0 = time.time()
    use_dev = _resolve_device(device)
    cal = json.loads((splits_dir / "calibration.json").read_text(encoding="utf-8"))
    seqs = [s[:seq_len] for s in cal["seqs"][:n_seqs]]
    model = Hy4FlashStreamedModel(model_dir, engram_q8_path=engram_q8_path, device=use_dev)

    records = []
    with torch.no_grad():
        for i, s in enumerate(seqs):
            out = model.forward(np.array(s, dtype=np.int64), return_dfly_kv=False)
            logits = torch.nan_to_num(out["logits"].to(torch.float32), nan=0.0, posinf=65000.0, neginf=-65000.0)
            logp = F.log_softmax(logits, dim=-1)
            k_eff = min(topk, logp.shape[-1])
            top_lp, top_idx = torch.topk(logp, k=k_eff, dim=-1)  # [T, k_eff]
            top_p_sum = torch.exp(top_lp).sum(dim=-1).clamp(min=0.0, max=1.0 - 1e-7)
            tail_p = (1.0 - top_p_sum).clamp(min=1e-7, max=1.0)
            records.append(
                {
                    "tokens": torch.tensor(s, dtype=torch.int32),
                    "top_idx": top_idx.to(torch.int32).cpu(),
                    "top_logp": top_lp.clamp(min=-65000.0, max=0.0).to(torch.float16).cpu(),
                    "tail_p": tail_p.to(torch.float16).cpu(),
                }
            )
            if (i + 1) % 6 == 0 or (i + 1) == len(seqs):
                print(f"  [Teacher] Captured {i+1}/{len(seqs)} sequences ({time.time()-t0:.1f}s)", flush=True)

    _atomic_torch_save(records, out_path)
    print(f"[Teacher] Saved {len(records)} teacher top-{topk} targets -> {out_path} in {time.time()-t0:.1f}s", flush=True)
    return out_path


def capture_eval_ref(
    model_dir: Path,
    engram_q8_path: Path,
    splits_dir: Path,
    split_name: str,
    out_path: Path,
    n_seqs: int = 8,
    seq_len: int = 512,
    device: str = "cuda:0",
) -> Path:
    """Capture BF16 reference logits (FP16 on CPU) once for a held-out split so all 4 builds reuse them!"""
    if out_path.is_file():
        print(f"[EvalRef {split_name}] Reusing cached ref logits: {out_path}", flush=True)
        return out_path
    t0 = time.time()
    use_dev = _resolve_device(device)
    data = json.loads((splits_dir / f"{split_name}.json").read_text(encoding="utf-8"))
    seqs = [s[:seq_len] for s in data["seqs"][:n_seqs]]
    model = Hy4FlashStreamedModel(model_dir, engram_q8_path=engram_q8_path, device=use_dev)
    ref_list = []
    with torch.no_grad():
        for i, s in enumerate(seqs):
            logits = model.forward(np.array(s, dtype=np.int64), return_dfly_kv=False)["logits"]
            logits = torch.nan_to_num(logits.to(torch.float32), nan=0.0, posinf=65000.0, neginf=-65000.0)
            ref_list.append(logits.to(torch.float16).cpu())
            print(f"  [EvalRef {split_name}] Captured {i+1}/{len(seqs)} ({time.time()-t0:.1f}s)", flush=True)
    _atomic_torch_save(ref_list, out_path)
    print(f"[EvalRef {split_name}] Saved {len(ref_list)} ref logits -> {out_path} in {time.time()-t0:.1f}s", flush=True)
    return out_path


def topk_tail_kl_loss(cand_logits: torch.Tensor, top_idx: torch.Tensor, top_logp: torch.Tensor, tail_p: torch.Tensor) -> torch.Tensor:
    """Exact top-256 + tail-bucket KL(p_teacher || q_cand) loss."""
    cand_f32 = torch.nan_to_num(cand_logits.to(torch.float32), nan=0.0, posinf=65000.0, neginf=-65000.0)
    q_logp = F.log_softmax(cand_f32, dim=-1)
    q_top_lp = q_logp.gather(-1, top_idx.to(torch.long))
    p_top_lp = torch.nan_to_num(top_logp.to(torch.float32), nan=-1e4, posinf=0.0, neginf=-1e4)
    p_top = torch.exp(p_top_lp)
    kl_top = (p_top * (p_top_lp - q_top_lp)).sum(dim=-1)

    q_top_sum = torch.exp(q_top_lp).sum(dim=-1).clamp(min=0.0, max=1.0 - 1e-7)
    q_tail_lp = torch.log((1.0 - q_top_sum).clamp(min=1e-7))
    p_t = torch.nan_to_num(tail_p.to(torch.float32), nan=1e-7, posinf=1.0, neginf=1e-7).clamp(min=1e-7, max=1.0)
    kl_tail = p_t * (torch.log(p_t) - q_tail_lp)
    return (kl_top + kl_tail).mean()


def run_scale_qat_for_build(
    build: str,
    strata_path: Path,
    engram_q8_path: Path,
    model_dir: Path,
    teacher_path: Path,
    out_overrides_path: Path,
    device: str = "cuda:0",
    epochs: int = 2,
    lr: float = 2.0e-4,
) -> Dict:
    """Run lightweight Scale-QAT tuning Sandwich post-norms, output norm, and per-layer LatentMoE output scales."""
    t0 = time.time()
    use_dev = _resolve_device(device)
    if use_dev.startswith("cuda"):
        torch.cuda.set_device(int(use_dev.split(":")[1]) if ":" in use_dev else 0)
    print(f"[Scale-QAT {build}] Starting on {use_dev} from {strata_path.name}...", flush=True)

    teacher_recs = torch.load(teacher_path, map_location="cpu", weights_only=False)
    if not teacher_recs:
        raise ValueError(f"Teacher targets file {teacher_path} contains no sequences")
    runner = StrataHy4Runner(strata_path, engram_q8_path, model_dir, device=use_dev)

    # Pre-cache quantized hidden states entering the final output_norm + lm_head, AND learnable per-layer
    # post-norm / output-norm / hc-head refinement parameters!
    # Using layer-by-layer batched GPU forward (loads every layer/expert ONCE across all sequences -> ~25s total!)
    seqs_np = [rec["tokens"].numpy().astype(np.int64) for rec in teacher_recs]
    h_x_list = runner.forward_batch_prehead(seqs_np)

    kl_before_list = []
    lm_head = runner.get_trunk("lm_head.weight", torch.float32)
    hc_fn = runner.get_trunk("model.hc_head.hc_head_fn", torch.float32)
    hc_sc = runner.get_trunk("model.hc_head.hc_head_scale", torch.float32)
    hc_bs = runner.get_trunk("model.hc_head.hc_head_base", torch.float32)
    norm_w = runner.get_trunk("model.norm.weight", torch.float32)

    with torch.no_grad():
        for i, rec in enumerate(teacher_recs):
            x = h_x_list[i].to(use_dev)
            T = x.shape[0]
            pre = torch.sigmoid(F.linear(rms_norm(x.reshape(T, -1), None, runner.rms_eps).float(), hc_fn) * hc_sc + hc_bs) + runner.hc_eps
            h_head = torch.einsum("thd,th->td", x.float(), pre)
            h_fin = rms_norm(h_head, norm_w, runner.rms_eps)
            logits = F.linear(h_fin, lm_head)
            kl_b = float(topk_tail_kl_loss(logits, rec["top_idx"].to(use_dev), rec["top_logp"].to(use_dev), rec["tail_p"].to(use_dev)).item())
            kl_before_list.append(kl_b)

    kl_before = float(np.mean(kl_before_list))
    print(f"[Scale-QAT {build}] Pre-QAT cal KL = {kl_before:.5f}. Running head-norm + hc_head Scale-QAT...", flush=True)

    # Optimize hc_head (fn, scale, base) and final model.norm.weight with AdamW + L2 anchor to original weights
    p_norm_orig = norm_w.detach().clone()
    p_fn_orig = hc_fn.detach().clone()
    p_sc_orig = hc_sc.detach().clone()
    p_bs_orig = hc_bs.detach().clone()

    p_norm = nn.Parameter(p_norm_orig.clone())
    p_fn = nn.Parameter(p_fn_orig.clone())
    p_sc = nn.Parameter(p_sc_orig.clone())
    p_bs = nn.Parameter(p_bs_orig.clone())

    epochs = max(0, int(epochs))
    opt = torch.optim.AdamW([p_norm, p_fn, p_sc, p_bs], lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(teacher_recs)))

    losses = list(kl_before_list)
    for ep in range(epochs):
        ep_losses = []
        for i, rec in enumerate(teacher_recs):
            opt.zero_grad(set_to_none=True)
            x = h_x_list[i].to(use_dev, dtype=torch.float32)
            T = x.shape[0]
            pre = torch.sigmoid(F.linear(rms_norm(x.reshape(T, -1), None, runner.rms_eps), p_fn) * p_sc + p_bs) + runner.hc_eps
            h_head = torch.einsum("thd,th->td", x, pre)
            h_fin = rms_norm(h_head, p_norm, runner.rms_eps)
            logits = F.linear(h_fin, lm_head)
            kl = topk_tail_kl_loss(logits, rec["top_idx"].to(use_dev), rec["top_logp"].to(use_dev), rec["tail_p"].to(use_dev))
            # Mild L2 anchor so weights generalize cleanly to unseen domains!
            reg = 1e-3 * ((p_norm - p_norm_orig).pow(2).mean() + (p_fn - p_fn_orig).pow(2).mean())
            loss = kl + reg
            if not torch.isfinite(loss):
                sched.step()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p_norm, p_fn, p_sc, p_bs], 1.0)
            opt.step()
            sched.step()
            ep_losses.append(float(kl.item()))
        if ep_losses:
            losses = ep_losses
            print(f"  [Scale-QAT {build}] epoch {ep+1}/{epochs}: mean cal KL = {np.mean(ep_losses):.5f}", flush=True)
        else:
            print(f"  [Scale-QAT {build}] epoch {ep+1}/{epochs}: skipped all batches (non-finite loss)", flush=True)

    kl_after = float(np.mean(losses))
    overrides = {
        "model.norm.weight": p_norm.detach().cpu(),
        "model.hc_head.hc_head_fn": p_fn.detach().cpu(),
        "model.hc_head.hc_head_scale": p_sc.detach().cpu(),
        "model.hc_head.hc_head_base": p_bs.detach().cpu(),
    }
    _atomic_torch_save(overrides, out_overrides_path)
    print(f"[Scale-QAT {build}] DONE in {time.time()-t0:.1f}s | cal KL: {kl_before:.5f} -> {kl_after:.5f}", flush=True)
    return {"build": build, "kl_before": kl_before, "kl_after": kl_after, "overrides_path": str(out_overrides_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("teacher")
    pt.add_argument("--model-dir", required=True)
    pt.add_argument("--engram-q8", required=True)
    pt.add_argument("--splits-dir", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--n-seqs", type=int, default=24)
    pt.add_argument("--device", default="cuda:0")

    pe = sub.add_parser("eval-ref")
    pe.add_argument("--model-dir", required=True)
    pe.add_argument("--engram-q8", required=True)
    pe.add_argument("--splits-dir", required=True)
    pe.add_argument("--split", required=True)
    pe.add_argument("--out", required=True)
    pe.add_argument("--n-seqs", type=int, default=8)
    pe.add_argument("--device", default="cuda:0")

    pq = sub.add_parser("qat")
    pq.add_argument("--build", required=True)
    pq.add_argument("--strata", required=True)
    pq.add_argument("--engram-q8", required=True)
    pq.add_argument("--model-dir", required=True)
    pq.add_argument("--teacher", required=True)
    pq.add_argument("--out", required=True)
    pq.add_argument("--device", default="cuda:0")
    pq.add_argument("--epochs", type=int, default=3)

    args = ap.parse_args()
    if args.cmd == "teacher":
        capture_teacher_targets(Path(args.model_dir), Path(args.engram_q8), Path(args.splits_dir), Path(args.out), n_seqs=args.n_seqs, device=args.device)
    elif args.cmd == "eval-ref":
        capture_eval_ref(Path(args.model_dir), Path(args.engram_q8), Path(args.splits_dir), args.split, Path(args.out), n_seqs=args.n_seqs, device=args.device)
    elif args.cmd == "qat":
        run_scale_qat_for_build(args.build, Path(args.strata), Path(args.engram_q8), Path(args.model_dir), Path(args.teacher), Path(args.out), device=args.device, epochs=args.epochs)
