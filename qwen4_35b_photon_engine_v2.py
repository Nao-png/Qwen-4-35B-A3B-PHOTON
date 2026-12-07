#!/usr/bin/env python3
"""
Qwen4-35B-A3B 専用 最新 Kozuchi PHOTON 高速・省メモリ統合推論エンジン v3
(qwen4_35b_photon_engine.py)

v3 統合最適化 (4大ボトルネックをすべて解消):
  1. Group-First BMM INT4 Linear (`UniversalInt4Linear`) & Fused Top-K オンザフライ INT4 MoE (`UniversalInt4MoE`):
     - transformers 5.26.0 `Qwen4MoeTextExperts` の 3D `nn.Parameter` (`gate_up_proj [E, 2I, H]`, `down_proj [E, H, I]`) を
       Group-First INT4 (4.25 bpw, BF16比 3.76x 圧縮) へ変換 (`lm_head` / `gate` / `router` は高精度保護)
     - デコード時 (T=1) は Top-8/256 のみ単一 gather + ゼロループ Fused BMM + FP32 Zero-Point Fold で展開 (展開量 1/32)
     - プリフィル時 (T>1) は Token-Sorted Unique-Expert Dispatch + チャンク一括 Fused BMM
  2. ゼロ同期・完全ベクトル化 Modern Hopfield 階層 KV キャッシュ (`VectorizedQwen4HopfieldCache`):
     - `.tolist()` / `torch.nonzero()` / `torch.tensor()` / `for h` ループ / `torch.stack` を完全撤廃
     - 固定長リングバッファ + KV/Meta パッキング + ロジット空間のみの単一 Softmax + `baddbmm_` 融合
     - Copy-on-Flush 型 O(1) `snapshot()` / `rollback()` + 複数トークン厳密因果検証 (`append_and_readout_multi`)
  3. 32GB DRAM ゼロOOM ストリーミングローダー (`StreamingSafetensorsQwen4Loader`) & PLE L1 LRU ホットキャッシュ:
     - `meta` デバイス骨格生成 -> `safe_open` シャード単位順次読込 & 即解放 (`malloc_trim(0)`)
     - 512分割 `ngram_embedding.shard_*.weight` を RAM 結合せず直接 NVMe SSD mmap へ書込 (BF16 / FP8 両対応)
     - `MmapPLENgramEmbedding` 前面の 65,536行 L1 LRU DRAM キャッシュ + 0-byte ダミー `weight` 互換
  4. 非CUDA GPU 向け Gated DeltaNet 高速化 (`fast_gated_delta_rule_non_cuda`) & Lossless 投機的デコード:
     - GEMV (`torch.matmul`) + in-place 更新 (`mul_` / `addcmul_`) で非CUDA環境 (MPS/XPU/ROCm/DirectML/CPU) の GDN を高速化
     - `DynamicCache.activate_past_recording()` / `crop()` + Hopfield `rollback()` 連動の 100% Lossless 投機的検証
       (`PromptNgramDraftProposer` + `Qwen4MTPDraftProposer` フック)

使い方:
  # 1. 32GB DRAM マシンでゼロOOM ストリーミングロード + 全最適化 + 投機的デコード
  python qwen4_35b_photon_engine.py --model Qwen/Qwen4-35B-A3B --device auto --low_ram_32gb --speculative --mode chat

  # 2. ローカル safetensors チェックポイント (BF16 / FP8) からベンチマーク実行
  python qwen4_35b_photon_engine.py --model /path/to/Qwen4-35B-A3B-FP8 --low_ram_32gb --ple_cache_rows 65536 --speculative --mode benchmark

  # 3. 実物 transformers 5.26.0 Qwen4Moe 統合セルフテスト (4最適化すべての厳密一致 & 性能検証)
  python qwen4_35b_photon_engine.py --self_test_mini_qwen4 --low_ram_32gb

  # 4. MmapPLENgramEmbedding L1 LRU キャッシュ実測ベンチマーク
  python qwen4_35b_photon_engine.py --benchmark_ple_cache --offload_dir ./ple_bench_tmp
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import ctypes
import gc
import inspect
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextExperts,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextNGramEmbedding,
    Qwen4MoeTextRMSNorm,
    Qwen4MoeTextRotaryEmbedding,
    _build_layer_multipliers,
    apply_rotary_pos_emb,
    causal_conv1d_forward,
    l2norm,
    torch_chunk_gated_delta_rule,
)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    from qwen4_35b_photon_converter import (
        Qwen4PhotonConfig,
        modern_hopfield_compress_block,
    )
except ImportError:
    @dataclass
    class Qwen4PhotonConfig:
        sink_tokens: int = 8
        recent_window: int = 64
        leaf_block_size: int = 16
        l1_atoms: int = 2
        l2_group_blocks: int = 4
        l2_atoms: int = 2
        hopfield_iters: int = 3
        default_beta: float = 2.0
        router_open_l2_ratio: float = 0.25
        router_open_leaf_blocks: int = 8
        open_to_leaf: bool = True
        router_radius_gamma: float = 0.05
        layer_betas: Optional[Dict[str, float]] = None

    @torch.no_grad()
    def modern_hopfield_compress_block(
        k: torch.Tensor,
        v: torch.Tensor,
        w_in: Optional[torch.Tensor],
        num_atoms: int,
        beta: float = 2.0,
        num_iters: int = 3,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_kv, n, d = k.shape
        device = k.device
        kf = k.float()
        vf = v.float()
        wf = torch.ones((h_kv, n), dtype=torch.float32, device=device) if w_in is None else w_in.float().clamp_min(1e-6)
        if n <= num_atoms:
            pad = num_atoms - n
            if pad > 0:
                kf = torch.cat([kf, torch.zeros((h_kv, pad, d), device=device)], dim=1)
                vf = torch.cat([vf, torch.zeros((h_kv, pad, d), device=device)], dim=1)
                wf = torch.cat([wf, torch.full((h_kv, pad), 1e-6, device=device)], dim=1)
            return kf.to(k.dtype), vf.to(v.dtype), wf, torch.zeros((h_kv, num_atoms), device=device)
        seed_idx = torch.linspace(0, n - 1, steps=num_atoms, device=device).round().long()
        z = kf[:, seed_idx, :].clone()
        inv_sqrt_d = 1.0 / math.sqrt(d)
        log_w = torch.log(wf).unsqueeze(1)
        for _ in range(num_iters):
            sim = torch.bmm(z, kf.transpose(1, 2)) * (beta * inv_sqrt_d) + log_w
            p = F.softmax(sim, dim=-1)
            z = torch.bmm(p, kf)
        assign_logits = torch.bmm(kf, z.transpose(1, 2)) * (beta * inv_sqrt_d)
        r = F.softmax(assign_logits, dim=-1)
        w_assign = wf.unsqueeze(-1) * r
        w_atom = w_assign.sum(dim=1).clamp_min(1e-6)
        wt = w_assign.transpose(1, 2)
        k_atom = torch.bmm(wt, kf) / w_atom.unsqueeze(-1)
        v_atom = torch.bmm(wt, vf) / w_atom.unsqueeze(-1)
        dists = torch.cdist(k_atom, kf, p=2)
        hard_owner = assign_logits.argmax(dim=-1)
        owner_mask = F.one_hot(hard_owner, num_classes=num_atoms).transpose(1, 2).bool()
        radius = dists.masked_fill(~owner_mask, 0.0).amax(dim=-1)
        return k_atom.to(k.dtype), v_atom.to(v.dtype), w_atom, radius


@torch.no_grad()
def modern_hopfield_compress_block_needle_aware(
    k: torch.Tensor,
    v: torch.Tensor,
    w_in: Optional[torch.Tensor],
    num_atoms: int,
    beta: float = 12.0,
    num_iters: int = 3,
    nope_start_dim: int = 64,
    use_hard_anchor: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Needle-in-a-Haystack 再現率を大幅に高める PHOTON 階層圧縮:
      1. Hard-Anchor Atom (num_atoms >= 2):
         ブロック内で NoPE 次元平均から最も離れた特異トークン (固有ID・数値等) 1個を
         平均化せず生コピー保持し、残りを鋭い Hopfield 要約アトムへ圧縮する。
      2. NoPE 類似度ルーティング (0 < nope_start_dim < d):
         RoPE 適用済み先頭 64 次元の位相打ち消しを避け、位置非依存の NoPE 192 次元で
         クラスタ割当・類似度を計算する。
    """
    h_kv, n, d = k.shape
    device = k.device
    kf = k.float()
    vf = v.float()
    wf = torch.ones((h_kv, n), dtype=torch.float32, device=device) if w_in is None else w_in.float().clamp_min(1e-6)

    if n <= num_atoms:
        pad = num_atoms - n
        if pad > 0:
            kf = torch.cat([kf, torch.zeros((h_kv, pad, d), device=device)], dim=1)
            vf = torch.cat([vf, torch.zeros((h_kv, pad, d), device=device)], dim=1)
            wf = torch.cat([wf, torch.full((h_kv, pad), 1e-6, device=device)], dim=1)
        return kf.to(k.dtype), vf.to(v.dtype), wf, torch.zeros((h_kv, num_atoms), device=device)

    use_nope = 0 < nope_start_dim < d
    kf_sim = kf[..., nope_start_dim:] if use_nope else kf
    d_sim = kf_sim.shape[-1]
    inv_sqrt_d = 1.0 / math.sqrt(d_sim)

    if use_hard_anchor and num_atoms >= 2:
        # 1) ブロック内で最も特異なトークン (NoPE 平均からの最大 L2 偏差) を Hard-Anchor として生保持
        w_norm = wf / wf.sum(dim=1, keepdim=True).clamp_min(1e-6)
        k_mean = (w_norm.unsqueeze(-1) * kf_sim).sum(dim=1, keepdim=True)
        salience = (kf_sim - k_mean).pow(2).sum(dim=-1)  # (h_kv, n)
        anchor_idx = salience.argmax(dim=-1)  # (h_kv,)

        gather_d = anchor_idx.view(h_kv, 1, 1).expand(h_kv, 1, d)
        k_anc = torch.gather(kf, 1, gather_d)
        v_anc = torch.gather(vf, 1, gather_d)
        w_anc = torch.gather(wf, 1, anchor_idx.view(h_kv, 1))
        r_anc = torch.zeros((h_kv, 1), dtype=torch.float32, device=device)

        # 2) 残りトークンを (num_atoms - 1) 個の Hopfield 要約アトムへ圧縮
        rem_mask = torch.ones((h_kv, n), dtype=torch.bool, device=device)
        rem_mask.scatter_(1, anchor_idx.unsqueeze(1), False)
        rem_wf = wf * rem_mask.float()
        rem_atoms = num_atoms - 1

        if rem_atoms == 1:
            w_rem = rem_wf.sum(dim=1, keepdim=True).clamp_min(1e-6)
            wt_rem = (rem_wf / w_rem).unsqueeze(-1)
            k_rem = (wt_rem * kf).sum(dim=1, keepdim=True)
            v_rem = (wt_rem * vf).sum(dim=1, keepdim=True)
            k_rem_sim = k_rem[..., nope_start_dim:] if use_nope else k_rem
            dists = torch.cdist(k_rem_sim, kf_sim, p=2).squeeze(1)
            r_rem = dists.masked_fill(~rem_mask, 0.0).amax(dim=-1, keepdim=True)
        else:
            # 残りトークンに対して NoPE 空間で反復 Hopfield 圧縮
            rem_wf_safe = rem_wf.clamp_min(1e-12)
            seed_idx = torch.linspace(0, n - 1, steps=rem_atoms, device=device).round().long()
            z = kf_sim[:, seed_idx, :].clone()
            log_w = torch.log(rem_wf_safe).unsqueeze(1).masked_fill(~rem_mask.unsqueeze(1), float("-inf"))
            for _ in range(num_iters):
                sim = torch.bmm(z, kf_sim.transpose(1, 2)) * (beta * inv_sqrt_d) + log_w
                p = F.softmax(sim, dim=-1)
                z = torch.bmm(p, kf_sim)
            assign_logits = torch.bmm(kf_sim, z.transpose(1, 2)) * (beta * inv_sqrt_d)
            r = F.softmax(assign_logits, dim=-1)
            w_assign = rem_wf.unsqueeze(-1) * r
            w_rem = w_assign.sum(dim=1).clamp_min(1e-6)
            wt = w_assign.transpose(1, 2)
            k_rem = torch.bmm(wt, kf) / w_rem.unsqueeze(-1)
            v_rem = torch.bmm(wt, vf) / w_rem.unsqueeze(-1)
            k_rem_sim = k_rem[..., nope_start_dim:] if use_nope else k_rem
            dists = torch.cdist(k_rem_sim, kf_sim, p=2)
            hard_owner = assign_logits.argmax(dim=-1)
            owner_mask = F.one_hot(hard_owner, num_classes=rem_atoms).transpose(1, 2).bool() & rem_mask.unsqueeze(1)
            r_rem = dists.masked_fill(~owner_mask, 0.0).amax(dim=-1)

        k_out = torch.cat([k_anc, k_rem], dim=1)
        v_out = torch.cat([v_anc, v_rem], dim=1)
        w_out = torch.cat([w_anc, w_rem], dim=1)
        r_out = torch.cat([r_anc, r_rem], dim=1)
        return k_out.to(k.dtype), v_out.to(v.dtype), w_out, r_out

    # Hard-Anchor 無効時の通常 NoPE 空間 Hopfield 圧縮
    seed_idx = torch.linspace(0, n - 1, steps=num_atoms, device=device).round().long()
    z = kf_sim[:, seed_idx, :].clone()
    log_w = torch.log(wf).unsqueeze(1)
    for _ in range(num_iters):
        sim = torch.bmm(z, kf_sim.transpose(1, 2)) * (beta * inv_sqrt_d) + log_w
        p = F.softmax(sim, dim=-1)
        z = torch.bmm(p, kf_sim)
    assign_logits = torch.bmm(kf_sim, z.transpose(1, 2)) * (beta * inv_sqrt_d)
    r = F.softmax(assign_logits, dim=-1)
    w_assign = wf.unsqueeze(-1) * r
    w_atom = w_assign.sum(dim=1).clamp_min(1e-6)
    wt = w_assign.transpose(1, 2)
    k_atom = torch.bmm(wt, kf) / w_atom.unsqueeze(-1)
    v_atom = torch.bmm(wt, vf) / w_atom.unsqueeze(-1)
    k_atom_sim = k_atom[..., nope_start_dim:] if use_nope else k_atom
    dists = torch.cdist(k_atom_sim, kf_sim, p=2)
    hard_owner = assign_logits.argmax(dim=-1)
    owner_mask = F.one_hot(hard_owner, num_classes=num_atoms).transpose(1, 2).bool()
    radius = dists.masked_fill(~owner_mask, 0.0).amax(dim=-1)
    return k_atom.to(k.dtype), v_atom.to(v.dtype), w_atom, radius


# ---------------------------------------------------------------------------
# 0. システムメモリ管理ヘルパー (Linux RSS計測 & glibc malloc_trim)
# ---------------------------------------------------------------------------

def _malloc_trim() -> None:
    """glibc ヒープの解放済みページを OS へ即返却し、32GB DRAM 環境での RSS 膨張を抑える。"""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def get_process_rss_mib() -> Tuple[float, float]:
    """(現在の RSS MiB, プロセスピーク HWM/WorkingSet MiB) を返す (Linux / Windows / macOS 対応)。"""
    cur_kb = 0
    hwm_kb = 0
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        cur_kb = int(line.split()[1])
                    elif line.startswith("VmHWM:"):
                        hwm_kb = int(line.split()[1])
            return cur_kb / 1024.0, hwm_kb / 1024.0
        except Exception:
            pass
    try:
        import psutil  # type: ignore
        mi = psutil.Process(os.getpid()).memory_info()
        cur_mib = mi.rss / (1024.0 ** 2)
        peak_bytes = getattr(mi, "peak_wset", mi.rss)
        return cur_mib, peak_bytes / (1024.0 ** 2)
    except Exception:
        return 0.0, 0.0


# ---------------------------------------------------------------------------
# 1. マルチGPUバックエンド自動検出 (CUDA / ROCm / MPS / XPU / DirectML / CPU)
# ---------------------------------------------------------------------------

def resolve_device_and_dtype(device_arg: str = "auto", dtype_arg: str = "auto") -> Tuple[torch.device, str, torch.dtype]:
    """
    CUDA 以外の GPU (Apple MPS, Intel XPU, AMD ROCm, Windows DirectML) を統一的に解決する。
    Returns: (torch.device, backend_label, recommended_dtype)
    """
    req = device_arg.lower()

    if req in ("auto", "cuda", "rocm") and torch.cuda.is_available():
        is_rocm = getattr(torch.version, "hip", None) is not None
        label = "rocm" if is_rocm else "cuda"
        if req == "auto" or req == label or (req == "cuda" and is_rocm):
            dt = torch.bfloat16 if (dtype_arg == "auto" and torch.cuda.is_bf16_supported()) else (
                torch.float16 if dtype_arg == "float16" else torch.bfloat16
            )
            return torch.device("cuda:0"), label, dt

    if req in ("auto", "xpu") and hasattr(torch, "xpu") and torch.xpu.is_available():
        dt = torch.float16 if dtype_arg == "float16" else torch.bfloat16
        return torch.device("xpu:0"), "xpu", dt

    if req in ("auto", "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dt = torch.bfloat16 if dtype_arg == "bfloat16" else torch.float16
        return torch.device("mps"), "mps", dt

    if req in ("auto", "directml", "dml"):
        try:
            import torch_directml  # type: ignore
            dml_dev = torch_directml.device()
            dt = torch.float16 if dtype_arg != "bfloat16" else torch.bfloat16
            return dml_dev, "directml", dt
        except ImportError:
            if req in ("directml", "dml"):
                raise RuntimeError("DirectML を使用するには `pip install torch-directml` が必要です。")

    dt = torch.float16 if dtype_arg == "float16" else torch.bfloat16
    return torch.device("cpu"), "cpu", dt


# ---------------------------------------------------------------------------
# 2. Group-First BMM INT4 量子化 (UniversalInt4Linear & Fused Top-K UniversalInt4MoE)
# ---------------------------------------------------------------------------

@torch.no_grad()
def dequantize_fp8_tensor(weight: torch.Tensor, scale_inv: Optional[torch.Tensor]) -> torch.Tensor:
    """
    Qwen4-35B-A3B-FP8 の float8_e4m3fn 重みを 128x128 ブロックまたはテンソル単位 scale_inv で復元する。
    """
    if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        return weight
    wf = weight.float()
    if scale_inv is None:
        return wf
    sc = scale_inv.float()
    if sc.numel() == 1:
        return wf * sc
    if wf.ndim == 2 and sc.ndim == 2:
        m, n = wf.shape
        bm = math.ceil(m / sc.shape[0])
        bn = math.ceil(n / sc.shape[1])
        sc_exp = sc.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[:m, :n]
        return wf * sc_exp
    if wf.ndim == 3 and sc.ndim == 3:
        e, m, n = wf.shape
        bm = math.ceil(m / sc.shape[1])
        bn = math.ceil(n / sc.shape[2])
        sc_exp = sc.repeat_interleave(bm, dim=1).repeat_interleave(bn, dim=2)[:, :m, :n]
        return wf * sc_exp
    return wf * sc


@torch.no_grad()
def _pack_2d_group_first_int4(
    weight: torch.Tensor,
    group_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    2D 重み (out_features, in_features) を Group-First レイアウトの対称 INT4 へ量子化パックする。
      - qweight: (ng, out_features, group_size // 2), uint8
      - scales : (ng, out_features, 1), float16
    """
    out_f, in_f = weight.shape
    k_pad = ((in_f + group_size - 1) // group_size) * group_size
    ng = k_pad // group_size
    half = group_size // 2

    w = weight.detach().float()
    if k_pad != in_f:
        w = F.pad(w, (0, k_pad - in_f))
    wg = w.view(out_f, ng, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    sc = (amax / 7.0).clamp_min(1e-8)
    q = (torch.round(wg / sc).clamp_(-8, 7) + 8).to(torch.uint8)
    packed = ((q[..., half:] << 4) | q[..., :half]).permute(1, 0, 2).contiguous()
    scales = sc.permute(1, 0, 2).contiguous().to(torch.float16)
    return packed, scales, k_pad


def _group_first_int4_matmul(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    in_features: int,
    k_pad: int,
    group_size: int,
    bmm_token_threshold: int = 8,
) -> torch.Tensor:
    """
    Group-First INT4 重み `qweight: (ng, out_f, half)`, `scales: (ng, out_f, 1)` と
    入力 `x_2d: (T, in_features)` の適応型高速行列積 (Pure PyTorch, 全バックエンド対応)。
    - T <= bmm_token_threshold: Group-First BMM + FP32 Zero-Point Fold (torch.cat 排除、scale乗算 1/G)
    - T > bmm_token_threshold : Split-Half F.linear (BLAS/MPSGraph/oneDNN GEMM 活用)
    """
    T = x_2d.shape[0]
    ng, out_f, half = qweight.shape
    dt = x_2d.dtype

    x_in = F.pad(x_2d, (0, k_pad - in_features)) if k_pad != in_features else x_2d

    if T <= bmm_token_threshold:
        # ROCm / CUDA GPU 上では FP16 BMM + baddbmm_ が BF16 より約 1.7〜2.0x 高速 (累積は FP32 で高精度維持)
        use_fp16_bmm = x_in.device.type == "cuda" and dt == torch.bfloat16
        bmm_dt = torch.float16 if use_fp16_bmm else dt
        x_bmm = x_in.to(bmm_dt) if use_fp16_bmm else x_in

        x_g = x_bmm.reshape(T, ng, 2, half)
        x_lo = x_g[:, :, 0, :].permute(1, 2, 0).contiguous()  # (ng, half, T)
        x_hi = x_g[:, :, 1, :].permute(1, 2, 0).contiguous()  # (ng, half, T)

        q_lo = (qweight & 0x0F).to(bmm_dt)
        acc = torch.bmm(q_lo, x_lo)  # (ng, out_f, T)
        del q_lo
        q_hi = (qweight >> 4).to(bmm_dt)
        acc.baddbmm_(q_hi, x_hi)
        del q_hi

        x_gsum = x_in.reshape(T, ng, group_size).float().sum(dim=-1).t().unsqueeze(1)  # (ng, 1, T)
        out = ((acc.float() - 8.0 * x_gsum) * scales.float()).sum(dim=0).t()  # (T, out_f)
        return out.to(dt)
    else:
        x_g = x_in.reshape(T, ng, 2, half)
        x_lo = x_g[:, :, 0, :].reshape(T, -1)
        x_hi = x_g[:, :, 1, :].reshape(T, -1)

        sc_dt = scales.to(dt) if scales.dtype != dt else scales
        w_lo = (((qweight & 0x0F).to(torch.int8) - 8).to(dt) * sc_dt).permute(1, 0, 2).reshape(out_f, -1)
        out = F.linear(x_lo, w_lo)
        del w_lo
        w_hi = (((qweight >> 4).to(torch.int8) - 8).to(dt) * sc_dt).permute(1, 0, 2).reshape(out_f, -1)
        out = out + F.linear(x_hi, w_hi)
        del w_hi
        return out


class UniversalInt4Linear(nn.Module):
    """
    CUDA専用 bitsandbytes に依存せず、MPS / XPU / ROCm / DirectML / CPU / CUDA 全対応の
    Group-First BMM 対称 INT4 Weight-Only Linear (4.25 bpw, BF16比 3.76x 圧縮)。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 64,
        has_bias: bool = False,
        bmm_token_threshold: int = 8,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.bmm_token_threshold = bmm_token_threshold
        self.k_pad = ((in_features + group_size - 1) // group_size) * group_size
        ng = self.k_pad // group_size
        dev = device if device is not None else torch.device("cpu")
        self.register_buffer("qweight", torch.empty((ng, out_features, group_size // 2), dtype=torch.uint8, device=dev))
        self.register_buffer("scales", torch.empty((ng, out_features, 1), dtype=torch.float16, device=dev))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float16, device=dev))
        else:
            self.bias = None

    @torch.no_grad()
    def load_from_float_weight(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None) -> None:
        packed, sc, _ = _pack_2d_group_first_int4(weight, group_size=self.group_size)
        if self.qweight.device.type == "meta":
            self.qweight = packed
            self.scales = sc
        else:
            self.qweight.copy_(packed)
            self.scales.copy_(sc)
        if bias is not None:
            b16 = bias.detach().to(torch.float16)
            if self.bias is None or self.bias.device.type == "meta":
                self.register_buffer("bias", b16)
            else:
                self.bias.copy_(b16)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 64,
        bmm_token_threshold: int = 8,
    ) -> "UniversalInt4Linear":
        out_f, in_f = linear.weight.shape
        dev = linear.weight.device
        mod = cls(
            in_f,
            out_f,
            group_size=group_size,
            has_bias=(linear.bias is not None),
            bmm_token_threshold=bmm_token_threshold,
            device=dev,
        )
        if dev.type != "meta":
            mod.load_from_float_weight(linear.weight, linear.bias)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        out = _group_first_int4_matmul(
            x_2d,
            self.qweight,
            self.scales,
            in_features=self.in_features,
            k_pad=self.k_pad,
            group_size=self.group_size,
            bmm_token_threshold=self.bmm_token_threshold,
        )
        if self.bias is not None:
            b = self.bias.to(out.dtype) if self.bias.dtype != out.dtype else self.bias
            out = out + b
        return out.reshape(*orig_shape, self.out_features)


class UniversalInt4MoE(nn.Module):
    """
    transformers 5.26.0 `Qwen4MoeTextExperts` (3D Parameter 形式: gate_up_proj [E, 2I, H], down_proj [E, H, I])
    をドロップイン置換する Fused Top-K オンザフライ展開 INT4 MoE 層。

    - Group-First 格納 (`[E, ng, out, half]`): 40層 x 256E を 60.0 GiB (BF16) -> 15.94 GiB (INT4, 3.76x)
    - デコード時 (T == 1): 選択された Top-K エキスパートのみ単一 gather + (K * ng) 並列ゼロループ Fused BMM
    - プリフィル時 (T > 1): Token-Sorted Unique-Expert Dispatch + 単一割当チャンク一括 Fused BMM
    - ストリーミング量子化 (`quantize_expert_slice` + `meta` 骨格対応)
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: nn.Module,
        group_size: int = 64,
        bmm_token_threshold: int = 8,
        prefill_single_chunk: int = 32,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.group_size = group_size
        self.bmm_token_threshold = bmm_token_threshold
        self.prefill_single_chunk = prefill_single_chunk

        self.h_pad = ((hidden_dim + group_size - 1) // group_size) * group_size
        self.i_pad = ((intermediate_dim + group_size - 1) // group_size) * group_size
        self.ng_h = self.h_pad // group_size
        self.ng_i = self.i_pad // group_size
        half = group_size // 2
        dev = device if device is not None else torch.device("cpu")

        self.register_buffer(
            "gate_up_qweight",
            torch.empty((num_experts, self.ng_h, 2 * intermediate_dim, half), dtype=torch.uint8, device=dev),
        )
        self.register_buffer(
            "gate_up_scales",
            torch.empty((num_experts, self.ng_h, 2 * intermediate_dim, 1), dtype=torch.float16, device=dev),
        )
        self.register_buffer(
            "down_qweight",
            torch.empty((num_experts, self.ng_i, hidden_dim, half), dtype=torch.uint8, device=dev),
        )
        self.register_buffer(
            "down_scales",
            torch.empty((num_experts, self.ng_i, hidden_dim, 1), dtype=torch.float16, device=dev),
        )

        # Strata 式 Dynamic GPU Expert Cache (L1: GPU VRAM + Zero-Copy Host RAM 統合スラブ <-> L3: NVMe SSD mmap)
        self._strata_gpu_device: Optional[torch.device] = None
        self._strata_cap: int = 0
        self._strata_vram_cap: int = 0
        self._strata_zc_cap: int = 0
        self._strata_lru: OrderedDict[int, int] = OrderedDict()
        self._strata_next_slot: int = 0
        self._gpu_gu_qw: Optional[torch.Tensor] = None
        self._gpu_gu_sc: Optional[torch.Tensor] = None
        self._gpu_dn_qw: Optional[torch.Tensor] = None
        self._gpu_dn_sc: Optional[torch.Tensor] = None
        # Zero-Copy Host RAM スラブ (hipHostRegister Mapped -> GPU カーネルから 80.7 GB/s 直読み!)
        self._zc_gu_qw: Optional[torch.Tensor] = None
        self._zc_gu_sc: Optional[torch.Tensor] = None
        self._zc_dn_qw: Optional[torch.Tensor] = None
        self._zc_dn_sc: Optional[torch.Tensor] = None
        self._zc_gu_qw_np: Optional[np.ndarray] = None
        self._zc_gu_sc_np: Optional[np.ndarray] = None
        self._zc_dn_qw_np: Optional[np.ndarray] = None
        self._zc_dn_sc_np: Optional[np.ndarray] = None
        # HIP カーネル向け統合 64-bit デバイスポインタテーブル (VRAM + Zero-Copy 混在透過アクセス)
        self._slot_gu_qw_ptrs: Optional[torch.Tensor] = None
        self._slot_gu_sc_ptrs: Optional[torch.Tensor] = None
        self._slot_dn_qw_ptrs: Optional[torch.Tensor] = None
        self._slot_dn_sc_ptrs: Optional[torch.Tensor] = None
        self._direct_hip_ptrs_built: bool = False
        self._hip_act_buf: Optional[torch.Tensor] = None
        self._hip_out_buf: Optional[torch.Tensor] = None
        self._hip_slot_cpu_buf: Optional[torch.Tensor] = None
        self._hip_slot_gpu_buf: Optional[torch.Tensor] = None
        self._use_hip_moe: bool = False
        self.strata_hits: int = 0
        self.strata_misses: int = 0
        self.strata_l2_hits: int = 0
        self.strata_ssd_misses: int = 0

        # Strata L2 CPU RAM LRU キャッシュ (L1 GPU <-> L2 CPU RAM <-> L3 NVMe SSD mmap)
        self._strata_l2_cap: int = 0
        self._strata_l2_lru: OrderedDict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()

        # NVMe SSD mmap 永続バックエンド (真の Strata 3階層: GPU VRAM <-> CPU L2 <-> NVMe SSD)
        self._mmap_paths: Optional[Dict[str, str]] = None
        self._mmap_gu_qw: Optional[np.memmap] = None
        self._mmap_gu_sc: Optional[np.memmap] = None
        self._mmap_dn_qw: Optional[np.memmap] = None
        self._mmap_dn_sc: Optional[np.memmap] = None

    def _apply(self, fn, recurse=True):
        # Strata または mmap モード有効時は全エキスパート元データを GPU へ移動させない
        if self._strata_gpu_device is not None or self._mmap_gu_qw is not None:
            return self
        return super()._apply(fn, recurse=recurse)

    def _mmap_shapes(self) -> Dict[str, Tuple[Tuple[int, ...], Any]]:
        half = self.group_size // 2
        return {
            "gu_qw": ((self.num_experts, self.ng_h, 2 * self.intermediate_dim, half), np.uint8),
            "gu_sc": ((self.num_experts, self.ng_h, 2 * self.intermediate_dim, 1), np.float16),
            "dn_qw": ((self.num_experts, self.ng_i, self.hidden_dim, half), np.uint8),
            "dn_sc": ((self.num_experts, self.ng_i, self.hidden_dim, 1), np.float16),
        }

    def close_mmap(self) -> None:
        for attr in ("_mmap_gu_qw", "_mmap_gu_sc", "_mmap_dn_qw", "_mmap_dn_sc"):
            mm = getattr(self, attr, None)
            if mm is not None:
                try:
                    mm.flush()
                except Exception:
                    pass
                mm_obj = getattr(mm, "_mmap", None)
                if mm_obj is not None:
                    try:
                        mm_obj.close()
                    except Exception:
                        pass
                setattr(self, attr, None)

    def close_zero_copy(self) -> None:
        try:
            from qwen4_hip_kernels import HipRuntime
            hip = HipRuntime.get()
        except Exception:
            hip = None
        for attr in ("_zc_gu_qw", "_zc_gu_sc", "_zc_dn_qw", "_zc_dn_sc"):
            t = getattr(self, attr, None)
            if t is not None:
                if hip is not None and hip.available:
                    hip.unregister_zero_copy(t)
                setattr(self, attr, None)
        for attr in ("_zc_gu_qw_np", "_zc_gu_sc_np", "_zc_dn_qw_np", "_zc_dn_sc_np"):
            setattr(self, attr, None)
        self._strata_zc_cap = 0

    def __del__(self) -> None:
        try:
            self.close_zero_copy()
        except Exception:
            pass
        try:
            self.close_mmap()
        except Exception:
            pass

    def attach_mmap_storage(self, mmap_dir: str, name_tag: str, read_only: bool = False) -> Dict[str, str]:
        """INT4 エキスパート本体 (40層計 ~15.8 GiB) を NVMe SSD mmap ファイルへ配置し、CPU RAM バッファを 0-byte 化する。"""
        os.makedirs(mmap_dir, exist_ok=True)
        safe_tag = name_tag.replace(".", "_")
        shapes = self._mmap_shapes()
        paths: Dict[str, str] = {}
        mode = "r" if read_only else "r+"
        self.close_mmap()
        for key, (shape, np_dt) in shapes.items():
            p = os.path.join(mmap_dir, f"moe_{safe_tag}_{key}.bin")
            paths[key] = p
            exp_bytes = int(np.prod(shape)) * np.dtype(np_dt).itemsize
            if not read_only and (not os.path.exists(p) or os.path.getsize(p) != exp_bytes):
                with open(p, "wb") as f:
                    f.truncate(exp_bytes)
            setattr(self, f"_mmap_{key}", np.memmap(p, dtype=np_dt, mode=mode, shape=shape))
        self._mmap_paths = paths
        # CPU RAM バッファを 0-byte ダミーに解放
        self.gate_up_qweight = torch.empty(0, dtype=torch.uint8, device="cpu")
        self.gate_up_scales = torch.empty(0, dtype=torch.float16, device="cpu")
        self.down_qweight = torch.empty(0, dtype=torch.uint8, device="cpu")
        self.down_scales = torch.empty(0, dtype=torch.float16, device="cpu")
        return paths

    def reopen_mmap_read_only(self) -> None:
        if not self._mmap_paths:
            return
        shapes = self._mmap_shapes()
        self.close_mmap()
        for key, (shape, np_dt) in shapes.items():
            setattr(self, f"_mmap_{key}", np.memmap(self._mmap_paths[key], dtype=np_dt, mode="r", shape=shape))

    def bytes_per_expert(self) -> int:
        half = self.group_size // 2
        gu_b = self.ng_h * (2 * self.intermediate_dim) * (half + 2)
        dn_b = self.ng_i * self.hidden_dim * (half + 2)
        return int(gu_b + dn_b)

    def strata_cache_mib(self) -> float:
        if self._strata_gpu_device is None or self._strata_cap <= 0:
            return 0.0
        return (self._strata_cap * self.bytes_per_expert()) / (1024.0 ** 2)

    def reset_strata_stats(self) -> None:
        self.strata_hits = 0
        self.strata_misses = 0
        self.strata_l2_hits = 0
        self.strata_ssd_misses = 0

    @torch.no_grad()
    def enable_strata_gpu_cache(
        self,
        gpu_device: torch.device,
        max_cached_experts: int,
        cpu_l2_experts: int = 0,
        zero_copy_experts: int = 0,
        use_hip_moe: bool = True,
    ) -> float:
        """
        Strata 式 Dual-Pool (GPU VRAM + hipHostRegister Zero-Copy Host RAM) Dynamic Expert Cache を有効化する:
          - L1-A: GPU VRAM スラブ (`max_cached_experts`, 81.5 GB/s)
          - L1-B: Zero-Copy Host RAM スラブ (`zero_copy_experts`, 80.7 GB/s, GPU 直接アクセス・H2D コピーゼロ)
          - L2  : CPU RAM ウォーム LRU (`cpu_l2_experts`, SSD mmap 利用時のみ)
          - L3  : NVMe SSD mmap (または CPU RAM 全量)
        """
        self.close_zero_copy()
        vram_cap = max(8, min(int(max_cached_experts), self.num_experts))
        zc_req = max(0, min(int(zero_copy_experts), self.num_experts - vram_cap))
        if self._mmap_gu_qw is None and self.gate_up_qweight.device.type != "cpu":
            self.gate_up_qweight = self.gate_up_qweight.to("cpu")
            self.gate_up_scales = self.gate_up_scales.to("cpu")
            self.down_qweight = self.down_qweight.to("cpu")
            self.down_scales = self.down_scales.to("cpu")

        half = self.group_size // 2
        self._strata_gpu_device = gpu_device
        self._strata_vram_cap = vram_cap
        self._strata_zc_cap = 0
        self._strata_lru.clear()
        self._strata_next_slot = 0
        self._strata_l2_cap = max(0, min(int(cpu_l2_experts), self.num_experts)) if self._mmap_gu_qw is not None else 0
        self._strata_l2_lru.clear()
        self.reset_strata_stats()

        self._gpu_gu_qw = torch.empty((vram_cap, self.ng_h, 2 * self.intermediate_dim, half), dtype=torch.uint8, device=gpu_device)
        self._gpu_gu_sc = torch.empty((vram_cap, self.ng_h, 2 * self.intermediate_dim, 1), dtype=torch.float16, device=gpu_device)
        self._gpu_dn_qw = torch.empty((vram_cap, self.ng_i, self.hidden_dim, half), dtype=torch.uint8, device=gpu_device)
        self._gpu_dn_sc = torch.empty((vram_cap, self.ng_i, self.hidden_dim, 1), dtype=torch.float16, device=gpu_device)

        hip = None
        if use_hip_moe and gpu_device.type == "cuda":
            try:
                from qwen4_hip_kernels import HipRuntime
                hip = HipRuntime.get()
                if not hip.available:
                    hip = None
            except Exception:
                hip = None

        # Build unified 64-bit GPU device pointer table (VRAM slots first, then optional Zero-Copy Host RAM slots)
        gu_qw_s = self._gpu_gu_qw[0].numel() * self._gpu_gu_qw.element_size()
        gu_sc_s = self._gpu_gu_sc[0].numel() * self._gpu_gu_sc.element_size()
        dn_qw_s = self._gpu_dn_qw[0].numel() * self._gpu_dn_qw.element_size()
        dn_sc_s = self._gpu_dn_sc[0].numel() * self._gpu_dn_sc.element_size()

        gu_qw_p = [self._gpu_gu_qw.data_ptr() + i * gu_qw_s for i in range(vram_cap)]
        gu_sc_p = [self._gpu_gu_sc.data_ptr() + i * gu_sc_s for i in range(vram_cap)]
        dn_qw_p = [self._gpu_dn_qw.data_ptr() + i * dn_qw_s for i in range(vram_cap)]
        dn_sc_p = [self._gpu_dn_sc.data_ptr() + i * dn_sc_s for i in range(vram_cap)]

        if zc_req > 0 and hip is not None:
            try:
                zc_gu_qw = torch.empty((zc_req, self.ng_h, 2 * self.intermediate_dim, half), dtype=torch.uint8, device="cpu")
                zc_gu_sc = torch.empty((zc_req, self.ng_h, 2 * self.intermediate_dim, 1), dtype=torch.float16, device="cpu")
                zc_dn_qw = torch.empty((zc_req, self.ng_i, self.hidden_dim, half), dtype=torch.uint8, device="cpu")
                zc_dn_sc = torch.empty((zc_req, self.ng_i, self.hidden_dim, 1), dtype=torch.float16, device="cpu")
                # Commit pages before hipHostRegister
                zc_gu_qw.view(-1)[::4096] = 0
                zc_gu_sc.view(torch.uint8).view(-1)[::4096] = 0
                zc_dn_qw.view(-1)[::4096] = 0
                zc_dn_sc.view(torch.uint8).view(-1)[::4096] = 0
                d_gu_qw = hip.register_zero_copy(zc_gu_qw)
                try:
                    d_gu_sc = hip.register_zero_copy(zc_gu_sc)
                except Exception:
                    hip.unregister_zero_copy(zc_gu_qw)
                    raise
                try:
                    d_dn_qw = hip.register_zero_copy(zc_dn_qw)
                except Exception:
                    hip.unregister_zero_copy(zc_gu_qw)
                    hip.unregister_zero_copy(zc_gu_sc)
                    raise
                try:
                    d_dn_sc = hip.register_zero_copy(zc_dn_sc)
                except Exception:
                    hip.unregister_zero_copy(zc_gu_qw)
                    hip.unregister_zero_copy(zc_gu_sc)
                    hip.unregister_zero_copy(zc_dn_qw)
                    raise

                self._zc_gu_qw = zc_gu_qw
                self._zc_gu_sc = zc_gu_sc
                self._zc_dn_qw = zc_dn_qw
                self._zc_dn_sc = zc_dn_sc
                self._zc_gu_qw_np = zc_gu_qw.numpy()
                self._zc_gu_sc_np = zc_gu_sc.numpy()
                self._zc_dn_qw_np = zc_dn_qw.numpy()
                self._zc_dn_sc_np = zc_dn_sc.numpy()
                self._strata_zc_cap = zc_req

                gu_qw_p.extend(d_gu_qw + i * gu_qw_s for i in range(zc_req))
                gu_sc_p.extend(d_gu_sc + i * gu_sc_s for i in range(zc_req))
                dn_qw_p.extend(d_dn_qw + i * dn_qw_s for i in range(zc_req))
                dn_sc_p.extend(d_dn_sc + i * dn_sc_s for i in range(zc_req))
            except Exception:
                self._strata_zc_cap = 0

        self._strata_cap = self._strata_vram_cap + self._strata_zc_cap
        self._use_hip_moe = hip is not None
        if self._use_hip_moe:
            self._rebuild_strata_ptr_tables(gpu_device, gu_qw_p, gu_sc_p, dn_qw_p, dn_sc_p)
        return self.strata_cache_mib()

    def _rebuild_strata_ptr_tables(
        self,
        gpu_device: torch.device,
        gu_qw_p: List[int],
        gu_sc_p: List[int],
        dn_qw_p: List[int],
        dn_sc_p: List[int],
    ) -> None:
        self._slot_gu_qw_ptrs = torch.tensor(gu_qw_p, dtype=torch.int64, device=gpu_device)
        self._slot_gu_sc_ptrs = torch.tensor(gu_sc_p, dtype=torch.int64, device=gpu_device)
        self._slot_dn_qw_ptrs = torch.tensor(dn_qw_p, dtype=torch.int64, device=gpu_device)
        self._slot_dn_sc_ptrs = torch.tensor(dn_sc_p, dtype=torch.int64, device=gpu_device)
        if self._hip_slot_cpu_buf is None:
            self._hip_slot_cpu_buf = torch.empty((32,), dtype=torch.int32, pin_memory=True)
            self._hip_slot_gpu_buf = torch.empty((32,), dtype=torch.int32, device=gpu_device)

    @torch.no_grad()
    def attach_zero_copy_slots(self, zc_req: int) -> int:
        """
        全層の VRAM スラブ確保後に呼び出し、追加の Zero-Copy Host RAM スロット (`hipHostRegister`) を連結する。
        WDDM ピン留め上限に達した場合は例外を出さず 0 を返して安全にスキップする。
        """
        if zc_req <= 0 or self._strata_gpu_device is None or not self._use_hip_moe:
            return 0
        zc_req = min(int(zc_req), self.num_experts - self._strata_vram_cap)
        if zc_req <= 0:
            return 0
        try:
            from qwen4_hip_kernels import HipRuntime
            hip = HipRuntime.get()
            if not hip.available:
                return 0
        except Exception:
            return 0

        half = self.group_size // 2
        gpu_dev = self._strata_gpu_device
        try:
            zc_gu_qw = torch.empty((zc_req, self.ng_h, 2 * self.intermediate_dim, half), dtype=torch.uint8, device="cpu")
            zc_gu_sc = torch.empty((zc_req, self.ng_h, 2 * self.intermediate_dim, 1), dtype=torch.float16, device="cpu")
            zc_dn_qw = torch.empty((zc_req, self.ng_i, self.hidden_dim, half), dtype=torch.uint8, device="cpu")
            zc_dn_sc = torch.empty((zc_req, self.ng_i, self.hidden_dim, 1), dtype=torch.float16, device="cpu")
            zc_gu_qw.view(-1)[::4096] = 0
            zc_gu_sc.view(torch.uint8).view(-1)[::4096] = 0
            zc_dn_qw.view(-1)[::4096] = 0
            zc_dn_sc.view(torch.uint8).view(-1)[::4096] = 0

            d_gu_qw = hip.register_zero_copy(zc_gu_qw)
            try:
                d_gu_sc = hip.register_zero_copy(zc_gu_sc)
            except Exception:
                hip.unregister_zero_copy(zc_gu_qw)
                return 0
            try:
                d_dn_qw = hip.register_zero_copy(zc_dn_qw)
            except Exception:
                hip.unregister_zero_copy(zc_gu_qw)
                hip.unregister_zero_copy(zc_gu_sc)
                return 0
            try:
                d_dn_sc = hip.register_zero_copy(zc_dn_sc)
            except Exception:
                hip.unregister_zero_copy(zc_gu_qw)
                hip.unregister_zero_copy(zc_gu_sc)
                hip.unregister_zero_copy(zc_dn_qw)
                return 0

            self._zc_gu_qw = zc_gu_qw
            self._zc_gu_sc = zc_gu_sc
            self._zc_dn_qw = zc_dn_qw
            self._zc_dn_sc = zc_dn_sc
            self._zc_gu_qw_np = zc_gu_qw.numpy()
            self._zc_gu_sc_np = zc_gu_sc.numpy()
            self._zc_dn_qw_np = zc_dn_qw.numpy()
            self._zc_dn_sc_np = zc_dn_sc.numpy()
            self._strata_zc_cap = zc_req
            self._strata_cap = self._strata_vram_cap + self._strata_zc_cap

            vram_cap = self._strata_vram_cap
            gu_qw_s = self._gpu_gu_qw[0].numel() * self._gpu_gu_qw.element_size()
            gu_sc_s = self._gpu_gu_sc[0].numel() * self._gpu_gu_sc.element_size()
            dn_qw_s = self._gpu_dn_qw[0].numel() * self._gpu_dn_qw.element_size()
            dn_sc_s = self._gpu_dn_sc[0].numel() * self._gpu_dn_sc.element_size()
            gu_qw_p = [self._gpu_gu_qw.data_ptr() + i * gu_qw_s for i in range(vram_cap)] + [d_gu_qw + i * gu_qw_s for i in range(zc_req)]
            gu_sc_p = [self._gpu_gu_sc.data_ptr() + i * gu_sc_s for i in range(vram_cap)] + [d_gu_sc + i * gu_sc_s for i in range(zc_req)]
            dn_qw_p = [self._gpu_dn_qw.data_ptr() + i * dn_qw_s for i in range(vram_cap)] + [d_dn_qw + i * dn_qw_s for i in range(zc_req)]
            dn_sc_p = [self._gpu_dn_sc.data_ptr() + i * dn_sc_s for i in range(vram_cap)] + [d_dn_sc + i * dn_sc_s for i in range(zc_req)]
            self._rebuild_strata_ptr_tables(gpu_dev, gu_qw_p, gu_sc_p, dn_qw_p, dn_sc_p)
            return zc_req
        except Exception:
            return 0

    def _get_strata_slot_tensors(self, slot: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if slot < self._strata_vram_cap:
            return self._gpu_gu_qw[slot], self._gpu_gu_sc[slot], self._gpu_dn_qw[slot], self._gpu_dn_sc[slot]
        zi = slot - self._strata_vram_cap
        dev = self._strata_gpu_device
        return (
            self._zc_gu_qw[zi].to(dev),
            self._zc_gu_sc[zi].to(dev),
            self._zc_dn_qw[zi].to(dev),
            self._zc_dn_sc[zi].to(dev),
        )

    def _ensure_direct_hip_ptrs(self, gpu_dev: torch.device) -> bool:
        """GPU 全常駐 UniversalInt4MoE (例: MTP Head 256E) 向けの固定ポインタテーブルを初回のみ構築する。"""
        if self._direct_hip_ptrs_built:
            return self._slot_gu_qw_ptrs is not None
        self._direct_hip_ptrs_built = True
        if self.gate_up_qweight.device != gpu_dev or self.gate_up_qweight.numel() == 0:
            return False
        try:
            from qwen4_hip_kernels import HipRuntime
            if not HipRuntime.get().available:
                return False
        except Exception:
            return False
        E = self.num_experts
        gu_qw_s = self.gate_up_qweight[0].numel() * self.gate_up_qweight.element_size()
        gu_sc_s = self.gate_up_scales[0].numel() * self.gate_up_scales.element_size()
        dn_qw_s = self.down_qweight[0].numel() * self.down_qweight.element_size()
        dn_sc_s = self.down_scales[0].numel() * self.down_scales.element_size()
        self._slot_gu_qw_ptrs = torch.tensor([self.gate_up_qweight.data_ptr() + i * gu_qw_s for i in range(E)], dtype=torch.int64, device=gpu_dev)
        self._slot_gu_sc_ptrs = torch.tensor([self.gate_up_scales.data_ptr() + i * gu_sc_s for i in range(E)], dtype=torch.int64, device=gpu_dev)
        self._slot_dn_qw_ptrs = torch.tensor([self.down_qweight.data_ptr() + i * dn_qw_s for i in range(E)], dtype=torch.int64, device=gpu_dev)
        self._slot_dn_sc_ptrs = torch.tensor([self.down_scales.data_ptr() + i * dn_sc_s for i in range(E)], dtype=torch.int64, device=gpu_dev)
        self._use_hip_moe = True
        return True

    @torch.no_grad()
    def _strata_fetch_slots(self, expert_ids: List[int], as_int32: bool = False) -> torch.Tensor:
        """
        要求された `expert_ids` (len <= self._strata_cap) を Dual-Pool GPU L1 LRU キャッシュへ揃えて
        各要素に対応する統合スロットインデックスを返す。
        - VRAM スロット (`slot < vram_cap`): H2D index_copy_
        - Zero-Copy スロット (`slot >= vram_cap`): CPU から mmap -> Zero-Copy RAM へ直接 memcpy (H2D コピーゼロ!)
        """
        gpu_dev = self._strata_gpu_device
        assert gpu_dev is not None
        lru = self._strata_lru
        vram_cap = self._strata_vram_cap

        # Pass 1: バッチ内の既存ヒットをすべて MRU 側へ保護
        miss_eids: List[int] = []
        seen_miss: set[int] = set()
        for eid in expert_ids:
            if eid in lru:
                lru.move_to_end(eid)
                self.strata_hits += 1
            else:
                self.strata_misses += 1
                if eid not in seen_miss:
                    seen_miss.add(eid)
                    miss_eids.append(eid)

        # Pass 2: ミスしたユニークエキスパートを VRAM / Zero-Copy スロットへ補填
        if miss_eids:
            vram_eids: List[int] = []
            vram_slots: List[int] = []
            zc_pairs: List[Tuple[int, int]] = []  # (eid, zc_idx)
            for eid in miss_eids:
                if self._strata_next_slot < self._strata_cap:
                    slot = self._strata_next_slot
                    self._strata_next_slot += 1
                else:
                    _, slot = lru.popitem(last=False)
                lru[eid] = slot
                if slot < vram_cap:
                    vram_eids.append(eid)
                    vram_slots.append(slot)
                else:
                    zc_pairs.append((eid, slot - vram_cap))

            # 2a: Zero-Copy Host RAM スロットへ直接 memcpy (H2D 転送ゼロ!)
            if zc_pairs:
                self.strata_ssd_misses += len(zc_pairs)
                if self._mmap_gu_qw is not None:
                    for eid, zi in zc_pairs:
                        self._zc_gu_qw_np[zi] = self._mmap_gu_qw[eid]
                        self._zc_gu_sc_np[zi] = self._mmap_gu_sc[eid]
                        self._zc_dn_qw_np[zi] = self._mmap_dn_qw[eid]
                        self._zc_dn_sc_np[zi] = self._mmap_dn_sc[eid]
                else:
                    for eid, zi in zc_pairs:
                        self._zc_gu_qw[zi].copy_(self.gate_up_qweight[eid])
                        self._zc_gu_sc[zi].copy_(self.gate_up_scales[eid])
                        self._zc_dn_qw[zi].copy_(self.down_qweight[eid])
                        self._zc_dn_sc[zi].copy_(self.down_scales[eid])

            # 2b: GPU VRAM スロットへ転送
            if vram_eids:
                s_gpu = torch.tensor(vram_slots, dtype=torch.long, device=gpu_dev)
                non_blk = gpu_dev.type == "cuda"
                if self._mmap_gu_qw is not None:
                    self.strata_ssd_misses += len(vram_eids)
                    gu_qw_src = torch.from_numpy(np.array(self._mmap_gu_qw[vram_eids], copy=True))
                    gu_sc_src = torch.from_numpy(np.array(self._mmap_gu_sc[vram_eids], copy=True))
                    dn_qw_src = torch.from_numpy(np.array(self._mmap_dn_qw[vram_eids], copy=True))
                    dn_sc_src = torch.from_numpy(np.array(self._mmap_dn_sc[vram_eids], copy=True))
                else:
                    e_cpu = torch.tensor(vram_eids, dtype=torch.long)
                    gu_qw_src = self.gate_up_qweight.index_select(0, e_cpu)
                    gu_sc_src = self.gate_up_scales.index_select(0, e_cpu)
                    dn_qw_src = self.down_qweight.index_select(0, e_cpu)
                    dn_sc_src = self.down_scales.index_select(0, e_cpu)
                self._gpu_gu_qw.index_copy_(0, s_gpu, gu_qw_src.to(gpu_dev, non_blocking=non_blk))
                self._gpu_gu_sc.index_copy_(0, s_gpu, gu_sc_src.to(gpu_dev, non_blocking=non_blk))
                self._gpu_dn_qw.index_copy_(0, s_gpu, dn_qw_src.to(gpu_dev, non_blocking=non_blk))
                self._gpu_dn_sc.index_copy_(0, s_gpu, dn_sc_src.to(gpu_dev, non_blocking=non_blk))

        slots = [lru[eid] for eid in expert_ids]
        if as_int32 and self._hip_slot_cpu_buf is not None and len(slots) <= self._hip_slot_cpu_buf.shape[0]:
            c_n = len(slots)
            for idx_s, sv in enumerate(slots):
                self._hip_slot_cpu_buf[idx_s] = sv
            out_s = self._hip_slot_gpu_buf[:c_n]
            out_s.copy_(self._hip_slot_cpu_buf[:c_n], non_blocking=True)
            return out_s
        return torch.tensor(slots, dtype=(torch.int32 if as_int32 else torch.long), device=gpu_dev)

    def ensure_allocated_on_cpu(self) -> None:
        if self.gate_up_qweight.device.type == "meta":
            self.gate_up_qweight = torch.zeros(self.gate_up_qweight.shape, dtype=torch.uint8, device="cpu")
            self.gate_up_scales = torch.zeros(self.gate_up_scales.shape, dtype=torch.float16, device="cpu")
        if self.down_qweight.device.type == "meta":
            self.down_qweight = torch.zeros(self.down_qweight.shape, dtype=torch.uint8, device="cpu")
            self.down_scales = torch.zeros(self.down_scales.shape, dtype=torch.float16, device="cpu")

    @torch.no_grad()
    def quantize_expert_slice(
        self,
        expert_idx: int,
        gate_up_w: Optional[torch.Tensor] = None,
        down_w: Optional[torch.Tensor] = None,
    ) -> None:
        if self._mmap_gu_qw is not None:
            if gate_up_w is not None:
                packed, sc, _ = _pack_2d_group_first_int4(gate_up_w, group_size=self.group_size)
                self._mmap_gu_qw[expert_idx] = packed.numpy()
                self._mmap_gu_sc[expert_idx] = sc.numpy()
            if down_w is not None:
                packed, sc, _ = _pack_2d_group_first_int4(down_w, group_size=self.group_size)
                self._mmap_dn_qw[expert_idx] = packed.numpy()
                self._mmap_dn_sc[expert_idx] = sc.numpy()
            return
        self.ensure_allocated_on_cpu()
        if gate_up_w is not None:
            packed, sc, _ = _pack_2d_group_first_int4(gate_up_w, group_size=self.group_size)
            self.gate_up_qweight[expert_idx].copy_(packed)
            self.gate_up_scales[expert_idx].copy_(sc)
        if down_w is not None:
            packed, sc, _ = _pack_2d_group_first_int4(down_w, group_size=self.group_size)
            self.down_qweight[expert_idx].copy_(packed)
            self.down_scales[expert_idx].copy_(sc)

    @classmethod
    @torch.no_grad()
    def from_experts(
        cls,
        experts: Qwen4MoeTextExperts,
        group_size: int = 64,
        chunk_experts: int = 16,
        bmm_token_threshold: int = 8,
    ) -> "UniversalInt4MoE":
        num_e, two_i, h_dim = experts.gate_up_proj.shape
        i_dim = two_i // 2
        dev = experts.gate_up_proj.device
        mod = cls(
            num_experts=num_e,
            hidden_dim=h_dim,
            intermediate_dim=i_dim,
            act_fn=experts.act_fn,
            group_size=group_size,
            bmm_token_threshold=bmm_token_threshold,
            device=dev,
        )
        if dev.type == "meta":
            return mod

        gu_src = experts.gate_up_proj.detach()
        dn_src = experts.down_proj.detach()
        half = group_size // 2

        for start in range(0, num_e, chunk_experts):
            end = min(start + chunk_experts, num_e)
            c_len = end - start

            w_gu = gu_src[start:end].float()
            if mod.h_pad != h_dim:
                w_gu = F.pad(w_gu, (0, mod.h_pad - h_dim))
            wg = w_gu.view(c_len, two_i, mod.ng_h, group_size)
            sc = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
            q = (torch.round(wg / sc).clamp_(-8, 7) + 8).to(torch.uint8)
            packed = ((q[..., half:] << 4) | q[..., :half]).permute(0, 2, 1, 3).contiguous()
            mod.gate_up_qweight[start:end].copy_(packed)
            mod.gate_up_scales[start:end].copy_(sc.permute(0, 2, 1, 3).contiguous().to(torch.float16))
            del w_gu, wg, sc, q, packed

            w_dn = dn_src[start:end].float()
            if mod.i_pad != i_dim:
                w_dn = F.pad(w_dn, (0, mod.i_pad - i_dim))
            wg = w_dn.view(c_len, h_dim, mod.ng_i, group_size)
            sc = (wg.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
            q = (torch.round(wg / sc).clamp_(-8, 7) + 8).to(torch.uint8)
            packed = ((q[..., half:] << 4) | q[..., :half]).permute(0, 2, 1, 3).contiguous()
            mod.down_qweight[start:end].copy_(packed)
            mod.down_scales[start:end].copy_(sc.permute(0, 2, 1, 3).contiguous().to(torch.float16))
            del w_dn, wg, sc, q, packed

        return mod

    def _run_batched_expert_pairs(self, cx: torch.Tensor, e_idx: torch.Tensor) -> torch.Tensor:
        dt = cx.dtype
        C = e_idx.shape[0]
        half = self.group_size // 2

        use_strata = self._strata_gpu_device is not None and cx.device == self._strata_gpu_device
        slot_idx: Optional[torch.Tensor] = None
        e_list: Optional[List[int]] = None
        if use_strata:
            slot_idx = self._strata_fetch_slots(e_idx.detach().cpu().tolist())
            if self._strata_zc_cap == 0:
                gu_qw = self._gpu_gu_qw.index_select(0, slot_idx).reshape(C * self.ng_h, 2 * self.intermediate_dim, half)
                gu_sc = self._gpu_gu_sc.index_select(0, slot_idx).squeeze(-1)  # (C, ng_h, 2*I)
            else:
                s_list = slot_idx.detach().cpu().tolist()
                gu_qw_l, gu_sc_l = [], []
                for sv in s_list:
                    a, b, _, _ = self._get_strata_slot_tensors(sv)
                    gu_qw_l.append(a)
                    gu_sc_l.append(b)
                gu_qw = torch.stack(gu_qw_l, dim=0).reshape(C * self.ng_h, 2 * self.intermediate_dim, half)
                gu_sc = torch.stack(gu_sc_l, dim=0).squeeze(-1)
        elif self._mmap_gu_qw is not None:
            e_list = e_idx.detach().cpu().tolist()
            gu_qw = torch.from_numpy(np.array(self._mmap_gu_qw[e_list], copy=True)).to(cx.device).reshape(C * self.ng_h, 2 * self.intermediate_dim, half)
            gu_sc = torch.from_numpy(np.array(self._mmap_gu_sc[e_list], copy=True)).to(cx.device).squeeze(-1)
        else:
            gu_qw = self.gate_up_qweight[e_idx].reshape(C * self.ng_h, 2 * self.intermediate_dim, half)
            gu_sc = self.gate_up_scales[e_idx].squeeze(-1)  # (C, ng_h, 2*I)

        # ROCm / CUDA GPU 上では FP16 BMM + baddbmm_ + FP16 scale + FP32 sum が最速 (1.7〜1.9x 高速)
        use_fp16_bmm = cx.device.type == "cuda" and dt in (torch.bfloat16, torch.float16)
        bmm_dt = torch.float16 if use_fp16_bmm else dt

        x_in = F.pad(cx, (0, self.h_pad - self.hidden_dim)) if self.h_pad != self.hidden_dim else cx
        x_bmm = x_in.to(bmm_dt) if x_in.dtype != bmm_dt else x_in
        xg = x_bmm.reshape(C, self.ng_h, 2, half)
        x_lo = xg[:, :, 0, :].reshape(C * self.ng_h, half, 1)
        x_hi = xg[:, :, 1, :].reshape(C * self.ng_h, half, 1)

        q_lo = (gu_qw & 0x0F).to(bmm_dt)
        acc = torch.bmm(q_lo, x_lo)
        del q_lo
        q_hi = (gu_qw >> 4).to(bmm_dt)
        acc.baddbmm_(q_hi, x_hi)
        del q_hi, gu_qw
        acc = acc.reshape(C, self.ng_h, 2 * self.intermediate_dim)

        if use_fp16_bmm:
            x_gsum = x_bmm.reshape(C, self.ng_h, self.group_size).sum(dim=-1, keepdim=True)
            gu_out = ((acc - 8.0 * x_gsum) * gu_sc).sum(dim=1, dtype=torch.float32).to(bmm_dt)
        else:
            x_gsum = x_in.reshape(C, self.ng_h, self.group_size).float().sum(dim=-1, keepdim=True)
            gu_out = ((acc.float() - 8.0 * x_gsum) * gu_sc.float()).sum(dim=1).to(bmm_dt)
        del acc, gu_sc

        gate, up = gu_out.chunk(2, dim=-1)
        act = self.act_fn(gate) * up

        if use_strata:
            assert slot_idx is not None
            if self._strata_zc_cap == 0:
                dn_qw = self._gpu_dn_qw.index_select(0, slot_idx).reshape(C * self.ng_i, self.hidden_dim, half)
                dn_sc = self._gpu_dn_sc.index_select(0, slot_idx).squeeze(-1)
            else:
                s_list = slot_idx.detach().cpu().tolist()
                dn_qw_l, dn_sc_l = [], []
                for sv in s_list:
                    _, _, c, d = self._get_strata_slot_tensors(sv)
                    dn_qw_l.append(c)
                    dn_sc_l.append(d)
                dn_qw = torch.stack(dn_qw_l, dim=0).reshape(C * self.ng_i, self.hidden_dim, half)
                dn_sc = torch.stack(dn_sc_l, dim=0).squeeze(-1)
        elif self._mmap_gu_qw is not None:
            assert e_list is not None
            dn_qw = torch.from_numpy(np.array(self._mmap_dn_qw[e_list], copy=True)).to(cx.device).reshape(C * self.ng_i, self.hidden_dim, half)
            dn_sc = torch.from_numpy(np.array(self._mmap_dn_sc[e_list], copy=True)).to(cx.device).squeeze(-1)
        else:
            dn_qw = self.down_qweight[e_idx].reshape(C * self.ng_i, self.hidden_dim, half)
            dn_sc = self.down_scales[e_idx].squeeze(-1)

        act_in = F.pad(act, (0, self.i_pad - self.intermediate_dim)) if self.i_pad != self.intermediate_dim else act
        ag = act_in.reshape(C, self.ng_i, 2, half)
        a_lo = ag[:, :, 0, :].reshape(C * self.ng_i, half, 1)
        a_hi = ag[:, :, 1, :].reshape(C * self.ng_i, half, 1)

        dq_lo = (dn_qw & 0x0F).to(bmm_dt)
        d_acc = torch.bmm(dq_lo, a_lo)
        del dq_lo
        dq_hi = (dn_qw >> 4).to(bmm_dt)
        d_acc.baddbmm_(dq_hi, a_hi)
        del dq_hi, dn_qw
        d_acc = d_acc.reshape(C, self.ng_i, self.hidden_dim)

        if use_fp16_bmm:
            a_gsum = act_in.reshape(C, self.ng_i, self.group_size).sum(dim=-1, keepdim=True)
            return ((d_acc - 8.0 * a_gsum) * dn_sc).sum(dim=1, dtype=torch.float32)
        a_gsum = act_in.reshape(C, self.ng_i, self.group_size).float().sum(dim=-1, keepdim=True)
        return ((d_acc.float() - 8.0 * a_gsum) * dn_sc.float()).sum(dim=1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T = hidden_states.shape[0]
        top_k = top_k_index.shape[1]
        dt = hidden_states.dtype

        # 0. カスタム HIPRTC Fused INT4 MoE 爆速パス (T <= 4, BF16 on ROCm GPU: 40層 ~17.6 ms!)
        #    Strata Dual-Pool (VRAM + Zero-Copy Host RAM) と GPU 全常駐 (MTP Head 等) の両方を透過サポート
        if (
            T <= 4
            and hidden_states.device.type == "cuda"
            and dt == torch.bfloat16
            and self.group_size == 64
        ):
            use_strata_hip = (
                self._strata_gpu_device is not None
                and hidden_states.device == self._strata_gpu_device
                and self._use_hip_moe
                and self._slot_gu_qw_ptrs is not None
                and (T * top_k) <= self._strata_cap
            )
            use_direct_hip = (
                not use_strata_hip
                and self._strata_gpu_device is None
                and self._mmap_gu_qw is None
                and self._ensure_direct_hip_ptrs(hidden_states.device)
            )
            if use_strata_hip or use_direct_hip:
                from qwen4_hip_kernels import HipRuntime
                hip = HipRuntime.get()
                if hip.available:
                    flat_e = top_k_index.reshape(-1)
                    if use_strata_hip:
                        e_list = flat_e.detach().cpu().tolist()
                        if max(e_list) < self.num_experts:
                            slot_ids_i32 = self._strata_fetch_slots(e_list, as_int32=True)
                        else:
                            slot_ids_i32 = None
                    else:
                        # GPU 全常駐 (MTP 等): CPU 同期完全ゼロ!
                        slot_ids_i32 = flat_e.to(torch.int32).contiguous()

                    if slot_ids_i32 is not None:
                        C = T * top_k
                        if self._hip_act_buf is None or self._hip_act_buf.shape[0] < C or self._hip_act_buf.device != hidden_states.device:
                            self._hip_act_buf = torch.empty((max(32, C), self.intermediate_dim), dtype=torch.float32, device=hidden_states.device)
                            self._hip_out_buf = torch.empty((max(4, T), self.hidden_dim), dtype=torch.bfloat16, device=hidden_states.device)
                        x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
                        w_f32 = top_k_weights.reshape(-1).float().contiguous()
                        out_t = torch.empty((T, self.hidden_dim), dtype=torch.bfloat16, device=hidden_states.device)
                        hip.launch_moe_int4(
                            self._slot_gu_qw_ptrs,
                            self._slot_gu_sc_ptrs,
                            self._slot_dn_qw_ptrs,
                            self._slot_dn_sc_ptrs,
                            slot_ids_i32,
                            w_f32,
                            x_c,
                            self._hip_act_buf[:C],
                            out_t,
                            T,
                            top_k,
                            self.hidden_dim,
                            self.intermediate_dim,
                            self.ng_h,
                            self.ng_i,
                        )
                        return out_t

        # 1. デコード & 投機的検証・小バッチ専用ゼロループ高速パス (T == 1 または T <= 4 かつ T*K <= strata_cap)
        if T == 1:
            e_idx = top_k_index[0]
            if int(e_idx.max().item()) < self.num_experts:
                cx = hidden_states.expand(top_k, self.hidden_dim)
                dn_out = self._run_batched_expert_pairs(cx, e_idx)
                return torch.matmul(top_k_weights[0].float().unsqueeze(0), dn_out).to(dt)

        max_batch_pairs = self._strata_cap if self._strata_gpu_device is not None else 32
        if T <= 4 and (T * top_k) <= max_batch_pairs:
            flat_e = top_k_index.reshape(-1)
            if int(flat_e.max().item()) < self.num_experts:
                cx = hidden_states.repeat_interleave(top_k, dim=0)
                dn_out = self._run_batched_expert_pairs(cx, flat_e)  # (T*K, H), fp32
                dn_out = dn_out.view(T, top_k, self.hidden_dim)
                return (dn_out * top_k_weights.float().unsqueeze(-1)).sum(dim=1).to(dt)

        # 2. プリフィル / 投機的検証バッチパス: Token-Sorted Unique-Expert Dispatch
        final_hidden_states = torch.zeros_like(hidden_states)
        flat_experts = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1)

        order = torch.argsort(flat_experts)
        sorted_experts = flat_experts[order]
        unique_experts, counts = torch.unique_consecutive(sorted_experts, return_counts=True)

        token_indices = order // top_k
        sorted_weights = flat_weights[order]

        single_e: List[int] = []
        single_tok: List[torch.Tensor] = []
        single_w: List[torch.Tensor] = []

        offset = 0
        for e_id, cnt in zip(unique_experts.tolist(), counts.tolist()):
            next_off = offset + cnt
            if e_id >= self.num_experts:
                offset = next_off
                continue

            if cnt == 1:
                single_e.append(e_id)
                single_tok.append(token_indices[offset])
                single_w.append(sorted_weights[offset])
            else:
                tok_idx = token_indices[offset:next_off]
                w_tok = sorted_weights[offset:next_off]
                cur_x = hidden_states[tok_idx]

                use_strata = self._strata_gpu_device is not None and cur_x.device == self._strata_gpu_device
                if use_strata:
                    slot = int(self._strata_fetch_slots([e_id])[0].item())
                    gu_qw_e, gu_sc_e, dn_qw_e, dn_sc_e = self._get_strata_slot_tensors(slot)
                elif self._mmap_gu_qw is not None:
                    gu_qw_e = torch.from_numpy(np.array(self._mmap_gu_qw[e_id], copy=True)).to(cur_x.device)
                    gu_sc_e = torch.from_numpy(np.array(self._mmap_gu_sc[e_id], copy=True)).to(cur_x.device)
                    dn_qw_e = torch.from_numpy(np.array(self._mmap_dn_qw[e_id], copy=True)).to(cur_x.device)
                    dn_sc_e = torch.from_numpy(np.array(self._mmap_dn_sc[e_id], copy=True)).to(cur_x.device)
                else:
                    gu_qw_e, gu_sc_e = self.gate_up_qweight[e_id], self.gate_up_scales[e_id]
                    dn_qw_e, dn_sc_e = self.down_qweight[e_id], self.down_scales[e_id]

                gu_out = _group_first_int4_matmul(
                    cur_x,
                    gu_qw_e,
                    gu_sc_e,
                    in_features=self.hidden_dim,
                    k_pad=self.h_pad,
                    group_size=self.group_size,
                    bmm_token_threshold=self.bmm_token_threshold,
                )
                gate, up = gu_out.chunk(2, dim=-1)
                act = self.act_fn(gate) * up

                dn_out = _group_first_int4_matmul(
                    act,
                    dn_qw_e,
                    dn_sc_e,
                    in_features=self.intermediate_dim,
                    k_pad=self.i_pad,
                    group_size=self.group_size,
                    bmm_token_threshold=self.bmm_token_threshold,
                )
                weighted = (dn_out.float() * w_tok.float().unsqueeze(-1)).to(dt)
                final_hidden_states.index_add_(0, tok_idx, weighted)
            offset = next_off

        if single_e:
            se_t = torch.tensor(single_e, dtype=torch.long, device=hidden_states.device)
            st_t = torch.stack(single_tok)
            sw_t = torch.stack(single_w)
            n_s = se_t.shape[0]
            chunk_sz = (
                min(self.prefill_single_chunk, self._strata_cap)
                if (self._strata_gpu_device is not None and hidden_states.device == self._strata_gpu_device)
                else self.prefill_single_chunk
            )
            for s0 in range(0, n_s, chunk_sz):
                s1 = min(s0 + chunk_sz, n_s)
                ce = se_t[s0:s1]
                ct = st_t[s0:s1]
                cw = sw_t[s0:s1]
                dn_out = self._run_batched_expert_pairs(hidden_states[ct], ce)
                weighted = (dn_out * cw.float().unsqueeze(-1)).to(dt)
                final_hidden_states.index_add_(0, ct, weighted)

        return final_hidden_states


# 後方互換エイリアス
UniversalInt4Experts = UniversalInt4MoE


@torch.no_grad()
def enable_strata_gpu_offload(
    model: nn.Module,
    gpu_device: torch.device,
    gpu_cache_gb: float = 4.5,
    experts_per_layer: int = 0,
    cpu_l2_gb: float = 0.0,
    zero_copy_cache_gb: float = 0.0,
    keep_vision_on_cpu: bool = True,
    keep_embed_on_cpu: bool = False,
    use_hip_moe: bool = True,
    pre_apply_hip_turbo: bool = False,
    offload_dir: Optional[str] = None,
    dense_q4: bool = False,
) -> Dict[str, Any]:
    """
    Strata 式 Dual-Pool (GPU VRAM + Zero-Copy Host RAM) 3階層オフロードをモデルへ適用する:
      - 非 MoE 言語層 (Attention / GDN / Shared Expert / Router / LM Head): GPU 常駐
      - embed_tokens (0.95 GiB): `keep_embed_on_cpu=True` 時は CPU に残して VRAM を丸ごと MoE キャッシュへ解放
      - `pre_apply_hip_turbo=True`: MoE スラブ確保前に GDN/HC/SE 融合 + HipInt8Linear 化を行い VRAM を約 2.1 GiB 解放
      - 全 MoE エキスパート (UniversalInt4MoE):
          L1-A: GPU VRAM 動的 LRU スラブ (`gpu_cache_gb`, 81.5 GB/s)
          L1-B: hipHostRegister Zero-Copy Host RAM スラブ (`zero_copy_cache_gb`, 80.7 GB/s)
          L2  : CPU RAM ウォーム LRU (`cpu_l2_gb`)
          L3  : NVMe SSD mmap (または CPU RAM 全量)
      - PLE N-gram テーブル: NVMe SSD mmap + L1 LRU
      - Vision Tower (`model.visual`): テキスト推論時は CPU 維持
    """
    moe_mods = [m for m in model.modules() if isinstance(m, UniversalInt4MoE)]
    if not moe_mods:
        model.to(gpu_device)
        return {"strata_enabled": False, "moe_layers": 0}

    # 1. 非 MoE 言語層を先に GPU へ配置 (embed_tokens を CPU 維持する場合は除外して薄い転送ラッパーを装着)
    if keep_vision_on_cpu and hasattr(model, "model") and hasattr(model.model, "language_model"):
        lm = model.model.language_model
        for child_name, child in lm.named_children():
            if keep_embed_on_cpu and child_name == "embed_tokens":
                emb_mod = child.to("cpu")
                orig_emb_fwd = emb_mod.forward

                def _make_cpu_emb_fwd(fn, target_dev: torch.device):
                    def cpu_emb_fwd(input_ids: torch.Tensor) -> torch.Tensor:
                        out_dev = input_ids.device if input_ids.device.type != "cpu" else target_dev
                        ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.to("cpu")
                        return fn(ids_cpu).to(out_dev, non_blocking=(out_dev.type == "cuda"))
                    return cpu_emb_fwd

                emb_mod.forward = _make_cpu_emb_fwd(orig_emb_fwd, gpu_device)
                continue
            child.to(gpu_device)
        if hasattr(model, "lm_head"):
            model.lm_head.to(gpu_device)
    else:
        model.to(gpu_device)

    # 1.5. HIP Turbo 先行適用 (MoE スラブ確保前に非MoE Linear + lm_head を INT8 化して VRAM を半減!)
    hip_rep: Dict[str, Any] = {}
    if pre_apply_hip_turbo and gpu_device.type == "cuda":
        patch_qwen4_gated_delta_net_non_cuda(model)
        patch_qwen4_hyper_connections_and_shared_expert(model)
        from qwen4_hip_kernels import enable_hip_turbo_optimizations
        hip_rep = enable_hip_turbo_optimizations(
            model, gpu_device=gpu_device, mtp_head=None, offload_dir=offload_dir, quantize_lm_head=True, use_dense_q4=dense_q4
        )
        model._hip_turbo_pre_applied = True
        model._hip_turbo_report = hip_rep
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Dual-Pool MoE エキスパートキャッシュ (VRAM + Zero-Copy Host RAM) を確保
    b_per_exp = moe_mods[0].bytes_per_expert()
    if experts_per_layer > 0:
        per_layer = min(experts_per_layer, moe_mods[0].num_experts)
    else:
        budget_bytes = max(1, int(gpu_cache_gb * (1024 ** 3)))
        per_layer = max(8, min(moe_mods[0].num_experts, budget_bytes // (len(moe_mods) * max(1, b_per_exp))))

    zc_per_layer = 0
    if zero_copy_cache_gb > 0.0:
        zc_bytes = int(zero_copy_cache_gb * (1024 ** 3))
        zc_per_layer = max(0, min(moe_mods[0].num_experts - per_layer, zc_bytes // (len(moe_mods) * max(1, b_per_exp))))

    l2_per_layer = 0
    if cpu_l2_gb > 0.0 and moe_mods[0]._mmap_gu_qw is not None:
        l2_bytes = int(cpu_l2_gb * (1024 ** 3))
        l2_per_layer = max(8, min(moe_mods[0].num_experts, l2_bytes // (len(moe_mods) * max(1, b_per_exp))))

    # 2. Pass 1: 全 40 層の GPU VRAM スラブを一括確保 (WDDM 断片化・OOM 防止)
    total_cache_mib = 0.0
    for m in moe_mods:
        total_cache_mib += m.enable_strata_gpu_cache(
            gpu_device,
            max_cached_experts=per_layer,
            cpu_l2_experts=l2_per_layer,
            zero_copy_experts=0,
            use_hip_moe=use_hip_moe,
        )

    # 3. Pass 2: 全 40 層の Zero-Copy Host RAM スラブを別パスで追加確保 (上限到達時は安全に停止)
    total_zc_slots = 0
    if zc_per_layer > 0 and use_hip_moe:
        for m in moe_mods:
            got = m.attach_zero_copy_slots(zc_per_layer)
            if got <= 0:
                break
            total_zc_slots += got
        total_cache_mib = sum(m.strata_cache_mib() for m in moe_mods)

    vram_alloc_mib = (
        torch.cuda.memory_allocated(gpu_device) / (1024.0 ** 2)
        if gpu_device.type == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    avg_zc = total_zc_slots / max(1, len(moe_mods))
    return {
        "strata_enabled": True,
        "gpu_device": str(gpu_device),
        "moe_layers": len(moe_mods),
        "vram_experts_per_layer": per_layer,
        "zero_copy_experts_per_layer": round(avg_zc, 1),
        "experts_per_layer_cached": round(per_layer + avg_zc, 1),
        "cpu_l2_experts_per_layer": l2_per_layer,
        "total_experts_per_layer": moe_mods[0].num_experts,
        "embed_on_cpu": keep_embed_on_cpu,
        "strata_gpu_cache_mib": round(total_cache_mib, 2),
        "gpu_vram_allocated_mib": round(vram_alloc_mib, 2),
    }


@torch.no_grad()
def quantize_model_int4_streaming(model: nn.Module, min_features: int = 256, group_size: int = 64) -> int:
    """
    モデル内の 3D MoE エキスパート (`Qwen4MoeTextExperts`) および大型 `nn.Linear` を
    1モジュールずつ Group-First INT4 化して元の BF16 重みを即解放する。
    """
    converted = 0
    expert_targets: List[Tuple[nn.Module, str, Qwen4MoeTextExperts]] = []
    linear_targets: List[Tuple[nn.Module, str, nn.Linear]] = []

    for _, parent in model.named_modules():
        for child_name, child in list(parent.named_children()):
            if isinstance(child, Qwen4MoeTextExperts):
                expert_targets.append((parent, child_name, child))
            elif isinstance(child, nn.Linear) and child.in_features >= min_features and child.out_features >= min_features:
                if child_name in ("gate", "lm_head") or "router" in child_name.lower():
                    continue
                linear_targets.append((parent, child_name, child))

    for parent, child_name, exp_mod in expert_targets:
        q_exp = UniversalInt4MoE.from_experts(exp_mod, group_size=group_size)
        setattr(parent, child_name, q_exp)
        del exp_mod
        converted += 1
        if converted % 4 == 0:
            _malloc_trim()

    for parent, child_name, lin in linear_targets:
        q_lin = UniversalInt4Linear.from_linear(lin, group_size=group_size)
        setattr(parent, child_name, q_lin)
        del lin
        converted += 1
        if converted % 32 == 0:
            _malloc_trim()

    _malloc_trim()
    return converted


# ---------------------------------------------------------------------------
# 3. 20.5B N-gram PLE テーブル SSD mmap + 高速 L1 LRU ホットキャッシュ
# ---------------------------------------------------------------------------

class MmapPLENgramEmbedding(nn.Module):
    """
    transformers 5.26.0 `Qwen4MoeTextNGramEmbedding.ngram_embedding` の実運用向け SSD mmap 置換クラス。
    - 0-byte ダミー `weight` バッファ (`self.ngram_embedding.weight.device` 互換)
    - 前面 65,536行 L1 LRU 連続 DRAM スラブキャッシュ + `POSIX_FADV_DONTNEED`
    """

    def __init__(
        self,
        mmap_path: str,
        num_embeddings: int,
        embedding_dim: int,
        np_dtype=np.float16,
        output_dtype: torch.dtype = torch.bfloat16,
        cache_rows: int = 65536,
        read_only: bool = True,
    ):
        super().__init__()
        self.mmap_path = mmap_path
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.np_dtype = np.dtype(np_dtype)
        self.output_dtype = output_dtype
        self.cache_rows = max(0, min(int(cache_rows), self.num_embeddings))

        self.register_buffer("weight", torch.empty(0, dtype=output_dtype, device="cpu"), persistent=False)

        mode = "r" if read_only else "r+"
        self._table = np.memmap(
            mmap_path, dtype=self.np_dtype, mode=mode, shape=(self.num_embeddings, self.embedding_dim)
        )

        self._lru_map: OrderedDict[int, int] = OrderedDict()
        if self.cache_rows > 0:
            self._cache_data: Optional[np.ndarray] = np.empty(
                (self.cache_rows, self.embedding_dim), dtype=self.np_dtype
            )
        else:
            self._cache_data = None
        self._next_free_slot: int = 0

        self.cache_hits: int = 0
        self.cache_misses: int = 0
        self.ssd_rows_read: int = 0
        self._par_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._par_fds: List[Any] = []
        self._par_row_bytes: int = self.embedding_dim * self.np_dtype.itemsize

    def _apply(self, fn, recurse=True):
        return self

    def reset_stats(self) -> None:
        self.cache_hits = 0
        self.cache_misses = 0
        self.ssd_rows_read = 0

    def clear_cache(self) -> None:
        self._lru_map.clear()
        self._next_free_slot = 0

    def evict_os_page_cache(self) -> bool:
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
            return False
        try:
            fd = os.open(self.mmap_path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            return True
        except OSError:
            return False

    def warm_cache(self, hot_row_ids: List[int]) -> int:
        if self.cache_rows <= 0 or self._cache_data is None or not hot_row_ids:
            return 0
        loaded = 0
        unique_ids = list(dict.fromkeys(int(r) for r in hot_row_ids if 0 <= int(r) < self.num_embeddings))[: self.cache_rows]
        if not unique_ids:
            return 0
        rows = np.array(self._table[unique_ids], copy=True)
        for i, rid in enumerate(unique_ids):
            slot = self._alloc_slot_for_miss(rid)
            self._cache_data[slot] = rows[i]
            loaded += 1
        return loaded

    def _alloc_slot_for_miss(self, rid: int) -> int:
        if self._next_free_slot < self.cache_rows:
            slot = self._next_free_slot
            self._next_free_slot += 1
        else:
            _, slot = self._lru_map.popitem(last=False)
        self._lru_map[rid] = slot
        return slot

    def cache_stats(self) -> Dict[str, Any]:
        total = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total * 100.0) if total > 0 else 0.0
        io_red = (1.0 - self.ssd_rows_read / total) * 100.0 if total > 0 else 0.0
        cache_bytes = (self.cache_rows * self.embedding_dim * self.np_dtype.itemsize) if self._cache_data is not None else 0
        disk_bytes = self.num_embeddings * self.embedding_dim * self.np_dtype.itemsize
        return {
            "cache_rows": self.cache_rows,
            "cache_used_rows": len(self._lru_map),
            "cache_dram_mib": round(cache_bytes / (1024.0 ** 2), 3),
            "table_disk_mib": round(disk_bytes / (1024.0 ** 2), 3),
            "total_lookups": total,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "ssd_rows_read": self.ssd_rows_read,
            "hit_rate_pct": round(hit_rate, 2),
            "ssd_io_reduction_pct": round(io_red, 2),
        }

    @classmethod
    @torch.no_grad()
    def from_embedding(
        cls,
        emb: nn.Embedding,
        mmap_dir: str,
        name_tag: str,
        output_dtype: Optional[torch.dtype] = None,
        cache_rows: int = 65536,
    ) -> "MmapPLENgramEmbedding":
        os.makedirs(mmap_dir, exist_ok=True)
        num_e, dim = emb.weight.shape
        out_dt = output_dtype if output_dtype is not None else (
            emb.weight.dtype if emb.weight.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        )
        mmap_path = os.path.join(mmap_dir, f"ple_{name_tag.replace('.', '_')}.bin")
        expected_bytes = num_e * dim * 2

        if emb.weight.device.type != "meta":
            if not os.path.exists(mmap_path) or os.path.getsize(mmap_path) != expected_bytes:
                mm = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=(num_e, dim))
                chunk = 65536
                w_cpu = emb.weight.detach().to("cpu")
                for start in range(0, num_e, chunk):
                    end = min(start + chunk, num_e)
                    mm[start:end] = w_cpu[start:end].to(torch.float16).numpy()
                mm.flush()
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()
                del mm
        else:
            if not os.path.exists(mmap_path) or os.path.getsize(mmap_path) != expected_bytes:
                with open(mmap_path, "wb") as f:
                    f.truncate(expected_bytes)

        return cls(
            mmap_path=mmap_path,
            num_embeddings=num_e,
            embedding_dim=dim,
            np_dtype=np.float16,
            output_dtype=out_dt,
            cache_rows=cache_rows,
            read_only=(emb.weight.device.type != "meta"),
        )

    def close(self) -> None:
        """Windows でのファイルロック解除を含め、np.memmap および並列読込ハンドルを明示的に閉じる。"""
        pool = getattr(self, "_par_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=True)
            except Exception:
                pass
            self._par_pool = None
        for f in getattr(self, "_par_fds", ()):
            try:
                f.close()
            except Exception:
                pass
        if hasattr(self, "_par_fds"):
            self._par_fds.clear()
        table = getattr(self, "_table", None)
        if table is not None:
            try:
                table.flush()
            except Exception:
                pass
            mm_obj = getattr(table, "_mmap", None)
            if mm_obj is not None:
                try:
                    mm_obj.close()
                except Exception:
                    pass
            self._table = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reopen_read_only(self) -> None:
        self.close()
        self._table = np.memmap(
            self.mmap_path, dtype=self.np_dtype, mode="r", shape=(self.num_embeddings, self.embedding_dim)
        )

    def _lookup_np(self, idx_flat: List[int]) -> np.ndarray:
        n_total = len(idx_flat)
        if self.cache_rows <= 0 or self._cache_data is None:
            gathered = np.array(self._table[idx_flat], copy=True)
            self.cache_misses += n_total
            self.ssd_rows_read += n_total
            return gathered

        lru_map = self._lru_map
        cache_data = self._cache_data

        slots = [0] * n_total
        miss_positions: Optional[List[int]] = None
        miss_rids_unique: Optional[Dict[int, int]] = None

        lru_get = lru_map.get
        lru_move = lru_map.move_to_end

        for i, rid in enumerate(idx_flat):
            slot = lru_get(rid)
            if slot is not None:
                slots[i] = slot
                lru_move(rid)
            else:
                if miss_positions is None:
                    miss_positions = [i]
                    miss_rids_unique = {rid: 0}
                else:
                    miss_positions.append(i)
                    if rid not in miss_rids_unique:  # type: ignore[operator]
                        miss_rids_unique[rid] = len(miss_rids_unique)  # type: ignore[index,arg-type]

        if miss_positions is None:
            self.cache_hits += n_total
            return cache_data[slots]

        n_miss_total = len(miss_positions)
        n_hit = n_total - n_miss_total
        self.cache_hits += n_hit
        self.cache_misses += n_miss_total

        assert miss_rids_unique is not None
        unique_rids = list(miss_rids_unique.keys())
        n_unique_miss = len(unique_rids)
        self.ssd_rows_read += n_unique_miss
        fetched = np.array(self._table[unique_rids], copy=True)

        if n_unique_miss <= self.cache_rows:
            rid_to_slot: Dict[int, int] = {}
            for u_idx, rid in enumerate(unique_rids):
                slot = self._alloc_slot_for_miss(rid)
                cache_data[slot] = fetched[u_idx]
                rid_to_slot[rid] = slot
            for pos in miss_positions:
                slots[pos] = rid_to_slot[idx_flat[pos]]
            return cache_data[slots]

        out_np = np.empty((n_total, self.embedding_dim), dtype=self.np_dtype)
        miss_set = set(miss_positions)
        hit_pos = [i for i in range(n_total) if i not in miss_set]
        if hit_pos:
            out_np[hit_pos] = cache_data[[slots[i] for i in hit_pos]]
        for pos in miss_positions:
            out_np[pos] = fetched[miss_rids_unique[idx_flat[pos]]]
        tail_start = n_unique_miss - self.cache_rows
        for u_idx in range(tail_start, n_unique_miss):
            rid = unique_rids[u_idx]
            slot = self._alloc_slot_for_miss(rid)
            cache_data[slot] = fetched[u_idx]
        return out_np

    def _ensure_par_reader(self) -> None:
        if self._par_pool is None:
            self._par_fds = [open(self.mmap_path, "rb", buffering=0) for _ in range(16)]
            self._par_pool = concurrent.futures.ThreadPoolExecutor(max_workers=16)

    def _par_read_row(self, fd_idx: int, rid: int) -> bytes:
        f = self._par_fds[fd_idx]
        f.seek(rid * self._par_row_bytes)
        return f.read(self._par_row_bytes)

    def start_lookup_ids(self, idx_flat: List[int]):
        n_total = len(idx_flat)
        if self.cache_rows <= 0 or self._cache_data is None:
            self._ensure_par_reader()
            assert self._par_pool is not None
            n_fds = len(self._par_fds)
            futs = [self._par_pool.submit(self._par_read_row, i % n_fds, rid) for i, rid in enumerate(idx_flat)]
            return (idx_flat, None, None, None, idx_flat, futs)

        lru_map = self._lru_map
        slots = [0] * n_total
        miss_positions: Optional[List[int]] = None
        miss_rids_unique: Optional[Dict[int, int]] = None
        lru_get = lru_map.get
        lru_move = lru_map.move_to_end

        for i, rid in enumerate(idx_flat):
            slot = lru_get(rid)
            if slot is not None:
                slots[i] = slot
                lru_move(rid)
            else:
                if miss_positions is None:
                    miss_positions = [i]
                    miss_rids_unique = {rid: 0}
                else:
                    miss_positions.append(i)
                    if rid not in miss_rids_unique:  # type: ignore[operator]
                        miss_rids_unique[rid] = len(miss_rids_unique)  # type: ignore[index,arg-type]

        if miss_positions is None:
            return (idx_flat, slots, None, None, None, None)

        assert miss_rids_unique is not None
        unique_rids = list(miss_rids_unique.keys())
        self._ensure_par_reader()
        assert self._par_pool is not None
        n_fds = len(self._par_fds)
        futs = [self._par_pool.submit(self._par_read_row, i % n_fds, rid) for i, rid in enumerate(unique_rids)]
        return (idx_flat, slots, miss_positions, miss_rids_unique, unique_rids, futs)

    def finish_lookup_into_bf16(self, pending, out_bf16_cpu: torch.Tensor) -> None:
        idx_flat, slots, miss_positions, miss_rids_unique, unique_rids, futs = pending
        n_total = len(idx_flat)
        if slots is None:
            raw_chunks = [fut.result() for fut in futs]
            row_b = self._par_row_bytes
            if all(len(c) == row_b for c in raw_chunks):
                fetched = np.frombuffer(b"".join(raw_chunks), dtype=self.np_dtype).reshape(n_total, self.embedding_dim)
            else:
                fetched = np.array(self._table[idx_flat], copy=True)
            self.cache_misses += n_total
            self.ssd_rows_read += n_total
            out_bf16_cpu.view(n_total, self.embedding_dim).copy_(torch.from_numpy(fetched))
            return

        cache_data = self._cache_data
        assert cache_data is not None
        if miss_positions is None:
            self.cache_hits += n_total
            out_bf16_cpu.view(n_total, self.embedding_dim).copy_(torch.from_numpy(cache_data[slots]))
            return

        n_miss_total = len(miss_positions)
        n_hit = n_total - n_miss_total
        self.cache_hits += n_hit
        self.cache_misses += n_miss_total

        n_unique_miss = len(unique_rids)
        self.ssd_rows_read += n_unique_miss
        raw_chunks = [fut.result() for fut in futs]
        row_b = self._par_row_bytes
        if all(len(c) == row_b for c in raw_chunks):
            fetched = np.frombuffer(b"".join(raw_chunks), dtype=self.np_dtype).reshape(n_unique_miss, self.embedding_dim)
        else:
            fetched = np.array(self._table[unique_rids], copy=True)

        if n_unique_miss <= self.cache_rows:
            rid_to_slot: Dict[int, int] = {}
            for u_idx, rid in enumerate(unique_rids):
                slot = self._alloc_slot_for_miss(rid)
                cache_data[slot] = fetched[u_idx]
                rid_to_slot[rid] = slot
            for pos in miss_positions:
                slots[pos] = rid_to_slot[idx_flat[pos]]
            out_np = cache_data[slots]
        else:
            out_np = np.empty((n_total, self.embedding_dim), dtype=self.np_dtype)
            miss_set = set(miss_positions)
            hit_pos = [i for i in range(n_total) if i not in miss_set]
            if hit_pos:
                out_np[hit_pos] = cache_data[[slots[i] for i in hit_pos]]
            for pos in miss_positions:
                out_np[pos] = fetched[miss_rids_unique[idx_flat[pos]]]
            tail_start = n_unique_miss - self.cache_rows
            for u_idx in range(tail_start, n_unique_miss):
                rid = unique_rids[u_idx]
                slot = self._alloc_slot_for_miss(rid)
                cache_data[slot] = fetched[u_idx]

        out_bf16_cpu.view(n_total, self.embedding_dim).copy_(torch.from_numpy(out_np))

    def lookup_ids_into_bf16(self, idx_flat: List[int], out_bf16_cpu: torch.Tensor) -> None:
        self.finish_lookup_into_bf16(self.start_lookup_ids(idx_flat), out_bf16_cpu)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_dev = input_ids.device
        orig_shape = input_ids.shape
        n_total = input_ids.numel()

        if n_total == 0:
            return torch.empty((*orig_shape, self.embedding_dim), dtype=self.output_dtype, device=orig_dev)

        idx_flat: List[int] = input_ids.detach().to("cpu").reshape(-1).tolist()
        out_np = self._lookup_np(idx_flat)
        out_t = torch.from_numpy(out_np).reshape(*orig_shape, self.embedding_dim)
        return out_t.to(device=orig_dev, dtype=self.output_dtype, non_blocking=(orig_dev.type == "cuda"))


def manage_ple_ngram_tables(
    model: nn.Module,
    mode: str = "mmap_disk",
    mmap_dir: str = "./qwen4_offload/ple_mmap",
    cache_rows: int = 65536,
    output_dtype: Optional[torch.dtype] = None,
) -> Tuple[int, List[MmapPLENgramEmbedding]]:
    if mode == "keep":
        return 0, []

    handled = 0
    mmap_modules: List[MmapPLENgramEmbedding] = []

    for mod_name, mod in model.named_modules():
        if isinstance(mod, Qwen4MoeTextNGramEmbedding) and isinstance(mod.ngram_embedding, nn.Embedding):
            full_name = f"{mod_name}.ngram_embedding" if mod_name else "ngram_embedding"
            if mode == "mmap_disk":
                mm_emb = MmapPLENgramEmbedding.from_embedding(
                    mod.ngram_embedding,
                    mmap_dir=mmap_dir,
                    name_tag=full_name,
                    output_dtype=output_dtype,
                    cache_rows=cache_rows,
                )
                mod.ngram_embedding = mm_emb
                mmap_modules.append(mm_emb)
                handled += 1
                _malloc_trim()
            elif mode == "cpu_ram":
                mod.ngram_embedding.to("cpu")
                handled += 1
        elif isinstance(mod, MmapPLENgramEmbedding):
            mmap_modules.append(mod)

    return handled, mmap_modules


# ---------------------------------------------------------------------------
# 4. ゼロOOM シャード単位ストリーミング `safetensors` -> INT4 + PLE SSD mmap ローダー
# ---------------------------------------------------------------------------

_PLE_SHARD_RE = re.compile(r"^(.*ple\.ple_embedding\.ngram_embedding)\.shard_(\d+)\.weight$")
_PLE_MERGED_RE = re.compile(r"^(.*ple\.ple_embedding\.ngram_embedding)\.weight$")
_EXPERT_INDIV_RE = re.compile(r"^(.*mlp\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


class StreamingSafetensorsQwen4Loader:
    """
    32GB DRAM マシンで `Qwen/Qwen4-35B-A3B` (BF16 113.6GB / FP8 60.2GB) を
    ロード時のピーク RAM 超過 (OOM Kill) なしで変換・起動するストリーミングローダー。
    """

    def __init__(
        self,
        model_id_or_dir: str,
        offload_dir: str,
        target_dtype: torch.dtype = torch.bfloat16,
        quantize_int4: bool = True,
        quantize_linear_int4: bool = True,
        moe_mmap: bool = False,
        skip_vision: bool = False,
        int4_group_size: int = 64,
        int4_min_features: int = 256,
        ple_cache_rows: int = 65536,
        ignore_mtp: bool = True,
        model_cls: Optional[type] = None,
    ):
        self.model_id_or_dir = model_id_or_dir
        self.offload_dir = offload_dir
        self.ple_mmap_dir = os.path.join(offload_dir, "ple_mmap")
        self.moe_mmap_dir = os.path.join(offload_dir, "moe_int4_mmap")
        self.target_dtype = target_dtype
        self.quantize_int4 = quantize_int4
        self.quantize_linear_int4 = quantize_linear_int4
        self.moe_mmap = moe_mmap
        self.skip_vision = skip_vision
        self.int4_group_size = int4_group_size
        self.int4_min_features = int4_min_features
        self.ple_cache_rows = ple_cache_rows
        self.ignore_mtp = ignore_mtp
        self.model_cls = model_cls
        os.makedirs(self.ple_mmap_dir, exist_ok=True)
        if self.moe_mmap:
            os.makedirs(self.moe_mmap_dir, exist_ok=True)

    def _resolve_index_and_shards(self) -> Tuple[Dict[str, str], bool]:
        if os.path.isdir(self.model_id_or_dir):
            idx_path = os.path.join(self.model_id_or_dir, "model.safetensors.index.json")
            single_path = os.path.join(self.model_id_or_dir, "model.safetensors")
            if os.path.exists(idx_path):
                with open(idx_path, "r", encoding="utf-8") as f:
                    return json.load(f)["weight_map"], True
            elif os.path.exists(single_path):
                with safe_open(single_path, framework="pt", device="cpu") as sf:
                    return {k: "model.safetensors" for k in sf.keys()}, True
            raise FileNotFoundError(f"safetensors が見つかりません: {self.model_id_or_dir}")

        from huggingface_hub import hf_hub_download

        try:
            idx_local = hf_hub_download(self.model_id_or_dir, "model.safetensors.index.json")
            with open(idx_local, "r", encoding="utf-8") as f:
                return json.load(f)["weight_map"], False
        except Exception:
            single_local = hf_hub_download(self.model_id_or_dir, "model.safetensors")
            with safe_open(single_local, framework="pt", device="cpu") as sf:
                return {k: "model.safetensors" for k in sf.keys()}, False

    def _get_shard_path(self, shard_rel: str, is_local: bool) -> str:
        if is_local:
            return os.path.join(self.model_id_or_dir, shard_rel)
        from huggingface_hub import hf_hub_download

        return hf_hub_download(self.model_id_or_dir, shard_rel)

    @staticmethod
    def _set_nested_param_or_buffer(model: nn.Module, key: str, tensor: torch.Tensor) -> bool:
        parts = key.split(".")
        mod: nn.Module = model
        for p in parts[:-1]:
            if not hasattr(mod, p):
                return False
            mod = getattr(mod, p)
        leaf = parts[-1]
        if leaf in mod._parameters:
            mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
            return True
        if leaf in mod._buffers:
            mod._buffers[leaf] = tensor
            return True
        return False

    @staticmethod
    def _reinit_non_persistent_buffers(model: nn.Module) -> None:
        for mod in model.modules():
            if isinstance(mod, Qwen4MoeTextNGramEmbedding):
                mod.layer_multipliers = nn.Buffer(
                    _build_layer_multipliers(mod.unigram_vocab_size, mod.ngram_size, mod.ple_layer_index, mod.seed)
                )
                mod.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(mod.head_vocab_sizes, dtype=torch.long))
                mod.ngram_heads_offsets = nn.Buffer(torch.tensor(mod.head_offsets, dtype=torch.long))
            elif hasattr(mod, "inv_freq") and isinstance(getattr(mod, "inv_freq"), torch.Tensor):
                if mod.inv_freq.device.type == "meta":
                    if hasattr(mod, "compute_default_rope_parameters") and hasattr(mod, "config"):
                        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
                        rope_type = getattr(mod, "rope_type", "default")
                        rope_fn = mod.compute_default_rope_parameters if rope_type == "default" else ROPE_INIT_FUNCTIONS[rope_type]
                        inv_freq, attn_factor = rope_fn(mod.config)
                        mod.inv_freq = nn.Buffer(inv_freq.to("cpu"), persistent=False)
                        if hasattr(mod, "original_inv_freq"):
                            mod.original_inv_freq = nn.Buffer(inv_freq.to("cpu").clone(), persistent=False)
                        if hasattr(mod, "attention_scaling"):
                            mod.attention_scaling = attn_factor
                    elif hasattr(mod, "rope_init_fn"):
                        inv_freq, attn_factor = mod.rope_init_fn(mod.config, device="cpu")
                        mod.register_buffer("inv_freq", inv_freq, persistent=False)
                        if hasattr(mod, "attention_scaling"):
                            mod.attention_scaling = attn_factor
                    else:
                        dim = mod.inv_freq.shape[0] * 2
                        theta = getattr(mod, "theta", 10000.0)
                        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
                        mod.register_buffer("inv_freq", inv_freq, persistent=False)

    def load(self) -> Tuple[nn.Module, Dict[str, Any]]:
        t0 = time.perf_counter()
        rss_start, _ = get_process_rss_mib()

        config = AutoConfig.from_pretrained(self.model_id_or_dir, trust_remote_code=True)
        model_cls = self.model_cls
        if model_cls is None:
            from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration
            arch_list = getattr(config, "architectures", []) or []
            if any("ForCausalLM" in a for a in arch_list) and not hasattr(config, "vision_config"):
                model_cls = Qwen4MoeForCausalLM
            else:
                model_cls = Qwen4MoeForConditionalGeneration

        with torch.device("meta"):
            model = model_cls(config)
        model.eval()

        ple_modules: Dict[str, MmapPLENgramEmbedding] = {}
        for mod_name, mod in model.named_modules():
            if isinstance(mod, Qwen4MoeTextNGramEmbedding) and isinstance(mod.ngram_embedding, nn.Embedding):
                full_key = f"{mod_name}.ngram_embedding" if mod_name else "ngram_embedding"
                mm_emb = MmapPLENgramEmbedding.from_embedding(
                    mod.ngram_embedding,
                    mmap_dir=self.ple_mmap_dir,
                    name_tag=full_key,
                    output_dtype=self.target_dtype,
                    cache_rows=self.ple_cache_rows,
                )
                mod.ngram_embedding = mm_emb
                ple_modules[full_key] = mm_emb

        int4_experts_map: Dict[str, UniversalInt4MoE] = {}
        int4_linear_map: Dict[str, UniversalInt4Linear] = {}
        if self.quantize_int4:
            for parent_name, parent in model.named_modules():
                for child_name, child in list(parent.named_children()):
                    full_name = f"{parent_name}.{child_name}" if parent_name else child_name
                    if isinstance(child, Qwen4MoeTextExperts):
                        q_exp = UniversalInt4MoE.from_experts(child, group_size=self.int4_group_size)
                        setattr(parent, child_name, q_exp)
                        int4_experts_map[full_name] = q_exp
                    elif (
                        self.quantize_linear_int4
                        and isinstance(child, nn.Linear)
                        and child.in_features >= self.int4_min_features
                        and child.out_features >= self.int4_min_features
                        and child_name not in ("gate", "lm_head")
                        and "router" not in child_name.lower()
                        and not (self.skip_vision and full_name.startswith("model.visual"))
                    ):
                        q_lin = UniversalInt4Linear.from_linear(child, group_size=self.int4_group_size)
                        setattr(parent, child_name, q_lin)
                        int4_linear_map[full_name] = q_lin

        moe_manifest_path = os.path.join(self.moe_mmap_dir, "moe_manifest.json")
        moe_already_ready = False
        if self.moe_mmap and int4_experts_map:
            if os.path.exists(moe_manifest_path):
                try:
                    with open(moe_manifest_path, "r", encoding="utf-8") as mf:
                        m_man = json.load(mf)
                    if (
                        m_man.get("source") == self.model_id_or_dir
                        and m_man.get("group_size") == self.int4_group_size
                        and len(m_man.get("layers", {})) == len(int4_experts_map)
                    ):
                        all_ok = True
                        for exp_key, q_exp in int4_experts_map.items():
                            safe_tag = exp_key.replace(".", "_")
                            for skey, (sh, np_dt) in q_exp._mmap_shapes().items():
                                p = os.path.join(self.moe_mmap_dir, f"moe_{safe_tag}_{skey}.bin")
                                exp_b = int(np.prod(sh)) * np.dtype(np_dt).itemsize
                                if not os.path.exists(p) or os.path.getsize(p) != exp_b:
                                    all_ok = False
                                    break
                            if not all_ok:
                                break
                        moe_already_ready = all_ok
                except Exception:
                    moe_already_ready = False
            for exp_key, q_exp in int4_experts_map.items():
                q_exp.attach_mmap_storage(self.moe_mmap_dir, exp_key, read_only=moe_already_ready)

        weight_map, is_local = self._resolve_index_and_shards()
        manifest_path = os.path.join(self.ple_mmap_dir, "ple_manifest.json")
        ple_already_ready = False
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as mf:
                    manifest = json.load(mf)
                if manifest.get("source") == self.model_id_or_dir and all(
                    os.path.exists(mm.mmap_path) and os.path.getsize(mm.mmap_path) == mm.num_embeddings * mm.embedding_dim * 2
                    for mm in ple_modules.values()
                ):
                    ple_already_ready = True
            except Exception:
                ple_already_ready = False

        ple_shard_keys: Dict[str, List[Tuple[int, str, str]]] = {}
        shard_to_keys: Dict[str, List[str]] = {}
        for k, shard_rel in weight_map.items():
            if self.ignore_mtp and k.startswith("mtp."):
                continue
            if self.skip_vision and k.startswith("model.visual."):
                continue
            shard_to_keys.setdefault(shard_rel, []).append(k)
            m_sh = _PLE_SHARD_RE.match(k)
            if m_sh:
                base_ple, shard_idx_str = m_sh.group(1), m_sh.group(2)
                ple_shard_keys.setdefault(base_ple, []).append((int(shard_idx_str), k, shard_rel))

        ple_shard_offsets: Dict[str, int] = {}
        for base_ple, items in ple_shard_keys.items():
            if base_ple not in ple_modules:
                continue
            items.sort(key=lambda x: x[0])
            num_e = ple_modules[base_ple].num_embeddings
            n_parts = len(items)
            base_chunk = num_e // n_parts
            rem = num_e % n_parts
            cur = 0
            for idx_pos, (_, key_name, _) in enumerate(items):
                ple_shard_offsets[key_name] = cur
                cur += base_chunk + (1 if idx_pos < rem else 0)

        ple_weight_scales: Dict[str, torch.Tensor] = {}
        if not ple_already_ready:
            for base_ple in ple_modules:
                ws_key = f"{base_ple}.weight_scale"
                if ws_key in weight_map:
                    ws_shard_path = self._get_shard_path(weight_map[ws_key], is_local)
                    with safe_open(ws_shard_path, framework="pt", device="cpu") as ws_sf:
                        ple_weight_scales[base_ple] = ws_sf.get_tensor(ws_key)

        pending_gate_up: Dict[Tuple[str, int], Dict[str, torch.Tensor]] = {}
        shards_processed = 0
        ple_shards_written = 0
        int4_experts_loaded = 0
        int4_linears_loaded = 0
        regular_tensors_loaded = 0
        total_shards = len(shard_to_keys)

        for shard_rel in sorted(shard_to_keys.keys()):
            keys = shard_to_keys[shard_rel]

            # PLE / MoE がすでに SSD mmap で再利用可能なら、不要なシャードはファイルを開かずにスキップ
            def _key_needs_load(k: str) -> bool:
                if k.endswith("_scale_inv") or k.endswith(".weight_scale_inv") or k.endswith(".weight_scale"):
                    return False
                if ple_already_ready and (_PLE_SHARD_RE.match(k) or _PLE_MERGED_RE.match(k)):
                    return False
                if moe_already_ready:
                    if (k.endswith(".gate_up_proj") or k.endswith(".down_proj")) and k.rsplit(".", 1)[0] in int4_experts_map:
                        return False
                    m_i = _EXPERT_INDIV_RE.match(k)
                    if m_i and m_i.group(1) in int4_experts_map:
                        return False
                return True

            if not any(_key_needs_load(k) for k in keys):
                shards_processed += 1
                continue

            shard_path = self._get_shard_path(shard_rel, is_local)
            key_set = set(keys)

            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for k in keys:
                    if k.endswith("_scale_inv") or k.endswith(".weight_scale_inv") or k.endswith(".weight_scale"):
                        continue

                    if moe_already_ready:
                        if (k.endswith(".gate_up_proj") or k.endswith(".down_proj")) and k.rsplit(".", 1)[0] in int4_experts_map:
                            continue
                        m_i_skip = _EXPERT_INDIV_RE.match(k)
                        if m_i_skip and m_i_skip.group(1) in int4_experts_map:
                            continue

                    scale_key = f"{k}_scale_inv"
                    if scale_key in key_set:
                        scale_t = sf.get_tensor(scale_key)
                    elif scale_key in weight_map:
                        sc_shard_path = self._get_shard_path(weight_map[scale_key], is_local)
                        with safe_open(sc_shard_path, framework="pt", device="cpu") as sc_sf:
                            scale_t = sc_sf.get_tensor(scale_key)
                    else:
                        scale_t = None

                    m_ple_sh = _PLE_SHARD_RE.match(k)
                    if m_ple_sh:
                        base_ple = m_ple_sh.group(1)
                        if base_ple in ple_modules and not ple_already_ready:
                            mm_mod = ple_modules[base_ple]
                            ple_sc = scale_t if scale_t is not None else ple_weight_scales.get(base_ple)
                            t = dequantize_fp8_tensor(sf.get_tensor(k), ple_sc)
                            start_row = ple_shard_offsets[k]
                            end_row = start_row + t.shape[0]
                            mm_mod._table[start_row:end_row] = t.to(torch.float16).numpy()
                            del t
                            ple_shards_written += 1
                        del scale_t
                        continue

                    m_ple_mg = _PLE_MERGED_RE.match(k)
                    if m_ple_mg:
                        base_ple = m_ple_mg.group(1)
                        if base_ple in ple_modules and not ple_already_ready:
                            mm_mod = ple_modules[base_ple]
                            ple_sc = scale_t if scale_t is not None else ple_weight_scales.get(base_ple)
                            sl = sf.get_slice(k)
                            total_rows = sl.get_shape()[0]
                            chunk = 65536
                            for start in range(0, total_rows, chunk):
                                end = min(start + chunk, total_rows)
                                part = dequantize_fp8_tensor(sl[start:end], ple_sc)
                                mm_mod._table[start:end] = part.to(torch.float16).numpy()
                                del part
                            ple_shards_written += 1
                        del scale_t
                        continue

                    if k.endswith(".gate_up_proj") or k.endswith(".down_proj"):
                        base_exp, proj_name = k.rsplit(".", 1)
                        if base_exp in int4_experts_map:
                            q_exp = int4_experts_map[base_exp]
                            sl = sf.get_slice(k)
                            num_e = sl.get_shape()[0]
                            for e in range(num_e):
                                sc_e = scale_t[e] if (scale_t is not None and scale_t.ndim == 3) else scale_t
                                w_e = dequantize_fp8_tensor(sl[e], sc_e)
                                if proj_name == "gate_up_proj":
                                    q_exp.quantize_expert_slice(e, gate_up_w=w_e)
                                else:
                                    q_exp.quantize_expert_slice(e, down_w=w_e)
                                del w_e
                            int4_experts_loaded += 1
                            del scale_t
                            continue

                    m_ind = _EXPERT_INDIV_RE.match(k)
                    if m_ind:
                        base_exp, e_idx_str, which = m_ind.group(1), m_ind.group(2), m_ind.group(3)
                        if base_exp in int4_experts_map:
                            e_idx = int(e_idx_str)
                            q_exp = int4_experts_map[base_exp]
                            w_e = dequantize_fp8_tensor(sf.get_tensor(k), scale_t)
                            if which == "down_proj":
                                q_exp.quantize_expert_slice(e_idx, down_w=w_e)
                            else:
                                pair = pending_gate_up.setdefault((base_exp, e_idx), {})
                                pair[which] = w_e
                                if "gate_proj" in pair and "up_proj" in pair:
                                    gu = torch.cat([pair["gate_proj"], pair["up_proj"]], dim=0)
                                    q_exp.quantize_expert_slice(e_idx, gate_up_w=gu)
                                    del pending_gate_up[(base_exp, e_idx)], gu
                            del scale_t
                            continue

                    if k.endswith(".weight"):
                        base_lin = k[:-7]
                        if base_lin in int4_linear_map:
                            q_lin = int4_linear_map[base_lin]
                            w = dequantize_fp8_tensor(sf.get_tensor(k), scale_t)
                            b_key = f"{base_lin}.bias"
                            b = sf.get_tensor(b_key) if b_key in key_set else None
                            q_lin.load_from_float_weight(w, b)
                            del w, b, scale_t
                            int4_linears_loaded += 1
                            continue
                    elif k.endswith(".bias"):
                        base_lin = k[:-5]
                        if base_lin in int4_linear_map:
                            q_lin = int4_linear_map[base_lin]
                            b = sf.get_tensor(k).to(torch.float16)
                            q_lin.register_buffer("bias", b)
                            del scale_t
                            continue

                    t = dequantize_fp8_tensor(sf.get_tensor(k), scale_t)
                    if t.is_floating_point() and not k.endswith("A_log"):
                        t = t.to(self.target_dtype)
                    self._set_nested_param_or_buffer(model, k, t)
                    del t, scale_t
                    regular_tensors_loaded += 1

            shards_processed += 1
            _malloc_trim()
            if total_shards >= 5:
                cur_rss, hwm_rss = get_process_rss_mib()
                print(
                    f"[StreamingLoader] Shard {shards_processed}/{total_shards} ({shard_rel}) | "
                    f"PLE={ple_shards_written} | Exp={int4_experts_loaded} | Lin={int4_linears_loaded} | "
                    f"RSS={cur_rss/1024:.2f} GiB (Peak {hwm_rss/1024:.2f} GiB)",
                    flush=True,
                )

        for mm_mod in ple_modules.values():
            mm_mod.reopen_read_only()
        if ple_modules and not ple_already_ready:
            with open(manifest_path, "w", encoding="utf-8") as mf:
                json.dump(
                    {
                        "source": self.model_id_or_dir,
                        "tables": {k: {"shape": [m.num_embeddings, m.embedding_dim]} for k, m in ple_modules.items()},
                    },
                    mf,
                    indent=2,
                )

        if self.moe_mmap and int4_experts_map:
            if not moe_already_ready:
                for q_exp in int4_experts_map.values():
                    q_exp.reopen_mmap_read_only()
                with open(moe_manifest_path, "w", encoding="utf-8") as mf:
                    json.dump(
                        {
                            "source": self.model_id_or_dir,
                            "group_size": self.int4_group_size,
                            "layers": {k: {"num_experts": m.num_experts} for k, m in int4_experts_map.items()},
                        },
                        mf,
                        indent=2,
                    )

        if hasattr(model, "tie_weights"):
            try:
                model.tie_weights()
            except Exception:
                pass
        self._reinit_non_persistent_buffers(model)
        _malloc_trim()

        remaining_meta = [
            name for name, p in model.named_parameters()
            if p.device.type == "meta" and not (self.skip_vision and name.startswith("model.visual."))
        ]
        if remaining_meta:
            print(
                f"[StreamingLoader WARNING] {len(remaining_meta)} parameter(s) remained on meta device "
                f"(first 5: {remaining_meta[:5]})",
                flush=True,
            )

        rss_end, hwm_end = get_process_rss_mib()
        report = {
            "load_sec": round(time.perf_counter() - t0, 3),
            "shards_processed": shards_processed,
            "ple_tables": len(ple_modules),
            "ple_shards_written": ple_shards_written,
            "ple_reused_from_disk": ple_already_ready,
            "moe_mmap_enabled": self.moe_mmap,
            "moe_reused_from_disk": moe_already_ready,
            "int4_experts_loaded": int4_experts_loaded,
            "int4_linears_loaded": int4_linears_loaded,
            "regular_tensors_loaded": regular_tensors_loaded,
            "remaining_meta_params": len(remaining_meta),
            "rss_start_mib": round(rss_start, 2),
            "rss_end_mib": round(rss_end, 2),
            "peak_rss_hwm_mib": round(hwm_end, 2),
        }
        return model, report


# ---------------------------------------------------------------------------
# 5. ゼロ同期・完全ベクトル化 + Copy-on-Flush ロールバック対応 Hopfield KV キャッシュ
# ---------------------------------------------------------------------------

@dataclass
class HopfieldCacheSnapshot:
    """VectorizedQwen4HopfieldCache の軽量スナップショット (Copy-on-Flush 方式)。"""
    total_tokens_seen: int
    sink_len: int
    recent_head: int
    recent_len: int
    num_l1: int
    num_l2: int
    l2_built_up_to: int
    flushed: bool = False
    saved_exact_k: Optional[torch.Tensor] = None
    saved_exact_v: Optional[torch.Tensor] = None
    saved_exact_lw: Optional[torch.Tensor] = None
    appended_k_chunks: List[torch.Tensor] = field(default_factory=list)
    appended_v_chunks: List[torch.Tensor] = field(default_factory=list)


class VectorizedQwen4HopfieldCache:
    """
    GPU同期ストール要因 (.tolist(), torch.nonzero(), torch.tensor(...),
    for h Pythonループ, 毎回の torch.stack) を完全撤廃した
    固定長リング/事前確保テンソル版 Modern Hopfield 階層 KV キャッシュ。
    さらに投機的検証向けの O(1) Copy-on-Flush snapshot() / rollback() と
    厳密因果 append_and_readout_multi() を統合。
    """

    def __init__(
        self,
        cfg: Qwen4PhotonConfig,
        beta: float,
        init_max_tokens: int = 8192,
    ):
        self.cfg = cfg
        self.beta = beta
        self.init_max_tokens = max(
            init_max_tokens,
            cfg.sink_tokens + cfg.recent_window + cfg.leaf_block_size * 4,
        )
        self.reset()

    def reset(self) -> None:
        cfg = self.cfg
        self.total_tokens_seen = 0
        self.last_read_entries = 0
        self.initialized = False
        self.h_kv = 0
        self.head_dim = 0
        self.input_dtype: Optional[torch.dtype] = None
        self.input_elem_size: int = 2
        self.buf_dtype: Optional[torch.dtype] = None
        self.device: Optional[torch.device] = None

        self.sink_len = 0
        self.recent_cap = cfg.recent_window + cfg.leaf_block_size
        self.exact_cap = cfg.sink_tokens + self.recent_cap
        self.recent_head = 0
        self.recent_len = 0

        self.num_l1 = 0
        self.num_l2 = 0
        self._l2_built_up_to = 0
        self._cap_l1 = 0
        self._cap_l2 = 0
        self._active_snapshot: Optional[HopfieldCacheSnapshot] = None

        self._exact_k: Optional[torch.Tensor] = None
        self._exact_v: Optional[torch.Tensor] = None
        self._exact_lw: Optional[torch.Tensor] = None

        self._leaf_kv: Optional[torch.Tensor] = None
        self._l1_kv: Optional[torch.Tensor] = None
        self._l1_w: Optional[torch.Tensor] = None
        self._l1_meta: Optional[torch.Tensor] = None

        self._l2_k: Optional[torch.Tensor] = None
        self._l2_v: Optional[torch.Tensor] = None
        self._l2_lw: Optional[torch.Tensor] = None
        self._l2_r: Optional[torch.Tensor] = None

        self._l2_group_offsets: Optional[torch.Tensor] = None
        self._arange_l1: Optional[torch.Tensor] = None
        self._head_l1_offsets: Optional[torch.Tensor] = None
        self._open_g_mask_buf: Optional[torch.Tensor] = None
        self._leaf_mask_buf: Optional[torch.Tensor] = None

    def _init_buffers(self, h_kv: int, head_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        cfg = self.cfg
        self.h_kv = h_kv
        self.head_dim = head_dim
        self.input_dtype = dtype
        self.input_elem_size = torch.empty((), dtype=dtype).element_size()
        self.buf_dtype = torch.float32 if device.type == "cpu" else dtype
        self.device = device

        bdt = self.buf_dtype
        self._exact_k = torch.empty((h_kv, self.exact_cap, head_dim), dtype=bdt, device=device)
        self._exact_v = torch.empty((h_kv, self.exact_cap, head_dim), dtype=bdt, device=device)
        self._exact_lw = torch.full((1, 1, self.exact_cap), float("-inf"), dtype=torch.float32, device=device)

        est_l1 = max(64, (self.init_max_tokens // cfg.leaf_block_size) + 16)
        est_l2 = max(16, (est_l1 // cfg.l2_group_blocks) + 8)
        self._alloc_l1(est_l1)
        self._alloc_l2(est_l2)

        self._l2_group_offsets = torch.arange(cfg.l2_group_blocks, dtype=torch.long, device=device)
        self.initialized = True

    def _alloc_l1(self, new_cap: int) -> None:
        cfg = self.cfg
        h_kv, d, bdt, dev = self.h_kv, self.head_dim, self.buf_dtype, self.device
        old_n = self.num_l1

        new_l1_kv = torch.empty((h_kv, new_cap, cfg.l1_atoms, 2 * d), dtype=bdt, device=dev)
        new_l1_w = torch.empty((h_kv, new_cap, cfg.l1_atoms), dtype=torch.float32, device=dev)
        new_l1_meta = torch.empty((h_kv, new_cap, 2, cfg.l1_atoms), dtype=torch.float32, device=dev)

        if old_n > 0:
            new_l1_kv[:, :old_n].copy_(self._l1_kv[:, :old_n])
            new_l1_w[:, :old_n].copy_(self._l1_w[:, :old_n])
            new_l1_meta[:, :old_n].copy_(self._l1_meta[:, :old_n])

        self._l1_kv = new_l1_kv
        self._l1_w = new_l1_w
        self._l1_meta = new_l1_meta

        if cfg.open_to_leaf:
            new_leaf_kv = torch.empty((h_kv, new_cap, cfg.leaf_block_size, 2 * d), dtype=bdt, device=dev)
            if old_n > 0:
                new_leaf_kv[:, :old_n].copy_(self._leaf_kv[:, :old_n])
            self._leaf_kv = new_leaf_kv

        self._cap_l1 = new_cap
        self._arange_l1 = torch.arange(new_cap, dtype=torch.long, device=dev)
        self._head_l1_offsets = (torch.arange(h_kv, dtype=torch.long, device=dev) * new_cap).unsqueeze(1)
        self._leaf_mask_buf = torch.zeros((h_kv, new_cap), dtype=torch.bool, device=dev)

    def _alloc_l2(self, new_cap: int) -> None:
        cfg = self.cfg
        h_kv, d, bdt, dev = self.h_kv, self.head_dim, self.buf_dtype, self.device
        old_n = self.num_l2

        new_l2_k = torch.empty((h_kv, new_cap, cfg.l2_atoms, d), dtype=bdt, device=dev)
        new_l2_v = torch.empty((h_kv, new_cap, cfg.l2_atoms, d), dtype=bdt, device=dev)
        new_l2_lw = torch.empty((h_kv, new_cap, cfg.l2_atoms), dtype=torch.float32, device=dev)
        new_l2_r = torch.empty((h_kv, new_cap, cfg.l2_atoms), dtype=torch.float32, device=dev)

        if old_n > 0:
            new_l2_k[:, :old_n].copy_(self._l2_k[:, :old_n])
            new_l2_v[:, :old_n].copy_(self._l2_v[:, :old_n])
            new_l2_lw[:, :old_n].copy_(self._l2_lw[:, :old_n])
            new_l2_r[:, :old_n].copy_(self._l2_r[:, :old_n])

        self._l2_k, self._l2_v = new_l2_k, new_l2_v
        self._l2_lw, self._l2_r = new_l2_lw, new_l2_r
        self._cap_l2 = new_cap
        self._open_g_mask_buf = torch.zeros((h_kv, new_cap), dtype=torch.bool, device=dev)

    def snapshot(self) -> HopfieldCacheSnapshot:
        """投機的検証直前の O(1) Copy-on-Flush スナップショット。"""
        snap = HopfieldCacheSnapshot(
            total_tokens_seen=self.total_tokens_seen,
            sink_len=self.sink_len,
            recent_head=self.recent_head,
            recent_len=self.recent_len,
            num_l1=self.num_l1,
            num_l2=self.num_l2,
            l2_built_up_to=self._l2_built_up_to,
        )
        if self.initialized and self.sink_len < self.cfg.sink_tokens:
            snap.saved_exact_lw = self._exact_lw.clone()
        self._active_snapshot = snap
        return snap

    @torch.no_grad()
    def rollback(self, snap: HopfieldCacheSnapshot, num_accepted: int) -> None:
        """snapshot() 以降に追加されたトークンのうち先頭 `num_accepted` 個を残して厳密巻き戻し。"""
        self._active_snapshot = None
        added = self.total_tokens_seen - snap.total_tokens_seen
        num_rejected = added - num_accepted
        if num_rejected <= 0:
            return

        # 高速パス: フラッシュ未発生かつ sink 充填済み -> リング末尾マスクを -inf に戻すのみ (O(num_rejected), ゼロコピー)
        if not snap.flushed and self.sink_len == snap.sink_len:
            new_recent_len = self.recent_len - num_rejected
            sink_t = self.cfg.sink_tokens
            cap = self.recent_cap
            for r_off in range(new_recent_len, self.recent_len):
                slot = sink_t + ((self.recent_head + r_off) % cap)
                self._exact_lw[:, :, slot] = float("-inf")
            self.recent_len = new_recent_len
            self.total_tokens_seen -= num_rejected
            return

        # 安全パス: フラッシュ発生時または sink 充填途中 -> 厳密復元 + 受容分リプレイ
        self.total_tokens_seen = snap.total_tokens_seen
        self.sink_len = snap.sink_len
        self.recent_head = snap.recent_head
        self.recent_len = snap.recent_len
        self.num_l1 = snap.num_l1
        self.num_l2 = snap.num_l2
        self._l2_built_up_to = snap.l2_built_up_to

        if snap.flushed and snap.saved_exact_k is not None:
            self._exact_k.copy_(snap.saved_exact_k)
            self._exact_v.copy_(snap.saved_exact_v)
            self._exact_lw.fill_(float("-inf"))
            if snap.sink_len > 0:
                self._exact_lw[:, :, : snap.sink_len] = 0.0
            if snap.recent_len > 0:
                sink_t = self.cfg.sink_tokens
                cap = self.recent_cap
                first = min(snap.recent_len, cap - snap.recent_head)
                self._exact_lw[:, :, sink_t + snap.recent_head : sink_t + snap.recent_head + first] = 0.0
                rem = snap.recent_len - first
                if rem > 0:
                    self._exact_lw[:, :, sink_t : sink_t + rem] = 0.0
        elif snap.saved_exact_lw is not None:
            self._exact_lw.copy_(snap.saved_exact_lw)

        if num_accepted > 0 and snap.appended_k_chunks:
            k_all = torch.cat(snap.appended_k_chunks, dim=1)[:, :num_accepted, :]
            v_all = torch.cat(snap.appended_v_chunks, dim=1)[:, :num_accepted, :]
            self.append(k_all, v_all)

    def _flush_oldest_block(self) -> None:
        # Copy-on-Flush: スナップショット有効時に初めてフラッシュが起きる直前だけ exact バッファを退避
        snap = self._active_snapshot
        if snap is not None and not snap.flushed and self.initialized:
            snap.saved_exact_k = self._exact_k.clone()
            snap.saved_exact_v = self._exact_v.clone()
            snap.saved_exact_lw = self._exact_lw.clone()
            snap.flushed = True

        cfg = self.cfg
        bsz = cfg.leaf_block_size
        sink_t = cfg.sink_tokens
        head = self.recent_head
        cap = self.recent_cap
        d = self.head_dim

        if head + bsz <= cap:
            start = sink_t + head
            blk_k = self._exact_k[:, start : start + bsz, :]
            blk_v = self._exact_v[:, start : start + bsz, :]
            self._exact_lw[:, :, start : start + bsz] = float("-inf")
        else:
            first = cap - head
            second = bsz - first
            s1, s2 = sink_t + head, sink_t
            blk_k = torch.cat([self._exact_k[:, s1 : s1 + first, :], self._exact_k[:, s2 : s2 + second, :]], dim=1)
            blk_v = torch.cat([self._exact_v[:, s1 : s1 + first, :], self._exact_v[:, s2 : s2 + second, :]], dim=1)
            self._exact_lw[:, :, s1 : s1 + first] = float("-inf")
            self._exact_lw[:, :, s2 : s2 + second] = float("-inf")

        self.recent_head = (head + bsz) % cap
        self.recent_len -= bsz

        if self.num_l1 >= self._cap_l1:
            self._alloc_l1(self._cap_l1 * 2)

        idx1 = self.num_l1
        if cfg.open_to_leaf:
            self._leaf_kv[:, idx1, :, :d].copy_(blk_k)
            self._leaf_kv[:, idx1, :, d:].copy_(blk_v)

        nope_start = int(getattr(cfg, "nope_start_dim", 64))
        use_anchor = bool(getattr(cfg, "use_hard_anchor", True))
        ka, va, wa, ra = modern_hopfield_compress_block_needle_aware(
            blk_k, blk_v, None, num_atoms=cfg.l1_atoms, beta=self.beta, num_iters=cfg.hopfield_iters,
            nope_start_dim=nope_start, use_hard_anchor=use_anchor,
        )
        if self.buf_dtype != self.input_dtype:
            ka = ka.to(self.input_dtype)
            va = va.to(self.input_dtype)
        self._l1_kv[:, idx1, :, :d].copy_(ka)
        self._l1_kv[:, idx1, :, d:].copy_(va)
        self._l1_w[:, idx1].copy_(wa)
        self._l1_meta[:, idx1, 0].copy_(torch.log(wa.clamp_min(1e-6)))
        self._l1_meta[:, idx1, 1].copy_(ra)
        self.num_l1 += 1

        while self.num_l1 - self._l2_built_up_to >= cfg.l2_group_blocks:
            if self.num_l2 >= self._cap_l2:
                self._alloc_l2(self._cap_l2 * 2)
            g0 = self._l2_built_up_to
            g1 = g0 + cfg.l2_group_blocks
            n_g = cfg.l2_group_blocks * cfg.l1_atoms
            gk = self._l1_kv[:, g0:g1, :, :d].reshape(self.h_kv, n_g, d)
            gv = self._l1_kv[:, g0:g1, :, d:].reshape(self.h_kv, n_g, d)
            gw = self._l1_w[:, g0:g1].reshape(self.h_kv, n_g)
            ka2, va2, wa2, r2 = modern_hopfield_compress_block_needle_aware(
                gk, gv, gw, num_atoms=cfg.l2_atoms, beta=self.beta, num_iters=cfg.hopfield_iters,
                nope_start_dim=nope_start, use_hard_anchor=use_anchor,
            )
            if self.buf_dtype != self.input_dtype:
                ka2 = ka2.to(self.input_dtype)
                va2 = va2.to(self.input_dtype)
            idx2 = self.num_l2
            self._l2_k[:, idx2].copy_(ka2)
            self._l2_v[:, idx2].copy_(va2)
            self._l2_lw[:, idx2].copy_(torch.log(wa2.clamp_min(1e-6)))
            self._l2_r[:, idx2].copy_(r2)
            self.num_l2 += 1
            self._l2_built_up_to = g1

    @torch.no_grad()
    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        snap = self._active_snapshot
        if snap is not None:
            snap.appended_k_chunks.append(k_new.clone())
            snap.appended_v_chunks.append(v_new.clone())

        h_kv, s, d = k_new.shape
        if not self.initialized:
            self._init_buffers(h_kv, d, k_new.dtype, k_new.device)
        self.total_tokens_seen += s

        cfg = self.cfg
        sink_t = cfg.sink_tokens
        cap = self.recent_cap

        if s == 1 and self.sink_len == sink_t:
            wpos = sink_t + ((self.recent_head + self.recent_len) % cap)
            self._exact_k[:, wpos : wpos + 1, :].copy_(k_new)
            self._exact_v[:, wpos : wpos + 1, :].copy_(v_new)
            self._exact_lw[:, :, wpos] = 0.0
            self.recent_len += 1
            if self.recent_len >= cap:
                self._flush_oldest_block()
            return

        idx = 0
        if self.sink_len < sink_t:
            take = min(sink_t - self.sink_len, s)
            self._exact_k[:, self.sink_len : self.sink_len + take, :].copy_(k_new[:, :take, :])
            self._exact_v[:, self.sink_len : self.sink_len + take, :].copy_(v_new[:, :take, :])
            self._exact_lw[:, :, self.sink_len : self.sink_len + take] = 0.0
            self.sink_len += take
            idx += take

        while idx < s:
            space = cap - self.recent_len
            take = min(space, s - idx)
            w_ring = (self.recent_head + self.recent_len) % cap
            first = min(take, cap - w_ring)
            pos1 = sink_t + w_ring
            self._exact_k[:, pos1 : pos1 + first, :].copy_(k_new[:, idx : idx + first, :])
            self._exact_v[:, pos1 : pos1 + first, :].copy_(v_new[:, idx : idx + first, :])
            self._exact_lw[:, :, pos1 : pos1 + first] = 0.0
            if take > first:
                rem = take - first
                self._exact_k[:, sink_t : sink_t + rem, :].copy_(k_new[:, idx + first : idx + take, :])
                self._exact_v[:, sink_t : sink_t + rem, :].copy_(v_new[:, idx + first : idx + take, :])
                self._exact_lw[:, :, sink_t : sink_t + rem] = 0.0
            self.recent_len += take
            idx += take
            if self.recent_len >= cap:
                self._flush_oldest_block()

    def full_kv_bytes(self) -> int:
        return 2 * self.h_kv * self.total_tokens_seen * self.head_dim * self.input_elem_size if self.initialized else 0

    def hierarchy_kv_bytes(self) -> int:
        if not self.initialized:
            return 0
        n = self.sink_len + self.recent_len + self.num_l1 * self.cfg.l1_atoms + self.num_l2 * self.cfg.l2_atoms
        return 2 * self.h_kv * n * self.head_dim * self.input_elem_size

    def decode_read_bytes(self) -> int:
        return 2 * self.h_kv * self.last_read_entries * self.head_dim * self.input_elem_size if self.initialized else 0

    @torch.no_grad()
    def top_down_readout(self, q: torch.Tensor, scaling: float) -> torch.Tensor:
        h_q, _, d = q.shape
        h_kv = self.h_kv
        kv_groups = h_q // h_kv
        cfg = self.cfg
        bdt = self.buf_dtype
        need_logit_cast = bdt != torch.float32

        qf = q.float().view(h_kv, kv_groups, d)
        q_mat = (qf * scaling).to(bdt) if need_logit_cast else (qf * scaling)
        exact_entries = self.sink_len + self.recent_len

        if self.num_l1 == 0:
            self.last_read_entries = exact_entries
            ex_k = self._exact_k[:, :exact_entries, :]
            ex_v = self._exact_v[:, :exact_entries, :]
            logits = torch.bmm(q_mat, ex_k.transpose(1, 2))
            if need_logit_cast:
                logits = logits.float()
            probs = F.softmax(logits, dim=-1)
            if need_logit_cast:
                probs = probs.to(bdt)
            return torch.bmm(probs, ex_v).reshape(h_q, 1, d).to(q.dtype)

        # 1. Exact (Sink + Ring Recent) ロジット: ゼロコピー & 固定シェイプ
        exact_logits = torch.bmm(q_mat, self._exact_k.transpose(1, 2))
        if need_logit_cast:
            exact_logits = exact_logits.float()
        exact_logits.add_(self._exact_lw)

        q_ng_4d = (qf.norm(p=2, dim=-1) * cfg.router_radius_gamma).unsqueeze(-1).unsqueeze(-1)

        logits_parts = [exact_logits]
        split_sizes = [self.exact_cap]
        read_entries = exact_entries

        num_g2 = self.num_l2
        num_l1 = self.num_l1
        tail_l1_start = self._l2_built_up_to

        has_closed_l2 = False
        l2_v_flat: Optional[torch.Tensor] = None
        cand_idx_parts = []

        # 2. Level 2 ルーティング (全ヘッド並列・ゼロ同期)
        if num_g2 > 0:
            a2 = cfg.l2_atoms
            n_l2_atoms = num_g2 * a2
            l2_k_flat = self._l2_k[:, :num_g2].reshape(h_kv, n_l2_atoms, d)
            l2_lw = self._l2_lw[:, :num_g2]
            l2_r = self._l2_r[:, :num_g2]

            l2_dots = torch.bmm(q_mat, l2_k_flat.transpose(1, 2))
            if need_logit_cast:
                l2_dots = l2_dots.float()
            l2_dots_4d = l2_dots.view(h_kv, kv_groups, num_g2, a2)
            nope_start = int(getattr(cfg, "nope_start_dim", 64))
            if bool(getattr(cfg, "use_nope_routing", True)) and 0 < nope_start < d:
                l2_route_dots = torch.bmm(q_mat[..., nope_start:], l2_k_flat[..., nope_start:].transpose(1, 2))
                if need_logit_cast:
                    l2_route_dots = l2_route_dots.float()
                l2_route_4d = l2_route_dots.view(h_kv, kv_groups, num_g2, a2)
                group_scores = (l2_route_4d + (qf[..., nope_start:].norm(p=2, dim=-1) * cfg.router_radius_gamma).unsqueeze(-1).unsqueeze(-1) * l2_r.unsqueeze(1)).amax(dim=(1, 3))
            else:
                group_scores = (l2_dots_4d + q_ng_4d * l2_r.unsqueeze(1)).amax(dim=(1, 3))

            k_open = max(1, min(num_g2, int(math.ceil(num_g2 * cfg.router_open_l2_ratio))))
            open_g_idx = torch.topk(group_scores, k=k_open, dim=-1, sorted=False).indices

            if k_open < num_g2:
                has_closed_l2 = True
                l2_v_flat = self._l2_v[:, :num_g2].reshape(h_kv, n_l2_atoms, d)
                open_g_mask = self._open_g_mask_buf[:, :num_g2]
                open_g_mask.zero_()
                open_g_mask.scatter_(1, open_g_idx, True)

                l2_dots_4d.add_(l2_lw.unsqueeze(1))
                l2_dots_4d.masked_fill_(open_g_mask[:, None, :, None], float("-inf"))
                logits_parts.append(l2_dots)
                split_sizes.append(n_l2_atoms)
                read_entries += (num_g2 - k_open) * a2

            open_l1_idx = (
                open_g_idx.unsqueeze(-1) * cfg.l2_group_blocks + self._l2_group_offsets
            ).reshape(h_kv, k_open * cfg.l2_group_blocks)
            cand_idx_parts.append(open_l1_idx)

        if tail_l1_start < num_l1:
            tail_idx = self._arange_l1[tail_l1_start:num_l1].unsqueeze(0).expand(h_kv, -1)
            cand_idx_parts.append(tail_idx)

        # 3. Level 1 & Leaf ルーティング (全ヘッド並列・ゼロ同期・index_select半減)
        has_rem_l1 = False
        has_leaf = False
        l1_v_flat: Optional[torch.Tensor] = None
        leaf_v_flat: Optional[torch.Tensor] = None

        if cand_idx_parts:
            cand_l1_idx = cand_idx_parts[0] if len(cand_idx_parts) == 1 else torch.cat(cand_idx_parts, dim=1)
            num_cand = cand_l1_idx.shape[1]
            a1 = cfg.l1_atoms
            n_l1_atoms = num_cand * a1
            cap_l1 = self._cap_l1

            flat_l1_idx = (self._head_l1_offsets + cand_l1_idx).reshape(-1)
            l1_kv_c = torch.index_select(
                self._l1_kv.view(h_kv * cap_l1, a1, 2 * d), 0, flat_l1_idx
            ).view(h_kv, n_l1_atoms, 2 * d)
            l1_k_c, l1_v_c = l1_kv_c.split(d, dim=-1)

            l1_meta_c = torch.index_select(
                self._l1_meta.view(h_kv * cap_l1, 2, a1), 0, flat_l1_idx
            ).view(h_kv, num_cand, 2, a1)
            l1_lw_c = l1_meta_c[:, :, 0, :]

            l1_dots = torch.bmm(q_mat, l1_k_c.transpose(1, 2))
            if need_logit_cast:
                l1_dots = l1_dots.float()
            l1_dots_4d = l1_dots.view(h_kv, kv_groups, num_cand, a1)

            if cfg.open_to_leaf:
                has_leaf = True
                l1_r_c = l1_meta_c[:, :, 1, :]
                nope_start = int(getattr(cfg, "nope_start_dim", 64))
                if bool(getattr(cfg, "use_nope_routing", True)) and 0 < nope_start < d:
                    l1_route_dots = torch.bmm(q_mat[..., nope_start:], l1_k_c[..., nope_start:].transpose(1, 2))
                    if need_logit_cast:
                        l1_route_dots = l1_route_dots.float()
                    l1_route_4d = l1_route_dots.view(h_kv, kv_groups, num_cand, a1)
                    blk_scores = (l1_route_4d + (qf[..., nope_start:].norm(p=2, dim=-1) * cfg.router_radius_gamma).unsqueeze(-1).unsqueeze(-1) * l1_r_c.unsqueeze(1)).amax(dim=(1, 3))
                else:
                    blk_scores = (l1_dots_4d + q_ng_4d * l1_r_c.unsqueeze(1)).amax(dim=(1, 3))

                k_leaf = min(num_cand, cfg.router_open_leaf_blocks)
                top_local = torch.topk(blk_scores, k=k_leaf, dim=-1, sorted=False).indices

                if k_leaf < num_cand:
                    has_rem_l1 = True
                    l1_v_flat = l1_v_c
                    leaf_mask = self._leaf_mask_buf[:, :num_cand]
                    leaf_mask.zero_()
                    leaf_mask.scatter_(1, top_local, True)

                    l1_dots_4d.add_(l1_lw_c.unsqueeze(1))
                    l1_dots_4d.masked_fill_(leaf_mask[:, None, :, None], float("-inf"))
                    logits_parts.append(l1_dots)
                    split_sizes.append(n_l1_atoms)
                    read_entries += (num_cand - k_leaf) * a1

                leaf_ids = torch.gather(cand_l1_idx, 1, top_local)
                flat_leaf_idx = (self._head_l1_offsets + leaf_ids).reshape(-1)
                n_leaf_tokens = k_leaf * cfg.leaf_block_size
                leaf_kv = torch.index_select(
                    self._leaf_kv.view(h_kv * cap_l1, cfg.leaf_block_size, 2 * d), 0, flat_leaf_idx
                ).view(h_kv, n_leaf_tokens, 2 * d)
                leaf_k_flat, leaf_v_flat = leaf_kv.split(d, dim=-1)
                leaf_dots = torch.bmm(q_mat, leaf_k_flat.transpose(1, 2))
                if need_logit_cast:
                    leaf_dots = leaf_dots.float()
                logits_parts.append(leaf_dots)
                split_sizes.append(n_leaf_tokens)
                read_entries += n_leaf_tokens
            else:
                has_rem_l1 = True
                l1_v_flat = l1_v_c
                l1_dots_4d.add_(l1_lw_c.unsqueeze(1))
                logits_parts.append(l1_dots)
                split_sizes.append(n_l1_atoms)
                read_entries += n_l1_atoms

        # 4. ロジット空間のみの単一 Softmax -> split -> bmm / baddbmm_ 融合加算
        all_logits = logits_parts[0] if len(logits_parts) == 1 else torch.cat(logits_parts, dim=-1)
        all_probs = F.softmax(all_logits, dim=-1)
        if need_logit_cast:
            all_probs = all_probs.to(bdt)
        prob_parts = all_probs.split(split_sizes, dim=-1)

        p_idx = 0
        out = torch.bmm(prob_parts[p_idx], self._exact_v)
        p_idx += 1
        if has_closed_l2:
            out.baddbmm_(prob_parts[p_idx], l2_v_flat)
            p_idx += 1
        if has_rem_l1:
            out.baddbmm_(prob_parts[p_idx], l1_v_flat)
            p_idx += 1
        if has_leaf:
            out.baddbmm_(prob_parts[p_idx], leaf_v_flat)

        self.last_read_entries = read_entries
        return out.reshape(h_q, 1, d).to(q.dtype)

    @torch.no_grad()
    def append_and_readout_multi(
        self,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        """
        チャンクプリフィル & 投機的検証用: q (H_q, q_len, D), k_new/v_new (H_kv, q_len, D) を厳密因果で追加＆読み出し。
        - T <= 4 または Copy-on-Flush スナップショット有効時: 1トークン逐次 `append + top_down_readout` と 100% 厳密一致を維持。
        - 長文プリフィル (q_len > 4 かつ スナップショット無効時): タイル分割 Single-Softmax + 一括 `append` で高速化。
        """
        q_len = q.shape[1]
        if q_len == 1:
            self.append(k_new, v_new)
            return self.top_down_readout(q, scaling=scaling)

        if q_len <= 4 or self._active_snapshot is not None:
            outs = []
            for t in range(q_len):
                self.append(k_new[:, t : t + 1, :], v_new[:, t : t + 1, :])
                outs.append(self.top_down_readout(q[:, t : t + 1, :], scaling=scaling))
            return torch.cat(outs, dim=1)

        h_q, _, d = q.shape
        h_kv = k_new.shape[0]
        if not self.initialized:
            self._init_buffers(h_kv, d, k_new.dtype, k_new.device)
        kv_groups = h_q // h_kv
        cfg = self.cfg
        bdt = self.buf_dtype
        need_logit_cast = bdt != torch.float32

        k_cur = k_new.to(bdt) if k_new.dtype != bdt else k_new
        v_cur = v_new.to(bdt) if v_new.dtype != bdt else v_new
        out_all = torch.empty((h_q, q_len, d), dtype=q.dtype, device=q.device)

        exact_entries = self.sink_len + self.recent_len
        if self.num_l1 == 0:
            q_tile = 16 if exact_entries > 2048 else 32
            ex_k = self._exact_k[:, :exact_entries, :]
            ex_v = self._exact_v[:, :exact_entries, :]
            for qi in range(0, q_len, q_tile):
                qj = min(qi + q_tile, q_len)
                qs = qj - qi
                q_sub = q[:, qi:qj, :].float().view(h_kv, kv_groups, qs, d)
                q_mat = ((q_sub * scaling).to(bdt) if need_logit_cast else (q_sub * scaling)).reshape(h_kv, kv_groups * qs, d)

                ex_logits = torch.bmm(q_mat, ex_k.transpose(1, 2))
                cur_logits = torch.bmm(q_mat, k_cur[:, :qj, :].transpose(1, 2))
                if need_logit_cast:
                    ex_logits = ex_logits.float()
                    cur_logits = cur_logits.float()

                c_mask = torch.ones((qs, qj), dtype=torch.bool, device=q.device)
                c_mask[:, qi:] = torch.tril(torch.ones((qs, qs), dtype=torch.bool, device=q.device))
                cur_logits.view(h_kv, kv_groups, qs, qj).masked_fill_(~c_mask, float("-inf"))

                all_logits = torch.cat([ex_logits, cur_logits], dim=-1) if exact_entries > 0 else cur_logits
                all_probs = F.softmax(all_logits, dim=-1)
                if need_logit_cast:
                    all_probs = all_probs.to(bdt)

                if exact_entries > 0:
                    p_ex, p_cur = all_probs.split([exact_entries, qj], dim=-1)
                    out_t = torch.bmm(p_ex, ex_v)
                    out_t.baddbmm_(p_cur, v_cur[:, :qj, :])
                else:
                    out_t = torch.bmm(all_probs, v_cur[:, :qj, :])
                out_all[:, qi:qj, :].copy_(out_t.view(h_q, qs, d).to(q.dtype))

            self.last_read_entries = exact_entries + q_len
            self.append(k_new, v_new)
            return out_all

        num_g2 = self.num_l2
        num_l1 = self.num_l1
        tail_l1_start = self._l2_built_up_to
        nope_start = int(getattr(cfg, "nope_start_dim", 64))
        use_nope = bool(getattr(cfg, "use_nope_routing", True)) and 0 < nope_start < d
        a1, a2 = cfg.l1_atoms, cfg.l2_atoms
        if num_g2 > 0:
            n_l2_atoms = num_g2 * a2
            l2_k_flat = self._l2_k[:, :num_g2].reshape(h_kv, n_l2_atoms, d)
            l2_v_flat = self._l2_v[:, :num_g2].reshape(h_kv, n_l2_atoms, d)
            l2_lw = self._l2_lw[:, :num_g2]
            l2_r = self._l2_r[:, :num_g2]
            k_open = max(1, min(num_g2, int(math.ceil(num_g2 * cfg.router_open_l2_ratio))))

        q_tile = 32
        last_read = exact_entries + q_len
        for qi in range(0, q_len, q_tile):
            qj = min(qi + q_tile, q_len)
            qs = qj - qi
            q_sub = q[:, qi:qj, :].float().view(h_kv, kv_groups, qs, d)
            q_mat = ((q_sub * scaling).to(bdt) if need_logit_cast else (q_sub * scaling)).reshape(h_kv, kv_groups * qs, d)

            exact_logits = torch.bmm(q_mat, self._exact_k.transpose(1, 2))
            if need_logit_cast:
                exact_logits = exact_logits.float()
            exact_logits.add_(self._exact_lw)

            logits_parts = [exact_logits]
            split_sizes = [self.exact_cap]
            v_parts = [self._exact_v]
            read_entries = exact_entries + qj

            if use_nope:
                q_ng_r = (q_sub[..., nope_start:].norm(p=2, dim=-1) * cfg.router_radius_gamma).reshape(h_kv, kv_groups * qs, 1, 1)
            else:
                q_ng_r = (q_sub.norm(p=2, dim=-1) * cfg.router_radius_gamma).reshape(h_kv, kv_groups * qs, 1, 1)

            cand_idx_parts = []
            if num_g2 > 0:
                l2_dots = torch.bmm(q_mat, l2_k_flat.transpose(1, 2))
                if need_logit_cast:
                    l2_dots = l2_dots.float()
                l2_dots_4d = l2_dots.view(h_kv, kv_groups * qs, num_g2, a2)
                if use_nope:
                    l2_route_dots = torch.bmm(q_mat[..., nope_start:], l2_k_flat[..., nope_start:].transpose(1, 2))
                    if need_logit_cast:
                        l2_route_dots = l2_route_dots.float()
                    l2_route_4d = l2_route_dots.view(h_kv, kv_groups * qs, num_g2, a2)
                    group_scores = (l2_route_4d + q_ng_r * l2_r.unsqueeze(1)).amax(dim=(1, 3))
                else:
                    group_scores = (l2_dots_4d + q_ng_r * l2_r.unsqueeze(1)).amax(dim=(1, 3))

                open_g_idx = torch.topk(group_scores, k=k_open, dim=-1, sorted=False).indices
                if k_open < num_g2:
                    open_g_mask = self._open_g_mask_buf[:, :num_g2]
                    open_g_mask.zero_()
                    open_g_mask.scatter_(1, open_g_idx, True)
                    l2_dots_4d.add_(l2_lw.unsqueeze(1))
                    l2_dots_4d.masked_fill_(open_g_mask[:, None, :, None], float("-inf"))
                    logits_parts.append(l2_dots)
                    split_sizes.append(n_l2_atoms)
                    v_parts.append(l2_v_flat)
                    read_entries += (num_g2 - k_open) * a2

                open_l1_idx = (open_g_idx.unsqueeze(-1) * cfg.l2_group_blocks + self._l2_group_offsets).reshape(h_kv, k_open * cfg.l2_group_blocks)
                cand_idx_parts.append(open_l1_idx)

            if tail_l1_start < num_l1:
                tail_idx = self._arange_l1[tail_l1_start:num_l1].unsqueeze(0).expand(h_kv, -1)
                cand_idx_parts.append(tail_idx)

            if cand_idx_parts:
                cand_l1_idx = cand_idx_parts[0] if len(cand_idx_parts) == 1 else torch.cat(cand_idx_parts, dim=1)
                num_cand = cand_l1_idx.shape[1]
                n_l1_atoms = num_cand * a1
                cap_l1 = self._cap_l1

                flat_l1_idx = (self._head_l1_offsets + cand_l1_idx).reshape(-1)
                l1_kv_c = torch.index_select(
                    self._l1_kv.view(h_kv * cap_l1, a1, 2 * d), 0, flat_l1_idx
                ).view(h_kv, n_l1_atoms, 2 * d)
                l1_k_c, l1_v_c = l1_kv_c.split(d, dim=-1)
                l1_meta_c = torch.index_select(
                    self._l1_meta.view(h_kv * cap_l1, 2, a1), 0, flat_l1_idx
                ).view(h_kv, num_cand, 2, a1)
                l1_lw_c = l1_meta_c[:, :, 0, :]

                l1_dots = torch.bmm(q_mat, l1_k_c.transpose(1, 2))
                if need_logit_cast:
                    l1_dots = l1_dots.float()
                l1_dots_4d = l1_dots.view(h_kv, kv_groups * qs, num_cand, a1)

                if cfg.open_to_leaf:
                    l1_r_c = l1_meta_c[:, :, 1, :]
                    if use_nope:
                        l1_route_dots = torch.bmm(q_mat[..., nope_start:], l1_k_c[..., nope_start:].transpose(1, 2))
                        if need_logit_cast:
                            l1_route_dots = l1_route_dots.float()
                        l1_route_4d = l1_route_dots.view(h_kv, kv_groups * qs, num_cand, a1)
                        blk_scores = (l1_route_4d + q_ng_r * l1_r_c.unsqueeze(1)).amax(dim=(1, 3))
                    else:
                        blk_scores = (l1_dots_4d + q_ng_r * l1_r_c.unsqueeze(1)).amax(dim=(1, 3))

                    k_leaf = min(num_cand, cfg.router_open_leaf_blocks)
                    top_local = torch.topk(blk_scores, k=k_leaf, dim=-1, sorted=False).indices
                    if k_leaf < num_cand:
                        leaf_mask = self._leaf_mask_buf[:, :num_cand]
                        leaf_mask.zero_()
                        leaf_mask.scatter_(1, top_local, True)
                        l1_dots_4d.add_(l1_lw_c.unsqueeze(1))
                        l1_dots_4d.masked_fill_(leaf_mask[:, None, :, None], float("-inf"))
                        logits_parts.append(l1_dots)
                        split_sizes.append(n_l1_atoms)
                        v_parts.append(l1_v_c)
                        read_entries += (num_cand - k_leaf) * a1

                    leaf_ids = torch.gather(cand_l1_idx, 1, top_local)
                    flat_leaf_idx = (self._head_l1_offsets + leaf_ids).reshape(-1)
                    n_leaf_tokens = k_leaf * cfg.leaf_block_size
                    leaf_kv = torch.index_select(
                        self._leaf_kv.view(h_kv * cap_l1, cfg.leaf_block_size, 2 * d), 0, flat_leaf_idx
                    ).view(h_kv, n_leaf_tokens, 2 * d)
                    leaf_k_flat, leaf_v_flat = leaf_kv.split(d, dim=-1)
                    leaf_dots = torch.bmm(q_mat, leaf_k_flat.transpose(1, 2))
                    if need_logit_cast:
                        leaf_dots = leaf_dots.float()
                    logits_parts.append(leaf_dots)
                    split_sizes.append(n_leaf_tokens)
                    v_parts.append(leaf_v_flat)
                    read_entries += n_leaf_tokens
                else:
                    l1_dots_4d.add_(l1_lw_c.unsqueeze(1))
                    logits_parts.append(l1_dots)
                    split_sizes.append(n_l1_atoms)
                    v_parts.append(l1_v_c)
                    read_entries += n_l1_atoms

            cur_logits = torch.bmm(q_mat, k_cur[:, :qj, :].transpose(1, 2))
            if need_logit_cast:
                cur_logits = cur_logits.float()
            c_mask = torch.ones((qs, qj), dtype=torch.bool, device=q.device)
            c_mask[:, qi:] = torch.tril(torch.ones((qs, qs), dtype=torch.bool, device=q.device))
            cur_logits.view(h_kv, kv_groups, qs, qj).masked_fill_(~c_mask, float("-inf"))
            logits_parts.append(cur_logits)
            split_sizes.append(qj)
            v_parts.append(v_cur[:, :qj, :])

            all_logits = logits_parts[0] if len(logits_parts) == 1 else torch.cat(logits_parts, dim=-1)
            all_probs = F.softmax(all_logits, dim=-1)
            if need_logit_cast:
                all_probs = all_probs.to(bdt)
            prob_parts = all_probs.split(split_sizes, dim=-1)

            out_t = torch.bmm(prob_parts[0], v_parts[0])
            for pi in range(1, len(prob_parts)):
                out_t.baddbmm_(prob_parts[pi], v_parts[pi])
            out_all[:, qi:qj, :].copy_(out_t.view(h_q, qs, d).to(q.dtype))
            last_read = read_entries

        self.last_read_entries = last_read
        self.append(k_new, v_new)
        return out_all


# 後方互換エイリアス
FastQwen4HopfieldCache = VectorizedQwen4HopfieldCache


# ---------------------------------------------------------------------------
# 6. 非CUDA GPU 向け Gated DeltaNet 高速化 & Qwen4MoeTextAttention パッチ
# ---------------------------------------------------------------------------

def fast_gated_delta_rule_non_cuda(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    return_intermediate_states: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor | List[torch.Tensor]]]:
    """
    flash-linear-attention (CUDA Triton) 非対応の MPS / XPU / ROCm / DirectML / CPU 向け
    高速 Gated Delta Rule (GEMV `torch.matmul` + in-place `mul_` / `addcmul_`, 実測 6.76x 高速化)。
    """
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]

    if num_k_heads != num_v_heads:
        rep = num_v_heads // num_k_heads
        query = query.repeat_interleave(rep, dim=2)
        key = key.repeat_interleave(rep, dim=2)

    q = query.transpose(1, 2).to(torch.float32)
    k = key.transpose(1, 2).to(torch.float32)
    v = value.transpose(1, 2).to(torch.float32)
    b = beta.transpose(1, 2).to(torch.float32)
    decay_exp = g.transpose(1, 2).to(torch.float32).exp()

    if use_qk_l2norm_in_kernel:
        q = l2norm(q, dim=-1, eps=1e-6)
        k = l2norm(k, dim=-1, eps=1e-6)

    q = q * (k_head_dim ** -0.5)

    if initial_state is None:
        state = torch.zeros(
            (batch_size, num_v_heads, k_head_dim, v_head_dim),
            dtype=torch.float32,
            device=v.device,
        )
    else:
        state = initial_state.to(dtype=torch.float32, device=v.device).clone()

    core_attn_out = torch.empty_like(v)
    intermediates: List[torch.Tensor] = []

    for i in range(sequence_length):
        q_t = q[:, :, i, :]
        k_t = k[:, :, i, :]
        v_t = v[:, :, i, :]
        b_t = b[:, :, i].unsqueeze(-1)
        d_t = decay_exp[:, :, i][..., None, None]

        state.mul_(d_t)
        kv_mem = torch.matmul(k_t.unsqueeze(-2), state).squeeze(-2)
        delta = (v_t - kv_mem) * b_t
        state.addcmul_(k_t.unsqueeze(-1), delta.unsqueeze(-2))
        core_attn_out[:, :, i, :] = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)

        if return_intermediate_states:
            intermediates.append(state.clone())

    out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    if not output_final_state:
        return out, None
    if return_intermediate_states:
        return out, intermediates
    return out, state


def patch_qwen4_gated_delta_net_non_cuda(model: nn.Module) -> int:
    """
    Qwen4MoeTextGatedDeltaNet.forward を非CUDA GPU / 投機的検証向け高速パスへ差し替える:
      - デコード (seq_len == 1) の causal_conv1d_update を MIOpen 非依存の直接積和へ置換 (15.7x 高速)
      - in_proj_qkv / in_proj_z / in_proj_b / in_proj_a が生 nn.Linear なら 1 本の結合 GEMV へ融合 (1.76x 高速)
    """
    patched = 0
    for _, mod in model.named_modules():
        if type(mod).__name__ != "Qwen4MoeTextGatedDeltaNet":
            continue

        # 4つの入力投影が生 nn.Linear (biasなし) なら 1 つの連続重み行列に融合し元重みを解放 (VRAM +0)
        can_fuse = all(
            isinstance(getattr(mod, attr, None), nn.Linear) and getattr(mod, attr).bias is None
            for attr in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")
        )
        if can_fuse and mod.in_proj_qkv.weight.device.type != "meta":
            w_qkv = mod.in_proj_qkv.weight.detach()
            w_z = mod.in_proj_z.weight.detach()
            w_b = mod.in_proj_b.weight.detach()
            w_a = mod.in_proj_a.weight.detach()
            mod._fused_in_splits = (w_qkv.shape[0], w_z.shape[0], w_b.shape[0], w_a.shape[0])
            mod.register_buffer("_fused_in_weight", torch.cat([w_qkv, w_z, w_b, w_a], dim=0).contiguous(), persistent=False)
            del mod.in_proj_qkv, mod.in_proj_z, mod.in_proj_b, mod.in_proj_a
        else:
            mod._fused_in_splits = None

        # conv1d 重みを (C, K) 2D ビューとしてキャッシュし、デコード時 MIOpen を完全バイパス
        conv_w_2d = mod.conv1d.weight.detach().squeeze(1).contiguous()
        conv_b = mod.conv1d.bias.detach() if mod.conv1d.bias is not None else None
        k_size = int(mod.conv1d.kernel_size[0])
        mod.register_buffer("_fast_conv_w", conv_w_2d, persistent=False)
        mod._fast_conv_b = conv_b
        mod._fast_conv_k = k_size

        def _make_fast_gdn_forward(gdn_mod: nn.Module):
            def fast_gdn_forward(
                hidden_states: torch.Tensor,
                cache=None,
                attention_mask: Optional[torch.Tensor] = None,
                **kwargs,
            ) -> torch.Tensor:
                if attention_mask is not None:
                    hidden_states = hidden_states * attention_mask[:, :, None]

                batch_size, seq_len, _ = hidden_states.shape
                recurrent_state = (
                    cache.get_recurrent_state(gdn_mod.layer_idx, state_idx=0)
                    if cache is not None
                    else None
                )

                if gdn_mod._fused_in_splits is not None:
                    qkv_out, z_out, b, a = F.linear(hidden_states, gdn_mod._fused_in_weight).split(
                        gdn_mod._fused_in_splits, dim=-1
                    )
                    mixed_qkv = qkv_out.transpose(1, 2)
                    z = z_out.reshape(batch_size, seq_len, -1, gdn_mod.head_v_dim)
                else:
                    mixed_qkv = gdn_mod.in_proj_qkv(hidden_states).transpose(1, 2)
                    z = gdn_mod.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, gdn_mod.head_v_dim)
                    b = gdn_mod.in_proj_b(hidden_states)
                    a = gdn_mod.in_proj_a(hidden_states)

                # 高速デコード & 投機的検証 (seq_len <= 8) 用 depthwise conv1d 直接積和パス (MIOpen フォールバック完全回避)
                conv_state = cache.get_conv_state(gdn_mod.layer_idx, state_idx=0) if cache is not None else None
                if conv_state is not None and seq_len == 1 and not cache.is_recording_past(gdn_mod.layer_idx):
                    cache.increase_count(gdn_mod.layer_idx, 0)
                    state_len = conv_state.shape[-1]
                    k_sz = gdn_mod._fast_conv_k
                    new_hist = torch.cat([conv_state, mixed_qkv], dim=-1)
                    conv_state.copy_(new_hist[:, :, -state_len:])
                    win = new_hist[:, :, -k_sz:]
                    out_c = (win.float() * gdn_mod._fast_conv_w.float().unsqueeze(0)).sum(dim=-1, keepdim=True)
                    if gdn_mod._fast_conv_b is not None:
                        out_c = out_c + gdn_mod._fast_conv_b.float().view(1, -1, 1)
                    if gdn_mod.activation == "silu":
                        out_c = F.silu(out_c)
                    mixed_qkv = out_c.to(mixed_qkv.dtype)
                elif conv_state is not None and 1 <= seq_len <= 8:
                    k_sz = gdn_mod._fast_conv_k
                    hist = cache.update_conv_state(
                        mixed_qkv, gdn_mod.layer_idx, state_idx=0, conv_kernel_size=k_sz
                    )
                    # hist 末尾 seq_len + (k_sz - 1) 要素に対して unfold で直接 k_sz-tap 積和 (MIOpen 非使用)
                    # update_conv_state の仕様に合わせ、左端 k_sz-1 ゼロパディング相当の末尾 seq_len 窓を抽出
                    if hist.shape[-1] < seq_len + k_sz - 1:
                        hist = F.pad(hist, (seq_len + k_sz - 1 - hist.shape[-1], 0))
                    win = hist[:, :, -(seq_len + k_sz - 1) :].unfold(-1, k_sz, 1)  # (B, C, seq_len, k_sz)
                    out_c = (win.float() * gdn_mod._fast_conv_w.float()[None, :, None, :]).sum(dim=-1)
                    if gdn_mod._fast_conv_b is not None:
                        out_c = out_c + gdn_mod._fast_conv_b.float().view(1, -1, 1)
                    if gdn_mod.activation == "silu":
                        out_c = F.silu(out_c)
                    mixed_qkv = out_c.to(mixed_qkv.dtype)
                else:
                    mixed_qkv = causal_conv1d_forward(
                        gdn_mod.conv1d,
                        mixed_qkv,
                        cache,
                        gdn_mod.layer_idx,
                        activation=gdn_mod.activation,
                        **kwargs,
                    )
                mixed_qkv = mixed_qkv.transpose(1, 2)
                query, key, value = torch.split(
                    mixed_qkv, [gdn_mod.key_dim, gdn_mod.key_dim, gdn_mod.value_dim], dim=-1
                )
                query = query.reshape(batch_size, seq_len, -1, gdn_mod.head_k_dim)
                key = key.reshape(batch_size, seq_len, -1, gdn_mod.head_k_dim)
                value = value.reshape(batch_size, seq_len, -1, gdn_mod.head_v_dim)

                beta = b.sigmoid()
                g = -gdn_mod.A_log.float().exp() * F.softplus(a.float() + gdn_mod.dt_bias)

                num_inter = (
                    min(cache.get_recurrent_states_to_keep(gdn_mod.layer_idx), seq_len)
                    if cache is not None
                    else 0
                )

                if recurrent_state is not None and seq_len == 1:
                    core_attn_out, last_recurrent_state = fast_gated_delta_rule_non_cuda(
                        query,
                        key,
                        value,
                        g=g,
                        beta=beta,
                        initial_state=recurrent_state,
                        output_final_state=(cache is not None),
                        use_qk_l2norm_in_kernel=True,
                        return_intermediate_states=False,
                    )
                elif recurrent_state is not None and num_inter == seq_len and seq_len > 0:
                    core_attn_out, last_recurrent_state = fast_gated_delta_rule_non_cuda(
                        query,
                        key,
                        value,
                        g=g,
                        beta=beta,
                        initial_state=recurrent_state,
                        output_final_state=(cache is not None),
                        use_qk_l2norm_in_kernel=True,
                        return_intermediate_states=True,
                    )
                else:
                    eff_len = seq_len - num_inter
                    if eff_len > 0:
                        cq, sq = torch.tensor_split(query, [eff_len], dim=1)
                        ck, sk = torch.tensor_split(key, [eff_len], dim=1)
                        cv, sv = torch.tensor_split(value, [eff_len], dim=1)
                        cb, sb = torch.tensor_split(beta, [eff_len], dim=1)
                        cg, sg = torch.tensor_split(g, [eff_len], dim=1)

                        c_out, c_state = torch_chunk_gated_delta_rule(
                            cq,
                            ck,
                            cv,
                            g=cg,
                            beta=cb,
                            initial_state=recurrent_state,
                            output_final_state=(cache is not None),
                            use_qk_l2norm_in_kernel=True,
                            cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
                            **kwargs,
                        )
                        if num_inter > 0:
                            s_out, s_states = fast_gated_delta_rule_non_cuda(
                                sq,
                                sk,
                                sv,
                                g=sg,
                                beta=sb,
                                initial_state=c_state,
                                output_final_state=True,
                                use_qk_l2norm_in_kernel=True,
                                return_intermediate_states=True,
                            )
                            core_attn_out = torch.cat([c_out, s_out], dim=1)
                            assert isinstance(s_states, list)
                            last_recurrent_state = [c_state] + s_states
                        else:
                            core_attn_out = c_out
                            last_recurrent_state = c_state
                    else:
                        core_attn_out, last_recurrent_state = fast_gated_delta_rule_non_cuda(
                            query,
                            key,
                            value,
                            g=g,
                            beta=beta,
                            initial_state=recurrent_state,
                            output_final_state=(cache is not None),
                            use_qk_l2norm_in_kernel=True,
                            return_intermediate_states=(num_inter > 0),
                        )

                if cache is not None:
                    cache.update_recurrent_state(last_recurrent_state, gdn_mod.layer_idx)

                core_attn_out = core_attn_out.reshape(-1, gdn_mod.head_v_dim)
                z_flat = z.reshape(-1, gdn_mod.head_v_dim)
                core_attn_out = gdn_mod.norm(core_attn_out, z_flat)
                core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
                return gdn_mod.out_proj(core_attn_out)

            return fast_gdn_forward

        mod.forward = _make_fast_gdn_forward(mod)
        patched += 1
    return patched


def patch_qwen4_hyper_connections_and_shared_expert(model: nn.Module) -> Tuple[int, int]:
    """
    1) 全 81 個の Qwen4MoeTextGatedResidual (HyperConnections):
       - `input_mix_weight_down` + `block_inject_weight` を単一 Linear へ融合
       - `1.0 + hc_norm.weight` を事前計算して毎ステップの加算・FP32 変換を削減 (2.22x 高速)
    2) 全 40 個の shared_expert (Qwen4MoeTextMLP):
       - `gate_proj` + `up_proj` を単一 Linear へ融合 (2回 GEMV -> 1回)
    """
    hc_patched = 0
    se_patched = 0

    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls == "Qwen4MoeTextGatedResidual":
            if (
                isinstance(mod.input_mix_weight_down, nn.Linear)
                and mod.input_mix_weight_down.weight.device.type != "meta"
                and (mod.block_inject_weight is None or isinstance(mod.block_inject_weight, nn.Linear))
            ):
                eps = float(mod.hc_norm.eps)
                inv_hc = 1.0 / float(mod.hc_count)
                hc_w_p1 = (1.0 + mod.hc_norm.weight.detach().float()).to(mod.input_mix_weight_down.weight.dtype)
                mod.register_buffer("_fast_hc_norm_w", hc_w_p1, persistent=False)

                if mod.block_inject_weight is not None:
                    w_d = mod.input_mix_weight_down.weight.detach()
                    w_i = mod.block_inject_weight.weight.detach()
                    d_out = w_d.shape[0]
                    mod.register_buffer("_fast_di_w", torch.cat([w_d, w_i], dim=0).contiguous(), persistent=False)
                    mod._fast_d_out = d_out
                    del mod.input_mix_weight_down, mod.block_inject_weight
                else:
                    mod._fast_di_w = None
                    mod._fast_d_out = 0

                def _make_fast_hc(hc_mod: nn.Module, norm_eps: float, inv_cnt: float):
                    def fast_hc_forward(hyper_input: torch.Tensor):
                        orig_shape = hyper_input.shape[:-1]
                        dt = hyper_input.dtype
                        xf = hyper_input.reshape(*orig_shape, hc_mod.hc_count, hc_mod.hidden_size)
                        rstd = torch.rsqrt(xf.float().pow(2).mean(dim=-1, keepdim=True) + norm_eps).to(dt)
                        normed = (xf * rstd).flatten(-2) * hc_mod._fast_hc_norm_w

                        if hc_mod._fast_di_w is not None:
                            di = F.linear(normed, hc_mod._fast_di_w)
                            down, inj_raw = di[..., : hc_mod._fast_d_out], di[..., hc_mod._fast_d_out :]
                            w_mix = torch.sigmoid(hc_mod.input_mix_weight_up(F.silu(down * inv_cnt)))
                            mixed = (
                                w_mix.unflatten(-1, (hc_mod.hc_count, hc_mod.hidden_size))
                                * normed.unflatten(-1, (hc_mod.hc_count, hc_mod.hidden_size))
                            ).mean(dim=-2)
                            inj = 2.0 * torch.sigmoid(inj_raw * inv_cnt)
                            return mixed, hyper_input, inj
                        else:
                            w_mix = torch.sigmoid(
                                hc_mod.input_mix_weight_up(F.silu(hc_mod.input_mix_weight_down(normed) * inv_cnt))
                            )
                            return (
                                w_mix.unflatten(-1, (hc_mod.hc_count, hc_mod.hidden_size))
                                * normed.unflatten(-1, (hc_mod.hc_count, hc_mod.hidden_size))
                            ).mean(dim=-2)

                    return fast_hc_forward

                mod.forward = _make_fast_hc(mod, eps, inv_hc)
                hc_patched += 1

        elif cls == "Qwen4MoeTextMLP" and "shared_expert" in name:
            if (
                isinstance(mod.gate_proj, nn.Linear)
                and isinstance(mod.up_proj, nn.Linear)
                and mod.gate_proj.bias is None
                and mod.up_proj.bias is None
                and mod.gate_proj.weight.device.type != "meta"
            ):
                w_gu = torch.cat([mod.gate_proj.weight.detach(), mod.up_proj.weight.detach()], dim=0).contiguous()
                mod.register_buffer("_fast_gu_w", w_gu, persistent=False)
                del mod.gate_proj, mod.up_proj

                def _make_fast_mlp(mlp_mod: nn.Module):
                    def fast_mlp_forward(x: torch.Tensor) -> torch.Tensor:
                        gate, up = F.linear(x, mlp_mod._fast_gu_w).chunk(2, dim=-1)
                        return mlp_mod.down_proj(mlp_mod.act_fn(gate) * up)

                    return fast_mlp_forward

                mod.forward = _make_fast_mlp(mod)
                se_patched += 1

    return hc_patched, se_patched


def patch_qwen4_text_attention_for_fast_engine(model: nn.Module, cfg: Qwen4PhotonConfig) -> List[nn.Module]:
    """
    Qwen4MoeTextAttention をゼロ同期 VectorizedQwen4HopfieldCache (ロールバック & 複数トークン検証対応) へ置換。
    """
    hooked: List[nn.Module] = []

    for _, mod in model.named_modules():
        if type(mod).__name__ != "Qwen4MoeTextAttention":
            continue
        l_key = str(mod.layer_idx)
        beta = cfg.layer_betas.get(l_key, cfg.default_beta) if cfg.layer_betas else cfg.default_beta
        mod._fast_photon_cache = VectorizedQwen4HopfieldCache(cfg, beta=beta)

        def _make_fast_forward(attn_mod: nn.Module):
            def fast_forward(
                hidden_states: torch.Tensor,
                position_embeddings: Tuple[torch.Tensor, torch.Tensor],
                attention_mask: Optional[torch.Tensor] = None,
                cache=None,
                **kwargs,
            ) -> Tuple[torch.Tensor, None]:
                input_shape = hidden_states.shape[:-1]
                bsz, q_len = input_shape
                hidden_shape = (*input_shape, -1, attn_mod.head_dim)

                query_states, gate = torch.chunk(
                    attn_mod.q_proj(hidden_states).view(*input_shape, -1, attn_mod.head_dim * 2), 2, dim=-1
                )
                gate = gate.reshape(*input_shape, -1)

                query_states = attn_mod.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                key_states = attn_mod.k_norm(attn_mod.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                value_states = attn_mod.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                pcache: VectorizedQwen4HopfieldCache = attn_mod._fast_photon_cache
                if bsz == 1 and pcache.total_tokens_seen > 0:
                    out_h = pcache.append_and_readout_multi(
                        query_states[0], key_states[0], value_states[0], scaling=attn_mod.scaling
                    )
                    attn_output = out_h.unsqueeze(0).transpose(1, 2).contiguous().reshape(*input_shape, -1)
                else:
                    if bsz == 1:
                        pcache.reset()
                        pcache.append(key_states[0], value_states[0])
                    kv_groups = query_states.shape[1] // key_states.shape[1]
                    attn_output = F.scaled_dot_product_attention(
                        query_states,
                        key_states,
                        value_states,
                        attn_mask=None,
                        scale=attn_mod.scaling,
                        is_causal=(q_len > 1),
                        enable_gqa=(kv_groups > 1),
                    )
                    attn_output = attn_output.transpose(1, 2).contiguous().reshape(*input_shape, -1)

                attn_output = attn_output * torch.sigmoid(gate)
                return attn_mod.o_proj(attn_output), None

            return fast_forward

        mod.forward = _make_fast_forward(mod)
        hooked.append(mod)

    return hooked


# ---------------------------------------------------------------------------
# 7. 投機的デコード ドラフト生成器 (Prompt N-gram Lookup & MTP フック)
# ---------------------------------------------------------------------------

class PromptNgramDraftProposer:
    """追加パラメータ・追加VRAMゼロの O(1) ハッシュ索引 N-gram 自己投機ドラフト生成器。"""

    def __init__(self, max_ngram: int = 4, min_ngram: int = 2):
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self._index: Dict[int, Dict[Tuple[int, ...], int]] = {
            n: {} for n in range(min_ngram, max_ngram + 1)
        }
        self._indexed_len = 0

    def reset(self) -> None:
        for d in self._index.values():
            d.clear()
        self._indexed_len = 0

    def update(self, history: Sequence[int]) -> None:
        L = len(history)
        start = max(self._indexed_len, self.min_ngram)
        for end_pos in range(start, L):
            for n in range(self.min_ngram, self.max_ngram + 1):
                if end_pos >= n:
                    key = tuple(history[end_pos - n : end_pos])
                    self._index[n][key] = end_pos
        self._indexed_len = L

    def propose(self, history: Sequence[int], gamma: int) -> List[int]:
        if gamma <= 0 or len(history) < self.min_ngram:
            return []
        self.update(history[:-1])
        L = len(history)
        for n in range(min(self.max_ngram, L), self.min_ngram - 1, -1):
            key = tuple(history[L - n : L])
            pos = self._index[n].get(key)
            if pos is not None and pos < L - 1:
                avail = min(gamma, L - pos)
                if avail > 0:
                    return list(history[pos : pos + avail])
        return []


class Qwen4MTPHead(nn.Module):
    """
    Qwen4-35B-A3B 付属 `mtp.*` (Multi-Token Prediction, 1層 Full-Attn + 256E INT4 MoE) 実体モジュール。
    実測検証済み数式:
      en = pre_fc_norm_embedding(embed(tok))                     # [B, S, H]
      hn = pre_fc_norm_hidden(h4_pre_mixer)                      # grouped RMSNorm (group_size=H), [B, S, 4H]
      mtp_in = (fc_hidden(hn.view(..., 4, H)) + fc_embedding(en).unsqueeze(-2)).flatten(-2)
      h4_out = mtp_layer(mtp_in, pe)                             # 1層 Qwen4MoeTextDecoderLayer + 独立 KV キャッシュ
      logits = lm_head(hyper_connection_mixer(h4_out))
    """

    def __init__(self, text_config, group_size: int = 64):
        super().__init__()
        mtp_cfg = copy.deepcopy(text_config)
        mtp_cfg.num_hidden_layers = 1
        mtp_cfg.layer_types = ["indexed_attention"]
        mtp_cfg.ple_layer_ids = []
        if isinstance(getattr(mtp_cfg, "mtp", None), dict) and "rope_theta" in mtp_cfg.mtp:
            rp = dict(mtp_cfg.rope_parameters or {})
            rp["rope_theta"] = mtp_cfg.mtp["rope_theta"]
            mtp_cfg.rope_parameters = rp

        self.mtp_cfg = mtp_cfg
        self.hidden_size = int(mtp_cfg.hidden_size)
        self.hc_count = int(mtp_cfg.hc_count)

        self.pre_fc_norm_embedding = Qwen4MoeTextRMSNorm(self.hidden_size, eps=mtp_cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen4MoeTextRMSNorm(
            self.hc_count * self.hidden_size, group_size=self.hidden_size, eps=mtp_cfg.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.layer = Qwen4MoeTextDecoderLayer(mtp_cfg, layer_idx=0)
        self.layer.mlp.experts = UniversalInt4MoE.from_experts(self.layer.mlp.experts, group_size=group_size)
        self.hyper_connection_mixer = Qwen4MoeTextGatedResidual(mtp_cfg, use_combine=False)
        self.rotary_emb = Qwen4MoeTextRotaryEmbedding(mtp_cfg)

        # MTP 1層専用の軽量 KV キャッシュ (動的拡張バッファ, O(1) ロールバック)
        self._kv_k: Optional[torch.Tensor] = None
        self._kv_v: Optional[torch.Tensor] = None
        self._kv_len: int = 0
        self._kv_cap: int = 0
        self._install_fast_attn()

    def _install_fast_attn(self) -> None:
        mtp_self = self
        attn = self.layer.self_attn

        def mtp_attn_fwd(hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
            ish = hidden_states.shape[:-1]
            bsz, q_len = ish
            hsh = (*ish, -1, attn.head_dim)
            q, g = torch.chunk(attn.q_proj(hidden_states).view(*ish, -1, attn.head_dim * 2), 2, dim=-1)
            g = g.reshape(*ish, -1)
            q = attn.q_norm(q.view(hsh)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(hidden_states).view(hsh)).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(hsh).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            past_len = mtp_self._kv_len
            need = past_len + q_len
            if mtp_self._kv_k is None or need > mtp_self._kv_cap or mtp_self._kv_k.device != k.device:
                new_cap = max(1024, need * 2) if need < 2048 else (need + 256)
                new_k = torch.empty((bsz, k.shape[1], new_cap, attn.head_dim), dtype=k.dtype, device=k.device)
                new_v = torch.empty((bsz, v.shape[1], new_cap, attn.head_dim), dtype=v.dtype, device=v.device)
                if mtp_self._kv_k is not None and past_len > 0:
                    new_k[:, :, :past_len, :].copy_(mtp_self._kv_k[:, :, :past_len, :])
                    new_v[:, :, :past_len, :].copy_(mtp_self._kv_v[:, :, :past_len, :])
                mtp_self._kv_k = new_k
                mtp_self._kv_v = new_v
                mtp_self._kv_cap = new_cap

            mtp_self._kv_k[:, :, past_len:need, :].copy_(k)
            mtp_self._kv_v[:, :, past_len:need, :].copy_(v)
            mtp_self._kv_len = need

            k_all = mtp_self._kv_k[:, :, :need, :]
            v_all = mtp_self._kv_v[:, :, :need, :]
            kv_groups = q.shape[1] // k_all.shape[1]

            if q_len == 1:
                out = F.scaled_dot_product_attention(q, k_all, v_all, scale=attn.scaling, is_causal=False, enable_gqa=(kv_groups > 1))
            elif past_len == 0 and q_len <= 256:
                out = F.scaled_dot_product_attention(q, k_all, v_all, scale=attn.scaling, is_causal=True, enable_gqa=(kv_groups > 1))
            elif q_len > 32 and need > 256:
                q_tile = 32
                nkvh = k_all.shape[1]
                nqh = q.shape[1]
                hd = attn.head_dim
                out = torch.empty_like(q)
                for qi in range(0, q_len, q_tile):
                    qj = min(qi + q_tile, q_len)
                    qs = qj - qi
                    sub_need = past_len + qj
                    q_g = q[:, :, qi:qj, :].contiguous().view(bsz * nkvh, kv_groups * qs, hd)
                    k_g = k_all[0, :, :sub_need, :] if bsz == 1 else k_all[:, :, :sub_need, :].contiguous().view(bsz * nkvh, sub_need, hd)
                    v_g = v_all[0, :, :sub_need, :] if bsz == 1 else v_all[:, :, :sub_need, :].contiguous().view(bsz * nkvh, sub_need, hd)
                    scores = torch.bmm(q_g, k_g.transpose(1, 2)).float() * attn.scaling
                    mask = torch.ones((qs, sub_need), dtype=torch.bool, device=q.device)
                    mask[:, past_len + qi:] = torch.tril(torch.ones((qs, qs), dtype=torch.bool, device=q.device))
                    scores = scores.view(bsz * nkvh, kv_groups, qs, sub_need).masked_fill(~mask, float("-inf"))
                    probs = F.softmax(scores, dim=-1).to(v_g.dtype).view(bsz * nkvh, kv_groups * qs, sub_need)
                    out[:, :, qi:qj, :].copy_(torch.bmm(probs, v_g).view(bsz, nqh, qs, hd))
            else:
                mask = torch.ones((q_len, need), dtype=torch.bool, device=q.device)
                mask[:, past_len:] = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=q.device))
                out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=mask, scale=attn.scaling, is_causal=False, enable_gqa=(kv_groups > 1)
                )

            out = out.transpose(1, 2).contiguous().reshape(*ish, -1) * torch.sigmoid(g)
            return attn.o_proj(out), None

        attn.forward = mtp_attn_fwd

    def reset_cache(self) -> None:
        self._kv_len = 0

    def truncate_cache(self, new_len: int) -> None:
        self._kv_len = max(0, min(int(new_len), self._kv_len))

    @torch.inference_mode()
    def forward_step(
        self,
        h4_stream: torch.Tensor,
        token_ids: torch.Tensor,
        embed_tokens: nn.Module,
        lm_head: Optional[nn.Module],
        pos_start: int,
        compute_logits: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seq_len = token_ids.shape
        emb = embed_tokens(token_ids)
        en = self.pre_fc_norm_embedding(emb)
        hn = self.pre_fc_norm_hidden(h4_stream)
        ep = self.fc_embedding(en)
        hp = self.fc_hidden(hn.unflatten(-1, (self.hc_count, self.hidden_size)))
        mtp_in = (hp + ep.unsqueeze(-2)).flatten(-2)

        pos_ids = torch.arange(pos_start, pos_start + seq_len, device=emb.device, dtype=torch.long)
        pos_ids = pos_ids.view(1, 1, -1).expand(3, bsz, -1)
        pe = self.rotary_emb(en, pos_ids)

        h4_out = self.layer(mtp_in, position_embeddings=pe)
        if not compute_logits or lm_head is None:
            return h4_out, None
        logits = lm_head(self.hyper_connection_mixer(h4_out))
        return h4_out, logits


@torch.no_grad()
def load_qwen4_mtp_head(
    model_id_or_dir: str,
    offload_dir: str,
    text_config,
    target_dtype: torch.dtype,
    device: torch.device,
    group_size: int = 64,
    keep_on_cpu: bool = False,
) -> Optional[Qwen4MTPHead]:
    """
    チェックポイント内の `mtp.*` 重みをロードし、256E MoE を INT4 化した `Qwen4MTPHead` (~0.48 GiB) を構築する。
    `offload_dir/mtp_cache/mtp_head_int4.pt` へ永続キャッシュし、2回目以降は 1秒未満で再利用する。
    """
    t0 = time.perf_counter()
    cache_dir = os.path.join(offload_dir, "mtp_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "mtp_head_int4.pt")
    meta_path = os.path.join(cache_dir, "mtp_manifest.json")

    with torch.device("meta"):
        mtp_head = Qwen4MTPHead(text_config, group_size=group_size)
    mtp_head.layer.mlp.experts.ensure_allocated_on_cpu()

    reused = False
    if os.path.exists(cache_path) and os.path.exists(meta_path):
        try:
            meta = json.load(open(meta_path, "r", encoding="utf-8"))
            if meta.get("source") == model_id_or_dir and meta.get("group_size") == group_size:
                sd = torch.load(cache_path, map_location="cpu", weights_only=True)
                for k, v in sd.items():
                    StreamingSafetensorsQwen4Loader._set_nested_param_or_buffer(mtp_head, k, v)
                reused = True
        except Exception:
            reused = False

    if not reused:
        if os.path.isdir(model_id_or_dir):
            idx_p = os.path.join(model_id_or_dir, "model.safetensors.index.json")
            if not os.path.exists(idx_p):
                return None
            wm = json.load(open(idx_p, "r", encoding="utf-8"))["weight_map"]
            is_local = True
        else:
            from huggingface_hub import hf_hub_download
            idx_p = hf_hub_download(model_id_or_dir, "model.safetensors.index.json")
            wm = json.load(open(idx_p, "r", encoding="utf-8"))["weight_map"]
            is_local = False

        mtp_keys = [k for k in wm if k.startswith("mtp.")]
        if not mtp_keys:
            return None

        shard_groups: Dict[str, List[str]] = {}
        for k in mtp_keys:
            shard_groups.setdefault(wm[k], []).append(k)

        re_exp = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")
        pending_gu: Dict[int, Dict[str, torch.Tensor]] = {}
        q_exp = mtp_head.layer.mlp.experts

        for sh, keys in sorted(shard_groups.items()):
            ks = set(keys)
            sh_path = os.path.join(model_id_or_dir, sh) if is_local else hf_hub_download(model_id_or_dir, sh)
            with safe_open(sh_path, framework="pt", device="cpu") as sf:
                for k in keys:
                    if k.endswith("_scale_inv") or k.endswith(".weight_scale_inv"):
                        continue
                    sc_k = f"{k}_scale_inv"
                    sc_t = sf.get_tensor(sc_k) if sc_k in ks else None
                    m_e = re_exp.match(k)
                    if m_e:
                        e_i, which = int(m_e.group(1)), m_e.group(2)
                        w = dequantize_fp8_tensor(sf.get_tensor(k), sc_t)
                        if which == "down_proj":
                            q_exp.quantize_expert_slice(e_i, down_w=w)
                        else:
                            pair = pending_gu.setdefault(e_i, {})
                            pair[which] = w
                            if "gate_proj" in pair and "up_proj" in pair:
                                gu = torch.cat([pair["gate_proj"], pair["up_proj"]], dim=0)
                                q_exp.quantize_expert_slice(e_i, gate_up_w=gu)
                                del pending_gu[e_i], gu
                        del w
                    else:
                        t = dequantize_fp8_tensor(sf.get_tensor(k), sc_t)
                        if t.is_floating_point():
                            t = t.to(target_dtype)
                        sub = k[len("mtp."):]
                        if sub.startswith("layers.0."):
                            sub = "layer." + sub[len("layers.0."):]
                        StreamingSafetensorsQwen4Loader._set_nested_param_or_buffer(mtp_head, sub, t)

        StreamingSafetensorsQwen4Loader._reinit_non_persistent_buffers(mtp_head)
        torch.save(mtp_head.state_dict(), cache_path)
        with open(meta_path, "w", encoding="utf-8") as mf:
            json.dump({"source": model_id_or_dir, "group_size": group_size}, mf, indent=2)
    else:
        StreamingSafetensorsQwen4Loader._reinit_non_persistent_buffers(mtp_head)

    if not keep_on_cpu:
        mtp_head = mtp_head.to(device)
    mtp_head = mtp_head.eval()
    patch_qwen4_hyper_connections_and_shared_expert(mtp_head)
    vram_mib = sum(p.numel() * p.element_size() for p in mtp_head.parameters()) / (1024.0 ** 2)
    vram_mib += sum(b.numel() * b.element_size() for b in mtp_head.buffers()) / (1024.0 ** 2)
    loc_lbl = "cpu(staged)" if keep_on_cpu else str(device)
    print(
        f"[Qwen4 MTP Head Ready] loaded in {time.perf_counter()-t0:.2f}s | reused={reused} | "
        f"size={vram_mib:.1f} MiB on {loc_lbl}",
        flush=True,
    )
    return mtp_head


class Qwen4MTPDraftProposer:
    """
    Qwen4-35B-A3B の `mtp.*` 重みを接続する実体 MTP ドラフト生成器。
    MTP ヘッド未ロード時は PromptNgramDraftProposer へ自動フォールバックする。
    """

    def __init__(
        self,
        mtp_head: Optional[Qwen4MTPHead] = None,
        embed_tokens: Optional[nn.Module] = None,
        lm_head: Optional[nn.Module] = None,
        fallback_ngram: Optional[PromptNgramDraftProposer] = None,
    ):
        self.mtp_head = mtp_head
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.fallback = fallback_ngram or PromptNgramDraftProposer()

    def reset(self) -> None:
        self.fallback.reset()
        if self.mtp_head is not None:
            self.mtp_head.reset_cache()

    @torch.inference_mode()
    def sync_kv(self, h4_stream: torch.Tensor, token_ids: torch.Tensor, pos_start: int) -> None:
        if self.mtp_head is None or self.embed_tokens is None or token_ids.shape[1] == 0:
            return
        self.mtp_head.forward_step(
            h4_stream=h4_stream,
            token_ids=token_ids,
            embed_tokens=self.embed_tokens,
            lm_head=None,
            pos_start=pos_start,
            compute_logits=False,
        )

    @torch.inference_mode()
    def propose(
        self,
        history: Sequence[int],
        gamma: int,
        last_hidden_state: Optional[torch.Tensor] = None,
        pos_start: int = 0,
    ) -> List[int]:
        if self.mtp_head is None or last_hidden_state is None or self.embed_tokens is None or self.lm_head is None:
            return self.fallback.propose(history, gamma)

        saved_kv_len = self.mtp_head._kv_len
        drafts: List[int] = []
        h = last_hidden_state[:, -1:, :]
        dev = h.device
        tok_id = int(history[-1])
        p_cur = pos_start

        for _ in range(gamma):
            tok_t = torch.tensor([[tok_id]], device=dev, dtype=torch.long)
            h, logits = self.mtp_head.forward_step(
                h4_stream=h,
                token_ids=tok_t,
                embed_tokens=self.embed_tokens,
                lm_head=self.lm_head,
                pos_start=p_cur,
                compute_logits=True,
            )
            assert logits is not None
            nxt = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            drafts.append(nxt)
            tok_id = nxt
            p_cur += 1

        # ドラフト中の仮キャッシュは巻き戻し、メインモデル検証後に本物の h4 で厳密同期する
        self.mtp_head.truncate_cache(saved_kv_len)
        return drafts


# ---------------------------------------------------------------------------
# 8. 統合推論エンジン本体 (Qwen4PhotonInferenceEngine v3)
# ---------------------------------------------------------------------------

@dataclass
class Qwen4EngineStats:
    backend: str
    low_ram_32gb: bool
    prompt_tokens: int
    generated_tokens: int
    ttft_sec: float
    decode_sec: float
    decode_tok_s: float
    tpot_ms: float
    hooked_attn_layers: int
    gdn_layers_optimized: int
    int4_layers_converted: int
    ple_tables_offloaded: int
    ple_cache_hit_rate_pct: float
    ple_ssd_io_reduction_pct: float
    ple_cache_dram_mib: float
    full_kv_mib: float
    hierarchy_kv_mib: float
    decode_kv_read_mib: float
    kv_traffic_reduction_pct: float
    kv_traffic_compression_x: float
    peak_rss_hwm_mib: float
    speculative_enabled: bool = False
    draft_strategy: str = "none"
    verify_passes: int = 0
    draft_tokens_proposed: int = 0
    draft_tokens_accepted: int = 0
    acceptance_rate_pct: float = 0.0
    avg_tokens_per_pass: float = 1.0
    strata_gpu_cache_mib: float = 0.0
    strata_expert_hit_rate_pct: float = 0.0


class Qwen4PhotonInferenceEngine:
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        cfg: Qwen4PhotonConfig,
        backend_label: str = "cpu",
        low_ram_32gb: bool = False,
        ple_mode: str = "keep",
        ple_mmap_dir: str = "./qwen4_offload/ple_mmap",
        ple_cache_rows: int = 65536,
        quantize_universal_int4: bool = False,
        optimize_gdn_non_cuda: bool = True,
        use_compile: bool = False,
        mtp_head: Optional[Qwen4MTPHead] = None,
        hip_turbo: bool = False,
        offload_dir: Optional[str] = None,
        dense_q4: bool = False,
        prefill_chunk_size: int = 256,
    ):
        self.model = model.eval()
        self.prefill_chunk_size = max(0, int(prefill_chunk_size))
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.backend_label = backend_label
        self.low_ram_32gb = low_ram_32gb
        self.mtp_head = mtp_head
        self._last_pre_mixer_h4: Optional[torch.Tensor] = None
        self._capture_pre_mixer_h4: bool = False
        self.hip_turbo_report: Dict[str, Any] = {}

        lm_param = None
        if hasattr(model, "lm_head"):
            lm_param = getattr(model.lm_head, "weight", None)
            if lm_param is None:
                lm_param = getattr(model.lm_head, "w_int8", None)
            if lm_param is None:
                lm_param = getattr(model.lm_head, "qw", None)
        if lm_param is None and hasattr(model, "get_input_embeddings") and model.get_input_embeddings() is not None:
            lm_param = getattr(model.get_input_embeddings(), "weight", None)
        first_p = lm_param if lm_param is not None else next(iter(model.parameters()), None)
        self.device = first_p.device if first_p is not None else torch.device("cpu")
        self.compute_dtype = first_p.dtype if (first_p is not None and first_p.is_floating_point()) else torch.bfloat16
        self.strata_moe_modules: List[Any] = [
            m for m in self.model.modules()
            if (isinstance(m, UniversalInt4MoE) and m._strata_gpu_device is not None)
            or type(m).__name__ == "HipQ3StrataMoE"
        ]
        if self.strata_moe_modules and self.device.type == "cpu":
            self.device = getattr(self.strata_moe_modules[0], "_strata_gpu_device", None) or self.strata_moe_modules[0].gpu_device

        # 1. 20.5B N-gram PLE テーブルの SSD mmap (+ L1 LRU) / CPU RAM 退避
        self.ple_offloaded, self.ple_mmap_modules = manage_ple_ngram_tables(
            self.model,
            mode=ple_mode,
            mmap_dir=ple_mmap_dir,
            cache_rows=ple_cache_rows,
            output_dtype=self.compute_dtype,
        )

        # 2. Group-First BMM INT4 量子化 (3D MoE Experts + 大型 Linear)
        self.int4_converted = quantize_model_int4_streaming(self.model) if quantize_universal_int4 else 0

        # 3. 10層の Qwen4MoeTextAttention をゼロ同期 VectorizedQwen4HopfieldCache パスへ置換
        self.hooked_layers = patch_qwen4_text_attention_for_fast_engine(self.model, cfg)

        # 4. 30層の Gated DeltaNet を非CUDA GPU / CPU 向け GEMV + in-place + conv1d バイパスへ置換
        pre_hip = bool(getattr(self.model, "_hip_turbo_pre_applied", False))
        if pre_hip:
            self.gdn_optimized = 30
            self.hc_optimized, self.se_optimized = 81, 40
            self.hip_turbo_report = dict(getattr(self.model, "_hip_turbo_report", {}))
            if hip_turbo and self.mtp_head is not None and self.device.type == "cuda":
                if getattr(self.mtp_head, "_hip_mtp_pre_applied", False):
                    self.hip_turbo_report["mtp"] = getattr(self.mtp_head, "_hip_mtp_report", {"pre_applied": True})
                else:
                    from qwen4_hip_kernels import HipRuntime, _fuse_and_quantize_qwen4_modules_hip, quantize_language_linears_hip_int8
                    hip = HipRuntime.get(cache_dir=os.path.join(offload_dir or os.path.dirname(ple_mmap_dir), "hip_cache"))
                    if hip.available:
                        s_m = _fuse_and_quantize_qwen4_modules_hip(self.mtp_head, gpu_device=self.device, hip=hip, use_dense_q4=dense_q4)
                        s_m.update(quantize_language_linears_hip_int8(self.mtp_head, gpu_device=self.device, quantize_lm_head=False, quantize_router=False, use_dense_q4=dense_q4))
                        self.hip_turbo_report["mtp"] = s_m
            print(f"[HIP Turbo] {json.dumps(self.hip_turbo_report, ensure_ascii=False)}", flush=True)
        else:
            self.gdn_optimized = (
                patch_qwen4_gated_delta_net_non_cuda(self.model)
                if (optimize_gdn_non_cuda and backend_label != "cuda")
                else 0
            )

            # 5. HyperConnections (81箇所) + Shared Expert (40箇所) の融合高速化
            self.hc_optimized, self.se_optimized = patch_qwen4_hyper_connections_and_shared_expert(self.model)

            # 5.5. AMD ROCm カスタム HIPRTC 融合カーネル + RDNA3 sudot4 INT8 Linear 爆速化
            if hip_turbo and self.device.type == "cuda" and backend_label == "rocm":
                try:
                    from qwen4_hip_kernels import enable_hip_turbo_optimizations
                    self.hip_turbo_report = enable_hip_turbo_optimizations(
                        self.model,
                        gpu_device=self.device,
                        mtp_head=self.mtp_head,
                        offload_dir=offload_dir or os.path.dirname(ple_mmap_dir),
                        quantize_lm_head=True,
                        use_dense_q4=dense_q4,
                    )
                    print(f"[HIP Turbo] {json.dumps(self.hip_turbo_report, ensure_ascii=False)}", flush=True)
                except Exception as e:
                    print(f"[HIP Turbo] skipped due to error: {e}", flush=True)

        # 6. MTP 用の 4-stream pre-mixer hidden state キャプチャフックを設置
        text_backbone = getattr(getattr(self.model, "model", None), "language_model", None) or getattr(self.model, "model", None)
        if text_backbone is not None and hasattr(text_backbone, "hyper_connection_mixer"):
            orig_mix = text_backbone.hyper_connection_mixer.forward

            def _capture_mixer(h: torch.Tensor):
                if self._capture_pre_mixer_h4:
                    self._last_pre_mixer_h4 = h.detach()
                return orig_mix(h)

            text_backbone.hyper_connection_mixer.forward = _capture_mixer

        self.mtp_proposer: Optional[Qwen4MTPDraftProposer] = None
        if self.mtp_head is not None:
            emb_mod = self.model.get_input_embeddings()
            lm_head_mod = getattr(self.model, "lm_head", None)
            self.mtp_proposer = Qwen4MTPDraftProposer(
                mtp_head=self.mtp_head,
                embed_tokens=emb_mod,
                lm_head=lm_head_mod,
            )

        fwd_params = inspect.signature(self.model.forward).parameters
        self._cache_kwarg = "cache" if "cache" in fwd_params else "past_key_values"
        self._supports_logits_to_keep = "logits_to_keep" in fwd_params

        self._fast_t1_runner = None
        self._fast_mtp_runner = None
        if hip_turbo and self.device.type == "cuda" and backend_label == "rocm":
            try:
                from qwen4_hip_kernels import HipFastT1Runner, HipFastMTPRunner
                runner = HipFastT1Runner(self.model, self.device)
                if runner.available:
                    self._fast_t1_runner = runner
                    mode_lbl = "ultra-fused Q4+Q3" if runner.body_q4_mode else "fused QKV + fused Router"
                    print(f"[HIP FastT1Runner] Ready (zero-alloc direct 40L loop + {mode_lbl}, c_disp={runner._c_disp is not None}, T=1..{runner.max_verify_t})", flush=True)
                if self.mtp_head is not None:
                    eff_offload = offload_dir or (os.path.dirname(ple_mmap_dir) if ple_mmap_dir else None)
                    m_runner = HipFastMTPRunner(
                        self.mtp_head,
                        self.model.get_input_embeddings(),
                        getattr(self.model, "lm_head", None),
                        self.device,
                        tokenizer=self.tokenizer,
                        offload_dir=eff_offload,
                        draft_top_k=6,
                    )
                    if m_runner.available:
                        self._fast_mtp_runner = m_runner
                        mtp_exp = getattr(getattr(getattr(self.mtp_head, "layer", None), "mlp", None), "experts", None)
                        if type(mtp_exp).__name__ == "HipQ3StrataMoE":
                            zc_lbl = f"Q3 Strata({mtp_exp._cap}E)"
                        elif getattr(mtp_exp, "is_zero_copy", False):
                            zc_lbl = "Q3 ZC"
                        else:
                            zc_lbl = "Q3 VRAM"
                        sv_lbl = f" + ShortVocab({m_runner._short_vocab_base_len})" if m_runner._short_vocab_gpu is not None else ""
                        print(f"[HIP FastMTPRunner] Ready ({zc_lbl} MoE K={m_runner._draft_top_k} + Q4 Dense{sv_lbl})", flush=True)
            except Exception as e:
                print(f"[HIP FastT1Runner] skipped: {e}", flush=True)

        if use_compile and self.backend_label in ("cuda", "rocm", "xpu"):
            self.model = torch.compile(self.model, mode="reduce-overhead")

    def reset_caches(self) -> None:
        for m in self.hooked_layers:
            m._fast_photon_cache.reset()

    def close(self) -> None:
        """PLE / MoE mmap ファイルハンドルおよび Zero-Copy 登録メモリ等を明示的に閉じる。"""
        for m in self.ple_mmap_modules:
            m.close()
        for m in self.model.modules():
            if hasattr(m, "close_zero_copy"):
                m.close_zero_copy()
            if isinstance(m, UniversalInt4MoE):
                m.close_mmap()
        if self.mtp_head is not None:
            for m in self.mtp_head.modules():
                if hasattr(m, "close_zero_copy"):
                    m.close_zero_copy()
                if isinstance(m, UniversalInt4MoE):
                    m.close_mmap()

    @staticmethod
    def _extract_cache(out):
        c = getattr(out, "cache", None)
        return c if c is not None else out.past_key_values

    def get_ple_cache_summary(self) -> Tuple[float, float, float]:
        if not self.ple_mmap_modules:
            return 0.0, 0.0, 0.0
        hits = sum(m.cache_hits for m in self.ple_mmap_modules)
        misses = sum(m.cache_misses for m in self.ple_mmap_modules)
        ssd_reads = sum(m.ssd_rows_read for m in self.ple_mmap_modules)
        total = hits + misses
        hit_rate = (hits / total * 100.0) if total > 0 else 0.0
        io_red = (1.0 - ssd_reads / total) * 100.0 if total > 0 else 0.0
        dram_mib = sum(m.cache_stats()["cache_dram_mib"] for m in self.ple_mmap_modules)
        return round(hit_rate, 2), round(io_red, 2), round(dram_mib, 3)

    @staticmethod
    def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 0.9) -> torch.Tensor:
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        scaled = logits.float() / temperature
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            mask = cum_probs > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sorted_logits.masked_fill_(mask, float("-inf"))
            probs = F.softmax(sorted_logits, dim=-1)
            nxt_sorted = torch.multinomial(probs, num_samples=1)
            return sorted_idx.gather(-1, nxt_sorted)
        gumbel = -torch.empty_like(scaled).exponential_().log()
        return torch.argmax(scaled + gumbel, dim=-1, keepdim=True)

    def get_strata_cache_summary(self) -> Tuple[float, float]:
        if not self.strata_moe_modules:
            return 0.0, 0.0
        hits = sum(m.strata_hits for m in self.strata_moe_modules)
        misses = sum(m.strata_misses for m in self.strata_moe_modules)
        total = hits + misses
        hit_rate = (hits / total * 100.0) if total > 0 else 0.0
        cache_mib = sum(m.strata_cache_mib() for m in self.strata_moe_modules)
        return round(cache_mib, 2), round(hit_rate, 2)

    def _build_stats(
        self,
        prompt_len: int,
        gen_count: int,
        ttft_sec: float,
        decode_sec: float,
        speculative_enabled: bool = False,
        draft_strategy: str = "none",
        verify_passes: int = 0,
        total_proposed: int = 0,
        total_accepted: int = 0,
    ) -> Qwen4EngineStats:
        dec_steps = max(1, gen_count - 1)
        full_b = sum(m._fast_photon_cache.full_kv_bytes() for m in self.hooked_layers)
        hier_b = sum(m._fast_photon_cache.hierarchy_kv_bytes() for m in self.hooked_layers)
        read_b = sum(m._fast_photon_cache.decode_read_bytes() for m in self.hooked_layers)
        red_pct = (1.0 - read_b / max(1, full_b)) * 100.0 if full_b > 0 else 0.0
        ple_hit_pct, ple_io_red_pct, ple_dram_mib = self.get_ple_cache_summary()
        strata_cache_mib, strata_hit_pct = self.get_strata_cache_summary()
        _, peak_hwm_mib = get_process_rss_mib()
        acc_rate = (total_accepted / total_proposed * 100.0) if total_proposed > 0 else 0.0
        avg_tok_pass = (dec_steps / max(1, verify_passes)) if speculative_enabled else 1.0

        return Qwen4EngineStats(
            backend=self.backend_label,
            low_ram_32gb=self.low_ram_32gb,
            prompt_tokens=prompt_len,
            generated_tokens=gen_count,
            ttft_sec=round(ttft_sec, 4),
            decode_sec=round(decode_sec, 4),
            decode_tok_s=round(dec_steps / max(decode_sec, 1e-6), 2),
            tpot_ms=round((decode_sec / dec_steps) * 1000.0, 2),
            hooked_attn_layers=len(self.hooked_layers),
            gdn_layers_optimized=self.gdn_optimized,
            int4_layers_converted=self.int4_converted,
            ple_tables_offloaded=len(self.ple_mmap_modules) or self.ple_offloaded,
            ple_cache_hit_rate_pct=ple_hit_pct,
            ple_ssd_io_reduction_pct=ple_io_red_pct,
            ple_cache_dram_mib=ple_dram_mib,
            full_kv_mib=round(full_b / (1024.0 ** 2), 3),
            hierarchy_kv_mib=round(hier_b / (1024.0 ** 2), 3),
            decode_kv_read_mib=round(read_b / (1024.0 ** 2), 3),
            kv_traffic_reduction_pct=round(red_pct, 2),
            kv_traffic_compression_x=round(full_b / max(1, read_b), 2) if read_b > 0 else 1.0,
            peak_rss_hwm_mib=round(peak_hwm_mib, 2),
            speculative_enabled=speculative_enabled,
            draft_strategy=draft_strategy,
            verify_passes=verify_passes,
            draft_tokens_proposed=total_proposed,
            draft_tokens_accepted=total_accepted,
            acceptance_rate_pct=round(acc_rate, 2),
            avg_tokens_per_pass=round(avg_tok_pass, 2),
            strata_gpu_cache_mib=strata_cache_mib,
            strata_expert_hit_rate_pct=strata_hit_pct,
        )

    @torch.inference_mode()
    def stream_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> Iterator[Tuple[int, Optional[Qwen4EngineStats]]]:
        self.reset_caches()
        input_ids = input_ids.to(self.device)
        prompt_len = int(input_ids.shape[1])
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None

        t0 = time.perf_counter()
        past_cache = None
        chunk_sz = self.prefill_chunk_size if (self.prefill_chunk_size > 0 and prompt_len > self.prefill_chunk_size) else prompt_len
        final_logits: Optional[torch.Tensor] = None
        for c0 in range(0, prompt_len, chunk_sz):
            c1 = min(c0 + chunk_sz, prompt_len)
            prefill_kw: Dict[str, Any] = {"input_ids": input_ids[:, c0:c1], "use_cache": True}
            if past_cache is not None:
                prefill_kw[self._cache_kwarg] = past_cache
                prefill_kw["cache_position"] = torch.arange(c0, c1, device=self.device, dtype=torch.long)
            if self._supports_logits_to_keep:
                prefill_kw["logits_to_keep"] = 1
            out = self.model(**prefill_kw)
            past_cache = self._extract_cache(out)
            if c1 >= prompt_len:
                final_logits = out.logits[:, -1, :]
            del out
        assert final_logits is not None
        nxt = self._sample_next_token(final_logits, temperature=temperature, top_p=top_p)
        ttft_sec = time.perf_counter() - t0

        tok_id = int(nxt.item())
        gen_count = 1
        yield tok_id, None

        t_dec0 = time.perf_counter()
        pos = prompt_len
        fast_runner = self._fast_t1_runner
        for _ in range(max_new_tokens - 1):
            if eos_id is not None and tok_id == eos_id:
                break
            if fast_runner is not None:
                step_logits = fast_runner.step(nxt, past_cache, pos, tok_id_int=tok_id)
                nxt = self._sample_next_token(step_logits, temperature=temperature, top_p=top_p)
            else:
                cache_pos = torch.tensor([pos], device=self.device, dtype=torch.long)
                step_kwargs = {
                    "input_ids": nxt,
                    self._cache_kwarg: past_cache,
                    "cache_position": cache_pos,
                    "use_cache": True,
                }
                out = self.model(**step_kwargs)
                past_cache = self._extract_cache(out)
                nxt = self._sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
            tok_id = int(nxt.item())
            gen_count += 1
            pos += 1
            yield tok_id, None

        if fast_runner is not None:
            fast_runner.flush_pending_gdn_len()
        decode_sec = time.perf_counter() - t_dec0
        yield -1, self._build_stats(prompt_len, gen_count, ttft_sec, decode_sec)

    @torch.inference_mode()
    def speculative_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        draft_len: int = 4,
        min_draft_len: int = 2,
        max_draft_len: int = 8,
        adaptive_gamma: bool = True,
        temperature: float = 0.0,
        top_p: float = 0.9,
        proposer: Optional[PromptNgramDraftProposer | Qwen4MTPDraftProposer] = None,
    ) -> Iterator[Tuple[int, Optional[Qwen4EngineStats]]]:
        """
        1パス投機的検証 + DynamicCache.crop() / VectorizedQwen4HopfieldCache.rollback() による
        厳密 Lossless 投機的デコード (Greedy で stream_generate と 100% 完全一致)。
        """
        self.reset_caches()
        if proposer is None:
            proposer = self.mtp_proposer if self.mtp_proposer is not None else PromptNgramDraftProposer(max_ngram=4, min_ngram=2)
        proposer.reset()
        use_mtp = isinstance(proposer, Qwen4MTPDraftProposer) and proposer.mtp_head is not None
        strategy = "mtp" if use_mtp else "ngram"

        input_ids = input_ids.to(self.device)
        prompt_len = int(input_ids.shape[1])
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None

        self._capture_pre_mixer_h4 = use_mtp
        self._last_pre_mixer_h4 = None

        fast_runner = self._fast_t1_runner
        mtp_runner = self._fast_mtp_runner
        use_stage3_fast_mtp = bool(
            use_mtp
            and fast_runner is not None
            and mtp_runner is not None
            and fast_runner.available
            and mtp_runner.available
            and 1 <= draft_len <= (fast_runner.max_verify_t - 1)
        )
        if use_stage3_fast_mtp:
            assert mtp_runner is not None
            mtp_runner.reset_kv()

        t0 = time.perf_counter()
        past_cache = None
        h_prev: Optional[torch.Tensor] = None
        pending_h4: Optional[torch.Tensor] = None
        pending_toks: List[int] = []
        pending_pos: int = prompt_len
        prev_h4_tail: Optional[torch.Tensor] = None
        chunk_sz = self.prefill_chunk_size if (self.prefill_chunk_size > 0 and prompt_len > self.prefill_chunk_size) else prompt_len
        final_logits: Optional[torch.Tensor] = None

        for c0 in range(0, prompt_len, chunk_sz):
            c1 = min(c0 + chunk_sz, prompt_len)
            prefill_kw: Dict[str, Any] = {"input_ids": input_ids[:, c0:c1], "use_cache": True}
            if past_cache is not None:
                prefill_kw[self._cache_kwarg] = past_cache
                prefill_kw["cache_position"] = torch.arange(c0, c1, device=self.device, dtype=torch.long)
            if self._supports_logits_to_keep:
                prefill_kw["logits_to_keep"] = 1
            self._last_pre_mixer_h4 = None
            out = self.model(**prefill_kw)
            past_cache = self._extract_cache(out)
            if c1 >= prompt_len:
                final_logits = out.logits[:, -1, :]
            del out

            if use_mtp and self._last_pre_mixer_h4 is not None:
                h4_c = self._last_pre_mixer_h4
                if c0 == 0:
                    if c1 >= 2:
                        if use_stage3_fast_mtp:
                            assert mtp_runner is not None
                            mtp_runner.prefill_kv(h4_c[:, :-1, :], input_ids[:, 1:c1], pos_start=1)
                        else:
                            assert isinstance(proposer, Qwen4MTPDraftProposer)
                            proposer.sync_kv(h4_c[:, :-1, :], input_ids[:, 1:c1], pos_start=1)
                else:
                    assert prev_h4_tail is not None
                    h_sync_c = torch.cat([prev_h4_tail, h4_c[:, :-1, :]], dim=1) if (c1 - c0) > 1 else prev_h4_tail
                    if use_stage3_fast_mtp:
                        assert mtp_runner is not None
                        mtp_runner.prefill_kv(h_sync_c, input_ids[:, c0:c1], pos_start=c0)
                    else:
                        assert isinstance(proposer, Qwen4MTPDraftProposer)
                        proposer.sync_kv(h_sync_c, input_ids[:, c0:c1], pos_start=c0)
                prev_h4_tail = h4_c[:, -1:, :].contiguous()
                self._last_pre_mixer_h4 = None

        assert final_logits is not None
        nxt = self._sample_next_token(final_logits, temperature=temperature, top_p=top_p)
        if use_mtp and prev_h4_tail is not None:
            if use_stage3_fast_mtp:
                pending_h4 = prev_h4_tail[0].contiguous()
                self._capture_pre_mixer_h4 = False
            else:
                h_prev = prev_h4_tail
        ttft_sec = time.perf_counter() - t0

        cur_tok = int(nxt.item())
        history: List[int] = input_ids[0].tolist()
        history.append(cur_tok)
        pending_toks = [cur_tok]
        gen_count = 1
        yield cur_tok, None

        t_dec0 = time.perf_counter()
        pos = prompt_len
        cur_gamma = draft_len
        verify_passes = 0
        total_proposed = 0
        total_accepted = 0

        try:
            while gen_count < max_new_tokens:
                if eos_id is not None and cur_tok == eos_id:
                    break

                rem = max_new_tokens - gen_count
                gamma_req = min(cur_gamma, rem - 1) if rem > 1 else 0

                if use_stage3_fast_mtp and pending_h4 is not None:
                    assert fast_runner is not None and mtp_runner is not None
                    if gamma_req == 0:
                        step_logits = fast_runner.step(
                            torch.tensor([[cur_tok]], device=self.device, dtype=torch.long),
                            past_cache, pos, tok_id_int=cur_tok,
                        )
                        verify_passes += 1
                        bonus_tok = int(self._sample_next_token(step_logits, temperature=temperature, top_p=top_p).item())
                        history.append(bonus_tok)
                        gen_count += 1
                        yield bonus_tok, None
                        cur_tok = bonus_tok
                        break

                    # Fused MTP sync (pending_toks) + draft proposal (gamma_req)
                    if gamma_req == 1:
                        h_mtp, d1 = mtp_runner.step_and_predict_id(pending_h4, pending_toks, pos_start=pending_pos)
                        draft_tokens = [d1]
                    else:
                        h_mtp, mtp_logits = mtp_runner.step_and_predict(pending_h4, pending_toks, pos_start=pending_pos)
                        d1 = int(torch.argmax(mtp_logits[0], dim=-1).item())
                        draft_tokens = [d1]
                        saved_kv_len = mtp_runner.kv_len
                        h_cur_m = h_mtp
                        tok_m = d1
                        p_m = pos + 1
                        for _ in range(gamma_req - 1):
                            h_cur_m, ml = mtp_runner.step_and_predict(h_cur_m, [tok_m], pos_start=p_m)
                            tok_m = int(torch.argmax(ml[0], dim=-1).item())
                            draft_tokens.append(tok_m)
                            p_m += 1
                        mtp_runner.truncate_kv(saved_kv_len)

                    k = len(draft_tokens)
                    verify_seq = [cur_tok] + draft_tokens
                    verify_len = k + 1
                    hop_snaps = [m._fast_photon_cache.snapshot() for m in self.hooked_layers]
                    logits_v, h4_v = fast_runner.step_multi(verify_seq, past_cache, pos, return_h4=True)
                    verify_passes += 1
                    total_proposed += k

                    if temperature <= 0.0:
                        target_preds = torch.argmax(logits_v, dim=-1).tolist()
                        n_match = 0
                        for j in range(k):
                            if target_preds[j] == draft_tokens[j]:
                                n_match += 1
                            else:
                                break
                        bonus_tok = int(target_preds[n_match])
                    else:
                        n_match = 0
                        bonus_tok = int(self._sample_next_token(logits_v[0:1], temperature=temperature, top_p=top_p).item())
                        for j in range(k):
                            sampled = int(self._sample_next_token(logits_v[j : j + 1], temperature=temperature, top_p=top_p).item())
                            if sampled == draft_tokens[j]:
                                n_match += 1
                            else:
                                bonus_tok = sampled
                                break
                        if n_match == k:
                            bonus_tok = int(self._sample_next_token(logits_v[k : k + 1], temperature=temperature, top_p=top_p).item())

                    total_accepted += n_match
                    n_keep_in_cache = n_match + 1
                    fast_runner.commit_or_rollback(past_cache, n_keep=n_keep_in_cache, verify_len=verify_len)
                    fast_runner.rollback_photon_caches(self.hooked_layers, hop_snaps, n_keep_in_cache)

                    emitted = draft_tokens[:n_match] + [bonus_tok]
                    assert h4_v is not None
                    pending_h4 = h4_v[:n_keep_in_cache]
                    pending_toks = emitted
                    pending_pos = pos + 1
                    pos += n_keep_in_cache

                    stop_hit = False
                    for tok in emitted:
                        if gen_count >= max_new_tokens:
                            break
                        history.append(tok)
                        gen_count += 1
                        yield tok, None
                        if eos_id is not None and tok == eos_id:
                            stop_hit = True
                            break
                    cur_tok = emitted[-1]
                    if stop_hit:
                        break
                    continue

                if gamma_req > 0:
                    if use_mtp:
                        assert isinstance(proposer, Qwen4MTPDraftProposer)
                        draft_tokens = proposer.propose(history, gamma_req, last_hidden_state=h_prev, pos_start=pos)
                    else:
                        draft_tokens = proposer.propose(history, gamma_req)
                else:
                    draft_tokens = []
                k = len(draft_tokens)
                verify_seq = [cur_tok] + draft_tokens
                verify_len = k + 1

                hop_snaps = [m._fast_photon_cache.snapshot() for m in self.hooked_layers]
                if k > 0 and hasattr(past_cache, "activate_past_recording"):
                    past_cache.activate_past_recording(recurrent_states_to_keep=verify_len)

                verify_tensor = torch.tensor([verify_seq], device=self.device, dtype=torch.long)
                cache_pos = torch.arange(pos, pos + verify_len, device=self.device, dtype=torch.long)
                step_kwargs = {
                    "input_ids": verify_tensor,
                    self._cache_kwarg: past_cache,
                    "cache_position": cache_pos,
                    "use_cache": True,
                }
                out = self.model(**step_kwargs)
                past_cache = self._extract_cache(out)
                h4_verify = self._last_pre_mixer_h4 if use_mtp else None
                verify_passes += 1
                total_proposed += k

                logits = out.logits[0]
                if temperature <= 0.0:
                    target_preds = torch.argmax(logits, dim=-1).tolist()
                    n_match = 0
                    for j in range(k):
                        if target_preds[j] == draft_tokens[j]:
                            n_match += 1
                        else:
                            break
                    bonus_tok = int(target_preds[n_match])
                else:
                    n_match = 0
                    bonus_tok = int(self._sample_next_token(logits[0:1], temperature=temperature, top_p=top_p).item())
                    for j in range(k):
                        sampled = int(self._sample_next_token(logits[j : j + 1], temperature=temperature, top_p=top_p).item())
                        if sampled == draft_tokens[j]:
                            n_match += 1
                        else:
                            bonus_tok = sampled
                            break
                    if n_match == k:
                        bonus_tok = int(self._sample_next_token(logits[k : k + 1], temperature=temperature, top_p=top_p).item())

                total_accepted += n_match
                n_keep_in_cache = n_match + 1
                n_rollback = verify_len - n_keep_in_cache

                if k > 0:
                    past_cache.crop(-n_rollback)
                    for layer in past_cache.layers:
                        if hasattr(layer, "record_past"):
                            layer.record_past = False

                for m, snap in zip(self.hooked_layers, hop_snaps):
                    m._fast_photon_cache.rollback(snap, num_accepted=n_keep_in_cache)

                # MTP キャッシュをメインモデル本物の h4 と確定トークンで厳密同期
                if use_mtp and h_prev is not None and h4_verify is not None:
                    assert isinstance(proposer, Qwen4MTPDraftProposer)
                    if n_match > 0:
                        h_sync = torch.cat([h_prev, h4_verify[:, :n_match, :]], dim=1)
                    else:
                        h_sync = h_prev
                    tok_sync = torch.tensor([[cur_tok] + draft_tokens[:n_match]], device=self.device, dtype=torch.long)
                    proposer.sync_kv(h_sync, tok_sync, pos_start=pos)
                    h_prev = h4_verify[:, n_match : n_match + 1, :]

                emitted = draft_tokens[:n_match] + [bonus_tok]
                pos += n_keep_in_cache

                stop_hit = False
                for tok in emitted:
                    if gen_count >= max_new_tokens:
                        break
                    history.append(tok)
                    gen_count += 1
                    yield tok, None
                    if eos_id is not None and tok == eos_id:
                        stop_hit = True
                        break

                cur_tok = emitted[-1]
                if stop_hit:
                    break

                if adaptive_gamma and k > 0 and not use_mtp:
                    if n_match == k:
                        cur_gamma = min(max_draft_len, cur_gamma + 1)
                    elif n_match == 0:
                        cur_gamma = max(min_draft_len, cur_gamma - 1)
        finally:
            if use_stage3_fast_mtp and fast_runner is not None:
                fast_runner.flush_pending_gdn_len()
            self._capture_pre_mixer_h4 = False
            self._last_pre_mixer_h4 = None

        decode_sec = time.perf_counter() - t_dec0
        yield -1, self._build_stats(
            prompt_len,
            gen_count,
            ttft_sec,
            decode_sec,
            speculative_enabled=True,
            draft_strategy=strategy,
            verify_passes=verify_passes,
            total_proposed=total_proposed,
            total_accepted=total_accepted,
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        reasoning_effort: str = "low",
        stream: bool = False,
        speculative: bool = False,
        draft_len: int = 4,
    ) -> Tuple[str, Qwen4EngineStats]:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                text_in = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort=reasoning_effort,
                )
            except TypeError:
                text_in = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            text_in = prompt

        input_ids = self.tokenizer(text_in, return_tensors="pt")["input_ids"]
        gen_ids: List[int] = []
        final_stats: Optional[Qwen4EngineStats] = None
        gen_iter = (
            self.speculative_generate(input_ids, max_new_tokens=max_new_tokens, draft_len=draft_len, temperature=temperature, top_p=top_p)
            if speculative
            else self.stream_generate(input_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        )
        for tok_id, st in gen_iter:
            if st is not None:
                final_stats = st
                break
            gen_ids.append(tok_id)
            if stream:
                print(self.tokenizer.decode([tok_id], skip_special_tokens=True), end="", flush=True)
        if stream:
            print("", flush=True)
        assert final_stats is not None
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True), final_stats


# ---------------------------------------------------------------------------
# 9. 実物 Qwen4Moe 統合検証 (全4最適化 + 100% Lossless 投機的デコード検証)
# ---------------------------------------------------------------------------

def run_self_test_mini_qwen4(low_ram_32gb: bool = True, work_base_dir: Optional[str] = None) -> Dict[str, Any]:
    from safetensors.torch import save_file
    from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    torch.manual_seed(42)
    device, backend, dt = resolve_device_and_dtype("auto", "bfloat16")
    text_cfg = Qwen4MoeTextConfig(
        vocab_size=2048,
        hidden_size=256,
        num_hidden_layers=4,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_experts=16,
        num_experts_per_tok=4,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        indexer_n_heads=4,
        indexer_head_dim=256,
        indexer_budget=256,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=64,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        ngram_size=3,
        heads_per_ngram=4,
        ngram_vocab_size_base=1024,
        make_ngram_vocab_size_divisible_by=128,
        split_ngram_parts=8,
        eos_token_id=2,
        dtype=dt,
    )
    ref_model = Qwen4MoeForCausalLM(text_cfg).to(dtype=dt).eval()

    ref_ple_emb = ref_model.model.layers[1].ple.ple_embedding.ngram_embedding
    sample_ids = torch.tensor([[0, 17, 128, 1023, 4096, 8191]], dtype=torch.long)
    with torch.no_grad():
        ref_ple_out = ref_ple_emb(sample_ids).to(torch.float16)

    with tempfile.TemporaryDirectory(dir=work_base_dir) as tmp_root:
        ckpt_dir = os.path.join(tmp_root, "mini_qwen4_ckpt")
        offload_dir = os.path.join(tmp_root, "offload")
        os.makedirs(ckpt_dir, exist_ok=True)
        text_cfg.save_pretrained(ckpt_dir)

        sd = ref_model.state_dict()
        weight_map: Dict[str, str] = {}
        shard0: Dict[str, torch.Tensor] = {}
        shard1: Dict[str, torch.Tensor] = {}
        ple_key = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"

        for k, v in sd.items():
            if k == ple_key:
                chunks = torch.tensor_split(v.contiguous(), text_cfg.split_ngram_parts, dim=0)
                for s_i, ch in enumerate(chunks):
                    sk = f"model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_i}.weight"
                    sh_name = f"model-ple-shard-{s_i:02d}.safetensors"
                    save_file({sk: ch.contiguous()}, os.path.join(ckpt_dir, sh_name))
                    weight_map[sk] = sh_name
            elif "layers.0." in k or "layers.1." in k or "embed_tokens" in k:
                shard0[k] = v.contiguous()
                weight_map[k] = "model-00001-of-00002.safetensors"
            else:
                shard1[k] = v.contiguous()
                weight_map[k] = "model-00002-of-00002.safetensors"

        save_file(shard0, os.path.join(ckpt_dir, "model-00001-of-00002.safetensors"))
        save_file(shard1, os.path.join(ckpt_dir, "model-00002-of-00002.safetensors"))
        with open(os.path.join(ckpt_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)

        del ref_model, sd, shard0, shard1
        _malloc_trim()

        loader = StreamingSafetensorsQwen4Loader(
            model_id_or_dir=ckpt_dir,
            offload_dir=offload_dir,
            target_dtype=dt,
            quantize_int4=low_ram_32gb,
            ple_cache_rows=2048,
            model_cls=Qwen4MoeForCausalLM,
        )
        model, load_report = loader.load()

        loaded_ple = model.model.layers[1].ple.ple_embedding.ngram_embedding
        assert isinstance(loaded_ple, MmapPLENgramEmbedding), "PLE table was not replaced!"
        with torch.no_grad():
            test_ple_out = loaded_ple(sample_ids).to(torch.float16)
        max_ple_diff = float((ref_ple_out - test_ple_out).abs().max().item())
        assert max_ple_diff == 0.0, f"PLE mmap mismatch: max_diff={max_ple_diff}"
        loaded_ple.reset_stats()

        inp = torch.randint(10, 200, (1, 256), dtype=torch.long)
        cfg = Qwen4PhotonConfig(router_open_leaf_blocks=4, open_to_leaf=(not low_ram_32gb))
        engine = Qwen4PhotonInferenceEngine(
            model=model,
            tokenizer=None,
            cfg=cfg,
            backend_label=backend,
            low_ram_32gb=low_ram_32gb,
            ple_mode="mmap_disk",
            ple_mmap_dir=os.path.join(offload_dir, "ple_mmap"),
            ple_cache_rows=2048,
            quantize_universal_int4=False,
            optimize_gdn_non_cuda=True,
        )

        # 1) 標準 Greedy デコード (Vectorized Hopfield + Group-First INT4 MoE + Fast GDN + L1 LRU PLE)
        std_toks: List[int] = []
        std_stats: Optional[Qwen4EngineStats] = None
        for tid, st in engine.stream_generate(inp, max_new_tokens=32, temperature=0.0):
            if st is not None:
                std_stats = st
            else:
                std_toks.append(tid)

        # 2) Lossless 投機的デコード (同一入力で 100% 厳密一致を確認)
        loaded_ple.reset_stats()
        spec_toks: List[int] = []
        spec_stats: Optional[Qwen4EngineStats] = None
        for tid, st in engine.speculative_generate(inp, max_new_tokens=32, draft_len=4, temperature=0.0):
            if st is not None:
                spec_stats = st
            else:
                spec_toks.append(tid)

        assert std_toks == spec_toks, f"Speculative mismatch! std={std_toks[:10]} vs spec={spec_toks[:10]}"

        engine.close()
        loaded_ple.close()
        del engine, model, loaded_ple
        gc.collect()

    assert std_stats is not None and spec_stats is not None
    result = {
        "streaming_loader": load_report,
        "ple_exact_max_diff_fp16": max_ple_diff,
        "speculative_greedy_exact_match": f"{len(spec_toks)}/{len(std_toks)} (100%)",
        "standard_decode_stats": std_stats.__dict__,
        "speculative_decode_stats": spec_stats.__dict__,
    }
    print(f"[Mini Qwen4Moe v3 Unified Self-Test | backend={backend} | low_ram_32gb={low_ram_32gb}] PASSED!")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


# ---------------------------------------------------------------------------
# 10. MmapPLENgramEmbedding L1 LRU ホットキャッシュ実測ベンチマーク
# ---------------------------------------------------------------------------

def run_ple_cache_benchmark(
    offload_dir: str,
    num_rows: int = 1_048_576,
    embedding_dim: int = 128,
    cache_rows: int = 65536,
    heads_per_token: int = 16,
    num_decode_tokens: int = 5000,
    cold_miss_trials: int = 100,
) -> Dict[str, Any]:
    os.makedirs(offload_dir, exist_ok=True)
    mmap_path = os.path.join(offload_dir, "bench_ple_table.bin")
    expected_bytes = num_rows * embedding_dim * 2

    if not os.path.exists(mmap_path) or os.path.getsize(mmap_path) != expected_bytes:
        rng = np.random.default_rng(42)
        mm = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=(num_rows, embedding_dim))
        chunk = 131072
        for start in range(0, num_rows, chunk):
            end = min(start + chunk, num_rows)
            mm[start:end] = rng.standard_normal((end - start, embedding_dim)).astype(np.float16)
        mm.flush()
        if getattr(mm, "_mmap", None) is not None:
            mm._mmap.close()
        del mm

    emb = MmapPLENgramEmbedding(
        mmap_path=mmap_path,
        num_embeddings=num_rows,
        embedding_dim=embedding_dim,
        np_dtype=np.float16,
        output_dtype=torch.bfloat16,
        cache_rows=cache_rows,
        read_only=True,
    )

    emb.warm_cache(list(range(cache_rows)))
    emb.reset_stats()

    rng = np.random.default_rng(123)
    hit_queries = [
        torch.from_numpy(rng.integers(0, cache_rows, size=(1, 1, heads_per_token), dtype=np.int64))
        for _ in range(2000)
    ]
    hit_lat_us: List[float] = []
    for q in hit_queries:
        t0 = time.perf_counter()
        _ = emb(q)
        hit_lat_us.append((time.perf_counter() - t0) * 1e6)

    emb_nocache = MmapPLENgramEmbedding(
        mmap_path=mmap_path,
        num_embeddings=num_rows,
        embedding_dim=embedding_dim,
        np_dtype=np.float16,
        output_dtype=torch.bfloat16,
        cache_rows=0,
        read_only=True,
    )
    miss_queries_warm = [
        torch.from_numpy(rng.integers(cache_rows, num_rows, size=(1, 1, heads_per_token), dtype=np.int64))
        for _ in range(1000)
    ]
    for q in miss_queries_warm[:100]:
        _ = emb_nocache(q)
    warm_miss_lat_us: List[float] = []
    for q in miss_queries_warm[:500]:
        t0 = time.perf_counter()
        _ = emb_nocache(q)
        warm_miss_lat_us.append((time.perf_counter() - t0) * 1e6)

    cold_miss_lat_us: List[float] = []
    fadvise_ok = True
    for _ in range(cold_miss_trials):
        fadvise_ok = emb_nocache.evict_os_page_cache() and fadvise_ok
        q = torch.from_numpy(rng.integers(cache_rows, num_rows, size=(1, 1, heads_per_token), dtype=np.int64))
        t0 = time.perf_counter()
        _ = emb_nocache(q)
        cold_miss_lat_us.append((time.perf_counter() - t0) * 1e6)

    zipf_results: Dict[str, Any] = {}
    for label, alpha in [("zipf_1.40_hot_ngrams", 1.40), ("zipf_1.25_heavy_tail", 1.25)]:
        emb.clear_cache()
        emb.warm_cache(list(range(cache_rows)))
        emb.reset_stats()
        emb.evict_os_page_cache()

        raw = rng.zipf(alpha, size=(num_decode_tokens, heads_per_token))
        ids_mat = (raw - 1) % num_rows
        t_start = time.perf_counter()
        for t in range(num_decode_tokens):
            q = torch.from_numpy(ids_mat[t].reshape(1, 1, heads_per_token))
            _ = emb(q)
        elapsed_sec = time.perf_counter() - t_start
        st = emb.cache_stats()
        st["mean_token_latency_us"] = round((elapsed_sec / num_decode_tokens) * 1e6, 2)
        zipf_results[label] = st

    emb.close()
    emb_nocache.close()
    del emb, emb_nocache
    gc.collect()
    try:
        os.remove(mmap_path)
    except OSError:
        pass

    def _pct_summary(arr: List[float]) -> Dict[str, float]:
        a = np.array(arr, dtype=np.float64)
        return {
            "mean_us": round(float(a.mean()), 2),
            "p50_us": round(float(np.percentile(a, 50)), 2),
            "p95_us": round(float(np.percentile(a, 95)), 2),
            "p99_us": round(float(np.percentile(a, 99)), 2),
        }

    report = {
        "config": {
            "table_rows": num_rows,
            "embedding_dim": embedding_dim,
            "table_disk_mib": round(expected_bytes / (1024.0 ** 2), 2),
            "l1_cache_rows": cache_rows,
            "l1_cache_dram_mib": round((cache_rows * embedding_dim * 2) / (1024.0 ** 2), 2),
            "heads_per_token": heads_per_token,
            "posix_fadvise_cold_evict": fadvise_ok,
        },
        "latency_per_token_16heads": {
            "l1_lru_hit_dram": _pct_summary(hit_lat_us),
            "l1_miss_warm_os_pagecache": _pct_summary(warm_miss_lat_us),
            "l1_miss_cold_ssd_io": _pct_summary(cold_miss_lat_us),
            "speedup_hit_vs_cold_ssd_x": round(
                float(np.mean(cold_miss_lat_us)) / max(float(np.mean(hit_lat_us)), 1e-6), 2
            ),
        },
        "zipf_workloads": zipf_results,
    }
    print("=== MmapPLENgramEmbedding L1 LRU Hot Cache Benchmark ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B 専用 PHOTON 統合推論エンジン v3")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--device", choices=["auto", "cuda", "rocm", "mps", "xpu", "directml", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "bfloat16", "float16"], default="auto")
    parser.add_argument("--mode", choices=["generate", "benchmark", "chat"], default="benchmark")
    parser.add_argument("--low_ram_32gb", action="store_true", help="32GB DRAM 向けゼロOOM ストリーミングロード + INT4 + PLE SSD mmap")
    parser.add_argument("--offload_dir", type=str, default="./qwen4_offload", help="PLE SSD mmap 保存先 (NVMe SSD 推奨)")
    parser.add_argument("--ple_mode", choices=["auto", "mmap_disk", "cpu_ram", "keep"], default="auto")
    parser.add_argument("--ple_cache_rows", type=int, default=262144, help="MmapPLENgramEmbedding 前面 L1 LRU キャッシュ行数")
    parser.add_argument("--strata_gpu_cache_gb", type=float, default=0.0, help="Strata 式 Dynamic GPU Expert Cache の VRAM 予算 (GiB, 例: 6.5)")
    parser.add_argument("--strata_zc_cache_gb", type=float, default=-1.0, help="Strata 式 hipHostRegister Zero-Copy Host RAM キャッシュ予算 (GiB, -1=HIP Turbo時自動4.5GiB, 0=無効)")
    parser.add_argument("--strata_cpu_l2_gb", type=float, default=0.0, help="Strata 式 L2 CPU RAM ウォームキャッシュの予算 (GiB, SSD mmap 時のランダムI/O削減)")
    parser.add_argument("--strata_experts_per_layer", type=int, default=0, help="Strata 式キャッシュの1層あたりエキスパート数 (指定時は --strata_gpu_cache_gb より優先)")
    parser.add_argument("--moe_mmap", action="store_true", help="MoE INT4 エキスパート本体 (15.8 GiB) を NVMe SSD mmap へ永続化し RAM 消費と2回目以降の起動時間を劇的削減")
    parser.add_argument("--keep_linear_bf16", action="store_true", help="非 MoE 言語 Linear (424層, 3.3 GiB) を INT4 化せず生 BF16 で高速実行 (デコード 3.35x 高速)")
    parser.add_argument("--keep_embed_on_cpu", action="store_true", help="embed_tokens (0.95 GiB) を CPU に残して VRAM を MoE キャッシュへ解放")
    parser.add_argument("--skip_vision", action="store_true", help="テキスト推論時に Vision Tower (model.visual) のロードをスキップ")
    parser.add_argument("--hip_turbo", action="store_true", help="ROCm カスタム HIPRTC 融合カーネル (MoE/GDN/HC) + RDNA3 sudot4 INT8 Linear + Dual-Pool Zero-Copy を有効化")
    parser.add_argument("--no_hip_turbo", action="store_true", help="ROCm 環境でも HIP Turbo を無効化して標準 PyTorch パスを使用")
    parser.add_argument("--moe_q3", action="store_true", help="全 40 層 MoE を Q3_G128_ASYM (3.25 bpw, 12.19 GiB) へ変換キャッシュし VRAM + Zero-Copy 全常駐 (ミス0%・同期0回) で 10+ tok/s 推論")
    parser.add_argument("--dense_q4", action="store_true", help="非 MoE 密結合 Linear + lm_head を Q4_G32_ASYM (sudot4) へ圧縮し 15+ tok/s へ高速化 + MoE VRAM 常駐層を拡大")
    parser.add_argument("--no_dense_q4", action="store_true", help="--turbo_10tps 時でも密結合 Linear を INT8 のまま維持 (精度重視)")
    parser.add_argument("--q3_vram_layers", type=int, default=0, help="--moe_q3 時に GPU VRAM へ全常駐させる MoE 層数 (0=自動: dense_q4+MTP時19 / dense_q4時21 / INT8時18)")
    parser.add_argument("--q3_zc_layers", type=int, default=0, help="--moe_q3 時に Zero-Copy Host RAM へ全常駐させる MoE 層数 (0=自動: dense_q4+MTP時19 / dense_q4時19[40/40全常駐] / INT8時12)")
    parser.add_argument("--fast_gpu_strata", action="store_true", help="GPU Strata 最高速プリセット (--low_ram_32gb + --moe_mmap + --keep_linear_bf16 + --skip_vision + ROCm時 --hip_turbo)")
    parser.add_argument("--turbo_10tps", action="store_true", help="最高速プリセット (--fast_gpu_strata + --moe_q3 + --dense_q4)")
    parser.add_argument("--load_in_4bit", action="store_true", help="CUDA/ROCm で bitsandbytes 4-bit を使用 (非CUDA/32GB時は UniversalInt4)")
    parser.add_argument("--speculative", action="store_true", help="Lossless 投機的デコード (Prompt N-gram / MTP) を有効化")
    parser.add_argument("--use_mtp", action="store_true", help="Qwen4 付属の mtp.* (Multi-Token Prediction) ヘッドをロードして投機的デコードを実行")
    parser.add_argument("--draft_len", type=int, default=0, help="投機的デコードのドラフト長 (0=自動: MTP時は最速の1, N-gram時は4)")
    parser.add_argument("--no_fast_gdn", action="store_true", help="非CUDA向け Gated DeltaNet 高速パッチを無効化")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--load_calib", type=str, default="")
    parser.add_argument("--prompt", type=str, default="富士通のPHOTONとQwen4-35B-A3Bの特徴を比較して簡潔に解説してください。")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning_effort", choices=["off", "low", "high", "xhigh"], default="low")
    parser.add_argument("--open_leaf_blocks", type=int, default=12, help="Leaf 展開時に開く最大ブロック数 (既定 12 = 192 tok)")
    parser.add_argument("--open_l2_ratio", type=float, default=0.35, help="L2 ルーターで開くグループ比率 (既定 0.35)")
    parser.add_argument("--photon_beta", type=float, default=12.0, help="Modern Hopfield 圧縮温度 beta (既定 12.0; num_atoms >= 3 または --no_hard_anchor 時に有効)")
    parser.add_argument("--open_to_leaf", action="store_true", help="--low_ram_32gb 時でも Leaf 展開を有効化 (Needle 検索精度向上)")
    parser.add_argument("--no_hard_anchor", action="store_true", help="ブロック内特異トークンの Hard-Anchor 生保持を無効化")
    parser.add_argument("--no_nope_routing", action="store_true", help="NoPE 192次元ルーティングを無効化して全次元ルーティングに戻す")
    parser.add_argument("--prefill_chunk_size", type=int, default=256, help="8GB VRAM OOM 防止用チャンクプリフィルサイズ (0で無効)")
    parser.add_argument("--self_test_mini_qwen4", action="store_true")
    parser.add_argument("--benchmark_ple_cache", action="store_true")
    args = parser.parse_args()

    if args.self_test_mini_qwen4:
        run_self_test_mini_qwen4(low_ram_32gb=args.low_ram_32gb or True)
        return

    if args.benchmark_ple_cache:
        run_ple_cache_benchmark(offload_dir=args.offload_dir, cache_rows=args.ple_cache_rows)
        return

    device, backend, torch_dtype = resolve_device_and_dtype(args.device, args.dtype)
    os.makedirs(args.offload_dir, exist_ok=True)

    if args.turbo_10tps:
        args.fast_gpu_strata = True
        args.moe_q3 = True
        if not args.no_dense_q4:
            args.dense_q4 = True

    if args.fast_gpu_strata:
        args.low_ram_32gb = True
        args.moe_mmap = True
        args.keep_linear_bf16 = True
        args.skip_vision = True
        if backend == "rocm" and not args.no_hip_turbo:
            args.hip_turbo = True

    use_hip_turbo = bool(args.hip_turbo and backend == "rocm" and not args.no_hip_turbo)
    if use_hip_turbo:
        args.keep_embed_on_cpu = True
        try:
            from qwen4_hip_kernels import HipRuntime
            hip_rt = HipRuntime.get(cache_dir=os.path.join(args.offload_dir, "hip_cache"))
            if not hip_rt.available:
                use_hip_turbo = False
        except Exception:
            use_hip_turbo = False
    use_moe_q3 = bool(args.moe_q3 and use_hip_turbo)
    use_dense_q4 = bool(args.dense_q4 and use_hip_turbo and not args.no_dense_q4)
    q3_vram_layers = args.q3_vram_layers if args.q3_vram_layers > 0 else (20 if (use_dense_q4 and args.use_mtp) else (21 if use_dense_q4 else 18))
    q3_zc_layers = args.q3_zc_layers if args.q3_zc_layers > 0 else (20 if (use_dense_q4 and args.use_mtp) else (19 if use_dense_q4 else 12))

    ple_mode = args.ple_mode
    if ple_mode == "auto":
        ple_mode = "mmap_disk" if args.low_ram_32gb else ("cpu_ram" if backend != "cpu" else "keep")

    if args.use_mtp:
        args.speculative = True
    if args.draft_len <= 0:
        args.draft_len = 1 if args.use_mtp else 4

    t0 = time.perf_counter()
    print(
        f"Loading {args.model} | backend={backend} ({device}) | dtype={torch_dtype} | "
        f"low_ram_32gb={args.low_ram_32gb} | ple_mode={ple_mode} | speculative={args.speculative} | "
        f"mtp={args.use_mtp} | hip_turbo={use_hip_turbo}...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    if args.low_ram_32gb:
        loader = StreamingSafetensorsQwen4Loader(
            model_id_or_dir=args.model,
            offload_dir=args.offload_dir,
            target_dtype=torch_dtype,
            quantize_int4=True,
            quantize_linear_int4=(not args.keep_linear_bf16),
            moe_mmap=args.moe_mmap,
            skip_vision=args.skip_vision,
            ple_cache_rows=args.ple_cache_rows,
        )
        model, load_report = loader.load()
        print(f"[StreamingLoader] {json.dumps(load_report, ensure_ascii=False)}", flush=True)
        if backend in ("cuda", "rocm", "mps", "xpu", "directml"):
            if use_moe_q3:
                # 10+ tok/s モード: CPU 上で GDN/HC/SE 融合 & 密結合 Q4/INT8 量子化を先行適用 (VRAM 断片化 0 GiB!)
                patch_qwen4_gated_delta_net_non_cuda(model)
                patch_qwen4_hyper_connections_and_shared_expert(model)
                from qwen4_hip_kernels import enable_hip_turbo_optimizations
                model._hip_turbo_report = enable_hip_turbo_optimizations(
                    model, gpu_device=device, mtp_head=None, offload_dir=args.offload_dir, quantize_lm_head=True, use_dense_q4=use_dense_q4
                )
                model._hip_turbo_pre_applied = True
                gc.collect()
                torch.cuda.empty_cache()

                lm = model.model.language_model
                for child_name, child in lm.named_children():
                    if args.keep_embed_on_cpu and child_name == "embed_tokens":
                        emb_mod = child.to("cpu")
                        orig_emb_fwd = emb_mod.forward

                        def _make_cpu_emb_fwd_q3(fn, target_dev: torch.device):
                            def cpu_emb_fwd(input_ids: torch.Tensor) -> torch.Tensor:
                                out_dev = input_ids.device if input_ids.device.type != "cpu" else target_dev
                                ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.to("cpu")
                                return fn(ids_cpu).to(out_dev, non_blocking=(out_dev.type == "cuda"))
                            return cpu_emb_fwd

                        emb_mod.forward = _make_cpu_emb_fwd_q3(orig_emb_fwd, device)
                        continue
                    child.to(device)
                if hasattr(model, "lm_head"):
                    model.lm_head.to(device)
                gc.collect()
                torch.cuda.empty_cache()
            else:
                use_strata = args.strata_gpu_cache_gb > 0.0 or args.strata_experts_per_layer > 0 or use_hip_turbo
                if not use_strata and backend in ("cuda", "rocm") and torch.cuda.is_available():
                    _, total_vram = torch.cuda.mem_get_info(device)
                    if total_vram < 22 * (1024 ** 3):
                        use_strata = True
                        args.strata_gpu_cache_gb = max(2.0, min(5.5, total_vram / (1024 ** 3) - 6.0))
                if use_strata:
                    if args.strata_gpu_cache_gb > 0.0:
                        vram_gb = args.strata_gpu_cache_gb
                    elif use_hip_turbo:
                        vram_gb = 6.0
                    else:
                        vram_gb = 4.5
                    zc_gb = args.strata_zc_cache_gb if args.strata_zc_cache_gb >= 0.0 else (4.0 if use_hip_turbo else 0.0)
                    strata_rep = enable_strata_gpu_offload(
                        model,
                        gpu_device=device,
                        gpu_cache_gb=vram_gb,
                        experts_per_layer=args.strata_experts_per_layer,
                        cpu_l2_gb=args.strata_cpu_l2_gb,
                        zero_copy_cache_gb=zc_gb,
                        keep_embed_on_cpu=args.keep_embed_on_cpu,
                        use_hip_moe=use_hip_turbo,
                        pre_apply_hip_turbo=use_hip_turbo,
                        offload_dir=args.offload_dir,
                        dense_q4=use_dense_q4,
                    )
                    print(f"[Strata GPU Offload] {json.dumps(strata_rep, ensure_ascii=False)}", flush=True)
                else:
                    for _, child in model.named_children():
                        child.to(device)
        use_universal_int4_post = False
    else:
        from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration

        use_bnb_4bit = args.load_in_4bit and backend in ("cuda", "rocm")
        use_universal_int4_post = args.load_in_4bit and not use_bnb_4bit
        load_kwargs: Dict[str, Any] = {
            "dtype": torch_dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
        }
        if backend in ("cuda", "rocm"):
            load_kwargs["device_map"] = "auto"
        if use_bnb_4bit:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )
        model = Qwen4MoeForConditionalGeneration.from_pretrained(args.model, **load_kwargs).eval()
        if backend in ("mps", "xpu", "directml"):
            model = model.to(device)

    cfg = Qwen4PhotonConfig(
        default_beta=args.photon_beta,
        router_open_l2_ratio=args.open_l2_ratio,
        router_open_leaf_blocks=args.open_leaf_blocks,
        open_to_leaf=(True if args.open_to_leaf else (not args.low_ram_32gb)),
    )
    cfg.nope_start_dim = 64
    cfg.use_hard_anchor = not args.no_hard_anchor
    cfg.use_nope_routing = not args.no_nope_routing
    if args.load_calib and os.path.exists(args.load_calib):
        with open(args.load_calib, "r", encoding="utf-8") as f:
            cfg.layer_betas = json.load(f).get("layer_betas")

    mtp_head: Optional[Qwen4MTPHead] = None
    if args.use_mtp:
        text_cfg = getattr(model.config, "text_config", model.config)
        stage_mtp_q3 = bool(use_moe_q3 and use_hip_turbo)
        mtp_head = load_qwen4_mtp_head(
            model_id_or_dir=args.model,
            offload_dir=args.offload_dir,
            text_config=text_cfg,
            target_dtype=torch_dtype,
            device=device,
            keep_on_cpu=stage_mtp_q3,
        )
        if mtp_head is not None and stage_mtp_q3:
            from qwen4_hip_kernels import (
                HipRuntime,
                _fuse_and_quantize_qwen4_modules_hip,
                quantize_language_linears_hip_int8,
                convert_or_load_mtp_q3_resident,
            )
            hip_m = HipRuntime.get(cache_dir=os.path.join(args.offload_dir, "hip_cache"))
            if hip_m.available:
                s_m = _fuse_and_quantize_qwen4_modules_hip(mtp_head, gpu_device=device, hip=hip_m, use_dense_q4=use_dense_q4)
                s_m.update(
                    quantize_language_linears_hip_int8(
                        mtp_head, gpu_device=device, quantize_lm_head=False, quantize_router=False, use_dense_q4=use_dense_q4
                    )
                )
                s_q3m = convert_or_load_mtp_q3_resident(mtp_head, device, args.offload_dir, use_zero_copy=True, strata_experts=0)
                s_m.update(s_q3m)
                mtp_head = mtp_head.to(device)
                mtp_head._hip_mtp_pre_applied = True
                mtp_head._hip_mtp_report = s_m
                gc.collect()
                torch.cuda.empty_cache()

    if use_moe_q3:
        from qwen4_hip_kernels import convert_or_load_moe_q3_resident
        convert_or_load_moe_q3_resident(
            model=model,
            gpu_device=device,
            offload_dir=args.offload_dir,
            max_vram_layers=q3_vram_layers,
            max_zc_layers=q3_zc_layers,
        )

    engine = Qwen4PhotonInferenceEngine(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        backend_label=backend,
        low_ram_32gb=args.low_ram_32gb,
        ple_mode=ple_mode,
        ple_mmap_dir=os.path.join(args.offload_dir, "ple_mmap"),
        ple_cache_rows=args.ple_cache_rows,
        quantize_universal_int4=use_universal_int4_post,
        optimize_gdn_non_cuda=(not args.no_fast_gdn),
        use_compile=args.compile,
        mtp_head=mtp_head,
        hip_turbo=use_hip_turbo,
        offload_dir=args.offload_dir,
        dense_q4=use_dense_q4,
        prefill_chunk_size=args.prefill_chunk_size,
    )

    print(
        f"[Qwen4-35B-A3B PHOTON v3 Ready] loaded in {time.perf_counter()-t0:.2f}s | "
        f"backend={backend} | attn={len(engine.hooked_layers)} | gdn_opt={engine.gdn_optimized} | ple_mmap={len(engine.ple_mmap_modules)}",
        flush=True,
    )

    try:
        if args.mode == "chat":
            print("対話モード開始 (終了するには 'exit' または Ctrl+C)", flush=True)
            while True:
                try:
                    user_msg = input("\nUser> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not user_msg or user_msg.lower() in ("exit", "quit"):
                    break
                print("Assistant> ", end="", flush=True)
                _, st = engine.generate(
                    user_msg,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    reasoning_effort=args.reasoning_effort,
                    stream=True,
                    speculative=args.speculative,
                    draft_len=args.draft_len,
                )
                print(
                    f"  [{st.decode_tok_s} tok/s | TTFT {st.ttft_sec}s | KV削減 {st.kv_traffic_reduction_pct}% | "
                    f"PLE L1ヒット {st.ple_cache_hit_rate_pct}%]"
                )
        elif args.mode == "benchmark":
            _, stats = engine.generate(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                reasoning_effort=args.reasoning_effort,
                stream=False,
                speculative=args.speculative,
                draft_len=args.draft_len,
            )
            print("=== Qwen4-35B-A3B PHOTON Engine v3 Benchmark ===")
            print(json.dumps(stats.__dict__, ensure_ascii=False, indent=2))
        else:
            _, stats = engine.generate(
                args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                reasoning_effort=args.reasoning_effort,
                stream=True,
                speculative=args.speculative,
                draft_len=args.draft_len,
            )
            print(f"\n[Stats] {stats}")
    finally:
        engine.close()


if __name__ == "__main__":
    main()