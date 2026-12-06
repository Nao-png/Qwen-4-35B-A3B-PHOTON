#!/usr/bin/env python3
"""
Qwen/Qwen4-35B-A3B 専用 最新 Kozuchi PHOTON 変換・キャリブレーション・推論スクリプト
(qwen4_35b_photon_converter.py)

Qwen4-35B-A3B (transformers >= 5.26.0 / Qwen4MoeForConditionalGeneration) の構造に完全最適化:
  - 全40層のうち:
      * 30層 Gated DeltaNet (線形Attention, O(1)メモリ) -> そのまま無改変で維持
      * 10層 Qwen4MoeTextAttention (QSA: Q=16, KV=2, head_dim=256,
        partial_rotary_factor=0.25, 部分RoPE=64)
        -> 最新 PHOTON (Modern Hopfield 階層アトム + トップダウン展開 + 単一Softmax) へ変換
      * 256 Expert MoE (Active 8 + Shared 1) / 4-stream Gated Residual (HyperConnections) /
        20.5B N-gram PLE テーブル / Vision Tower (Qwen4MoeVisionAttention) -> すべて無改変で維持
  - 重みは1ビットも破壊・再学習せず、10層の Qwen4MoeTextAttention のみ少量データで
    Hopfield 逆温度 beta_l を自動キャリブレーション
  - CUDA (BF16 / FP8 / bitsandbytes 4-bit / multi-GPU device_map="auto")・Apple Silicon (MPS)・CPU 対応

使い方 (お手元の GPU / Mac / ワークステーション):
  # 1. FP8公式チェックポイント + PHOTON 変換 (VRAM 48GB〜 / 単一GPU + PLEホストRAMオフロード)
  python qwen4_35b_photon_converter.py --model Qwen/Qwen4-35B-A3B-FP8 --calibrate

  # 2. BF16版を 4-bit 量子化 + PHOTON 変換 (VRAM 32GB〜48GB 推奨)
  python qwen4_35b_photon_converter.py --model Qwen/Qwen4-35B-A3B --load_in_4bit --calibrate

  # 3. 構造検証テスト (小型ランダム初期化 Qwen4Moe で手元の軽量環境でも即テスト可能)
  python qwen4_35b_photon_converter.py --self_test_mini_qwen4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


# ---------------------------------------------------------------------------
# 1. Qwen4-35B-A3B 用 PHOTON 設定
# ---------------------------------------------------------------------------

@dataclass
class Qwen4PhotonConfig:
    sink_tokens: int = 8                 # Attention Sink 保護トークン数
    recent_window: int = 64              # 直近ウィンドウ保護トークン数
    leaf_block_size: int = 16            # リーフブロック長 (16トークン)
    l1_atoms: int = 2                    # Level 1: 16トークン -> 2アトム (8x圧縮)
    l2_group_blocks: int = 4             # Level 2: L1ブロック4個 (=64トークン) -> 2スーパーアトム (32x圧縮)
    l2_atoms: int = 2
    hopfield_iters: int = 3              # Modern Hopfield 更新反復回数
    default_beta: float = 2.0            # デフォルト逆温度 beta
    router_open_l2_ratio: float = 0.25   # Level 2 展開比率
    router_open_leaf_blocks: int = 8     # Qwen4 (head_dim=256) 用: リーフ展開する上位ブロック数 (128トークン)
    open_to_leaf: bool = True            # True: 必要箇所のみリーフ展開(高精度) / False: L1止め(最小VRAM)
    router_radius_gamma: float = 0.05    # LycheeCluster型 カバー半径上界係数
    layer_betas: Optional[Dict[str, float]] = None


# ---------------------------------------------------------------------------
# 2. Modern Hopfield 重み付きアトム圧縮 (head_dim=256 完全対応・質量保存)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# 3. Qwen4 Text Attention (10層) 用 Modern Hopfield 階層 KV キャッシュ
# ---------------------------------------------------------------------------

class Qwen4HopfieldLayerCache:
    def __init__(self, cfg: Qwen4PhotonConfig, beta: float):
        self.cfg = cfg
        self.beta = beta
        self.reset()

    def reset(self) -> None:
        self.total_tokens_seen = 0
        self.last_read_entries = 0
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.recent_k: Optional[torch.Tensor] = None
        self.recent_v: Optional[torch.Tensor] = None

        self.leaf_blocks_k: List[torch.Tensor] = []
        self.leaf_blocks_v: List[torch.Tensor] = []
        self.l1_blocks_k: List[torch.Tensor] = []
        self.l1_blocks_v: List[torch.Tensor] = []
        self.l1_blocks_w: List[torch.Tensor] = []
        self.l1_blocks_r: List[torch.Tensor] = []

        self.l2_groups_k: List[torch.Tensor] = []
        self.l2_groups_v: List[torch.Tensor] = []
        self.l2_groups_w: List[torch.Tensor] = []
        self.l2_groups_r: List[torch.Tensor] = []
        self._l2_built_up_to_l1 = 0

        self._dirty = True
        self._leaf_k_cat = self._leaf_v_cat = None
        self._l1_k_cat = self._l1_v_cat = self._l1_logw_cat = self._l1_r_cat = None
        self._l2_k_cat = self._l2_v_cat = self._l2_logw_cat = self._l2_r_cat = None

    @torch.no_grad()
    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        s = k_new.shape[1]
        self.total_tokens_seen += s
        cfg = self.cfg

        if self.sink_k is None:
            take = min(cfg.sink_tokens, s)
            self.sink_k = k_new[:, :take, :].contiguous()
            self.sink_v = v_new[:, :take, :].contiguous()
            k_rem, v_rem = k_new[:, take:, :], v_new[:, take:, :]
        elif self.sink_k.shape[1] < cfg.sink_tokens:
            need = cfg.sink_tokens - self.sink_k.shape[1]
            take = min(need, s)
            self.sink_k = torch.cat([self.sink_k, k_new[:, :take, :]], dim=1)
            self.sink_v = torch.cat([self.sink_v, v_new[:, :take, :]], dim=1)
            k_rem, v_rem = k_new[:, take:, :], v_new[:, take:, :]
        else:
            k_rem, v_rem = k_new, v_new

        if k_rem.shape[1] == 0:
            return

        if self.recent_k is None:
            self.recent_k = k_rem.contiguous()
            self.recent_v = v_rem.contiguous()
        else:
            self.recent_k = torch.cat([self.recent_k, k_rem], dim=1)
            self.recent_v = torch.cat([self.recent_v, v_rem], dim=1)

        while self.recent_k.shape[1] >= cfg.recent_window + cfg.leaf_block_size:
            blk_k = self.recent_k[:, : cfg.leaf_block_size, :].contiguous()
            blk_v = self.recent_v[:, : cfg.leaf_block_size, :].contiguous()
            self.recent_k = self.recent_k[:, cfg.leaf_block_size :, :].contiguous()
            self.recent_v = self.recent_v[:, cfg.leaf_block_size :, :].contiguous()

            if cfg.open_to_leaf:
                self.leaf_blocks_k.append(blk_k)
                self.leaf_blocks_v.append(blk_v)

            ka, va, wa, ra = modern_hopfield_compress_block(
                blk_k, blk_v, None, num_atoms=cfg.l1_atoms, beta=self.beta, num_iters=cfg.hopfield_iters
            )
            self.l1_blocks_k.append(ka)
            self.l1_blocks_v.append(va)
            self.l1_blocks_w.append(wa)
            self.l1_blocks_r.append(ra)
            self._dirty = True

            while len(self.l1_blocks_k) - self._l2_built_up_to_l1 >= cfg.l2_group_blocks:
                g0 = self._l2_built_up_to_l1
                g1 = g0 + cfg.l2_group_blocks
                gk = torch.cat(self.l1_blocks_k[g0:g1], dim=1)
                gv = torch.cat(self.l1_blocks_v[g0:g1], dim=1)
                gw = torch.cat(self.l1_blocks_w[g0:g1], dim=1)
                ka2, va2, wa2, r2 = modern_hopfield_compress_block(
                    gk, gv, gw, num_atoms=cfg.l2_atoms, beta=self.beta, num_iters=cfg.hopfield_iters
                )
                self.l2_groups_k.append(ka2)
                self.l2_groups_v.append(va2)
                self.l2_groups_w.append(wa2)
                self.l2_groups_r.append(r2)
                self._l2_built_up_to_l1 = g1

    def _sync(self) -> None:
        if not self._dirty:
            return
        if self.leaf_blocks_k:
            self._leaf_k_cat = torch.stack(self.leaf_blocks_k, dim=1)
            self._leaf_v_cat = torch.stack(self.leaf_blocks_v, dim=1)
        if self.l1_blocks_k:
            self._l1_k_cat = torch.stack(self.l1_blocks_k, dim=1)
            self._l1_v_cat = torch.stack(self.l1_blocks_v, dim=1)
            self._l1_logw_cat = torch.log(torch.stack(self.l1_blocks_w, dim=1).clamp_min(1e-6))
            self._l1_r_cat = torch.stack(self.l1_blocks_r, dim=1)
        if self.l2_groups_k:
            self._l2_k_cat = torch.stack(self.l2_groups_k, dim=1)
            self._l2_v_cat = torch.stack(self.l2_groups_v, dim=1)
            self._l2_logw_cat = torch.log(torch.stack(self.l2_groups_w, dim=1).clamp_min(1e-6))
            self._l2_r_cat = torch.stack(self.l2_groups_r, dim=1)
        self._dirty = False

    def full_kv_bytes(self) -> int:
        if self.sink_k is None:
            return 0
        h_kv, _, d = self.sink_k.shape
        return 2 * h_kv * self.total_tokens_seen * d * self.sink_k.element_size()

    def decode_read_bytes(self) -> int:
        if self.sink_k is None:
            return 0
        h_kv, _, d = self.sink_k.shape
        return 2 * h_kv * self.last_read_entries * d * self.sink_k.element_size()

    @torch.no_grad()
    def top_down_single_softmax_attention(self, q: torch.Tensor, scaling: Optional[float] = None) -> torch.Tensor:
        self._sync()
        h_q, _, d = q.shape
        h_kv = self.sink_k.shape[0]
        kv_groups = h_q // h_kv
        scale = scaling if scaling is not None else (1.0 / math.sqrt(d))
        cfg = self.cfg

        exact_k_parts = [self.sink_k]
        exact_v_parts = [self.sink_v]
        if self.recent_k is not None and self.recent_k.shape[1] > 0:
            exact_k_parts.append(self.recent_k)
            exact_v_parts.append(self.recent_v)
        exact_k = torch.cat(exact_k_parts, dim=1)
        exact_v = torch.cat(exact_v_parts, dim=1)
        exact_logw = torch.zeros((h_kv, exact_k.shape[1]), dtype=torch.float32, device=q.device)

        if not self.l1_blocks_k:
            self.last_read_entries = exact_k.shape[1]
            k_rep = exact_k.repeat_interleave(kv_groups, dim=0)
            v_rep = exact_v.repeat_interleave(kv_groups, dim=0)
            scores = torch.bmm(q.float(), k_rep.float().transpose(1, 2)) * scale
            return torch.bmm(F.softmax(scores, dim=-1), v_rep.float()).to(q.dtype)

        tail_l1_start = self._l2_built_up_to_l1
        out_heads = torch.empty_like(q)
        qf = q.float()
        read_counts = []

        for h in range(h_kv):
            qh = qf[h * kv_groups : (h + 1) * kv_groups, 0, :]
            q_norms = qh.norm(p=2, dim=-1)

            k_list = [exact_k[h]]
            v_list = [exact_v[h]]
            lw_list = [exact_logw[h]]
            cand_l1_indices: List[int] = []

            if self.l2_groups_k:
                num_g2 = len(self.l2_groups_k)
                l2k, l2v, l2lw, l2r = self._l2_k_cat[h], self._l2_v_cat[h], self._l2_logw_cat[h], self._l2_r_cat[h]
                l2_sc = torch.einsum("qd,gad->qga", qh, l2k.float()) * scale + cfg.router_radius_gamma * q_norms[:, None, None] * l2r.unsqueeze(0)
                group_scores = l2_sc.amax(dim=(0, 2))

                k_open_l2 = max(1, min(num_g2, int(math.ceil(num_g2 * cfg.router_open_l2_ratio))))
                open_l2_idx = torch.topk(group_scores, k=k_open_l2, sorted=False).indices
                open_l2_mask = torch.zeros(num_g2, dtype=torch.bool, device=q.device)
                open_l2_mask[open_l2_idx] = True

                for g_id in open_l2_idx.tolist():
                    base = g_id * cfg.l2_group_blocks
                    cand_l1_indices.extend(range(base, base + cfg.l2_group_blocks))

                closed_l2 = torch.nonzero(~open_l2_mask, as_tuple=False).squeeze(-1)
                if closed_l2.numel() > 0:
                    k_list.append(l2k[closed_l2].reshape(-1, d))
                    v_list.append(l2v[closed_l2].reshape(-1, d))
                    lw_list.append(l2lw[closed_l2].reshape(-1))

            if tail_l1_start < len(self.l1_blocks_k):
                cand_l1_indices.extend(range(tail_l1_start, len(self.l1_blocks_k)))

            if cand_l1_indices:
                cand_t = torch.tensor(cand_l1_indices, dtype=torch.long, device=q.device)
                l1k_c, l1v_c, l1lw_c, l1r_c = self._l1_k_cat[h, cand_t], self._l1_v_cat[h, cand_t], self._l1_logw_cat[h, cand_t], self._l1_r_cat[h, cand_t]

                if cfg.open_to_leaf and self.leaf_blocks_k:
                    l1_sc = torch.einsum("qd,cad->qca", qh, l1k_c.float()) * scale + cfg.router_radius_gamma * q_norms[:, None, None] * l1r_c.unsqueeze(0)
                    blk_scores = l1_sc.amax(dim=(0, 2))
                    k_leaf = min(len(cand_l1_indices), cfg.router_open_leaf_blocks)
                    top_local = torch.topk(blk_scores, k=k_leaf, sorted=False).indices
                    leaf_mask = torch.zeros(len(cand_l1_indices), dtype=torch.bool, device=q.device)
                    leaf_mask[top_local] = True

                    opened_leaf_ids = cand_t[top_local]
                    leaf_k = self._leaf_k_cat[h, opened_leaf_ids].reshape(-1, d)
                    leaf_v = self._leaf_v_cat[h, opened_leaf_ids].reshape(-1, d)
                    k_list.append(leaf_k)
                    v_list.append(leaf_v)
                    lw_list.append(torch.zeros((leaf_k.shape[0],), dtype=torch.float32, device=q.device))

                    rem_local = torch.nonzero(~leaf_mask, as_tuple=False).squeeze(-1)
                    if rem_local.numel() > 0:
                        k_list.append(l1k_c[rem_local].reshape(-1, d))
                        v_list.append(l1v_c[rem_local].reshape(-1, d))
                        lw_list.append(l1lw_c[rem_local].reshape(-1))
                else:
                    k_list.append(l1k_c.reshape(-1, d))
                    v_list.append(l1v_c.reshape(-1, d))
                    lw_list.append(l1lw_c.reshape(-1))

            k_all = torch.cat(k_list, dim=0).float()
            v_all = torch.cat(v_list, dim=0).float()
            lw_all = torch.cat(lw_list, dim=0)
            read_counts.append(k_all.shape[0])

            logits = torch.matmul(qh, k_all.t()) * scale + lw_all.unsqueeze(0)
            probs = F.softmax(logits, dim=-1)
            out_heads[h * kv_groups : (h + 1) * kv_groups, 0, :] = torch.matmul(probs, v_all).to(q.dtype)

        self.last_read_entries = int(sum(read_counts) / len(read_counts))
        return out_heads


# ---------------------------------------------------------------------------
# 4. Qwen4MoeTextAttention 専用 PHOTON バックエンド登録＆変換API
# ---------------------------------------------------------------------------

def qwen4_hopfield_photon_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """
    Qwen4MoeTextAttention の `attention_interface(...)` から呼ばれる最新 PHOTON バックエンド。
    Qwen4MoeVisionAttention (cache is None) は通常の SDPA へそのままフォールバックする。
    """
    bsz, h_q, q_len, head_dim = query.shape
    h_kv = key.shape[1]
    kv_groups = h_q // h_kv
    cache: Optional[Qwen4HopfieldLayerCache] = getattr(module, "_qwen4_photon_cache", None)
    calib_state: Optional[dict] = getattr(module, "_qwen4_photon_calib", None)

    # キャリブレーションモード: Full Attention 基準出力とのコサイン誤差最小化で beta_l を自動決定
    if calib_state is not None and cache is not None and bsz == 1 and q_len > cache.cfg.recent_window + cache.cfg.leaf_block_size * 2:
        num_probes = min(calib_state["num_probes"], q_len // 4)
        probe_start = q_len - num_probes
        k_full = key[0, :, :probe_start, :]
        v_full = value[0, :, :probe_start, :]
        q_probes = query[0, :, probe_start:, :]
        scale = scaling if scaling is not None else (1.0 / math.sqrt(head_dim))

        k_rep = k_full.repeat_interleave(kv_groups, dim=0).float()
        v_rep = v_full.repeat_interleave(kv_groups, dim=0).float()
        ref_out = torch.bmm(F.softmax(torch.bmm(q_probes.float(), k_rep.transpose(1, 2)) * scale, dim=-1), v_rep)

        best_b, best_err = cache.cfg.default_beta, 1e9
        for b_cand in calib_state["beta_candidates"]:
            tmp = Qwen4HopfieldLayerCache(cache.cfg, beta=b_cand)
            tmp.append(k_full, v_full)
            approx = torch.cat([tmp.top_down_single_softmax_attention(q_probes[:, p : p + 1, :], scaling=scale) for p in range(num_probes)], dim=1).float()
            err = (1.0 - F.cosine_similarity(ref_out, approx, dim=-1)).mean().item()
            if err < best_err:
                best_err = err
                best_b = b_cand

        cache.beta = best_b
        calib_state["results"][str(getattr(module, "layer_idx", id(module)))] = best_b

    # Decode パス (q_len == 1, B == 1): Modern Hopfield トップダウン展開＋単一 Softmax
    if cache is not None and bsz == 1 and q_len == 1 and cache.total_tokens_seen > 0:
        cache.append(key[0, :, -1:, :], value[0, :, -1:, :])
        out_h = cache.top_down_single_softmax_attention(query[0], scaling=scaling)
        return out_h.unsqueeze(0).transpose(1, 2).contiguous(), None

    # Prefill パス: 階層キャッシュを構築しつつ、Qwen4 元のマスク付き SDPA を実行
    if cache is not None and bsz == 1 and q_len >= 1:
        cache.reset()
        cache.append(key[0], value[0])

    use_causal = (q_len > 1) and (attention_mask is None) and (is_causal if is_causal is not None else True)
    attn_out = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=use_causal,
        enable_gqa=(kv_groups > 1),
    )
    return attn_out.transpose(1, 2).contiguous(), None


def convert_qwen4_to_photon(model: nn.Module, cfg: Qwen4PhotonConfig) -> List[nn.Module]:
    """
    Qwen4MoeForConditionalGeneration / Qwen4MoeForCausalLM のうち、
    10層の `Qwen4MoeTextAttention` だけを最新 PHOTON 化する。
    Gated DeltaNet (30層)・256 Expert MoE・4-stream HyperConnections・PLE・Vision Tower は一切変更しない。
    """
    ALL_ATTENTION_FUNCTIONS["qwen4_hopfield_photon"] = qwen4_hopfield_photon_attention
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config._attn_implementation = "qwen4_hopfield_photon"
    else:
        model.config._attn_implementation = "qwen4_hopfield_photon"

    hooked: List[nn.Module] = []
    for _, mod in model.named_modules():
        cls_name = type(mod).__name__
        if cls_name == "Qwen4MoeTextAttention" or (
            hasattr(mod, "q_proj") and hasattr(mod, "k_proj") and hasattr(mod, "v_proj") and hasattr(mod, "indexer") and hasattr(mod, "layer_idx")
        ):
            l_key = str(mod.layer_idx)
            beta = cfg.layer_betas.get(l_key, cfg.default_beta) if cfg.layer_betas else cfg.default_beta
            mod._qwen4_photon_cache = Qwen4HopfieldLayerCache(cfg, beta=beta)
            if hasattr(mod, "config"):
                mod.config._attn_implementation = "qwen4_hopfield_photon"
            hooked.append(mod)
    return hooked


@torch.no_grad()
def calibrate_qwen4_photon(
    model: nn.Module,
    hooked: List[nn.Module],
    calib_ids: torch.Tensor,
    cfg: Qwen4PhotonConfig,
    beta_candidates: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0),
    num_probes: int = 8,
) -> Dict[str, float]:
    results: Dict[str, float] = {}
    state = {"beta_candidates": beta_candidates, "num_probes": num_probes, "results": results}
    for m in hooked:
        m._qwen4_photon_calib = state

    model(input_ids=calib_ids, use_cache=False)

    for m in hooked:
        m._qwen4_photon_calib = None
        m._qwen4_photon_cache.reset()

    cfg.layer_betas = results
    return results


def reset_qwen4_photon_caches(hooked: List[nn.Module]) -> None:
    for m in hooked:
        if hasattr(m, "_qwen4_photon_cache"):
            m._qwen4_photon_cache.reset()


def collect_qwen4_kv_stats(hooked: List[nn.Module]) -> Dict[str, float]:
    full_b = sum(m._qwen4_photon_cache.full_kv_bytes() for m in hooked if hasattr(m, "_qwen4_photon_cache"))
    read_b = sum(m._qwen4_photon_cache.decode_read_bytes() for m in hooked if hasattr(m, "_qwen4_photon_cache"))
    red_pct = (1.0 - read_b / max(1, full_b)) * 100.0 if full_b > 0 else 0.0
    return {
        "hooked_qwen4_text_attn_layers": len(hooked),
        "full_kv_mib": round(full_b / (1024.0 ** 2), 3),
        "photon_decode_read_mib": round(read_b / (1024.0 ** 2), 3),
        "kv_traffic_reduction_pct": round(red_pct, 2),
        "kv_traffic_compression_x": round(full_b / max(1, read_b), 2) if read_b > 0 else 1.0,
    }


# ---------------------------------------------------------------------------
# 5. 実機ロード＆Mini Qwen4Moe 構造検証テスト
# ---------------------------------------------------------------------------

def run_self_test_mini_qwen4() -> None:
    """
    transformers 5.26.0 の実物 `Qwen4MoeForConditionalGeneration` (Gated DeltaNet 3層 +
    Qwen4MoeTextAttention 1層 + 4-stream HyperConnections + MoE + head_dim=256) を
    小型サイズでインスタンス化し、変換・キャリブレーション・model.generate() をエンドツーエンド検証する。
    """
    from transformers.models.qwen4_moe import Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeTextConfig

    text_cfg = Qwen4MoeTextConfig(
        vocab_size=2048,
        hidden_size=256,
        num_hidden_layers=4,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        indexer_n_heads=4,
        indexer_head_dim=256,
        indexer_budget=256,
        indexer_compress_ratio=4,
        hc_count=4,
        hc_lowrank=64,
        ngram_vocab_size=1024,
        heads_per_ngram=4,
        ngram_head_dim=32,
        dtype=torch.bfloat16,
    )
    model = Qwen4MoeForCausalLM(text_cfg).to(torch.bfloat16).eval()
    cfg = Qwen4PhotonConfig(router_open_leaf_blocks=4)
    hooked = convert_qwen4_to_photon(model, cfg)
    print(f"[Mini Qwen4Moe Self-Test] Hooked {len(hooked)} Qwen4MoeTextAttention layer(s) out of {text_cfg.num_hidden_layers} (3 Gated DeltaNet layers preserved).", flush=True)

    inp = torch.randint(10, 1000, (1, 384), dtype=torch.long)
    betas = calibrate_qwen4_photon(model, hooked, inp, cfg)
    print(f"[Mini Qwen4Moe Self-Test] Calibrated betas={betas}", flush=True)

    reset_qwen4_photon_caches(hooked)
    with torch.no_grad():
        out = model.generate(inp, max_new_tokens=16, do_sample=False)
    stats = collect_qwen4_kv_stats(hooked)
    stats["input_tokens"] = int(inp.shape[1])
    stats["output_tokens"] = int(out.shape[1] - inp.shape[1])
    print("[Mini Qwen4Moe Self-Test] generate() PASSED!", flush=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B 専用 最新 PHOTON 変換・キャリブレーション・推論")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B", help="Qwen/Qwen4-35B-A3B または Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--load_in_4bit", action="store_true", help="bitsandbytes NF4 4-bit 量子化を有効化")
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--calibrate", action="store_true", help="10層の Qwen4MoeTextAttention の Hopfield 温度 beta を自動最適化")
    parser.add_argument("--save_calib", type=str, default="")
    parser.add_argument("--load_calib", type=str, default="")
    parser.add_argument("--prompt", type=str, default="富士通のPHOTONアーキテクチャとQwen4-35B-A3Bのハイブリッド構造の共通点と違いを解説してください。")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--open_leaf_blocks", type=int, default=8)
    parser.add_argument("--self_test_mini_qwen4", action="store_true", help="小型 Qwen4Moe で構造＆変換テストを実行")
    args = parser.parse_args()

    if args.self_test_mini_qwen4:
        run_self_test_mini_qwen4()
        return

    from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration

    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    load_kwargs: Dict[str, object] = {"dtype": torch_dtype}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "auto"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        load_kwargs["device_map"] = "mps"

    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )

    print(f"Loading {args.model} via Qwen4MoeForConditionalGeneration (4bit={args.load_in_4bit})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(args.model, trust_remote_code=True, **load_kwargs).eval()

    cfg = Qwen4PhotonConfig(router_open_leaf_blocks=args.open_leaf_blocks)
    if args.load_calib and os.path.exists(args.load_calib):
        with open(args.load_calib, "r", encoding="utf-8") as f:
            cfg.layer_betas = json.load(f).get("layer_betas")

    hooked = convert_qwen4_to_photon(model, cfg)
    print(f"[Qwen4-PHOTON Ready] Hooked {len(hooked)} Qwen4MoeTextAttention layers (30 Gated DeltaNet + 256-Expert MoE + PLE preserved).", flush=True)

    dev = next(model.parameters()).device
    messages = [{"role": "user", "content": args.prompt}]
    text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_in, return_tensors="pt").to(dev)

    if args.calibrate and inputs["input_ids"].shape[1] > cfg.recent_window + cfg.leaf_block_size * 2:
        t0 = time.perf_counter()
        betas = calibrate_qwen4_photon(model, hooked, inputs["input_ids"][:, : min(512, inputs["input_ids"].shape[1])], cfg)
        print(f"[Calibrated in {time.perf_counter()-t0:.2f}s] {len(betas)} layers tuned.", flush=True)
        if args.save_calib:
            with open(args.save_calib, "w", encoding="utf-8") as f:
                json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    reset_qwen4_photon_caches(hooked)
    t_gen0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    t_gen = time.perf_counter() - t_gen0

    gen_text = tokenizer.decode(out_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
    stats = collect_qwen4_kv_stats(hooked)
    stats["prompt_tokens"] = int(inputs["input_ids"].shape[1])
    stats["generated_tokens"] = int(out_ids.shape[1] - inputs["input_ids"].shape[1])
    stats["total_sec"] = round(t_gen, 3)

    print("\n=== Qwen4-35B-A3B PHOTON 生成出力 ===")
    print(gen_text)
    print("\n=== 実測統計 ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()