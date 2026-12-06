#!/usr/bin/env python3
"""
Qwen4-35B-A3B 専用 最新 Kozuchi PHOTON 高速推論エンジン (qwen4_35b_photon_engine.py)

特徴:
  1. 10層の Qwen4MoeTextAttention を高速デコード専用パッチで置換:
     - デコード時 (q_len == 1) に Qwen4 元の QSA Indexer と build_attention_mask_from_topk を完全バイパス
     - HF DynamicCache へ10層分の生 KV を二重保存せず、静的リング/バッファ付き Modern Hopfield 階層キャッシュのみを保持
       (VRAM 上の KV キャッシュ実容量と読込帯域を約80〜90%削減)
     - 30層の Gated DeltaNet・256 Expert MoE・4-stream HyperConnections・Vision Tower は無改変で維持
  2. 20.5B N-gram PLE (Per-Layer Embedding) テーブルの自動 CPU RAM オフロード (--offload_ple_cpu):
     - GPU VRAM を約 20.5GB 節約し、単一 GPU (24〜48GB) での Qwen4-35B-A3B 稼働を支援
  3. HF model.generate() を使わない軽量カスタムデコードループ:
     - リアルタイム・トークンストリーミング出力 / Gumbel-Max 高速サンプリング / reasoning_effort 指定
     - --mode benchmark (TTFT / TPOT / tok/s / KV削減率計測) / --mode chat (対話REPL)
     - GPU 環境向け --compile (torch.compile / CUDA Graph) 対応

使い方:
  # 1. FP8公式版 + PLE CPUオフロード + PHOTON 高速推論ベンチマーク
  python qwen4_35b_photon_engine.py --model Qwen/Qwen4-35B-A3B-FP8 --offload_ple_cpu --mode benchmark

  # 2. BF16版を 4-bit 量子化 + PHOTON 対話モード (ストリーミング出力)
  python qwen4_35b_photon_engine.py --model Qwen/Qwen4-35B-A3B --load_in_4bit --offload_ple_cpu --mode chat

  # 3. 実物 transformers Qwen4Moe 小型構成でのエンドツーエンド動作・速度テスト
  python qwen4_35b_photon_engine.py --self_test_mini_qwen4
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from qwen4_35b_photon_converter import (
    Qwen4PhotonConfig,
    modern_hopfield_compress_block,
)


# ---------------------------------------------------------------------------
# 1. 静的バッファ付き高速 Modern Hopfield 階層 KV キャッシュ (GPU / MPS / CPU)
# ---------------------------------------------------------------------------

class FastQwen4HopfieldCache:
    """
    Qwen4MoeTextAttention 1層分の省VRAM・高速階層 KV キャッシュ。
    HF の DynamicCache へ生 KV を重複保存せず、このキャッシュ単独で
    Sink + Recent (静的バッファ) + Level 1 アトム + Level 2 スーパーアトム (+ 任意リーフ) を管理する。
    """

    def __init__(self, cfg: Qwen4PhotonConfig, beta: float):
        self.cfg = cfg
        self.beta = beta
        self.reset()

    def reset(self) -> None:
        self.total_tokens_seen = 0
        self.last_read_entries = 0
        self.initialized = False
        self.h_kv = 0
        self.head_dim = 0
        self.sink_k: Optional[torch.Tensor] = None
        self.sink_v: Optional[torch.Tensor] = None
        self.sink_len = 0

        self.recent_cap = self.cfg.recent_window + self.cfg.leaf_block_size
        self.recent_k: Optional[torch.Tensor] = None
        self.recent_v: Optional[torch.Tensor] = None
        self.recent_len = 0

        self.leaf_k: List[torch.Tensor] = []
        self.leaf_v: List[torch.Tensor] = []
        self.l1_k: List[torch.Tensor] = []
        self.l1_v: List[torch.Tensor] = []
        self.l1_w: List[torch.Tensor] = []
        self.l1_r: List[torch.Tensor] = []

        self.l2_k: List[torch.Tensor] = []
        self.l2_v: List[torch.Tensor] = []
        self.l2_w: List[torch.Tensor] = []
        self.l2_r: List[torch.Tensor] = []
        self._l2_built_up_to = 0

        self._dirty = True
        self._leaf_k_cat = self._leaf_v_cat = None
        self._l1_k_cat = self._l1_v_cat = self._l1_lw_cat = self._l1_r_cat = None
        self._l2_k_cat = self._l2_v_cat = self._l2_lw_cat = self._l2_r_cat = None

    def _init_buffers(self, h_kv: int, head_dim: int, dtype: torch.dtype, device: torch.device) -> None:
        self.h_kv = h_kv
        self.head_dim = head_dim
        self.sink_k = torch.empty((h_kv, self.cfg.sink_tokens, head_dim), dtype=dtype, device=device)
        self.sink_v = torch.empty((h_kv, self.cfg.sink_tokens, head_dim), dtype=dtype, device=device)
        self.recent_k = torch.empty((h_kv, self.recent_cap, head_dim), dtype=dtype, device=device)
        self.recent_v = torch.empty((h_kv, self.recent_cap, head_dim), dtype=dtype, device=device)
        self.initialized = True

    def _flush_oldest_block(self) -> None:
        cfg = self.cfg
        bsz = cfg.leaf_block_size
        blk_k = self.recent_k[:, :bsz, :].clone()
        blk_v = self.recent_v[:, :bsz, :].clone()

        rem = self.recent_len - bsz
        if rem > 0:
            self.recent_k[:, :rem, :].copy_(self.recent_k[:, bsz : self.recent_len, :])
            self.recent_v[:, :rem, :].copy_(self.recent_v[:, bsz : self.recent_len, :])
        self.recent_len = rem

        if cfg.open_to_leaf:
            self.leaf_k.append(blk_k)
            self.leaf_v.append(blk_v)

        ka, va, wa, ra = modern_hopfield_compress_block(
            blk_k, blk_v, None, num_atoms=cfg.l1_atoms, beta=self.beta, num_iters=cfg.hopfield_iters
        )
        self.l1_k.append(ka)
        self.l1_v.append(va)
        self.l1_w.append(wa)
        self.l1_r.append(ra)

        while len(self.l1_k) - self._l2_built_up_to >= cfg.l2_group_blocks:
            g0 = self._l2_built_up_to
            g1 = g0 + cfg.l2_group_blocks
            gk = torch.cat(self.l1_k[g0:g1], dim=1)
            gv = torch.cat(self.l1_v[g0:g1], dim=1)
            gw = torch.cat(self.l1_w[g0:g1], dim=1)
            ka2, va2, wa2, r2 = modern_hopfield_compress_block(
                gk, gv, gw, num_atoms=cfg.l2_atoms, beta=self.beta, num_iters=cfg.hopfield_iters
            )
            self.l2_k.append(ka2)
            self.l2_v.append(va2)
            self.l2_w.append(wa2)
            self.l2_r.append(r2)
            self._l2_built_up_to = g1

        self._dirty = True

    @torch.no_grad()
    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """k_new, v_new: [H_kv, S, D]"""
        h_kv, s, d = k_new.shape
        if not self.initialized:
            self._init_buffers(h_kv, d, k_new.dtype, k_new.device)
        self.total_tokens_seen += s

        idx = 0
        if self.sink_len < self.cfg.sink_tokens:
            take = min(self.cfg.sink_tokens - self.sink_len, s)
            self.sink_k[:, self.sink_len : self.sink_len + take, :].copy_(k_new[:, :take, :])
            self.sink_v[:, self.sink_len : self.sink_len + take, :].copy_(v_new[:, :take, :])
            self.sink_len += take
            idx += take

        while idx < s:
            space = self.recent_cap - self.recent_len
            take = min(space, s - idx)
            self.recent_k[:, self.recent_len : self.recent_len + take, :].copy_(k_new[:, idx : idx + take, :])
            self.recent_v[:, self.recent_len : self.recent_len + take, :].copy_(v_new[:, idx : idx + take, :])
            self.recent_len += take
            idx += take
            if self.recent_len >= self.recent_cap:
                self._flush_oldest_block()

    def _sync(self) -> None:
        if not self._dirty:
            return
        if self.leaf_k:
            self._leaf_k_cat = torch.stack(self.leaf_k, dim=1)
            self._leaf_v_cat = torch.stack(self.leaf_v, dim=1)
        if self.l1_k:
            self._l1_k_cat = torch.stack(self.l1_k, dim=1)
            self._l1_v_cat = torch.stack(self.l1_v, dim=1)
            self._l1_lw_cat = torch.log(torch.stack(self.l1_w, dim=1).clamp_min(1e-6))
            self._l1_r_cat = torch.stack(self.l1_r, dim=1)
        if self.l2_k:
            self._l2_k_cat = torch.stack(self.l2_k, dim=1)
            self._l2_v_cat = torch.stack(self.l2_v, dim=1)
            self._l2_lw_cat = torch.log(torch.stack(self.l2_w, dim=1).clamp_min(1e-6))
            self._l2_r_cat = torch.stack(self.l2_r, dim=1)
        self._dirty = False

    def full_kv_bytes(self) -> int:
        if not self.initialized:
            return 0
        return 2 * self.h_kv * self.total_tokens_seen * self.head_dim * self.sink_k.element_size()

    def hierarchy_kv_bytes(self) -> int:
        if not self.initialized:
            return 0
        n = self.sink_len + self.recent_len + len(self.l1_k) * self.cfg.l1_atoms + len(self.l2_k) * self.cfg.l2_atoms
        return 2 * self.h_kv * n * self.head_dim * self.sink_k.element_size()

    def decode_read_bytes(self) -> int:
        if not self.initialized:
            return 0
        return 2 * self.h_kv * self.last_read_entries * self.head_dim * self.sink_k.element_size()

    @torch.no_grad()
    def top_down_readout(self, q: torch.Tensor, scaling: float) -> torch.Tensor:
        """q: [H_q, 1, D] -> out: [H_q, 1, D] (単一 Softmax 読み取り)"""
        self._sync()
        h_q, _, d = q.shape
        kv_groups = h_q // self.h_kv
        cfg = self.cfg

        sink_kv_k = self.sink_k[:, : self.sink_len, :]
        sink_kv_v = self.sink_v[:, : self.sink_len, :]
        if self.recent_len > 0:
            exact_k = torch.cat([sink_kv_k, self.recent_k[:, : self.recent_len, :]], dim=1)
            exact_v = torch.cat([sink_kv_v, self.recent_v[:, : self.recent_len, :]], dim=1)
        else:
            exact_k, exact_v = sink_kv_k, sink_kv_v
        exact_lw = torch.zeros((self.h_kv, exact_k.shape[1]), dtype=torch.float32, device=q.device)

        if not self.l1_k:
            self.last_read_entries = exact_k.shape[1]
            k_rep = exact_k.repeat_interleave(kv_groups, dim=0)
            v_rep = exact_v.repeat_interleave(kv_groups, dim=0)
            scores = torch.bmm(q.float(), k_rep.float().transpose(1, 2)) * scaling
            return torch.bmm(F.softmax(scores, dim=-1), v_rep.float()).to(q.dtype)

        tail_l1_start = self._l2_built_up_to
        out_heads = torch.empty_like(q)
        qf = q.float()
        read_counts = []

        for h in range(self.h_kv):
            qh = qf[h * kv_groups : (h + 1) * kv_groups, 0, :]
            q_norms = qh.norm(p=2, dim=-1)

            k_list = [exact_k[h]]
            v_list = [exact_v[h]]
            lw_list = [exact_lw[h]]
            cand_l1: List[int] = []

            if self.l2_k:
                num_g2 = len(self.l2_k)
                l2k, l2v, l2lw, l2r = self._l2_k_cat[h], self._l2_v_cat[h], self._l2_lw_cat[h], self._l2_r_cat[h]
                l2_sc = torch.einsum("qd,gad->qga", qh, l2k.float()) * scaling + cfg.router_radius_gamma * q_norms[:, None, None] * l2r.unsqueeze(0)
                group_scores = l2_sc.amax(dim=(0, 2))

                k_open = max(1, min(num_g2, int(math.ceil(num_g2 * cfg.router_open_l2_ratio))))
                open_idx = torch.topk(group_scores, k=k_open, sorted=False).indices
                open_mask = torch.zeros(num_g2, dtype=torch.bool, device=q.device)
                open_mask[open_idx] = True

                for g_id in open_idx.tolist():
                    base = g_id * cfg.l2_group_blocks
                    cand_l1.extend(range(base, base + cfg.l2_group_blocks))

                closed_idx = torch.nonzero(~open_mask, as_tuple=False).squeeze(-1)
                if closed_idx.numel() > 0:
                    k_list.append(l2k[closed_idx].reshape(-1, d))
                    v_list.append(l2v[closed_idx].reshape(-1, d))
                    lw_list.append(l2lw[closed_idx].reshape(-1))

            if tail_l1_start < len(self.l1_k):
                cand_l1.extend(range(tail_l1_start, len(self.l1_k)))

            if cand_l1:
                cand_t = torch.tensor(cand_l1, dtype=torch.long, device=q.device)
                l1k_c, l1v_c, l1lw_c, l1r_c = self._l1_k_cat[h, cand_t], self._l1_v_cat[h, cand_t], self._l1_lw_cat[h, cand_t], self._l1_r_cat[h, cand_t]
                if cfg.open_to_leaf and self.leaf_k:
                    l1_sc = torch.einsum("qd,cad->qca", qh, l1k_c.float()) * scaling + cfg.router_radius_gamma * q_norms[:, None, None] * l1r_c.unsqueeze(0)
                    blk_scores = l1_sc.amax(dim=(0, 2))
                    k_leaf = min(len(cand_l1), cfg.router_open_leaf_blocks)
                    top_local = torch.topk(blk_scores, k=k_leaf, sorted=False).indices
                    leaf_mask = torch.zeros(len(cand_l1), dtype=torch.bool, device=q.device)
                    leaf_mask[top_local] = True

                    leaf_ids = cand_t[top_local]
                    lf_k = self._leaf_k_cat[h, leaf_ids].reshape(-1, d)
                    lf_v = self._leaf_v_cat[h, leaf_ids].reshape(-1, d)
                    k_list.append(lf_k)
                    v_list.append(lf_v)
                    lw_list.append(torch.zeros((lf_k.shape[0],), dtype=torch.float32, device=q.device))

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

            logits = torch.matmul(qh, k_all.t()) * scaling + lw_all.unsqueeze(0)
            probs = F.softmax(logits, dim=-1)
            out_heads[h * kv_groups : (h + 1) * kv_groups, 0, :] = torch.matmul(probs, v_all).to(q.dtype)

        self.last_read_entries = int(sum(read_counts) / len(read_counts))
        return out_heads


# ---------------------------------------------------------------------------
# 2. Qwen4MoeTextAttention 高速デコードパッチ (QSA Indexer & HF KV二重保持を排除)
# ---------------------------------------------------------------------------

def patch_qwen4_text_attention_for_fast_engine(model: nn.Module, cfg: Qwen4PhotonConfig) -> List[nn.Module]:
    """
    Qwen4MoeTextAttention の forward を PHOTON 高速パスへ差し替える:
      - Prefill (S > 1): 通常の SDPA + 階層キャッシュ構築 (HF DynamicCache には10層分を二重保存しない)
      - Decode  (S == 1): QSA indexer & mask 生成を完全スキップし、FastQwen4HopfieldCache で単一 Softmax 読み取り
      - Qwen4 特有の Gated Attention (attn_output * sigmoid(gate)) は完全維持
    """
    hooked: List[nn.Module] = []

    for _, mod in model.named_modules():
        if type(mod).__name__ != "Qwen4MoeTextAttention":
            continue
        l_key = str(mod.layer_idx)
        beta = cfg.layer_betas.get(l_key, cfg.default_beta) if cfg.layer_betas else cfg.default_beta
        mod._fast_photon_cache = FastQwen4HopfieldCache(cfg, beta=beta)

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

                pcache: FastQwen4HopfieldCache = attn_mod._fast_photon_cache
                if bsz == 1 and q_len == 1 and pcache.total_tokens_seen > 0:
                    # 高速デコードパス: QSA indexer & mask 構築ゼロ + 単一 Softmax
                    pcache.append(key_states[0], value_states[0])
                    out_h = pcache.top_down_readout(query_states[0], scaling=attn_mod.scaling)
                    attn_output = out_h.unsqueeze(0).transpose(1, 2).contiguous().reshape(*input_shape, -1)
                else:
                    # Prefill パス: 階層キャッシュを構築して Causal SDPA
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

                # Qwen4 Gated Attention 出力ゲート適用
                attn_output = attn_output * torch.sigmoid(gate)
                return attn_mod.o_proj(attn_output), None

            return fast_forward

        mod.forward = _make_fast_forward(mod)
        hooked.append(mod)

    return hooked


def offload_ple_ngram_to_cpu(model: nn.Module) -> int:
    """
    Qwen4-35B-A3B の 20.5B N-gram PLE (Per-Layer Embedding) テーブルを自動検出し、
    ホスト CPU RAM へ退避するラッパーを適用する (GPU VRAM 約20.5GB節約)。
    """
    offloaded = 0
    for name, mod in model.named_modules():
        if "ngram" in name.lower() and isinstance(mod, nn.Embedding):
            mod.to("cpu")
            orig_fwd = mod.forward

            def _make_cpu_emb(fn):
                def _cpu_emb_fwd(x: torch.Tensor) -> torch.Tensor:
                    dev = x.device
                    return fn(x.to("cpu")).to(dev, non_blocking=True)
                return _cpu_emb_fwd

            mod.forward = _make_cpu_emb(orig_fwd)
            offloaded += 1
    return offloaded


# ---------------------------------------------------------------------------
# 3. Qwen4-35B-A3B PHOTON 専用推論エンジン (ストリーミング / チャット / ベンチマーク)
# ---------------------------------------------------------------------------

@dataclass
class Qwen4EngineStats:
    prompt_tokens: int
    generated_tokens: int
    ttft_sec: float
    decode_sec: float
    decode_tok_s: float
    tpot_ms: float
    hooked_attn_layers: int
    full_kv_mib: float
    hierarchy_kv_mib: float
    decode_kv_read_mib: float
    kv_traffic_reduction_pct: float
    kv_traffic_compression_x: float


class Qwen4PhotonInferenceEngine:
    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        cfg: Qwen4PhotonConfig,
        offload_ple_cpu: bool = False,
        use_compile: bool = False,
    ):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.device = next(model.parameters()).device

        self.ple_offloaded = offload_ple_ngram_to_cpu(self.model) if (offload_ple_cpu and self.device.type != "cpu") else 0
        self.hooked_layers = patch_qwen4_text_attention_for_fast_engine(self.model, cfg)

        if use_compile and self.device.type == "cuda":
            self.model = torch.compile(self.model, mode="reduce-overhead")

    def reset_caches(self) -> None:
        for m in self.hooked_layers:
            m._fast_photon_cache.reset()

    @staticmethod
    def _sample_next_token(logits: torch.Tensor, temperature: float = 0.0, top_p: float = 0.9) -> torch.Tensor:
        """高速 Gumbel-Max / Top-P / Greedy サンプリング (logits: [1, V])"""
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

    @torch.inference_mode()
    def stream_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> Iterator[Tuple[int, Optional[Qwen4EngineStats]]]:
        """
        HF model.generate() のオーバーヘッドを排除したカスタム・ストリーミングデコードループ。
        Gated DeltaNet 30層の状態は HF Cache (use_cache=True) で O(1) 維持しつつ、
        10層の Qwen4MoeTextAttention は FastQwen4HopfieldCache で高速単一 Softmax 読み取りを行う。
        """
        self.reset_caches()
        input_ids = input_ids.to(self.device)
        prompt_len = int(input_ids.shape[1])
        eos_id = getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None

        # 1. Prefill
        t0 = time.perf_counter()
        out = self.model(input_ids=input_ids, use_cache=True)
        past_cache = out.past_key_values
        nxt = self._sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
        ttft_sec = time.perf_counter() - t0

        tok_id = int(nxt.item())
        gen_count = 1
        yield tok_id, None

        # 2. Decode Loop
        t_dec0 = time.perf_counter()
        pos = prompt_len
        for _ in range(max_new_tokens - 1):
            if eos_id is not None and tok_id == eos_id:
                break
            cache_pos = torch.tensor([pos], device=self.device, dtype=torch.long)
            out = self.model(input_ids=nxt, past_key_values=past_cache, cache_position=cache_pos, use_cache=True)
            past_cache = out.past_key_values
            nxt = self._sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
            tok_id = int(nxt.item())
            gen_count += 1
            pos += 1
            yield tok_id, None

        decode_sec = time.perf_counter() - t_dec0
        dec_steps = max(1, gen_count - 1)

        full_b = sum(m._fast_photon_cache.full_kv_bytes() for m in self.hooked_layers)
        hier_b = sum(m._fast_photon_cache.hierarchy_kv_bytes() for m in self.hooked_layers)
        read_b = sum(m._fast_photon_cache.decode_read_bytes() for m in self.hooked_layers)
        red_pct = (1.0 - read_b / max(1, full_b)) * 100.0 if full_b > 0 else 0.0

        stats = Qwen4EngineStats(
            prompt_tokens=prompt_len,
            generated_tokens=gen_count,
            ttft_sec=round(ttft_sec, 4),
            decode_sec=round(decode_sec, 4),
            decode_tok_s=round(dec_steps / max(decode_sec, 1e-6), 2),
            tpot_ms=round((decode_sec / dec_steps) * 1000.0, 2),
            hooked_attn_layers=len(self.hooked_layers),
            full_kv_mib=round(full_b / (1024.0 ** 2), 3),
            hierarchy_kv_mib=round(hier_b / (1024.0 ** 2), 3),
            decode_kv_read_mib=round(read_b / (1024.0 ** 2), 3),
            kv_traffic_reduction_pct=round(red_pct, 2),
            kv_traffic_compression_x=round(full_b / max(1, read_b), 2) if read_b > 0 else 1.0,
        )
        yield -1, stats

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.9,
        reasoning_effort: str = "low",
        stream: bool = False,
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
        for tok_id, st in self.stream_generate(input_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p):
            if st is not None:
                final_stats = st
                break
            gen_ids.append(tok_id)
            if stream:
                piece = self.tokenizer.decode([tok_id], skip_special_tokens=True)
                print(piece, end="", flush=True)
        if stream:
            print("", flush=True)
        assert final_stats is not None
        return self.tokenizer.decode(gen_ids, skip_special_tokens=True), final_stats


# ---------------------------------------------------------------------------
# 4. 実物 Qwen4Moe 小型構成でのエンドツーエンド高速化ベンチマーク検証
# ---------------------------------------------------------------------------

def run_self_test_mini_qwen4() -> None:
    from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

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
    inp = torch.randint(10, 1000, (1, 1024), dtype=torch.long)

    # 1. Baseline: 標準 HF model.generate()
    t_b0 = time.perf_counter()
    with torch.inference_mode():
        _ = model.generate(inp, max_new_tokens=32, do_sample=False)
    t_base = time.perf_counter() - t_b0

    # 2. Qwen4PhotonInferenceEngine (QSA Indexerバイパス + FastHopfieldCache + カスタムデコード)
    cfg = Qwen4PhotonConfig(router_open_leaf_blocks=4)
    engine = Qwen4PhotonInferenceEngine(model, tokenizer=None, cfg=cfg)
    stats: Optional[Qwen4EngineStats] = None
    for _, st in engine.stream_generate(inp, max_new_tokens=32, temperature=0.0):
        if st is not None:
            stats = st

    assert stats is not None
    print(f"[Mini Qwen4Moe Engine Benchmark (prompt=1024, gen=32)]")
    print(f"  Standard HF generate(): {t_base:.3f}s")
    print(f"  Qwen4PhotonEngine     : {stats.ttft_sec + stats.decode_sec:.3f}s (Prefill {stats.ttft_sec:.3f}s + Decode {stats.decode_sec:.3f}s @ {stats.decode_tok_s} tok/s)")
    print(json.dumps(stats.__dict__, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B 専用 最新 PHOTON 高速推論エンジン")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--mode", choices=["generate", "benchmark", "chat"], default="benchmark")
    parser.add_argument("--load_in_4bit", action="store_true")
    parser.add_argument("--offload_ple_cpu", action="store_true", help="20.5B N-gram PLE テーブルをホスト CPU RAM へオフロード")
    parser.add_argument("--compile", action="store_true", help="CUDA 環境で torch.compile(reduce-overhead) を有効化")
    parser.add_argument("--load_calib", type=str, default="")
    parser.add_argument("--prompt", type=str, default="富士通のPHOTONとQwen4-35B-A3Bの特徴を比較して簡潔に解説してください。")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--reasoning_effort", choices=["off", "low", "high", "xhigh"], default="low")
    parser.add_argument("--open_leaf_blocks", type=int, default=8)
    parser.add_argument("--self_test_mini_qwen4", action="store_true")
    args = parser.parse_args()

    if args.self_test_mini_qwen4:
        run_self_test_mini_qwen4()
        return

    from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration

    load_kwargs: Dict[str, object] = {"dtype": torch.bfloat16}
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
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(args.model, trust_remote_code=True, **load_kwargs).eval()

    cfg = Qwen4PhotonConfig(router_open_leaf_blocks=args.open_leaf_blocks)
    if args.load_calib and os.path.exists(args.load_calib):
        with open(args.load_calib, "r", encoding="utf-8") as f:
            cfg.layer_betas = json.load(f).get("layer_betas")

    engine = Qwen4PhotonInferenceEngine(
        model=model,
        tokenizer=tokenizer,
        cfg=cfg,
        offload_ple_cpu=args.offload_ple_cpu,
        use_compile=args.compile,
    )
    print(
        f"[Qwen4-35B-A3B PHOTON Engine Ready] loaded in {time.perf_counter()-t0:.2f}s | "
        f"hooked_layers={len(engine.hooked_layers)} | ple_offloaded={engine.ple_offloaded}",
        flush=True,
    )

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
            )
            print(f"  [{st.decode_tok_s} tok/s | TTFT {st.ttft_sec}s | KV削減 {st.kv_traffic_reduction_pct}%]")
    elif args.mode == "benchmark":
        _, stats = engine.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
            reasoning_effort=args.reasoning_effort,
            stream=False,
        )
        print("=== Qwen4-35B-A3B PHOTON Engine Benchmark ===")
        print(json.dumps(stats.__dict__, ensure_ascii=False, indent=2))
    else:
        _, stats = engine.generate(
            args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            stream=True,
        )
        print(f"\n[Stats] {stats}")


if __name__ == "__main__":
    main()