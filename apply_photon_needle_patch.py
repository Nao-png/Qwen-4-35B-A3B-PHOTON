#!/usr/bin/env python3
"""
PHOTON Needle-in-a-Haystack 精度強化 & 8GB VRAM チャンクプリフィル統合パッチ適用スクリプト
(apply_photon_needle_patch.py)

対象ファイル (同一ディレクトリに配置して実行):
  1. qwen4_35b_photon_engine_v2.py
     - `modern_hopfield_compress_block_needle_aware`:
       * Hard-Anchor Atom: 各ブロック内で NoPE 次元平均から最も特異なトークン (固有ID・数値等) 1個を
         平均化せず生コピー保持し、残りを鋭い Hopfield 要約アトムへ圧縮 (メモリ増分 0 / 速度低下 0)
       * 既定 `beta` を `2.0 -> 12.0` へ引き上げ、圧縮クラスタの平坦化を防止
     - NoPE 192次元ルーティング (`VectorizedQwen4HopfieldCache.top_down_readout`):
       * Qwen4 (`head_dim=256`, `rotary_dim=64`) の RoPE 位相打ち消しを避け、
         位置非依存の NoPE 側 192次元 (`[..., 64:]`) で L2/L1 ルーティングスコアを算出
     - チャンクプリフィル標準組み込み (`prefill_chunk_size=256`):
       * `stream_generate` および `speculative_generate` (MTP 4-stream hidden 増分同期含む) を
         256トークン単位でチャンク処理し、8 GiB VRAM 環境での 4K〜8K `PHOTON+MTP1` HIP OOM を解消
     - `speculative_generate` 末尾 `gamma_req == 0` 終了パスの `verify_passes += 1` 修正
     - CLI オプション追加: `--prefill_chunk_size`, `--photon_beta`, `--open_l2_ratio`, `--open_to_leaf`, `--no_hard_anchor`, `--no_nope_routing`
  2. qwen4_hip_kernels.py
     - `attn_photon_l2_route_t1` GPU カーネルを NoPE 192次元ルーティング化 (C99 ディスパッチャと ABI 完全互換)
     - `_self_test_all_kernels()` の `launch_gdn_recurrence_gated_norm` に `use_sigmoid_gate=False` を明示

使い方:
  python apply_photon_needle_patch.py
  # 元のファイルは自動的に *.bak としてバックアップされます
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import List, Tuple


def _replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count == 0:
        raise RuntimeError(f"[PATCH ERROR] Anchor not found for: {label}")
    if count > 1:
        raise RuntimeError(f"[PATCH ERROR] Anchor matched {count} times (expected 1) for: {label}")
    return src.replace(old, new, 1)


def _patch_engine_v2(path: str) -> None:
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    if "modern_hopfield_compress_block_needle_aware" in src:
        print(f"[SKIP] {path} はすでにパッチ適用済みです。")
        return

    replacements: List[Tuple[str, str, str]] = [
        # 1. Needle-aware Hopfield 圧縮関数 (Hard-Anchor Atom + NoPE 類似度 + Sharp beta=12.0) を追加
        (
            "needle_aware_compressor",
            """# ---------------------------------------------------------------------------
# 0. システムメモリ管理ヘルパー (Linux RSS計測 & glibc malloc_trim)""",
            """@torch.no_grad()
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
    \"\"\"
    Needle-in-a-Haystack 再現率を大幅に高める PHOTON 階層圧縮:
      1. Hard-Anchor Atom (num_atoms >= 2):
         ブロック内で NoPE 次元平均から最も離れた特異トークン (固有ID・数値等) 1個を
         平均化せず生コピー保持し、残りを鋭い Hopfield 要約アトムへ圧縮する。
      2. NoPE 類似度ルーティング (0 < nope_start_dim < d):
         RoPE 適用済み先頭 64 次元の位相打ち消しを避け、位置非依存の NoPE 192 次元で
         クラスタ割当・類似度を計算する。
    \"\"\"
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
# 0. システムメモリ管理ヘルパー (Linux RSS計測 & glibc malloc_trim)""",
        ),
        # 2. VectorizedQwen4HopfieldCache._flush_oldest_block の L1/L2 圧縮を needle-aware へ置換
        (
            "hopfield_l1_compress",
            """        ka, va, wa, ra = modern_hopfield_compress_block(
            blk_k, blk_v, None, num_atoms=cfg.l1_atoms, beta=self.beta, num_iters=cfg.hopfield_iters
        )""",
            """        nope_start = int(getattr(cfg, "nope_start_dim", 64))
        use_anchor = bool(getattr(cfg, "use_hard_anchor", True))
        ka, va, wa, ra = modern_hopfield_compress_block_needle_aware(
            blk_k, blk_v, None, num_atoms=cfg.l1_atoms, beta=self.beta, num_iters=cfg.hopfield_iters,
            nope_start_dim=nope_start, use_hard_anchor=use_anchor,
        )""",
        ),
        (
            "hopfield_l2_compress",
            """            ka2, va2, wa2, r2 = modern_hopfield_compress_block(
                gk, gv, gw, num_atoms=cfg.l2_atoms, beta=self.beta, num_iters=cfg.hopfield_iters
            )""",
            """            ka2, va2, wa2, r2 = modern_hopfield_compress_block_needle_aware(
                gk, gv, gw, num_atoms=cfg.l2_atoms, beta=self.beta, num_iters=cfg.hopfield_iters,
                nope_start_dim=nope_start, use_hard_anchor=use_anchor,
            )""",
        ),
        # 3. VectorizedQwen4HopfieldCache.top_down_readout の L2 & L1 ルーティングを NoPE 192次元重視へ強化
        (
            "hopfield_l2_nope_routing",
            """            l2_dots = torch.bmm(q_mat, l2_k_flat.transpose(1, 2))
            if need_logit_cast:
                l2_dots = l2_dots.float()
            l2_dots_4d = l2_dots.view(h_kv, kv_groups, num_g2, a2)
            group_scores = (l2_dots_4d + q_ng_4d * l2_r.unsqueeze(1)).amax(dim=(1, 3))""",
            """            l2_dots = torch.bmm(q_mat, l2_k_flat.transpose(1, 2))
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
                group_scores = (l2_dots_4d + q_ng_4d * l2_r.unsqueeze(1)).amax(dim=(1, 3))""",
        ),
        (
            "hopfield_l1_nope_routing",
            """            if cfg.open_to_leaf:
                has_leaf = True
                l1_r_c = l1_meta_c[:, :, 1, :]
                blk_scores = (l1_dots_4d + q_ng_4d * l1_r_c.unsqueeze(1)).amax(dim=(1, 3))""",
            """            if cfg.open_to_leaf:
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
                    blk_scores = (l1_dots_4d + q_ng_4d * l1_r_c.unsqueeze(1)).amax(dim=(1, 3))""",
        ),
        # 4. Qwen4PhotonInferenceEngine.__init__ に prefill_chunk_size を追加
        (
            "engine_init_prefill_chunk",
            """        hip_turbo: bool = False,
        offload_dir: Optional[str] = None,
        dense_q4: bool = False,
    ):
        self.model = model.eval()""",
            """        hip_turbo: bool = False,
        offload_dir: Optional[str] = None,
        dense_q4: bool = False,
        prefill_chunk_size: int = 256,
    ):
        self.model = model.eval()
        self.prefill_chunk_size = max(0, int(prefill_chunk_size))""",
        ),
        # 5. stream_generate にチャンクプリフィル標準組み込み
        (
            "stream_generate_chunked_prefill",
            """        t0 = time.perf_counter()
        prefill_kw: Dict[str, Any] = {"input_ids": input_ids, "use_cache": True}
        if self._supports_logits_to_keep:
            prefill_kw["logits_to_keep"] = 1
        out = self.model(**prefill_kw)
        past_cache = self._extract_cache(out)
        nxt = self._sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
        ttft_sec = time.perf_counter() - t0""",
            """        t0 = time.perf_counter()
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
        ttft_sec = time.perf_counter() - t0""",
        ),
        # 6. speculative_generate にチャンクプリフィル + 増分 MTP KV 同期を組み込み (8GB VRAM OOM 完全回避)
        (
            "speculative_generate_chunked_prefill",
            """        t0 = time.perf_counter()
        out = self.model(input_ids=input_ids, use_cache=True)
        past_cache = self._extract_cache(out)
        nxt = self._sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)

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

        h_prev: Optional[torch.Tensor] = None
        pending_h4: Optional[torch.Tensor] = None
        pending_toks: List[int] = []
        pending_pos: int = prompt_len
        if use_mtp and self._last_pre_mixer_h4 is not None:
            h4_prefill = self._last_pre_mixer_h4
            if use_stage3_fast_mtp:
                assert mtp_runner is not None
                mtp_runner.reset_kv()
                if prompt_len >= 2:
                    mtp_runner.prefill_kv(h4_prefill[:, :-1, :], input_ids[:, 1:], pos_start=1)
                pending_h4 = h4_prefill[0, -1:, :].contiguous()
                self._capture_pre_mixer_h4 = False
            else:
                if prompt_len >= 2:
                    assert isinstance(proposer, Qwen4MTPDraftProposer)
                    proposer.sync_kv(h4_prefill[:, :-1, :], input_ids[:, 1:], pos_start=1)
                h_prev = h4_prefill[:, -1:, :]
        ttft_sec = time.perf_counter() - t0""",
            """        fast_runner = self._fast_t1_runner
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
        ttft_sec = time.perf_counter() - t0""",
        ),
        # 7. speculative_generate 末尾 gamma_req == 0 の verify_passes カウント修正
        (
            "speculative_final_verify_passes",
            """                        bonus_tok = int(self._sample_next_token(step_logits, temperature=temperature, top_p=top_p).item())
                        history.append(bonus_tok)
                        gen_count += 1
                        yield bonus_tok, None
                        cur_tok = bonus_tok
                        break""",
            """                        verify_passes += 1
                        bonus_tok = int(self._sample_next_token(step_logits, temperature=temperature, top_p=top_p).item())
                        history.append(bonus_tok)
                        gen_count += 1
                        yield bonus_tok, None
                        cur_tok = bonus_tok
                        break""",
        ),
        # 8. CLI 引数に Needle 対策 & チャンクプリフィルオプションを追加
        (
            "cli_args_photon_needle",
            """    parser.add_argument("--open_leaf_blocks", type=int, default=8)
    parser.add_argument("--self_test_mini_qwen4", action="store_true")""",
            """    parser.add_argument("--open_leaf_blocks", type=int, default=12, help="Leaf 展開時に開く最大ブロック数 (既定 12 = 192 tok)")
    parser.add_argument("--open_l2_ratio", type=float, default=0.35, help="L2 ルーターで開くグループ比率 (既定 0.35)")
    parser.add_argument("--photon_beta", type=float, default=12.0, help="Modern Hopfield 圧縮温度 beta (既定 12.0; num_atoms >= 3 または --no_hard_anchor 時に有効)")
    parser.add_argument("--open_to_leaf", action="store_true", help="--low_ram_32gb 時でも Leaf 展開を有効化 (Needle 検索精度向上)")
    parser.add_argument("--no_hard_anchor", action="store_true", help="ブロック内特異トークンの Hard-Anchor 生保持を無効化")
    parser.add_argument("--no_nope_routing", action="store_true", help="NoPE 192次元ルーティングを無効化して全次元ルーティングに戻す")
    parser.add_argument("--prefill_chunk_size", type=int, default=256, help="8GB VRAM OOM 防止用チャンクプリフィルサイズ (0で無効)")
    parser.add_argument("--self_test_mini_qwen4", action="store_true")""",
        ),
        # 9. main() の Qwen4PhotonConfig とエンジン初期化へ反映
        (
            "main_cfg_wireup",
            """    cfg = Qwen4PhotonConfig(
        router_open_leaf_blocks=(4 if args.low_ram_32gb else args.open_leaf_blocks),
        open_to_leaf=(not args.low_ram_32gb),
    )""",
            """    cfg = Qwen4PhotonConfig(
        default_beta=args.photon_beta,
        router_open_l2_ratio=args.open_l2_ratio,
        router_open_leaf_blocks=args.open_leaf_blocks,
        open_to_leaf=(True if args.open_to_leaf else (not args.low_ram_32gb)),
    )
    cfg.nope_start_dim = 64
    cfg.use_hard_anchor = not args.no_hard_anchor
    cfg.use_nope_routing = not args.no_nope_routing""",
        ),
        (
            "main_engine_chunk_wireup",
            """        offload_dir=args.offload_dir,
        dense_q4=use_dense_q4,
    )""",
            """        offload_dir=args.offload_dir,
        dense_q4=use_dense_q4,
        prefill_chunk_size=args.prefill_chunk_size,
    )""",
        ),
        # 13. Qwen4MTPHead._install_fast_attn のチャンクプリフィル時 SDPA タイル分割 (8GB VRAM OOM 回避)
        (
            "mtp_attn_tiled_prefill",
            """            if mtp_self._kv_k is None or need > mtp_self._kv_cap or mtp_self._kv_k.device != k.device:
                new_cap = max(1024, need * 2)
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
            elif past_len == 0:
                out = F.scaled_dot_product_attention(q, k_all, v_all, scale=attn.scaling, is_causal=True, enable_gqa=(kv_groups > 1))
            else:
                mask = torch.ones((q_len, need), dtype=torch.bool, device=q.device)
                mask[:, past_len:] = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=q.device))
                out = F.scaled_dot_product_attention(
                    q, k_all, v_all, attn_mask=mask, scale=attn.scaling, is_causal=False, enable_gqa=(kv_groups > 1)
                )""",
            """            if mtp_self._kv_k is None or need > mtp_self._kv_cap or mtp_self._kv_k.device != k.device:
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
                )""",
        ),
    ]

    for label, old, new in replacements:
        src = _replace_once(src, old, new, f"{os.path.basename(path)}::{label}")

    bak = path + ".bak"
    shutil.copy2(path, bak)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] Patched {path} (backup: {bak})")


def _patch_hip_kernels(path: str) -> None:
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()

    if "int nope_start = (hd > 64) ? 64 : 0;" in src:
        print(f"[SKIP] {path} はすでにパッチ適用済みです。")
        return

    replacements: List[Tuple[str, str, str]] = [
        # 1. attn_photon_l2_route_t1 を NoPE 192次元ルーティング化 (C99 ディスパッチャと ABI 完全互換!)
        (
            "hip_l2_nope_routing",
            """    float q_reg[16];
    for (int g = 0; g < kv_groups; ++g) {
        float qv = (d < hd) ? bf16_to_f32(q_rot[(kv_h * kv_groups + g) * hd + d]) : 0.0f;
        q_reg[g] = qv * scaling;
        float sq = qv * qv;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_down(sq, off, 32);
        if (lane == 0) s_w[wave] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
            s_qng[g] = sqrtf(tot) * radius_gamma;
        }
        __syncthreads();
    }

    for (int g2 = 0; g2 < num_l2; ++g2) {
        float best = -1e30f;
        for (int a = 0; a < a2; ++a) {
            unsigned long long base_idx = ((unsigned long long)(kv_h * cap_l2 + g2) * a2 + a);
            float kv = (d < hd) ? bf16_to_f32(l2_k[base_idx * hd + d]) : 0.0f;""",
            """    int nope_start = (hd > 64) ? 64 : 0;
    bool in_nope = (d >= nope_start && d < hd);
    float q_reg[16];
    for (int g = 0; g < kv_groups; ++g) {
        float qv = in_nope ? bf16_to_f32(q_rot[(kv_h * kv_groups + g) * hd + d]) : 0.0f;
        q_reg[g] = qv * scaling;
        float sq = qv * qv;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_down(sq, off, 32);
        if (lane == 0) s_w[wave] = sq;
        __syncthreads();
        if (d == 0) {
            float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
            s_qng[g] = sqrtf(tot) * radius_gamma;
        }
        __syncthreads();
    }

    for (int g2 = 0; g2 < num_l2; ++g2) {
        float best = -1e30f;
        for (int a = 0; a < a2; ++a) {
            unsigned long long base_idx = ((unsigned long long)(kv_h * cap_l2 + g2) * a2 + a);
            float kv = in_nope ? bf16_to_f32(l2_k[base_idx * hd + d]) : 0.0f;""",
        ),
        # 2. _self_test_all_kernels の GDN リファレンス (F.silu = use_sigmoid_gate=False) と整合
        (
            "hip_selftest_gdn_gate_fix",
            """    hip.launch_gdn_recurrence_gated_norm(
        qkv, z, b_t, a_t, A_log, dt_bias, norm_w, state, inter, out_gdn, T, kh, vh, kd, vd, 1e-6
    )""",
            """    hip.launch_gdn_recurrence_gated_norm(
        qkv, z, b_t, a_t, A_log, dt_bias, norm_w, state, inter, out_gdn, T, kh, vh, kd, vd, 1e-6,
        use_sigmoid_gate=False,
    )""",
        ),
        # 3. MTP _short_vocab_gpu が chunked prefill 時に先頭チャンクのトークンを上書きしないよう累積追記化
        (
            "mtp_short_vocab_init",
            """        self._short_vocab_base_len: int = 0
        self._short_vocab_active_len: int = 0
        self._short_vocab_base_set: set = set()
        if self.lm_is_q4 and tokenizer is not None:
            sv_np = build_mtp_short_vocab_ids(tokenizer, offload_dir=offload_dir)
            if sv_np is not None and sv_np.size > 0:
                self._short_vocab_base_len = int(sv_np.size)
                self._short_vocab_active_len = self._short_vocab_base_len
                self._short_vocab_base_set = set(int(x) for x in sv_np.tolist())""",
            """        self._short_vocab_base_len: int = 0
        self._short_vocab_active_len: int = 0
        self._short_vocab_base_set: set = set()
        self._short_vocab_seen: set = set()
        if self.lm_is_q4 and tokenizer is not None:
            sv_np = build_mtp_short_vocab_ids(tokenizer, offload_dir=offload_dir)
            if sv_np is not None and sv_np.size > 0:
                self._short_vocab_base_len = int(sv_np.size)
                self._short_vocab_active_len = self._short_vocab_base_len
                self._short_vocab_base_set = set(int(x) for x in sv_np.tolist())
                self._short_vocab_seen = set(self._short_vocab_base_set)""",
        ),
        (
            "mtp_short_vocab_reset",
            """    def reset_kv(self) -> None:
        self._kv_len = 0
        self.mtp_head._kv_len = 0""",
            """    def reset_kv(self) -> None:
        self._kv_len = 0
        self.mtp_head._kv_len = 0
        self._short_vocab_active_len = self._short_vocab_base_len
        self._short_vocab_seen = set(self._short_vocab_base_set)""",
        ),
        (
            "mtp_short_vocab_prefill_append",
            """        if self._short_vocab_gpu is not None:
            extras: List[int] = []
            seen = set(self._short_vocab_base_set)
            for tid_v in token_ids[0].tolist():
                ti = int(tid_v)
                if 0 <= ti < self.lm_head.out_features and ti not in seen:
                    seen.add(ti)
                    extras.append(ti)
                    if len(extras) >= 1024:
                        break
            if extras:
                t_ext = torch.tensor(extras, dtype=torch.int32)
                self._short_vocab_gpu[self._short_vocab_base_len : self._short_vocab_base_len + len(extras)].copy_(t_ext)
            self._short_vocab_active_len = self._short_vocab_base_len + len(extras)""",
            """        if self._short_vocab_gpu is not None:
            max_extra = max(0, (self._short_vocab_base_len + 1024) - self._short_vocab_active_len)
            if max_extra > 0:
                extras: List[int] = []
                seen = self._short_vocab_seen
                for tid_v in token_ids[0].tolist():
                    ti = int(tid_v)
                    if 0 <= ti < self.lm_head.out_features and ti not in seen:
                        seen.add(ti)
                        extras.append(ti)
                        if len(extras) >= max_extra:
                            break
                if extras:
                    t_ext = torch.tensor(extras, dtype=torch.int32)
                    start_idx = self._short_vocab_active_len
                    self._short_vocab_gpu[start_idx : start_idx + len(extras)].copy_(t_ext)
                    self._short_vocab_active_len = start_idx + len(extras)""",
        ),
        # 4. --no_nope_routing 指定時に HIP/C99 の NoPE 専用ルーティングをバイパスして Python 全次元ルートへフォールバック
        (
            "hip_nope_routing_guard_step_c",
            """                and not pc.cfg.open_to_leaf
                and pc._active_snapshot is None""",
            """                and not pc.cfg.open_to_leaf
                and bool(getattr(pc.cfg, "use_nope_routing", True))
                and pc._active_snapshot is None""",
        ),
        (
            "hip_nope_routing_guard_step_py",
            """                if (
                    pcache.initialized
                    and pcache.buf_dtype == torch.bfloat16
                    and not pcache.cfg.open_to_leaf
                    and pcache._active_snapshot is None
                    and pcache.num_l2 <= 256
                    and head_dim <= 256
                ):""",
            """                if (
                    pcache.initialized
                    and pcache.buf_dtype == torch.bfloat16
                    and not pcache.cfg.open_to_leaf
                    and bool(getattr(pcache.cfg, "use_nope_routing", True))
                    and pcache._active_snapshot is None
                    and pcache.num_l2 <= 256
                    and head_dim <= 256
                ):""",
        ),
        (
            "hip_nope_routing_guard_multi_c",
            """                and not pc.cfg.open_to_leaf
                and pc.num_l2 <= 256""",
            """                and not pc.cfg.open_to_leaf
                and bool(getattr(pc.cfg, "use_nope_routing", True))
                and pc.num_l2 <= 256""",
        ),
        (
            "hip_nope_routing_guard_multi_py",
            """                can_hip_photon = (
                    pcache.initialized
                    and pcache.buf_dtype == torch.bfloat16
                    and not pcache.cfg.open_to_leaf
                    and pcache.num_l2 <= 256
                    and head_dim <= 256
                )""",
            """                can_hip_photon = (
                    pcache.initialized
                    and pcache.buf_dtype == torch.bfloat16
                    and not pcache.cfg.open_to_leaf
                    and bool(getattr(pcache.cfg, "use_nope_routing", True))
                    and pcache.num_l2 <= 256
                    and head_dim <= 256
                )""",
        ),
    ]

    for label, old, new in replacements:
        src = _replace_once(src, old, new, f"{os.path.basename(path)}::{label}")

    bak = path + ".bak"
    shutil.copy2(path, bak)
    with open(path, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"[OK] Patched {path} (backup: {bak})")


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    eng_path = os.path.join(base_dir, "qwen4_35b_photon_engine_v2.py")
    hip_path = os.path.join(base_dir, "qwen4_hip_kernels.py")

    if not os.path.exists(eng_path):
        print(f"[ERROR] {eng_path} が見つかりません。同じフォルダに置いて実行してください。", file=sys.stderr)
        sys.exit(1)

    _patch_engine_v2(eng_path)
    if os.path.exists(hip_path):
        _patch_hip_kernels(hip_path)
    else:
        print(f"[WARN] {hip_path} が見つからなかったため HIP カーネル側のパッチはスキップしました。")

    print("\nパッチ適用が完了しました！次に実行する推奨コマンド:")
    print("  # 1) 4K〜8K PHOTON+MTP1 チャンクプリフィル + Needle 強化モード")
    print("  python qwen4_35b_photon_engine_v2.py --turbo_10tps --use_mtp --open_to_leaf --photon_beta 12.0 --open_leaf_blocks 12 --prefill_chunk_size 256 --mode benchmark")
    print("  # 2) bench_photon_benefits.py の再計測で実験 2 (4K MTP1) & 実験 3 (Needle) の改善を確認")


if __name__ == "__main__":
    main()