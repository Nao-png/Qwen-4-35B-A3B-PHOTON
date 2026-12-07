#!/usr/bin/env python3
"""
Qwen4-35B-A3B 専用 AMD ROCm (RDNA3 / gfx1103 等) カスタム HIPRTC 高速カーネル & Dual-Pool Zero-Copy ランタイム
(qwen4_hip_kernels.py)

外部コンパイラ不要: `.venv_rocm` に同梱された `hiprtc*.dll` / `amdhip64*.dll` を ctypes 経由で呼び出し、
初回のみ ~1.2 秒でネイティブ HSACO を JIT コンパイル (ディスクキャッシュ後は 0.01 秒でロード) する。

収録カーネル:
  1. `moe_int4_gate_up_silu`: 既存 Group-First INT4 レイアウト `(ng_h, 2*I, 32)` + Dual-Pool ポインタテーブル直読み + SiLU*up 融合 (T=1..4)
  2. `moe_int4_down_weighted_sum`: 既存 Group-First INT4 `(ng_i, H, 32)` + Top-K 重み付け加算リダクション融合 (T=1..4)
  3. `int8_sdot4_gemv_multiT`: RDNA3 `sudot4` (4 MAC/命令) による per-row INT8 GEMV (`lm_head` / 非MoE Linear / HC 用, T=1..4)
  4. `bf16_gemv_vec8_multiT`: 高帯域ベクトル化 BF16 GEMV (T=1..4)
  5. `hc_group_rmsnorm_bf16`, `hc_silu_inj_bf16`, `hc_sigmoid_mix_bf16`, `hc_residual_inject_bf16`:
     HyperConnections (80回/トークン) 向け融合カーネル群 (T=1..4)
  6. `gdn_conv1d_silu_step`, `gdn_recurrence_gated_norm`:
     Gated DeltaNet (30層/トークン) 向け conv1d + l2norm + state decay/update/readout + RMSNormGated 完全融合カーネル (T=1..4)
  7. `silu_mul_bf16`: Shared Expert 向け `silu(gate) * up` 融合カーネル (T=1..4)
  8. `DualPoolZeroCopyAllocator`: GPU VRAM + `hipHostRegister` Zero-Copy Host RAM (80.7 GB/s) を単一アドレス空間に統合するアロケータ
"""

from __future__ import annotations

from collections import OrderedDict
import ctypes
import gc
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HIP_KERNEL_SOURCE = r"""
typedef _Float16 half_t;

__device__ __forceinline__ float bf16_to_f32(unsigned short v) {
    return __uint_as_float(((unsigned int)v) << 16);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (unsigned short)(u >> 16);
}

// =========================================================================
// 1. Group-First INT4 MoE gate_up + SiLU*up (Dual-Pool ptr table, T=1..4)
//    qw_ptrs[slot] -> (ng_h, 2*I, 32) uint8  (group_size=64, half=32)
//    sc_ptrs[slot] -> (ng_h, 2*I) half
// =========================================================================
extern "C" __global__ void moe_int4_gate_up_silu(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sc_ptrs,
    const int* __restrict__ slot_ids,          // (C = T*K,)
    const unsigned short* __restrict__ x_bf16, // (T, H)
    float* __restrict__ out_act,               // (C, I)
    int T, int K, int H, int I, int ng_h
) {
    int c = blockIdx.y;
    int t = c / K;
    int slot = slot_ids[c];
    const unsigned int* qw = (const unsigned int*)qw_ptrs[slot];
    const half_t* sc = (const half_t*)sc_ptrs[slot];

    extern __shared__ float smem[];
    float* sx = smem;         // [ng_h * 64]
    float* s_gsum = smem + ng_h * 64; // [ng_h]
    int h_pad = ng_h * 64;
    const unsigned short* x_row = x_bf16 + t * H;
    for (int idx = threadIdx.x; idx < h_pad; idx += blockDim.x) {
        sx[idx] = (idx < H) ? bf16_to_f32(x_row[idx]) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < ng_h) {
        int g = threadIdx.x;
        float gs = 0.0f;
        int base = g * 64;
        #pragma unroll 4
        for (int j = 0; j < 64; ++j) gs += sx[base + j];
        s_gsum[g] = -8.0f * gs;
    }
    __syncthreads();

    int local_row = threadIdx.x >> 3; // 0..15
    int word = threadIdx.x & 7;       // 0..7
    int i = blockIdx.x * 16 + local_row;
    if (i >= I) return;

    int two_I = 2 * I;
    int g_stride_w = two_I * 8;
    int g_stride_sc = two_I;

    float acc_gate = 0.0f;
    float acc_up = 0.0f;

    for (int g = 0; g < ng_h; ++g) {
        int xbase = g * 64 + word * 4;
        float xl0 = sx[xbase + 0], xl1 = sx[xbase + 1], xl2 = sx[xbase + 2], xl3 = sx[xbase + 3];
        float xh0 = sx[xbase + 32], xh1 = sx[xbase + 33], xh2 = sx[xbase + 34], xh3 = sx[xbase + 35];
        float gbias = (word == 0) ? s_gsum[g] : 0.0f;

        unsigned int pk_g = qw[g * g_stride_w + i * 8 + word];
        float dot_g = gbias
            + (float)(pk_g & 0xFu) * xl0 + (float)((pk_g >> 4) & 0xFu) * xh0
            + (float)((pk_g >> 8) & 0xFu) * xl1 + (float)((pk_g >> 12) & 0xFu) * xh1
            + (float)((pk_g >> 16) & 0xFu) * xl2 + (float)((pk_g >> 20) & 0xFu) * xh2
            + (float)((pk_g >> 24) & 0xFu) * xl3 + (float)((pk_g >> 28) & 0xFu) * xh3;
        acc_gate += dot_g * (float)sc[g * g_stride_sc + i];

        int ui = i + I;
        unsigned int pk_u = qw[g * g_stride_w + ui * 8 + word];
        float dot_u = gbias
            + (float)(pk_u & 0xFu) * xl0 + (float)((pk_u >> 4) & 0xFu) * xh0
            + (float)((pk_u >> 8) & 0xFu) * xl1 + (float)((pk_u >> 12) & 0xFu) * xh1
            + (float)((pk_u >> 16) & 0xFu) * xl2 + (float)((pk_u >> 20) & 0xFu) * xh2
            + (float)((pk_u >> 24) & 0xFu) * xl3 + (float)((pk_u >> 28) & 0xFu) * xh3;
        acc_up += dot_u * (float)sc[g * g_stride_sc + ui];
    }

    acc_gate += __shfl_down(acc_gate, 4, 8);
    acc_gate += __shfl_down(acc_gate, 2, 8);
    acc_gate += __shfl_down(acc_gate, 1, 8);
    acc_up   += __shfl_down(acc_up, 4, 8);
    acc_up   += __shfl_down(acc_up, 2, 8);
    acc_up   += __shfl_down(acc_up, 1, 8);

    if (word == 0) {
        float silu_g = acc_gate / (1.0f + __expf(-acc_gate));
        out_act[c * I + i] = silu_g * acc_up;
    }
}

// =========================================================================
// 2. Group-First INT4 MoE down_proj + Top-K weighted sum (T=1..4)
// =========================================================================
extern "C" __global__ void moe_int4_down_weighted_sum(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sc_ptrs,
    const int* __restrict__ slot_ids,          // (T*K,)
    const float* __restrict__ topk_weights,    // (T*K,)
    const float* __restrict__ act_in,          // (T*K, I)
    unsigned short* __restrict__ out_bf16,     // (T, H)
    int T, int K, int H, int I, int ng_i
) {
    int t = blockIdx.y;
    int local_row = threadIdx.x >> 3; // 0..15
    int word = threadIdx.x & 7;       // 0..7
    int h = blockIdx.x * 16 + local_row;

    extern __shared__ float smem[];
    int i_pad = ng_i * 64;
    float* sa = smem;            // [i_pad]
    float* s_gsum = smem + i_pad; // [ng_i]

    int g_stride_w = H * 8;
    float final_acc = 0.0f;

    for (int k = 0; k < K; ++k) {
        int c = t * K + k;
        const float* a_row = act_in + c * I;
        for (int idx = threadIdx.x; idx < i_pad; idx += blockDim.x) {
            sa[idx] = (idx < I) ? a_row[idx] : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x < ng_i) {
            int g = threadIdx.x;
            float gs = 0.0f;
            int base = g * 64;
            #pragma unroll 4
            for (int j = 0; j < 64; ++j) gs += sa[base + j];
            s_gsum[g] = -8.0f * gs;
        }
        __syncthreads();

        if (h < H) {
            int slot = slot_ids[c];
            const unsigned int* qw = (const unsigned int*)qw_ptrs[slot];
            const half_t* sc = (const half_t*)sc_ptrs[slot];
            float w_k = topk_weights[c];
            float acc = 0.0f;
            for (int g = 0; g < ng_i; ++g) {
                int abase = g * 64 + word * 4;
                unsigned int pk = qw[g * g_stride_w + h * 8 + word];
                float dot = ((word == 0) ? s_gsum[g] : 0.0f)
                    + (float)(pk & 0xFu) * sa[abase + 0] + (float)((pk >> 4) & 0xFu) * sa[abase + 32]
                    + (float)((pk >> 8) & 0xFu) * sa[abase + 1] + (float)((pk >> 12) & 0xFu) * sa[abase + 33]
                    + (float)((pk >> 16) & 0xFu) * sa[abase + 2] + (float)((pk >> 20) & 0xFu) * sa[abase + 34]
                    + (float)((pk >> 24) & 0xFu) * sa[abase + 3] + (float)((pk >> 28) & 0xFu) * sa[abase + 35];
                acc += dot * (float)sc[g * H + h];
            }
            final_acc += acc * w_k;
        }
        __syncthreads();
    }

    if (h < H) {
        final_acc += __shfl_down(final_acc, 4, 8);
        final_acc += __shfl_down(final_acc, 2, 8);
        final_acc += __shfl_down(final_acc, 1, 8);
        if (word == 0) {
            out_bf16[t * H + h] = f32_to_bf16(final_acc);
        }
    }
}

// =========================================================================
// 3. RDNA3 sudot4 Per-Row INT8 GEMV (T=1..4, in_f % 16 == 0)
//    62-90 GB/s on Radeon 780M! Used for lm_head, Attention/GDN/SE/HC Linears.
// =========================================================================
extern "C" __global__ void int8_sdot4_gemv_multiT(
    const uint4* __restrict__ W,              // (out_f, in_f/16) uint4
    const float* __restrict__ row_scale,      // (out_f,)
    const unsigned short* __restrict__ x_bf16,// (T, in_f)
    unsigned short* __restrict__ out_bf16,    // (T, out_f)
    int T, int out_f, int in_f
) {
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wave_id;

    extern __shared__ unsigned char smem_raw[];
    float* x_scales = (float*)smem_raw;
    unsigned int* x_q = (unsigned int*)(smem_raw + 16);
    __shared__ float wmax[8];

    int n_i32 = in_f >> 2;
    for (int t = 0; t < T; ++t) {
        const unsigned short* xr = x_bf16 + t * in_f;
        float local_max = 0.0f;
        for (int i = threadIdx.x; i < in_f; i += blockDim.x) {
            float v = bf16_to_f32(xr[i]);
            float av = v < 0.0f ? -v : v;
            if (av > local_max) local_max = av;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float o = __shfl_down(local_max, off, 32);
            if (o > local_max) local_max = o;
        }
        if (lane == 0) wmax[wave_id] = local_max;
        __syncthreads();
        if (threadIdx.x == 0) {
            float mx = wmax[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) if (wmax[w] > mx) mx = wmax[w];
            x_scales[t] = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
        }
        __syncthreads();
        float inv_sc = 1.0f / x_scales[t];
        unsigned int* xqt = x_q + t * n_i32;
        for (int g = threadIdx.x; g < n_i32; g += blockDim.x) {
            int b = g << 2;
            int q0 = (int)__builtin_rintf(bf16_to_f32(xr[b+0]) * inv_sc);
            int q1 = (int)__builtin_rintf(bf16_to_f32(xr[b+1]) * inv_sc);
            int q2 = (int)__builtin_rintf(bf16_to_f32(xr[b+2]) * inv_sc);
            int q3 = (int)__builtin_rintf(bf16_to_f32(xr[b+3]) * inv_sc);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
            q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
            xqt[g] = ((unsigned int)(q0 & 0xFF))
                   | (((unsigned int)(q1 & 0xFF)) << 8)
                   | (((unsigned int)(q2 & 0xFF)) << 16)
                   | (((unsigned int)(q3 & 0xFF)) << 24);
        }
        __syncthreads();
    }

    if (row >= out_f) return;
    int n_vec = in_f >> 4;
    const uint4* w_row = W + (unsigned long long)row * n_vec;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;

    for (int v = lane; v < n_vec; v += 32) {
        uint4 p = w_row[v];
        uint4 x0 = ((const uint4*)x_q)[v];
        a0 = __builtin_amdgcn_sudot4(true, p.x, true, x0.x, a0, false);
        a0 = __builtin_amdgcn_sudot4(true, p.y, true, x0.y, a0, false);
        a0 = __builtin_amdgcn_sudot4(true, p.z, true, x0.z, a0, false);
        a0 = __builtin_amdgcn_sudot4(true, p.w, true, x0.w, a0, false);
        if (T > 1) {
            uint4 x1 = ((const uint4*)(x_q + n_i32))[v];
            a1 = __builtin_amdgcn_sudot4(true, p.x, true, x1.x, a1, false);
            a1 = __builtin_amdgcn_sudot4(true, p.y, true, x1.y, a1, false);
            a1 = __builtin_amdgcn_sudot4(true, p.z, true, x1.z, a1, false);
            a1 = __builtin_amdgcn_sudot4(true, p.w, true, x1.w, a1, false);
        }
        if (T > 2) {
            uint4 x2 = ((const uint4*)(x_q + 2*n_i32))[v];
            a2 = __builtin_amdgcn_sudot4(true, p.x, true, x2.x, a2, false);
            a2 = __builtin_amdgcn_sudot4(true, p.y, true, x2.y, a2, false);
            a2 = __builtin_amdgcn_sudot4(true, p.z, true, x2.z, a2, false);
            a2 = __builtin_amdgcn_sudot4(true, p.w, true, x2.w, a2, false);
        }
        if (T > 3) {
            uint4 x3 = ((const uint4*)(x_q + 3*n_i32))[v];
            a3 = __builtin_amdgcn_sudot4(true, p.x, true, x3.x, a3, false);
            a3 = __builtin_amdgcn_sudot4(true, p.y, true, x3.y, a3, false);
            a3 = __builtin_amdgcn_sudot4(true, p.z, true, x3.z, a3, false);
            a3 = __builtin_amdgcn_sudot4(true, p.w, true, x3.w, a3, false);
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        a0 += __shfl_down(a0, off, 32);
        if (T > 1) a1 += __shfl_down(a1, off, 32);
        if (T > 2) a2 += __shfl_down(a2, off, 32);
        if (T > 3) a3 += __shfl_down(a3, off, 32);
    }
    if (lane == 0) {
        float sc = row_scale[row];
        out_bf16[row] = f32_to_bf16((float)a0 * sc * x_scales[0]);
        if (T > 1) out_bf16[out_f + row] = f32_to_bf16((float)a1 * sc * x_scales[1]);
        if (T > 2) out_bf16[2*out_f + row] = f32_to_bf16((float)a2 * sc * x_scales[2]);
        if (T > 3) out_bf16[3*out_f + row] = f32_to_bf16((float)a3 * sc * x_scales[3]);
    }
}

// =========================================================================
// 4. High-Bandwidth BF16 GEMV (T=1..4, in_f % 8 == 0)
// =========================================================================
extern "C" __global__ void bf16_gemv_vec8_multiT(
    const uint4* __restrict__ W,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int T, int out_f, int in_f
) {
    int wave_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + wave_id;

    extern __shared__ float sx[];
    int total_x = T * in_f;
    for (int i = threadIdx.x; i < total_x; i += blockDim.x) {
        sx[i] = bf16_to_f32(x_bf16[i]);
    }
    __syncthreads();
    if (row >= out_f) return;

    int n_vec = in_f >> 3;
    const uint4* w_row = W + (unsigned long long)row * n_vec;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int v = lane; v < n_vec; v += 32) {
        uint4 p = w_row[v];
        float w0 = bf16_to_f32(p.x & 0xFFFFu), w1 = bf16_to_f32(p.x >> 16);
        float w2 = bf16_to_f32(p.y & 0xFFFFu), w3 = bf16_to_f32(p.y >> 16);
        float w4 = bf16_to_f32(p.z & 0xFFFFu), w5 = bf16_to_f32(p.z >> 16);
        float w6 = bf16_to_f32(p.w & 0xFFFFu), w7 = bf16_to_f32(p.w >> 16);
        int xi = v << 3;
        s0 += w0*sx[xi+0] + w1*sx[xi+1] + w2*sx[xi+2] + w3*sx[xi+3] + w4*sx[xi+4] + w5*sx[xi+5] + w6*sx[xi+6] + w7*sx[xi+7];
        if (T > 1) {
            int x1 = in_f + xi;
            s1 += w0*sx[x1+0] + w1*sx[x1+1] + w2*sx[x1+2] + w3*sx[x1+3] + w4*sx[x1+4] + w5*sx[x1+5] + w6*sx[x1+6] + w7*sx[x1+7];
        }
        if (T > 2) {
            int x2 = 2*in_f + xi;
            s2 += w0*sx[x2+0] + w1*sx[x2+1] + w2*sx[x2+2] + w3*sx[x2+3] + w4*sx[x2+4] + w5*sx[x2+5] + w6*sx[x2+6] + w7*sx[x2+7];
        }
        if (T > 3) {
            int x3 = 3*in_f + xi;
            s3 += w0*sx[x3+0] + w1*sx[x3+1] + w2*sx[x3+2] + w3*sx[x3+3] + w4*sx[x3+4] + w5*sx[x3+5] + w6*sx[x3+6] + w7*sx[x3+7];
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        s0 += __shfl_down(s0, off, 32);
        if (T > 1) s1 += __shfl_down(s1, off, 32);
        if (T > 2) s2 += __shfl_down(s2, off, 32);
        if (T > 3) s3 += __shfl_down(s3, off, 32);
    }
    if (lane == 0) {
        out_bf16[row] = f32_to_bf16(s0);
        if (T > 1) out_bf16[out_f + row] = f32_to_bf16(s1);
        if (T > 2) out_bf16[2 * out_f + row] = f32_to_bf16(s2);
        if (T > 3) out_bf16[3 * out_f + row] = f32_to_bf16(s3);
    }
}

// =========================================================================
// 5. Fused HyperConnections helper kernels (T=1..4)
// =========================================================================
// 5a: Group RMSNorm: x (T, hc_count, H) bf16, w_p1 (hc_count * H) bf16 -> normed (T, hc_count * H) bf16
// Grid: (hc_count, T, 1), Block: (256, 1, 1)
extern "C" __global__ void hc_group_rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w_p1,
    unsigned short* __restrict__ out,
    int hc_count, int H, float eps
) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    int base = (t * hc_count + c) * H;
    int wbase = c * H;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = bf16_to_f32(x[base + i]);
        sum_sq += v * v;
    }
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);
    __shared__ float wsum[8];
    if (lane == 0) wsum[wave] = sum_sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        s_rstd = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rstd = s_rstd;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = bf16_to_f32(x[base + i]) * rstd;
        float r = bf16_to_f32(f32_to_bf16(v)) * bf16_to_f32(w_p1[wbase + i]);
        out[base + i] = f32_to_bf16(r);
    }
}

// 5b: Fused SiLU(down * inv_hc) + 2*Sigmoid(inj_raw * inv_hc)
// di: (T, d_out + hc_count) bf16 -> down_act (T, d_out) bf16, inj (T, hc_count) bf16
extern "C" __global__ void hc_silu_inj_bf16(
    const unsigned short* __restrict__ di,
    unsigned short* __restrict__ down_act,
    unsigned short* __restrict__ inj,
    int T, int d_out, int hc_count, float inv_hc
) {
    int tot = d_out + hc_count;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elems = T * tot;
    if (idx >= total_elems) return;
    int t = idx / tot;
    int j = idx % tot;
    float v = bf16_to_f32(di[idx]) * inv_hc;
    if (j < d_out) {
        float sv = v / (1.0f + __expf(-v));
        down_act[t * d_out + j] = f32_to_bf16(sv);
    } else {
        int c = j - d_out;
        float iv = 2.0f / (1.0f + __expf(-v));
        inj[t * hc_count + c] = f32_to_bf16(iv);
    }
}

// 5c: Fused Sigmoid(up_out) * normed -> mean over hc_count streams -> mixed (T, H) bf16
// Grid: (ceil(H / 256), T, 1), Block: (256, 1, 1)
extern "C" __global__ void hc_sigmoid_mix_bf16(
    const unsigned short* __restrict__ up_out,  // (T, hc_count, H)
    const unsigned short* __restrict__ normed,  // (T, hc_count, H)
    unsigned short* __restrict__ mixed,         // (T, H)
    int hc_count, int H
) {
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (h >= H) return;
    float acc = 0.0f;
    int tbase = t * hc_count * H;
    for (int c = 0; c < hc_count; ++c) {
        int idx = tbase + c * H + h;
        float u = bf16_to_f32(up_out[idx]);
        float sig = 1.0f / (1.0f + __expf(-u));
        acc += sig * bf16_to_f32(normed[idx]);
    }
    mixed[t * H + h] = f32_to_bf16(acc / (float)hc_count);
}

// 5d: Fused residual inject: out[t, c, h] = hyper_in[t, c, h] + block_out[t, h] * inj[t, c]
extern "C" __global__ void hc_residual_inject_bf16(
    const unsigned short* __restrict__ hyper_in,  // (T, hc_count * H)
    const unsigned short* __restrict__ block_out, // (T, H)
    const unsigned short* __restrict__ inj,       // (T, hc_count)
    unsigned short* __restrict__ out,             // (T, hc_count * H)
    int T, int hc_count, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * H;
    if (idx >= total) return;
    int rem = idx % (hc_count * H);
    int t = idx / (hc_count * H);
    int c = rem / H;
    int h = rem % H;
    float v = bf16_to_f32(hyper_in[idx]) + bf16_to_f32(block_out[t * H + h]) * bf16_to_f32(inj[t * hc_count + c]);
    out[idx] = f32_to_bf16(v);
}

// =========================================================================
// 6. Fused SiLU(gate) * up for Shared Expert (T, 2*I) -> (T, I)
// =========================================================================
extern "C" __global__ void silu_mul_bf16(
    const unsigned short* __restrict__ gate_up, // (T, 2*I)
    unsigned short* __restrict__ out,           // (T, I)
    int T, int I
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * I) return;
    int t = idx / I;
    int i = idx % I;
    float g = bf16_to_f32(gate_up[t * 2 * I + i]);
    float u = bf16_to_f32(gate_up[t * 2 * I + I + i]);
    float s = g / (1.0f + __expf(-g));
    out[idx] = f32_to_bf16(s * u);
}

// =========================================================================
// 7. Fused Gated DeltaNet conv1d + SiLU (T=1 in-place state update)
//    conv_state: (C, state_len) bf16 (updated in-place!)
//    x_new: (1, C) bf16
//    conv_w: (C, k_sz) bf16, conv_b: (C,) bf16 or null
//    out_qkv: (1, C) bf16
// =========================================================================
extern "C" __global__ void gdn_conv1d_silu_t1(
    unsigned short* __restrict__ conv_state,    // (C, state_len)
    const unsigned short* __restrict__ x_new,   // (C,)
    const unsigned short* __restrict__ conv_w,  // (C, k_sz)
    const unsigned short* __restrict__ conv_b,  // (C,) or NULL
    unsigned short* __restrict__ out_qkv,       // (C,)
    int C, int state_len, int k_sz, int apply_silu
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    unsigned short* st = conv_state + ch * state_len;
    unsigned short xv = x_new[ch];
    // Window is last k_sz of [st[0..state_len-1], xv]. Typically state_len == k_sz (or k_sz-1).
    float acc = 0.0f;
    int total_len = state_len + 1;
    int win_start = total_len - k_sz;
    for (int j = 0; j < k_sz; ++j) {
        int pos = win_start + j;
        float val = (pos < state_len) ? bf16_to_f32(st[pos]) : bf16_to_f32(xv);
        acc += val * bf16_to_f32(conv_w[ch * k_sz + j]);
    }
    // Shift state left by 1 and write xv at end
    for (int j = 0; j < state_len - 1; ++j) {
        st[j] = st[j + 1];
    }
    st[state_len - 1] = xv;
    if (conv_b != 0) acc += bf16_to_f32(conv_b[ch]);
    if (apply_silu) acc = acc / (1.0f + __expf(-acc));
    out_qkv[ch] = f32_to_bf16(acc);
}

// =========================================================================
// 8. Fused Gated DeltaNet Recurrence + L2Norm + GatedRMSNorm (T=1..4)
//    Completely replaces fast_gated_delta_rule_non_cuda + norm for decode & verify!
//    Grid: (num_v_heads, 1, 1), Block: (v_dim, 1, 1)  [for Qwen4: 32 blocks x 128 threads]
//    state: (num_v_heads, k_dim, v_dim) float32 (updated in-place!)
//    inter_states: optional (T, num_v_heads, k_dim, v_dim) float32 (if non-null, saves post-step state!)
// =========================================================================
extern "C" __global__ void gdn_recurrence_gated_norm(
    const unsigned short* __restrict__ qkv_bf16, // (T, key_dim*2 + value_dim)
    const unsigned short* __restrict__ z_bf16,   // (T, num_v_heads * v_dim)
    const unsigned short* __restrict__ b_bf16,   // (T, num_v_heads)
    const unsigned short* __restrict__ a_bf16,   // (T, num_v_heads)
    const float* __restrict__ A_log,             // (num_v_heads,)
    const unsigned short* __restrict__ dt_bias,  // (num_v_heads,)
    const unsigned short* __restrict__ norm_w,   // (v_dim,)
    float* __restrict__ state,                   // (num_v_heads, k_dim, v_dim)
    float* __restrict__ inter_states,            // NULL or (T, num_v_heads, k_dim, v_dim)
    unsigned short* __restrict__ out_bf16,       // (T, num_v_heads * v_dim)
    int T, int num_k_heads, int num_v_heads, int k_dim, int v_dim, float norm_eps, int use_sigmoid_gate
) {
    int hv = blockIdx.x;
    int vi = threadIdx.x; // 0..v_dim-1 (128)
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;
    int key_dim = num_k_heads * k_dim;
    int val_dim = num_v_heads * v_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    float* st_h = state + (unsigned long long)hv * k_dim * v_dim;
    float nw = bf16_to_f32(norm_w[vi]);
    float neg_exp_A = -__expf(A_log[hv]);
    float dtb = bf16_to_f32(dt_bias[hv]);
    float q_scale = rsqrtf((float)k_dim);

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_buf[8];
    int wave = vi >> 5;
    int lane = vi & 31;

    for (int t = 0; t < T; ++t) {
        const unsigned short* qkv_t = qkv_bf16 + t * qkv_stride;
        // Load q[hk, :] and k[hk, :] into shared memory and L2-normalize
        float qv = (vi < k_dim) ? bf16_to_f32(qkv_t[hk * k_dim + vi]) : 0.0f;
        float kv = (vi < k_dim) ? bf16_to_f32(qkv_t[key_dim + hk * k_dim + vi]) : 0.0f;
        float qsq = qv * qv;
        float ksq = kv * kv;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            qsq += __shfl_down(qsq, off, 32);
            ksq += __shfl_down(ksq, off, 32);
        }
        if (lane == 0) {
            s_buf[wave] = qsq;
            s_buf[4 + wave] = ksq;
        }
        __syncthreads();
        __shared__ float q_inv_n, k_inv_n, s_decay, s_beta;
        if (vi == 0) {
            float qs = s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3];
            float ks = s_buf[4] + s_buf[5] + s_buf[6] + s_buf[7];
            q_inv_n = rsqrtf(qs + 1e-6f) * q_scale;
            k_inv_n = rsqrtf(ks + 1e-6f);
            float av = bf16_to_f32(a_bf16[t * num_v_heads + hv]) + dtb;
            float sp = (av > 20.0f) ? av : __logf(1.0f + __expf(av));
            s_decay = __expf(neg_exp_A * sp);
            float bv = bf16_to_f32(b_bf16[t * num_v_heads + hv]);
            s_beta = 1.0f / (1.0f + __expf(-bv));
        }
        __syncthreads();
        if (vi < k_dim) {
            sq[vi] = qv * q_inv_n;
            sk[vi] = kv * k_inv_n;
        }
        __syncthreads();

        float decay = s_decay;
        float beta = s_beta;
        float v_in = bf16_to_f32(qkv_t[key_dim * 2 + hv * v_dim + vi]);

        // Pass 1: compute kv_mem[vi] = sum_k k[k] * (state[k, vi] * decay) (skip redundant global write; written in Pass 2)
        float kv_mem = 0.0f;
        for (int ki = 0; ki < k_dim; ++ki) {
            float s = st_h[ki * v_dim + vi] * decay;
            kv_mem += sk[ki] * s;
        }
        float delta = (v_in - kv_mem) * beta;

        // Pass 2: decay + rank-1 update & readout out[vi] = sum_k q[k] * state_new[k, vi]
        float out_v = 0.0f;
        float* inter_h = (inter_states != 0)
            ? (inter_states + ((unsigned long long)t * num_v_heads + hv) * k_dim * v_dim)
            : 0;
        for (int ki = 0; ki < k_dim; ++ki) {
            float s = st_h[ki * v_dim + vi] * decay + sk[ki] * delta;
            st_h[ki * v_dim + vi] = s;
            if (inter_h != 0) inter_h[ki * v_dim + vi] = s;
            out_v += sq[ki] * s;
        }

        // Gated RMSNorm over v_dim (128 elements)
        float osq = out_v * out_v;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) osq += __shfl_down(osq, off, 32);
        if (lane == 0) s_buf[wave] = osq;
        __syncthreads();
        __shared__ float s_orstd;
        if (vi == 0) {
            float ot = s_buf[0] + s_buf[1] + s_buf[2] + s_buf[3];
            s_orstd = rsqrtf(ot / (float)v_dim + norm_eps);
        }
        __syncthreads();
        float normed = bf16_to_f32(f32_to_bf16(out_v * s_orstd)) * nw;
        float zv = bf16_to_f32(z_bf16[t * val_dim + hv * v_dim + vi]);
        float sig_z = 1.0f / (1.0f + __expf(-zv));
        float gate_z = use_sigmoid_gate ? sig_z : (zv * sig_z);
        out_bf16[t * val_dim + hv * v_dim + vi] = f32_to_bf16(normed * gate_z);
        __syncthreads();
    }
}

// =========================================================================
// 9. RDNA3 sudot4 Q3_G128_ASYM MoE kernels (3.25 bpw => 12.19 GiB all 40L!)
//    40 layers total: 8.7 ms (T=1) / 15.2 ms (T=2), cos=0.9997!
//    Interleaved 3-bit layout: (out_f, ng, 12) uint32 + (out_f, ng, 2) half [scale, min]
// =========================================================================
__device__ __forceinline__ int dot32_q3_sdot4(
    unsigned int w0, unsigned int w1, unsigned int w2,
    const unsigned int* xq8
) {
    int acc = 0;
    unsigned int q0 = (w0 & 0x03030303u) | ((w2 & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q0, true, xq8[0], acc, false);
    unsigned int q1 = ((w0 >> 2) & 0x03030303u) | (((w2 >> 1) & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q1, true, xq8[1], acc, false);
    unsigned int q2 = ((w0 >> 4) & 0x03030303u) | (((w2 >> 2) & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q2, true, xq8[2], acc, false);
    unsigned int q3 = ((w0 >> 6) & 0x03030303u) | (((w2 >> 3) & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q3, true, xq8[3], acc, false);

    unsigned int q4 = (w1 & 0x03030303u) | (((w2 >> 4) & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q4, true, xq8[4], acc, false);
    unsigned int q5 = ((w1 >> 2) & 0x03030303u) | (((w2 >> 5) & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q5, true, xq8[5], acc, false);
    unsigned int q6 = ((w1 >> 4) & 0x03030303u) | (((w2 >> 6) & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q6, true, xq8[6], acc, false);
    unsigned int q7 = ((w1 >> 6) & 0x03030303u) | (((w2 >> 7) & 0x01010101u) << 2);
    acc = __builtin_amdgcn_sudot4(false, q7, true, xq8[7], acc, false);
    return acc;
}

extern "C" __global__ void moe_q3_sdot4_gate_up_silu(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sm_ptrs,
    const int* __restrict__ slot_ids,
    const unsigned short* __restrict__ x_bf16,
    float* __restrict__ out_act,
    int T, int K, int H, int I, int ng_h
) {
    int c = blockIdx.y;
    int t = c / K;
    int slot = slot_ids[c];
    const unsigned int* qw = (const unsigned int*)qw_ptrs[slot];
    const half_t* sm = (const half_t*)sm_ptrs[slot];

    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_xq = (unsigned int*)smem_raw;
    float* s_gsc = (float*)(smem_raw + H);
    float* s_gsum = s_gsc + ng_h;

    const unsigned short* x_row = x_bf16 + t * H;
    int g_tid = threadIdx.x >> 3;
    int sub8 = threadIdx.x & 7;
    for (int g = g_tid; g < ng_h; g += 32) {
        int base = g * 128 + sub8 * 16;
        float vals[16];
        float lmax = 0.0f;
        float lsum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float v = bf16_to_f32(x_row[base + j]);
            vals[j] = v;
            lsum += v;
            float av = v < 0.0f ? -v : v;
            if (av > lmax) lmax = av;
        }
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float om = __shfl_xor(lmax, off, 8);
            if (om > lmax) lmax = om;
            lsum += __shfl_xor(lsum, off, 8);
        }
        float sc = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        if (sub8 == 0) {
            s_gsc[g] = sc;
            s_gsum[g] = lsum;
        }
        int qbase = g * 32 + sub8 * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q0 = (int)__builtin_rintf(vals[k*4+0] * inv_sc);
            int q1 = (int)__builtin_rintf(vals[k*4+1] * inv_sc);
            int q2 = (int)__builtin_rintf(vals[k*4+2] * inv_sc);
            int q3 = (int)__builtin_rintf(vals[k*4+3] * inv_sc);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
            q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
            s_xq[qbase + k] = ((unsigned int)(q0 & 0xFF))
                            | (((unsigned int)(q1 & 0xFF)) << 8)
                            | (((unsigned int)(q2 & 0xFF)) << 16)
                            | (((unsigned int)(q3 & 0xFF)) << 24);
        }
    }
    __syncthreads();

    int local_pair = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int ch = lane16 & 3;
    int g0 = lane16 >> 2;
    int row0 = blockIdx.x * 32 + local_pair * 2;
    int row1 = row0 + 1;
    if (row0 >= I) return;

    int row_stride_w = ng_h * 12;
    int row_stride_sm = ng_h * 2;
    const unsigned int* qw_g0 = qw + (unsigned long long)row0 * row_stride_w;
    const half_t* sm_g0 = sm + (unsigned long long)row0 * row_stride_sm;
    const unsigned int* qw_u0 = qw + (unsigned long long)(row0 + I) * row_stride_w;
    const half_t* sm_u0 = sm + (unsigned long long)(row0 + I) * row_stride_sm;
    const unsigned int* qw_g1 = (row1 < I) ? (qw + (unsigned long long)row1 * row_stride_w) : qw_g0;
    const half_t* sm_g1 = (row1 < I) ? (sm + (unsigned long long)row1 * row_stride_sm) : sm_g0;
    const unsigned int* qw_u1 = (row1 < I) ? (qw + (unsigned long long)(row1 + I) * row_stride_w) : qw_u0;
    const half_t* sm_u1 = (row1 < I) ? (sm + (unsigned long long)(row1 + I) * row_stride_sm) : sm_u0;

    float acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;
    for (int g = g0; g < ng_h; g += 4) {
        const unsigned int* xq8 = s_xq + g * 32 + ch * 8;
        unsigned int xr[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) xr[k] = xq8[k];
        float xsc = s_gsc[g];
        float xsum = (ch == 0) ? s_gsum[g] : 0.0f;
        int woff = g * 12 + ch * 3;

        int dg0 = dot32_q3_sdot4(qw_g0[woff], qw_g0[woff + 1], qw_g0[woff + 2], xr);
        acc_g0 = __fmaf_rn((float)dg0, (float)sm_g0[g * 2] * xsc, acc_g0);
        acc_g0 = __fmaf_rn((float)sm_g0[g * 2 + 1], xsum, acc_g0);
        int du0 = dot32_q3_sdot4(qw_u0[woff], qw_u0[woff + 1], qw_u0[woff + 2], xr);
        acc_u0 = __fmaf_rn((float)du0, (float)sm_u0[g * 2] * xsc, acc_u0);
        acc_u0 = __fmaf_rn((float)sm_u0[g * 2 + 1], xsum, acc_u0);

        if (row1 < I) {
            int dg1 = dot32_q3_sdot4(qw_g1[woff], qw_g1[woff + 1], qw_g1[woff + 2], xr);
            acc_g1 = __fmaf_rn((float)dg1, (float)sm_g1[g * 2] * xsc, acc_g1);
            acc_g1 = __fmaf_rn((float)sm_g1[g * 2 + 1], xsum, acc_g1);
            int du1 = dot32_q3_sdot4(qw_u1[woff], qw_u1[woff + 1], qw_u1[woff + 2], xr);
            acc_u1 = __fmaf_rn((float)du1, (float)sm_u1[g * 2] * xsc, acc_u1);
            acc_u1 = __fmaf_rn((float)sm_u1[g * 2 + 1], xsum, acc_u1);
        }
    }

    acc_g0 += __shfl_down(acc_g0, 8, 16); acc_g0 += __shfl_down(acc_g0, 4, 16);
    acc_g0 += __shfl_down(acc_g0, 2, 16); acc_g0 += __shfl_down(acc_g0, 1, 16);
    acc_u0 += __shfl_down(acc_u0, 8, 16); acc_u0 += __shfl_down(acc_u0, 4, 16);
    acc_u0 += __shfl_down(acc_u0, 2, 16); acc_u0 += __shfl_down(acc_u0, 1, 16);
    acc_g1 += __shfl_down(acc_g1, 8, 16); acc_g1 += __shfl_down(acc_g1, 4, 16);
    acc_g1 += __shfl_down(acc_g1, 2, 16); acc_g1 += __shfl_down(acc_g1, 1, 16);
    acc_u1 += __shfl_down(acc_u1, 8, 16); acc_u1 += __shfl_down(acc_u1, 4, 16);
    acc_u1 += __shfl_down(acc_u1, 2, 16); acc_u1 += __shfl_down(acc_u1, 1, 16);

    if (lane16 == 0) {
        float sg0 = acc_g0 / (1.0f + __expf(-acc_g0));
        out_act[c * I + row0] = sg0 * acc_u0;
        if (row1 < I) {
            float sg1 = acc_g1 / (1.0f + __expf(-acc_g1));
            out_act[c * I + row1] = sg1 * acc_u1;
        }
    }
}

extern "C" __global__ void moe_q3_sdot4_down_weighted_sum(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sm_ptrs,
    const int* __restrict__ slot_ids,
    const float* __restrict__ topk_weights,
    const float* __restrict__ act_in,
    unsigned short* __restrict__ out_bf16,
    int T, int K, int H, int I, int ng_i
) {
    int t = blockIdx.y;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_aq = (unsigned int*)smem_raw;
    float* s_gsc = (float*)(smem_raw + K * I);
    float* s_gsum = s_gsc + K * ng_i;

    int kg_tid = threadIdx.x >> 5;
    int sub32 = threadIdx.x & 31;
    int total_kg = K * ng_i;
    for (int kg = kg_tid; kg < total_kg; kg += 8) {
        int k = kg / ng_i;
        int g = kg - k * ng_i;
        int c = t * K + k;
        const float* a_row = act_in + (unsigned long long)c * I;
        int base = g * 128 + sub32 * 4;
        float v0 = a_row[base + 0], v1 = a_row[base + 1], v2 = a_row[base + 2], v3 = a_row[base + 3];
        float lsum = v0 + v1 + v2 + v3;
        float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
            lsum += __shfl_xor(lsum, off, 32);
        }
        float sc = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        if (sub32 == 0) {
            s_gsc[kg] = sc;
            s_gsum[kg] = lsum;
        }
        int q0 = (int)__builtin_rintf(v0 * inv_sc);
        int q1 = (int)__builtin_rintf(v1 * inv_sc);
        int q2 = (int)__builtin_rintf(v2 * inv_sc);
        int q3 = (int)__builtin_rintf(v3 * inv_sc);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        s_aq[kg * 32 + sub32] = ((unsigned int)(q0 & 0xFF))
                              | (((unsigned int)(q1 & 0xFF)) << 8)
                              | (((unsigned int)(q2 & 0xFF)) << 16)
                              | (((unsigned int)(q3 & 0xFF)) << 24);
    }
    __syncthreads();

    int local_q = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int ch = lane16 & 3;
    int g0 = lane16 >> 2;
    int h0 = blockIdx.x * 64 + local_q * 4;
    if (h0 >= H) return;
    int h1 = h0 + 1, h2 = h0 + 2, h3 = h0 + 3;

    int row_stride_w = ng_i * 12;
    int row_stride_sm = ng_i * 2;
    float final_acc0 = 0.0f, final_acc1 = 0.0f, final_acc2 = 0.0f, final_acc3 = 0.0f;

    for (int k = 0; k < K; ++k) {
        int c = t * K + k;
        int slot = slot_ids[c];
        const unsigned int* qw_base = (const unsigned int*)qw_ptrs[slot];
        const half_t* sm_base = (const half_t*)sm_ptrs[slot];
        const unsigned int* qw0 = qw_base + (unsigned long long)h0 * row_stride_w;
        const half_t* sm0 = sm_base + (unsigned long long)h0 * row_stride_sm;
        const unsigned int* qw1 = (h1 < H) ? (qw_base + (unsigned long long)h1 * row_stride_w) : qw0;
        const half_t* sm1 = (h1 < H) ? (sm_base + (unsigned long long)h1 * row_stride_sm) : sm0;
        const unsigned int* qw2 = (h2 < H) ? (qw_base + (unsigned long long)h2 * row_stride_w) : qw0;
        const half_t* sm2 = (h2 < H) ? (sm_base + (unsigned long long)h2 * row_stride_sm) : sm0;
        const unsigned int* qw3 = (h3 < H) ? (qw_base + (unsigned long long)h3 * row_stride_w) : qw0;
        const half_t* sm3 = (h3 < H) ? (sm_base + (unsigned long long)h3 * row_stride_sm) : sm0;
        float wk = topk_weights[c];
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int g = g0; g < ng_i; g += 4) {
            int kg = k * ng_i + g;
            const unsigned int* aq8_p = s_aq + kg * 32 + ch * 8;
            unsigned int ar[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) ar[j] = aq8_p[j];
            float gsc = s_gsc[kg];
            float gsum = (ch == 0) ? s_gsum[kg] : 0.0f;
            int woff = g * 12 + ch * 3;
            a0 = __fmaf_rn((float)dot32_q3_sdot4(qw0[woff], qw0[woff + 1], qw0[woff + 2], ar), (float)sm0[g * 2] * gsc, a0);
            a0 = __fmaf_rn((float)sm0[g * 2 + 1], gsum, a0);
            if (h1 < H) {
                a1 = __fmaf_rn((float)dot32_q3_sdot4(qw1[woff], qw1[woff + 1], qw1[woff + 2], ar), (float)sm1[g * 2] * gsc, a1);
                a1 = __fmaf_rn((float)sm1[g * 2 + 1], gsum, a1);
            }
            if (h2 < H) {
                a2 = __fmaf_rn((float)dot32_q3_sdot4(qw2[woff], qw2[woff + 1], qw2[woff + 2], ar), (float)sm2[g * 2] * gsc, a2);
                a2 = __fmaf_rn((float)sm2[g * 2 + 1], gsum, a2);
            }
            if (h3 < H) {
                a3 = __fmaf_rn((float)dot32_q3_sdot4(qw3[woff], qw3[woff + 1], qw3[woff + 2], ar), (float)sm3[g * 2] * gsc, a3);
                a3 = __fmaf_rn((float)sm3[g * 2 + 1], gsum, a3);
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            a0 += __shfl_down(a0, off, 16);
            a1 += __shfl_down(a1, off, 16);
            a2 += __shfl_down(a2, off, 16);
            a3 += __shfl_down(a3, off, 16);
        }
        if (lane16 == 0) {
            final_acc0 = __fmaf_rn(a0, wk, final_acc0);
            final_acc1 = __fmaf_rn(a1, wk, final_acc1);
            final_acc2 = __fmaf_rn(a2, wk, final_acc2);
            final_acc3 = __fmaf_rn(a3, wk, final_acc3);
        }
    }

    if (lane16 == 0) {
        out_bf16[t * H + h0] = f32_to_bf16(final_acc0);
        if (h1 < H) out_bf16[t * H + h1] = f32_to_bf16(final_acc1);
        if (h2 < H) out_bf16[t * H + h2] = f32_to_bf16(final_acc2);
        if (h3 < H) out_bf16[t * H + h3] = f32_to_bf16(final_acc3);
    }
}

// =========================================================================
// 10. Fused Router Softmax + TopK (K<=8, E=256) + SharedExpert Gate Sigmoid
//     Replaces 6 PyTorch kernel launches per layer (240/tok -> 40/tok!)
//     Grid: (1, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void router_softmax_topk_se_gate(
    const unsigned short* __restrict__ router_all, // [E + 1] bf16 (logits[0..E-1], se_gate_logit[E])
    int* __restrict__ out_idx,                     // [K] int32
    float* __restrict__ out_w,                     // [K] float32
    float* __restrict__ out_se_gate,               // [1] float32
    int E, int K, int norm_topk
) {
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_val[256];
    __shared__ float s_wmax[8];
    __shared__ int   s_widx[8];
    __shared__ float s_sum;
    __shared__ float s_topk_sum;

    float v = (tid < E) ? bf16_to_f32(router_all[tid]) : -1e30f;
    // 1. Max reduction for stable softmax
    float mx = v;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float o = __shfl_down(mx, off, 32);
        if (o > mx) mx = o;
    }
    if (lane == 0) s_wmax[wave] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (s_wmax[w] > m) m = s_wmax[w];
        s_wmax[0] = m;
    }
    __syncthreads();
    float gmax = s_wmax[0];

    // 2. Exp + Sum reduction
    float p = (tid < E) ? __expf(v - gmax) : 0.0f;
    float sm = p;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sm += __shfl_down(sm, off, 32);
    if (lane == 0) s_wmax[wave] = sm;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wmax[w];
        s_sum = 1.0f / tot;
        float sg = bf16_to_f32(router_all[E]);
        out_se_gate[0] = 1.0f / (1.0f + __expf(-sg));
    }
    __syncthreads();
    s_val[tid] = p * s_sum;
    __syncthreads();

    // 3. Parallel Top-K selection (K=8 iterations, 256 threads)
    if (tid == 0) s_topk_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float pv = s_val[tid];
        int pi = tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_down(pv, off, 32);
            int oi = __shfl_down(pi, off, 32);
            if (ov > pv || (ov == pv && oi < pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) { s_wmax[wave] = pv; s_widx[wave] = pi; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wmax[0];
            int bi = s_widx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wmax[w] > bv || (s_wmax[w] == bv && s_widx[w] < bi)) {
                    bv = s_wmax[w]; bi = s_widx[w];
                }
            }
            out_idx[k] = bi;
            out_w[k] = bv;
            s_topk_sum += bv;
            s_val[bi] = -1.0f;
        }
        __syncthreads();
    }
    if (norm_topk && tid < K) {
        out_w[tid] /= s_topk_sum;
    }
}

// =========================================================================
// 11. Fused MoE + SharedExpert*se_gate + HyperConnection Residual Inject (T=1)
//     out[c, h] = hyper_in[c, h] + (moe_out[h] + se_out[h] * se_gate[0]) * inj[c]
// =========================================================================
extern "C" __global__ void hc_residual_inject_moe_bf16(
    const unsigned short* __restrict__ hyper_in,
    const unsigned short* __restrict__ moe_out,
    const unsigned short* __restrict__ se_out,
    const float* __restrict__ se_gate,
    const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ out,
    int hc_count, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hc_count * H;
    if (idx >= total) return;
    int c = idx / H;
    int h = idx % H;
    float comb = bf16_to_f32(moe_out[h]) + bf16_to_f32(se_out[h]) * se_gate[0];
    float v = bf16_to_f32(hyper_in[idx]) + comb * bf16_to_f32(inj[c]);
    out[idx] = f32_to_bf16(v);
}

// =========================================================================
// 12. Fused Attention Q/K RMSNorm (1+w) + Partial/Full RoPE (T=1)
//     Grid: (n_q_heads + n_kv_heads, 1, 1), Block: (head_dim, 1, 1) [256 threads]
//     qkv_buf layout: [q_h0(D), gate_h0(D), q_h1(D), gate_h1(D), ..., k_h0(D), ..., v_h0(D), ...]
// =========================================================================
extern "C" __global__ void attn_qkv_rmsnorm_rope_t1(
    const unsigned short* __restrict__ qkv_buf,
    const float* __restrict__ q_norm_w_p1,  // [head_dim] float32 (1 + weight)
    const float* __restrict__ k_norm_w_p1,  // [head_dim] float32 (1 + weight)
    const unsigned short* __restrict__ cos_row, // [rotary_dim] bf16
    const unsigned short* __restrict__ sin_row, // [rotary_dim] bf16
    unsigned short* __restrict__ q_out,     // [n_q_heads, head_dim] bf16
    unsigned short* __restrict__ k_out,     // [n_kv_heads, head_dim] bf16
    int n_q_heads, int n_kv_heads, int head_dim, int rotary_dim, float eps
) {
    int b = blockIdx.x;
    int d = threadIdx.x; // 0..head_dim-1 (256)
    int wave = d >> 5;
    int lane = d & 31;
    bool is_q = (b < n_q_heads);
    int q_total = n_q_heads * head_dim * 2;
    const unsigned short* src = is_q
        ? (qkv_buf + b * head_dim * 2)
        : (qkv_buf + q_total + (b - n_q_heads) * head_dim);
    const float* nw = is_q ? q_norm_w_p1 : k_norm_w_p1;
    unsigned short* dst = is_q
        ? (q_out + b * head_dim)
        : (k_out + (b - n_q_heads) * head_dim);

    float v = bf16_to_f32(src[d]);
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sq += __shfl_down(sq, off, 32);
    __shared__ float s_w[8];
    __shared__ float s_normed[256];
    if (lane == 0) s_w[wave] = sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (d == 0) {
        float tot = 0.0f;
        int n_waves = head_dim >> 5;
        for (int w = 0; w < n_waves; ++w) tot += s_w[w];
        s_rstd = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    float nv = bf16_to_f32(f32_to_bf16(v * s_rstd * nw[d]));
    s_normed[d] = nv;
    __syncthreads();

    if (d < rotary_dim) {
        int half_r = rotary_dim >> 1;
        float rot = (d < half_r) ? (-s_normed[d + half_r]) : s_normed[d - half_r];
        float c = bf16_to_f32(cos_row[d]);
        float s = bf16_to_f32(sin_row[d]);
        dst[d] = f32_to_bf16(nv * c + rot * s);
    } else {
        dst[d] = f32_to_bf16(nv);
    }
}

// =========================================================================
// 13. Fused Attention Output * Sigmoid(Gate) (T=1)
//     Reads out_h [n_q_heads, head_dim] and gate inside qkv_buf [h * 2 * D + D + d]
// =========================================================================
extern "C" __global__ void attn_out_sigmoid_gate_t1(
    const unsigned short* __restrict__ out_h,   // [n_q_heads * head_dim]
    const unsigned short* __restrict__ qkv_buf, // gate for head h is at h*2*D + D + d
    unsigned short* __restrict__ out_gated,     // [n_q_heads * head_dim]
    int n_q_heads, int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_q_heads * head_dim;
    if (idx >= total) return;
    int h = idx / head_dim;
    int d = idx % head_dim;
    float o = bf16_to_f32(out_h[idx]);
    float g = bf16_to_f32(qkv_buf[h * head_dim * 2 + head_dim + d]);
    float sg = 1.0f / (1.0f + __expf(-g));
    out_gated[idx] = f32_to_bf16(o * sg);
}

// =========================================================================
// 14. RDNA3 sudot4 Q4_G32_ASYM Device Helpers & High-Bandwidth Dense/Fused Kernels
//     Layout: qw (out_f, nc, 4) uint32 [1 uint4 / 32 weights]
//             sm (out_f, nc, 2) half   [packed half2_s(scale, min) / 32 weights]
//     Total: 20 bytes / 32 weights (5.0 bpw) -> 65-74 GB/s + 2.2x lower MSE!
// =========================================================================
struct __attribute__((aligned(4))) half2_s { half_t x, y; };

__device__ __forceinline__ int dot32_q4_sdot4(uint4 pw, const unsigned int* xq8) {
    int acc = 0;
    acc = __builtin_amdgcn_sudot4(false, (pw.x & 0x0F0F0F0Fu), true, xq8[0], acc, false);
    acc = __builtin_amdgcn_sudot4(false, ((pw.x >> 4) & 0x0F0F0F0Fu), true, xq8[1], acc, false);
    acc = __builtin_amdgcn_sudot4(false, (pw.y & 0x0F0F0F0Fu), true, xq8[2], acc, false);
    acc = __builtin_amdgcn_sudot4(false, ((pw.y >> 4) & 0x0F0F0F0Fu), true, xq8[3], acc, false);
    acc = __builtin_amdgcn_sudot4(false, (pw.z & 0x0F0F0F0Fu), true, xq8[4], acc, false);
    acc = __builtin_amdgcn_sudot4(false, ((pw.z >> 4) & 0x0F0F0F0Fu), true, xq8[5], acc, false);
    acc = __builtin_amdgcn_sudot4(false, (pw.w & 0x0F0F0F0Fu), true, xq8[6], acc, false);
    acc = __builtin_amdgcn_sudot4(false, ((pw.w >> 4) & 0x0F0F0F0Fu), true, xq8[7], acc, false);
    return acc;
}

__device__ __forceinline__ void dot32_q4_sdot4_t2(
    uint4 pw, const unsigned int* x0, const unsigned int* x1, int& d0, int& d1
) {
    unsigned int w0 = (pw.x & 0x0F0F0F0Fu);
    unsigned int w1 = ((pw.x >> 4) & 0x0F0F0F0Fu);
    unsigned int w2 = (pw.y & 0x0F0F0F0Fu);
    unsigned int w3 = ((pw.y >> 4) & 0x0F0F0F0Fu);
    unsigned int w4 = (pw.z & 0x0F0F0F0Fu);
    unsigned int w5 = ((pw.z >> 4) & 0x0F0F0F0Fu);
    unsigned int w6 = (pw.w & 0x0F0F0F0Fu);
    unsigned int w7 = ((pw.w >> 4) & 0x0F0F0F0Fu);
    int a0 = 0, a1 = 0;
    a0 = __builtin_amdgcn_sudot4(false, w0, true, x0[0], a0, false);
    a0 = __builtin_amdgcn_sudot4(false, w1, true, x0[1], a0, false);
    a0 = __builtin_amdgcn_sudot4(false, w2, true, x0[2], a0, false);
    a0 = __builtin_amdgcn_sudot4(false, w3, true, x0[3], a0, false);
    a0 = __builtin_amdgcn_sudot4(false, w4, true, x0[4], a0, false);
    a0 = __builtin_amdgcn_sudot4(false, w5, true, x0[5], a0, false);
    a0 = __builtin_amdgcn_sudot4(false, w6, true, x0[6], a0, false);
    a0 = __builtin_amdgcn_sudot4(false, w7, true, x0[7], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, w0, true, x1[0], a1, false);
    a1 = __builtin_amdgcn_sudot4(false, w1, true, x1[1], a1, false);
    a1 = __builtin_amdgcn_sudot4(false, w2, true, x1[2], a1, false);
    a1 = __builtin_amdgcn_sudot4(false, w3, true, x1[3], a1, false);
    a1 = __builtin_amdgcn_sudot4(false, w4, true, x1[4], a1, false);
    a1 = __builtin_amdgcn_sudot4(false, w5, true, x1[5], a1, false);
    a1 = __builtin_amdgcn_sudot4(false, w6, true, x1[6], a1, false);
    a1 = __builtin_amdgcn_sudot4(false, w7, true, x1[7], a1, false);
    d0 = a0;
    d1 = a1;
}

__device__ __forceinline__ void quantize_bf16_g32_smem(
    const unsigned short* x_row,
    int in_f,
    unsigned int* s_qx,
    float* s_csc,
    float* s_csum
) {
    int n_chunks = in_f >> 5;
    int ch_tid = threadIdx.x >> 3;
    int sub8 = threadIdx.x & 7;
    for (int c = ch_tid; c < n_chunks; c += 32) {
        int base = (c << 5) + (sub8 << 2);
        float v0 = bf16_to_f32(x_row[base + 0]);
        float v1 = bf16_to_f32(x_row[base + 1]);
        float v2 = bf16_to_f32(x_row[base + 2]);
        float v3 = bf16_to_f32(x_row[base + 3]);
        float lsum = v0 + v1 + v2 + v3;
        float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor(lmax, off, 8));
            lsum += __shfl_xor(lsum, off, 8);
        }
        float sc = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        if (sub8 == 0) { s_csc[c] = sc; s_csum[c] = lsum; }
        int q0 = (int)__builtin_rintf(v0 * inv_sc);
        int q1 = (int)__builtin_rintf(v1 * inv_sc);
        int q2 = (int)__builtin_rintf(v2 * inv_sc);
        int q3 = (int)__builtin_rintf(v3 * inv_sc);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        s_qx[(c << 3) + sub8] = ((unsigned int)(q0 & 0xFF))
                              | (((unsigned int)(q1 & 0xFF)) << 8)
                              | (((unsigned int)(q2 & 0xFF)) << 16)
                              | (((unsigned int)(q3 & 0xFF)) << 24);
    }
}

extern "C" __global__ void q4_g32_gemv_t1_v1(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx = (unsigned int*)smem_raw;
    float* s_csum = (float*)(smem_raw + in_f);
    float* s_csc  = s_csum + n_chunks;
    quantize_bf16_g32_smem(x_bf16, in_f, s_qx, s_csc, s_csum);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rpb = 256 / lanes;
    int row = blockIdx.x * rpb + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float acc = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d = dot32_q4_sdot4(pw, s_qx + (c << 3));
        float prod = (float)sm.x * s_csc[c];
        acc = __fmaf_rn((float)d, prod, acc);
        acc = __fmaf_rn((float)sm.y, s_csum[c], acc);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) acc += __shfl_down(acc, off, lanes);
    if (l == 0) out_bf16[row] = f32_to_bf16(acc);
}

extern "C" __global__ void q4_g32_gemv_t1_v2(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx = (unsigned int*)smem_raw;
    float* s_csum = (float*)(smem_raw + in_f);
    float* s_csc  = s_csum + n_chunks;
    quantize_bf16_g32_smem(x_bf16, in_f, s_qx, s_csc, s_csum);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int pairs_per_blk = 256 / lanes;
    int pair_idx = blockIdx.x * pairs_per_blk + (threadIdx.x / lanes);
    int row0 = pair_idx * 2;
    int row1 = row0 + 1;
    int l = threadIdx.x & (lanes - 1);
    if (row0 >= out_f) return;

    const uint4* r0_qw = qw_u4 + (unsigned long long)row0 * n_chunks;
    const half2_s* r0_sm = sm_h2 + (unsigned long long)row0 * n_chunks;
    const uint4* r1_qw = (row1 < out_f) ? (qw_u4 + (unsigned long long)row1 * n_chunks) : r0_qw;
    const half2_s* r1_sm = (row1 < out_f) ? (sm_h2 + (unsigned long long)row1 * n_chunks) : r0_sm;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq = s_qx + (c << 3);
        unsigned int xq_r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) xq_r[k] = xq[k];
        float xsc = s_csc[c];
        float xsm = s_csum[c];

        uint4 pw0 = r0_qw[c];
        half2_s sm0 = r0_sm[c];
        float prod0 = (float)sm0.x * xsc;
        acc0 = __fmaf_rn((float)dot32_q4_sdot4(pw0, xq_r), prod0, acc0);
        acc0 = __fmaf_rn((float)sm0.y, xsm, acc0);

        if (row1 < out_f) {
            uint4 pw1 = r1_qw[c];
            half2_s sm1 = r1_sm[c];
            float prod1 = (float)sm1.x * xsc;
            acc1 = __fmaf_rn((float)dot32_q4_sdot4(pw1, xq_r), prod1, acc1);
            acc1 = __fmaf_rn((float)sm1.y, xsm, acc1);
        }
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        acc0 += __shfl_down(acc0, off, lanes);
        acc1 += __shfl_down(acc1, off, lanes);
    }
    if (l == 0) {
        out_bf16[row0] = f32_to_bf16(acc0);
        if (row1 < out_f) out_bf16[row1] = f32_to_bf16(acc1);
    }
}

extern "C" __global__ void q4_sdot4_gemv_multiT(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int T, int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx = (unsigned int*)smem_raw;
    float* s_csum = (float*)(smem_raw + T * in_f);
    float* s_csc  = s_csum + T * n_chunks;

    for (int t = 0; t < T; ++t) {
        quantize_bf16_g32_smem(
            x_bf16 + t * in_f, in_f,
            s_qx + t * (in_f >> 2),
            s_csc + t * n_chunks,
            s_csum + t * n_chunks
        );
    }
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rows_per_block = 256 / lanes;
    int row = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        float wsc = (float)sm.x;
        float wmin = (float)sm.y;

        int d0 = dot32_q4_sdot4(pw, s_qx + (c << 3));
        a0 += (float)d0 * (wsc * s_csc[c]) + wmin * s_csum[c];
        if (T > 1) {
            int d1 = dot32_q4_sdot4(pw, s_qx + (in_f >> 2) + (c << 3));
            a1 += (float)d1 * (wsc * s_csc[n_chunks + c]) + wmin * s_csum[n_chunks + c];
        }
        if (T > 2) {
            int d2 = dot32_q4_sdot4(pw, s_qx + 2 * (in_f >> 2) + (c << 3));
            a2 += (float)d2 * (wsc * s_csc[2 * n_chunks + c]) + wmin * s_csum[2 * n_chunks + c];
        }
        if (T > 3) {
            int d3 = dot32_q4_sdot4(pw, s_qx + 3 * (in_f >> 2) + (c << 3));
            a3 += (float)d3 * (wsc * s_csc[3 * n_chunks + c]) + wmin * s_csum[3 * n_chunks + c];
        }
    }

    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        a0 += __shfl_down(a0, off, lanes);
        if (T > 1) a1 += __shfl_down(a1, off, lanes);
        if (T > 2) a2 += __shfl_down(a2, off, lanes);
        if (T > 3) a3 += __shfl_down(a3, off, lanes);
    }
    if (l == 0) {
        out_bf16[row] = f32_to_bf16(a0);
        if (T > 1) out_bf16[out_f + row] = f32_to_bf16(a1);
        if (T > 2) out_bf16[2 * out_f + row] = f32_to_bf16(a2);
        if (T > 3) out_bf16[3 * out_f + row] = f32_to_bf16(a3);
    }
}

// =========================================================================
// 15. Fused HC Q4_G32 Down + SiLU/Inj (T=1, 16-lane High-Reuse)
// =========================================================================
extern "C" __global__ void hc_q4_down_silu_inj_t1(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ normed_bf16,
    unsigned short* __restrict__ out_da,
    unsigned short* __restrict__ out_inj,
    int out_f, int in_f, int d_out, int hc_count, float inv_hc, int has_inj
) {
    int n_chunks = in_f >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx = (unsigned int*)smem_raw;
    float* s_csum = (float*)(smem_raw + in_f);
    float* s_csc  = s_csum + n_chunks;
    quantize_bf16_g32_smem(normed_bf16, in_f, s_qx, s_csc, s_csum);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rows_per_block = 256 / lanes;
    int row = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float acc = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d = dot32_q4_sdot4(pw, s_qx + (c << 3));
        float prod = (float)sm.x * s_csc[c];
        acc = __fmaf_rn((float)d, prod, acc);
        acc = __fmaf_rn((float)sm.y, s_csum[c], acc);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) acc += __shfl_down(acc, off, lanes);
    if (l == 0) {
        float s = acc * inv_hc;
        if (row < d_out) {
            out_da[row] = f32_to_bf16(s / (1.0f + __expf(-s)));
        } else if (has_inj && row < d_out + hc_count) {
            out_inj[row - d_out] = f32_to_bf16(2.0f / (1.0f + __expf(-s)));
        }
    }
}

// =========================================================================
// 16. Fused HC Q4_G32 Up + Sigmoid Mix (T=1, reg-cached xq for d_out==256)
// =========================================================================
extern "C" __global__ void hc_q4_up_sigmoid_mix_t1(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ da_bf16,
    const unsigned short* __restrict__ normed_bf16,
    unsigned short* __restrict__ out_mixed,
    int hc_count, int H, int d_out
) {
    int n_chunks = d_out >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx = (unsigned int*)smem_raw;
    float* s_csum = (float*)(smem_raw + d_out);
    float* s_csc  = s_csum + n_chunks;
    quantize_bf16_g32_smem(da_bf16, d_out, s_qx, s_csc, s_csum);
    __syncthreads();

    int lanes_per_col = (n_chunks >= 32) ? 16 : 8;
    int cols_per_block = 256 / lanes_per_col;
    int col_h = blockIdx.x * cols_per_block + (threadIdx.x / lanes_per_col);
    int l = threadIdx.x & (lanes_per_col - 1);
    if (col_h >= H) return;

    float mix_sum = 0.0f;
    if (n_chunks == 8) {
        const unsigned int* xq = s_qx + (l << 3);
        unsigned int xq_r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) xq_r[k] = xq[k];
        float xsc = s_csc[l];
        float xsm = s_csum[l];
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            uint4 pw = qw_u4[(unsigned long long)row * 8 + l];
            half2_s sm = sm_h2[(unsigned long long)row * 8 + l];
            int d = dot32_q4_sdot4(pw, xq_r);
            float acc = __fmaf_rn((float)d, (float)sm.x * xsc, (float)sm.y * xsm);
            acc += __shfl_down(acc, 4, 8);
            acc += __shfl_down(acc, 2, 8);
            acc += __shfl_down(acc, 1, 8);
            if (l == 0) {
                float sg = 1.0f / (1.0f + __expf(-acc));
                mix_sum += sg * bf16_to_f32(normed_bf16[row]);
            }
        }
    } else {
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
            const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
            float acc = 0.0f;
            for (int ch = l; ch < n_chunks; ch += lanes_per_col) {
                uint4 pw = r_qw[ch];
                half2_s sm = r_sm[ch];
                int d = dot32_q4_sdot4(pw, s_qx + (ch << 3));
                acc = __fmaf_rn((float)d, (float)sm.x * s_csc[ch], acc);
                acc = __fmaf_rn((float)sm.y, s_csum[ch], acc);
            }
            for (int off = lanes_per_col >> 1; off >= 1; off >>= 1) acc += __shfl_down(acc, off, lanes_per_col);
            if (l == 0) {
                float sg = 1.0f / (1.0f + __expf(-acc));
                mix_sum += sg * bf16_to_f32(normed_bf16[row]);
            }
        }
    }
    if (l == 0) out_mixed[col_h] = f32_to_bf16(mix_sum / (float)hc_count);
}

// =========================================================================
// 17. Fused Residual Inject + Next Group RMSNorm (T=1)
//     Grid: (hc_count, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void hc_residual_inject_rmsnorm_t1(
    const unsigned short* __restrict__ hyper_in,
    const unsigned short* __restrict__ blk_out,
    const unsigned short* __restrict__ inj,
    const unsigned short* __restrict__ next_norm_w,
    unsigned short* __restrict__ h_out,
    unsigned short* __restrict__ norm_out,
    int hc_count, int H, float eps
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int base = c * H;
    float inj_c = bf16_to_f32(inj[c]);
    float vals[16];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        float v = bf16_to_f32(hyper_in[base + i]) + bf16_to_f32(blk_out[i]) * inj_c;
        unsigned short v_bf = f32_to_bf16(v);
        h_out[base + i] = v_bf;
        float vf = bf16_to_f32(v_bf);
        vals[k] = vf;
        sum_sq += vf * vf;
    }
    int wave = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);
    __shared__ float wsum[8];
    if (lane == 0) wsum[wave] = sum_sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        s_rstd = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rstd = s_rstd;
    k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        norm_out[base + i] = f32_to_bf16(vals[k] * rstd * bf16_to_f32(next_norm_w[base + i]));
    }
}

// =========================================================================
// 18. Fused MoE + SharedExpert*se_gate + Residual Inject + Next RMSNorm (T=1)
//     Grid: (hc_count, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void hc_residual_inject_moe_rmsnorm_t1(
    const unsigned short* __restrict__ hyper_in,
    const unsigned short* __restrict__ moe_out,
    const unsigned short* __restrict__ se_out,
    const float* __restrict__ se_gate,
    const unsigned short* __restrict__ inj,
    const unsigned short* __restrict__ next_norm_w,
    unsigned short* __restrict__ h_out,
    unsigned short* __restrict__ norm_out,
    int hc_count, int H, float eps
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int base = c * H;
    float inj_c = bf16_to_f32(inj[c]);
    float sg = se_gate[0];
    float vals[16];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        float comb = bf16_to_f32(moe_out[i]) + bf16_to_f32(se_out[i]) * sg;
        float v = bf16_to_f32(hyper_in[base + i]) + comb * inj_c;
        unsigned short v_bf = f32_to_bf16(v);
        h_out[base + i] = v_bf;
        float vf = bf16_to_f32(v_bf);
        vals[k] = vf;
        sum_sq += vf * vf;
    }
    int wave = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);
    __shared__ float wsum[8];
    if (lane == 0) wsum[wave] = sum_sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        s_rstd = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rstd = s_rstd;
    k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        norm_out[base + i] = f32_to_bf16(vals[k] * rstd * bf16_to_f32(next_norm_w[base + i]));
    }
}

// =========================================================================
// 19. Fused SharedExpert Q4_G32 Gate + Up + SiLU*Up (T=1, 32-lane wave/row)
// =========================================================================
extern "C" __global__ void q4_sdot4_gate_up_silu_t1(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_act,
    int I, int H
) {
    int n_chunks = H >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx = (unsigned int*)smem_raw;
    float* s_csum = (float*)(smem_raw + H);
    float* s_csc  = s_csum + n_chunks;
    quantize_bf16_g32_smem(x_bf16, H, s_qx, s_csc, s_csum);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 32 : 8;
    int rows_per_block = 256 / lanes;
    int i = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (i >= I) return;

    const uint4* g_qw = qw_u4 + (unsigned long long)i * n_chunks;
    const half2_s* g_sm = sm_h2 + (unsigned long long)i * n_chunks;
    const uint4* u_qw = qw_u4 + (unsigned long long)(i + I) * n_chunks;
    const half2_s* u_sm = sm_h2 + (unsigned long long)(i + I) * n_chunks;

    float ag = 0.0f, au = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq = s_qx + (c << 3);
        unsigned int xq_r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) xq_r[k] = xq[k];
        float xsc = s_csc[c];
        float xcs = s_csum[c];

        uint4 pwg = g_qw[c];
        half2_s smg = g_sm[c];
        int dg = dot32_q4_sdot4(pwg, xq_r);
        ag = __fmaf_rn((float)dg, (float)smg.x * xsc, ag);
        ag = __fmaf_rn((float)smg.y, xcs, ag);

        uint4 pwu = u_qw[c];
        half2_s smu = u_sm[c];
        int du = dot32_q4_sdot4(pwu, xq_r);
        au = __fmaf_rn((float)du, (float)smu.x * xsc, au);
        au = __fmaf_rn((float)smu.y, xcs, au);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        ag += __shfl_down(ag, off, lanes);
        au += __shfl_down(au, off, lanes);
    }
    if (l == 0) {
        float sg = ag / (1.0f + __expf(-ag));
        out_act[i] = f32_to_bf16(sg * au);
    }
}

// =========================================================================
// 20. High-Occupancy INT8 GEMV for Small-M (e.g. Router 257x2048, T=1)
//     64 lanes/row (4 rows/block => 65 blocks on 12 CUs!)
// =========================================================================
extern "C" __global__ void int8_gemv_t1_small_m(
    const uint4* __restrict__ W,
    const float* __restrict__ row_scale,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int wave_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    extern __shared__ unsigned char smem_raw[];
    float* x_sc = (float*)smem_raw;
    unsigned int* x_q = (unsigned int*)(smem_raw + 16);
    __shared__ float wmax[8];

    float local_max = 0.0f;
    for (int i = threadIdx.x; i < in_f; i += 256) {
        float v = fabsf(bf16_to_f32(x_bf16[i]));
        if (v > local_max) local_max = v;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float o = __shfl_down(local_max, off, 32);
        if (o > local_max) local_max = o;
    }
    if (lane32 == 0) wmax[wave_id] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (wmax[w] > mx) mx = wmax[w];
        x_sc[0] = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
    }
    __syncthreads();
    float inv_sc = 1.0f / x_sc[0];
    int n_i32 = in_f >> 2;
    for (int g = threadIdx.x; g < n_i32; g += 256) {
        int b = g << 2;
        int q0 = (int)__builtin_rintf(bf16_to_f32(x_bf16[b + 0]) * inv_sc);
        int q1 = (int)__builtin_rintf(bf16_to_f32(x_bf16[b + 1]) * inv_sc);
        int q2 = (int)__builtin_rintf(bf16_to_f32(x_bf16[b + 2]) * inv_sc);
        int q3 = (int)__builtin_rintf(bf16_to_f32(x_bf16[b + 3]) * inv_sc);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        x_q[g] = ((unsigned int)(q0 & 0xFF))
               | (((unsigned int)(q1 & 0xFF)) << 8)
               | (((unsigned int)(q2 & 0xFF)) << 16)
               | (((unsigned int)(q3 & 0xFF)) << 24);
    }
    __syncthreads();

    int row_local = threadIdx.x >> 6;
    int sub_wave = (threadIdx.x >> 5) & 1;
    int l = threadIdx.x & 63;
    int row = blockIdx.x * 4 + row_local;

    int a = 0;
    if (row < out_f) {
        int n_vec = in_f >> 4;
        const uint4* w_row = W + (unsigned long long)row * n_vec;
        for (int v = l; v < n_vec; v += 64) {
            uint4 p = w_row[v];
            uint4 x0 = ((const uint4*)x_q)[v];
            a = __builtin_amdgcn_sudot4(true, p.x, true, x0.x, a, false);
            a = __builtin_amdgcn_sudot4(true, p.y, true, x0.y, a, false);
            a = __builtin_amdgcn_sudot4(true, p.z, true, x0.z, a, false);
            a = __builtin_amdgcn_sudot4(true, p.w, true, x0.w, a, false);
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) a += __shfl_down(a, off, 32);
    __shared__ int s_wred[4][2];
    if (lane32 == 0) s_wred[row_local][sub_wave] = a;
    __syncthreads();
    if (row < out_f && l == 0) {
        int tot = s_wred[row_local][0] + s_wred[row_local][1];
        out_bf16[row] = f32_to_bf16((float)tot * row_scale[row] * x_sc[0]);
    }
}

// =========================================================================
// 20b. Wave32 uint4 (8x bf16) Split-KV Helpers for hd == 256
// =========================================================================
__device__ __forceinline__ void unpack_u4_bf16(uint4 v, float out[8]) {
    out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
    out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
    out[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    out[5] = bf16_to_f32((unsigned short)(v.z >> 16));
    out[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    out[7] = bf16_to_f32((unsigned short)(v.w >> 16));
}

__device__ __forceinline__ void wave32_online_step_hd256(
    const float q_s[8], uint4 k_u4, uint4 v_u4, float lw,
    float& m, float& l, float acc[8]
) {
    float kv[8], vv[8];
    unpack_u4_bf16(k_u4, kv);
    float p = q_s[0] * kv[0] + q_s[1] * kv[1] + q_s[2] * kv[2] + q_s[3] * kv[3]
            + q_s[4] * kv[4] + q_s[5] * kv[5] + q_s[6] * kv[6] + q_s[7] * kv[7];
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) p += __shfl_xor(p, off, 32);
    float score = p + lw;
    float m_new = fmaxf(m, score);
    float alpha = __expf(m - m_new);
    float beta = __expf(score - m_new);
    l = l * alpha + beta;
    unpack_u4_bf16(v_u4, vv);
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + beta * vv[i];
    m = m_new;
}

__device__ __forceinline__ void wave32_merge_gate_hd256(
    int q_h, int d, int wave, int lane,
    float m, float l, const float acc[8],
    const unsigned short* __restrict__ qkv_buf,
    unsigned short* __restrict__ out_gated,
    float* s_m, float* s_l, float s_acc[8][256]
) {
    if (lane == 0) { s_m[wave] = m; s_l[wave] = l; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[wave][lane * 8 + i] = acc[i];
    __syncthreads();
    float m_tot = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f && s_m[w] > m_tot) m_tot = s_m[w];
    }
    float l_tot = 0.0f;
    float acc_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float lw = s_l[w];
        if (lw > 0.0f) {
            float sc = __expf(s_m[w] - m_tot);
            l_tot += lw * sc;
            acc_tot += s_acc[w][d] * sc;
        }
    }
    float out_d = (l_tot > 0.0f) ? (acc_tot / l_tot) : 0.0f;
    float gate_d = bf16_to_f32(qkv_buf[q_h * 512 + 256 + d]);
    out_gated[q_h * 256 + d] = f32_to_bf16(out_d / (1.0f + __expf(-gate_d)));
}

// =========================================================================
// 21. PHOTON Level-2 Hierarchical KV Routing Kernel (T=1, nkvh blocks x 256)
// =========================================================================
extern "C" __global__ void attn_photon_l2_route_t1(
    const unsigned short* __restrict__ q_rot,   // [nqh, hd] bf16
    const unsigned short* __restrict__ l2_k,    // [nkvh, cap_l2, a2, hd] bf16
    const float* __restrict__ l2_r,             // [nkvh, cap_l2, a2] fp32
    unsigned char* __restrict__ open_g_mask,    // [nkvh, mask_stride] uint8
    int kv_groups, int hd, int num_l2, int cap_l2, int a2, int k_open, int mask_stride,
    float scaling, float radius_gamma
) {
    int kv_h = blockIdx.x;
    int d = threadIdx.x;
    int wave = d >> 5;
    int lane = d & 31;

    __shared__ float s_w[8];
    __shared__ int s_wi[8];
    __shared__ float s_qng[16];
    __shared__ float s_scores[256];
    __shared__ float s_q[16][192];

    if (hd == 256 && kv_groups <= 16) {
        for (int g = wave; g < kv_groups; g += 8) {
            float qv[8];
            float sq = 0.0f;
            if (lane >= 8) {
                uint4 qu4 = ((const uint4*)(q_rot + (kv_h * kv_groups + g) * 256))[lane];
                unpack_u4_bf16(qu4, qv);
                int col_base = (lane - 8) * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_q[g][col_base + i] = qv[i] * scaling;
                    sq += qv[i] * qv[i];
                }
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sq += __shfl_down(sq, off, 32);
            if (lane == 0) s_qng[g] = sqrtf(sq) * radius_gamma;
        }
        if (d < num_l2) open_g_mask[(unsigned long long)kv_h * mask_stride + d] = 0;
        __syncthreads();

        for (int g2 = wave; g2 < num_l2; g2 += 8) {
            float best = -1e30f;
            for (int a = 0; a < a2; ++a) {
                unsigned long long base_idx = ((unsigned long long)(kv_h * cap_l2 + g2) * a2 + a);
                float kv[8];
                if (lane >= 8) {
                    uint4 ku4 = ((const uint4*)l2_k)[base_idx * 32 + lane];
                    unpack_u4_bf16(ku4, kv);
                }
                float rv = l2_r[base_idx];
                for (int g = 0; g < kv_groups; ++g) {
                    float p = 0.0f;
                    if (lane >= 8) {
                        int col_base = (lane - 8) * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) p += s_q[g][col_base + i] * kv[i];
                    }
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) p += __shfl_down(p, off, 32);
                    if (lane == 0) {
                        float sc = p + s_qng[g] * rv;
                        if (sc > best) best = sc;
                    }
                }
            }
            if (lane == 0) s_scores[g2] = best;
        }
        __syncthreads();
    } else {
        int nope_start = (hd > 64) ? 64 : 0;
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
                float kv = in_nope ? bf16_to_f32(l2_k[base_idx * hd + d]) : 0.0f;
                float rv = l2_r[base_idx];
                for (int g = 0; g < kv_groups; ++g) {
                    float p = (d < hd) ? (q_reg[g] * kv) : 0.0f;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) p += __shfl_down(p, off, 32);
                    if (lane == 0) s_w[wave] = p;
                    __syncthreads();
                    if (d == 0) {
                        float dot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
                        float sc = dot + s_qng[g] * rv;
                        if (sc > best) best = sc;
                    }
                    __syncthreads();
                }
            }
            if (d == 0) s_scores[g2] = best;
            __syncthreads();
        }

        if (d < num_l2) open_g_mask[(unsigned long long)kv_h * mask_stride + d] = 0;
        __syncthreads();
    }

    for (int k = 0; k < k_open; ++k) {
        float sv = (d < num_l2) ? s_scores[d] : -1e38f;
        int si = d;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_down(sv, off, 32);
            int oi = __shfl_down(si, off, 32);
            if (ov > sv || (ov == sv && oi < si)) { sv = ov; si = oi; }
        }
        if (lane == 0) { s_w[wave] = sv; s_wi[wave] = si; }
        __syncthreads();
        if (d == 0) {
            float bv = s_w[0];
            int bi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_w[w] > bv || (s_w[w] == bv && s_wi[w] < bi)) { bv = s_w[w]; bi = s_wi[w]; }
            }
            if (bi >= 0 && bi < num_l2) {
                open_g_mask[(unsigned long long)kv_h * mask_stride + bi] = 1;
                s_scores[bi] = -1e38f;
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// 22. Fused PHOTON GQA Decode + KV Append + Sigmoid Output Gate (T=1)
//     Grid: (nqh, 1, 1), Block: (256, 1, 1)
// =========================================================================
__device__ __forceinline__ void photon_online_step(
    float q_s, float k_val, float v_val, float lw,
    int d, int hd, int wave, int lane,
    float* s_w, float& s_dot,
    float& m, float& l, float& acc
) {
    float p = (d < hd) ? (q_s * k_val) : 0.0f;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) p += __shfl_down(p, off, 32);
    if (lane == 0) s_w[wave] = p;
    __syncthreads();
    if (d == 0) {
        s_dot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
    }
    __syncthreads();
    float score = s_dot + lw;
    float m_new = fmaxf(m, score);
    float alpha = __expf(m - m_new);
    float beta = __expf(score - m_new);
    l = l * alpha + beta;
    acc = acc * alpha + beta * v_val;
    m = m_new;
}

extern "C" __global__ void attn_photon_gqa_gate_t1(
    const unsigned short* __restrict__ q_rot,    // [nqh, hd] bf16
    const unsigned short* __restrict__ k_rot,    // [nkvh, hd] bf16
    const unsigned short* __restrict__ qkv_buf,  // gate + v_new
    unsigned short* __restrict__ exact_k,        // [nkvh, exact_cap, hd] bf16
    unsigned short* __restrict__ exact_v,        // [nkvh, exact_cap, hd] bf16
    float* __restrict__ exact_lw,                // [exact_cap] fp32
    const unsigned short* __restrict__ l1_kv,    // [nkvh, cap_l1, a1, 2*hd] bf16 or NULL
    const float* __restrict__ l1_meta,           // [nkvh, cap_l1, 2, a1] fp32 or NULL
    const unsigned short* __restrict__ l2_k,     // [nkvh, cap_l2, a2, hd] bf16 or NULL
    const unsigned short* __restrict__ l2_v,     // [nkvh, cap_l2, a2, hd] bf16 or NULL
    const float* __restrict__ l2_lw,             // [nkvh, cap_l2, a2] fp32 or NULL
    const unsigned char* __restrict__ open_g_mask, // [nkvh, mask_stride] uint8 or NULL
    unsigned short* __restrict__ out_gated,      // [nqh, hd] bf16
    int nqh, int nkvh, int hd, int exact_cap, int wpos,
    int num_l1, int cap_l1, int a1, int num_l2, int cap_l2, int a2,
    int l2_group_blocks, int tail_l1_start, int q_out, int k_out, int mask_stride,
    float scaling
) {
    int q_h = blockIdx.x;
    int kv_groups = nqh / nkvh;
    int kv_h = q_h / kv_groups;
    int d = threadIdx.x;
    int wave = d >> 5;
    int lane = d & 31;

    __shared__ float s_w[8];
    __shared__ float s_dot;
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];

    if (hd == 256) {
        uint4 qu4 = ((const uint4*)(q_rot + q_h * 256))[lane];
        float q_s[8];
        unpack_u4_bf16(qu4, q_s);
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_s[i] *= scaling;

        uint4 kn_u4 = make_uint4(0, 0, 0, 0), vn_u4 = make_uint4(0, 0, 0, 0);
        if (wpos >= 0) {
            kn_u4 = ((const uint4*)(k_rot + kv_h * 256))[lane];
            vn_u4 = ((const uint4*)(qkv_buf + q_out + k_out + kv_h * 256))[lane];
            if (wave == 0 && (q_h % kv_groups) == 0) {
                unsigned long long eidx = (unsigned long long)(kv_h * exact_cap + wpos) * 32 + lane;
                ((uint4*)exact_k)[eidx] = kn_u4;
                ((uint4*)exact_v)[eidx] = vn_u4;
            }
            if (q_h == 0 && d == 0) exact_lw[wpos] = 0.0f;
        }

        float m = -1e30f;
        float l = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int t = wave; t < exact_cap; t += 8) {
            if (t == wpos) {
                wave32_online_step_hd256(q_s, kn_u4, vn_u4, 0.0f, m, l, acc);
            } else {
                float lw = exact_lw[t];
                if (lw < -1e20f) continue;
                unsigned long long eidx = (unsigned long long)(kv_h * exact_cap + t) * 32 + lane;
                wave32_online_step_hd256(
                    q_s, ((const uint4*)exact_k)[eidx], ((const uint4*)exact_v)[eidx], lw, m, l, acc
                );
            }
        }

        int slot = 0;
        if (num_l2 > 0) {
            for (int g2 = 0; g2 < num_l2; ++g2) {
                unsigned char is_open = open_g_mask[(unsigned long long)kv_h * mask_stride + g2];
                if (!is_open) {
                    for (int a = 0; a < a2; ++a) {
                        if ((slot++ & 7) == wave) {
                            unsigned long long l2_base = (unsigned long long)(kv_h * cap_l2 + g2) * a2 + a;
                            unsigned long long l2_vec = l2_base * 32 + lane;
                            wave32_online_step_hd256(
                                q_s, ((const uint4*)l2_k)[l2_vec], ((const uint4*)l2_v)[l2_vec], l2_lw[l2_base], m, l, acc
                            );
                        }
                    }
                } else {
                    int b_start = g2 * l2_group_blocks;
                    int b_end = b_start + l2_group_blocks;
                    for (int b = b_start; b < b_end; ++b) {
                        for (int a = 0; a < a1; ++a) {
                            if ((slot++ & 7) == wave) {
                                unsigned long long kv_off = ((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 64;
                                unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                                wave32_online_step_hd256(
                                    q_s, ((const uint4*)l1_kv)[kv_off + lane], ((const uint4*)l1_kv)[kv_off + 32 + lane],
                                    l1_meta[meta_off], m, l, acc
                                );
                            }
                        }
                    }
                }
            }
        }

        if (tail_l1_start < num_l1) {
            for (int b = tail_l1_start; b < num_l1; ++b) {
                for (int a = 0; a < a1; ++a) {
                    if ((slot++ & 7) == wave) {
                        unsigned long long kv_off = ((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 64;
                        unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                        wave32_online_step_hd256(
                            q_s, ((const uint4*)l1_kv)[kv_off + lane], ((const uint4*)l1_kv)[kv_off + 32 + lane],
                            l1_meta[meta_off], m, l, acc
                        );
                    }
                }
            }
        }

        wave32_merge_gate_hd256(q_h, d, wave, lane, m, l, acc, qkv_buf, out_gated, s_m, s_l, s_acc);
        return;
    }

    float q_s = (d < hd) ? (bf16_to_f32(q_rot[q_h * hd + d]) * scaling) : 0.0f;
    unsigned short kn_bf = 0, vn_bf = 0;
    if (wpos >= 0 && d < hd) {
        kn_bf = k_rot[kv_h * hd + d];
        vn_bf = qkv_buf[q_out + k_out + kv_h * hd + d];
        if ((q_h % kv_groups) == 0) {
            unsigned long long eidx = ((unsigned long long)(kv_h * exact_cap + wpos) * hd + d);
            exact_k[eidx] = kn_bf;
            exact_v[eidx] = vn_bf;
        }
        if (q_h == 0 && d == 0) {
            exact_lw[wpos] = 0.0f;
        }
    }

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    // 1. Exact (Sink + Recent ring)
    for (int t = 0; t < exact_cap; ++t) {
        if (t == wpos) {
            photon_online_step(
                q_s, (d < hd) ? bf16_to_f32(kn_bf) : 0.0f, (d < hd) ? bf16_to_f32(vn_bf) : 0.0f, 0.0f,
                d, hd, wave, lane, s_w, s_dot, m, l, acc
            );
        } else {
            float lw = exact_lw[t];
            if (lw < -1e20f) continue;
            unsigned long long eidx = ((unsigned long long)(kv_h * exact_cap + t) * hd + d);
            float kval = (d < hd) ? bf16_to_f32(exact_k[eidx]) : 0.0f;
            float vval = (d < hd) ? bf16_to_f32(exact_v[eidx]) : 0.0f;
            photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
        }
    }

    // 2. Level 2 groups: closed -> attend L2 atoms; open -> descend into L1 atoms
    if (num_l2 > 0) {
        for (int g2 = 0; g2 < num_l2; ++g2) {
            unsigned char is_open = open_g_mask[(unsigned long long)kv_h * mask_stride + g2];
            if (!is_open) {
                for (int a = 0; a < a2; ++a) {
                    unsigned long long l2_base = (unsigned long long)(kv_h * cap_l2 + g2) * a2 + a;
                    float lw = l2_lw[l2_base];
                    float kval = (d < hd) ? bf16_to_f32(l2_k[l2_base * hd + d]) : 0.0f;
                    float vval = (d < hd) ? bf16_to_f32(l2_v[l2_base * hd + d]) : 0.0f;
                    photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
                }
            } else {
                int b_start = g2 * l2_group_blocks;
                int b_end = b_start + l2_group_blocks;
                for (int b = b_start; b < b_end; ++b) {
                    for (int a = 0; a < a1; ++a) {
                        unsigned long long kv_off = (((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 2 * hd);
                        unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                        float lw = l1_meta[meta_off];
                        float kval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + d]) : 0.0f;
                        float vval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + hd + d]) : 0.0f;
                        photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
                    }
                }
            }
        }
    }

    // 3. Tail L1 blocks (not yet rolled up into L2)
    if (tail_l1_start < num_l1) {
        for (int b = tail_l1_start; b < num_l1; ++b) {
            for (int a = 0; a < a1; ++a) {
                unsigned long long kv_off = (((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 2 * hd);
                unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                float lw = l1_meta[meta_off];
                float kval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + d]) : 0.0f;
                float vval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + hd + d]) : 0.0f;
                photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
            }
        }
    }

    if (d < hd) {
        float out_d = (l > 0.0f) ? (acc / l) : 0.0f;
        float gate_d = bf16_to_f32(qkv_buf[q_h * 2 * hd + hd + d]);
        out_gated[q_h * hd + d] = f32_to_bf16(out_d / (1.0f + __expf(-gate_d)));
    }
}

// =========================================================================
// 23. Fused Layer 1 PLE Gate + Norm + Dilated Conv1D + Residual Add (T=1)
//     Grid: (hc_count, 1, 1), Block: (256, 1, 1)
//     NOTE: Qwen4MoeTextRMSNorm weights passed as (1.0f + weight) in fp32!
// =========================================================================
extern "C" __global__ void ple_gate_conv_add_t1(
    const unsigned short* __restrict__ kv_buf,         // [hc_count*H + H] bf16
    unsigned short* __restrict__ h_cur,                // [hc_count*H] bf16 (in-place read+add)
    const float* __restrict__ norm_key_w_p1,           // [hc_count*H] fp32
    const float* __restrict__ norm_query_w_p1,         // [hc_count*H] fp32
    const float* __restrict__ norm_conv_w_p1,          // [hc_count*H] fp32
    unsigned short* __restrict__ conv_state,           // [hc_count*H, state_len] bf16 (updated)
    const unsigned short* __restrict__ conv_w,         // [hc_count*H, k_sz] bf16
    int hc_count, int H, int state_len, int k_sz, int dilation, float eps
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int base = c * H;
    int val_base = hc_count * H;

    float k_arr[8], q_arr[8], gv[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    int idx = 0;
    for (int i = tid; i < H; i += 256, ++idx) {
        float kv = bf16_to_f32(kv_buf[base + i]);
        float qv = bf16_to_f32(h_cur[base + i]);
        k_arr[idx] = kv;
        q_arr[idx] = qv;
        sq_k += kv * kv;
        sq_q += qv * qv;
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq_k += __shfl_down(sq_k, off, 32);
        sq_q += __shfl_down(sq_q, off, 32);
    }
    __shared__ float s_w1[8], s_w2[8];
    __shared__ float s_rk, s_rq, s_sg, s_rgv;
    if (lane == 0) { s_w1[wave] = sq_k; s_w2[wave] = sq_q; }
    __syncthreads();
    if (tid == 0) {
        float tk = 0.0f, tq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { tk += s_w1[w]; tq += s_w2[w]; }
        s_rk = rsqrtf(tk / (float)H + eps);
        s_rq = rsqrtf(tq / (float)H + eps);
    }
    __syncthreads();

    float rk = s_rk, rq = s_rq;
    float dot = 0.0f;
    idx = 0;
    for (int i = tid; i < H; i += 256, ++idx) {
        float kn = bf16_to_f32(f32_to_bf16(k_arr[idx] * rk * norm_key_w_p1[base + i]));
        float qn = bf16_to_f32(f32_to_bf16(q_arr[idx] * rq * norm_query_w_p1[base + i]));
        dot += kn * qn;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) dot += __shfl_down(dot, off, 32);
    if (lane == 0) s_w1[wave] = dot;
    __syncthreads();
    if (tid == 0) {
        float td = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) td += s_w1[w];
        float g = td * rsqrtf((float)H);
        g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
        s_sg = 1.0f / (1.0f + __expf(-g));
    }
    __syncthreads();

    float sg = s_sg;
    float sq_gv = 0.0f;
    idx = 0;
    for (int i = tid; i < H; i += 256, ++idx) {
        float gvi = bf16_to_f32(f32_to_bf16(sg * bf16_to_f32(kv_buf[val_base + i])));
        gv[idx] = gvi;
        sq_gv += gvi * gvi;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sq_gv += __shfl_down(sq_gv, off, 32);
    if (lane == 0) s_w1[wave] = sq_gv;
    __syncthreads();
    if (tid == 0) {
        float tgv = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tgv += s_w1[w];
        s_rgv = rsqrtf(tgv / (float)H + eps);
    }
    __syncthreads();

    float rgv = s_rgv;
    idx = 0;
    for (int i = tid; i < H; i += 256, ++idx) {
        int ch = base + i;
        unsigned short gvn_bf = f32_to_bf16(gv[idx] * rgv * norm_conv_w_p1[ch]);
        float gvn = bf16_to_f32(gvn_bf);
        unsigned short* st = conv_state + (unsigned long long)ch * state_len;
        const unsigned short* cw = conv_w + (unsigned long long)ch * k_sz;
        float acc = 0.0f;
        for (int j = 0; j < k_sz - 1; ++j) {
            int tap = state_len - (k_sz - 1 - j) * dilation;
            acc += bf16_to_f32(st[tap]) * bf16_to_f32(cw[j]);
        }
        acc += gvn * bf16_to_f32(cw[k_sz - 1]);
        for (int j = 0; j < state_len - 1; ++j) st[j] = st[j + 1];
        st[state_len - 1] = gvn_bf;
        float conv_out = bf16_to_f32(f32_to_bf16(acc / (1.0f + __expf(-acc))));
        h_cur[ch] = f32_to_bf16(q_arr[idx] + gv[idx] + conv_out);
    }
}

// =========================================================================
// 24. Zero-Copy Fused GDN Conv1D + L2Norm + Recurrence + GatedRMSNorm (T=1)
//     Reads directly from ws_gdn_in via offsets (zero split/contiguous!).
//     Grid: (num_k_heads, 1, 1), Block: (rep * v_dim, 1, 1)
// =========================================================================
__device__ __forceinline__ float gdn_conv1d_step_ch(
    unsigned short* conv_state,
    unsigned short xv_bf,
    const unsigned short* conv_w,
    const unsigned short* conv_b,
    int ch, int state_len, int k_sz, int apply_silu
) {
    unsigned short* st = conv_state + (unsigned long long)ch * state_len;
    float acc = 0.0f;
    int win_start = state_len + 1 - k_sz;
    for (int j = 0; j < k_sz; ++j) {
        int pos = win_start + j;
        float val = (pos < state_len) ? bf16_to_f32(st[pos]) : bf16_to_f32(xv_bf);
        acc += val * bf16_to_f32(conv_w[(unsigned long long)ch * k_sz + j]);
    }
    for (int j = 0; j < state_len - 1; ++j) st[j] = st[j + 1];
    st[state_len - 1] = xv_bf;
    if (conv_b != 0) acc += bf16_to_f32(conv_b[ch]);
    if (apply_silu) acc = acc / (1.0f + __expf(-acc));
    return bf16_to_f32(f32_to_bf16(acc));
}

extern "C" __global__ void gdn_conv1d_recurrence_gated_norm_t1(
    const unsigned short* __restrict__ gdn_in,   // [12352] bf16
    unsigned short* __restrict__ conv_state,     // [C_qkv, state_len] bf16
    const unsigned short* __restrict__ conv_w,   // [C_qkv, k_sz] bf16
    const unsigned short* __restrict__ conv_b,   // [C_qkv] bf16 or NULL
    const float* __restrict__ A_log,             // [num_v_heads] fp32
    const unsigned short* __restrict__ dt_bias,  // [num_v_heads] bf16
    const unsigned short* __restrict__ norm_w,   // [v_dim] bf16
    float* __restrict__ rec_state,               // [num_v_heads, k_dim, v_dim] fp32
    unsigned short* __restrict__ out_bf16,       // [num_v_heads * v_dim] bf16
    int num_k_heads, int num_v_heads, int k_dim, int v_dim,
    int state_len, int k_sz, int apply_silu,
    int z_off, int b_off, int a_off, float norm_eps, int use_sigmoid_gate
) {
    int hk = blockIdx.x;
    int rep = num_v_heads / num_k_heads;
    int sub = threadIdx.x / v_dim;
    int vi  = threadIdx.x % v_dim;
    int hv  = hk * rep + sub;
    int key_dim = num_k_heads * k_dim;
    int wave = vi >> 5;
    int lane = vi & 31;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_qk[8];
    __shared__ float q_inv_n, k_inv_n;
    __shared__ float s_obuf[8][4];
    __shared__ float s_orstd[8];

    // Step 1: conv1d for q, k (sub == 0 owns hk*k_dim + vi and key_dim + hk*k_dim + vi) + L2 normalize
    if (sub == 0) {
        int q_ch = hk * k_dim + vi;
        int k_ch = key_dim + q_ch;
        float qv = (vi < k_dim) ? gdn_conv1d_step_ch(conv_state, gdn_in[q_ch], conv_w, conv_b, q_ch, state_len, k_sz, apply_silu) : 0.0f;
        float kv = (vi < k_dim) ? gdn_conv1d_step_ch(conv_state, gdn_in[k_ch], conv_w, conv_b, k_ch, state_len, k_sz, apply_silu) : 0.0f;
        float qsq = qv * qv;
        float ksq = kv * kv;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            qsq += __shfl_down(qsq, off, 32);
            ksq += __shfl_down(ksq, off, 32);
        }
        if (lane == 0) { s_qk[wave] = qsq; s_qk[4 + wave] = ksq; }
        __syncthreads();
        if (vi == 0) {
            float qs = s_qk[0] + s_qk[1] + s_qk[2] + s_qk[3];
            float ks = s_qk[4] + s_qk[5] + s_qk[6] + s_qk[7];
            q_inv_n = rsqrtf(qs + 1e-6f) * rsqrtf((float)k_dim);
            k_inv_n = rsqrtf(ks + 1e-6f);
        }
        __syncthreads();
        if (vi < k_dim) {
            sq[vi] = qv * q_inv_n;
            sk[vi] = kv * k_inv_n;
        }
    } else {
        // Balance the 2 barriers on sub == 0 so all threads hit identical __syncthreads() count
        __syncthreads();
        __syncthreads();
    }

    // All threads (sub = 0..rep-1) compute their unique v channel conv1d!
    int v_ch = key_dim * 2 + hv * v_dim + vi;
    float v_in = gdn_conv1d_step_ch(conv_state, gdn_in[v_ch], conv_w, conv_b, v_ch, state_len, k_sz, apply_silu);
    __syncthreads();

    // Step 2: Recurrence + Gated RMSNorm independently per sub-head hv
    float neg_exp_A = -__expf(A_log[hv]);
    float dtb = bf16_to_f32(dt_bias[hv]);
    float av = bf16_to_f32(gdn_in[a_off + hv]) + dtb;
    float sp = (av > 20.0f) ? av : __logf(1.0f + __expf(av));
    float decay = __expf(neg_exp_A * sp);
    float bv = bf16_to_f32(gdn_in[b_off + hv]);
    float beta = 1.0f / (1.0f + __expf(-bv));

    float* st_h = rec_state + (unsigned long long)hv * k_dim * v_dim;
    float kv_mem = 0.0f;
    for (int ki = 0; ki < k_dim; ++ki) {
        kv_mem += sk[ki] * (st_h[ki * v_dim + vi] * decay);
    }
    float delta = (v_in - kv_mem) * beta;

    float out_v = 0.0f;
    for (int ki = 0; ki < k_dim; ++ki) {
        float s = st_h[ki * v_dim + vi] * decay + sk[ki] * delta;
        st_h[ki * v_dim + vi] = s;
        out_v += sq[ki] * s;
    }

    float osq = out_v * out_v;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) osq += __shfl_down(osq, off, 32);
    if (lane == 0) s_obuf[sub][wave] = osq;
    __syncthreads();
    if (vi == 0) {
        float ot = s_obuf[sub][0] + s_obuf[sub][1] + s_obuf[sub][2] + s_obuf[sub][3];
        s_orstd[sub] = rsqrtf(ot / (float)v_dim + norm_eps);
    }
    __syncthreads();

    float nw = bf16_to_f32(norm_w[vi]);
    float normed = bf16_to_f32(f32_to_bf16(out_v * s_orstd[sub])) * nw;
    float zv = bf16_to_f32(gdn_in[z_off + hv * v_dim + vi]);
    float sig_z = 1.0f / (1.0f + __expf(-zv));
    float gate_z = use_sigmoid_gate ? sig_z : (zv * sig_z);
    out_bf16[hv * v_dim + vi] = f32_to_bf16(normed * gate_z);
}

// =========================================================================
// 25. Stage 3 Fast T=2 Q4_G32 GEMV (V1 + V2 for out_f > 32768 lm_head)
//     Single weight read for T=2 (a0, a1); no T>2/T>3 branches!
// =========================================================================
extern "C" __global__ void q4_g32_gemv_t2_v1(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx0 = (unsigned int*)smem_raw;
    unsigned int* s_qx1 = s_qx0 + (in_f >> 2);
    float* s_csum0 = (float*)(smem_raw + 2 * in_f);
    float* s_csc0  = s_csum0 + n_chunks;
    float* s_csum1 = s_csc0 + n_chunks;
    float* s_csc1  = s_csum1 + n_chunks;

    quantize_bf16_g32_smem(x_bf16, in_f, s_qx0, s_csc0, s_csum0);
    quantize_bf16_g32_smem(x_bf16 + in_f, in_f, s_qx1, s_csc1, s_csum1);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rpb = 256 / lanes;
    int row = blockIdx.x * rpb + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d0, d1;
        dot32_q4_sdot4_t2(pw, s_qx0 + (c << 3), s_qx1 + (c << 3), d0, d1);
        float prod0 = (float)sm.x * s_csc0[c];
        float prod1 = (float)sm.x * s_csc1[c];
        a0 = __fmaf_rn((float)d0, prod0, a0);
        a0 = __fmaf_rn((float)sm.y, s_csum0[c], a0);
        a1 = __fmaf_rn((float)d1, prod1, a1);
        a1 = __fmaf_rn((float)sm.y, s_csum1[c], a1);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        a0 += __shfl_down(a0, off, lanes);
        a1 += __shfl_down(a1, off, lanes);
    }
    if (l == 0) {
        out_bf16[row] = f32_to_bf16(a0);
        out_bf16[out_f + row] = f32_to_bf16(a1);
    }
}

extern "C" __global__ void q4_g32_gemv_t2_v2(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx0 = (unsigned int*)smem_raw;
    unsigned int* s_qx1 = s_qx0 + (in_f >> 2);
    float* s_csum0 = (float*)(smem_raw + 2 * in_f);
    float* s_csc0  = s_csum0 + n_chunks;
    float* s_csum1 = s_csc0 + n_chunks;
    float* s_csc1  = s_csum1 + n_chunks;

    quantize_bf16_g32_smem(x_bf16, in_f, s_qx0, s_csc0, s_csum0);
    quantize_bf16_g32_smem(x_bf16 + in_f, in_f, s_qx1, s_csc1, s_csum1);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int pairs_per_blk = 256 / lanes;
    int pair_idx = blockIdx.x * pairs_per_blk + (threadIdx.x / lanes);
    int row0 = pair_idx * 2;
    int row1 = row0 + 1;
    int l = threadIdx.x & (lanes - 1);
    if (row0 >= out_f) return;

    const uint4* r0_qw = qw_u4 + (unsigned long long)row0 * n_chunks;
    const half2_s* r0_sm = sm_h2 + (unsigned long long)row0 * n_chunks;
    const uint4* r1_qw = (row1 < out_f) ? (qw_u4 + (unsigned long long)row1 * n_chunks) : r0_qw;
    const half2_s* r1_sm = (row1 < out_f) ? (sm_h2 + (unsigned long long)row1 * n_chunks) : r0_sm;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq0 = s_qx0 + (c << 3);
        const unsigned int* xq1 = s_qx1 + (c << 3);
        float xsc0 = s_csc0[c], xsm0 = s_csum0[c];
        float xsc1 = s_csc1[c], xsm1 = s_csum1[c];

        uint4 pw0 = r0_qw[c];
        half2_s sm0 = r0_sm[c];
        int d00, d10;
        dot32_q4_sdot4_t2(pw0, xq0, xq1, d00, d10);
        float p00 = (float)sm0.x * xsc0;
        float p10 = (float)sm0.x * xsc1;
        a00 = __fmaf_rn((float)d00, p00, a00);
        a00 = __fmaf_rn((float)sm0.y, xsm0, a00);
        a10 = __fmaf_rn((float)d10, p10, a10);
        a10 = __fmaf_rn((float)sm0.y, xsm1, a10);

        if (row1 < out_f) {
            uint4 pw1 = r1_qw[c];
            half2_s sm1 = r1_sm[c];
            int d01, d11;
            dot32_q4_sdot4_t2(pw1, xq0, xq1, d01, d11);
            float p01 = (float)sm1.x * xsc0;
            float p11 = (float)sm1.x * xsc1;
            a01 = __fmaf_rn((float)d01, p01, a01);
            a01 = __fmaf_rn((float)sm1.y, xsm0, a01);
            a11 = __fmaf_rn((float)d11, p11, a11);
            a11 = __fmaf_rn((float)sm1.y, xsm1, a11);
        }
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        a00 += __shfl_down(a00, off, lanes);
        a10 += __shfl_down(a10, off, lanes);
        a01 += __shfl_down(a01, off, lanes);
        a11 += __shfl_down(a11, off, lanes);
    }
    if (l == 0) {
        out_bf16[row0] = f32_to_bf16(a00);
        out_bf16[out_f + row0] = f32_to_bf16(a10);
        if (row1 < out_f) {
            out_bf16[row1] = f32_to_bf16(a01);
            out_bf16[out_f + row1] = f32_to_bf16(a11);
        }
    }
}

// =========================================================================
// 26. Stage 3 Fused HC Q4_G32 Down + SiLU/Inj (T=2, 16-lane High-Reuse)
// =========================================================================
extern "C" __global__ void hc_q4_down_silu_inj_t2(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ normed_bf16,
    unsigned short* __restrict__ out_da,
    unsigned short* __restrict__ out_inj,
    int out_f, int in_f, int d_out, int hc_count, float inv_hc, int has_inj
) {
    int n_chunks = in_f >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx0 = (unsigned int*)smem_raw;
    unsigned int* s_qx1 = s_qx0 + (in_f >> 2);
    float* s_csum0 = (float*)(smem_raw + 2 * in_f);
    float* s_csc0  = s_csum0 + n_chunks;
    float* s_csum1 = s_csc0 + n_chunks;
    float* s_csc1  = s_csum1 + n_chunks;
    quantize_bf16_g32_smem(normed_bf16, in_f, s_qx0, s_csc0, s_csum0);
    quantize_bf16_g32_smem(normed_bf16 + in_f, in_f, s_qx1, s_csc1, s_csum1);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rows_per_block = 256 / lanes;
    int row = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d0, d1;
        dot32_q4_sdot4_t2(pw, s_qx0 + (c << 3), s_qx1 + (c << 3), d0, d1);
        float p0 = (float)sm.x * s_csc0[c];
        float p1 = (float)sm.x * s_csc1[c];
        acc0 = __fmaf_rn((float)d0, p0, acc0);
        acc0 = __fmaf_rn((float)sm.y, s_csum0[c], acc0);
        acc1 = __fmaf_rn((float)d1, p1, acc1);
        acc1 = __fmaf_rn((float)sm.y, s_csum1[c], acc1);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        acc0 += __shfl_down(acc0, off, lanes);
        acc1 += __shfl_down(acc1, off, lanes);
    }
    if (l == 0) {
        float s0 = acc0 * inv_hc;
        float s1 = acc1 * inv_hc;
        if (row < d_out) {
            out_da[row] = f32_to_bf16(s0 / (1.0f + __expf(-s0)));
            out_da[d_out + row] = f32_to_bf16(s1 / (1.0f + __expf(-s1)));
        } else if (has_inj && row < d_out + hc_count) {
            int j = row - d_out;
            out_inj[j] = f32_to_bf16(2.0f / (1.0f + __expf(-s0)));
            out_inj[hc_count + j] = f32_to_bf16(2.0f / (1.0f + __expf(-s1)));
        }
    }
}

// =========================================================================
// 27. Stage 3 Fused HC Q4_G32 Up + Sigmoid Mix (T=2)
// =========================================================================
extern "C" __global__ void hc_q4_up_sigmoid_mix_t2(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ da_bf16,
    const unsigned short* __restrict__ normed_bf16,
    unsigned short* __restrict__ out_mixed,
    int hc_count, int H, int d_out
) {
    int n_chunks = d_out >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx0 = (unsigned int*)smem_raw;
    unsigned int* s_qx1 = s_qx0 + (d_out >> 2);
    float* s_csum0 = (float*)(smem_raw + 2 * d_out);
    float* s_csc0  = s_csum0 + n_chunks;
    float* s_csum1 = s_csc0 + n_chunks;
    float* s_csc1  = s_csum1 + n_chunks;
    quantize_bf16_g32_smem(da_bf16, d_out, s_qx0, s_csc0, s_csum0);
    quantize_bf16_g32_smem(da_bf16 + d_out, d_out, s_qx1, s_csc1, s_csum1);
    __syncthreads();

    int lanes_per_col = (n_chunks >= 32) ? 16 : 8;
    int cols_per_block = 256 / lanes_per_col;
    int col_h = blockIdx.x * cols_per_block + (threadIdx.x / lanes_per_col);
    int l = threadIdx.x & (lanes_per_col - 1);
    if (col_h >= H) return;

    int hc_H = hc_count * H;
    float mix0 = 0.0f, mix1 = 0.0f;
    if (n_chunks == 8) {
        const unsigned int* xq0 = s_qx0 + (l << 3);
        const unsigned int* xq1 = s_qx1 + (l << 3);
        float xsc0 = s_csc0[l], xsm0 = s_csum0[l];
        float xsc1 = s_csc1[l], xsm1 = s_csum1[l];
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            uint4 pw = qw_u4[(unsigned long long)row * 8 + l];
            half2_s sm = sm_h2[(unsigned long long)row * 8 + l];
            int d0, d1;
            dot32_q4_sdot4_t2(pw, xq0, xq1, d0, d1);
            float a0 = __fmaf_rn((float)d0, (float)sm.x * xsc0, (float)sm.y * xsm0);
            float a1 = __fmaf_rn((float)d1, (float)sm.x * xsc1, (float)sm.y * xsm1);
            a0 += __shfl_down(a0, 4, 8); a0 += __shfl_down(a0, 2, 8); a0 += __shfl_down(a0, 1, 8);
            a1 += __shfl_down(a1, 4, 8); a1 += __shfl_down(a1, 2, 8); a1 += __shfl_down(a1, 1, 8);
            if (l == 0) {
                float sg0 = 1.0f / (1.0f + __expf(-a0));
                float sg1 = 1.0f / (1.0f + __expf(-a1));
                mix0 += sg0 * bf16_to_f32(normed_bf16[row]);
                mix1 += sg1 * bf16_to_f32(normed_bf16[hc_H + row]);
            }
        }
    } else {
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
            const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
            float a0 = 0.0f, a1 = 0.0f;
            for (int ch = l; ch < n_chunks; ch += lanes_per_col) {
                uint4 pw = r_qw[ch];
                half2_s sm = r_sm[ch];
                int d0, d1;
                dot32_q4_sdot4_t2(pw, s_qx0 + (ch << 3), s_qx1 + (ch << 3), d0, d1);
                float wsc = (float)sm.x, wmin = (float)sm.y;
                a0 = __fmaf_rn((float)d0, wsc * s_csc0[ch], a0);
                a0 = __fmaf_rn(wmin, s_csum0[ch], a0);
                a1 = __fmaf_rn((float)d1, wsc * s_csc1[ch], a1);
                a1 = __fmaf_rn(wmin, s_csum1[ch], a1);
            }
            for (int off = lanes_per_col >> 1; off >= 1; off >>= 1) {
                a0 += __shfl_down(a0, off, lanes_per_col);
                a1 += __shfl_down(a1, off, lanes_per_col);
            }
            if (l == 0) {
                float sg0 = 1.0f / (1.0f + __expf(-a0));
                float sg1 = 1.0f / (1.0f + __expf(-a1));
                mix0 += sg0 * bf16_to_f32(normed_bf16[row]);
                mix1 += sg1 * bf16_to_f32(normed_bf16[hc_H + row]);
            }
        }
    }
    if (l == 0) {
        out_mixed[col_h] = f32_to_bf16(mix0 / (float)hc_count);
        out_mixed[H + col_h] = f32_to_bf16(mix1 / (float)hc_count);
    }
}

// =========================================================================
// 28. Stage 3 Fused SharedExpert Q4_G32 Gate + Up + SiLU*Up (T=2)
// =========================================================================
extern "C" __global__ void q4_sdot4_gate_up_silu_t2(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_act,
    int I, int H
) {
    int n_chunks = H >> 5;
    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_qx0 = (unsigned int*)smem_raw;
    unsigned int* s_qx1 = s_qx0 + (H >> 2);
    float* s_csum0 = (float*)(smem_raw + 2 * H);
    float* s_csc0  = s_csum0 + n_chunks;
    float* s_csum1 = s_csc0 + n_chunks;
    float* s_csc1  = s_csum1 + n_chunks;
    quantize_bf16_g32_smem(x_bf16, H, s_qx0, s_csc0, s_csum0);
    quantize_bf16_g32_smem(x_bf16 + H, H, s_qx1, s_csc1, s_csum1);
    __syncthreads();

    int lanes = (n_chunks >= 32) ? 32 : 8;
    int rows_per_block = 256 / lanes;
    int i = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (i >= I) return;

    const uint4* g_qw = qw_u4 + (unsigned long long)i * n_chunks;
    const half2_s* g_sm = sm_h2 + (unsigned long long)i * n_chunks;
    const uint4* u_qw = qw_u4 + (unsigned long long)(i + I) * n_chunks;
    const half2_s* u_sm = sm_h2 + (unsigned long long)(i + I) * n_chunks;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq0 = s_qx0 + (c << 3);
        const unsigned int* xq1 = s_qx1 + (c << 3);
        float xsc0 = s_csc0[c], xcs0 = s_csum0[c];
        float xsc1 = s_csc1[c], xcs1 = s_csum1[c];

        uint4 pwg = g_qw[c];
        half2_s smg = g_sm[c];
        int dg0, dg1;
        dot32_q4_sdot4_t2(pwg, xq0, xq1, dg0, dg1);
        ag0 = __fmaf_rn((float)dg0, (float)smg.x * xsc0, ag0);
        ag0 = __fmaf_rn((float)smg.y, xcs0, ag0);
        ag1 = __fmaf_rn((float)dg1, (float)smg.x * xsc1, ag1);
        ag1 = __fmaf_rn((float)smg.y, xcs1, ag1);

        uint4 pwu = u_qw[c];
        half2_s smu = u_sm[c];
        int du0, du1;
        dot32_q4_sdot4_t2(pwu, xq0, xq1, du0, du1);
        au0 = __fmaf_rn((float)du0, (float)smu.x * xsc0, au0);
        au0 = __fmaf_rn((float)smu.y, xcs0, au0);
        au1 = __fmaf_rn((float)du1, (float)smu.x * xsc1, au1);
        au1 = __fmaf_rn((float)smu.y, xcs1, au1);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        ag0 += __shfl_down(ag0, off, lanes);
        au0 += __shfl_down(au0, off, lanes);
        ag1 += __shfl_down(ag1, off, lanes);
        au1 += __shfl_down(au1, off, lanes);
    }
    if (l == 0) {
        float sg0 = ag0 / (1.0f + __expf(-ag0));
        float sg1 = ag1 / (1.0f + __expf(-ag1));
        out_act[i] = f32_to_bf16(sg0 * au0);
        out_act[I + i] = f32_to_bf16(sg1 * au1);
    }
}

// =========================================================================
// 29. High-Occupancy Small-M INT8 GEMV (T=2..4, 64 lanes/row)
// =========================================================================
extern "C" __global__ void int8_gemv_small_m_multiT(
    const uint4* __restrict__ W,
    const float* __restrict__ row_scale,
    const unsigned short* __restrict__ x_bf16,
    unsigned short* __restrict__ out_bf16,
    int T, int out_f, int in_f
) {
    int wave_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    extern __shared__ unsigned char smem_raw[];
    float* x_sc = (float*)smem_raw;
    unsigned int* x_q = (unsigned int*)(smem_raw + 16);
    __shared__ float wmax[8];

    int n_i32 = in_f >> 2;
    for (int t = 0; t < T; ++t) {
        const unsigned short* xt = x_bf16 + t * in_f;
        float local_max = 0.0f;
        for (int i = threadIdx.x; i < in_f; i += 256) {
            float v = fabsf(bf16_to_f32(xt[i]));
            if (v > local_max) local_max = v;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float o = __shfl_down(local_max, off, 32);
            if (o > local_max) local_max = o;
        }
        if (lane32 == 0) wmax[wave_id] = local_max;
        __syncthreads();
        if (threadIdx.x == 0) {
            float mx = wmax[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) if (wmax[w] > mx) mx = wmax[w];
            x_sc[t] = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
        }
        __syncthreads();
        float inv_sc = 1.0f / x_sc[t];
        unsigned int* x_qt = x_q + t * n_i32;
        for (int g = threadIdx.x; g < n_i32; g += 256) {
            int b = g << 2;
            int q0 = (int)__builtin_rintf(bf16_to_f32(xt[b + 0]) * inv_sc);
            int q1 = (int)__builtin_rintf(bf16_to_f32(xt[b + 1]) * inv_sc);
            int q2 = (int)__builtin_rintf(bf16_to_f32(xt[b + 2]) * inv_sc);
            int q3 = (int)__builtin_rintf(bf16_to_f32(xt[b + 3]) * inv_sc);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
            q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
            x_qt[g] = ((unsigned int)(q0 & 0xFF))
                    | (((unsigned int)(q1 & 0xFF)) << 8)
                    | (((unsigned int)(q2 & 0xFF)) << 16)
                    | (((unsigned int)(q3 & 0xFF)) << 24);
        }
    }
    __syncthreads();

    int row_local = threadIdx.x >> 6;
    int sub_wave = (threadIdx.x >> 5) & 1;
    int l = threadIdx.x & 63;
    int row = blockIdx.x * 4 + row_local;

    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (row < out_f) {
        int n_vec = in_f >> 4;
        const uint4* w_row = W + (unsigned long long)row * n_vec;
        const uint4* xq0 = (const uint4*)x_q;
        for (int v = l; v < n_vec; v += 64) {
            uint4 p = w_row[v];
            uint4 xv0 = xq0[v];
            a0 = __builtin_amdgcn_sudot4(true, p.x, true, xv0.x, a0, false);
            a0 = __builtin_amdgcn_sudot4(true, p.y, true, xv0.y, a0, false);
            a0 = __builtin_amdgcn_sudot4(true, p.z, true, xv0.z, a0, false);
            a0 = __builtin_amdgcn_sudot4(true, p.w, true, xv0.w, a0, false);
            if (T > 1) {
                uint4 xv1 = xq0[n_vec + v];
                a1 = __builtin_amdgcn_sudot4(true, p.x, true, xv1.x, a1, false);
                a1 = __builtin_amdgcn_sudot4(true, p.y, true, xv1.y, a1, false);
                a1 = __builtin_amdgcn_sudot4(true, p.z, true, xv1.z, a1, false);
                a1 = __builtin_amdgcn_sudot4(true, p.w, true, xv1.w, a1, false);
            }
            if (T > 2) {
                uint4 xv2 = xq0[2 * n_vec + v];
                a2 = __builtin_amdgcn_sudot4(true, p.x, true, xv2.x, a2, false);
                a2 = __builtin_amdgcn_sudot4(true, p.y, true, xv2.y, a2, false);
                a2 = __builtin_amdgcn_sudot4(true, p.z, true, xv2.z, a2, false);
                a2 = __builtin_amdgcn_sudot4(true, p.w, true, xv2.w, a2, false);
            }
            if (T > 3) {
                uint4 xv3 = xq0[3 * n_vec + v];
                a3 = __builtin_amdgcn_sudot4(true, p.x, true, xv3.x, a3, false);
                a3 = __builtin_amdgcn_sudot4(true, p.y, true, xv3.y, a3, false);
                a3 = __builtin_amdgcn_sudot4(true, p.z, true, xv3.z, a3, false);
                a3 = __builtin_amdgcn_sudot4(true, p.w, true, xv3.w, a3, false);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        a0 += __shfl_down(a0, off, 32);
        if (T > 1) a1 += __shfl_down(a1, off, 32);
        if (T > 2) a2 += __shfl_down(a2, off, 32);
        if (T > 3) a3 += __shfl_down(a3, off, 32);
    }
    __shared__ int s_w0[4][2], s_w1[4][2], s_w2[4][2], s_w3[4][2];
    if (lane32 == 0) {
        s_w0[row_local][sub_wave] = a0;
        if (T > 1) s_w1[row_local][sub_wave] = a1;
        if (T > 2) s_w2[row_local][sub_wave] = a2;
        if (T > 3) s_w3[row_local][sub_wave] = a3;
    }
    __syncthreads();
    if (row < out_f && l == 0) {
        float rsc = row_scale[row];
        out_bf16[row] = f32_to_bf16((float)(s_w0[row_local][0] + s_w0[row_local][1]) * rsc * x_sc[0]);
        if (T > 1) out_bf16[out_f + row] = f32_to_bf16((float)(s_w1[row_local][0] + s_w1[row_local][1]) * rsc * x_sc[1]);
        if (T > 2) out_bf16[2 * out_f + row] = f32_to_bf16((float)(s_w2[row_local][0] + s_w2[row_local][1]) * rsc * x_sc[2]);
        if (T > 3) out_bf16[3 * out_f + row] = f32_to_bf16((float)(s_w3[row_local][0] + s_w3[row_local][1]) * rsc * x_sc[3]);
    }
}

// =========================================================================
// 30. Multi-T Router Softmax + TopK + SE Gate (Grid: (1, T, 1))
// =========================================================================
extern "C" __global__ void router_softmax_topk_se_gate_multiT(
    const unsigned short* __restrict__ router_all, // [T, E + 1] bf16
    int* __restrict__ out_idx,                     // [T, K] int32
    float* __restrict__ out_w,                     // [T, K] float32
    float* __restrict__ out_se_gate,               // [T] float32
    int E, int K, int norm_topk
) {
    int t = blockIdx.y;
    const unsigned short* r_t = router_all + (unsigned long long)t * (E + 1);
    int* idx_t = out_idx + t * K;
    float* w_t = out_w + t * K;

    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_val[256];
    __shared__ float s_wmax[8];
    __shared__ int   s_widx[8];
    __shared__ float s_sum;
    __shared__ float s_topk_sum;

    float v = (tid < E) ? bf16_to_f32(r_t[tid]) : -1e30f;
    float mx = v;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float o = __shfl_down(mx, off, 32);
        if (o > mx) mx = o;
    }
    if (lane == 0) s_wmax[wave] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = s_wmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) if (s_wmax[w] > m) m = s_wmax[w];
        s_wmax[0] = m;
    }
    __syncthreads();
    float gmax = s_wmax[0];

    float p = (tid < E) ? __expf(v - gmax) : 0.0f;
    float sm = p;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sm += __shfl_down(sm, off, 32);
    if (lane == 0) s_wmax[wave] = sm;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wmax[w];
        s_sum = 1.0f / tot;
        float sg = bf16_to_f32(r_t[E]);
        out_se_gate[t] = 1.0f / (1.0f + __expf(-sg));
    }
    __syncthreads();
    s_val[tid] = p * s_sum;
    __syncthreads();

    if (tid == 0) s_topk_sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float pv = s_val[tid];
        int pi = tid;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_down(pv, off, 32);
            int oi = __shfl_down(pi, off, 32);
            if (ov > pv || (ov == pv && oi < pi)) { pv = ov; pi = oi; }
        }
        if (lane == 0) { s_wmax[wave] = pv; s_widx[wave] = pi; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_wmax[0];
            int bi = s_widx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wmax[w] > bv || (s_wmax[w] == bv && s_widx[w] < bi)) {
                    bv = s_wmax[w]; bi = s_widx[w];
                }
            }
            idx_t[k] = bi;
            w_t[k] = bv;
            s_topk_sum += bv;
            s_val[bi] = -1.0f;
        }
        __syncthreads();
    }
    if (norm_topk && tid < K) {
        w_t[tid] /= s_topk_sum;
    }
}

// Fused T=2 Router Softmax + TopK + SE Gate + Expert Dedup (eliminates moe_dedup_t2 launch)
extern "C" __global__ void router_softmax_topk_se_gate_t2_dedup(
    const unsigned short* __restrict__ router_all, // [2, E + 1] bf16
    int* __restrict__ out_idx,                     // [2, K] int32
    float* __restrict__ out_w,                     // [2, K] float32
    float* __restrict__ out_se_gate,               // [2] float32
    int* __restrict__ uniq_slots,
    int* __restrict__ uniq_c0,
    int* __restrict__ uniq_c1,
    int* __restrict__ n_uniq,
    int E, int K, int norm_topk
) {
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_val[256];
    __shared__ float s_wmax[8];
    __shared__ int   s_widx[8];
    __shared__ float s_sum;
    __shared__ float s_topk_sum;
    __shared__ int   s_slots[32];

    for (int t = 0; t < 2; ++t) {
        const unsigned short* r_t = router_all + (unsigned long long)t * (E + 1);
        int* idx_t = out_idx + t * K;
        float* w_t = out_w + t * K;

        float v = (tid < E) ? bf16_to_f32(r_t[tid]) : -1e30f;
        float mx = v;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float o = __shfl_down(mx, off, 32);
            if (o > mx) mx = o;
        }
        if (lane == 0) s_wmax[wave] = mx;
        __syncthreads();
        if (tid == 0) {
            float m = s_wmax[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) if (s_wmax[w] > m) m = s_wmax[w];
            s_wmax[0] = m;
        }
        __syncthreads();
        float gmax = s_wmax[0];

        float p = (tid < E) ? __expf(v - gmax) : 0.0f;
        float sm = p;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sm += __shfl_down(sm, off, 32);
        if (lane == 0) s_wmax[wave] = sm;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wmax[w];
            s_sum = 1.0f / tot;
            float sg = bf16_to_f32(r_t[E]);
            out_se_gate[t] = 1.0f / (1.0f + __expf(-sg));
        }
        __syncthreads();
        s_val[tid] = p * s_sum;
        __syncthreads();

        if (tid == 0) s_topk_sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float pv = s_val[tid];
            int pi = tid;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_down(pv, off, 32);
                int oi = __shfl_down(pi, off, 32);
                if (ov > pv || (ov == pv && oi < pi)) { pv = ov; pi = oi; }
            }
            if (lane == 0) { s_wmax[wave] = pv; s_widx[wave] = pi; }
            __syncthreads();
            if (tid == 0) {
                float bv = s_wmax[0];
                int bi = s_widx[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) {
                    if (s_wmax[w] > bv || (s_wmax[w] == bv && s_widx[w] < bi)) {
                        bv = s_wmax[w]; bi = s_widx[w];
                    }
                }
                idx_t[k] = bi;
                s_slots[t * K + k] = bi;
                w_t[k] = bv;
                s_topk_sum += bv;
                s_val[bi] = -1.0f;
            }
            __syncthreads();
        }
        if (norm_topk && tid < K) {
            w_t[tid] /= s_topk_sum;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int nu = 0;
        for (int k = 0; k < K; ++k) {
            int s = s_slots[k];
            int found = -1;
            for (int j = 0; j < nu; ++j) {
                if (uniq_slots[j] == s && uniq_c0[j] < 0) { found = j; break; }
            }
            if (found >= 0) {
                uniq_c0[found] = k;
            } else {
                uniq_slots[nu] = s;
                uniq_c0[nu] = k;
                uniq_c1[nu] = -1;
                ++nu;
            }
        }
        for (int k = 0; k < K; ++k) {
            int s = s_slots[K + k];
            int found = -1;
            for (int j = 0; j < nu; ++j) {
                if (uniq_slots[j] == s && uniq_c1[j] < 0) { found = j; break; }
            }
            if (found >= 0) {
                uniq_c1[found] = K + k;
            } else {
                uniq_slots[nu] = s;
                uniq_c0[nu] = -1;
                uniq_c1[nu] = K + k;
                ++nu;
            }
        }
        n_uniq[0] = nu;
    }
}

// =========================================================================
// 31. Multi-T Fused Residual Inject + Next Group RMSNorm (Grid: (hc_count, T, 1))
// =========================================================================
extern "C" __global__ void hc_residual_inject_rmsnorm_multiT(
    const unsigned short* __restrict__ hyper_in,
    const unsigned short* __restrict__ blk_out,
    const unsigned short* __restrict__ inj,
    const unsigned short* __restrict__ next_norm_w,
    unsigned short* __restrict__ h_out,
    unsigned short* __restrict__ norm_out,
    int hc_count, int H, float eps
) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int hc_H = hc_count * H;
    int base = t * hc_H + c * H;
    int blk_base = t * H;
    float inj_c = bf16_to_f32(inj[t * hc_count + c]);
    float vals[16];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        float v = bf16_to_f32(hyper_in[base + i]) + bf16_to_f32(blk_out[blk_base + i]) * inj_c;
        unsigned short v_bf = f32_to_bf16(v);
        h_out[base + i] = v_bf;
        float vf = bf16_to_f32(v_bf);
        vals[k] = vf;
        sum_sq += vf * vf;
    }
    int wave = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);
    __shared__ float wsum[8];
    if (lane == 0) wsum[wave] = sum_sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        s_rstd = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rstd = s_rstd;
    int nw_base = c * H;
    k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        norm_out[base + i] = f32_to_bf16(vals[k] * rstd * bf16_to_f32(next_norm_w[nw_base + i]));
    }
}

// =========================================================================
// 32. Multi-T Fused MoE + SharedExpert*se_gate + Inject + Next RMSNorm
// =========================================================================
extern "C" __global__ void hc_residual_inject_moe_rmsnorm_multiT(
    const unsigned short* __restrict__ hyper_in,
    const unsigned short* __restrict__ moe_out,
    const unsigned short* __restrict__ se_out,
    const float* __restrict__ se_gate,
    const unsigned short* __restrict__ inj,
    const unsigned short* __restrict__ next_norm_w,
    unsigned short* __restrict__ h_out,
    unsigned short* __restrict__ norm_out,
    int hc_count, int H, float eps
) {
    int c = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int hc_H = hc_count * H;
    int base = t * hc_H + c * H;
    int tok_base = t * H;
    float inj_c = bf16_to_f32(inj[t * hc_count + c]);
    float sg = se_gate[t];
    float vals[16];
    float sum_sq = 0.0f;
    int k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        float comb = bf16_to_f32(moe_out[tok_base + i]) + bf16_to_f32(se_out[tok_base + i]) * sg;
        float v = bf16_to_f32(hyper_in[base + i]) + comb * inj_c;
        unsigned short v_bf = f32_to_bf16(v);
        h_out[base + i] = v_bf;
        float vf = bf16_to_f32(v_bf);
        vals[k] = vf;
        sum_sq += vf * vf;
    }
    int wave = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum_sq += __shfl_down(sum_sq, off, 32);
    __shared__ float wsum[8];
    if (lane == 0) wsum[wave] = sum_sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        s_rstd = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    float rstd = s_rstd;
    int nw_base = c * H;
    k = 0;
    for (int i = tid; i < H; i += 256, ++k) {
        norm_out[base + i] = f32_to_bf16(vals[k] * rstd * bf16_to_f32(next_norm_w[nw_base + i]));
    }
}

// =========================================================================
// 33. Multi-T Fused MoE + SharedExpert*se_gate + Residual Inject (no RMSNorm)
// =========================================================================
extern "C" __global__ void hc_residual_inject_moe_multiT(
    const unsigned short* __restrict__ hyper_in,
    const unsigned short* __restrict__ moe_out,
    const unsigned short* __restrict__ se_out,
    const float* __restrict__ se_gate,
    const unsigned short* __restrict__ inj,
    unsigned short* __restrict__ out,
    int hc_count, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int hc_H = hc_count * H;
    if (idx >= hc_H) return;
    int c = idx / H;
    int h = idx % H;
    float comb = bf16_to_f32(moe_out[t * H + h]) + bf16_to_f32(se_out[t * H + h]) * se_gate[t];
    float v = bf16_to_f32(hyper_in[t * hc_H + idx]) + comb * bf16_to_f32(inj[t * hc_count + c]);
    out[t * hc_H + idx] = f32_to_bf16(v);
}

// =========================================================================
// 34. Multi-T Fused Attention Q/K RMSNorm (1+w) + Partial/Full RoPE
//     Grid: (n_q_heads + n_kv_heads, T, 1), Block: (head_dim, 1, 1)
//     q_out layout: (T, n_q_heads, head_dim), k_out layout: (T, n_kv_heads, head_dim)
// =========================================================================
extern "C" __global__ void attn_qkv_rmsnorm_rope_multiT(
    const unsigned short* __restrict__ qkv_buf,   // [T, n_q_heads*2*D + 2*n_kv_heads*D]
    const float* __restrict__ q_norm_w_p1,        // [head_dim] float32
    const float* __restrict__ k_norm_w_p1,        // [head_dim] float32
    const unsigned short* __restrict__ cos_rows,  // [T, rotary_dim] bf16
    const unsigned short* __restrict__ sin_rows,  // [T, rotary_dim] bf16
    unsigned short* __restrict__ q_out,           // [T, n_q_heads, head_dim] bf16
    unsigned short* __restrict__ k_out,           // [T, n_kv_heads, head_dim] bf16
    int n_q_heads, int n_kv_heads, int head_dim, int rotary_dim, float eps
) {
    int b = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int wave = d >> 5;
    int lane = d & 31;
    bool is_q = (b < n_q_heads);
    int q_total = n_q_heads * head_dim * 2;
    int qkv_stride = q_total + 2 * n_kv_heads * head_dim;
    const unsigned short* qkv_t = qkv_buf + (unsigned long long)t * qkv_stride;
    const unsigned short* src = is_q
        ? (qkv_t + b * head_dim * 2)
        : (qkv_t + q_total + (b - n_q_heads) * head_dim);
    const float* nw = is_q ? q_norm_w_p1 : k_norm_w_p1;
    unsigned short* dst = is_q
        ? (q_out + ((unsigned long long)t * n_q_heads + b) * head_dim)
        : (k_out + ((unsigned long long)t * n_kv_heads + (b - n_q_heads)) * head_dim);

    float v = bf16_to_f32(src[d]);
    float sq = v * v;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sq += __shfl_down(sq, off, 32);
    __shared__ float s_w[8];
    __shared__ float s_normed[256];
    if (lane == 0) s_w[wave] = sq;
    __syncthreads();
    __shared__ float s_rstd;
    if (d == 0) {
        float tot = 0.0f;
        int n_waves = head_dim >> 5;
        for (int w = 0; w < n_waves; ++w) tot += s_w[w];
        s_rstd = rsqrtf(tot / (float)head_dim + eps);
    }
    __syncthreads();
    float nv = bf16_to_f32(f32_to_bf16(v * s_rstd * nw[d]));
    s_normed[d] = nv;
    __syncthreads();

    if (d < rotary_dim) {
        int half_r = rotary_dim >> 1;
        float rot = (d < half_r) ? (-s_normed[d + half_r]) : s_normed[d - half_r];
        const unsigned short* cos_t = cos_rows + t * rotary_dim;
        const unsigned short* sin_t = sin_rows + t * rotary_dim;
        float c = bf16_to_f32(cos_t[d]);
        float s = bf16_to_f32(sin_t[d]);
        dst[d] = f32_to_bf16(nv * c + rot * s);
    } else {
        dst[d] = f32_to_bf16(nv);
    }
}

// =========================================================================
// 35. MTP Exact KV Cache GQA Decode + KV Append + Sigmoid Output Gate (T=1)
//     Grid: (nqh, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void attn_exact_gqa_gate_t1(
    const unsigned short* __restrict__ q_rot,   // [nqh, hd] bf16
    const unsigned short* __restrict__ k_rot,   // [nkvh, hd] bf16
    const unsigned short* __restrict__ qkv_buf, // gate + v_new
    unsigned short* __restrict__ kv_k,          // [nkvh, cap, hd] bf16
    unsigned short* __restrict__ kv_v,          // [nkvh, cap, hd] bf16
    unsigned short* __restrict__ out_gated,     // [nqh, hd] bf16
    int nqh, int nkvh, int hd, int cap, int write_pos, int kv_len,
    int q_out, int k_out, float scaling
) {
    int q_h = blockIdx.x;
    int kv_groups = nqh / nkvh;
    int kv_h = q_h / kv_groups;
    int d = threadIdx.x;
    int wave = d >> 5;
    int lane = d & 31;

    __shared__ float s_w[8];
    __shared__ float s_dot;
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];

    if (hd == 256) {
        uint4 qu4 = ((const uint4*)(q_rot + q_h * 256))[lane];
        float q_s[8];
        unpack_u4_bf16(qu4, q_s);
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_s[i] *= scaling;

        uint4 kn_u4 = make_uint4(0, 0, 0, 0), vn_u4 = make_uint4(0, 0, 0, 0);
        if (write_pos >= 0) {
            kn_u4 = ((const uint4*)(k_rot + kv_h * 256))[lane];
            vn_u4 = ((const uint4*)(qkv_buf + q_out + k_out + kv_h * 256))[lane];
            if (wave == 0 && (q_h % kv_groups) == 0) {
                unsigned long long eidx = (unsigned long long)(kv_h * cap + write_pos) * 32 + lane;
                ((uint4*)kv_k)[eidx] = kn_u4;
                ((uint4*)kv_v)[eidx] = vn_u4;
            }
        }

        float m = -1e30f;
        float l = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int t = wave; t < kv_len; t += 8) {
            if (t == write_pos) {
                wave32_online_step_hd256(q_s, kn_u4, vn_u4, 0.0f, m, l, acc);
            } else {
                unsigned long long eidx = (unsigned long long)(kv_h * cap + t) * 32 + lane;
                wave32_online_step_hd256(
                    q_s, ((const uint4*)kv_k)[eidx], ((const uint4*)kv_v)[eidx], 0.0f, m, l, acc
                );
            }
        }

        wave32_merge_gate_hd256(q_h, d, wave, lane, m, l, acc, qkv_buf, out_gated, s_m, s_l, s_acc);
        return;
    }

    float q_s = (d < hd) ? (bf16_to_f32(q_rot[q_h * hd + d]) * scaling) : 0.0f;
    unsigned short kn_bf = 0, vn_bf = 0;
    if (write_pos >= 0 && d < hd) {
        kn_bf = k_rot[kv_h * hd + d];
        vn_bf = qkv_buf[q_out + k_out + kv_h * hd + d];
        if ((q_h % kv_groups) == 0) {
            unsigned long long eidx = ((unsigned long long)(kv_h * cap + write_pos) * hd + d);
            kv_k[eidx] = kn_bf;
            kv_v[eidx] = vn_bf;
        }
    }

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int t = 0; t < kv_len; ++t) {
        float kval, vval;
        if (t == write_pos) {
            kval = (d < hd) ? bf16_to_f32(kn_bf) : 0.0f;
            vval = (d < hd) ? bf16_to_f32(vn_bf) : 0.0f;
        } else {
            unsigned long long eidx = ((unsigned long long)(kv_h * cap + t) * hd + d);
            kval = (d < hd) ? bf16_to_f32(kv_k[eidx]) : 0.0f;
            vval = (d < hd) ? bf16_to_f32(kv_v[eidx]) : 0.0f;
        }
        photon_online_step(q_s, kval, vval, 0.0f, d, hd, wave, lane, s_w, s_dot, m, l, acc);
    }

    if (d < hd) {
        float out_d = (l > 0.0f) ? (acc / l) : 0.0f;
        float gate_d = bf16_to_f32(qkv_buf[q_h * 2 * hd + hd + d]);
        out_gated[q_h * hd + d] = f32_to_bf16(out_d / (1.0f + __expf(-gate_d)));
    }
}

// =========================================================================
// 36. Stage 3 Multi-T (T=2..3) Fused GDN Conv1D + L2Norm + Recurrence + GatedNorm
//     Saves t=0..T-2 conv_state & rec_state for O(1) zero-copy rollback!
//     For T == 2, uses fused 3-pass recurrence saving 1 full state pass (60 MB).
// =========================================================================
extern "C" __global__ void gdn_conv1d_recurrence_gated_norm_multiT(
    const unsigned short* __restrict__ gdn_in,   // [T, gdn_in_stride] bf16
    unsigned short* __restrict__ conv_state,     // [C_qkv, state_len] bf16
    unsigned short* __restrict__ save_conv_t0,   // [C_qkv, state_len] bf16 or NULL
    unsigned short* __restrict__ save_conv_t1,   // [C_qkv, state_len] bf16 or NULL
    const unsigned short* __restrict__ conv_w,   // [C_qkv, k_sz] bf16
    const unsigned short* __restrict__ conv_b,   // [C_qkv] bf16 or NULL
    const float* __restrict__ A_log,             // [num_v_heads] fp32
    const unsigned short* __restrict__ dt_bias,  // [num_v_heads] bf16
    const unsigned short* __restrict__ norm_w,   // [v_dim] bf16
    float* __restrict__ rec_state,               // [num_v_heads, k_dim, v_dim] fp32
    float* __restrict__ save_rec_t0,             // [num_v_heads, k_dim, v_dim] fp32 or NULL
    float* __restrict__ save_rec_t1,             // [num_v_heads, k_dim, v_dim] fp32 or NULL
    unsigned short* __restrict__ out_bf16,       // [T, num_v_heads * v_dim] bf16
    int T, int gdn_in_stride,
    int num_k_heads, int num_v_heads, int k_dim, int v_dim,
    int state_len, int k_sz, int apply_silu,
    int z_off, int b_off, int a_off, float norm_eps, int use_sigmoid_gate
) {
    int hk = blockIdx.x;
    int rep = num_v_heads / num_k_heads;
    int sub = threadIdx.x / v_dim;
    int vi  = threadIdx.x % v_dim;
    int hv  = hk * rep + sub;
    int key_dim = num_k_heads * k_dim;
    int val_dim = num_v_heads * v_dim;
    int wave = vi >> 5;
    int lane = vi & 31;

    __shared__ float sq[3][128];
    __shared__ float sk[3][128];
    __shared__ float s_qk[8];
    __shared__ float q_inv_n, k_inv_n;
    __shared__ float s_obuf[8][4];
    __shared__ float s_orstd[8];

    float v_in[3];
    float neg_exp_A = -__expf(A_log[hv]);
    float dtb = bf16_to_f32(dt_bias[hv]);
    float d_arr[3], b_arr[3];

    for (int t = 0; t < T; ++t) {
        const unsigned short* g_t = gdn_in + (unsigned long long)t * gdn_in_stride;
        unsigned short* save_cv = (t == 0) ? save_conv_t0 : ((t == 1) ? save_conv_t1 : 0);

        if (sub == 0) {
            int q_ch = hk * k_dim + vi;
            int k_ch = key_dim + q_ch;
            float qv = (vi < k_dim) ? gdn_conv1d_step_ch(conv_state, g_t[q_ch], conv_w, conv_b, q_ch, state_len, k_sz, apply_silu) : 0.0f;
            float kv = (vi < k_dim) ? gdn_conv1d_step_ch(conv_state, g_t[k_ch], conv_w, conv_b, k_ch, state_len, k_sz, apply_silu) : 0.0f;
            if (save_cv != 0 && vi < k_dim) {
                unsigned short* qs = conv_state + (unsigned long long)q_ch * state_len;
                unsigned short* qd = save_cv + (unsigned long long)q_ch * state_len;
                unsigned short* ks = conv_state + (unsigned long long)k_ch * state_len;
                unsigned short* kd_s = save_cv + (unsigned long long)k_ch * state_len;
                for (int j = 0; j < state_len; ++j) {
                    qd[j] = qs[j];
                    kd_s[j] = ks[j];
                }
            }
            float qsq = qv * qv;
            float ksq = kv * kv;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                qsq += __shfl_down(qsq, off, 32);
                ksq += __shfl_down(ksq, off, 32);
            }
            if (lane == 0) { s_qk[wave] = qsq; s_qk[4 + wave] = ksq; }
            __syncthreads();
            if (vi == 0) {
                float qs = s_qk[0] + s_qk[1] + s_qk[2] + s_qk[3];
                float ks = s_qk[4] + s_qk[5] + s_qk[6] + s_qk[7];
                q_inv_n = rsqrtf(qs + 1e-6f) * rsqrtf((float)k_dim);
                k_inv_n = rsqrtf(ks + 1e-6f);
            }
            __syncthreads();
            if (vi < k_dim) {
                sq[t][vi] = qv * q_inv_n;
                sk[t][vi] = kv * k_inv_n;
            }
        } else {
            __syncthreads();
            __syncthreads();
        }

        int v_ch = key_dim * 2 + hv * v_dim + vi;
        v_in[t] = gdn_conv1d_step_ch(conv_state, g_t[v_ch], conv_w, conv_b, v_ch, state_len, k_sz, apply_silu);
        if (save_cv != 0) {
            unsigned short* vs = conv_state + (unsigned long long)v_ch * state_len;
            unsigned short* vd_s = save_cv + (unsigned long long)v_ch * state_len;
            for (int j = 0; j < state_len; ++j) vd_s[j] = vs[j];
        }
        float av = bf16_to_f32(g_t[a_off + hv]) + dtb;
        float sp = (av > 20.0f) ? av : __logf(1.0f + __expf(av));
        d_arr[t] = __expf(neg_exp_A * sp);
        float bv = bf16_to_f32(g_t[b_off + hv]);
        b_arr[t] = 1.0f / (1.0f + __expf(-bv));
        __syncthreads();
    }

    float* st_h = rec_state + (unsigned long long)hv * k_dim * v_dim;
    float* sr0_h = (save_rec_t0 != 0) ? (save_rec_t0 + (unsigned long long)hv * k_dim * v_dim) : 0;
    float* sr1_h = (save_rec_t1 != 0) ? (save_rec_t1 + (unsigned long long)hv * k_dim * v_dim) : 0;
    float out_arr[3] = {0.0f, 0.0f, 0.0f};

    if (T == 2) {
        float d0 = d_arr[0], d1 = d_arr[1];
        float b0 = b_arr[0], b1 = b_arr[1];
        float kv_mem0 = 0.0f;
        for (int ki = 0; ki < k_dim; ++ki) {
            kv_mem0 += sk[0][ki] * (st_h[ki * v_dim + vi] * d0);
        }
        float delta0 = (v_in[0] - kv_mem0) * b0;

        float out0 = 0.0f;
        float kv_mem1 = 0.0f;
        float* s0_dst = (sr0_h != 0) ? sr0_h : st_h;
        for (int ki = 0; ki < k_dim; ++ki) {
            float s0 = st_h[ki * v_dim + vi] * d0 + sk[0][ki] * delta0;
            s0_dst[ki * v_dim + vi] = s0;
            out0 += sq[0][ki] * s0;
            kv_mem1 += sk[1][ki] * (s0 * d1);
        }
        float delta1 = (v_in[1] - kv_mem1) * b1;

        float out1 = 0.0f;
        for (int ki = 0; ki < k_dim; ++ki) {
            float s1 = s0_dst[ki * v_dim + vi] * d1 + sk[1][ki] * delta1;
            st_h[ki * v_dim + vi] = s1;
            out1 += sq[1][ki] * s1;
        }
        out_arr[0] = out0;
        out_arr[1] = out1;
    } else {
        for (int t = 0; t < T; ++t) {
            float decay = d_arr[t];
            float beta = b_arr[t];
            float kv_mem = 0.0f;
            for (int ki = 0; ki < k_dim; ++ki) {
                kv_mem += sk[t][ki] * (st_h[ki * v_dim + vi] * decay);
            }
            float delta = (v_in[t] - kv_mem) * beta;
            float* sr_h = (t == 0) ? sr0_h : ((t == 1) ? sr1_h : 0);
            float out_v = 0.0f;
            for (int ki = 0; ki < k_dim; ++ki) {
                float s = st_h[ki * v_dim + vi] * decay + sk[t][ki] * delta;
                st_h[ki * v_dim + vi] = s;
                if (sr_h != 0) sr_h[ki * v_dim + vi] = s;
                out_v += sq[t][ki] * s;
            }
            out_arr[t] = out_v;
        }
    }

    float nw = bf16_to_f32(norm_w[vi]);
    for (int t = 0; t < T; ++t) {
        float ov = out_arr[t];
        float osq = ov * ov;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) osq += __shfl_down(osq, off, 32);
        if (lane == 0) s_obuf[sub][wave] = osq;
        __syncthreads();
        if (vi == 0) {
            float ot = s_obuf[sub][0] + s_obuf[sub][1] + s_obuf[sub][2] + s_obuf[sub][3];
            s_orstd[sub] = rsqrtf(ot / (float)v_dim + norm_eps);
        }
        __syncthreads();
        const unsigned short* g_t = gdn_in + (unsigned long long)t * gdn_in_stride;
        float normed = bf16_to_f32(f32_to_bf16(ov * s_orstd[sub])) * nw;
        float zv = bf16_to_f32(g_t[z_off + hv * v_dim + vi]);
        float sig_z = 1.0f / (1.0f + __expf(-zv));
        float gate_z = use_sigmoid_gate ? sig_z : (zv * sig_z);
        out_bf16[t * val_dim + hv * v_dim + vi] = f32_to_bf16(normed * gate_z);
        __syncthreads();
    }
}

// =========================================================================
// Stage 4A Kernels:
//   37. quantize_bf16_g32_global (shared pre-quantization into global buf)
//   38-47. Zero-SMEM _pq Dense Q4 GEMV / Fused HC / Fused SE kernels
//   48-49. MTP Indexed Short-Vocab lm_head + Block Argmax Reduction
//   50-51. MoE Q3 T=2 Shared-Expert Deduplication (dedup + gate_up_silu_t2_dedup)
// =========================================================================
__device__ __forceinline__ void dot32_q3_sdot4_t2(
    unsigned int w0, unsigned int w1, unsigned int w2,
    const unsigned int* x0, const unsigned int* x1,
    int& d0, int& d1
) {
    int a0 = 0, a1 = 0;
    unsigned int q0 = (w0 & 0x03030303u) | ((w2 & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q0, true, x0[0], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q0, true, x1[0], a1, false);
    unsigned int q1 = ((w0 >> 2) & 0x03030303u) | (((w2 >> 1) & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q1, true, x0[1], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q1, true, x1[1], a1, false);
    unsigned int q2 = ((w0 >> 4) & 0x03030303u) | (((w2 >> 2) & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q2, true, x0[2], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q2, true, x1[2], a1, false);
    unsigned int q3 = ((w0 >> 6) & 0x03030303u) | (((w2 >> 3) & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q3, true, x0[3], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q3, true, x1[3], a1, false);
    unsigned int q4 = (w1 & 0x03030303u) | (((w2 >> 4) & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q4, true, x0[4], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q4, true, x1[4], a1, false);
    unsigned int q5 = ((w1 >> 2) & 0x03030303u) | (((w2 >> 5) & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q5, true, x0[5], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q5, true, x1[5], a1, false);
    unsigned int q6 = ((w1 >> 4) & 0x03030303u) | (((w2 >> 6) & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q6, true, x0[6], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q6, true, x1[6], a1, false);
    unsigned int q7 = ((w1 >> 6) & 0x03030303u) | (((w2 >> 7) & 0x01010101u) << 2);
    a0 = __builtin_amdgcn_sudot4(false, q7, true, x0[7], a0, false);
    a1 = __builtin_amdgcn_sudot4(false, q7, true, x1[7], a1, false);
    d0 = a0;
    d1 = a1;
}

extern "C" __global__ void quantize_bf16_g32_global(
    const unsigned short* __restrict__ x_bf16,
    unsigned int* __restrict__ out_qx,
    float* __restrict__ out_csc,
    float* __restrict__ out_csum,
    int in_f
) {
    int t = blockIdx.x;
    int n_chunks = in_f >> 5;
    quantize_bf16_g32_smem(
        x_bf16 + (unsigned long long)t * in_f,
        in_f,
        out_qx + (unsigned long long)t * (in_f >> 2),
        out_csc + (unsigned long long)t * n_chunks,
        out_csum + (unsigned long long)t * n_chunks
    );
}

extern "C" __global__ void q4_g32_gemv_t1_v1_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rpb = 256 / lanes;
    int row = blockIdx.x * rpb + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float acc = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d = dot32_q4_sdot4(pw, g_qx + (c << 3));
        float prod = (float)sm.x * g_csc[c];
        acc = __fmaf_rn((float)d, prod, acc);
        acc = __fmaf_rn((float)sm.y, g_csum[c], acc);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) acc += __shfl_down(acc, off, lanes);
    if (l == 0) out_bf16[row] = f32_to_bf16(acc);
}

extern "C" __global__ void q4_g32_gemv_t1_v2_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    int lanes = (n_chunks >= 32) ? 16 : 8;
    int pairs_per_blk = 256 / lanes;
    int pair_idx = blockIdx.x * pairs_per_blk + (threadIdx.x / lanes);
    int row0 = pair_idx * 2;
    int row1 = row0 + 1;
    int l = threadIdx.x & (lanes - 1);
    if (row0 >= out_f) return;

    const uint4* r0_qw = qw_u4 + (unsigned long long)row0 * n_chunks;
    const half2_s* r0_sm = sm_h2 + (unsigned long long)row0 * n_chunks;
    const uint4* r1_qw = (row1 < out_f) ? (qw_u4 + (unsigned long long)row1 * n_chunks) : r0_qw;
    const half2_s* r1_sm = (row1 < out_f) ? (sm_h2 + (unsigned long long)row1 * n_chunks) : r0_sm;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq = g_qx + (c << 3);
        unsigned int xq_r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) xq_r[k] = xq[k];
        float xsc = g_csc[c];
        float xsm = g_csum[c];

        uint4 pw0 = r0_qw[c];
        half2_s sm0 = r0_sm[c];
        float prod0 = (float)sm0.x * xsc;
        acc0 = __fmaf_rn((float)dot32_q4_sdot4(pw0, xq_r), prod0, acc0);
        acc0 = __fmaf_rn((float)sm0.y, xsm, acc0);

        if (row1 < out_f) {
            uint4 pw1 = r1_qw[c];
            half2_s sm1 = r1_sm[c];
            float prod1 = (float)sm1.x * xsc;
            acc1 = __fmaf_rn((float)dot32_q4_sdot4(pw1, xq_r), prod1, acc1);
            acc1 = __fmaf_rn((float)sm1.y, xsm, acc1);
        }
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        acc0 += __shfl_down(acc0, off, lanes);
        acc1 += __shfl_down(acc1, off, lanes);
    }
    if (l == 0) {
        out_bf16[row0] = f32_to_bf16(acc0);
        if (row1 < out_f) out_bf16[row1] = f32_to_bf16(acc1);
    }
}

extern "C" __global__ void q4_g32_gemv_t2_v1_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rpb = 256 / lanes;
    int row = blockIdx.x * rpb + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    int qx_str = in_f >> 2;
    const unsigned int* g_qx0 = g_qx;
    const unsigned int* g_qx1 = g_qx + qx_str;
    const float* g_csc0 = g_csc;
    const float* g_csc1 = g_csc + n_chunks;
    const float* g_csum0 = g_csum;
    const float* g_csum1 = g_csum + n_chunks;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d0, d1;
        dot32_q4_sdot4_t2(pw, g_qx0 + (c << 3), g_qx1 + (c << 3), d0, d1);
        float prod0 = (float)sm.x * g_csc0[c];
        float prod1 = (float)sm.x * g_csc1[c];
        a0 = __fmaf_rn((float)d0, prod0, a0);
        a0 = __fmaf_rn((float)sm.y, g_csum0[c], a0);
        a1 = __fmaf_rn((float)d1, prod1, a1);
        a1 = __fmaf_rn((float)sm.y, g_csum1[c], a1);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        a0 += __shfl_down(a0, off, lanes);
        a1 += __shfl_down(a1, off, lanes);
    }
    if (l == 0) {
        out_bf16[row] = f32_to_bf16(a0);
        out_bf16[out_f + row] = f32_to_bf16(a1);
    }
}

extern "C" __global__ void q4_g32_gemv_t2_v2_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_bf16,
    int out_f, int in_f
) {
    int n_chunks = in_f >> 5;
    int lanes = (n_chunks >= 32) ? 16 : 8;
    int pairs_per_blk = 256 / lanes;
    int pair_idx = blockIdx.x * pairs_per_blk + (threadIdx.x / lanes);
    int row0 = pair_idx * 2;
    int row1 = row0 + 1;
    int l = threadIdx.x & (lanes - 1);
    if (row0 >= out_f) return;

    int qx_str = in_f >> 2;
    const unsigned int* g_qx0 = g_qx;
    const unsigned int* g_qx1 = g_qx + qx_str;
    const float* g_csc0 = g_csc;
    const float* g_csc1 = g_csc + n_chunks;
    const float* g_csum0 = g_csum;
    const float* g_csum1 = g_csum + n_chunks;

    const uint4* r0_qw = qw_u4 + (unsigned long long)row0 * n_chunks;
    const half2_s* r0_sm = sm_h2 + (unsigned long long)row0 * n_chunks;
    const uint4* r1_qw = (row1 < out_f) ? (qw_u4 + (unsigned long long)row1 * n_chunks) : r0_qw;
    const half2_s* r1_sm = (row1 < out_f) ? (sm_h2 + (unsigned long long)row1 * n_chunks) : r0_sm;

    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq0 = g_qx0 + (c << 3);
        const unsigned int* xq1 = g_qx1 + (c << 3);
        float xsc0 = g_csc0[c], xsm0 = g_csum0[c];
        float xsc1 = g_csc1[c], xsm1 = g_csum1[c];

        uint4 pw0 = r0_qw[c];
        half2_s sm0 = r0_sm[c];
        int d00, d10;
        dot32_q4_sdot4_t2(pw0, xq0, xq1, d00, d10);
        a00 = __fmaf_rn((float)d00, (float)sm0.x * xsc0, a00);
        a00 = __fmaf_rn((float)sm0.y, xsm0, a00);
        a10 = __fmaf_rn((float)d10, (float)sm0.x * xsc1, a10);
        a10 = __fmaf_rn((float)sm0.y, xsm1, a10);

        if (row1 < out_f) {
            uint4 pw1 = r1_qw[c];
            half2_s sm1 = r1_sm[c];
            int d01, d11;
            dot32_q4_sdot4_t2(pw1, xq0, xq1, d01, d11);
            a01 = __fmaf_rn((float)d01, (float)sm1.x * xsc0, a01);
            a01 = __fmaf_rn((float)sm1.y, xsm0, a01);
            a11 = __fmaf_rn((float)d11, (float)sm1.x * xsc1, a11);
            a11 = __fmaf_rn((float)sm1.y, xsm1, a11);
        }
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        a00 += __shfl_down(a00, off, lanes);
        a10 += __shfl_down(a10, off, lanes);
        a01 += __shfl_down(a01, off, lanes);
        a11 += __shfl_down(a11, off, lanes);
    }
    if (l == 0) {
        out_bf16[row0] = f32_to_bf16(a00);
        out_bf16[out_f + row0] = f32_to_bf16(a10);
        if (row1 < out_f) {
            out_bf16[row1] = f32_to_bf16(a01);
            out_bf16[out_f + row1] = f32_to_bf16(a11);
        }
    }
}

extern "C" __global__ void hc_q4_down_silu_inj_t1_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_da,
    unsigned short* __restrict__ out_inj,
    int out_f, int in_f, int d_out, int hc_count, float inv_hc, int has_inj
) {
    int n_chunks = in_f >> 5;
    if (in_f >= 4096 && out_f <= 512) {
        int row_local = threadIdx.x >> 6;
        int sub_wave = (threadIdx.x >> 5) & 1;
        int lane32 = threadIdx.x & 31;
        int l = threadIdx.x & 63;
        int row = blockIdx.x * 4 + row_local;
        float acc = 0.0f;
        if (row < out_f) {
            const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
            const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
            for (int c = l; c < n_chunks; c += 64) {
                uint4 pw = r_qw[c];
                half2_s sm = r_sm[c];
                int d = dot32_q4_sdot4(pw, g_qx + (c << 3));
                acc = __fmaf_rn((float)d, (float)sm.x * g_csc[c], acc);
                acc = __fmaf_rn((float)sm.y, g_csum[c], acc);
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) acc += __shfl_down(acc, off, 32);
        __shared__ float s0[4][2];
        if (lane32 == 0) s0[row_local][sub_wave] = acc;
        __syncthreads();
        if (row < out_f && l == 0) {
            float s = (s0[row_local][0] + s0[row_local][1]) * inv_hc;
            if (row < d_out) {
                out_da[row] = f32_to_bf16(s / (1.0f + __expf(-s)));
            } else if (has_inj && row < d_out + hc_count) {
                out_inj[row - d_out] = f32_to_bf16(2.0f / (1.0f + __expf(-s)));
            }
        }
        return;
    }

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rows_per_block = 256 / lanes;
    int row = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float acc = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d = dot32_q4_sdot4(pw, g_qx + (c << 3));
        acc = __fmaf_rn((float)d, (float)sm.x * g_csc[c], acc);
        acc = __fmaf_rn((float)sm.y, g_csum[c], acc);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) acc += __shfl_down(acc, off, lanes);
    if (l == 0) {
        float s = acc * inv_hc;
        if (row < d_out) {
            out_da[row] = f32_to_bf16(s / (1.0f + __expf(-s)));
        } else if (has_inj && row < d_out + hc_count) {
            out_inj[row - d_out] = f32_to_bf16(2.0f / (1.0f + __expf(-s)));
        }
    }
}

extern "C" __global__ void hc_q4_down_silu_inj_t2_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_da,
    unsigned short* __restrict__ out_inj,
    int out_f, int in_f, int d_out, int hc_count, float inv_hc, int has_inj
) {
    int n_chunks = in_f >> 5;
    int qx_str = in_f >> 2;
    const unsigned int* g_qx0 = g_qx;
    const unsigned int* g_qx1 = g_qx + qx_str;
    const float* g_csc0 = g_csc;
    const float* g_csc1 = g_csc + n_chunks;
    const float* g_csum0 = g_csum;
    const float* g_csum1 = g_csum + n_chunks;

    if (in_f >= 4096 && out_f <= 512) {
        int row_local = threadIdx.x >> 6;
        int sub_wave = (threadIdx.x >> 5) & 1;
        int lane32 = threadIdx.x & 31;
        int l = threadIdx.x & 63;
        int row = blockIdx.x * 4 + row_local;
        float acc0 = 0.0f, acc1 = 0.0f;
        if (row < out_f) {
            const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
            const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
            for (int c = l; c < n_chunks; c += 64) {
                uint4 pw = r_qw[c];
                half2_s sm = r_sm[c];
                int d0, d1;
                dot32_q4_sdot4_t2(pw, g_qx0 + (c << 3), g_qx1 + (c << 3), d0, d1);
                acc0 = __fmaf_rn((float)d0, (float)sm.x * g_csc0[c], acc0);
                acc0 = __fmaf_rn((float)sm.y, g_csum0[c], acc0);
                acc1 = __fmaf_rn((float)d1, (float)sm.x * g_csc1[c], acc1);
                acc1 = __fmaf_rn((float)sm.y, g_csum1[c], acc1);
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc0 += __shfl_down(acc0, off, 32);
            acc1 += __shfl_down(acc1, off, 32);
        }
        __shared__ float s0[4][2], s1[4][2];
        if (lane32 == 0) {
            s0[row_local][sub_wave] = acc0;
            s1[row_local][sub_wave] = acc1;
        }
        __syncthreads();
        if (row < out_f && l == 0) {
            float s0_tot = (s0[row_local][0] + s0[row_local][1]) * inv_hc;
            float s1_tot = (s1[row_local][0] + s1[row_local][1]) * inv_hc;
            if (row < d_out) {
                out_da[row] = f32_to_bf16(s0_tot / (1.0f + __expf(-s0_tot)));
                out_da[d_out + row] = f32_to_bf16(s1_tot / (1.0f + __expf(-s1_tot)));
            } else if (has_inj && row < d_out + hc_count) {
                int j = row - d_out;
                out_inj[j] = f32_to_bf16(2.0f / (1.0f + __expf(-s0_tot)));
                out_inj[hc_count + j] = f32_to_bf16(2.0f / (1.0f + __expf(-s1_tot)));
            }
        }
        return;
    }

    int lanes = (n_chunks >= 32) ? 16 : 8;
    int rows_per_block = 256 / lanes;
    int row = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (row >= out_f) return;

    const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
    const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        uint4 pw = r_qw[c];
        half2_s sm = r_sm[c];
        int d0, d1;
        dot32_q4_sdot4_t2(pw, g_qx0 + (c << 3), g_qx1 + (c << 3), d0, d1);
        acc0 = __fmaf_rn((float)d0, (float)sm.x * g_csc0[c], acc0);
        acc0 = __fmaf_rn((float)sm.y, g_csum0[c], acc0);
        acc1 = __fmaf_rn((float)d1, (float)sm.x * g_csc1[c], acc1);
        acc1 = __fmaf_rn((float)sm.y, g_csum1[c], acc1);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        acc0 += __shfl_down(acc0, off, lanes);
        acc1 += __shfl_down(acc1, off, lanes);
    }
    if (l == 0) {
        float s0 = acc0 * inv_hc;
        float s1 = acc1 * inv_hc;
        if (row < d_out) {
            out_da[row] = f32_to_bf16(s0 / (1.0f + __expf(-s0)));
            out_da[d_out + row] = f32_to_bf16(s1 / (1.0f + __expf(-s1)));
        } else if (has_inj && row < d_out + hc_count) {
            int j = row - d_out;
            out_inj[j] = f32_to_bf16(2.0f / (1.0f + __expf(-s0)));
            out_inj[hc_count + j] = f32_to_bf16(2.0f / (1.0f + __expf(-s1)));
        }
    }
}

extern "C" __global__ void hc_q4_up_sigmoid_mix_t1_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    const unsigned short* __restrict__ normed_bf16,
    unsigned short* __restrict__ out_mixed,
    int hc_count, int H, int d_out
) {
    int n_chunks = d_out >> 5;
    int lanes_per_col = (n_chunks >= 32) ? 16 : 8;
    int cols_per_block = 256 / lanes_per_col;
    int col_h = blockIdx.x * cols_per_block + (threadIdx.x / lanes_per_col);
    int l = threadIdx.x & (lanes_per_col - 1);
    if (col_h >= H) return;

    float mix_sum = 0.0f;
    if (n_chunks == 8) {
        const unsigned int* xq = g_qx + (l << 3);
        unsigned int xq_r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) xq_r[k] = xq[k];
        float xsc = g_csc[l], xsm = g_csum[l];
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            uint4 pw = qw_u4[(unsigned long long)row * 8 + l];
            half2_s sm = sm_h2[(unsigned long long)row * 8 + l];
            int d = dot32_q4_sdot4(pw, xq_r);
            float acc = __fmaf_rn((float)d, (float)sm.x * xsc, (float)sm.y * xsm);
            acc += __shfl_down(acc, 4, 8);
            acc += __shfl_down(acc, 2, 8);
            acc += __shfl_down(acc, 1, 8);
            if (l == 0) {
                float sg = 1.0f / (1.0f + __expf(-acc));
                mix_sum += sg * bf16_to_f32(normed_bf16[row]);
            }
        }
    } else {
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
            const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
            float acc = 0.0f;
            for (int ch = l; ch < n_chunks; ch += lanes_per_col) {
                uint4 pw = r_qw[ch];
                half2_s sm = r_sm[ch];
                int d = dot32_q4_sdot4(pw, g_qx + (ch << 3));
                acc = __fmaf_rn((float)d, (float)sm.x * g_csc[ch], acc);
                acc = __fmaf_rn((float)sm.y, g_csum[ch], acc);
            }
            for (int off = lanes_per_col >> 1; off >= 1; off >>= 1) acc += __shfl_down(acc, off, lanes_per_col);
            if (l == 0) {
                float sg = 1.0f / (1.0f + __expf(-acc));
                mix_sum += sg * bf16_to_f32(normed_bf16[row]);
            }
        }
    }
    if (l == 0) out_mixed[col_h] = f32_to_bf16(mix_sum / (float)hc_count);
}

extern "C" __global__ void hc_q4_up_sigmoid_mix_t2_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    const unsigned short* __restrict__ normed_bf16,
    unsigned short* __restrict__ out_mixed,
    int hc_count, int H, int d_out
) {
    int n_chunks = d_out >> 5;
    int lanes_per_col = (n_chunks >= 32) ? 16 : 8;
    int cols_per_block = 256 / lanes_per_col;
    int col_h = blockIdx.x * cols_per_block + (threadIdx.x / lanes_per_col);
    int l = threadIdx.x & (lanes_per_col - 1);
    if (col_h >= H) return;

    int qx_str = d_out >> 2;
    const unsigned int* g_qx0 = g_qx;
    const unsigned int* g_qx1 = g_qx + qx_str;
    const float* g_csc0 = g_csc;
    const float* g_csc1 = g_csc + n_chunks;
    const float* g_csum0 = g_csum;
    const float* g_csum1 = g_csum + n_chunks;

    int hc_H = hc_count * H;
    float mix0 = 0.0f, mix1 = 0.0f;
    if (n_chunks == 8) {
        const unsigned int* xq0 = g_qx0 + (l << 3);
        const unsigned int* xq1 = g_qx1 + (l << 3);
        float xsc0 = g_csc0[l], xsm0 = g_csum0[l];
        float xsc1 = g_csc1[l], xsm1 = g_csum1[l];
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            uint4 pw = qw_u4[(unsigned long long)row * 8 + l];
            half2_s sm = sm_h2[(unsigned long long)row * 8 + l];
            int d0, d1;
            dot32_q4_sdot4_t2(pw, xq0, xq1, d0, d1);
            float a0 = __fmaf_rn((float)d0, (float)sm.x * xsc0, (float)sm.y * xsm0);
            float a1 = __fmaf_rn((float)d1, (float)sm.x * xsc1, (float)sm.y * xsm1);
            a0 += __shfl_down(a0, 4, 8); a0 += __shfl_down(a0, 2, 8); a0 += __shfl_down(a0, 1, 8);
            a1 += __shfl_down(a1, 4, 8); a1 += __shfl_down(a1, 2, 8); a1 += __shfl_down(a1, 1, 8);
            if (l == 0) {
                float sg0 = 1.0f / (1.0f + __expf(-a0));
                float sg1 = 1.0f / (1.0f + __expf(-a1));
                mix0 += sg0 * bf16_to_f32(normed_bf16[row]);
                mix1 += sg1 * bf16_to_f32(normed_bf16[hc_H + row]);
            }
        }
    } else {
        for (int c = 0; c < hc_count; ++c) {
            int row = c * H + col_h;
            const uint4* r_qw = qw_u4 + (unsigned long long)row * n_chunks;
            const half2_s* r_sm = sm_h2 + (unsigned long long)row * n_chunks;
            float a0 = 0.0f, a1 = 0.0f;
            for (int ch = l; ch < n_chunks; ch += lanes_per_col) {
                uint4 pw = r_qw[ch];
                half2_s sm = r_sm[ch];
                int d0, d1;
                dot32_q4_sdot4_t2(pw, g_qx0 + (ch << 3), g_qx1 + (ch << 3), d0, d1);
                float wsc = (float)sm.x, wmin = (float)sm.y;
                a0 = __fmaf_rn((float)d0, wsc * g_csc0[ch], a0);
                a0 = __fmaf_rn(wmin, g_csum0[ch], a0);
                a1 = __fmaf_rn((float)d1, wsc * g_csc1[ch], a1);
                a1 = __fmaf_rn(wmin, g_csum1[ch], a1);
            }
            for (int off = lanes_per_col >> 1; off >= 1; off >>= 1) {
                a0 += __shfl_down(a0, off, lanes_per_col);
                a1 += __shfl_down(a1, off, lanes_per_col);
            }
            if (l == 0) {
                float sg0 = 1.0f / (1.0f + __expf(-a0));
                float sg1 = 1.0f / (1.0f + __expf(-a1));
                mix0 += sg0 * bf16_to_f32(normed_bf16[row]);
                mix1 += sg1 * bf16_to_f32(normed_bf16[hc_H + row]);
            }
        }
    }
    if (l == 0) {
        out_mixed[col_h] = f32_to_bf16(mix0 / (float)hc_count);
        out_mixed[H + col_h] = f32_to_bf16(mix1 / (float)hc_count);
    }
}

extern "C" __global__ void q4_sdot4_gate_up_silu_t1_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_act,
    int I, int H
) {
    int n_chunks = H >> 5;
    int lanes = (n_chunks >= 32) ? 32 : 8;
    int rows_per_block = 256 / lanes;
    int i = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (i >= I) return;

    const uint4* g_qw = qw_u4 + (unsigned long long)i * n_chunks;
    const half2_s* g_sm = sm_h2 + (unsigned long long)i * n_chunks;
    const uint4* u_qw = qw_u4 + (unsigned long long)(i + I) * n_chunks;
    const half2_s* u_sm = sm_h2 + (unsigned long long)(i + I) * n_chunks;

    float ag = 0.0f, au = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq = g_qx + (c << 3);
        unsigned int xq_r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) xq_r[k] = xq[k];
        float xsc = g_csc[c], xcs = g_csum[c];

        uint4 pwg = g_qw[c];
        half2_s smg = g_sm[c];
        int dg = dot32_q4_sdot4(pwg, xq_r);
        ag = __fmaf_rn((float)dg, (float)smg.x * xsc, ag);
        ag = __fmaf_rn((float)smg.y, xcs, ag);

        uint4 pwu = u_qw[c];
        half2_s smu = u_sm[c];
        int du = dot32_q4_sdot4(pwu, xq_r);
        au = __fmaf_rn((float)du, (float)smu.x * xsc, au);
        au = __fmaf_rn((float)smu.y, xcs, au);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        ag += __shfl_down(ag, off, lanes);
        au += __shfl_down(au, off, lanes);
    }
    if (l == 0) {
        float sg = ag / (1.0f + __expf(-ag));
        out_act[i] = f32_to_bf16(sg * au);
    }
}

extern "C" __global__ void q4_sdot4_gate_up_silu_t2_pq(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    unsigned short* __restrict__ out_act,
    int I, int H
) {
    int n_chunks = H >> 5;
    int lanes = (n_chunks >= 32) ? 32 : 8;
    int rows_per_block = 256 / lanes;
    int i = blockIdx.x * rows_per_block + (threadIdx.x / lanes);
    int l = threadIdx.x & (lanes - 1);
    if (i >= I) return;

    int qx_str = H >> 2;
    const unsigned int* g_qx0 = g_qx;
    const unsigned int* g_qx1 = g_qx + qx_str;
    const float* g_csc0 = g_csc;
    const float* g_csc1 = g_csc + n_chunks;
    const float* g_csum0 = g_csum;
    const float* g_csum1 = g_csum + n_chunks;

    const uint4* g_qw = qw_u4 + (unsigned long long)i * n_chunks;
    const half2_s* g_sm = sm_h2 + (unsigned long long)i * n_chunks;
    const uint4* u_qw = qw_u4 + (unsigned long long)(i + I) * n_chunks;
    const half2_s* u_sm = sm_h2 + (unsigned long long)(i + I) * n_chunks;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int c = l; c < n_chunks; c += lanes) {
        const unsigned int* xq0 = g_qx0 + (c << 3);
        const unsigned int* xq1 = g_qx1 + (c << 3);
        float xsc0 = g_csc0[c], xcs0 = g_csum0[c];
        float xsc1 = g_csc1[c], xcs1 = g_csum1[c];

        uint4 pwg = g_qw[c];
        half2_s smg = g_sm[c];
        int dg0, dg1;
        dot32_q4_sdot4_t2(pwg, xq0, xq1, dg0, dg1);
        ag0 = __fmaf_rn((float)dg0, (float)smg.x * xsc0, ag0);
        ag0 = __fmaf_rn((float)smg.y, xcs0, ag0);
        ag1 = __fmaf_rn((float)dg1, (float)smg.x * xsc1, ag1);
        ag1 = __fmaf_rn((float)smg.y, xcs1, ag1);

        uint4 pwu = u_qw[c];
        half2_s smu = u_sm[c];
        int du0, du1;
        dot32_q4_sdot4_t2(pwu, xq0, xq1, du0, du1);
        au0 = __fmaf_rn((float)du0, (float)smu.x * xsc0, au0);
        au0 = __fmaf_rn((float)smu.y, xcs0, au0);
        au1 = __fmaf_rn((float)du1, (float)smu.x * xsc1, au1);
        au1 = __fmaf_rn((float)smu.y, xcs1, au1);
    }
    for (int off = lanes >> 1; off >= 1; off >>= 1) {
        ag0 += __shfl_down(ag0, off, lanes);
        au0 += __shfl_down(au0, off, lanes);
        ag1 += __shfl_down(ag1, off, lanes);
        au1 += __shfl_down(au1, off, lanes);
    }
    if (l == 0) {
        float sg0 = ag0 / (1.0f + __expf(-ag0));
        float sg1 = ag1 / (1.0f + __expf(-ag1));
        out_act[i] = f32_to_bf16(sg0 * au0);
        out_act[I + i] = f32_to_bf16(sg1 * au1);
    }
}

extern "C" __global__ void q4_g32_gemv_indexed_argmax_t1(
    const uint4* __restrict__ qw_u4,
    const half2_s* __restrict__ sm_h2,
    const unsigned int* __restrict__ g_qx,
    const float* __restrict__ g_csc,
    const float* __restrict__ g_csum,
    const int* __restrict__ vocab_ids,
    float* __restrict__ out_blk_val,
    int* __restrict__ out_blk_idx,
    int n_vocab, int in_f
) {
    int n_chunks = in_f >> 5;
    int lanes = (n_chunks >= 32) ? 16 : 8;
    int pairs_per_blk = 256 / lanes;
    int slot = threadIdx.x / lanes;
    int pair_idx = blockIdx.x * pairs_per_blk + slot;
    int idx0 = pair_idx * 2;
    int idx1 = idx0 + 1;
    int l = threadIdx.x & (lanes - 1);

    __shared__ float s_bval[32];
    __shared__ int s_bidx[32];

    if (idx0 < n_vocab) {
        int row0 = vocab_ids[idx0];
        int row1 = (idx1 < n_vocab) ? vocab_ids[idx1] : row0;
        const uint4* r0_qw = qw_u4 + (unsigned long long)row0 * n_chunks;
        const half2_s* r0_sm = sm_h2 + (unsigned long long)row0 * n_chunks;
        const uint4* r1_qw = (idx1 < n_vocab) ? (qw_u4 + (unsigned long long)row1 * n_chunks) : r0_qw;
        const half2_s* r1_sm = (idx1 < n_vocab) ? (sm_h2 + (unsigned long long)row1 * n_chunks) : r0_sm;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int c = l; c < n_chunks; c += lanes) {
            const unsigned int* xq = g_qx + (c << 3);
            unsigned int xq_r[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) xq_r[k] = xq[k];
            float xsc = g_csc[c];
            float xsm = g_csum[c];

            uint4 pw0 = r0_qw[c];
            half2_s sm0 = r0_sm[c];
            acc0 = __fmaf_rn((float)dot32_q4_sdot4(pw0, xq_r), (float)sm0.x * xsc, acc0);
            acc0 = __fmaf_rn((float)sm0.y, xsm, acc0);

            if (idx1 < n_vocab) {
                uint4 pw1 = r1_qw[c];
                half2_s sm1 = r1_sm[c];
                acc1 = __fmaf_rn((float)dot32_q4_sdot4(pw1, xq_r), (float)sm1.x * xsc, acc1);
                acc1 = __fmaf_rn((float)sm1.y, xsm, acc1);
            }
        }
        for (int off = lanes >> 1; off >= 1; off >>= 1) {
            acc0 += __shfl_down(acc0, off, lanes);
            acc1 += __shfl_down(acc1, off, lanes);
        }
        if (l == 0) {
            float v0 = bf16_to_f32(f32_to_bf16(acc0));
            if (idx1 < n_vocab) {
                float v1 = bf16_to_f32(f32_to_bf16(acc1));
                if (v1 > v0 || (v1 == v0 && row1 < row0)) {
                    s_bval[slot] = v1; s_bidx[slot] = row1;
                } else {
                    s_bval[slot] = v0; s_bidx[slot] = row0;
                }
            } else {
                s_bval[slot] = v0; s_bidx[slot] = row0;
            }
        }
    } else if (l == 0) {
        s_bval[slot] = -1e38f;
        s_bidx[slot] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float bv = s_bval[0];
        int bi = s_bidx[0];
        for (int j = 1; j < pairs_per_blk; ++j) {
            float vj = s_bval[j];
            int ij = s_bidx[j];
            if (ij >= 0 && (vj > bv || (vj == bv && ij < bi))) {
                bv = vj; bi = ij;
            }
        }
        out_blk_val[blockIdx.x] = bv;
        out_blk_idx[blockIdx.x] = bi;
    }
}

extern "C" __global__ void argmax_reduce_blocks(
    const float* __restrict__ blk_val,
    const int* __restrict__ blk_idx,
    int* __restrict__ out_tok_id,
    int n_blocks
) {
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    float bv = -1e38f;
    int bi = -1;
    for (int i = tid; i < n_blocks; i += 256) {
        float v = blk_val[i];
        int idx = blk_idx[i];
        if (idx >= 0 && (v > bv || (v == bv && (bi < 0 || idx < bi)))) {
            bv = v; bi = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        float ov = __shfl_down(bv, off, 32);
        int oi = __shfl_down(bi, off, 32);
        if (oi >= 0 && (ov > bv || (ov == bv && (bi < 0 || oi < bi)))) {
            bv = ov; bi = oi;
        }
    }
    __shared__ float s_wv[8];
    __shared__ int s_wi[8];
    if (lane == 0) { s_wv[wave] = bv; s_wi[wave] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = s_wv[0];
        int fi = s_wi[0];
        for (int w = 1; w < 8; ++w) {
            float v = s_wv[w];
            int idx = s_wi[w];
            if (idx >= 0 && (v > fv || (v == fv && (fi < 0 || idx < fi)))) {
                fv = v; fi = idx;
            }
        }
        out_tok_id[0] = fi;
    }
}

extern "C" __global__ void moe_dedup_t2(
    const int* __restrict__ slot_ids,
    int* __restrict__ uniq_slots,
    int* __restrict__ uniq_c0,
    int* __restrict__ uniq_c1,
    int* __restrict__ n_uniq,
    int K
) {
    if (threadIdx.x != 0) return;
    int nu = 0;
    for (int k = 0; k < K; ++k) {
        int s = slot_ids[k];
        int found = -1;
        for (int j = 0; j < nu; ++j) {
            if (uniq_slots[j] == s && uniq_c0[j] < 0) { found = j; break; }
        }
        if (found >= 0) {
            uniq_c0[found] = k;
        } else {
            uniq_slots[nu] = s;
            uniq_c0[nu] = k;
            uniq_c1[nu] = -1;
            ++nu;
        }
    }
    for (int k = 0; k < K; ++k) {
        int s = slot_ids[K + k];
        int found = -1;
        for (int j = 0; j < nu; ++j) {
            if (uniq_slots[j] == s && uniq_c1[j] < 0) { found = j; break; }
        }
        if (found >= 0) {
            uniq_c1[found] = K + k;
        } else {
            uniq_slots[nu] = s;
            uniq_c0[nu] = -1;
            uniq_c1[nu] = K + k;
            ++nu;
        }
    }
    n_uniq[0] = nu;
}

extern "C" __global__ void moe_q3_sdot4_gate_up_silu_t2_dedup(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sm_ptrs,
    const int* __restrict__ uniq_slots,
    const int* __restrict__ uniq_c0,
    const int* __restrict__ uniq_c1,
    const int* __restrict__ n_uniq,
    const unsigned short* __restrict__ x_bf16,
    float* __restrict__ out_act,
    int K, int H, int I, int ng_h
) {
    int u = blockIdx.y;
    if (u >= n_uniq[0]) return;
    int slot = uniq_slots[u];
    int c0 = uniq_c0[u];
    int c1 = uniq_c1[u];
    bool has0 = (c0 >= 0);
    bool has1 = (c1 >= 0);

    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_xq0 = (unsigned int*)smem_raw;
    float* s_gsc0 = (float*)(smem_raw + H);
    float* s_gsum0 = s_gsc0 + ng_h;
    unsigned char* smem_1 = smem_raw + H + ng_h * 8;
    unsigned int* s_xq1 = (unsigned int*)smem_1;
    float* s_gsc1 = (float*)(smem_1 + H);
    float* s_gsum1 = s_gsc1 + ng_h;

    int g_tid = threadIdx.x >> 3;
    int sub8 = threadIdx.x & 7;
    for (int t_idx = 0; t_idx < 2; ++t_idx) {
        if ((t_idx == 0 && !has0) || (t_idx == 1 && !has1)) continue;
        const unsigned short* x_row = x_bf16 + t_idx * H;
        unsigned int* s_xq = (t_idx == 0) ? s_xq0 : s_xq1;
        float* s_gsc = (t_idx == 0) ? s_gsc0 : s_gsc1;
        float* s_gsum = (t_idx == 0) ? s_gsum0 : s_gsum1;
        for (int g = g_tid; g < ng_h; g += 32) {
            int base = g * 128 + sub8 * 16;
            float vals[16];
            float lmax = 0.0f;
            float lsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float v = bf16_to_f32(x_row[base + j]);
                vals[j] = v;
                lsum += v;
                float av = v < 0.0f ? -v : v;
                if (av > lmax) lmax = av;
            }
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                float om = __shfl_xor(lmax, off, 8);
                if (om > lmax) lmax = om;
                lsum += __shfl_xor(lsum, off, 8);
            }
            float sc = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;
            float inv_sc = 1.0f / sc;
            if (sub8 == 0) { s_gsc[g] = sc; s_gsum[g] = lsum; }
            int qbase = g * 32 + sub8 * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int q0 = (int)__builtin_rintf(vals[k*4+0] * inv_sc);
                int q1 = (int)__builtin_rintf(vals[k*4+1] * inv_sc);
                int q2 = (int)__builtin_rintf(vals[k*4+2] * inv_sc);
                int q3 = (int)__builtin_rintf(vals[k*4+3] * inv_sc);
                q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
                q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
                q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
                q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
                s_xq[qbase + k] = ((unsigned int)(q0 & 0xFF))
                                | (((unsigned int)(q1 & 0xFF)) << 8)
                                | (((unsigned int)(q2 & 0xFF)) << 16)
                                | (((unsigned int)(q3 & 0xFF)) << 24);
            }
        }
    }
    __syncthreads();

    int local_pair = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int ch = lane16 & 3;
    int g0 = lane16 >> 2;
    int row0 = blockIdx.x * 32 + local_pair * 2;
    int row1 = row0 + 1;
    if (row0 >= I) return;

    const unsigned int* qw = (const unsigned int*)qw_ptrs[slot];
    const half_t* sm = (const half_t*)sm_ptrs[slot];
    int row_stride_w = ng_h * 12;
    int row_stride_sm = ng_h * 2;
    const unsigned int* qw_g0 = qw + (unsigned long long)row0 * row_stride_w;
    const half_t* sm_g0 = sm + (unsigned long long)row0 * row_stride_sm;
    const unsigned int* qw_u0 = qw + (unsigned long long)(row0 + I) * row_stride_w;
    const half_t* sm_u0 = sm + (unsigned long long)(row0 + I) * row_stride_sm;
    const unsigned int* qw_g1 = (row1 < I) ? (qw + (unsigned long long)row1 * row_stride_w) : qw_g0;
    const half_t* sm_g1 = (row1 < I) ? (sm + (unsigned long long)row1 * row_stride_sm) : sm_g0;
    const unsigned int* qw_u1 = (row1 < I) ? (qw + (unsigned long long)(row1 + I) * row_stride_w) : qw_u0;
    const half_t* sm_u1 = (row1 < I) ? (sm + (unsigned long long)(row1 + I) * row_stride_sm) : sm_u0;

    if (has0 && has1) {
        float ag0_0 = 0.0f, au0_0 = 0.0f, ag1_0 = 0.0f, au1_0 = 0.0f;
        float ag0_1 = 0.0f, au0_1 = 0.0f, ag1_1 = 0.0f, au1_1 = 0.0f;
        for (int g = g0; g < ng_h; g += 4) {
            const unsigned int* xp0 = s_xq0 + g * 32 + ch * 8;
            const unsigned int* xp1 = s_xq1 + g * 32 + ch * 8;
            unsigned int xr0[8], xr1[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) { xr0[k] = xp0[k]; xr1[k] = xp1[k]; }
            float xsc0 = s_gsc0[g], xsc1 = s_gsc1[g];
            float xsum0 = (ch == 0) ? s_gsum0[g] : 0.0f;
            float xsum1 = (ch == 0) ? s_gsum1[g] : 0.0f;
            int woff = g * 12 + ch * 3;
            int d0, d1;

            dot32_q3_sdot4_t2(qw_g0[woff], qw_g0[woff+1], qw_g0[woff+2], xr0, xr1, d0, d1);
            ag0_0 = __fmaf_rn((float)d0, (float)sm_g0[g*2] * xsc0, ag0_0);
            ag0_0 = __fmaf_rn((float)sm_g0[g*2+1], xsum0, ag0_0);
            ag0_1 = __fmaf_rn((float)d1, (float)sm_g0[g*2] * xsc1, ag0_1);
            ag0_1 = __fmaf_rn((float)sm_g0[g*2+1], xsum1, ag0_1);

            dot32_q3_sdot4_t2(qw_u0[woff], qw_u0[woff+1], qw_u0[woff+2], xr0, xr1, d0, d1);
            au0_0 = __fmaf_rn((float)d0, (float)sm_u0[g*2] * xsc0, au0_0);
            au0_0 = __fmaf_rn((float)sm_u0[g*2+1], xsum0, au0_0);
            au0_1 = __fmaf_rn((float)d1, (float)sm_u0[g*2] * xsc1, au0_1);
            au0_1 = __fmaf_rn((float)sm_u0[g*2+1], xsum1, au0_1);

            if (row1 < I) {
                dot32_q3_sdot4_t2(qw_g1[woff], qw_g1[woff+1], qw_g1[woff+2], xr0, xr1, d0, d1);
                ag1_0 = __fmaf_rn((float)d0, (float)sm_g1[g*2] * xsc0, ag1_0);
                ag1_0 = __fmaf_rn((float)sm_g1[g*2+1], xsum0, ag1_0);
                ag1_1 = __fmaf_rn((float)d1, (float)sm_g1[g*2] * xsc1, ag1_1);
                ag1_1 = __fmaf_rn((float)sm_g1[g*2+1], xsum1, ag1_1);

                dot32_q3_sdot4_t2(qw_u1[woff], qw_u1[woff+1], qw_u1[woff+2], xr0, xr1, d0, d1);
                au1_0 = __fmaf_rn((float)d0, (float)sm_u1[g*2] * xsc0, au1_0);
                au1_0 = __fmaf_rn((float)sm_u1[g*2+1], xsum0, au1_0);
                au1_1 = __fmaf_rn((float)d1, (float)sm_u1[g*2] * xsc1, au1_1);
                au1_1 = __fmaf_rn((float)sm_u1[g*2+1], xsum1, au1_1);
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            ag0_0 += __shfl_down(ag0_0, off, 16); au0_0 += __shfl_down(au0_0, off, 16);
            ag1_0 += __shfl_down(ag1_0, off, 16); au1_0 += __shfl_down(au1_0, off, 16);
            ag0_1 += __shfl_down(ag0_1, off, 16); au0_1 += __shfl_down(au0_1, off, 16);
            ag1_1 += __shfl_down(ag1_1, off, 16); au1_1 += __shfl_down(au1_1, off, 16);
        }
        if (lane16 == 0) {
            out_act[c0 * I + row0] = (ag0_0 / (1.0f + __expf(-ag0_0))) * au0_0;
            out_act[c1 * I + row0] = (ag0_1 / (1.0f + __expf(-ag0_1))) * au0_1;
            if (row1 < I) {
                out_act[c0 * I + row1] = (ag1_0 / (1.0f + __expf(-ag1_0))) * au1_0;
                out_act[c1 * I + row1] = (ag1_1 / (1.0f + __expf(-ag1_1))) * au1_1;
            }
        }
    } else {
        int c_only = has0 ? c0 : c1;
        const unsigned int* s_xq_s = has0 ? s_xq0 : s_xq1;
        const float* s_gsc_s = has0 ? s_gsc0 : s_gsc1;
        const float* s_gsum_s = has0 ? s_gsum0 : s_gsum1;
        float acc_g0 = 0.0f, acc_u0 = 0.0f, acc_g1 = 0.0f, acc_u1 = 0.0f;
        for (int g = g0; g < ng_h; g += 4) {
            const unsigned int* xq8 = s_xq_s + g * 32 + ch * 8;
            unsigned int xr[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) xr[k] = xq8[k];
            float xsc = s_gsc_s[g];
            float xsum = (ch == 0) ? s_gsum_s[g] : 0.0f;
            int woff = g * 12 + ch * 3;
            int dg0_s = dot32_q3_sdot4(qw_g0[woff], qw_g0[woff+1], qw_g0[woff+2], xr);
            acc_g0 = __fmaf_rn((float)dg0_s, (float)sm_g0[g*2] * xsc, acc_g0);
            acc_g0 = __fmaf_rn((float)sm_g0[g*2+1], xsum, acc_g0);
            int du0_s = dot32_q3_sdot4(qw_u0[woff], qw_u0[woff+1], qw_u0[woff+2], xr);
            acc_u0 = __fmaf_rn((float)du0_s, (float)sm_u0[g*2] * xsc, acc_u0);
            acc_u0 = __fmaf_rn((float)sm_u0[g*2+1], xsum, acc_u0);
            if (row1 < I) {
                int dg1_s = dot32_q3_sdot4(qw_g1[woff], qw_g1[woff+1], qw_g1[woff+2], xr);
                acc_g1 = __fmaf_rn((float)dg1_s, (float)sm_g1[g*2] * xsc, acc_g1);
                acc_g1 = __fmaf_rn((float)sm_g1[g*2+1], xsum, acc_g1);
                int du1_s = dot32_q3_sdot4(qw_u1[woff], qw_u1[woff+1], qw_u1[woff+2], xr);
                acc_u1 = __fmaf_rn((float)du1_s, (float)sm_u1[g*2] * xsc, acc_u1);
                acc_u1 = __fmaf_rn((float)sm_u1[g*2+1], xsum, acc_u1);
            }
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            acc_g0 += __shfl_down(acc_g0, off, 16); acc_u0 += __shfl_down(acc_u0, off, 16);
            acc_g1 += __shfl_down(acc_g1, off, 16); acc_u1 += __shfl_down(acc_u1, off, 16);
        }
        if (lane16 == 0) {
            out_act[c_only * I + row0] = (acc_g0 / (1.0f + __expf(-acc_g0))) * acc_u0;
            if (row1 < I) {
                out_act[c_only * I + row1] = (acc_g1 / (1.0f + __expf(-acc_g1))) * acc_u1;
            }
        }
    }
}

extern "C" __global__ void moe_q3_sdot4_down_weighted_sum_t2_dedup(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sm_ptrs,
    const int* __restrict__ uniq_slots,
    const int* __restrict__ uniq_c0,
    const int* __restrict__ uniq_c1,
    const int* __restrict__ n_uniq,
    const float* __restrict__ topk_weights, // [2*K] fp32
    const float* __restrict__ act_in,       // [2*K, I] fp32
    unsigned short* __restrict__ out_bf16,  // [2, H] bf16
    int K, int H, int I, int ng_i
) {
    extern __shared__ unsigned char smem_raw[];
    int C = 2 * K;
    unsigned int* s_aq = (unsigned int*)smem_raw;
    float* s_gsc = (float*)(smem_raw + C * I);
    float* s_gsum = s_gsc + C * ng_i;

    int kg_tid = threadIdx.x >> 5;
    int sub32 = threadIdx.x & 31;
    int total_kg = C * ng_i;
    for (int kg = kg_tid; kg < total_kg; kg += 8) {
        int c = kg / ng_i;
        int g = kg - c * ng_i;
        const float* a_row = act_in + (unsigned long long)c * I;
        int base = g * 128 + sub32 * 4;
        float v0 = a_row[base + 0], v1 = a_row[base + 1], v2 = a_row[base + 2], v3 = a_row[base + 3];
        float lsum = v0 + v1 + v2 + v3;
        float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
            lsum += __shfl_xor(lsum, off, 32);
        }
        float sc = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        if (sub32 == 0) {
            s_gsc[kg] = sc;
            s_gsum[kg] = lsum;
        }
        int q0 = (int)__builtin_rintf(v0 * inv_sc);
        int q1 = (int)__builtin_rintf(v1 * inv_sc);
        int q2 = (int)__builtin_rintf(v2 * inv_sc);
        int q3 = (int)__builtin_rintf(v3 * inv_sc);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        s_aq[kg * 32 + sub32] = ((unsigned int)(q0 & 0xFF))
                              | (((unsigned int)(q1 & 0xFF)) << 8)
                              | (((unsigned int)(q2 & 0xFF)) << 16)
                              | (((unsigned int)(q3 & 0xFF)) << 24);
    }
    __syncthreads();

    int local_q = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int ch = lane16 & 3;
    int g0 = lane16 >> 2;
    int h0 = blockIdx.x * 64 + local_q * 4;
    if (h0 >= H) return;
    int h1 = h0 + 1, h2 = h0 + 2, h3 = h0 + 3;

    int row_stride_w = ng_i * 12;
    int row_stride_sm = ng_i * 2;
    __shared__ float s_p1[16][16][4];
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;

    int nu = n_uniq[0];
    for (int u = 0; u < nu; ++u) {
        int slot = uniq_slots[u];
        int c0 = uniq_c0[u];
        int c1 = uniq_c1[u];
        const unsigned int* qw_base = (const unsigned int*)qw_ptrs[slot];
        const half_t* sm_base = (const half_t*)sm_ptrs[slot];
        const unsigned int* qw0 = qw_base + (unsigned long long)h0 * row_stride_w;
        const half_t* sm0 = sm_base + (unsigned long long)h0 * row_stride_sm;
        const unsigned int* qw1 = (h1 < H) ? (qw_base + (unsigned long long)h1 * row_stride_w) : qw0;
        const half_t* sm1 = (h1 < H) ? (sm_base + (unsigned long long)h1 * row_stride_sm) : sm0;
        const unsigned int* qw2 = (h2 < H) ? (qw_base + (unsigned long long)h2 * row_stride_w) : qw0;
        const half_t* sm2 = (h2 < H) ? (sm_base + (unsigned long long)h2 * row_stride_sm) : sm0;
        const unsigned int* qw3 = (h3 < H) ? (qw_base + (unsigned long long)h3 * row_stride_w) : qw0;
        const half_t* sm3 = (h3 < H) ? (sm_base + (unsigned long long)h3 * row_stride_sm) : sm0;

        if (c0 >= 0 && c1 >= 0) {
            float w0 = topk_weights[c0];
            float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
            float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
            for (int g = g0; g < ng_i; g += 4) {
                int kg0 = c0 * ng_i + g;
                int kg1 = c1 * ng_i + g;
                const unsigned int* ap0 = s_aq + kg0 * 32 + ch * 8;
                const unsigned int* ap1 = s_aq + kg1 * 32 + ch * 8;
                unsigned int ar0[8], ar1[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) { ar0[j] = ap0[j]; ar1[j] = ap1[j]; }
                float gsc0 = s_gsc[kg0], gsc1 = s_gsc[kg1];
                float gsum0 = (ch == 0) ? s_gsum[kg0] : 0.0f;
                float gsum1 = (ch == 0) ? s_gsum[kg1] : 0.0f;
                int woff = g * 12 + ch * 3;
                int d0, d1;

                dot32_q3_sdot4_t2(qw0[woff], qw0[woff + 1], qw0[woff + 2], ar0, ar1, d0, d1);
                a0_0 = __fmaf_rn((float)d0, (float)sm0[g * 2] * gsc0, a0_0);
                a0_0 = __fmaf_rn((float)sm0[g * 2 + 1], gsum0, a0_0);
                a1_0 = __fmaf_rn((float)d1, (float)sm0[g * 2] * gsc1, a1_0);
                a1_0 = __fmaf_rn((float)sm0[g * 2 + 1], gsum1, a1_0);
                if (h1 < H) {
                    dot32_q3_sdot4_t2(qw1[woff], qw1[woff + 1], qw1[woff + 2], ar0, ar1, d0, d1);
                    a0_1 = __fmaf_rn((float)d0, (float)sm1[g * 2] * gsc0, a0_1);
                    a0_1 = __fmaf_rn((float)sm1[g * 2 + 1], gsum0, a0_1);
                    a1_1 = __fmaf_rn((float)d1, (float)sm1[g * 2] * gsc1, a1_1);
                    a1_1 = __fmaf_rn((float)sm1[g * 2 + 1], gsum1, a1_1);
                }
                if (h2 < H) {
                    dot32_q3_sdot4_t2(qw2[woff], qw2[woff + 1], qw2[woff + 2], ar0, ar1, d0, d1);
                    a0_2 = __fmaf_rn((float)d0, (float)sm2[g * 2] * gsc0, a0_2);
                    a0_2 = __fmaf_rn((float)sm2[g * 2 + 1], gsum0, a0_2);
                    a1_2 = __fmaf_rn((float)d1, (float)sm2[g * 2] * gsc1, a1_2);
                    a1_2 = __fmaf_rn((float)sm2[g * 2 + 1], gsum1, a1_2);
                }
                if (h3 < H) {
                    dot32_q3_sdot4_t2(qw3[woff], qw3[woff + 1], qw3[woff + 2], ar0, ar1, d0, d1);
                    a0_3 = __fmaf_rn((float)d0, (float)sm3[g * 2] * gsc0, a0_3);
                    a0_3 = __fmaf_rn((float)sm3[g * 2 + 1], gsum0, a0_3);
                    a1_3 = __fmaf_rn((float)d1, (float)sm3[g * 2] * gsc1, a1_3);
                    a1_3 = __fmaf_rn((float)sm3[g * 2 + 1], gsum1, a1_3);
                }
            }
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                a0_0 += __shfl_down(a0_0, off, 16); a0_1 += __shfl_down(a0_1, off, 16);
                a0_2 += __shfl_down(a0_2, off, 16); a0_3 += __shfl_down(a0_3, off, 16);
                a1_0 += __shfl_down(a1_0, off, 16); a1_1 += __shfl_down(a1_1, off, 16);
                a1_2 += __shfl_down(a1_2, off, 16); a1_3 += __shfl_down(a1_3, off, 16);
            }
            if (lane16 == 0) {
                f0_0 = __fmaf_rn(a0_0, w0, f0_0);
                f0_1 = __fmaf_rn(a0_1, w0, f0_1);
                f0_2 = __fmaf_rn(a0_2, w0, f0_2);
                f0_3 = __fmaf_rn(a0_3, w0, f0_3);
                int k1 = c1 - K;
                s_p1[local_q][k1][0] = a1_0;
                s_p1[local_q][k1][1] = a1_1;
                s_p1[local_q][k1][2] = a1_2;
                s_p1[local_q][k1][3] = a1_3;
            }
        } else {
            int c_only = (c0 >= 0) ? c0 : c1;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int g = g0; g < ng_i; g += 4) {
                int kg = c_only * ng_i + g;
                const unsigned int* aq8_p = s_aq + kg * 32 + ch * 8;
                unsigned int ar[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) ar[j] = aq8_p[j];
                float gsc = s_gsc[kg];
                float gsum = (ch == 0) ? s_gsum[kg] : 0.0f;
                int woff = g * 12 + ch * 3;
                a0 = __fmaf_rn((float)dot32_q3_sdot4(qw0[woff], qw0[woff + 1], qw0[woff + 2], ar), (float)sm0[g * 2] * gsc, a0);
                a0 = __fmaf_rn((float)sm0[g * 2 + 1], gsum, a0);
                if (h1 < H) {
                    a1 = __fmaf_rn((float)dot32_q3_sdot4(qw1[woff], qw1[woff + 1], qw1[woff + 2], ar), (float)sm1[g * 2] * gsc, a1);
                    a1 = __fmaf_rn((float)sm1[g * 2 + 1], gsum, a1);
                }
                if (h2 < H) {
                    a2 = __fmaf_rn((float)dot32_q3_sdot4(qw2[woff], qw2[woff + 1], qw2[woff + 2], ar), (float)sm2[g * 2] * gsc, a2);
                    a2 = __fmaf_rn((float)sm2[g * 2 + 1], gsum, a2);
                }
                if (h3 < H) {
                    a3 = __fmaf_rn((float)dot32_q3_sdot4(qw3[woff], qw3[woff + 1], qw3[woff + 2], ar), (float)sm3[g * 2] * gsc, a3);
                    a3 = __fmaf_rn((float)sm3[g * 2 + 1], gsum, a3);
                }
            }
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                a0 += __shfl_down(a0, off, 16); a1 += __shfl_down(a1, off, 16);
                a2 += __shfl_down(a2, off, 16); a3 += __shfl_down(a3, off, 16);
            }
            if (lane16 == 0) {
                if (c0 >= 0) {
                    float wk = topk_weights[c0];
                    f0_0 = __fmaf_rn(a0, wk, f0_0);
                    f0_1 = __fmaf_rn(a1, wk, f0_1);
                    f0_2 = __fmaf_rn(a2, wk, f0_2);
                    f0_3 = __fmaf_rn(a3, wk, f0_3);
                } else {
                    int k1 = c1 - K;
                    s_p1[local_q][k1][0] = a0;
                    s_p1[local_q][k1][1] = a1;
                    s_p1[local_q][k1][2] = a2;
                    s_p1[local_q][k1][3] = a3;
                }
            }
        }
    }

    if (lane16 == 0) {
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;
        for (int k = 0; k < K; ++k) {
            float wk = topk_weights[K + k];
            f1_0 = __fmaf_rn(s_p1[local_q][k][0], wk, f1_0);
            f1_1 = __fmaf_rn(s_p1[local_q][k][1], wk, f1_1);
            f1_2 = __fmaf_rn(s_p1[local_q][k][2], wk, f1_2);
            f1_3 = __fmaf_rn(s_p1[local_q][k][3], wk, f1_3);
        }
        out_bf16[h0] = f32_to_bf16(f0_0);
        out_bf16[H + h0] = f32_to_bf16(f1_0);
        if (h1 < H) { out_bf16[h1] = f32_to_bf16(f0_1); out_bf16[H + h1] = f32_to_bf16(f1_1); }
        if (h2 < H) { out_bf16[h2] = f32_to_bf16(f0_2); out_bf16[H + h2] = f32_to_bf16(f1_2); }
        if (h3 < H) { out_bf16[h3] = f32_to_bf16(f0_3); out_bf16[H + h3] = f32_to_bf16(f1_3); }
    }
}

// =========================================================================
// 37. Fused Q4_G32 -> BF16 Dequantization for Prefill (T > 4)
//     Grid: ((total_u32 + 255) / 256, 1, 1), Block: (256, 1, 1)
// =========================================================================
struct __attribute__((aligned(16))) q4_u32x4 {
    unsigned int a, b, c, d;
};

extern "C" __global__ void q4_g32_dequant_bf16(
    const unsigned int* __restrict__ qw,   // [total_groups * 4] uint32
    const half_t* __restrict__ sm,         // [total_groups * 2] fp16 (scale, min)
    unsigned short* __restrict__ out_bf16, // [total_groups * 32] bf16
    int total_u32
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_u32) return;

    unsigned int u = qw[idx];
    int g = idx >> 2;
    float sc = (float)sm[g * 2];
    float mn = (float)sm[g * 2 + 1];

    unsigned int b0 = u & 0xFFu;
    unsigned int b1 = (u >> 8) & 0xFFu;
    unsigned int b2 = (u >> 16) & 0xFFu;
    unsigned int b3 = (u >> 24) & 0xFFu;

    unsigned short y0 = f32_to_bf16((float)(b0 & 0xFu) * sc + mn);
    unsigned short y1 = f32_to_bf16((float)(b1 & 0xFu) * sc + mn);
    unsigned short y2 = f32_to_bf16((float)(b2 & 0xFu) * sc + mn);
    unsigned short y3 = f32_to_bf16((float)(b3 & 0xFu) * sc + mn);
    unsigned short y4 = f32_to_bf16((float)(b0 >> 4) * sc + mn);
    unsigned short y5 = f32_to_bf16((float)(b1 >> 4) * sc + mn);
    unsigned short y6 = f32_to_bf16((float)(b2 >> 4) * sc + mn);
    unsigned short y7 = f32_to_bf16((float)(b3 >> 4) * sc + mn);

    q4_u32x4 vec;
    vec.a = ((unsigned int)y0) | (((unsigned int)y1) << 16);
    vec.b = ((unsigned int)y2) | (((unsigned int)y3) << 16);
    vec.c = ((unsigned int)y4) | (((unsigned int)y5) << 16);
    vec.d = ((unsigned int)y6) | (((unsigned int)y7) << 16);
    *((q4_u32x4*)(out_bf16 + (unsigned long long)idx * 8)) = vec;
}

// =========================================================================
// 38. Token-Grouped Q3_G128 MoE Prefill (Zero-Sync Tile Builder + GateUp + Down)
// =========================================================================
extern "C" __global__ void moe_q3_build_tiles(
    const int* __restrict__ sorted_eids,
    const int* __restrict__ sorted_cids,
    int* __restrict__ tile_slot,
    int* __restrict__ tile_m,
    int* __restrict__ tile_cids,
    int* __restrict__ n_tiles,
    int C, int M_TILE
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int nt = 0;
    int i = 0;
    while (i < C) {
        int eid = sorted_eids[i];
        int j = 0;
        while (j < M_TILE && (i + j) < C && sorted_eids[i + j] == eid) {
            tile_cids[nt * M_TILE + j] = sorted_cids[i + j];
            ++j;
        }
        tile_slot[nt] = eid;
        tile_m[nt] = j;
        ++nt;
        i += j;
    }
    n_tiles[0] = nt;
}

extern "C" __global__ void moe_q3_sdot4_gate_up_silu_grouped(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sm_ptrs,
    const int* __restrict__ tile_slot,
    const int* __restrict__ tile_m,
    const int* __restrict__ tile_cids,
    const int* __restrict__ n_tiles,
    const unsigned short* __restrict__ x_bf16,
    float* __restrict__ out_act,
    int K, int H, int I, int ng_h, int M_TILE
) {
    int tidx = blockIdx.y;
    if (tidx >= n_tiles[0]) return;

    int m = tile_m[tidx];
    int slot = tile_slot[tidx];
    int h_words = H >> 2;

    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_xq = (unsigned int*)smem_raw;
    float* s_gsc = (float*)(smem_raw + M_TILE * H);
    float* s_gsum = s_gsc + M_TILE * ng_h;

    int g_tid = threadIdx.x >> 3;
    int sub8 = threadIdx.x & 7;
    int total_mg = m * ng_h;
    for (int mg = g_tid; mg < total_mg; mg += 32) {
        int j = mg / ng_h;
        int g = mg - j * ng_h;
        int cid = tile_cids[tidx * M_TILE + j];
        int t = cid / K;
        const unsigned short* x_row = x_bf16 + (unsigned long long)t * H;
        int base = g * 128 + sub8 * 16;
        float vals[16];
        float lmax = 0.0f;
        float lsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float v = bf16_to_f32(x_row[base + k]);
            vals[k] = v;
            lsum += v;
            float av = v < 0.0f ? -v : v;
            if (av > lmax) lmax = av;
        }
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) {
            float om = __shfl_xor(lmax, off, 8);
            if (om > lmax) lmax = om;
            lsum += __shfl_xor(lsum, off, 8);
        }
        float sc = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        if (sub8 == 0) {
            s_gsc[mg] = sc;
            s_gsum[mg] = lsum;
        }
        int qbase = j * h_words + g * 32 + sub8 * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int q0 = (int)__builtin_rintf(vals[k * 4 + 0] * inv_sc);
            int q1 = (int)__builtin_rintf(vals[k * 4 + 1] * inv_sc);
            int q2 = (int)__builtin_rintf(vals[k * 4 + 2] * inv_sc);
            int q3 = (int)__builtin_rintf(vals[k * 4 + 3] * inv_sc);
            q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
            q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
            q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
            q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
            s_xq[qbase + k] = ((unsigned int)(q0 & 0xFF))
                            | (((unsigned int)(q1 & 0xFF)) << 8)
                            | (((unsigned int)(q2 & 0xFF)) << 16)
                            | (((unsigned int)(q3 & 0xFF)) << 24);
        }
    }
    __syncthreads();

    int local_pair = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int ch = lane16 & 3;
    int g0 = lane16 >> 2;
    int row0 = blockIdx.x * 32 + local_pair * 2;
    int row1 = row0 + 1;
    if (row0 >= I) return;

    const unsigned int* qw = (const unsigned int*)qw_ptrs[slot];
    const half_t* sm = (const half_t*)sm_ptrs[slot];
    int row_stride_w = ng_h * 12;
    int row_stride_sm = ng_h * 2;
    const unsigned int* qw_g0 = qw + (unsigned long long)row0 * row_stride_w;
    const half_t* sm_g0 = sm + (unsigned long long)row0 * row_stride_sm;
    const unsigned int* qw_u0 = qw + (unsigned long long)(row0 + I) * row_stride_w;
    const half_t* sm_u0 = sm + (unsigned long long)(row0 + I) * row_stride_sm;
    bool has_r1 = (row1 < I);
    const unsigned int* qw_g1 = has_r1 ? (qw + (unsigned long long)row1 * row_stride_w) : qw_g0;
    const half_t* sm_g1 = has_r1 ? (sm + (unsigned long long)row1 * row_stride_sm) : sm_g0;
    const unsigned int* qw_u1 = has_r1 ? (qw + (unsigned long long)(row1 + I) * row_stride_w) : qw_u0;
    const half_t* sm_u1 = has_r1 ? (sm + (unsigned long long)(row1 + I) * row_stride_sm) : sm_u0;

    float ag0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ag1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float au1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = g0; g < ng_h; g += 4) {
        int woff = g * 12 + ch * 3;
        unsigned int wg0_0 = qw_g0[woff], wg0_1 = qw_g0[woff + 1], wg0_2 = qw_g0[woff + 2];
        unsigned int wu0_0 = qw_u0[woff], wu0_1 = qw_u0[woff + 1], wu0_2 = qw_u0[woff + 2];
        float sg0_sc = (float)sm_g0[g * 2], sg0_mn = (float)sm_g0[g * 2 + 1];
        float su0_sc = (float)sm_u0[g * 2], su0_mn = (float)sm_u0[g * 2 + 1];

        unsigned int wg1_0 = 0, wg1_1 = 0, wg1_2 = 0, wu1_0 = 0, wu1_1 = 0, wu1_2 = 0;
        float sg1_sc = 0.0f, sg1_mn = 0.0f, su1_sc = 0.0f, su1_mn = 0.0f;
        if (has_r1) {
            wg1_0 = qw_g1[woff]; wg1_1 = qw_g1[woff + 1]; wg1_2 = qw_g1[woff + 2];
            wu1_0 = qw_u1[woff]; wu1_1 = qw_u1[woff + 1]; wu1_2 = qw_u1[woff + 2];
            sg1_sc = (float)sm_g1[g * 2]; sg1_mn = (float)sm_g1[g * 2 + 1];
            su1_sc = (float)sm_u1[g * 2]; su1_mn = (float)sm_u1[g * 2 + 1];
        }

        for (int j = 0; j < m; ++j) {
            const unsigned int* xq8 = s_xq + j * h_words + g * 32 + ch * 8;
            unsigned int xr[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) xr[k] = xq8[k];
            int mg = j * ng_h + g;
            float xsc = s_gsc[mg];
            float xsum = (ch == 0) ? s_gsum[mg] : 0.0f;

            ag0[j] = __fmaf_rn((float)dot32_q3_sdot4(wg0_0, wg0_1, wg0_2, xr), sg0_sc * xsc, ag0[j]);
            ag0[j] = __fmaf_rn(sg0_mn, xsum, ag0[j]);
            au0[j] = __fmaf_rn((float)dot32_q3_sdot4(wu0_0, wu0_1, wu0_2, xr), su0_sc * xsc, au0[j]);
            au0[j] = __fmaf_rn(su0_mn, xsum, au0[j]);
            if (has_r1) {
                ag1[j] = __fmaf_rn((float)dot32_q3_sdot4(wg1_0, wg1_1, wg1_2, xr), sg1_sc * xsc, ag1[j]);
                ag1[j] = __fmaf_rn(sg1_mn, xsum, ag1[j]);
                au1[j] = __fmaf_rn((float)dot32_q3_sdot4(wu1_0, wu1_1, wu1_2, xr), su1_sc * xsc, au1[j]);
                au1[j] = __fmaf_rn(su1_mn, xsum, au1[j]);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= m) break;
        float vg0 = ag0[j], vu0 = au0[j], vg1 = ag1[j], vu1 = au1[j];
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            vg0 += __shfl_down(vg0, off, 16); vu0 += __shfl_down(vu0, off, 16);
            vg1 += __shfl_down(vg1, off, 16); vu1 += __shfl_down(vu1, off, 16);
        }
        if (lane16 == 0) {
            int cid = tile_cids[tidx * M_TILE + j];
            out_act[(unsigned long long)cid * I + row0] = (vg0 / (1.0f + __expf(-vg0))) * vu0;
            if (has_r1) {
                out_act[(unsigned long long)cid * I + row1] = (vg1 / (1.0f + __expf(-vg1))) * vu1;
            }
        }
    }
}

extern "C" __global__ void moe_q3_sdot4_down_grouped(
    const unsigned long long* __restrict__ qw_ptrs,
    const unsigned long long* __restrict__ sm_ptrs,
    const int* __restrict__ tile_slot,
    const int* __restrict__ tile_m,
    const int* __restrict__ tile_cids,
    const int* __restrict__ n_tiles,
    const float* __restrict__ topk_weights,
    const float* __restrict__ act_in,
    float* __restrict__ pair_out_f32,
    int H, int I, int ng_i, int M_TILE
) {
    int tidx = blockIdx.y;
    if (tidx >= n_tiles[0]) return;

    int m = tile_m[tidx];
    int slot = tile_slot[tidx];
    int i_words = I >> 2;

    extern __shared__ unsigned char smem_raw[];
    unsigned int* s_aq = (unsigned int*)smem_raw;
    float* s_gsc = (float*)(smem_raw + M_TILE * I);
    float* s_gsum = s_gsc + M_TILE * ng_i;

    int kg_tid = threadIdx.x >> 5;
    int sub32 = threadIdx.x & 31;
    int total_jg = m * ng_i;
    for (int jg = kg_tid; jg < total_jg; jg += 8) {
        int j = jg / ng_i;
        int g = jg - j * ng_i;
        int cid = tile_cids[tidx * M_TILE + j];
        const float* a_row = act_in + (unsigned long long)cid * I;
        int base = g * 128 + sub32 * 4;
        float v0 = a_row[base + 0], v1 = a_row[base + 1], v2 = a_row[base + 2], v3 = a_row[base + 3];
        float lsum = v0 + v1 + v2 + v3;
        float lmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));
            lsum += __shfl_xor(lsum, off, 32);
        }
        float sc = (lmax > 1e-8f) ? (lmax / 127.0f) : 1.0f;
        float inv_sc = 1.0f / sc;
        if (sub32 == 0) {
            s_gsc[jg] = sc;
            s_gsum[jg] = lsum;
        }
        int q0 = (int)__builtin_rintf(v0 * inv_sc);
        int q1 = (int)__builtin_rintf(v1 * inv_sc);
        int q2 = (int)__builtin_rintf(v2 * inv_sc);
        int q3 = (int)__builtin_rintf(v3 * inv_sc);
        q0 = q0 < -127 ? -127 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -127 ? -127 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -127 ? -127 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -127 ? -127 : (q3 > 127 ? 127 : q3);
        s_aq[jg * 32 + sub32] = ((unsigned int)(q0 & 0xFF))
                              | (((unsigned int)(q1 & 0xFF)) << 8)
                              | (((unsigned int)(q2 & 0xFF)) << 16)
                              | (((unsigned int)(q3 & 0xFF)) << 24);
    }
    __syncthreads();

    int local_q = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int ch = lane16 & 3;
    int g0 = lane16 >> 2;
    int h0 = blockIdx.x * 64 + local_q * 4;
    if (h0 >= H) return;
    int h1 = h0 + 1, h2 = h0 + 2, h3 = h0 + 3;

    const unsigned int* qw_base = (const unsigned int*)qw_ptrs[slot];
    const half_t* sm_base = (const half_t*)sm_ptrs[slot];
    int row_stride_w = ng_i * 12;
    int row_stride_sm = ng_i * 2;
    const unsigned int* qw0 = qw_base + (unsigned long long)h0 * row_stride_w;
    const half_t* sm0 = sm_base + (unsigned long long)h0 * row_stride_sm;
    const unsigned int* qw1 = (h1 < H) ? (qw_base + (unsigned long long)h1 * row_stride_w) : qw0;
    const half_t* sm1 = (h1 < H) ? (sm_base + (unsigned long long)h1 * row_stride_sm) : sm0;
    const unsigned int* qw2 = (h2 < H) ? (qw_base + (unsigned long long)h2 * row_stride_w) : qw0;
    const half_t* sm2 = (h2 < H) ? (sm_base + (unsigned long long)h2 * row_stride_sm) : sm0;
    const unsigned int* qw3 = (h3 < H) ? (qw_base + (unsigned long long)h3 * row_stride_w) : qw0;
    const half_t* sm3 = (h3 < H) ? (sm_base + (unsigned long long)h3 * row_stride_sm) : sm0;

    float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float a3[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = g0; g < ng_i; g += 4) {
        int woff = g * 12 + ch * 3;
        unsigned int w00 = qw0[woff], w01 = qw0[woff + 1], w02 = qw0[woff + 2];
        unsigned int w10 = qw1[woff], w11 = qw1[woff + 1], w12 = qw1[woff + 2];
        unsigned int w20 = qw2[woff], w21 = qw2[woff + 1], w22 = qw2[woff + 2];
        unsigned int w30 = qw3[woff], w31 = qw3[woff + 1], w32 = qw3[woff + 2];
        float s0s = (float)sm0[g * 2], s0m = (float)sm0[g * 2 + 1];
        float s1s = (float)sm1[g * 2], s1m = (float)sm1[g * 2 + 1];
        float s2s = (float)sm2[g * 2], s2m = (float)sm2[g * 2 + 1];
        float s3s = (float)sm3[g * 2], s3m = (float)sm3[g * 2 + 1];

        for (int j = 0; j < m; ++j) {
            const unsigned int* aq8 = s_aq + j * i_words + g * 32 + ch * 8;
            unsigned int ar[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) ar[k] = aq8[k];
            int jg = j * ng_i + g;
            float gsc = s_gsc[jg];
            float gsum = (ch == 0) ? s_gsum[jg] : 0.0f;

            a0[j] = __fmaf_rn((float)dot32_q3_sdot4(w00, w01, w02, ar), s0s * gsc, a0[j]);
            a0[j] = __fmaf_rn(s0m, gsum, a0[j]);
            a1[j] = __fmaf_rn((float)dot32_q3_sdot4(w10, w11, w12, ar), s1s * gsc, a1[j]);
            a1[j] = __fmaf_rn(s1m, gsum, a1[j]);
            a2[j] = __fmaf_rn((float)dot32_q3_sdot4(w20, w21, w22, ar), s2s * gsc, a2[j]);
            a2[j] = __fmaf_rn(s2m, gsum, a2[j]);
            a3[j] = __fmaf_rn((float)dot32_q3_sdot4(w30, w31, w32, ar), s3s * gsc, a3[j]);
            a3[j] = __fmaf_rn(s3m, gsum, a3[j]);
        }
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= m) break;
        float v0 = a0[j], v1 = a1[j], v2 = a2[j], v3 = a3[j];
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            v0 += __shfl_down(v0, off, 16);
            v1 += __shfl_down(v1, off, 16);
            v2 += __shfl_down(v2, off, 16);
            v3 += __shfl_down(v3, off, 16);
        }
        if (lane16 == 0) {
            int cid = tile_cids[tidx * M_TILE + j];
            float wk = topk_weights[cid];
            float* dst = pair_out_f32 + (unsigned long long)cid * H;
            dst[h0] = v0 * wk;
            if (h1 < H) dst[h1] = v1 * wk;
            if (h2 < H) dst[h2] = v2 * wk;
            if (h3 < H) dst[h3] = v3 * wk;
        }
    }
}

// =========================================================================
// 39. PHOTON Level-1 Leaf Block Routing Kernel (T=1, nkvh blocks x 256)
// =========================================================================
extern "C" __global__ void attn_photon_l1_leaf_route_t1(
    const unsigned short* __restrict__ q_rot,        // [nqh, hd] bf16
    const unsigned short* __restrict__ l1_kv,        // [nkvh, cap_l1, a1, 2*hd] bf16
    const float* __restrict__ l1_meta,               // [nkvh, cap_l1, 2, a1] fp32
    const unsigned char* __restrict__ open_g_mask,   // [nkvh, mask_stride] uint8 or NULL
    unsigned char* __restrict__ open_leaf_mask,      // [nkvh, leaf_mask_stride] uint8
    int kv_groups, int hd, int num_l1, int cap_l1, int a1,
    int num_l2, int l2_group_blocks, int tail_l1_start, int k_leaf,
    int mask_stride, int leaf_mask_stride, float scaling, float radius_gamma
) {
    int kv_h = blockIdx.x;
    int d = threadIdx.x;
    int wave = d >> 5;
    int lane = d & 31;

    __shared__ float s_w[8];
    __shared__ int s_wi[8];
    __shared__ float s_qng[16];
    __shared__ int s_cand[512];
    __shared__ float s_scores[512];
    __shared__ int s_n_cand;
    __shared__ float s_q[16][192];

    for (int b = d; b < num_l1; b += 256) {
        open_leaf_mask[(unsigned long long)kv_h * leaf_mask_stride + b] = 0;
    }
    if (d == 0) {
        int nc = 0;
        if (num_l2 > 0 && open_g_mask != 0) {
            for (int g2 = 0; g2 < num_l2; ++g2) {
                if (open_g_mask[(unsigned long long)kv_h * mask_stride + g2]) {
                    int b0 = g2 * l2_group_blocks;
                    int b1 = b0 + l2_group_blocks;
                    for (int b = b0; b < b1 && b < num_l1; ++b) {
                        if (nc < 512) s_cand[nc++] = b;
                    }
                }
            }
        }
        for (int b = tail_l1_start; b < num_l1; ++b) {
            if (nc < 512) s_cand[nc++] = b;
        }
        s_n_cand = nc;
    }

    int n_cand;
    if (hd == 256 && kv_groups <= 16) {
        for (int g = wave; g < kv_groups; g += 8) {
            float qv[8];
            float sq = 0.0f;
            if (lane >= 8) {
                uint4 qu4 = ((const uint4*)(q_rot + (kv_h * kv_groups + g) * 256))[lane];
                unpack_u4_bf16(qu4, qv);
                int col_base = (lane - 8) * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_q[g][col_base + i] = qv[i] * scaling;
                    sq += qv[i] * qv[i];
                }
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sq += __shfl_down(sq, off, 32);
            if (lane == 0) s_qng[g] = sqrtf(sq) * radius_gamma;
        }
        __syncthreads();
        n_cand = s_n_cand;

        for (int ci = wave; ci < n_cand; ci += 8) {
            int b = s_cand[ci];
            float best = -1e30f;
            for (int a = 0; a < a1; ++a) {
                unsigned long long kv_off_u4 = ((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 64;
                unsigned long long r_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2 + 1) * a1 + a;
                float kv[8];
                if (lane >= 8) {
                    uint4 ku4 = ((const uint4*)l1_kv)[kv_off_u4 + lane];
                    unpack_u4_bf16(ku4, kv);
                }
                float rv = l1_meta[r_off];
                for (int g = 0; g < kv_groups; ++g) {
                    float p = 0.0f;
                    if (lane >= 8) {
                        int col_base = (lane - 8) * 8;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) p += s_q[g][col_base + i] * kv[i];
                    }
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) p += __shfl_down(p, off, 32);
                    if (lane == 0) {
                        float sc = p + s_qng[g] * rv;
                        if (sc > best) best = sc;
                    }
                }
            }
            if (lane == 0) s_scores[ci] = best;
        }
        __syncthreads();
    } else {
        __syncthreads();
        n_cand = s_n_cand;

        int nope_start = (hd > 64) ? 64 : 0;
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

        for (int ci = 0; ci < n_cand; ++ci) {
            int b = s_cand[ci];
            float best = -1e30f;
            for (int a = 0; a < a1; ++a) {
                unsigned long long kv_off = ((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 2 * hd;
                unsigned long long r_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2 + 1) * a1 + a;
                float kv = in_nope ? bf16_to_f32(l1_kv[kv_off + d]) : 0.0f;
                float rv = l1_meta[r_off];
                for (int g = 0; g < kv_groups; ++g) {
                    float p = (d < hd) ? (q_reg[g] * kv) : 0.0f;
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) p += __shfl_down(p, off, 32);
                    if (lane == 0) s_w[wave] = p;
                    __syncthreads();
                    if (d == 0) {
                        float dot = s_w[0] + s_w[1] + s_w[2] + s_w[3] + s_w[4] + s_w[5] + s_w[6] + s_w[7];
                        float sc = dot + s_qng[g] * rv;
                        if (sc > best) best = sc;
                    }
                    __syncthreads();
                }
            }
            if (d == 0) s_scores[ci] = best;
            __syncthreads();
        }
    }

    int k_eff = (k_leaf < n_cand) ? k_leaf : n_cand;
    for (int k = 0; k < k_eff; ++k) {
        float sv = (d < n_cand) ? s_scores[d] : -1e38f;
        int si = d;
        if (d + 256 < n_cand) {
            float sv2 = s_scores[d + 256];
            if (sv2 > sv) { sv = sv2; si = d + 256; }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_down(sv, off, 32);
            int oi = __shfl_down(si, off, 32);
            if (ov > sv || (ov == sv && oi < si)) { sv = ov; si = oi; }
        }
        if (lane == 0) { s_w[wave] = sv; s_wi[wave] = si; }
        __syncthreads();
        if (d == 0) {
            float bv = s_w[0];
            int bi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_w[w] > bv || (s_w[w] == bv && s_wi[w] < bi)) { bv = s_w[w]; bi = s_wi[w]; }
            }
            if (bi >= 0 && bi < n_cand) {
                open_leaf_mask[(unsigned long long)kv_h * leaf_mask_stride + s_cand[bi]] = 1;
                s_scores[bi] = -1e38f;
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// 40. Fused PHOTON GQA Decode with Selective Leaf Expansion (T=1)
//     Grid: (nqh, 1, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void attn_photon_gqa_leaf_gate_t1(
    const unsigned short* __restrict__ q_rot,          // [nqh, hd] bf16
    const unsigned short* __restrict__ k_rot,          // [nkvh, hd] bf16
    const unsigned short* __restrict__ qkv_buf,        // gate + v_new
    unsigned short* __restrict__ exact_k,              // [nkvh, exact_cap, hd] bf16
    unsigned short* __restrict__ exact_v,              // [nkvh, exact_cap, hd] bf16
    float* __restrict__ exact_lw,                      // [exact_cap] fp32
    const unsigned short* __restrict__ l1_kv,          // [nkvh, cap_l1, a1, 2*hd] bf16 or NULL
    const float* __restrict__ l1_meta,                 // [nkvh, cap_l1, 2, a1] fp32 or NULL
    const unsigned short* __restrict__ leaf_kv,        // [nkvh, cap_l1, lbs, 2*hd] bf16 or NULL
    const unsigned short* __restrict__ l2_k,           // [nkvh, cap_l2, a2, hd] bf16 or NULL
    const unsigned short* __restrict__ l2_v,           // [nkvh, cap_l2, a2, hd] bf16 or NULL
    const float* __restrict__ l2_lw,                   // [nkvh, cap_l2, a2] fp32 or NULL
    const unsigned char* __restrict__ open_g_mask,     // [nkvh, mask_stride] uint8 or NULL
    const unsigned char* __restrict__ open_leaf_mask,  // [nkvh, leaf_mask_stride] uint8 or NULL
    unsigned short* __restrict__ out_gated,            // [nqh, hd] bf16
    int nqh, int nkvh, int hd, int exact_cap, int wpos,
    int num_l1, int cap_l1, int a1, int num_l2, int cap_l2, int a2,
    int l2_group_blocks, int tail_l1_start, int leaf_block_size,
    int q_out, int k_out, int mask_stride, int leaf_mask_stride,
    float scaling
) {
    int q_h = blockIdx.x;
    int kv_groups = nqh / nkvh;
    int kv_h = q_h / kv_groups;
    int d = threadIdx.x;
    int wave = d >> 5;
    int lane = d & 31;

    __shared__ float s_w[8];
    __shared__ float s_dot;
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];

    if (hd == 256) {
        uint4 qu4 = ((const uint4*)(q_rot + q_h * 256))[lane];
        float q_s[8];
        unpack_u4_bf16(qu4, q_s);
        #pragma unroll
        for (int i = 0; i < 8; ++i) q_s[i] *= scaling;

        uint4 kn_u4 = make_uint4(0, 0, 0, 0), vn_u4 = make_uint4(0, 0, 0, 0);
        if (wpos >= 0) {
            kn_u4 = ((const uint4*)(k_rot + kv_h * 256))[lane];
            vn_u4 = ((const uint4*)(qkv_buf + q_out + k_out + kv_h * 256))[lane];
            if (wave == 0 && (q_h % kv_groups) == 0) {
                unsigned long long eidx = (unsigned long long)(kv_h * exact_cap + wpos) * 32 + lane;
                ((uint4*)exact_k)[eidx] = kn_u4;
                ((uint4*)exact_v)[eidx] = vn_u4;
            }
            if (q_h == 0 && d == 0) exact_lw[wpos] = 0.0f;
        }

        float m = -1e30f;
        float l = 0.0f;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (int t = wave; t < exact_cap; t += 8) {
            if (t == wpos) {
                wave32_online_step_hd256(q_s, kn_u4, vn_u4, 0.0f, m, l, acc);
            } else {
                float lw = exact_lw[t];
                if (lw < -1e20f) continue;
                unsigned long long eidx = (unsigned long long)(kv_h * exact_cap + t) * 32 + lane;
                wave32_online_step_hd256(
                    q_s, ((const uint4*)exact_k)[eidx], ((const uint4*)exact_v)[eidx], lw, m, l, acc
                );
            }
        }

        int slot = 0;
        if (num_l2 > 0) {
            for (int g2 = 0; g2 < num_l2; ++g2) {
                unsigned char is_open = open_g_mask[(unsigned long long)kv_h * mask_stride + g2];
                if (!is_open) {
                    for (int a = 0; a < a2; ++a) {
                        if ((slot++ & 7) == wave) {
                            unsigned long long l2_base = (unsigned long long)(kv_h * cap_l2 + g2) * a2 + a;
                            unsigned long long l2_vec = l2_base * 32 + lane;
                            wave32_online_step_hd256(
                                q_s, ((const uint4*)l2_k)[l2_vec], ((const uint4*)l2_v)[l2_vec], l2_lw[l2_base], m, l, acc
                            );
                        }
                    }
                } else {
                    int b_start = g2 * l2_group_blocks;
                    int b_end = b_start + l2_group_blocks;
                    for (int b = b_start; b < b_end; ++b) {
                        unsigned char is_leaf = (open_leaf_mask != 0 && leaf_kv != 0)
                            ? open_leaf_mask[(unsigned long long)kv_h * leaf_mask_stride + b]
                            : 0;
                        if (is_leaf) {
                            for (int tl = wave; tl < leaf_block_size; tl += 8) {
                                unsigned long long lv_off = ((unsigned long long)(kv_h * cap_l1 + b) * leaf_block_size + tl) * 64;
                                wave32_online_step_hd256(
                                    q_s, ((const uint4*)leaf_kv)[lv_off + lane], ((const uint4*)leaf_kv)[lv_off + 32 + lane],
                                    0.0f, m, l, acc
                                );
                            }
                        } else {
                            for (int a = 0; a < a1; ++a) {
                                if ((slot++ & 7) == wave) {
                                    unsigned long long kv_off = ((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 64;
                                    unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                                    wave32_online_step_hd256(
                                        q_s, ((const uint4*)l1_kv)[kv_off + lane], ((const uint4*)l1_kv)[kv_off + 32 + lane],
                                        l1_meta[meta_off], m, l, acc
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if (tail_l1_start < num_l1) {
            for (int b = tail_l1_start; b < num_l1; ++b) {
                unsigned char is_leaf = (open_leaf_mask != 0 && leaf_kv != 0)
                    ? open_leaf_mask[(unsigned long long)kv_h * leaf_mask_stride + b]
                    : 0;
                if (is_leaf) {
                    for (int tl = wave; tl < leaf_block_size; tl += 8) {
                        unsigned long long lv_off = ((unsigned long long)(kv_h * cap_l1 + b) * leaf_block_size + tl) * 64;
                        wave32_online_step_hd256(
                            q_s, ((const uint4*)leaf_kv)[lv_off + lane], ((const uint4*)leaf_kv)[lv_off + 32 + lane],
                            0.0f, m, l, acc
                        );
                    }
                } else {
                    for (int a = 0; a < a1; ++a) {
                        if ((slot++ & 7) == wave) {
                            unsigned long long kv_off = ((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 64;
                            unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                            wave32_online_step_hd256(
                                q_s, ((const uint4*)l1_kv)[kv_off + lane], ((const uint4*)l1_kv)[kv_off + 32 + lane],
                                l1_meta[meta_off], m, l, acc
                            );
                        }
                    }
                }
            }
        }

        wave32_merge_gate_hd256(q_h, d, wave, lane, m, l, acc, qkv_buf, out_gated, s_m, s_l, s_acc);
        return;
    }

    float q_s = (d < hd) ? (bf16_to_f32(q_rot[q_h * hd + d]) * scaling) : 0.0f;
    unsigned short kn_bf = 0, vn_bf = 0;
    if (wpos >= 0 && d < hd) {
        kn_bf = k_rot[kv_h * hd + d];
        vn_bf = qkv_buf[q_out + k_out + kv_h * hd + d];
        if ((q_h % kv_groups) == 0) {
            unsigned long long eidx = ((unsigned long long)(kv_h * exact_cap + wpos) * hd + d);
            exact_k[eidx] = kn_bf;
            exact_v[eidx] = vn_bf;
        }
        if (q_h == 0 && d == 0) {
            exact_lw[wpos] = 0.0f;
        }
    }

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    // 1. Exact (Sink + Recent ring)
    for (int t = 0; t < exact_cap; ++t) {
        if (t == wpos) {
            photon_online_step(
                q_s, (d < hd) ? bf16_to_f32(kn_bf) : 0.0f, (d < hd) ? bf16_to_f32(vn_bf) : 0.0f, 0.0f,
                d, hd, wave, lane, s_w, s_dot, m, l, acc
            );
        } else {
            float lw = exact_lw[t];
            if (lw < -1e20f) continue;
            unsigned long long eidx = ((unsigned long long)(kv_h * exact_cap + t) * hd + d);
            float kval = (d < hd) ? bf16_to_f32(exact_k[eidx]) : 0.0f;
            float vval = (d < hd) ? bf16_to_f32(exact_v[eidx]) : 0.0f;
            photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
        }
    }

    // 2. Level 2 groups: closed -> attend L2 atoms; open -> attend L1 atoms or expanded Leaf tokens
    if (num_l2 > 0) {
        for (int g2 = 0; g2 < num_l2; ++g2) {
            unsigned char is_open = open_g_mask[(unsigned long long)kv_h * mask_stride + g2];
            if (!is_open) {
                for (int a = 0; a < a2; ++a) {
                    unsigned long long l2_base = (unsigned long long)(kv_h * cap_l2 + g2) * a2 + a;
                    float lw = l2_lw[l2_base];
                    float kval = (d < hd) ? bf16_to_f32(l2_k[l2_base * hd + d]) : 0.0f;
                    float vval = (d < hd) ? bf16_to_f32(l2_v[l2_base * hd + d]) : 0.0f;
                    photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
                }
            } else {
                int b_start = g2 * l2_group_blocks;
                int b_end = b_start + l2_group_blocks;
                for (int b = b_start; b < b_end; ++b) {
                    unsigned char is_leaf = (open_leaf_mask != 0 && leaf_kv != 0)
                        ? open_leaf_mask[(unsigned long long)kv_h * leaf_mask_stride + b]
                        : 0;
                    if (is_leaf) {
                        for (int tl = 0; tl < leaf_block_size; ++tl) {
                            unsigned long long lv_off = (((unsigned long long)(kv_h * cap_l1 + b) * leaf_block_size + tl) * 2 * hd);
                            float kval = (d < hd) ? bf16_to_f32(leaf_kv[lv_off + d]) : 0.0f;
                            float vval = (d < hd) ? bf16_to_f32(leaf_kv[lv_off + hd + d]) : 0.0f;
                            photon_online_step(q_s, kval, vval, 0.0f, d, hd, wave, lane, s_w, s_dot, m, l, acc);
                        }
                    } else {
                        for (int a = 0; a < a1; ++a) {
                            unsigned long long kv_off = (((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 2 * hd);
                            unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                            float lw = l1_meta[meta_off];
                            float kval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + d]) : 0.0f;
                            float vval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + hd + d]) : 0.0f;
                            photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
                        }
                    }
                }
            }
        }
    }

    // 3. Tail L1 blocks (with selective Leaf expansion)
    if (tail_l1_start < num_l1) {
        for (int b = tail_l1_start; b < num_l1; ++b) {
            unsigned char is_leaf = (open_leaf_mask != 0 && leaf_kv != 0)
                ? open_leaf_mask[(unsigned long long)kv_h * leaf_mask_stride + b]
                : 0;
            if (is_leaf) {
                for (int tl = 0; tl < leaf_block_size; ++tl) {
                    unsigned long long lv_off = (((unsigned long long)(kv_h * cap_l1 + b) * leaf_block_size + tl) * 2 * hd);
                    float kval = (d < hd) ? bf16_to_f32(leaf_kv[lv_off + d]) : 0.0f;
                    float vval = (d < hd) ? bf16_to_f32(leaf_kv[lv_off + hd + d]) : 0.0f;
                    photon_online_step(q_s, kval, vval, 0.0f, d, hd, wave, lane, s_w, s_dot, m, l, acc);
                }
            } else {
                for (int a = 0; a < a1; ++a) {
                    unsigned long long kv_off = (((unsigned long long)(kv_h * cap_l1 + b) * a1 + a) * 2 * hd);
                    unsigned long long meta_off = ((unsigned long long)(kv_h * cap_l1 + b) * 2) * a1 + a;
                    float lw = l1_meta[meta_off];
                    float kval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + d]) : 0.0f;
                    float vval = (d < hd) ? bf16_to_f32(l1_kv[kv_off + hd + d]) : 0.0f;
                    photon_online_step(q_s, kval, vval, lw, d, hd, wave, lane, s_w, s_dot, m, l, acc);
                }
            }
        }
    }

    if (d < hd) {
        float out_d = (l > 0.0f) ? (acc / l) : 0.0f;
        float gate_d = bf16_to_f32(qkv_buf[q_h * 2 * hd + hd + d]);
        out_gated[q_h * hd + d] = f32_to_bf16(out_d / (1.0f + __expf(-gate_d)));
    }
}

// =========================================================================
// 42. GDN k_split=4 Register-Cached Kernels (T=1 & T=2, k_dim=128, v_dim=128)
// =========================================================================
extern "C" __global__ void gdn_conv1d_qk_l2norm_multiT(
    const unsigned short* __restrict__ gdn_in,   // [T, gdn_in_stride] bf16
    unsigned short* __restrict__ conv_state,     // [C_qkv, state_len] bf16
    unsigned short* __restrict__ save_conv_t0,   // [C_qkv, state_len] bf16 or NULL
    const unsigned short* __restrict__ conv_w,   // [C_qkv, k_sz] bf16
    const unsigned short* __restrict__ conv_b,   // [C_qkv] bf16 or NULL
    float* __restrict__ out_qk_fp32,             // [4, key_dim] fp32: q0, q1, k0, k1
    int T, int gdn_in_stride,
    int num_k_heads, int k_dim, int state_len, int k_sz, int apply_silu
) {
    int hk = blockIdx.x;
    int vi = threadIdx.x;
    int key_dim = num_k_heads * k_dim;
    int wave = vi >> 5;
    int lane = vi & 31;
    __shared__ float s_qk[8];
    __shared__ float q_inv_n, k_inv_n;

    for (int t = 0; t < T; ++t) {
        const unsigned short* g_t = gdn_in + (unsigned long long)t * gdn_in_stride;
        int q_ch = hk * k_dim + vi;
        int k_ch = key_dim + q_ch;
        float qv = (vi < k_dim) ? gdn_conv1d_step_ch(conv_state, g_t[q_ch], conv_w, conv_b, q_ch, state_len, k_sz, apply_silu) : 0.0f;
        float kv = (vi < k_dim) ? gdn_conv1d_step_ch(conv_state, g_t[k_ch], conv_w, conv_b, k_ch, state_len, k_sz, apply_silu) : 0.0f;
        if (t == 0 && save_conv_t0 != 0 && vi < k_dim) {
            unsigned short* qs = conv_state + (unsigned long long)q_ch * state_len;
            unsigned short* qd = save_conv_t0 + (unsigned long long)q_ch * state_len;
            unsigned short* ks = conv_state + (unsigned long long)k_ch * state_len;
            unsigned short* kd_s = save_conv_t0 + (unsigned long long)k_ch * state_len;
            for (int j = 0; j < state_len; ++j) {
                qd[j] = qs[j];
                kd_s[j] = ks[j];
            }
        }
        float qsq = qv * qv;
        float ksq = kv * kv;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            qsq += __shfl_down(qsq, off, 32);
            ksq += __shfl_down(ksq, off, 32);
        }
        if (lane == 0) { s_qk[wave] = qsq; s_qk[4 + wave] = ksq; }
        __syncthreads();
        if (vi == 0) {
            float qs = s_qk[0] + s_qk[1] + s_qk[2] + s_qk[3];
            float ks = s_qk[4] + s_qk[5] + s_qk[6] + s_qk[7];
            q_inv_n = rsqrtf(qs + 1e-6f) * rsqrtf((float)k_dim);
            k_inv_n = rsqrtf(ks + 1e-6f);
        }
        __syncthreads();
        if (vi < k_dim) {
            out_qk_fp32[(unsigned long long)t * key_dim + q_ch] = qv * q_inv_n;
            out_qk_fp32[(unsigned long long)(2 + t) * key_dim + q_ch] = kv * k_inv_n;
        }
        __syncthreads();
    }
}

extern "C" __global__ void gdn_recur_vconv_norm_reg32_t1(
    const unsigned short* __restrict__ gdn_in,
    unsigned short* __restrict__ conv_state,
    const unsigned short* __restrict__ conv_w,
    const unsigned short* __restrict__ conv_b,
    const float* __restrict__ gdn_qk_fp32,
    const float* __restrict__ A_log,
    const unsigned short* __restrict__ dt_bias,
    const unsigned short* __restrict__ norm_w,
    float* __restrict__ rec_state,
    unsigned short* __restrict__ out_bf16,
    int num_k_heads, int num_v_heads, int state_len, int k_sz, int apply_silu,
    int z_off, int b_off, int a_off, float norm_eps, int use_sigmoid_gate
) {
    int hv = blockIdx.x;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;
    int tid = threadIdx.x;
    int vi = tid & 127;
    int ks = tid >> 7;
    int key_dim = num_k_heads * 128;

    __shared__ float sq0[128], sk0[128], s_v0[128];
    __shared__ float s_red[4][128];
    __shared__ float s_obuf[4];
    __shared__ float s_orstd;

    if (ks == 0) {
        int v_ch = key_dim * 2 + hv * 128 + vi;
        s_v0[vi] = gdn_conv1d_step_ch(conv_state, gdn_in[v_ch], conv_w, conv_b, v_ch, state_len, k_sz, apply_silu);
        sq0[vi] = gdn_qk_fp32[hk * 128 + vi];
        sk0[vi] = gdn_qk_fp32[2 * key_dim + hk * 128 + vi];
    }
    __syncthreads();

    float neg_exp_A = -__expf(A_log[hv]);
    float av = bf16_to_f32(gdn_in[a_off + hv]) + bf16_to_f32(dt_bias[hv]);
    float sp = (av > 20.0f) ? av : __logf(1.0f + __expf(av));
    float d0 = __expf(neg_exp_A * sp);
    float bv = bf16_to_f32(gdn_in[b_off + hv]);
    float b0 = 1.0f / (1.0f + __expf(-bv));

    float* st_h = rec_state + (unsigned long long)hv * 128 * 128;
    int k_base = ks * 32;
    float s_reg[32];
    float p_kv0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int ki = k_base + i;
        float sv = st_h[ki * 128 + vi];
        s_reg[i] = sv;
        p_kv0 += sk0[ki] * (sv * d0);
    }
    s_red[ks][vi] = p_kv0;
    __syncthreads();

    float kv_mem0 = s_red[0][vi] + s_red[1][vi] + s_red[2][vi] + s_red[3][vi];
    float delta0 = (s_v0[vi] - kv_mem0) * b0;

    float p_out0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int ki = k_base + i;
        float s0 = s_reg[i] * d0 + sk0[ki] * delta0;
        st_h[ki * 128 + vi] = s0;
        p_out0 += sq0[ki] * s0;
    }
    s_red[ks][vi] = p_out0;
    __syncthreads();

    float out0 = (ks == 0) ? (s_red[0][vi] + s_red[1][vi] + s_red[2][vi] + s_red[3][vi]) : 0.0f;
    float osq = out0 * out0;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) osq += __shfl_down(osq, off, 32);
    if (ks == 0 && (vi & 31) == 0) s_obuf[vi >> 5] = osq;
    __syncthreads();
    if (tid == 0) {
        float ot = s_obuf[0] + s_obuf[1] + s_obuf[2] + s_obuf[3];
        s_orstd = rsqrtf(ot / 128.0f + norm_eps);
    }
    __syncthreads();
    if (ks == 0) {
        float nw = bf16_to_f32(norm_w[vi]);
        float normed = bf16_to_f32(f32_to_bf16(out0 * s_orstd)) * nw;
        float zv = bf16_to_f32(gdn_in[z_off + hv * 128 + vi]);
        float sig_z = 1.0f / (1.0f + __expf(-zv));
        float gate_z = use_sigmoid_gate ? sig_z : (zv * sig_z);
        out_bf16[hv * 128 + vi] = f32_to_bf16(normed * gate_z);
    }
}

extern "C" __global__ void gdn_recur_vconv_norm_reg32_t2(
    const unsigned short* __restrict__ gdn_in,
    unsigned short* __restrict__ conv_state,
    unsigned short* __restrict__ save_conv_t0,
    const unsigned short* __restrict__ conv_w,
    const unsigned short* __restrict__ conv_b,
    const float* __restrict__ gdn_qk_fp32,
    const float* __restrict__ A_log,
    const unsigned short* __restrict__ dt_bias,
    const unsigned short* __restrict__ norm_w,
    float* __restrict__ rec_state,
    float* __restrict__ save_rec_t0,
    unsigned short* __restrict__ out_bf16,
    int gdn_in_stride, int num_k_heads, int num_v_heads, int state_len, int k_sz, int apply_silu,
    int z_off, int b_off, int a_off, float norm_eps, int use_sigmoid_gate
) {
    int hv = blockIdx.x;
    int rep = num_v_heads / num_k_heads;
    int hk = hv / rep;
    int tid = threadIdx.x;
    int vi = tid & 127;
    int ks = tid >> 7;
    int key_dim = num_k_heads * 128;
    int val_dim = num_v_heads * 128;

    const unsigned short* g_t0 = gdn_in;
    const unsigned short* g_t1 = gdn_in + gdn_in_stride;

    __shared__ float sq0[128], sq1[128], sk0[128], sk1[128], s_v0[128], s_v1[128];
    __shared__ float s_red[4][128], s_red2[4][128];
    __shared__ float s_obuf[4];
    __shared__ float s_orstd;

    if (ks == 0) {
        int v_ch = key_dim * 2 + hv * 128 + vi;
        s_v0[vi] = gdn_conv1d_step_ch(conv_state, g_t0[v_ch], conv_w, conv_b, v_ch, state_len, k_sz, apply_silu);
        if (save_conv_t0 != 0) {
            unsigned short* vs = conv_state + (unsigned long long)v_ch * state_len;
            unsigned short* vd = save_conv_t0 + (unsigned long long)v_ch * state_len;
            for (int j = 0; j < state_len; ++j) vd[j] = vs[j];
        }
        s_v1[vi] = gdn_conv1d_step_ch(conv_state, g_t1[v_ch], conv_w, conv_b, v_ch, state_len, k_sz, apply_silu);
        sq0[vi] = gdn_qk_fp32[hk * 128 + vi];
        sq1[vi] = gdn_qk_fp32[key_dim + hk * 128 + vi];
        sk0[vi] = gdn_qk_fp32[2 * key_dim + hk * 128 + vi];
        sk1[vi] = gdn_qk_fp32[3 * key_dim + hk * 128 + vi];
    }
    __syncthreads();

    float neg_exp_A = -__expf(A_log[hv]);
    float dtb = bf16_to_f32(dt_bias[hv]);
    float av0 = bf16_to_f32(g_t0[a_off + hv]) + dtb;
    float sp0 = (av0 > 20.0f) ? av0 : __logf(1.0f + __expf(av0));
    float d0 = __expf(neg_exp_A * sp0);
    float bv0 = bf16_to_f32(g_t0[b_off + hv]);
    float b0 = 1.0f / (1.0f + __expf(-bv0));

    float av1 = bf16_to_f32(g_t1[a_off + hv]) + dtb;
    float sp1 = (av1 > 20.0f) ? av1 : __logf(1.0f + __expf(av1));
    float d1 = __expf(neg_exp_A * sp1);
    float bv1 = bf16_to_f32(g_t1[b_off + hv]);
    float b1 = 1.0f / (1.0f + __expf(-bv1));

    float* st_h = rec_state + (unsigned long long)hv * 128 * 128;
    float* sr0_h = (save_rec_t0 != 0) ? (save_rec_t0 + (unsigned long long)hv * 128 * 128) : 0;
    int k_base = ks * 32;

    float s_reg[32];
    float p_kv0 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int ki = k_base + i;
        float sv = st_h[ki * 128 + vi];
        s_reg[i] = sv;
        p_kv0 += sk0[ki] * (sv * d0);
    }
    s_red[ks][vi] = p_kv0;
    __syncthreads();

    float kv_mem0 = s_red[0][vi] + s_red[1][vi] + s_red[2][vi] + s_red[3][vi];
    float delta0 = (s_v0[vi] - kv_mem0) * b0;

    float p_out0 = 0.0f, p_kv1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int ki = k_base + i;
        float s0 = s_reg[i] * d0 + sk0[ki] * delta0;
        s_reg[i] = s0;
        if (sr0_h != 0) sr0_h[ki * 128 + vi] = s0;
        p_out0 += sq0[ki] * s0;
        p_kv1 += sk1[ki] * (s0 * d1);
    }
    s_red[ks][vi] = p_out0;
    s_red2[ks][vi] = p_kv1;
    __syncthreads();

    float out0 = (ks == 0) ? (s_red[0][vi] + s_red[1][vi] + s_red[2][vi] + s_red[3][vi]) : 0.0f;
    float kv_mem1 = s_red2[0][vi] + s_red2[1][vi] + s_red2[2][vi] + s_red2[3][vi];
    float delta1 = (s_v1[vi] - kv_mem1) * b1;
    __syncthreads();

    float p_out1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int ki = k_base + i;
        float s1 = s_reg[i] * d1 + sk1[ki] * delta1;
        st_h[ki * 128 + vi] = s1;
        p_out1 += sq1[ki] * s1;
    }
    s_red[ks][vi] = p_out1;
    __syncthreads();

    float out1 = (ks == 0) ? (s_red[0][vi] + s_red[1][vi] + s_red[2][vi] + s_red[3][vi]) : 0.0f;
    float nw = (ks == 0) ? bf16_to_f32(norm_w[vi]) : 0.0f;

    float osq0 = out0 * out0;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) osq0 += __shfl_down(osq0, off, 32);
    if (ks == 0 && (vi & 31) == 0) s_obuf[vi >> 5] = osq0;
    __syncthreads();
    if (tid == 0) {
        float ot = s_obuf[0] + s_obuf[1] + s_obuf[2] + s_obuf[3];
        s_orstd = rsqrtf(ot / 128.0f + norm_eps);
    }
    __syncthreads();
    if (ks == 0) {
        float normed = bf16_to_f32(f32_to_bf16(out0 * s_orstd)) * nw;
        float zv = bf16_to_f32(g_t0[z_off + hv * 128 + vi]);
        float sig_z = 1.0f / (1.0f + __expf(-zv));
        float gate_z = use_sigmoid_gate ? sig_z : (zv * sig_z);
        out_bf16[hv * 128 + vi] = f32_to_bf16(normed * gate_z);
    }
    __syncthreads();

    float osq1 = out1 * out1;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) osq1 += __shfl_down(osq1, off, 32);
    if (ks == 0 && (vi & 31) == 0) s_obuf[vi >> 5] = osq1;
    __syncthreads();
    if (tid == 0) {
        float ot = s_obuf[0] + s_obuf[1] + s_obuf[2] + s_obuf[3];
        s_orstd = rsqrtf(ot / 128.0f + norm_eps);
    }
    __syncthreads();
    if (ks == 0) {
        float normed = bf16_to_f32(f32_to_bf16(out1 * s_orstd)) * nw;
        float zv = bf16_to_f32(g_t1[z_off + hv * 128 + vi]);
        float sig_z = 1.0f / (1.0f + __expf(-zv));
        float gate_z = use_sigmoid_gate ? sig_z : (zv * sig_z);
        out_bf16[val_dim + hv * 128 + vi] = f32_to_bf16(normed * gate_z);
    }
}

// =========================================================================
// 43. Batched PHOTON Rollback Mask + Broadcast Add Utilities
// =========================================================================
extern "C" __global__ void photon_mask_exact_lw_batch(
    const unsigned long long* __restrict__ lw_ptrs,
    const int* __restrict__ slots,
    int n_layers
) {
    int tid = threadIdx.x;
    if (tid < n_layers) {
        int s = slots[tid];
        if (s >= 0) {
            ((float*)lw_ptrs[tid])[s] = __int_as_float(0xFF800000u);
        }
    }
}

extern "C" __global__ void add_broadcast_bf16(
    unsigned short* __restrict__ h,
    const unsigned short* __restrict__ ep,
    int T, int hc_c, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * hc_c * H) return;
    int t = idx / (hc_c * H);
    int col = idx % H;
    float v = bf16_to_f32(h[idx]) + bf16_to_f32(ep[t * H + col]);
    h[idx] = f32_to_bf16(v);
}
"""


class HipRuntime:
    """ROCm HIPRTC + AMD HIP ドライバー直接呼び出しシングルトン。"""

    _instance: Optional["HipRuntime"] = None

    def __init__(self, cache_dir: Optional[str] = None):
        self.available = False
        self.arch = ""
        self.hip = None
        self.hiprtc = None
        self.module = ctypes.c_void_p()
        self.funcs: Dict[str, ctypes.c_void_p] = {}
        self._init_error: str = ""
        self._registered_host_ptrs: List[int] = []

        if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
            self._init_error = "ROCm HIP GPU not available"
            return

        try:
            props = torch.cuda.get_device_properties(0)
            self.arch = getattr(props, "gcnArchName", "gfx1103").split(":")[0]
        except Exception:
            self.arch = "gfx1103"

        # Locate _rocm_sdk_core\bin inside active Python environment
        rocm_bin = os.path.join(sys.prefix, "Lib", "site-packages", "_rocm_sdk_core", "bin")
        if not os.path.isdir(rocm_bin):
            for p in sys.path:
                cand = os.path.join(p, "_rocm_sdk_core", "bin")
                if os.path.isdir(cand):
                    rocm_bin = cand
                    break

        if not os.path.isdir(rocm_bin):
            self._init_error = f"_rocm_sdk_core/bin not found near {sys.prefix}"
            return

        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(rocm_bin)

        hip_dlls = sorted(glob.glob(os.path.join(rocm_bin, "amdhip64*.dll")))
        hiprtc_dlls = sorted(glob.glob(os.path.join(rocm_bin, "hiprtc0*.dll"))) or sorted(
            glob.glob(os.path.join(rocm_bin, "hiprtc*.dll"))
        )
        hiprtc_dlls = [d for d in hiprtc_dlls if "builtins" not in os.path.basename(d).lower()]
        if not hip_dlls or not hiprtc_dlls:
            self._init_error = f"HIP DLLs not found in {rocm_bin}"
            return

        self.hip = ctypes.CDLL(hip_dlls[-1])
        self.hiprtc = ctypes.CDLL(hiprtc_dlls[-1])

        # Configure critical ctypes signatures
        self.hip.hipHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        self.hip.hipHostRegister.restype = ctypes.c_int
        self.hip.hipHostGetDevicePointer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        self.hip.hipHostGetDevicePointer.restype = ctypes.c_int
        self.hip.hipHostUnregister.argtypes = [ctypes.c_void_p]
        self.hip.hipHostUnregister.restype = ctypes.c_int

        kernel_names = [
            "moe_int4_gate_up_silu",
            "moe_int4_down_weighted_sum",
            "int8_sdot4_gemv_multiT",
            "bf16_gemv_vec8_multiT",
            "hc_group_rmsnorm_bf16",
            "hc_silu_inj_bf16",
            "hc_sigmoid_mix_bf16",
            "hc_residual_inject_bf16",
            "silu_mul_bf16",
            "gdn_conv1d_silu_t1",
            "gdn_recurrence_gated_norm",
            "moe_q3_sdot4_gate_up_silu",
            "moe_q3_sdot4_down_weighted_sum",
            "router_softmax_topk_se_gate",
            "hc_residual_inject_moe_bf16",
            "attn_qkv_rmsnorm_rope_t1",
            "attn_out_sigmoid_gate_t1",
            "q4_g32_gemv_t1_v1",
            "q4_g32_gemv_t1_v2",
            "q4_sdot4_gemv_multiT",
            "hc_q4_down_silu_inj_t1",
            "hc_q4_up_sigmoid_mix_t1",
            "hc_residual_inject_rmsnorm_t1",
            "hc_residual_inject_moe_rmsnorm_t1",
            "q4_sdot4_gate_up_silu_t1",
            "int8_gemv_t1_small_m",
            "attn_photon_l2_route_t1",
            "attn_photon_gqa_gate_t1",
            "ple_gate_conv_add_t1",
            "gdn_conv1d_recurrence_gated_norm_t1",
            "q4_g32_gemv_t2_v1",
            "q4_g32_gemv_t2_v2",
            "hc_q4_down_silu_inj_t2",
            "hc_q4_up_sigmoid_mix_t2",
            "q4_sdot4_gate_up_silu_t2",
            "int8_gemv_small_m_multiT",
            "router_softmax_topk_se_gate_multiT",
            "hc_residual_inject_rmsnorm_multiT",
            "hc_residual_inject_moe_rmsnorm_multiT",
            "hc_residual_inject_moe_multiT",
            "attn_qkv_rmsnorm_rope_multiT",
            "attn_exact_gqa_gate_t1",
            "gdn_conv1d_recurrence_gated_norm_multiT",
            "quantize_bf16_g32_global",
            "q4_g32_gemv_t1_v1_pq",
            "q4_g32_gemv_t1_v2_pq",
            "q4_g32_gemv_t2_v1_pq",
            "q4_g32_gemv_t2_v2_pq",
            "hc_q4_down_silu_inj_t1_pq",
            "hc_q4_down_silu_inj_t2_pq",
            "hc_q4_up_sigmoid_mix_t1_pq",
            "hc_q4_up_sigmoid_mix_t2_pq",
            "q4_sdot4_gate_up_silu_t1_pq",
            "q4_sdot4_gate_up_silu_t2_pq",
            "q4_g32_gemv_indexed_argmax_t1",
            "argmax_reduce_blocks",
            "moe_dedup_t2",
            "moe_q3_sdot4_gate_up_silu_t2_dedup",
            "q4_g32_dequant_bf16",
            "moe_q3_build_tiles",
            "moe_q3_sdot4_gate_up_silu_grouped",
            "moe_q3_sdot4_down_grouped",
            "attn_photon_l1_leaf_route_t1",
            "attn_photon_gqa_leaf_gate_t1",
            "router_softmax_topk_se_gate_t2_dedup",
            "moe_q3_sdot4_down_weighted_sum_t2_dedup",
            "gdn_conv1d_qk_l2norm_multiT",
            "gdn_recur_vconv_norm_reg32_t1",
            "gdn_recur_vconv_norm_reg32_t2",
            "photon_mask_exact_lw_batch",
            "add_broadcast_bf16",
        ]
        self._num_kernels = len(kernel_names)

        # Compile or load cached HSACO
        code_bytes = self._load_or_compile_hsaco(cache_dir)
        rc = self.hip.hipModuleLoadData(ctypes.byref(self.module), code_bytes)
        if rc != 0:
            self._init_error = f"hipModuleLoadData failed rc={rc}"
            return

        for kname in kernel_names:
            fn = ctypes.c_void_p()
            rc_fn = self.hip.hipModuleGetFunction(ctypes.byref(fn), self.module, kname.encode("ascii"))
            if rc_fn != 0:
                self._init_error = f"hipModuleGetFunction({kname}) failed rc={rc_fn}"
                return
            self.funcs[kname] = fn

        self.available = True

    def _load_or_compile_hsaco(self, cache_dir: Optional[str]) -> bytes:
        src_bytes = _HIP_KERNEL_SOURCE.encode("utf-8")
        h = hashlib.sha256(src_bytes + self.arch.encode("ascii")).hexdigest()[:16]
        hsaco_path = None
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            hsaco_path = os.path.join(cache_dir, f"qwen4_kernels_{self.arch}_{h}.hsaco")
            if os.path.exists(hsaco_path) and os.path.getsize(hsaco_path) > 0:
                with open(hsaco_path, "rb") as f:
                    return f.read()

        t0 = time.perf_counter()
        prog = ctypes.c_void_p()
        rc = self.hiprtc.hiprtcCreateProgram(ctypes.byref(prog), src_bytes, b"qwen4_hip.hip", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"hiprtcCreateProgram failed rc={rc}")
        arch_opt = f"--offload-arch={self.arch}".encode("ascii")
        opts = (ctypes.c_char_p * 2)(arch_opt, b"-O3")
        rc = self.hiprtc.hiprtcCompileProgram(prog, 2, opts)
        if rc != 0:
            log_sz = ctypes.c_size_t()
            self.hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
            buf = ctypes.create_string_buffer(log_sz.value)
            self.hiprtc.hiprtcGetProgramLog(prog, buf)
            self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
            raise RuntimeError(f"HIPRTC compile failed ({self.arch}):\n{buf.value.decode('utf-8', errors='replace')}")

        code_sz = ctypes.c_size_t()
        self.hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
        code_buf = ctypes.create_string_buffer(code_sz.value)
        self.hiprtc.hiprtcGetCode(prog, code_buf)
        self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
        raw = code_buf.raw
        if hsaco_path:
            with open(hsaco_path, "wb") as f:
                f.write(raw)
        print(
            f"[Qwen4 HIPRTC] Compiled {getattr(self, '_num_kernels', 23)} kernels for {self.arch} in {(time.perf_counter()-t0)*1000:.0f} ms ({len(raw)} bytes)",
            flush=True,
        )
        return raw

    @classmethod
    def get(cls, cache_dir: Optional[str] = None) -> "HipRuntime":
        if cls._instance is None:
            cls._instance = cls(cache_dir=cache_dir)
        return cls._instance

    def register_zero_copy(self, host_tensor: torch.Tensor) -> int:
        """CPU テンソルを hipHostRegister(Mapped) で GPU 直接アクセス登録し、GPU デバイスポインタを返す。"""
        assert self.available and self.hip is not None
        ptr = host_tensor.data_ptr()
        nbytes = host_tensor.numel() * host_tensor.element_size()
        rc = self.hip.hipHostRegister(ctypes.c_void_p(ptr), nbytes, 0x02)
        if rc != 0:
            try:
                self.hip.hipGetLastError()  # Clear sticky HIP error so PyTorch won't see it
            except Exception:
                pass
            raise RuntimeError(f"hipHostRegister({nbytes / (1024**2):.1f} MiB) failed rc={rc}")
        dptr = ctypes.c_void_p()
        rc2 = self.hip.hipHostGetDevicePointer(ctypes.byref(dptr), ctypes.c_void_p(ptr), 0)
        if rc2 != 0:
            self.hip.hipHostUnregister(ctypes.c_void_p(ptr))
            raise RuntimeError(f"hipHostGetDevicePointer failed rc={rc2}")
        self._registered_host_ptrs.append(ptr)
        return int(dptr.value)

    def unregister_zero_copy(self, host_tensor: torch.Tensor) -> None:
        if not self.available or self.hip is None:
            return
        ptr = host_tensor.data_ptr()
        try:
            self.hip.hipHostUnregister(ctypes.c_void_p(ptr))
        except Exception:
            pass
        if ptr in self._registered_host_ptrs:
            self._registered_host_ptrs.remove(ptr)

    # --- High-level kernel launchers ---

    def _stream(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)

    def launch_moe_int4(
        self,
        gu_qw_ptrs: torch.Tensor,
        gu_sc_ptrs: torch.Tensor,
        dn_qw_ptrs: torch.Tensor,
        dn_sc_ptrs: torch.Tensor,
        slot_ids: torch.Tensor,      # (T*K,) int32 on GPU
        topk_weights: torch.Tensor,  # (T*K,) float32 on GPU
        x_bf16: torch.Tensor,        # (T, H) bf16 contiguous on GPU
        act_buf: torch.Tensor,       # (T*K, I) float32 on GPU
        out_bf16: torch.Tensor,      # (T, H) bf16 on GPU
        T: int, K: int, H: int, I: int, ng_h: int, ng_i: int,
    ) -> None:
        stream = self._stream()
        p0 = ctypes.c_void_p(gu_qw_ptrs.data_ptr())
        p1 = ctypes.c_void_p(gu_sc_ptrs.data_ptr())
        p2 = ctypes.c_void_p(slot_ids.data_ptr())
        p3 = ctypes.c_void_p(x_bf16.data_ptr())
        p4 = ctypes.c_void_p(act_buf.data_ptr())
        aT, aK, aH, aI, aNGh = ctypes.c_int(T), ctypes.c_int(K), ctypes.c_int(H), ctypes.c_int(I), ctypes.c_int(ng_h)
        args1 = (ctypes.c_void_p * 10)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2),
            ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(aT), ctypes.addressof(aK), ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGh),
        )
        smem1 = (ng_h * 64 + ng_h) * 4
        self.hip.hipModuleLaunchKernel(
            self.funcs["moe_int4_gate_up_silu"], (I + 15) // 16, T * K, 1, 128, 1, 1, smem1, stream, args1, None
        )

        q0 = ctypes.c_void_p(dn_qw_ptrs.data_ptr())
        q1 = ctypes.c_void_p(dn_sc_ptrs.data_ptr())
        q2 = ctypes.c_void_p(slot_ids.data_ptr())
        q3 = ctypes.c_void_p(topk_weights.data_ptr())
        q4 = ctypes.c_void_p(act_buf.data_ptr())
        q5 = ctypes.c_void_p(out_bf16.data_ptr())
        aNGi = ctypes.c_int(ng_i)
        args2 = (ctypes.c_void_p * 11)(
            ctypes.addressof(q0), ctypes.addressof(q1), ctypes.addressof(q2),
            ctypes.addressof(q3), ctypes.addressof(q4), ctypes.addressof(q5),
            ctypes.addressof(aT), ctypes.addressof(aK), ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGi),
        )
        smem2 = (ng_i * 64 + ng_i) * 4
        self.hip.hipModuleLaunchKernel(
            self.funcs["moe_int4_down_weighted_sum"], (H + 15) // 16, T, 1, 128, 1, 1, smem2, stream, args2, None
        )

    def launch_moe_q3(
        self,
        gu_qw_ptrs: torch.Tensor,
        gu_sm_ptrs: torch.Tensor,
        dn_qw_ptrs: torch.Tensor,
        dn_sm_ptrs: torch.Tensor,
        slot_ids: torch.Tensor,      # (T*K,) int32 on GPU
        topk_weights: torch.Tensor,  # (T*K,) float32 on GPU
        x_bf16: torch.Tensor,        # (T, H) bf16 contiguous on GPU
        act_buf: torch.Tensor,       # (T*K, I) float32 on GPU
        out_bf16: torch.Tensor,      # (T, H) bf16 on GPU
        T: int, K: int, H: int, I: int,
        dedup_bufs: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> None:
        stream = self._stream()
        ng_h = H // 128
        ng_i = I // 128
        p0 = ctypes.c_void_p(gu_qw_ptrs.data_ptr())
        p1 = ctypes.c_void_p(gu_sm_ptrs.data_ptr())
        aT, aK, aH, aI, aNGh = ctypes.c_int(T), ctypes.c_int(K), ctypes.c_int(H), ctypes.c_int(I), ctypes.c_int(ng_h)
        if T == 2 and dedup_bufs is not None:
            u_slots, u_c0, u_c1, n_u = dedup_bufs
            d0, d1, d2, d3, d4 = (
                ctypes.c_void_p(slot_ids.data_ptr()),
                ctypes.c_void_p(u_slots.data_ptr()),
                ctypes.c_void_p(u_c0.data_ptr()),
                ctypes.c_void_p(u_c1.data_ptr()),
                ctypes.c_void_p(n_u.data_ptr()),
            )
            args_d = (ctypes.c_void_p * 6)(
                ctypes.addressof(d0), ctypes.addressof(d1), ctypes.addressof(d2),
                ctypes.addressof(d3), ctypes.addressof(d4), ctypes.addressof(aK),
            )
            self.hip.hipModuleLaunchKernel(self.funcs["moe_dedup_t2"], 1, 1, 1, 32, 1, 1, 0, stream, args_d, None)
            p5 = ctypes.c_void_p(x_bf16.data_ptr())
            p6 = ctypes.c_void_p(act_buf.data_ptr())
            args1 = (ctypes.c_void_p * 12)(
                ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(d1), ctypes.addressof(d2),
                ctypes.addressof(d3), ctypes.addressof(d4), ctypes.addressof(p5), ctypes.addressof(p6),
                ctypes.addressof(aK), ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGh),
            )
            smem1 = 2 * (H + ng_h * 8)
            self.hip.hipModuleLaunchKernel(
                self.funcs["moe_q3_sdot4_gate_up_silu_t2_dedup"], (I + 31) // 32, 2 * K, 1, 256, 1, 1, smem1, stream, args1, None
            )
        else:
            p2 = ctypes.c_void_p(slot_ids.data_ptr())
            p3 = ctypes.c_void_p(x_bf16.data_ptr())
            p4 = ctypes.c_void_p(act_buf.data_ptr())
            args1 = (ctypes.c_void_p * 10)(
                ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2),
                ctypes.addressof(p3), ctypes.addressof(p4),
                ctypes.addressof(aT), ctypes.addressof(aK), ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGh),
            )
            smem1 = H + ng_h * 8
            self.hip.hipModuleLaunchKernel(
                self.funcs["moe_q3_sdot4_gate_up_silu"], (I + 31) // 32, T * K, 1, 256, 1, 1, smem1, stream, args1, None
            )

        q0 = ctypes.c_void_p(dn_qw_ptrs.data_ptr())
        q1 = ctypes.c_void_p(dn_sm_ptrs.data_ptr())
        aNGi = ctypes.c_int(ng_i)
        if T == 2 and dedup_bufs is not None:
            u_slots, u_c0, u_c1, n_u = dedup_bufs
            q2, q3, q4, q5 = (
                ctypes.c_void_p(u_slots.data_ptr()),
                ctypes.c_void_p(u_c0.data_ptr()),
                ctypes.c_void_p(u_c1.data_ptr()),
                ctypes.c_void_p(n_u.data_ptr()),
            )
            q6 = ctypes.c_void_p(topk_weights.data_ptr())
            q7 = ctypes.c_void_p(act_buf.data_ptr())
            q8 = ctypes.c_void_p(out_bf16.data_ptr())
            args2 = (ctypes.c_void_p * 13)(
                ctypes.addressof(q0), ctypes.addressof(q1), ctypes.addressof(q2), ctypes.addressof(q3),
                ctypes.addressof(q4), ctypes.addressof(q5), ctypes.addressof(q6), ctypes.addressof(q7),
                ctypes.addressof(q8), ctypes.addressof(aK), ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGi),
            )
            smem2 = 2 * K * (I + ng_i * 8)
            self.hip.hipModuleLaunchKernel(
                self.funcs["moe_q3_sdot4_down_weighted_sum_t2_dedup"], (H + 63) // 64, 1, 1, 256, 1, 1, smem2, stream, args2, None
            )
        else:
            q2 = ctypes.c_void_p(slot_ids.data_ptr())
            q3 = ctypes.c_void_p(topk_weights.data_ptr())
            q4 = ctypes.c_void_p(act_buf.data_ptr())
            q5 = ctypes.c_void_p(out_bf16.data_ptr())
            args2 = (ctypes.c_void_p * 11)(
                ctypes.addressof(q0), ctypes.addressof(q1), ctypes.addressof(q2),
                ctypes.addressof(q3), ctypes.addressof(q4), ctypes.addressof(q5),
                ctypes.addressof(aT), ctypes.addressof(aK), ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGi),
            )
            smem2 = K * (I + ng_i * 8)
            self.hip.hipModuleLaunchKernel(
                self.funcs["moe_q3_sdot4_down_weighted_sum"], (H + 63) // 64, T, 1, 256, 1, 1, smem2, stream, args2, None
            )

    def launch_q4_dequant_bf16(
        self,
        qw: torch.Tensor,
        sm: torch.Tensor,
        out_bf16: torch.Tensor,
    ) -> None:
        total_u32 = qw.numel()
        p0 = ctypes.c_void_p(qw.data_ptr())
        p1 = ctypes.c_void_p(sm.data_ptr())
        p2 = ctypes.c_void_p(out_bf16.data_ptr())
        aN = ctypes.c_int(total_u32)
        args = (ctypes.c_void_p * 4)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(aN)
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["q4_g32_dequant_bf16"], (total_u32 + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_moe_q3_prefill_grouped(
        self,
        gu_qw_ptrs: torch.Tensor,
        gu_sm_ptrs: torch.Tensor,
        dn_qw_ptrs: torch.Tensor,
        dn_sm_ptrs: torch.Tensor,
        sorted_eids: torch.Tensor,
        sorted_cids: torch.Tensor,
        tile_slot: torch.Tensor,
        tile_m: torch.Tensor,
        tile_cids: torch.Tensor,
        n_tiles: torch.Tensor,
        topk_weights: torch.Tensor,
        x_bf16: torch.Tensor,
        act_buf: torch.Tensor,
        pair_out_bf16: torch.Tensor,
        T: int,
        K: int,
        H: int,
        I: int,
        max_tiles: int,
        m_tile: int = 8,
    ) -> None:
        stream = self._stream()
        C = T * K
        ng_h = H // 128
        ng_i = I // 128

        pe = ctypes.c_void_p(sorted_eids.data_ptr())
        pc = ctypes.c_void_p(sorted_cids.data_ptr())
        ps = ctypes.c_void_p(tile_slot.data_ptr())
        pm = ctypes.c_void_p(tile_m.data_ptr())
        pi = ctypes.c_void_p(tile_cids.data_ptr())
        pn = ctypes.c_void_p(n_tiles.data_ptr())
        aC = ctypes.c_int(C)
        aMT = ctypes.c_int(m_tile)
        args0 = (ctypes.c_void_p * 8)(
            ctypes.addressof(pe), ctypes.addressof(pc), ctypes.addressof(ps), ctypes.addressof(pm),
            ctypes.addressof(pi), ctypes.addressof(pn), ctypes.addressof(aC), ctypes.addressof(aMT),
        )
        self.hip.hipModuleLaunchKernel(self.funcs["moe_q3_build_tiles"], 1, 1, 1, 1, 1, 1, 0, stream, args0, None)

        g0 = ctypes.c_void_p(gu_qw_ptrs.data_ptr())
        g1 = ctypes.c_void_p(gu_sm_ptrs.data_ptr())
        px = ctypes.c_void_p(x_bf16.data_ptr())
        pa = ctypes.c_void_p(act_buf.data_ptr())
        aK, aH, aI, aNGh = ctypes.c_int(K), ctypes.c_int(H), ctypes.c_int(I), ctypes.c_int(ng_h)
        args1 = (ctypes.c_void_p * 13)(
            ctypes.addressof(g0), ctypes.addressof(g1), ctypes.addressof(ps), ctypes.addressof(pm),
            ctypes.addressof(pi), ctypes.addressof(pn), ctypes.addressof(px), ctypes.addressof(pa),
            ctypes.addressof(aK), ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGh), ctypes.addressof(aMT),
        )
        smem1 = m_tile * (H + ng_h * 8)
        self.hip.hipModuleLaunchKernel(
            self.funcs["moe_q3_sdot4_gate_up_silu_grouped"], (I + 31) // 32, max_tiles, 1, 256, 1, 1, smem1, stream, args1, None
        )

        d0 = ctypes.c_void_p(dn_qw_ptrs.data_ptr())
        d1 = ctypes.c_void_p(dn_sm_ptrs.data_ptr())
        pw = ctypes.c_void_p(topk_weights.data_ptr())
        po = ctypes.c_void_p(pair_out_bf16.data_ptr())
        aNGi = ctypes.c_int(ng_i)
        args2 = (ctypes.c_void_p * 13)(
            ctypes.addressof(d0), ctypes.addressof(d1), ctypes.addressof(ps), ctypes.addressof(pm),
            ctypes.addressof(pi), ctypes.addressof(pn), ctypes.addressof(pw), ctypes.addressof(pa), ctypes.addressof(po),
            ctypes.addressof(aH), ctypes.addressof(aI), ctypes.addressof(aNGi), ctypes.addressof(aMT),
        )
        smem2 = m_tile * (I + ng_i * 8)
        self.hip.hipModuleLaunchKernel(
            self.funcs["moe_q3_sdot4_down_grouped"], (H + 63) // 64, max_tiles, 1, 256, 1, 1, smem2, stream, args2, None
        )

    def launch_int8_gemv(
        self,
        w_int8: torch.Tensor,     # (out_f, in_f) int8 contiguous on GPU
        row_scale: torch.Tensor,  # (out_f,) float32 contiguous on GPU
        x_bf16: torch.Tensor,     # (T, in_f) bf16 contiguous on GPU
        out_bf16: torch.Tensor,   # (T, out_f) bf16 contiguous on GPU
    ) -> None:
        T, in_f = x_bf16.shape
        out_f = w_int8.shape[0]
        pW = ctypes.c_void_p(w_int8.data_ptr())
        pS = ctypes.c_void_p(row_scale.data_ptr())
        pX = ctypes.c_void_p(x_bf16.data_ptr())
        pO = ctypes.c_void_p(out_bf16.data_ptr())
        aO, aI = ctypes.c_int(out_f), ctypes.c_int(in_f)
        if T == 1 and out_f <= 512 and in_f >= 1024 and (in_f % 256 == 0):
            args = (ctypes.c_void_p * 6)(
                ctypes.addressof(pW), ctypes.addressof(pS), ctypes.addressof(pX), ctypes.addressof(pO),
                ctypes.addressof(aO), ctypes.addressof(aI),
            )
            smem = 16 + in_f
            self.hip.hipModuleLaunchKernel(
                self.funcs["int8_gemv_t1_small_m"], (out_f + 3) // 4, 1, 1, 256, 1, 1, smem, self._stream(), args, None
            )
            return
        if 2 <= T <= 4 and out_f <= 512 and in_f >= 1024 and (in_f % 256 == 0):
            aT = ctypes.c_int(T)
            args = (ctypes.c_void_p * 7)(
                ctypes.addressof(pW), ctypes.addressof(pS), ctypes.addressof(pX), ctypes.addressof(pO),
                ctypes.addressof(aT), ctypes.addressof(aO), ctypes.addressof(aI),
            )
            smem = 16 + T * in_f
            self.hip.hipModuleLaunchKernel(
                self.funcs["int8_gemv_small_m_multiT"], (out_f + 3) // 4, 1, 1, 256, 1, 1, smem, self._stream(), args, None
            )
            return
        aT = ctypes.c_int(T)
        args = (ctypes.c_void_p * 7)(
            ctypes.addressof(pW), ctypes.addressof(pS), ctypes.addressof(pX), ctypes.addressof(pO),
            ctypes.addressof(aT), ctypes.addressof(aO), ctypes.addressof(aI),
        )
        smem = 16 + T * in_f
        self.hip.hipModuleLaunchKernel(
            self.funcs["int8_sdot4_gemv_multiT"], (out_f + 7) // 8, 1, 1, 256, 1, 1, smem, self._stream(), args, None
        )

    def launch_bf16_gemv(
        self,
        w_bf16: torch.Tensor,
        x_bf16: torch.Tensor,
        out_bf16: torch.Tensor,
    ) -> None:
        T, in_f = x_bf16.shape
        out_f = w_bf16.shape[0]
        pW = ctypes.c_void_p(w_bf16.data_ptr())
        pX = ctypes.c_void_p(x_bf16.data_ptr())
        pO = ctypes.c_void_p(out_bf16.data_ptr())
        aT, aO, aI = ctypes.c_int(T), ctypes.c_int(out_f), ctypes.c_int(in_f)
        args = (ctypes.c_void_p * 6)(
            ctypes.addressof(pW), ctypes.addressof(pX), ctypes.addressof(pO),
            ctypes.addressof(aT), ctypes.addressof(aO), ctypes.addressof(aI),
        )
        smem = T * in_f * 4
        self.hip.hipModuleLaunchKernel(
            self.funcs["bf16_gemv_vec8_multiT"], (out_f + 3) // 4, 1, 1, 128, 1, 1, smem, self._stream(), args, None
        )

    def launch_hc_group_rmsnorm(
        self, x_bf16: torch.Tensor, w_p1_bf16: torch.Tensor, out_bf16: torch.Tensor, hc_count: int, H: int, eps: float
    ) -> None:
        T = x_bf16.numel() // (hc_count * H)
        pX, pW, pO = ctypes.c_void_p(x_bf16.data_ptr()), ctypes.c_void_p(w_p1_bf16.data_ptr()), ctypes.c_void_p(out_bf16.data_ptr())
        aC, aH, aE = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_float(eps)
        args = (ctypes.c_void_p * 6)(
            ctypes.addressof(pX), ctypes.addressof(pW), ctypes.addressof(pO),
            ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aE),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_group_rmsnorm_bf16"], hc_count, T, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_silu_inj(
        self, di: torch.Tensor, down_act: torch.Tensor, inj: torch.Tensor, T: int, d_out: int, hc_count: int, inv_hc: float
    ) -> None:
        p0, p1, p2 = ctypes.c_void_p(di.data_ptr()), ctypes.c_void_p(down_act.data_ptr()), ctypes.c_void_p(inj.data_ptr())
        aT, aD, aC, aI = ctypes.c_int(T), ctypes.c_int(d_out), ctypes.c_int(hc_count), ctypes.c_float(inv_hc)
        args = (ctypes.c_void_p * 7)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2),
            ctypes.addressof(aT), ctypes.addressof(aD), ctypes.addressof(aC), ctypes.addressof(aI),
        )
        total = T * (d_out + hc_count)
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_silu_inj_bf16"], (total + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_sigmoid_mix(
        self, up_out: torch.Tensor, normed: torch.Tensor, mixed: torch.Tensor, T: int, hc_count: int, H: int
    ) -> None:
        p0, p1, p2 = ctypes.c_void_p(up_out.data_ptr()), ctypes.c_void_p(normed.data_ptr()), ctypes.c_void_p(mixed.data_ptr())
        aC, aH = ctypes.c_int(hc_count), ctypes.c_int(H)
        args = (ctypes.c_void_p * 5)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(aC), ctypes.addressof(aH)
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_sigmoid_mix_bf16"], (H + 255) // 256, T, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_residual_inject(
        self, hyper_in: torch.Tensor, block_out: torch.Tensor, inj: torch.Tensor, out: torch.Tensor, T: int, hc_count: int, H: int
    ) -> None:
        p0 = ctypes.c_void_p(hyper_in.data_ptr())
        p1 = ctypes.c_void_p(block_out.data_ptr())
        p2 = ctypes.c_void_p(inj.data_ptr())
        p3 = ctypes.c_void_p(out.data_ptr())
        aT, aC, aH = ctypes.c_int(T), ctypes.c_int(hc_count), ctypes.c_int(H)
        args = (ctypes.c_void_p * 7)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(aT), ctypes.addressof(aC), ctypes.addressof(aH),
        )
        total = T * hc_count * H
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_residual_inject_bf16"], (total + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_router_topk_se_gate(
        self, router_all: torch.Tensor, out_idx: torch.Tensor, out_w: torch.Tensor, out_se_gate: torch.Tensor,
        E: int, K: int, norm_topk: bool,
    ) -> None:
        p0 = ctypes.c_void_p(router_all.data_ptr())
        p1 = ctypes.c_void_p(out_idx.data_ptr())
        p2 = ctypes.c_void_p(out_w.data_ptr())
        p3 = ctypes.c_void_p(out_se_gate.data_ptr())
        aE, aK, aN = ctypes.c_int(E), ctypes.c_int(K), ctypes.c_int(1 if norm_topk else 0)
        args = (ctypes.c_void_p * 7)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(aE), ctypes.addressof(aK), ctypes.addressof(aN),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["router_softmax_topk_se_gate"], 1, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_residual_inject_moe(
        self, hyper_in: torch.Tensor, moe_out: torch.Tensor, se_out: torch.Tensor,
        se_gate: torch.Tensor, inj: torch.Tensor, out: torch.Tensor, hc_count: int, H: int,
    ) -> None:
        p0 = ctypes.c_void_p(hyper_in.data_ptr())
        p1 = ctypes.c_void_p(moe_out.data_ptr())
        p2 = ctypes.c_void_p(se_out.data_ptr())
        p3 = ctypes.c_void_p(se_gate.data_ptr())
        p4 = ctypes.c_void_p(inj.data_ptr())
        p5 = ctypes.c_void_p(out.data_ptr())
        aC, aH = ctypes.c_int(hc_count), ctypes.c_int(H)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(aC), ctypes.addressof(aH),
        )
        total = hc_count * H
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_residual_inject_moe_bf16"], (total + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_attn_rmsnorm_rope_t1(
        self, qkv_buf: torch.Tensor, q_nw_p1: torch.Tensor, k_nw_p1: torch.Tensor,
        cos_row: torch.Tensor, sin_row: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor,
        n_q_heads: int, n_kv_heads: int, head_dim: int, rotary_dim: int, eps: float,
    ) -> None:
        p0 = ctypes.c_void_p(qkv_buf.data_ptr())
        p1 = ctypes.c_void_p(q_nw_p1.data_ptr())
        p2 = ctypes.c_void_p(k_nw_p1.data_ptr())
        p3 = ctypes.c_void_p(cos_row.data_ptr())
        p4 = ctypes.c_void_p(sin_row.data_ptr())
        p5 = ctypes.c_void_p(q_out.data_ptr())
        p6 = ctypes.c_void_p(k_out.data_ptr())
        aQ, aK, aD, aR, aE = ctypes.c_int(n_q_heads), ctypes.c_int(n_kv_heads), ctypes.c_int(head_dim), ctypes.c_int(rotary_dim), ctypes.c_float(eps)
        args = (ctypes.c_void_p * 12)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6),
            ctypes.addressof(aQ), ctypes.addressof(aK), ctypes.addressof(aD), ctypes.addressof(aR), ctypes.addressof(aE),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_qkv_rmsnorm_rope_t1"], n_q_heads + n_kv_heads, 1, 1, head_dim, 1, 1, 0, self._stream(), args, None
        )

    def launch_attn_out_sigmoid_gate_t1(
        self, out_h: torch.Tensor, qkv_buf: torch.Tensor, out_gated: torch.Tensor, n_q_heads: int, head_dim: int
    ) -> None:
        p0 = ctypes.c_void_p(out_h.data_ptr())
        p1 = ctypes.c_void_p(qkv_buf.data_ptr())
        p2 = ctypes.c_void_p(out_gated.data_ptr())
        aQ, aD = ctypes.c_int(n_q_heads), ctypes.c_int(head_dim)
        args = (ctypes.c_void_p * 5)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(aQ), ctypes.addressof(aD)
        )
        total = n_q_heads * head_dim
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_out_sigmoid_gate_t1"], (total + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_silu_mul(self, gate_up: torch.Tensor, out: torch.Tensor, T: int, I: int) -> None:
        p0, p1 = ctypes.c_void_p(gate_up.data_ptr()), ctypes.c_void_p(out.data_ptr())
        aT, aI = ctypes.c_int(T), ctypes.c_int(I)
        args = (ctypes.c_void_p * 4)(ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(aT), ctypes.addressof(aI))
        self.hip.hipModuleLaunchKernel(
            self.funcs["silu_mul_bf16"], (T * I + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_gdn_conv1d_t1(
        self,
        conv_state: torch.Tensor,  # (1, C, state_len) bf16 contiguous
        x_new: torch.Tensor,       # (1, 1, C) bf16 contiguous
        conv_w: torch.Tensor,      # (C, k_sz) bf16 contiguous
        conv_b: Optional[torch.Tensor],
        out_qkv: torch.Tensor,     # (1, 1, C) bf16 contiguous
        apply_silu: bool = True,
    ) -> None:
        C, state_len = conv_state.shape[1], conv_state.shape[2]
        k_sz = conv_w.shape[1]
        p0 = ctypes.c_void_p(conv_state.data_ptr())
        p1 = ctypes.c_void_p(x_new.data_ptr())
        p2 = ctypes.c_void_p(conv_w.data_ptr())
        p3 = ctypes.c_void_p(conv_b.data_ptr() if conv_b is not None else 0)
        p4 = ctypes.c_void_p(out_qkv.data_ptr())
        aC, aSL, aK, aS = ctypes.c_int(C), ctypes.c_int(state_len), ctypes.c_int(k_sz), ctypes.c_int(1 if apply_silu else 0)
        args = (ctypes.c_void_p * 9)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2),
            ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(aC), ctypes.addressof(aSL), ctypes.addressof(aK), ctypes.addressof(aS),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["gdn_conv1d_silu_t1"], (C + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_gdn_recurrence_gated_norm(
        self,
        qkv_bf16: torch.Tensor,
        z_bf16: torch.Tensor,
        b_bf16: torch.Tensor,
        a_bf16: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        state: torch.Tensor,
        inter_states: Optional[torch.Tensor],
        out_bf16: torch.Tensor,
        T: int, num_k_heads: int, num_v_heads: int, k_dim: int, v_dim: int, norm_eps: float,
        use_sigmoid_gate: bool = True,
    ) -> None:
        p0 = ctypes.c_void_p(qkv_bf16.data_ptr())
        p1 = ctypes.c_void_p(z_bf16.data_ptr())
        p2 = ctypes.c_void_p(b_bf16.data_ptr())
        p3 = ctypes.c_void_p(a_bf16.data_ptr())
        p4 = ctypes.c_void_p(A_log.data_ptr())
        p5 = ctypes.c_void_p(dt_bias.data_ptr())
        p6 = ctypes.c_void_p(norm_w.data_ptr())
        p7 = ctypes.c_void_p(state.data_ptr())
        p8 = ctypes.c_void_p(inter_states.data_ptr() if inter_states is not None else 0)
        p9 = ctypes.c_void_p(out_bf16.data_ptr())
        aT = ctypes.c_int(T)
        aKH, aVH, aKD, aVD = ctypes.c_int(num_k_heads), ctypes.c_int(num_v_heads), ctypes.c_int(k_dim), ctypes.c_int(v_dim)
        aEps = ctypes.c_float(norm_eps)
        aSig = ctypes.c_int(1 if use_sigmoid_gate else 0)
        args = (ctypes.c_void_p * 17)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
            ctypes.addressof(p8), ctypes.addressof(p9),
            ctypes.addressof(aT), ctypes.addressof(aKH), ctypes.addressof(aVH),
            ctypes.addressof(aKD), ctypes.addressof(aVD), ctypes.addressof(aEps), ctypes.addressof(aSig),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["gdn_recurrence_gated_norm"], num_v_heads, 1, 1, v_dim, 1, 1, 0, self._stream(), args, None
        )

    def launch_q4_gemv(
        self,
        qw: torch.Tensor,         # (out_f, nc, 4) int32 contiguous on GPU
        sm: torch.Tensor,         # (out_f, nc, 2) float16 contiguous on GPU
        x_bf16: torch.Tensor,     # (T, in_f) bf16 contiguous on GPU
        out_bf16: torch.Tensor,   # (T, out_f) bf16 contiguous on GPU
    ) -> None:
        T, in_f = x_bf16.shape
        out_f = qw.shape[0]
        n_chunks = in_f >> 5
        lanes = 16 if n_chunks >= 32 else 8
        pW = ctypes.c_void_p(qw.data_ptr())
        pS = ctypes.c_void_p(sm.data_ptr())
        pX = ctypes.c_void_p(x_bf16.data_ptr())
        pO = ctypes.c_void_p(out_bf16.data_ptr())
        aO, aI = ctypes.c_int(out_f), ctypes.c_int(in_f)
        smem = T * (in_f + n_chunks * 8)
        if T == 1:
            args = (ctypes.c_void_p * 6)(
                ctypes.addressof(pW), ctypes.addressof(pS), ctypes.addressof(pX), ctypes.addressof(pO),
                ctypes.addressof(aO), ctypes.addressof(aI),
            )
            if out_f > 32768:
                rpb = (256 // lanes) * 2
                self.hip.hipModuleLaunchKernel(
                    self.funcs["q4_g32_gemv_t1_v2"], (out_f + rpb - 1) // rpb, 1, 1, 256, 1, 1, smem, self._stream(), args, None
                )
            else:
                rpb = 256 // lanes
                self.hip.hipModuleLaunchKernel(
                    self.funcs["q4_g32_gemv_t1_v1"], (out_f + rpb - 1) // rpb, 1, 1, 256, 1, 1, smem, self._stream(), args, None
                )
        elif T == 2:
            args = (ctypes.c_void_p * 6)(
                ctypes.addressof(pW), ctypes.addressof(pS), ctypes.addressof(pX), ctypes.addressof(pO),
                ctypes.addressof(aO), ctypes.addressof(aI),
            )
            if out_f >= 2048:
                rpb = (256 // lanes) * 2
                self.hip.hipModuleLaunchKernel(
                    self.funcs["q4_g32_gemv_t2_v2"], (out_f + rpb - 1) // rpb, 1, 1, 256, 1, 1, smem, self._stream(), args, None
                )
            else:
                rpb = 256 // lanes
                self.hip.hipModuleLaunchKernel(
                    self.funcs["q4_g32_gemv_t2_v1"], (out_f + rpb - 1) // rpb, 1, 1, 256, 1, 1, smem, self._stream(), args, None
                )
        else:
            rows_per_blk = 256 // lanes
            aT = ctypes.c_int(T)
            args = (ctypes.c_void_p * 7)(
                ctypes.addressof(pW), ctypes.addressof(pS), ctypes.addressof(pX), ctypes.addressof(pO),
                ctypes.addressof(aT), ctypes.addressof(aO), ctypes.addressof(aI),
            )
            self.hip.hipModuleLaunchKernel(
                self.funcs["q4_sdot4_gemv_multiT"], (out_f + rows_per_blk - 1) // rows_per_blk, 1, 1, 256, 1, 1, smem, self._stream(), args, None
            )

    def launch_hc_q4_down_silu_inj_t1(
        self,
        qw: torch.Tensor,
        sm: torch.Tensor,
        normed_bf16: torch.Tensor,
        out_da: torch.Tensor,
        out_inj: Optional[torch.Tensor],
        d_out: int,
        hc_count: int,
        inv_hc: float,
        has_inj: int = 1,
    ) -> None:
        out_f = qw.shape[0]
        in_f = normed_bf16.numel()
        n_chunks = in_f >> 5
        lanes = 16 if n_chunks >= 32 else 8
        rows_per_blk = 256 // lanes
        p0 = ctypes.c_void_p(qw.data_ptr())
        p1 = ctypes.c_void_p(sm.data_ptr())
        p2 = ctypes.c_void_p(normed_bf16.data_ptr())
        p3 = ctypes.c_void_p(out_da.data_ptr())
        p4 = ctypes.c_void_p(out_inj.data_ptr() if out_inj is not None else 0)
        aO, aI, aD, aC = ctypes.c_int(out_f), ctypes.c_int(in_f), ctypes.c_int(d_out), ctypes.c_int(hc_count)
        aInv, aHas = ctypes.c_float(inv_hc), ctypes.c_int(has_inj)
        args = (ctypes.c_void_p * 11)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(aO), ctypes.addressof(aI), ctypes.addressof(aD), ctypes.addressof(aC), ctypes.addressof(aInv), ctypes.addressof(aHas),
        )
        smem = in_f + n_chunks * 8
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_down_silu_inj_t1"], (out_f + rows_per_blk - 1) // rows_per_blk, 1, 1, 256, 1, 1, smem, self._stream(), args, None
        )

    def launch_hc_q4_up_sigmoid_mix_t1(
        self,
        qw: torch.Tensor,
        sm: torch.Tensor,
        da_bf16: torch.Tensor,
        normed_bf16: torch.Tensor,
        out_mixed: torch.Tensor,
        hc_count: int,
        H: int,
        d_out: int,
    ) -> None:
        n_chunks = d_out >> 5
        lanes = 16 if n_chunks >= 32 else 8
        cols_per_blk = 256 // lanes
        p0 = ctypes.c_void_p(qw.data_ptr())
        p1 = ctypes.c_void_p(sm.data_ptr())
        p2 = ctypes.c_void_p(da_bf16.data_ptr())
        p3 = ctypes.c_void_p(normed_bf16.data_ptr())
        p4 = ctypes.c_void_p(out_mixed.data_ptr())
        aC, aH, aD = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_int(d_out)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aD),
        )
        smem = d_out + n_chunks * 8
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_up_sigmoid_mix_t1"], (H + cols_per_blk - 1) // cols_per_blk, 1, 1, 256, 1, 1, smem, self._stream(), args, None
        )

    def launch_hc_residual_inject_rmsnorm_t1(
        self,
        hyper_in: torch.Tensor,
        blk_out: torch.Tensor,
        inj: torch.Tensor,
        next_norm_w: torch.Tensor,
        h_out: torch.Tensor,
        norm_out: torch.Tensor,
        hc_count: int,
        H: int,
        eps: float,
    ) -> None:
        p0 = ctypes.c_void_p(hyper_in.data_ptr())
        p1 = ctypes.c_void_p(blk_out.data_ptr())
        p2 = ctypes.c_void_p(inj.data_ptr())
        p3 = ctypes.c_void_p(next_norm_w.data_ptr())
        p4 = ctypes.c_void_p(h_out.data_ptr())
        p5 = ctypes.c_void_p(norm_out.data_ptr())
        aC, aH, aE = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_float(eps)
        args = (ctypes.c_void_p * 9)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4), ctypes.addressof(p5),
            ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aE),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_residual_inject_rmsnorm_t1"], hc_count, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_residual_inject_moe_rmsnorm_t1(
        self,
        hyper_in: torch.Tensor,
        moe_out: torch.Tensor,
        se_out: torch.Tensor,
        se_gate: torch.Tensor,
        inj: torch.Tensor,
        next_norm_w: torch.Tensor,
        h_out: torch.Tensor,
        norm_out: torch.Tensor,
        hc_count: int,
        H: int,
        eps: float,
    ) -> None:
        p0 = ctypes.c_void_p(hyper_in.data_ptr())
        p1 = ctypes.c_void_p(moe_out.data_ptr())
        p2 = ctypes.c_void_p(se_out.data_ptr())
        p3 = ctypes.c_void_p(se_gate.data_ptr())
        p4 = ctypes.c_void_p(inj.data_ptr())
        p5 = ctypes.c_void_p(next_norm_w.data_ptr())
        p6 = ctypes.c_void_p(h_out.data_ptr())
        p7 = ctypes.c_void_p(norm_out.data_ptr())
        aC, aH, aE = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_float(eps)
        args = (ctypes.c_void_p * 11)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
            ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aE),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_residual_inject_moe_rmsnorm_t1"], hc_count, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_q4_gate_up_silu_t1(
        self,
        qw: torch.Tensor,
        sm: torch.Tensor,
        x_bf16: torch.Tensor,
        out_act: torch.Tensor,
        I: int,
        H: int,
    ) -> None:
        n_chunks = H >> 5
        lanes = 32 if n_chunks >= 32 else 8
        rows_per_blk = 256 // lanes
        p0 = ctypes.c_void_p(qw.data_ptr())
        p1 = ctypes.c_void_p(sm.data_ptr())
        p2 = ctypes.c_void_p(x_bf16.data_ptr())
        p3 = ctypes.c_void_p(out_act.data_ptr())
        aI, aH = ctypes.c_int(I), ctypes.c_int(H)
        args = (ctypes.c_void_p * 6)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(aI), ctypes.addressof(aH),
        )
        smem = H + n_chunks * 8
        self.hip.hipModuleLaunchKernel(
            self.funcs["q4_sdot4_gate_up_silu_t1"], (I + rows_per_blk - 1) // rows_per_blk, 1, 1, 256, 1, 1, smem, self._stream(), args, None
        )

    def launch_attn_photon_l2_route_t1(
        self,
        q_rot: torch.Tensor,
        l2_k: torch.Tensor,
        l2_r: torch.Tensor,
        open_g_mask: torch.Tensor,
        nkvh: int, kv_groups: int, hd: int, num_l2: int, cap_l2: int, a2: int, k_open: int,
        scaling: float, radius_gamma: float,
    ) -> None:
        p0 = ctypes.c_void_p(q_rot.data_ptr())
        p1 = ctypes.c_void_p(l2_k.data_ptr())
        p2 = ctypes.c_void_p(l2_r.data_ptr())
        p3 = ctypes.c_void_p(open_g_mask.data_ptr())
        mask_stride = int(open_g_mask.stride(0))
        aKV, aH, aN2, aC2, aA2, aKO, aMS = (
            ctypes.c_int(kv_groups), ctypes.c_int(hd), ctypes.c_int(num_l2),
            ctypes.c_int(cap_l2), ctypes.c_int(a2), ctypes.c_int(k_open), ctypes.c_int(mask_stride),
        )
        aSc, aRg = ctypes.c_float(scaling), ctypes.c_float(radius_gamma)
        args = (ctypes.c_void_p * 13)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(aKV), ctypes.addressof(aH), ctypes.addressof(aN2),
            ctypes.addressof(aC2), ctypes.addressof(aA2), ctypes.addressof(aKO), ctypes.addressof(aMS),
            ctypes.addressof(aSc), ctypes.addressof(aRg),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_photon_l2_route_t1"], nkvh, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_attn_photon_gqa_gate_t1(
        self,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        qkv_buf: torch.Tensor,
        exact_k: torch.Tensor,
        exact_v: torch.Tensor,
        exact_lw: torch.Tensor,
        l1_kv: Optional[torch.Tensor],
        l1_meta: Optional[torch.Tensor],
        l2_k: Optional[torch.Tensor],
        l2_v: Optional[torch.Tensor],
        l2_lw: Optional[torch.Tensor],
        open_g_mask: Optional[torch.Tensor],
        out_gated: torch.Tensor,
        nqh: int, nkvh: int, hd: int, exact_cap: int, wpos: int,
        num_l1: int, cap_l1: int, a1: int, num_l2: int, cap_l2: int, a2: int,
        l2_group_blocks: int, tail_l1_start: int, q_out: int, k_out: int, scaling: float,
    ) -> None:
        p0 = ctypes.c_void_p(q_rot.data_ptr())
        p1 = ctypes.c_void_p(k_rot.data_ptr())
        p2 = ctypes.c_void_p(qkv_buf.data_ptr())
        p3 = ctypes.c_void_p(exact_k.data_ptr())
        p4 = ctypes.c_void_p(exact_v.data_ptr())
        p5 = ctypes.c_void_p(exact_lw.data_ptr())
        p6 = ctypes.c_void_p(l1_kv.data_ptr() if l1_kv is not None else 0)
        p7 = ctypes.c_void_p(l1_meta.data_ptr() if l1_meta is not None else 0)
        p8 = ctypes.c_void_p(l2_k.data_ptr() if l2_k is not None else 0)
        p9 = ctypes.c_void_p(l2_v.data_ptr() if l2_v is not None else 0)
        p10 = ctypes.c_void_p(l2_lw.data_ptr() if l2_lw is not None else 0)
        p11 = ctypes.c_void_p(open_g_mask.data_ptr() if open_g_mask is not None else 0)
        p12 = ctypes.c_void_p(out_gated.data_ptr())
        mask_stride = int(open_g_mask.stride(0)) if open_g_mask is not None else 0
        a0, a1_, a2_, a3_, a4_ = ctypes.c_int(nqh), ctypes.c_int(nkvh), ctypes.c_int(hd), ctypes.c_int(exact_cap), ctypes.c_int(wpos)
        a5, a6, a7, a8, a9, a10 = ctypes.c_int(num_l1), ctypes.c_int(cap_l1), ctypes.c_int(a1), ctypes.c_int(num_l2), ctypes.c_int(cap_l2), ctypes.c_int(a2)
        a11, a12, a13, a14, a15 = ctypes.c_int(l2_group_blocks), ctypes.c_int(tail_l1_start), ctypes.c_int(q_out), ctypes.c_int(k_out), ctypes.c_int(mask_stride)
        aSc = ctypes.c_float(scaling)
        args = (ctypes.c_void_p * 30)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4), ctypes.addressof(p5),
            ctypes.addressof(p6), ctypes.addressof(p7), ctypes.addressof(p8), ctypes.addressof(p9), ctypes.addressof(p10), ctypes.addressof(p11), ctypes.addressof(p12),
            ctypes.addressof(a0), ctypes.addressof(a1_), ctypes.addressof(a2_), ctypes.addressof(a3_), ctypes.addressof(a4_),
            ctypes.addressof(a5), ctypes.addressof(a6), ctypes.addressof(a7), ctypes.addressof(a8), ctypes.addressof(a9), ctypes.addressof(a10),
            ctypes.addressof(a11), ctypes.addressof(a12), ctypes.addressof(a13), ctypes.addressof(a14), ctypes.addressof(a15), ctypes.addressof(aSc),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_photon_gqa_gate_t1"], nqh, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_attn_photon_l1_leaf_route_t1(
        self,
        q_rot: torch.Tensor,
        l1_kv: torch.Tensor,
        l1_meta: torch.Tensor,
        open_g_mask: Optional[torch.Tensor],
        open_leaf_mask: torch.Tensor,
        nkvh: int, kv_groups: int, hd: int, num_l1: int, cap_l1: int, a1: int,
        num_l2: int, l2_group_blocks: int, tail_l1_start: int, k_leaf: int,
        scaling: float, radius_gamma: float,
    ) -> None:
        p0 = ctypes.c_void_p(q_rot.data_ptr())
        p1 = ctypes.c_void_p(l1_kv.data_ptr())
        p2 = ctypes.c_void_p(l1_meta.data_ptr())
        p3 = ctypes.c_void_p(open_g_mask.data_ptr() if open_g_mask is not None else 0)
        p4 = ctypes.c_void_p(open_leaf_mask.data_ptr())
        mask_stride = int(open_g_mask.stride(0)) if open_g_mask is not None else 0
        leaf_mask_stride = int(open_leaf_mask.stride(0))
        aKV, aH, aN1, aC1, aA1 = ctypes.c_int(kv_groups), ctypes.c_int(hd), ctypes.c_int(num_l1), ctypes.c_int(cap_l1), ctypes.c_int(a1)
        aN2, aGB, aTL, aKL = ctypes.c_int(num_l2), ctypes.c_int(l2_group_blocks), ctypes.c_int(tail_l1_start), ctypes.c_int(k_leaf)
        aMS, aLMS = ctypes.c_int(mask_stride), ctypes.c_int(leaf_mask_stride)
        aSc, aRg = ctypes.c_float(scaling), ctypes.c_float(radius_gamma)
        args = (ctypes.c_void_p * 18)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(aKV), ctypes.addressof(aH), ctypes.addressof(aN1), ctypes.addressof(aC1), ctypes.addressof(aA1),
            ctypes.addressof(aN2), ctypes.addressof(aGB), ctypes.addressof(aTL), ctypes.addressof(aKL),
            ctypes.addressof(aMS), ctypes.addressof(aLMS), ctypes.addressof(aSc), ctypes.addressof(aRg),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_photon_l1_leaf_route_t1"], nkvh, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_attn_photon_gqa_leaf_gate_t1(
        self,
        q_rot: torch.Tensor,
        k_rot: torch.Tensor,
        qkv_buf: torch.Tensor,
        exact_k: torch.Tensor,
        exact_v: torch.Tensor,
        exact_lw: torch.Tensor,
        l1_kv: Optional[torch.Tensor],
        l1_meta: Optional[torch.Tensor],
        leaf_kv: Optional[torch.Tensor],
        l2_k: Optional[torch.Tensor],
        l2_v: Optional[torch.Tensor],
        l2_lw: Optional[torch.Tensor],
        open_g_mask: Optional[torch.Tensor],
        open_leaf_mask: Optional[torch.Tensor],
        out_gated: torch.Tensor,
        nqh: int, nkvh: int, hd: int, exact_cap: int, wpos: int,
        num_l1: int, cap_l1: int, a1: int, num_l2: int, cap_l2: int, a2: int,
        l2_group_blocks: int, tail_l1_start: int, leaf_block_size: int,
        q_out: int, k_out: int, scaling: float,
    ) -> None:
        p0 = ctypes.c_void_p(q_rot.data_ptr())
        p1 = ctypes.c_void_p(k_rot.data_ptr())
        p2 = ctypes.c_void_p(qkv_buf.data_ptr())
        p3 = ctypes.c_void_p(exact_k.data_ptr())
        p4 = ctypes.c_void_p(exact_v.data_ptr())
        p5 = ctypes.c_void_p(exact_lw.data_ptr())
        p6 = ctypes.c_void_p(l1_kv.data_ptr() if l1_kv is not None else 0)
        p7 = ctypes.c_void_p(l1_meta.data_ptr() if l1_meta is not None else 0)
        p8 = ctypes.c_void_p(leaf_kv.data_ptr() if leaf_kv is not None else 0)
        p9 = ctypes.c_void_p(l2_k.data_ptr() if l2_k is not None else 0)
        p10 = ctypes.c_void_p(l2_v.data_ptr() if l2_v is not None else 0)
        p11 = ctypes.c_void_p(l2_lw.data_ptr() if l2_lw is not None else 0)
        p12 = ctypes.c_void_p(open_g_mask.data_ptr() if open_g_mask is not None else 0)
        p13 = ctypes.c_void_p(open_leaf_mask.data_ptr() if open_leaf_mask is not None else 0)
        p14 = ctypes.c_void_p(out_gated.data_ptr())
        mask_stride = int(open_g_mask.stride(0)) if open_g_mask is not None else 0
        leaf_mask_stride = int(open_leaf_mask.stride(0)) if open_leaf_mask is not None else 0
        a0, a1_, a2_, a3_, a4_ = ctypes.c_int(nqh), ctypes.c_int(nkvh), ctypes.c_int(hd), ctypes.c_int(exact_cap), ctypes.c_int(wpos)
        a5, a6, a7, a8, a9, a10 = ctypes.c_int(num_l1), ctypes.c_int(cap_l1), ctypes.c_int(a1), ctypes.c_int(num_l2), ctypes.c_int(cap_l2), ctypes.c_int(a2)
        a11, a12, a13 = ctypes.c_int(l2_group_blocks), ctypes.c_int(tail_l1_start), ctypes.c_int(leaf_block_size)
        a14, a15, a16, a17 = ctypes.c_int(q_out), ctypes.c_int(k_out), ctypes.c_int(mask_stride), ctypes.c_int(leaf_mask_stride)
        aSc = ctypes.c_float(scaling)
        args = (ctypes.c_void_p * 34)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4), ctypes.addressof(p5),
            ctypes.addressof(p6), ctypes.addressof(p7), ctypes.addressof(p8), ctypes.addressof(p9), ctypes.addressof(p10), ctypes.addressof(p11),
            ctypes.addressof(p12), ctypes.addressof(p13), ctypes.addressof(p14),
            ctypes.addressof(a0), ctypes.addressof(a1_), ctypes.addressof(a2_), ctypes.addressof(a3_), ctypes.addressof(a4_),
            ctypes.addressof(a5), ctypes.addressof(a6), ctypes.addressof(a7), ctypes.addressof(a8), ctypes.addressof(a9), ctypes.addressof(a10),
            ctypes.addressof(a11), ctypes.addressof(a12), ctypes.addressof(a13),
            ctypes.addressof(a14), ctypes.addressof(a15), ctypes.addressof(a16), ctypes.addressof(a17), ctypes.addressof(aSc),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_photon_gqa_leaf_gate_t1"], nqh, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_ple_gate_conv_add_t1(
        self,
        kv_buf: torch.Tensor,
        h_cur: torch.Tensor,
        norm_key_w_p1: torch.Tensor,
        norm_query_w_p1: torch.Tensor,
        norm_conv_w_p1: torch.Tensor,
        conv_state: torch.Tensor,
        conv_w: torch.Tensor,
        hc_count: int, H: int, state_len: int, k_sz: int, dilation: int, eps: float,
    ) -> None:
        p0 = ctypes.c_void_p(kv_buf.data_ptr())
        p1 = ctypes.c_void_p(h_cur.data_ptr())
        p2 = ctypes.c_void_p(norm_key_w_p1.data_ptr())
        p3 = ctypes.c_void_p(norm_query_w_p1.data_ptr())
        p4 = ctypes.c_void_p(norm_conv_w_p1.data_ptr())
        p5 = ctypes.c_void_p(conv_state.data_ptr())
        p6 = ctypes.c_void_p(conv_w.data_ptr())
        aC, aH, aSL, aKS, aDil = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_int(state_len), ctypes.c_int(k_sz), ctypes.c_int(dilation)
        aEps = ctypes.c_float(eps)
        args = (ctypes.c_void_p * 13)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6),
            ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aSL), ctypes.addressof(aKS), ctypes.addressof(aDil), ctypes.addressof(aEps),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["ple_gate_conv_add_t1"], hc_count, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_gdn_conv1d_recurrence_gated_norm_t1(
        self,
        gdn_in: torch.Tensor,
        conv_state: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: Optional[torch.Tensor],
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        rec_state: torch.Tensor,
        out_bf16: torch.Tensor,
        num_k_heads: int, num_v_heads: int, k_dim: int, v_dim: int,
        state_len: int, k_sz: int, apply_silu: bool,
        z_off: int, b_off: int, a_off: int, norm_eps: float, use_sigmoid_gate: bool,
    ) -> None:
        rep = num_v_heads // num_k_heads
        p0 = ctypes.c_void_p(gdn_in.data_ptr())
        p1 = ctypes.c_void_p(conv_state.data_ptr())
        p2 = ctypes.c_void_p(conv_w.data_ptr())
        p3 = ctypes.c_void_p(conv_b.data_ptr() if conv_b is not None else 0)
        p4 = ctypes.c_void_p(A_log.data_ptr())
        p5 = ctypes.c_void_p(dt_bias.data_ptr())
        p6 = ctypes.c_void_p(norm_w.data_ptr())
        p7 = ctypes.c_void_p(rec_state.data_ptr())
        p8 = ctypes.c_void_p(out_bf16.data_ptr())
        aKH, aVH, aKD, aVD = ctypes.c_int(num_k_heads), ctypes.c_int(num_v_heads), ctypes.c_int(k_dim), ctypes.c_int(v_dim)
        aSL, aKS, aAS = ctypes.c_int(state_len), ctypes.c_int(k_sz), ctypes.c_int(1 if apply_silu else 0)
        aZO, aBO, aAO = ctypes.c_int(z_off), ctypes.c_int(b_off), ctypes.c_int(a_off)
        aEps, aSig = ctypes.c_float(norm_eps), ctypes.c_int(1 if use_sigmoid_gate else 0)
        args = (ctypes.c_void_p * 21)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7), ctypes.addressof(p8),
            ctypes.addressof(aKH), ctypes.addressof(aVH), ctypes.addressof(aKD), ctypes.addressof(aVD),
            ctypes.addressof(aSL), ctypes.addressof(aKS), ctypes.addressof(aAS),
            ctypes.addressof(aZO), ctypes.addressof(aBO), ctypes.addressof(aAO), ctypes.addressof(aEps), ctypes.addressof(aSig),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["gdn_conv1d_recurrence_gated_norm_t1"], num_k_heads, 1, 1, rep * v_dim, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_q4_down_silu_inj_t2(
        self, qw: torch.Tensor, sm: torch.Tensor, normed_bf16: torch.Tensor, out_da: torch.Tensor,
        out_inj: Optional[torch.Tensor], d_out: int, hc_count: int, inv_hc: float, has_inj: int = 1,
    ) -> None:
        out_f = qw.shape[0]
        in_f = normed_bf16.shape[1]
        n_chunks = in_f >> 5
        lanes = 16 if n_chunks >= 32 else 8
        rows_per_blk = 256 // lanes
        p0, p1, p2 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr()), ctypes.c_void_p(normed_bf16.data_ptr())
        p3, p4 = ctypes.c_void_p(out_da.data_ptr()), ctypes.c_void_p(out_inj.data_ptr() if out_inj is not None else 0)
        aO, aI, aD, aC = ctypes.c_int(out_f), ctypes.c_int(in_f), ctypes.c_int(d_out), ctypes.c_int(hc_count)
        aInv, aHas = ctypes.c_float(inv_hc), ctypes.c_int(has_inj)
        args = (ctypes.c_void_p * 11)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(aO), ctypes.addressof(aI), ctypes.addressof(aD), ctypes.addressof(aC), ctypes.addressof(aInv), ctypes.addressof(aHas),
        )
        smem = 2 * (in_f + n_chunks * 8)
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_down_silu_inj_t2"], (out_f + rows_per_blk - 1) // rows_per_blk, 1, 1, 256, 1, 1, smem, self._stream(), args, None
        )

    def launch_hc_q4_up_sigmoid_mix_t2(
        self, qw: torch.Tensor, sm: torch.Tensor, da_bf16: torch.Tensor, normed_bf16: torch.Tensor,
        out_mixed: torch.Tensor, hc_count: int, H: int, d_out: int,
    ) -> None:
        n_chunks = d_out >> 5
        lanes = 16 if n_chunks >= 32 else 8
        cols_per_blk = 256 // lanes
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(da_bf16.data_ptr()), ctypes.c_void_p(normed_bf16.data_ptr()), ctypes.c_void_p(out_mixed.data_ptr())
        aC, aH, aD = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_int(d_out)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aD),
        )
        smem = 2 * (d_out + n_chunks * 8)
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_up_sigmoid_mix_t2"], (H + cols_per_blk - 1) // cols_per_blk, 1, 1, 256, 1, 1, smem, self._stream(), args, None
        )

    def launch_q4_gate_up_silu_t2(
        self, qw: torch.Tensor, sm: torch.Tensor, x_bf16: torch.Tensor, out_act: torch.Tensor, I: int, H: int
    ) -> None:
        n_chunks = H >> 5
        lanes = 32 if n_chunks >= 32 else 8
        rows_per_blk = 256 // lanes
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3 = ctypes.c_void_p(x_bf16.data_ptr()), ctypes.c_void_p(out_act.data_ptr())
        aI, aH = ctypes.c_int(I), ctypes.c_int(H)
        args = (ctypes.c_void_p * 6)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(aI), ctypes.addressof(aH),
        )
        smem = 2 * (H + n_chunks * 8)
        self.hip.hipModuleLaunchKernel(
            self.funcs["q4_sdot4_gate_up_silu_t2"], (I + rows_per_blk - 1) // rows_per_blk, 1, 1, 256, 1, 1, smem, self._stream(), args, None
        )

    def launch_router_topk_se_gate_multiT(
        self, router_all: torch.Tensor, out_idx: torch.Tensor, out_w: torch.Tensor, out_se_gate: torch.Tensor,
        T: int, E: int, K: int, norm_topk: bool,
    ) -> None:
        p0, p1, p2, p3 = (
            ctypes.c_void_p(router_all.data_ptr()), ctypes.c_void_p(out_idx.data_ptr()),
            ctypes.c_void_p(out_w.data_ptr()), ctypes.c_void_p(out_se_gate.data_ptr()),
        )
        aE, aK, aN = ctypes.c_int(E), ctypes.c_int(K), ctypes.c_int(1 if norm_topk else 0)
        args = (ctypes.c_void_p * 7)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(aE), ctypes.addressof(aK), ctypes.addressof(aN),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["router_softmax_topk_se_gate_multiT"], 1, T, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_router_topk_dedup_t2(
        self, router_all: torch.Tensor, out_idx: torch.Tensor, out_w: torch.Tensor, out_se_gate: torch.Tensor,
        dedup_bufs: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        E: int, K: int, norm_topk: bool,
    ) -> None:
        u_slots, u_c0, u_c1, n_u = dedup_bufs
        p0, p1, p2, p3 = (
            ctypes.c_void_p(router_all.data_ptr()), ctypes.c_void_p(out_idx.data_ptr()),
            ctypes.c_void_p(out_w.data_ptr()), ctypes.c_void_p(out_se_gate.data_ptr()),
        )
        p4, p5, p6, p7 = (
            ctypes.c_void_p(u_slots.data_ptr()), ctypes.c_void_p(u_c0.data_ptr()),
            ctypes.c_void_p(u_c1.data_ptr()), ctypes.c_void_p(n_u.data_ptr()),
        )
        aE, aK, aN = ctypes.c_int(E), ctypes.c_int(K), ctypes.c_int(1 if norm_topk else 0)
        args = (ctypes.c_void_p * 11)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
            ctypes.addressof(aE), ctypes.addressof(aK), ctypes.addressof(aN),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["router_softmax_topk_se_gate_t2_dedup"], 1, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_residual_inject_rmsnorm_multiT(
        self, hyper_in: torch.Tensor, blk_out: torch.Tensor, inj: torch.Tensor, next_norm_w: torch.Tensor,
        h_out: torch.Tensor, norm_out: torch.Tensor, T: int, hc_count: int, H: int, eps: float,
    ) -> None:
        p0, p1, p2, p3, p4, p5 = (
            ctypes.c_void_p(hyper_in.data_ptr()), ctypes.c_void_p(blk_out.data_ptr()),
            ctypes.c_void_p(inj.data_ptr()), ctypes.c_void_p(next_norm_w.data_ptr()),
            ctypes.c_void_p(h_out.data_ptr()), ctypes.c_void_p(norm_out.data_ptr()),
        )
        aC, aH, aE = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_float(eps)
        args = (ctypes.c_void_p * 9)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aE),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_residual_inject_rmsnorm_multiT"], hc_count, T, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_residual_inject_moe_rmsnorm_multiT(
        self, hyper_in: torch.Tensor, moe_out: torch.Tensor, se_out: torch.Tensor, se_gate: torch.Tensor,
        inj: torch.Tensor, next_norm_w: torch.Tensor, h_out: torch.Tensor, norm_out: torch.Tensor,
        T: int, hc_count: int, H: int, eps: float,
    ) -> None:
        p0, p1, p2, p3 = (
            ctypes.c_void_p(hyper_in.data_ptr()), ctypes.c_void_p(moe_out.data_ptr()),
            ctypes.c_void_p(se_out.data_ptr()), ctypes.c_void_p(se_gate.data_ptr()),
        )
        p4, p5, p6, p7 = (
            ctypes.c_void_p(inj.data_ptr()), ctypes.c_void_p(next_norm_w.data_ptr()),
            ctypes.c_void_p(h_out.data_ptr()), ctypes.c_void_p(norm_out.data_ptr()),
        )
        aC, aH, aE = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_float(eps)
        args = (ctypes.c_void_p * 11)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
            ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aE),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_residual_inject_moe_rmsnorm_multiT"], hc_count, T, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_residual_inject_moe_multiT(
        self, hyper_in: torch.Tensor, moe_out: torch.Tensor, se_out: torch.Tensor,
        se_gate: torch.Tensor, inj: torch.Tensor, out: torch.Tensor, T: int, hc_count: int, H: int,
    ) -> None:
        p0, p1, p2, p3, p4, p5 = (
            ctypes.c_void_p(hyper_in.data_ptr()), ctypes.c_void_p(moe_out.data_ptr()),
            ctypes.c_void_p(se_out.data_ptr()), ctypes.c_void_p(se_gate.data_ptr()),
            ctypes.c_void_p(inj.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        )
        aC, aH = ctypes.c_int(hc_count), ctypes.c_int(H)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(aC), ctypes.addressof(aH),
        )
        total = hc_count * H
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_residual_inject_moe_multiT"], (total + 255) // 256, T, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_attn_rmsnorm_rope_multiT(
        self, qkv_buf: torch.Tensor, q_nw_p1: torch.Tensor, k_nw_p1: torch.Tensor,
        cos_rows: torch.Tensor, sin_rows: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor,
        T: int, n_q_heads: int, n_kv_heads: int, head_dim: int, rotary_dim: int, eps: float,
    ) -> None:
        p0, p1, p2, p3, p4, p5, p6 = (
            ctypes.c_void_p(qkv_buf.data_ptr()), ctypes.c_void_p(q_nw_p1.data_ptr()), ctypes.c_void_p(k_nw_p1.data_ptr()),
            ctypes.c_void_p(cos_rows.data_ptr()), ctypes.c_void_p(sin_rows.data_ptr()),
            ctypes.c_void_p(q_out.data_ptr()), ctypes.c_void_p(k_out.data_ptr()),
        )
        aQ, aK, aD, aR, aE = ctypes.c_int(n_q_heads), ctypes.c_int(n_kv_heads), ctypes.c_int(head_dim), ctypes.c_int(rotary_dim), ctypes.c_float(eps)
        args = (ctypes.c_void_p * 12)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6),
            ctypes.addressof(aQ), ctypes.addressof(aK), ctypes.addressof(aD), ctypes.addressof(aR), ctypes.addressof(aE),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_qkv_rmsnorm_rope_multiT"], n_q_heads + n_kv_heads, T, 1, head_dim, 1, 1, 0, self._stream(), args, None
        )

    def launch_attn_exact_gqa_gate_t1(
        self, q_rot: torch.Tensor, k_rot: torch.Tensor, qkv_buf: torch.Tensor,
        kv_k: torch.Tensor, kv_v: torch.Tensor, out_gated: torch.Tensor,
        nqh: int, nkvh: int, hd: int, cap: int, write_pos: int, kv_len: int,
        q_out: int, k_out: int, scaling: float,
    ) -> None:
        p0, p1, p2 = ctypes.c_void_p(q_rot.data_ptr()), ctypes.c_void_p(k_rot.data_ptr()), ctypes.c_void_p(qkv_buf.data_ptr())
        p3, p4, p5 = ctypes.c_void_p(kv_k.data_ptr()), ctypes.c_void_p(kv_v.data_ptr()), ctypes.c_void_p(out_gated.data_ptr())
        a0, a1, a2, a3, a4, a5, a6, a7 = (
            ctypes.c_int(nqh), ctypes.c_int(nkvh), ctypes.c_int(hd), ctypes.c_int(cap),
            ctypes.c_int(write_pos), ctypes.c_int(kv_len), ctypes.c_int(q_out), ctypes.c_int(k_out),
        )
        aSc = ctypes.c_float(scaling)
        args = (ctypes.c_void_p * 15)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2),
            ctypes.addressof(p3), ctypes.addressof(p4), ctypes.addressof(p5),
            ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2), ctypes.addressof(a3),
            ctypes.addressof(a4), ctypes.addressof(a5), ctypes.addressof(a6), ctypes.addressof(a7), ctypes.addressof(aSc),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["attn_exact_gqa_gate_t1"], nqh, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_gdn_conv1d_recurrence_gated_norm_multiT(
        self,
        gdn_in: torch.Tensor,
        conv_state: torch.Tensor,
        save_conv_t0: Optional[torch.Tensor],
        save_conv_t1: Optional[torch.Tensor],
        conv_w: torch.Tensor,
        conv_b: Optional[torch.Tensor],
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        rec_state: torch.Tensor,
        save_rec_t0: Optional[torch.Tensor],
        save_rec_t1: Optional[torch.Tensor],
        out_bf16: torch.Tensor,
        T: int, num_k_heads: int, num_v_heads: int, k_dim: int, v_dim: int,
        state_len: int, k_sz: int, apply_silu: bool,
        z_off: int, b_off: int, a_off: int, norm_eps: float, use_sigmoid_gate: bool,
    ) -> None:
        rep = num_v_heads // num_k_heads
        gdn_stride = int(gdn_in.shape[-1])
        p0 = ctypes.c_void_p(gdn_in.data_ptr())
        p1 = ctypes.c_void_p(conv_state.data_ptr())
        p2 = ctypes.c_void_p(save_conv_t0.data_ptr() if save_conv_t0 is not None else 0)
        p3 = ctypes.c_void_p(save_conv_t1.data_ptr() if save_conv_t1 is not None else 0)
        p4 = ctypes.c_void_p(conv_w.data_ptr())
        p5 = ctypes.c_void_p(conv_b.data_ptr() if conv_b is not None else 0)
        p6 = ctypes.c_void_p(A_log.data_ptr())
        p7 = ctypes.c_void_p(dt_bias.data_ptr())
        p8 = ctypes.c_void_p(norm_w.data_ptr())
        p9 = ctypes.c_void_p(rec_state.data_ptr())
        p10 = ctypes.c_void_p(save_rec_t0.data_ptr() if save_rec_t0 is not None else 0)
        p11 = ctypes.c_void_p(save_rec_t1.data_ptr() if save_rec_t1 is not None else 0)
        p12 = ctypes.c_void_p(out_bf16.data_ptr())
        aT, aGS = ctypes.c_int(T), ctypes.c_int(gdn_stride)
        aKH, aVH, aKD, aVD = ctypes.c_int(num_k_heads), ctypes.c_int(num_v_heads), ctypes.c_int(k_dim), ctypes.c_int(v_dim)
        aSL, aKS, aAS = ctypes.c_int(state_len), ctypes.c_int(k_sz), ctypes.c_int(1 if apply_silu else 0)
        aZO, aBO, aAO = ctypes.c_int(z_off), ctypes.c_int(b_off), ctypes.c_int(a_off)
        aEps, aSig = ctypes.c_float(norm_eps), ctypes.c_int(1 if use_sigmoid_gate else 0)
        args = (ctypes.c_void_p * 27)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3),
            ctypes.addressof(p4), ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7),
            ctypes.addressof(p8), ctypes.addressof(p9), ctypes.addressof(p10), ctypes.addressof(p11), ctypes.addressof(p12),
            ctypes.addressof(aT), ctypes.addressof(aGS),
            ctypes.addressof(aKH), ctypes.addressof(aVH), ctypes.addressof(aKD), ctypes.addressof(aVD),
            ctypes.addressof(aSL), ctypes.addressof(aKS), ctypes.addressof(aAS),
            ctypes.addressof(aZO), ctypes.addressof(aBO), ctypes.addressof(aAO), ctypes.addressof(aEps), ctypes.addressof(aSig),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["gdn_conv1d_recurrence_gated_norm_multiT"], num_k_heads, 1, 1, rep * v_dim, 1, 1, 0, self._stream(), args, None
        )

    def launch_quantize_bf16_g32(
        self, x_bf16: torch.Tensor, out_qx: torch.Tensor, out_csc: torch.Tensor, out_csum: torch.Tensor,
        T: int, in_f: int,
    ) -> None:
        p0, p1, p2, p3 = (
            ctypes.c_void_p(x_bf16.data_ptr()), ctypes.c_void_p(out_qx.data_ptr()),
            ctypes.c_void_p(out_csc.data_ptr()), ctypes.c_void_p(out_csum.data_ptr()),
        )
        aI = ctypes.c_int(in_f)
        args = (ctypes.c_void_p * 5)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(aI)
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["quantize_bf16_g32_global"], T, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_q4_gemv_pq(
        self, qw: torch.Tensor, sm: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        out_bf16: torch.Tensor, T: int, in_f: int,
    ) -> None:
        out_f = qw.shape[0]
        n_chunks = in_f >> 5
        lanes = 16 if n_chunks >= 32 else 8
        pW, pS = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        pQ, pC, pM = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        pO = ctypes.c_void_p(out_bf16.data_ptr())
        aO, aI = ctypes.c_int(out_f), ctypes.c_int(in_f)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(pW), ctypes.addressof(pS), ctypes.addressof(pQ), ctypes.addressof(pC),
            ctypes.addressof(pM), ctypes.addressof(pO), ctypes.addressof(aO), ctypes.addressof(aI),
        )
        if T == 1:
            if out_f > 32768:
                rpb = (256 // lanes) * 2
                fn_name = "q4_g32_gemv_t1_v2_pq"
            else:
                rpb = 256 // lanes
                fn_name = "q4_g32_gemv_t1_v1_pq"
        elif T == 2:
            if out_f >= 2048:
                rpb = (256 // lanes) * 2
                fn_name = "q4_g32_gemv_t2_v2_pq"
            else:
                rpb = 256 // lanes
                fn_name = "q4_g32_gemv_t2_v1_pq"
        else:
            raise ValueError(f"launch_q4_gemv_pq supports T=1..2, got T={T}")
        self.hip.hipModuleLaunchKernel(
            self.funcs[fn_name], (out_f + rpb - 1) // rpb, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_q4_down_silu_inj_t1_pq(
        self, qw: torch.Tensor, sm: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        out_da: torch.Tensor, out_inj: Optional[torch.Tensor],
        out_f: int, in_f: int, d_out: int, hc_count: int, inv_hc: float, has_inj: int = 1,
    ) -> None:
        n_chunks = in_f >> 5
        rpb = 4 if (in_f >= 4096 and out_f <= 512) else (256 // (16 if n_chunks >= 32 else 8))
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        p5, p6 = ctypes.c_void_p(out_da.data_ptr()), ctypes.c_void_p(out_inj.data_ptr() if out_inj is not None else 0)
        aO, aI, aD, aC = ctypes.c_int(out_f), ctypes.c_int(in_f), ctypes.c_int(d_out), ctypes.c_int(hc_count)
        aInv, aHas = ctypes.c_float(inv_hc), ctypes.c_int(has_inj)
        args = (ctypes.c_void_p * 13)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(p5), ctypes.addressof(p6),
            ctypes.addressof(aO), ctypes.addressof(aI), ctypes.addressof(aD), ctypes.addressof(aC), ctypes.addressof(aInv), ctypes.addressof(aHas),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_down_silu_inj_t1_pq"], (out_f + rpb - 1) // rpb, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_q4_down_silu_inj_t2_pq(
        self, qw: torch.Tensor, sm: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        out_da: torch.Tensor, out_inj: Optional[torch.Tensor],
        out_f: int, in_f: int, d_out: int, hc_count: int, inv_hc: float, has_inj: int = 1,
    ) -> None:
        n_chunks = in_f >> 5
        rpb = 4 if (in_f >= 4096 and out_f <= 512) else (256 // (16 if n_chunks >= 32 else 8))
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        p5, p6 = ctypes.c_void_p(out_da.data_ptr()), ctypes.c_void_p(out_inj.data_ptr() if out_inj is not None else 0)
        aO, aI, aD, aC = ctypes.c_int(out_f), ctypes.c_int(in_f), ctypes.c_int(d_out), ctypes.c_int(hc_count)
        aInv, aHas = ctypes.c_float(inv_hc), ctypes.c_int(has_inj)
        args = (ctypes.c_void_p * 13)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(p5), ctypes.addressof(p6),
            ctypes.addressof(aO), ctypes.addressof(aI), ctypes.addressof(aD), ctypes.addressof(aC), ctypes.addressof(aInv), ctypes.addressof(aHas),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_down_silu_inj_t2_pq"], (out_f + rpb - 1) // rpb, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_q4_up_sigmoid_mix_t1_pq(
        self, qw: torch.Tensor, sm: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        normed_bf16: torch.Tensor, out_mixed: torch.Tensor, hc_count: int, H: int, d_out: int,
    ) -> None:
        n_chunks = d_out >> 5
        lanes = 16 if n_chunks >= 32 else 8
        cols_per_blk = 256 // lanes
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        p5, p6 = ctypes.c_void_p(normed_bf16.data_ptr()), ctypes.c_void_p(out_mixed.data_ptr())
        aC, aH, aD = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_int(d_out)
        args = (ctypes.c_void_p * 10)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aD),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_up_sigmoid_mix_t1_pq"], (H + cols_per_blk - 1) // cols_per_blk, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_hc_q4_up_sigmoid_mix_t2_pq(
        self, qw: torch.Tensor, sm: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        normed_bf16: torch.Tensor, out_mixed: torch.Tensor, hc_count: int, H: int, d_out: int,
    ) -> None:
        n_chunks = d_out >> 5
        lanes = 16 if n_chunks >= 32 else 8
        cols_per_blk = 256 // lanes
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        p5, p6 = ctypes.c_void_p(normed_bf16.data_ptr()), ctypes.c_void_p(out_mixed.data_ptr())
        aC, aH, aD = ctypes.c_int(hc_count), ctypes.c_int(H), ctypes.c_int(d_out)
        args = (ctypes.c_void_p * 10)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(aC), ctypes.addressof(aH), ctypes.addressof(aD),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["hc_q4_up_sigmoid_mix_t2_pq"], (H + cols_per_blk - 1) // cols_per_blk, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_q4_gate_up_silu_t1_pq(
        self, qw: torch.Tensor, sm: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        out_act: torch.Tensor, I: int, H: int,
    ) -> None:
        n_chunks = H >> 5
        lanes = 32 if n_chunks >= 32 else 8
        rpb = 256 // lanes
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        p5 = ctypes.c_void_p(out_act.data_ptr())
        aI, aH = ctypes.c_int(I), ctypes.c_int(H)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(p5), ctypes.addressof(aI), ctypes.addressof(aH),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["q4_sdot4_gate_up_silu_t1_pq"], (I + rpb - 1) // rpb, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_q4_gate_up_silu_t2_pq(
        self, qw: torch.Tensor, sm: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        out_act: torch.Tensor, I: int, H: int,
    ) -> None:
        n_chunks = H >> 5
        lanes = 32 if n_chunks >= 32 else 8
        rpb = 256 // lanes
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        p5 = ctypes.c_void_p(out_act.data_ptr())
        aI, aH = ctypes.c_int(I), ctypes.c_int(H)
        args = (ctypes.c_void_p * 8)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(p5), ctypes.addressof(aI), ctypes.addressof(aH),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["q4_sdot4_gate_up_silu_t2_pq"], (I + rpb - 1) // rpb, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )

    def launch_q4_lm_head_indexed_argmax(
        self, qw: torch.Tensor, sm: torch.Tensor, x_bf16: torch.Tensor,
        g_qx: torch.Tensor, g_csc: torch.Tensor, g_csum: torch.Tensor,
        vocab_ids: torch.Tensor, n_vocab: int,
        blk_val: torch.Tensor, blk_idx: torch.Tensor, out_tok: torch.Tensor, in_f: int,
    ) -> None:
        self.launch_quantize_bf16_g32(x_bf16, g_qx, g_csc, g_csum, 1, in_f)
        n_chunks = in_f >> 5
        lanes = 16 if n_chunks >= 32 else 8
        rpb = (256 // lanes) * 2
        n_blocks = (n_vocab + rpb - 1) // rpb
        p0, p1 = ctypes.c_void_p(qw.data_ptr()), ctypes.c_void_p(sm.data_ptr())
        p2, p3, p4 = ctypes.c_void_p(g_qx.data_ptr()), ctypes.c_void_p(g_csc.data_ptr()), ctypes.c_void_p(g_csum.data_ptr())
        p5, p6, p7 = ctypes.c_void_p(vocab_ids.data_ptr()), ctypes.c_void_p(blk_val.data_ptr()), ctypes.c_void_p(blk_idx.data_ptr())
        aV, aI = ctypes.c_int(n_vocab), ctypes.c_int(in_f)
        args1 = (ctypes.c_void_p * 10)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(p2), ctypes.addressof(p3), ctypes.addressof(p4),
            ctypes.addressof(p5), ctypes.addressof(p6), ctypes.addressof(p7), ctypes.addressof(aV), ctypes.addressof(aI),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["q4_g32_gemv_indexed_argmax_t1"], n_blocks, 1, 1, 256, 1, 1, 0, self._stream(), args1, None
        )
        q3 = ctypes.c_void_p(out_tok.data_ptr())
        aNB = ctypes.c_int(n_blocks)
        args2 = (ctypes.c_void_p * 4)(
            ctypes.addressof(p6), ctypes.addressof(p7), ctypes.addressof(q3), ctypes.addressof(aNB),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["argmax_reduce_blocks"], 1, 1, 1, 256, 1, 1, 0, self._stream(), args2, None
        )

    def launch_gdn_reg32(
        self,
        gdn_in: torch.Tensor,
        conv_state: torch.Tensor,
        save_conv_t0: Optional[torch.Tensor],
        conv_w: torch.Tensor,
        conv_b: Optional[torch.Tensor],
        gdn_qk_fp32: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        rec_state: torch.Tensor,
        save_rec_t0: Optional[torch.Tensor],
        out_bf16: torch.Tensor,
        T: int, num_k_heads: int, num_v_heads: int,
        state_len: int, k_sz: int, apply_silu: bool,
        z_off: int, b_off: int, a_off: int, norm_eps: float, use_sigmoid_gate: bool,
    ) -> None:
        stream = self._stream()
        gdn_stride = int(gdn_in.shape[-1])
        p_in = ctypes.c_void_p(gdn_in.data_ptr())
        p_cs = ctypes.c_void_p(conv_state.data_ptr())
        p_sc = ctypes.c_void_p(save_conv_t0.data_ptr() if save_conv_t0 is not None else 0)
        p_cw = ctypes.c_void_p(conv_w.data_ptr())
        p_cb = ctypes.c_void_p(conv_b.data_ptr() if conv_b is not None else 0)
        p_qk = ctypes.c_void_p(gdn_qk_fp32.data_ptr())
        aT, aGS = ctypes.c_int(T), ctypes.c_int(gdn_stride)
        aKH, aKD = ctypes.c_int(num_k_heads), ctypes.c_int(128)
        aSL, aKS, aAS = ctypes.c_int(state_len), ctypes.c_int(k_sz), ctypes.c_int(1 if apply_silu else 0)
        args_qk = (ctypes.c_void_p * 13)(
            ctypes.addressof(p_in), ctypes.addressof(p_cs), ctypes.addressof(p_sc),
            ctypes.addressof(p_cw), ctypes.addressof(p_cb), ctypes.addressof(p_qk),
            ctypes.addressof(aT), ctypes.addressof(aGS), ctypes.addressof(aKH), ctypes.addressof(aKD),
            ctypes.addressof(aSL), ctypes.addressof(aKS), ctypes.addressof(aAS),
        )
        self.hip.hipModuleLaunchKernel(
            self.funcs["gdn_conv1d_qk_l2norm_multiT"], num_k_heads, 1, 1, 128, 1, 1, 0, stream, args_qk, None
        )

        p_al = ctypes.c_void_p(A_log.data_ptr())
        p_dt = ctypes.c_void_p(dt_bias.data_ptr())
        p_nw = ctypes.c_void_p(norm_w.data_ptr())
        p_rs = ctypes.c_void_p(rec_state.data_ptr())
        p_sr = ctypes.c_void_p(save_rec_t0.data_ptr() if save_rec_t0 is not None else 0)
        p_out = ctypes.c_void_p(out_bf16.data_ptr())
        aVH = ctypes.c_int(num_v_heads)
        aZO, aBO, aAO = ctypes.c_int(z_off), ctypes.c_int(b_off), ctypes.c_int(a_off)
        aEps, aSig = ctypes.c_float(norm_eps), ctypes.c_int(1 if use_sigmoid_gate else 0)
        if T == 1:
            args_r = (ctypes.c_void_p * 20)(
                ctypes.addressof(p_in), ctypes.addressof(p_cs), ctypes.addressof(p_cw), ctypes.addressof(p_cb),
                ctypes.addressof(p_qk), ctypes.addressof(p_al), ctypes.addressof(p_dt), ctypes.addressof(p_nw),
                ctypes.addressof(p_rs), ctypes.addressof(p_out),
                ctypes.addressof(aKH), ctypes.addressof(aVH), ctypes.addressof(aSL), ctypes.addressof(aKS), ctypes.addressof(aAS),
                ctypes.addressof(aZO), ctypes.addressof(aBO), ctypes.addressof(aAO), ctypes.addressof(aEps), ctypes.addressof(aSig),
            )
            self.hip.hipModuleLaunchKernel(
                self.funcs["gdn_recur_vconv_norm_reg32_t1"], num_v_heads, 1, 1, 512, 1, 1, 0, stream, args_r, None
            )
        else:
            args_r = (ctypes.c_void_p * 23)(
                ctypes.addressof(p_in), ctypes.addressof(p_cs), ctypes.addressof(p_sc), ctypes.addressof(p_cw), ctypes.addressof(p_cb),
                ctypes.addressof(p_qk), ctypes.addressof(p_al), ctypes.addressof(p_dt), ctypes.addressof(p_nw),
                ctypes.addressof(p_rs), ctypes.addressof(p_sr), ctypes.addressof(p_out),
                ctypes.addressof(aGS), ctypes.addressof(aKH), ctypes.addressof(aVH), ctypes.addressof(aSL), ctypes.addressof(aKS), ctypes.addressof(aAS),
                ctypes.addressof(aZO), ctypes.addressof(aBO), ctypes.addressof(aAO), ctypes.addressof(aEps), ctypes.addressof(aSig),
            )
            self.hip.hipModuleLaunchKernel(
                self.funcs["gdn_recur_vconv_norm_reg32_t2"], num_v_heads, 1, 1, 512, 1, 1, 0, stream, args_r, None
            )

    def launch_photon_mask_exact_lw_batch(self, lw_ptrs: torch.Tensor, slots: torch.Tensor, n_layers: int) -> None:
        p0 = ctypes.c_void_p(lw_ptrs.data_ptr())
        p1 = ctypes.c_void_p(slots.data_ptr())
        aN = ctypes.c_int(n_layers)
        args = (ctypes.c_void_p * 3)(ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(aN))
        self.hip.hipModuleLaunchKernel(
            self.funcs["photon_mask_exact_lw_batch"], 1, 1, 1, 32, 1, 1, 0, self._stream(), args, None
        )

    def launch_add_broadcast_bf16(self, h: torch.Tensor, ep: torch.Tensor, T: int, hc_c: int, H: int) -> None:
        p0, p1 = ctypes.c_void_p(h.data_ptr()), ctypes.c_void_p(ep.data_ptr())
        aT, aC, aH = ctypes.c_int(T), ctypes.c_int(hc_c), ctypes.c_int(H)
        args = (ctypes.c_void_p * 5)(
            ctypes.addressof(p0), ctypes.addressof(p1), ctypes.addressof(aT), ctypes.addressof(aC), ctypes.addressof(aH)
        )
        n_elem = T * hc_c * H
        self.hip.hipModuleLaunchKernel(
            self.funcs["add_broadcast_bf16"], (n_elem + 255) // 256, 1, 1, 256, 1, 1, 0, self._stream(), args, None
        )


class HipInt8Linear(nn.Module):
    """
    RDNA3 `sudot4` INT8 Weight-Only Linear (2x 省VRAM + 2.5〜3.6x 高速デコード GEMV)。
    - `T <= 4` (デコード / MTP 検証): カスタム HIP `int8_sdot4_gemv_multiT` (60〜90 GB/s)
    - `T > 4`  (プリフィル): オンザフライ BF16 展開 + rocBLAS GEMM
    """

    def __init__(self, w_int8: torch.Tensor, row_scale: torch.Tensor, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.out_features, self.in_features = w_int8.shape
        self.register_buffer("w_int8", w_int8.contiguous())
        self.register_buffer("row_scale", row_scale.float().contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16).contiguous())
        else:
            self.bias = None
        self._hip: Optional[HipRuntime] = None

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, device: torch.device) -> "HipInt8Linear":
        w_src = linear.weight.detach()
        out_f, in_f = w_src.shape
        if out_f > 32768 and device.type == "cuda":
            # 大語彙 lm_head 用: VRAM ピーク節約のためチャンク量子化 (追加 VRAM < 100 MiB)
            w_i8 = torch.empty((out_f, in_f), dtype=torch.int8, device=device)
            sc = torch.empty((out_f,), dtype=torch.float32, device=device)
            chunk = 16384
            for s0 in range(0, out_f, chunk):
                s1 = min(s0 + chunk, out_f)
                wc = w_src[s0:s1].to(device=device, dtype=torch.float32)
                scc = (wc.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
                w_i8[s0:s1].copy_(torch.round(wc / scc.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8))
                sc[s0:s1].copy_(scc)
                del wc, scc
        else:
            w = w_src.to(device=device, dtype=torch.float32)
            sc = (w.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
            w_i8 = torch.round(w / sc.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8).contiguous()
        bias = linear.bias.detach().to(device) if linear.bias is not None else None
        mod = cls(w_i8, sc, bias=bias)
        mod._hip = HipRuntime.get()
        return mod

    @classmethod
    @torch.no_grad()
    def from_weight_tensor(cls, weight: torch.Tensor, device: torch.device) -> "HipInt8Linear":
        w = weight.detach().to(device=device, dtype=torch.float32)
        sc = (w.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        w_i8 = torch.round(w / sc.unsqueeze(-1)).clamp_(-127, 127).to(torch.int8).contiguous()
        mod = cls(w_i8, sc, bias=None)
        mod._hip = HipRuntime.get()
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        T = x_2d.shape[0]
        if (
            x_2d.device.type == "cuda"
            and x_2d.dtype == torch.bfloat16
            and (self.in_features & 15) == 0
        ):
            hip = self._hip or HipRuntime.get()
            if hip.available:
                if T <= 4:
                    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                    out = torch.empty((T, self.out_features), dtype=torch.bfloat16, device=x_c.device)
                    hip.launch_int8_gemv(self.w_int8, self.row_scale, x_c, out)
                    if self.bias is not None:
                        out.add_(self.bias)
                    return out.reshape(*orig_shape, self.out_features)
                elif self.out_features > 32768:
                    # 大語彙 lm_head のプリフィル時: 970 MiB の BF16 展開を避け 4 トークンずつ sudot4 実行 (追加 VRAM 0)
                    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                    out = torch.empty((T, self.out_features), dtype=torch.bfloat16, device=x_c.device)
                    for s0 in range(0, T, 4):
                        s1 = min(s0 + 4, T)
                        hip.launch_int8_gemv(self.w_int8, self.row_scale, x_c[s0:s1].contiguous(), out[s0:s1])
                    if self.bias is not None:
                        out.add_(self.bias)
                    return out.reshape(*orig_shape, self.out_features)

        w_dt = self.w_int8.to(x_2d.dtype) * self.row_scale.to(x_2d.dtype).unsqueeze(-1)
        out = F.linear(x_2d, w_dt, self.bias.to(x_2d.dtype) if self.bias is not None else None)
        return out.reshape(*orig_shape, self.out_features)


@torch.no_grad()
def pack_q4_g32_interleaved(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    重み `(out_f, in_f)` (in_f % 32 == 0) を RDNA3 `sudot4` 用
    インターリーブ非対称 4-bit (`Q4_G32_ASYM`, 5.0 bpw = 20 bytes / 32 vals) へパックする。
      - qw: `(out_f, nc, 4)` int32  (1 uint4 / 32 vals; バイト j=0..3 の下位=q[j], 上位=q[j+4])
      - sm: `(out_f, nc, 2)` float16 [scale, min]
    """
    out_f, in_f = w.shape
    assert (in_f & 31) == 0, f"Q4_G32 requires in_f % 32 == 0, got {in_f}"
    nc = in_f >> 5
    wg = w.float().reshape(out_f, nc, 32)
    wmin = wg.amin(dim=-1, keepdim=True)
    wmax = wg.amax(dim=-1, keepdim=True)
    sc = ((wmax - wmin) / 15.0).clamp_min(1e-8)
    q = torch.round((wg - wmin) / sc).clamp_(0, 15).to(torch.uint8).view(out_f, nc, 4, 8)
    packed_b = ((q[..., :4] & 0x0F) | ((q[..., 4:] & 0x0F) << 4)).contiguous()
    qw = packed_b.view(torch.int32).reshape(out_f, nc, 4).contiguous()
    sm = torch.cat([sc, wmin], dim=-1).to(torch.float16).contiguous()
    return qw, sm


pack_q4_g128_interleaved = pack_q4_g32_interleaved


class HipQ4Linear(nn.Module):
    """
    RDNA3 `sudot4` Q4_G32_ASYM Weight-Only Linear (5.0 bpw, 65-74 GB/s, G128比 MSE 2.2x 改善)。
    - `T == 1` (デコード): カスタム HIP `q4_g32_gemv_t1_v1` / `_v2`
    - `T == 2..4` (検証): `q4_sdot4_gemv_multiT`
    - `T > 4` (プリフィル): オンザフライ BF16 展開 + rocBLAS GEMM (大語彙時は 4トークンチャンク実行で OOM 回避)
    """

    def __init__(
        self,
        qw: torch.Tensor,
        sm: torch.Tensor,
        out_features: int,
        in_features: int,
        bias: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.nc = self.in_features >> 5
        self.register_buffer("qw", qw.contiguous())
        self.register_buffer("sm", sm.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.bfloat16).contiguous())
        else:
            self.bias = None
        self._hip: Optional[HipRuntime] = None

    @classmethod
    def from_tensors(
        cls,
        qw: torch.Tensor,
        sm: torch.Tensor,
        out_features: int,
        in_features: int,
        bias: Optional[torch.Tensor] = None,
    ) -> "HipQ4Linear":
        mod = cls(qw, sm, out_features, in_features, bias=bias)
        mod._hip = HipRuntime.get()
        return mod

    @classmethod
    @torch.no_grad()
    def from_weight_tensor(
        cls,
        weight: torch.Tensor,
        device: torch.device,
        bias: Optional[torch.Tensor] = None,
    ) -> "HipQ4Linear":
        w_src = weight.detach()
        out_f, in_f = w_src.shape
        nc = in_f >> 5
        if out_f > 32768 and device.type == "cuda":
            qw = torch.empty((out_f, nc, 4), dtype=torch.int32, device=device)
            sm = torch.empty((out_f, nc, 2), dtype=torch.float16, device=device)
            chunk = 16384
            for s0 in range(0, out_f, chunk):
                s1 = min(s0 + chunk, out_f)
                wc = w_src[s0:s1].to(device=device, dtype=torch.float32)
                c_qw, c_sm = pack_q4_g32_interleaved(wc)
                qw[s0:s1].copy_(c_qw)
                sm[s0:s1].copy_(c_sm)
                del wc, c_qw, c_sm
        elif w_src.device.type == "cpu":
            qw_cpu, sm_cpu = pack_q4_g32_interleaved(w_src)
            qw = qw_cpu.to(device=device)
            sm = sm_cpu.to(device=device)
            del qw_cpu, sm_cpu
        else:
            w = w_src.to(device=device, dtype=torch.float32)
            qw, sm = pack_q4_g32_interleaved(w)
        b_dev = bias.detach().to(device) if bias is not None else None
        mod = cls(qw, sm, out_f, in_f, bias=b_dev)
        mod._hip = HipRuntime.get()
        return mod

    @classmethod
    @torch.no_grad()
    def from_linear(cls, linear: nn.Linear, device: torch.device) -> "HipQ4Linear":
        return cls.from_weight_tensor(linear.weight, device=device, bias=linear.bias)

    def dequant_bf16(self) -> torch.Tensor:
        if self.qw.device.type == "cuda":
            hip = self._hip or HipRuntime.get()
            if hip.available:
                out = torch.empty((self.out_features, self.in_features), dtype=torch.bfloat16, device=self.qw.device)
                hip.launch_q4_dequant_bf16(self.qw, self.sm, out)
                return out
        wb = self.qw.view(torch.uint8).view(self.out_features, self.nc, 4, 4)
        q = torch.cat([(wb & 0x0F), (wb >> 4)], dim=-1).view(self.out_features, self.nc, 32).to(torch.float16)
        return (q * self.sm[..., 0:1] + self.sm[..., 1:2]).view(self.out_features, self.in_features).to(torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        T = x_2d.shape[0]
        if (
            x_2d.device.type == "cuda"
            and x_2d.dtype == torch.bfloat16
            and (self.in_features & 31) == 0
        ):
            hip = self._hip or HipRuntime.get()
            if hip.available:
                smem_req = T * (self.in_features + self.nc * 8)
                if T <= 4 and smem_req <= 64000:
                    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                    out = torch.empty((T, self.out_features), dtype=torch.bfloat16, device=x_c.device)
                    hip.launch_q4_gemv(self.qw, self.sm, x_c, out)
                    if self.bias is not None:
                        out.add_(self.bias)
                    return out.reshape(*orig_shape, self.out_features)
                elif self.out_features > 32768:
                    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                    out = torch.empty((T, self.out_features), dtype=torch.bfloat16, device=x_c.device)
                    step_t = 4 if (4 * (self.in_features + self.nc * 8) <= 64000) else 1
                    for s0 in range(0, T, step_t):
                        s1 = min(s0 + step_t, T)
                        hip.launch_q4_gemv(self.qw, self.sm, x_c[s0:s1].contiguous(), out[s0:s1])
                    if self.bias is not None:
                        out.add_(self.bias)
                    return out.reshape(*orig_shape, self.out_features)

        w_dt = self.dequant_bf16()
        if w_dt.dtype != x_2d.dtype:
            w_dt = w_dt.to(x_2d.dtype)
        out = F.linear(x_2d, w_dt, self.bias.to(x_2d.dtype) if self.bias is not None else None)
        return out.reshape(*orig_shape, self.out_features)


def _make_hip_linear_from_module(lin: nn.Linear, device: torch.device, use_dense_q4: bool) -> nn.Module:
    in_f = lin.weight.shape[1]
    if use_dense_q4 and in_f >= 128 and (in_f & 31) == 0:
        return HipQ4Linear.from_linear(lin, device=device)
    return HipInt8Linear.from_linear(lin, device=device)


def _make_hip_linear_from_weight(weight: torch.Tensor, device: torch.device, use_dense_q4: bool) -> nn.Module:
    in_f = weight.shape[1]
    if use_dense_q4 and in_f >= 128 and (in_f & 31) == 0:
        return HipQ4Linear.from_weight_tensor(weight, device=device)
    return HipInt8Linear.from_weight_tensor(weight, device=device)


@torch.no_grad()
def quantize_language_linears_hip_int8(
    model: nn.Module,
    gpu_device: torch.device,
    quantize_lm_head: bool = True,
    quantize_router: bool = False,
    min_in_features: int = 256,
    use_dense_q4: bool = False,
) -> Dict[str, Any]:
    """
    非 MoE 言語層の nn.Linear および lm_head を HipInt8Linear または HipQ4Linear (RDNA3 sudot4) へ変換する。
    (VRAM 削減により MoE キャッシュ容量を増やしつつ、全線形層を高速化)
    """
    converted_i8 = 0
    converted_q4 = 0
    saved_bytes = 0

    def _lin_bytes(qmod: nn.Module) -> int:
        if isinstance(qmod, HipQ4Linear):
            return qmod.qw.numel() * qmod.qw.element_size() + qmod.sm.numel() * qmod.sm.element_size()
        return qmod.w_int8.numel() + qmod.row_scale.numel() * 4

    def _convert_tree(parent: nn.Module, prefix: str = "") -> None:
        nonlocal converted_i8, converted_q4, saved_bytes
        for name, child in list(parent.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                out_f, in_f = child.weight.shape
                if not quantize_router and (name == "gate" or full.endswith(".mlp.gate")):
                    continue
                if in_f >= min_in_features and (in_f & 15) == 0 and child.weight.device.type != "meta":
                    orig_b = child.weight.numel() * child.weight.element_size()
                    qmod = _make_hip_linear_from_module(child, device=gpu_device, use_dense_q4=use_dense_q4)
                    new_b = _lin_bytes(qmod)
                    setattr(parent, name, qmod)
                    if isinstance(qmod, HipQ4Linear):
                        converted_q4 += 1
                    else:
                        converted_i8 += 1
                    saved_bytes += max(0, orig_b - new_b)
            else:
                _convert_tree(child, full)

    lm = getattr(getattr(model, "model", None), "language_model", None) or getattr(model, "model", None) or model
    _convert_tree(lm)

    if quantize_lm_head and hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        orig_b = model.lm_head.weight.numel() * model.lm_head.weight.element_size()
        q_lm = _make_hip_linear_from_module(model.lm_head, device=gpu_device, use_dense_q4=use_dense_q4)
        new_b = _lin_bytes(q_lm)
        model.lm_head = q_lm
        if isinstance(q_lm, HipQ4Linear):
            converted_q4 += 1
        else:
            converted_i8 += 1
        saved_bytes += max(0, orig_b - new_b)

    return {
        "hip_int8_linears_converted": converted_i8,
        "hip_q4_linears_converted": converted_q4,
        "vram_saved_mib": round(saved_bytes / (1024.0 ** 2), 2),
    }


@torch.no_grad()
def _fuse_and_quantize_qwen4_modules_hip(
    root: nn.Module,
    gpu_device: torch.device,
    hip: HipRuntime,
    use_dense_q4: bool = False,
) -> Dict[str, int]:
    """
    Qwen4 の各サブモジュールをカスタム HIP カーネル + HipInt8Linear/HipQ4Linear (sudot4) へ置換・融合する:
      - Qwen4MoeTextGatedResidual (HyperConnections): RMSNorm + down/inj + SiLU/Inj + up + SigmoidMix
      - Qwen4MoeTextMLP (shared_expert): gate_up + silu_mul_bf16 + down
      - Qwen4MoeTextGatedDeltaNet: fused in_proj + gdn_conv1d_silu_t1 + gdn_recurrence_gated_norm + out_proj
      - Qwen4MoeTextAttention: q_proj/k_proj/v_proj 結合 + o_proj
      - Qwen4MoeTextDecoderLayer: 残差注入を hc_residual_inject_bf16 へ融合 (T <= 4)
    """
    stats = {"hc_hip": 0, "se_hip": 0, "gdn_hip": 0, "attn_qkv_fused": 0, "layer_inject_hip": 0}

    def _launch_gemv_any(lin_mod: nn.Module, x_c: torch.Tensor, out: torch.Tensor) -> None:
        if isinstance(lin_mod, HipQ4Linear):
            hip.launch_q4_gemv(lin_mod.qw, lin_mod.sm, x_c, out)
        else:
            hip.launch_int8_gemv(lin_mod.w_int8, lin_mod.row_scale, x_c, out)

    for name, mod in root.named_modules():
        cls = type(mod).__name__

        # 1. HyperConnections (Qwen4MoeTextGatedResidual)
        if cls == "Qwen4MoeTextGatedResidual" and hasattr(mod, "_fast_hc_norm_w"):
            hc_c = int(mod.hc_count)
            H = int(mod.hidden_size)
            eps = float(mod.hc_norm.eps)
            inv_hc = 1.0 / float(hc_c)
            mod._fast_hc_norm_w = mod._fast_hc_norm_w.to(device=gpu_device, dtype=torch.bfloat16).contiguous()

            # Convert _fast_di_w (or input_mix_weight_down) and input_mix_weight_up
            if getattr(mod, "_fast_di_w", None) is not None:
                mod._hip_di_lin = _make_hip_linear_from_weight(mod._fast_di_w, device=gpu_device, use_dense_q4=use_dense_q4)
                mod._fast_di_w = None
                if "_fast_di_w" in mod._buffers:
                    del mod._buffers["_fast_di_w"]
                d_out = int(mod._fast_d_out)
            elif isinstance(getattr(mod, "input_mix_weight_down", None), nn.Linear):
                mod._hip_di_lin = _make_hip_linear_from_module(mod.input_mix_weight_down, device=gpu_device, use_dense_q4=use_dense_q4)
                d_out = int(mod._hip_di_lin.out_features)
                mod.input_mix_weight_down = mod._hip_di_lin
            else:
                continue

            if isinstance(mod.input_mix_weight_up, nn.Linear):
                mod._hip_up_lin = _make_hip_linear_from_module(mod.input_mix_weight_up, device=gpu_device, use_dense_q4=use_dense_q4)
                mod.input_mix_weight_up = mod._hip_up_lin
            elif isinstance(mod.input_mix_weight_up, (HipInt8Linear, HipQ4Linear)):
                mod._hip_up_lin = mod.input_mix_weight_up
            else:
                continue

            has_inj = getattr(mod, "_fast_d_out", 0) > 0 and mod._hip_di_lin.out_features == d_out + hc_c

            def _make_hip_hc_fwd(hc_mod: nn.Module, _hc_c: int, _H: int, _eps: float, _inv_hc: float, _d_out: int, _has_inj: bool):
                def hip_hc_forward(hyper_input: torch.Tensor):
                    orig_shape = hyper_input.shape[:-1]
                    T = int(hyper_input.numel() // (_hc_c * _H))
                    if (
                        T <= 4
                        and hyper_input.device.type == "cuda"
                        and hyper_input.dtype == torch.bfloat16
                    ):
                        x_c = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
                        x_2d = x_c.view(T, _hc_c * _H)
                        normed = torch.empty_like(x_2d)
                        hip.launch_hc_group_rmsnorm(x_2d, hc_mod._fast_hc_norm_w, normed, _hc_c, _H, _eps)

                        di = torch.empty((T, hc_mod._hip_di_lin.out_features), dtype=torch.bfloat16, device=x_c.device)
                        _launch_gemv_any(hc_mod._hip_di_lin, normed, di)

                        if _has_inj:
                            down_act = torch.empty((T, _d_out), dtype=torch.bfloat16, device=x_c.device)
                            inj = torch.empty((T, _hc_c), dtype=torch.bfloat16, device=x_c.device)
                            hip.launch_hc_silu_inj(di, down_act, inj, T, _d_out, _hc_c, _inv_hc)
                        else:
                            down_act = F.silu(di * _inv_hc)
                            inj = None

                        up_out = torch.empty((T, _hc_c * _H), dtype=torch.bfloat16, device=x_c.device)
                        _launch_gemv_any(hc_mod._hip_up_lin, down_act, up_out)

                        mixed = torch.empty((T, _H), dtype=torch.bfloat16, device=x_c.device)
                        hip.launch_hc_sigmoid_mix(up_out, normed, mixed, T, _hc_c, _H)
                        mixed_out = mixed.view(*orig_shape, _H)
                        if _has_inj:
                            return mixed_out, hyper_input, inj.view(*orig_shape, _hc_c)
                        return mixed_out

                    # Prefill fallback (T > 4)
                    dt = hyper_input.dtype
                    xf = hyper_input.reshape(*orig_shape, _hc_c, _H)
                    rstd = torch.rsqrt(xf.float().pow(2).mean(dim=-1, keepdim=True) + _eps).to(dt)
                    normed_p = (xf * rstd).flatten(-2) * hc_mod._fast_hc_norm_w
                    di_p = hc_mod._hip_di_lin(normed_p)
                    if _has_inj:
                        down_p, inj_raw = di_p[..., :_d_out], di_p[..., _d_out:]
                        w_mix = torch.sigmoid(hc_mod._hip_up_lin(F.silu(down_p * _inv_hc)))
                        mixed_p = (w_mix.unflatten(-1, (_hc_c, _H)) * normed_p.unflatten(-1, (_hc_c, _H))).mean(dim=-2)
                        return mixed_p, hyper_input, 2.0 * torch.sigmoid(inj_raw * _inv_hc)
                    w_mix = torch.sigmoid(hc_mod._hip_up_lin(F.silu(di_p * _inv_hc)))
                    return (w_mix.unflatten(-1, (_hc_c, _H)) * normed_p.unflatten(-1, (_hc_c, _H))).mean(dim=-2)

                return hip_hc_forward

            mod.forward = _make_hip_hc_fwd(mod, hc_c, H, eps, inv_hc, d_out, has_inj)
            stats["hc_hip"] += 1

        # 2. Shared Expert (Qwen4MoeTextMLP with _fast_gu_w)
        elif cls == "Qwen4MoeTextMLP" and hasattr(mod, "_fast_gu_w") and mod._fast_gu_w is not None:
            mod._hip_gu_lin = _make_hip_linear_from_weight(mod._fast_gu_w, device=gpu_device, use_dense_q4=use_dense_q4)
            mod._fast_gu_w = None
            if "_fast_gu_w" in mod._buffers:
                del mod._buffers["_fast_gu_w"]
            if isinstance(mod.down_proj, nn.Linear):
                mod.down_proj = _make_hip_linear_from_module(mod.down_proj, device=gpu_device, use_dense_q4=use_dense_q4)
            inter_dim = mod._hip_gu_lin.out_features // 2

            def _make_hip_se_fwd(se_mod: nn.Module, _I: int):
                def hip_se_forward(x: torch.Tensor) -> torch.Tensor:
                    orig_shape = x.shape[:-1]
                    x_2d = x.reshape(-1, x.shape[-1])
                    T = x_2d.shape[0]
                    if (
                        T <= 4
                        and x_2d.device.type == "cuda"
                        and x_2d.dtype == torch.bfloat16
                        and isinstance(se_mod.down_proj, (HipInt8Linear, HipQ4Linear))
                    ):
                        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                        gu = torch.empty((T, 2 * _I), dtype=torch.bfloat16, device=x_c.device)
                        _launch_gemv_any(se_mod._hip_gu_lin, x_c, gu)
                        act = torch.empty((T, _I), dtype=torch.bfloat16, device=x_c.device)
                        hip.launch_silu_mul(gu, act, T, _I)
                        out = torch.empty((T, se_mod.down_proj.out_features), dtype=torch.bfloat16, device=x_c.device)
                        _launch_gemv_any(se_mod.down_proj, act, out)
                        return out.reshape(*orig_shape, se_mod.down_proj.out_features)
                    gate, up = se_mod._hip_gu_lin(x).chunk(2, dim=-1)
                    return se_mod.down_proj(se_mod.act_fn(gate) * up)

                return hip_se_forward

            mod.forward = _make_hip_se_fwd(mod, inter_dim)
            stats["se_hip"] += 1

        # 3. Gated DeltaNet (Qwen4MoeTextGatedDeltaNet)
        elif cls == "Qwen4MoeTextGatedDeltaNet" and getattr(mod, "_fused_in_splits", None) is not None:
            if hasattr(mod, "_fused_in_weight") and mod._fused_in_weight is not None:
                mod._hip_in_lin = _make_hip_linear_from_weight(mod._fused_in_weight, device=gpu_device, use_dense_q4=use_dense_q4)
                mod._fused_in_weight = None
                if "_fused_in_weight" in mod._buffers:
                    del mod._buffers["_fused_in_weight"]
            if isinstance(mod.out_proj, nn.Linear):
                mod.out_proj = _make_hip_linear_from_module(mod.out_proj, device=gpu_device, use_dense_q4=use_dense_q4)

            # Prepare strict-dtype contiguous parameter buffers for HIP kernel
            mod.register_buffer("_hip_conv_w", mod._fast_conv_w.to(device=gpu_device, dtype=torch.bfloat16).contiguous(), persistent=False)
            mod._hip_conv_b = (
                mod._fast_conv_b.to(device=gpu_device, dtype=torch.bfloat16).contiguous()
                if mod._fast_conv_b is not None
                else None
            )
            mod.register_buffer("_hip_A_log", mod.A_log.detach().to(device=gpu_device, dtype=torch.float32).contiguous(), persistent=False)
            mod.register_buffer("_hip_dt_bias", mod.dt_bias.detach().to(device=gpu_device, dtype=torch.bfloat16).contiguous(), persistent=False)
            mod.register_buffer("_hip_norm_w", mod.norm.weight.detach().to(device=gpu_device, dtype=torch.bfloat16).contiguous(), persistent=False)
            norm_eps = float(getattr(mod.norm, "variance_epsilon", getattr(mod.norm, "eps", 1e-6)))
            use_sigmoid_gate = (getattr(mod.norm, "activation", "sigmoid") == "sigmoid")
            apply_silu = (mod.activation == "silu")
            splits = tuple(mod._fused_in_splits)
            k_heads = int(mod.key_dim // mod.head_k_dim)
            v_heads = int(mod.value_dim // mod.head_v_dim)
            k_dim = int(mod.head_k_dim)
            v_dim = int(mod.head_v_dim)
            k_sz = int(mod._fast_conv_k)

            # Keep prefill reference forward (already patched with fast_gdn_forward)
            # Note: since we replaced _fused_in_weight with _hip_in_lin, wrap prefill carefully!
            def _make_hip_gdn_fwd(gdn_mod: nn.Module):
                from transformers.models.qwen4_moe.modeling_qwen4_moe import causal_conv1d_forward, torch_chunk_gated_delta_rule

                def hip_gdn_forward(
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
                    conv_state = (
                        cache.get_conv_state(gdn_mod.layer_idx, state_idx=0)
                        if cache is not None
                        else None
                    )

                    # Fast HIP fused path for decode (T=1) & speculative verify (1 <= T <= 4)!
                    if (
                        batch_size == 1
                        and 1 <= seq_len <= 4
                        and recurrent_state is not None
                        and conv_state is not None
                        and hidden_states.device.type == "cuda"
                        and hidden_states.dtype == torch.bfloat16
                        and isinstance(gdn_mod.out_proj, (HipInt8Linear, HipQ4Linear))
                    ):
                        x_c = hidden_states.reshape(seq_len, -1)
                        if not x_c.is_contiguous():
                            x_c = x_c.contiguous()
                        in_all = torch.empty((seq_len, gdn_mod._hip_in_lin.out_features), dtype=torch.bfloat16, device=x_c.device)
                        _launch_gemv_any(gdn_mod._hip_in_lin, x_c, in_all)
                        qkv_raw, z_out, b_raw, a_raw = in_all.split(splits, dim=-1)

                        # 1. Conv1d + SiLU
                        is_rec = cache.is_recording_past(gdn_mod.layer_idx)
                        if seq_len == 1 and not is_rec and conv_state.is_contiguous() and conv_state.dtype == torch.bfloat16:
                            cache.increase_count(gdn_mod.layer_idx, 0)
                            qkv_c = qkv_raw.contiguous()
                            qkv_conv = torch.empty_like(qkv_c)
                            hip.launch_gdn_conv1d_t1(
                                conv_state, qkv_c.unsqueeze(0), gdn_mod._hip_conv_w, gdn_mod._hip_conv_b, qkv_conv.unsqueeze(0), apply_silu
                            )
                        else:
                            mixed_qkv = qkv_raw.unsqueeze(0).transpose(1, 2)
                            hist = cache.update_conv_state(mixed_qkv, gdn_mod.layer_idx, state_idx=0, conv_kernel_size=k_sz)
                            if hist.shape[-1] < seq_len + k_sz - 1:
                                hist = F.pad(hist, (seq_len + k_sz - 1 - hist.shape[-1], 0))
                            win = hist[:, :, -(seq_len + k_sz - 1):].unfold(-1, k_sz, 1)
                            out_c = (win.float() * gdn_mod._fast_conv_w.float()[None, :, None, :]).sum(dim=-1)
                            if gdn_mod._fast_conv_b is not None:
                                out_c = out_c + gdn_mod._fast_conv_b.float().view(1, -1, 1)
                            if apply_silu:
                                out_c = F.silu(out_c)
                            qkv_conv = out_c.to(torch.bfloat16).transpose(1, 2).reshape(seq_len, -1).contiguous()

                        # 2. Fused Recurrence + L2Norm + GatedRMSNorm (1 single HIP kernel!)
                        num_inter = min(cache.get_recurrent_states_to_keep(gdn_mod.layer_idx), seq_len)
                        if recurrent_state.dtype != torch.float32 or not recurrent_state.is_contiguous():
                            st_f32 = recurrent_state.to(torch.float32).contiguous()
                        else:
                            # If recording intermediates for speculative rollback, work on a clone so cache stays clean before update
                            st_f32 = recurrent_state.clone() if num_inter > 0 else recurrent_state

                        inter_buf = (
                            torch.empty((seq_len, v_heads, k_dim, v_dim), dtype=torch.float32, device=x_c.device)
                            if num_inter > 0
                            else None
                        )
                        core_out = torch.empty((seq_len, v_heads * v_dim), dtype=torch.bfloat16, device=x_c.device)
                        z_c = z_out if z_out.is_contiguous() else z_out.contiguous()
                        b_c = b_raw if b_raw.is_contiguous() else b_raw.contiguous()
                        a_c = a_raw if a_raw.is_contiguous() else a_raw.contiguous()

                        hip.launch_gdn_recurrence_gated_norm(
                            qkv_conv, z_c, b_c, a_c,
                            gdn_mod._hip_A_log, gdn_mod._hip_dt_bias, gdn_mod._hip_norm_w,
                            st_f32, inter_buf, core_out,
                            seq_len, k_heads, v_heads, k_dim, v_dim, norm_eps,
                            use_sigmoid_gate=use_sigmoid_gate,
                        )

                        if num_inter > 0:
                            assert inter_buf is not None
                            cache.update_recurrent_state(
                                [inter_buf[ti : ti + 1] for ti in range(seq_len)], gdn_mod.layer_idx
                            )
                        elif st_f32.data_ptr() != recurrent_state.data_ptr():
                            cache.update_recurrent_state(st_f32, gdn_mod.layer_idx)

                        # 3. Output projection (INT8/Q4 sudot4)
                        final_out = torch.empty((seq_len, gdn_mod.out_proj.out_features), dtype=torch.bfloat16, device=x_c.device)
                        _launch_gemv_any(gdn_mod.out_proj, core_out, final_out)
                        return final_out.unsqueeze(0)

                    # Prefill path (seq_len > 4 or initial state None)
                    qkv_out, z_out, b, a = gdn_mod._hip_in_lin(hidden_states).split(splits, dim=-1)
                    mixed_qkv = qkv_out.transpose(1, 2)
                    z = z_out.reshape(batch_size, seq_len, -1, v_dim)
                    mixed_qkv = causal_conv1d_forward(
                        gdn_mod.conv1d, mixed_qkv, cache, gdn_mod.layer_idx, activation=gdn_mod.activation, **kwargs
                    )
                    mixed_qkv = mixed_qkv.transpose(1, 2)
                    query, key, value = torch.split(mixed_qkv, [gdn_mod.key_dim, gdn_mod.key_dim, gdn_mod.value_dim], dim=-1)
                    query = query.reshape(batch_size, seq_len, -1, k_dim)
                    key = key.reshape(batch_size, seq_len, -1, k_dim)
                    value = value.reshape(batch_size, seq_len, -1, v_dim)
                    beta = b.sigmoid()
                    g = -gdn_mod.A_log.float().exp() * F.softplus(a.float() + gdn_mod.dt_bias)
                    c_out, c_state = torch_chunk_gated_delta_rule(
                        query, key, value, g=g, beta=beta,
                        initial_state=recurrent_state,
                        output_final_state=(cache is not None),
                        use_qk_l2norm_in_kernel=True,
                        cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
                        **kwargs,
                    )
                    if cache is not None:
                        cache.update_recurrent_state(c_state, gdn_mod.layer_idx)
                    c_out = gdn_mod.norm(c_out.reshape(-1, v_dim), z.reshape(-1, v_dim)).reshape(batch_size, seq_len, -1)
                    return gdn_mod.out_proj(c_out)

                return hip_gdn_forward

            mod.forward = _make_hip_gdn_fwd(mod)
            stats["gdn_hip"] += 1

        # 4. Qwen4MoeTextDecoderLayer: fuse 2x residual inject (hyper_input + (h.unsqueeze(-2)*inj.unsqueeze(-1)).flatten(-2))
        elif cls == "Qwen4MoeTextDecoderLayer" and hasattr(mod, "attn_hyper_connection") and hasattr(mod, "mlp_hyper_connection"):
            hc_c = int(mod.attn_hyper_connection.hc_count)
            H = int(mod.attn_hyper_connection.hidden_size)
            is_lin = (getattr(mod, "layer_type", "") == "linear_attention")

            def _make_hip_layer_fwd(lay: nn.Module, _hc_c: int, _H: int, _is_lin: bool):
                def hip_layer_forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
                    attention_mask: Optional[torch.Tensor] = None,
                    conv_mask: Optional[torch.Tensor] = None,
                    cache=None,
                    past_key_values=None,
                    ple_input_ids: Optional[torch.LongTensor] = None,
                    **kwargs,
                ) -> torch.Tensor:
                    if cache is None and past_key_values is not None:
                        cache = past_key_values
                    if lay.ple is not None:
                        hidden_states = hidden_states + lay.ple(
                            hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
                        )

                    T = int(hidden_states.numel() // (_hc_c * _H))
                    use_hip_inj = (T <= 4 and hidden_states.device.type == "cuda" and hidden_states.dtype == torch.bfloat16)

                    h_in, hyper_input, inj_w = lay.attn_hyper_connection(hidden_states)
                    if _is_lin:
                        h_blk = lay.linear_attn(h_in, cache=cache, attention_mask=conv_mask, **kwargs)
                    else:
                        h_blk, _ = lay.self_attn(
                            h_in, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs
                        )

                    if use_hip_inj:
                        h_mid = torch.empty_like(hyper_input)
                        hip.launch_hc_residual_inject(
                            hyper_input.contiguous(), h_blk.contiguous(), inj_w.contiguous(), h_mid, T, _hc_c, _H
                        )
                    else:
                        h_mid = hyper_input + (h_blk.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

                    h_in2, hyper_input2, inj_w2 = lay.mlp_hyper_connection(h_mid)
                    h_mlp = lay.mlp(h_in2)

                    if use_hip_inj:
                        h_out = torch.empty_like(hyper_input2)
                        hip.launch_hc_residual_inject(
                            hyper_input2.contiguous(), h_mlp.contiguous(), inj_w2.contiguous(), h_out, T, _hc_c, _H
                        )
                        return h_out
                    return hyper_input2 + (h_mlp.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

                return hip_layer_forward

            mod.forward = _make_hip_layer_fwd(mod, hc_c, H, is_lin)
            stats["layer_inject_hip"] += 1

    return stats


@torch.no_grad()
def enable_hip_turbo_optimizations(
    model: nn.Module,
    gpu_device: torch.device,
    mtp_head: Optional[nn.Module] = None,
    offload_dir: Optional[str] = None,
    quantize_lm_head: bool = True,
    use_dense_q4: bool = False,
) -> Dict[str, Any]:
    """
    Qwen4-35B-A3B に対して AMD ROCm カスタム HIPRTC カーネル群と HipInt8Linear/HipQ4Linear (RDNA3 sudot4) を一括適用する。
    (先に GDN/HC/SE の標準パッチを当てた後に呼び出すこと)
    """
    cache_dir = os.path.join(offload_dir, "hip_cache") if offload_dir else None
    hip = HipRuntime.get(cache_dir=cache_dir)
    if not hip.available:
        return {"hip_turbo_enabled": False, "reason": hip._init_error}

    t0 = time.perf_counter()
    lm = getattr(getattr(model, "model", None), "language_model", None) or getattr(model, "model", None) or model
    s_main = _fuse_and_quantize_qwen4_modules_hip(lm, gpu_device=gpu_device, hip=hip, use_dense_q4=use_dense_q4)
    s_lin = quantize_language_linears_hip_int8(
        model, gpu_device=gpu_device, quantize_lm_head=quantize_lm_head, quantize_router=False, use_dense_q4=use_dense_q4
    )

    # Also patch MTP head (1 layer + fc_embedding + fc_hidden + hyper_connection_mixer)
    s_mtp: Dict[str, Any] = {}
    if mtp_head is not None:
        s_mtp = _fuse_and_quantize_qwen4_modules_hip(mtp_head, gpu_device=gpu_device, hip=hip, use_dense_q4=use_dense_q4)
        s_mtp_lin = quantize_language_linears_hip_int8(
            mtp_head, gpu_device=gpu_device, quantize_lm_head=False, quantize_router=False, use_dense_q4=use_dense_q4
        )
        s_mtp.update(s_mtp_lin)

    torch.cuda.empty_cache()
    return {
        "hip_turbo_enabled": True,
        "arch": hip.arch,
        "dense_q4": use_dense_q4,
        "setup_sec": round(time.perf_counter() - t0, 2),
        **s_main,
        **s_lin,
        "mtp": s_mtp,
    }


@torch.no_grad()
def pack_q3_g128_interleaved(w_3d: torch.Tensor, clip: float = 0.85) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    3D 重み `(E, out_f, in_f)` (in_f % 128 == 0) を RDNA3 `sudot4` ゼロループ展開用
    インターリーブ非対称 3-bit (`group_size=128`, 3.25 bpw) へパックする。
      - qw: `(E, out_f, ng, 12)` uint32 (48 bytes / 128 vals)
      - sm: `(E, out_f, ng, 2)`  float16 [scale, min] (4 bytes / 128 vals)
    """
    E, out_f, in_f = w_3d.shape
    ng = in_f // 128
    wg = w_3d.float().view(E, out_f, ng, 128)
    mean = wg.mean(dim=-1, keepdim=True)
    wmin = mean + (wg.amin(dim=-1, keepdim=True) - mean) * clip
    wmax = mean + (wg.amax(dim=-1, keepdim=True) - mean) * clip
    sc = ((wmax - wmin) / 7.0).clamp_min(1e-8)
    q = torch.round((wg - wmin) / sc).clamp_(0, 7).to(torch.int32)
    q84 = q.view(E, out_f, ng, 4, 8, 4)
    lo = q84 & 3
    hi = (q84 >> 2) & 1
    dev = w_3d.device
    bsh = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int32)
    ksh2 = torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int32).view(4, 1)
    ksh1 = torch.arange(8, device=dev, dtype=torch.int32).view(8, 1)
    w0 = (lo[..., :4, :] << (ksh2 + bsh)).sum(dim=(-2, -1))
    w1 = (lo[..., 4:, :] << (ksh2 + bsh)).sum(dim=(-2, -1))
    w2 = (hi << (ksh1 + bsh)).sum(dim=(-2, -1))
    qw = torch.stack([w0, w1, w2], dim=-1).reshape(E, out_f, ng, 12).to(torch.uint32).contiguous()
    sm = torch.cat([sc, wmin], dim=-1).to(torch.float16).contiguous()
    return qw, sm


class HipQ3MoE(nn.Module):
    _PREFILL_WS: Dict[Tuple[int, int, int], Tuple[torch.Tensor, ...]] = {}
    """
    全 256 エキスパート完全常駐 (VRAM または hipHostRegister Zero-Copy Host RAM) 専用の
    RDNA3 `sudot4` Q3_G128_ASYM MoE 層 (3.25 bpw = 1層 312 MiB / 40層 12.19 GiB)。
      - CPU 同期 (.tolist()) 完全ゼロ!
      - キャッシュミス 0.00% / SSD I/O 0 バイト!
      - 40層合計計算時間: 8.7 ms (T=1) / 15.2 ms (T=2)
    """

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        gpu_device: torch.device,
        raw_blob: torch.Tensor,
        base_dev_ptr: int,
        is_zero_copy: bool,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gpu_device = gpu_device
        self.is_zero_copy = is_zero_copy
        self._hip = HipRuntime.get()

        # Keep storage alive (GPU tensor if VRAM, registered CPU tensor if Zero-Copy)
        if is_zero_copy:
            self._zc_blob: Optional[torch.Tensor] = raw_blob
            self._vram_blob: Optional[torch.Tensor] = None
        else:
            self._zc_blob = None
            self._vram_blob = raw_blob

        ng_h = hidden_dim // 128
        ng_i = intermediate_dim // 128
        gu_qw_e = (2 * intermediate_dim) * ng_h * 12 * 4
        gu_sm_e = (2 * intermediate_dim) * ng_h * 2 * 2
        dn_qw_e = hidden_dim * ng_i * 12 * 4
        dn_sm_e = hidden_dim * ng_i * 2 * 2

        off_gu_qw = 0
        off_gu_sm = off_gu_qw + num_experts * gu_qw_e
        off_dn_qw = off_gu_sm + num_experts * gu_sm_e
        off_dn_sm = off_dn_qw + num_experts * dn_qw_e

        self.register_buffer(
            "_gu_qw_ptrs",
            torch.tensor([base_dev_ptr + off_gu_qw + i * gu_qw_e for i in range(num_experts)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )
        self.register_buffer(
            "_gu_sm_ptrs",
            torch.tensor([base_dev_ptr + off_gu_sm + i * gu_sm_e for i in range(num_experts)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )
        self.register_buffer(
            "_dn_qw_ptrs",
            torch.tensor([base_dev_ptr + off_dn_qw + i * dn_qw_e for i in range(num_experts)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )
        self.register_buffer(
            "_dn_sm_ptrs",
            torch.tensor([base_dev_ptr + off_dn_sm + i * dn_sm_e for i in range(num_experts)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )
        self._act_buf: Optional[torch.Tensor] = None

    @staticmethod
    def expected_blob_bytes(num_experts: int, hidden_dim: int, intermediate_dim: int) -> int:
        ng_h = hidden_dim // 128
        ng_i = intermediate_dim // 128
        per_e = (2 * intermediate_dim) * ng_h * 52 + hidden_dim * ng_i * 52
        return int(num_experts * per_e)

    def _apply(self, fn, recurse=True):
        # Never move Zero-Copy host blob onto GPU via .to()
        return self

    def close_zero_copy(self) -> None:
        if self._zc_blob is not None:
            if self._hip is not None and self._hip.available:
                self._hip.unregister_zero_copy(self._zc_blob)
            self._zc_blob = None

    def __del__(self) -> None:
        try:
            self.close_zero_copy()
        except Exception:
            pass

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T = hidden_states.shape[0]
        top_k = top_k_index.shape[1]
        x_bf = hidden_states if (hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()) else hidden_states.to(torch.bfloat16).contiguous()
        if T <= 4:
            out = torch.empty((T, self.hidden_dim), dtype=torch.bfloat16, device=x_bf.device)
            C = T * top_k
            if self._act_buf is None or self._act_buf.shape[0] < C or self._act_buf.device != x_bf.device:
                self._act_buf = torch.empty((max(32, C), self.intermediate_dim), dtype=torch.float32, device=x_bf.device)
            slot_i32 = top_k_index.reshape(-1).to(torch.int32).contiguous()
            w_f32 = top_k_weights.reshape(-1).float().contiguous()
            self._hip.launch_moe_q3(
                self._gu_qw_ptrs, self._gu_sm_ptrs, self._dn_qw_ptrs, self._dn_sm_ptrs,
                slot_i32, w_f32, x_bf, self._act_buf[:C], out,
                T, top_k, self.hidden_dim, self.intermediate_dim,
            )
            return out if hidden_states.dtype == torch.bfloat16 else out.to(hidden_states.dtype)

        # Prefill (T >= 8): Token-Grouped Q3 sudot4 カーネルで重み読み込み最大 8x 削減 (ゼロ同期)
        if T >= 8 and (self.hidden_dim & 127) == 0 and (self.intermediate_dim & 127) == 0:
            C = T * top_k
            m_tile = 8
            max_tiles = min(C, self.num_experts + (C // m_tile) + 1)
            dev_idx = x_bf.device.index if x_bf.device.index is not None else 0
            ws_key = (dev_idx, self.hidden_dim, self.intermediate_dim)
            ws = HipQ3MoE._PREFILL_WS.get(ws_key)
            if ws is None or ws[0].shape[0] < max_tiles or ws[4].shape[0] < C:
                alloc_tiles = max(max_tiles, 1024)
                alloc_c = max(C, 2048)
                ws = (
                    torch.empty((alloc_tiles,), dtype=torch.int32, device=x_bf.device),
                    torch.empty((alloc_tiles,), dtype=torch.int32, device=x_bf.device),
                    torch.empty((alloc_tiles * m_tile,), dtype=torch.int32, device=x_bf.device),
                    torch.empty((1,), dtype=torch.int32, device=x_bf.device),
                    torch.empty((alloc_c, self.intermediate_dim), dtype=torch.float32, device=x_bf.device),
                    torch.empty((alloc_c, self.hidden_dim), dtype=torch.float32, device=x_bf.device),
                )
                HipQ3MoE._PREFILL_WS[ws_key] = ws
            tile_slot, tile_m, tile_cids, n_tiles, act_buf, pair_out = ws
            sorted_eids, sorted_ord = torch.sort(top_k_index.reshape(-1))
            sorted_eids_i32 = sorted_eids.to(torch.int32).contiguous()
            sorted_cids_i32 = sorted_ord.to(torch.int32).contiguous()
            w_f32 = top_k_weights.reshape(-1).float().contiguous()
            self._hip.launch_moe_q3_prefill_grouped(
                self._gu_qw_ptrs, self._gu_sm_ptrs, self._dn_qw_ptrs, self._dn_sm_ptrs,
                sorted_eids_i32, sorted_cids_i32,
                tile_slot, tile_m, tile_cids, n_tiles,
                w_f32, x_bf, act_buf[:C], pair_out[:C],
                T, top_k, self.hidden_dim, self.intermediate_dim, max_tiles, m_tile=m_tile,
            )
            out = pair_out[:C].view(T, top_k, self.hidden_dim).sum(dim=1)
            return out.to(hidden_states.dtype) if hidden_states.dtype != torch.float32 else out

        # Prefill fallback (4 < T < 8 等): 4トークンずつ Q3 sudot4 カーネルで実行
        out = torch.empty((T, self.hidden_dim), dtype=torch.bfloat16, device=x_bf.device)
        C_max = 4 * top_k
        if self._act_buf is None or self._act_buf.shape[0] < C_max or self._act_buf.device != x_bf.device:
            self._act_buf = torch.empty((max(32, C_max), self.intermediate_dim), dtype=torch.float32, device=x_bf.device)
        for s0 in range(0, T, 4):
            s1 = min(s0 + 4, T)
            ct = s1 - s0
            slot_i32 = top_k_index[s0:s1].reshape(-1).to(torch.int32).contiguous()
            w_f32 = top_k_weights[s0:s1].reshape(-1).float().contiguous()
            self._hip.launch_moe_q3(
                self._gu_qw_ptrs, self._gu_sm_ptrs, self._dn_qw_ptrs, self._dn_sm_ptrs,
                slot_i32, w_f32, x_bf[s0:s1].contiguous(), self._act_buf[: ct * top_k], out[s0:s1],
                ct, top_k, self.hidden_dim, self.intermediate_dim,
            )
        return out if hidden_states.dtype == torch.bfloat16 else out.to(hidden_states.dtype)


class HipQ3StrataMoE(nn.Module):
    """
    WDDM 上限を超える残り数層 (例: 8〜10層) 専用の CPU-RAM 全常駐 + GPU スラブ LRU 版 Q3_G128_ASYM MoE。
      - 全 256 エキスパート (312 MiB/層) を通常 CPU RAM に丸ごと常駐 -> SSD I/O 永久 0 バイト!
      - GPU VRAM スラブ (`cap=48〜64` スロット, ~60〜78 MiB/層) でヒット率 85〜95%
      - ミス時も CPU RAM -> GPU へ 23 GB/s で直接転送 (~0.05 ms / expert)
      - 計算は HipQ3MoE と同一の RDNA3 sudot4 Q3 カーネル (0.217 ms/層)
    """

    _SHARED_STAGE_CPU: Optional[torch.Tensor] = None

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        gpu_device: torch.device,
        raw_cpu_bytes: torch.Tensor,
        gpu_cache_experts: int = 48,
        gpu_slab_view: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gpu_device = gpu_device
        self._hip = HipRuntime.get()
        cap = int(gpu_slab_view.shape[0]) if gpu_slab_view is not None else max(32, min(int(gpu_cache_experts), num_experts))
        self._cap = cap
        self._lru: OrderedDict[int, int] = OrderedDict()
        self._next_slot: int = 0
        self.strata_hits: int = 0
        self.strata_misses: int = 0

        ng_h = hidden_dim // 128
        ng_i = intermediate_dim // 128
        gu_qw_e = (2 * intermediate_dim) * ng_h * 12 * 4
        gu_sm_e = (2 * intermediate_dim) * ng_h * 2 * 2
        dn_qw_e = hidden_dim * ng_i * 12 * 4
        dn_sm_e = hidden_dim * ng_i * 2 * 2

        o0 = 0
        o1 = o0 + num_experts * gu_qw_e
        o2 = o1 + num_experts * gu_sm_e
        o3 = o2 + num_experts * dn_qw_e
        o4 = o3 + num_experts * dn_sm_e

        # Pre-repack CPU experts into single contiguous per-expert row (num_experts, per_e_bytes) for 1-shot copy!
        per_e_bytes = gu_qw_e + gu_sm_e + dn_qw_e + dn_sm_e
        self._per_e_bytes = per_e_bytes
        self._off_gu_sm = gu_qw_e
        self._off_dn_qw = gu_qw_e + gu_sm_e
        self._off_dn_sm = gu_qw_e + gu_sm_e + dn_qw_e
        self._cpu_unified = torch.cat(
            [
                raw_cpu_bytes[o0:o1].view(num_experts, gu_qw_e),
                raw_cpu_bytes[o1:o2].view(num_experts, gu_sm_e),
                raw_cpu_bytes[o2:o3].view(num_experts, dn_qw_e),
                raw_cpu_bytes[o3:o4].view(num_experts, dn_sm_e),
            ],
            dim=1,
        ).contiguous()

        self._slot_cpu = torch.empty((32,), dtype=torch.int32, pin_memory=True)
        self._slot_gpu = torch.empty((32,), dtype=torch.int32, device=gpu_device)
        self._act_buf: Optional[torch.Tensor] = None
        # Class-shared pinned staging buffer (only 20 MiB total across all strata layers!)
        if HipQ3StrataMoE._SHARED_STAGE_CPU is None or HipQ3StrataMoE._SHARED_STAGE_CPU.shape[1] != per_e_bytes:
            HipQ3StrataMoE._SHARED_STAGE_CPU = torch.empty((16, per_e_bytes), dtype=torch.uint8, pin_memory=True)
        self._stage_cpu = HipQ3StrataMoE._SHARED_STAGE_CPU

        # Single unified GPU slab (use shared contiguous pool slice when provided!)
        self._gpu_slab = gpu_slab_view if gpu_slab_view is not None else torch.empty((cap, per_e_bytes), dtype=torch.uint8, device=gpu_device)
        base_g = self._gpu_slab.data_ptr()
        self.register_buffer(
            "_gu_qw_ptrs",
            torch.tensor([base_g + i * per_e_bytes for i in range(cap)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )
        self.register_buffer(
            "_gu_sm_ptrs",
            torch.tensor([base_g + i * per_e_bytes + self._off_gu_sm for i in range(cap)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )
        self.register_buffer(
            "_dn_qw_ptrs",
            torch.tensor([base_g + i * per_e_bytes + self._off_dn_qw for i in range(cap)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )
        self.register_buffer(
            "_dn_sm_ptrs",
            torch.tensor([base_g + i * per_e_bytes + self._off_dn_sm for i in range(cap)], dtype=torch.int64, device=gpu_device),
            persistent=False,
        )

    def _apply(self, fn, recurse=True):
        return self

    def reset_strata_stats(self) -> None:
        self.strata_hits = 0
        self.strata_misses = 0

    def strata_cache_mib(self) -> float:
        return self._gpu_slab.numel() / (1024.0 ** 2)

    @torch.no_grad()
    def _fetch_slots_i32(self, e_list: List[int]) -> torch.Tensor:
        lru = self._lru
        miss_eids: List[int] = []
        seen: set[int] = set()
        for eid in e_list:
            if eid in lru:
                lru.move_to_end(eid)
                self.strata_hits += 1
            else:
                self.strata_misses += 1
                if eid not in seen:
                    seen.add(eid)
                    miss_eids.append(eid)

        if miss_eids:
            miss_slots: List[int] = []
            for eid in miss_eids:
                if self._next_slot < self._cap:
                    slot = self._next_slot
                    self._next_slot += 1
                else:
                    _, slot = lru.popitem(last=False)
                lru[eid] = slot
                miss_slots.append(slot)

            nm = len(miss_eids)
            if nm <= self._stage_cpu.shape[0]:
                for j, eid in enumerate(miss_eids):
                    self._stage_cpu[j].copy_(self._cpu_unified[eid])
                s_gpu = torch.tensor(miss_slots, dtype=torch.long, device=self.gpu_device)
                self._gpu_slab.index_copy_(0, s_gpu, self._stage_cpu[:nm].to(self.gpu_device, non_blocking=True))
            else:
                e_cpu = torch.tensor(miss_eids, dtype=torch.long)
                s_gpu = torch.tensor(miss_slots, dtype=torch.long, device=self.gpu_device)
                self._gpu_slab.index_copy_(0, s_gpu, self._cpu_unified.index_select(0, e_cpu).to(self.gpu_device, non_blocking=True))

        n = len(e_list)
        if n <= self._slot_cpu.shape[0]:
            for idx_s, eid in enumerate(e_list):
                self._slot_cpu[idx_s] = lru[eid]
            out_s = self._slot_gpu[:n]
            out_s.copy_(self._slot_cpu[:n], non_blocking=True)
            return out_s
        return torch.tensor([lru[eid] for eid in e_list], dtype=torch.int32, device=self.gpu_device)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T = hidden_states.shape[0]
        top_k = top_k_index.shape[1]
        x_bf = hidden_states if (hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()) else hidden_states.to(torch.bfloat16).contiguous()
        out = torch.empty((T, self.hidden_dim), dtype=torch.bfloat16, device=x_bf.device)

        C_max = min(4, T) * top_k
        if self._act_buf is None or self._act_buf.shape[0] < C_max or self._act_buf.device != x_bf.device:
            self._act_buf = torch.empty((max(32, C_max), self.intermediate_dim), dtype=torch.float32, device=x_bf.device)

        if T <= 4:
            e_list = top_k_index.reshape(-1).detach().cpu().tolist()
            slot_i32 = self._fetch_slots_i32(e_list)
            w_f32 = top_k_weights.reshape(-1).float().contiguous()
            self._hip.launch_moe_q3(
                self._gu_qw_ptrs, self._gu_sm_ptrs, self._dn_qw_ptrs, self._dn_sm_ptrs,
                slot_i32, w_f32, x_bf, self._act_buf[: T * top_k], out,
                T, top_k, self.hidden_dim, self.intermediate_dim,
            )
            return out if hidden_states.dtype == torch.bfloat16 else out.to(hidden_states.dtype)

        for s0 in range(0, T, 4):
            s1 = min(s0 + 4, T)
            ct = s1 - s0
            e_list = top_k_index[s0:s1].reshape(-1).detach().cpu().tolist()
            slot_i32 = self._fetch_slots_i32(e_list)
            w_f32 = top_k_weights[s0:s1].reshape(-1).float().contiguous()
            self._hip.launch_moe_q3(
                self._gu_qw_ptrs, self._gu_sm_ptrs, self._dn_qw_ptrs, self._dn_sm_ptrs,
                slot_i32, w_f32, x_bf[s0:s1].contiguous(), self._act_buf[: ct * top_k], out[s0:s1],
                ct, top_k, self.hidden_dim, self.intermediate_dim,
            )
        return out if hidden_states.dtype == torch.bfloat16 else out.to(hidden_states.dtype)


@torch.no_grad()
def convert_or_load_moe_q3_resident(
    model: nn.Module,
    gpu_device: torch.device,
    offload_dir: str,
    max_vram_layers: int = 21,
    max_zc_layers: int = 19,
    clip: float = 0.85,
    safe_vram_target_mib: float = 7820.0,
) -> Dict[str, Any]:
    """
    全 40 層の MoE エキスパートを Q3_G128_ASYM (3.25 bpw, 1層 312 MiB / 40層 12.19 GiB) へ変換・キャッシュし、
    VRAM (`max_vram_layers` 層) + hipHostRegister Zero-Copy Host RAM (`max_zc_layers` 層) へ
    全 256 エキスパート完全常駐 (キャッシュミス 0% / CPU 同期 0 回) させる。
    WDDM 上限に達して余った層があれば、その層だけ従来の Strata VRAM キャッシュに安全フォールバックする。
    """
    hip = HipRuntime.get(cache_dir=os.path.join(offload_dir, "hip_cache"))
    if not hip.available:
        return {"q3_enabled": False, "reason": hip._init_error}

    q3_dir = os.path.join(offload_dir, "moe_q3_cache")
    os.makedirs(q3_dir, exist_ok=True)
    manifest_path = os.path.join(q3_dir, "q3_manifest.json")

    lm = getattr(getattr(model, "model", None), "language_model", None) or getattr(model, "model", None) or model
    moe_entries: List[Tuple[int, nn.Module, Any]] = []
    for li, layer in enumerate(lm.layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
            exp = layer.mlp.experts
            if hasattr(exp, "num_experts") and hasattr(exp, "hidden_dim") and hasattr(exp, "intermediate_dim"):
                moe_entries.append((li, layer.mlp, exp))

    if not moe_entries:
        return {"q3_enabled": False, "reason": "no moe layers found"}

    num_layers = len(moe_entries)
    E = moe_entries[0][2].num_experts
    H = moe_entries[0][2].hidden_dim
    I = moe_entries[0][2].intermediate_dim
    exp_bytes = HipQ3MoE.expected_blob_bytes(E, H, I)

    # 1. Check / Build persistent Q3 disk cache from existing UniversalInt4MoE (takes ~12s once!)
    reused = False
    if os.path.exists(manifest_path):
        try:
            mf = json.load(open(manifest_path, "r", encoding="utf-8"))
            if (
                mf.get("num_layers") == num_layers
                and mf.get("blob_bytes") == exp_bytes
                and abs(float(mf.get("clip", 0.0)) - clip) < 1e-4
                and all(os.path.exists(os.path.join(q3_dir, f"layer_{li:02d}.bin")) and os.path.getsize(os.path.join(q3_dir, f"layer_{li:02d}.bin")) == exp_bytes for li, _, _ in moe_entries)
            ):
                reused = True
        except Exception:
            reused = False

    t0 = time.perf_counter()
    if not reused:
        print(f"[Q3 MoE Cache] Converting {num_layers} layers x {E} experts from INT4 -> Q3_G128_ASYM ({num_layers*exp_bytes/1024**3:.2f} GiB)...", flush=True)
        chunk_e = 64
        ng_h_4 = H // 64
        ng_i_4 = I // 64
        for li, _, exp in moe_entries:
            out_p = os.path.join(q3_dir, f"layer_{li:02d}.bin")
            gu_qw_list, gu_sm_list, dn_qw_list, dn_sm_list = [], [], [], []
            for e0 in range(0, E, chunk_e):
                e1 = min(e0 + chunk_e, E)
                if getattr(exp, "_mmap_gu_qw", None) is not None:
                    gq = torch.from_numpy(np.array(exp._mmap_gu_qw[e0:e1], copy=True)).to(gpu_device)
                    gs = torch.from_numpy(np.array(exp._mmap_gu_sc[e0:e1], copy=True)).to(gpu_device)
                    dq = torch.from_numpy(np.array(exp._mmap_dn_qw[e0:e1], copy=True)).to(gpu_device)
                    ds = torch.from_numpy(np.array(exp._mmap_dn_sc[e0:e1], copy=True)).to(gpu_device)
                else:
                    gq = exp.gate_up_qweight[e0:e1].to(gpu_device)
                    gs = exp.gate_up_scales[e0:e1].to(gpu_device)
                    dq = exp.down_qweight[e0:e1].to(gpu_device)
                    ds = exp.down_scales[e0:e1].to(gpu_device)

                # Reconstruct FP32 on GPU & pack Q3_G128_ASYM interleaved
                w_gu = (torch.cat([(gq & 0xF).float() - 8.0, (gq >> 4).float() - 8.0], dim=-1) * gs.float()).permute(0, 2, 1, 3).reshape(e1 - e0, 2 * I, H)
                q3_gq, q3_gs = pack_q3_g128_interleaved(w_gu, clip=clip)
                gu_qw_list.append(q3_gq.cpu())
                gu_sm_list.append(q3_gs.cpu())
                del gq, gs, w_gu, q3_gq, q3_gs

                w_dn = (torch.cat([(dq & 0xF).float() - 8.0, (dq >> 4).float() - 8.0], dim=-1) * ds.float()).permute(0, 2, 1, 3).reshape(e1 - e0, H, I)
                q3_dq, q3_ds = pack_q3_g128_interleaved(w_dn, clip=clip)
                dn_qw_list.append(q3_dq.cpu())
                dn_sm_list.append(q3_ds.cpu())
                del dq, ds, w_dn, q3_dq, q3_ds

            with open(out_p, "wb") as f:
                f.write(torch.cat(gu_qw_list, dim=0).numpy().tobytes())
                f.write(torch.cat(gu_sm_list, dim=0).numpy().tobytes())
                f.write(torch.cat(dn_qw_list, dim=0).numpy().tobytes())
                f.write(torch.cat(dn_sm_list, dim=0).numpy().tobytes())
            del gu_qw_list, gu_sm_list, dn_qw_list, dn_sm_list
            if (li + 1) % 10 == 0 or li + 1 == num_layers:
                print(f"  [Q3 MoE Cache] Converted {li+1}/{num_layers} layers ({time.perf_counter()-t0:.1f}s)", flush=True)
        with open(manifest_path, "w", encoding="utf-8") as mf_f:
            json.dump({"num_layers": num_layers, "E": E, "H": H, "I": I, "blob_bytes": exp_bytes, "clip": clip}, mf_f, indent=2)
        torch.cuda.empty_cache()

    # 2. Load Q3 layers into contiguous VRAM pool (first max_vram_layers) then Zero-Copy Host RAM (up to max_zc_layers)!
    t_ld = time.perf_counter()
    vram_loaded = 0
    zc_loaded = 0
    fallback_layers: List[Tuple[int, Any, Any]] = []

    vram_pool: Optional[torch.Tensor] = None
    target_vram_layers = min(int(max_vram_layers), num_layers)
    while target_vram_layers > 0:
        try:
            vram_pool = torch.empty((target_vram_layers, exp_bytes), dtype=torch.uint8, device=gpu_device)
            break
        except torch.OutOfMemoryError:
            vram_pool = None
            torch.cuda.empty_cache()
            target_vram_layers -= 1

    for idx_l, (li, mlp_parent, old_exp) in enumerate(moe_entries):
        bin_p = os.path.join(q3_dir, f"layer_{li:02d}.bin")
        placed = False

        # Try VRAM contiguous pool first (zero PyTorch allocator fragmentation!)
        if vram_pool is not None and vram_loaded < target_vram_layers:
            raw_np = np.fromfile(bin_p, dtype=np.uint8)
            raw_gpu = vram_pool[vram_loaded]
            raw_gpu.copy_(torch.from_numpy(raw_np))
            del raw_np
            q3_mod = HipQ3MoE(E, H, I, gpu_device, raw_gpu, raw_gpu.data_ptr(), is_zero_copy=False)
            if hasattr(old_exp, "close_zero_copy"):
                old_exp.close_zero_copy()
            if hasattr(old_exp, "close_mmap"):
                old_exp.close_mmap()
            mlp_parent.experts = q3_mod
            vram_loaded += 1
            placed = True

        # Next try Zero-Copy Host RAM (80.7 GB/s!)
        if not placed and zc_loaded < max_zc_layers:
            try:
                raw_np = np.fromfile(bin_p, dtype=np.uint8)
                raw_cpu = torch.from_numpy(raw_np)
                dptr = hip.register_zero_copy(raw_cpu)
                q3_mod = HipQ3MoE(E, H, I, gpu_device, raw_cpu, dptr, is_zero_copy=True)
                if hasattr(old_exp, "close_zero_copy"):
                    old_exp.close_zero_copy()
                if hasattr(old_exp, "close_mmap"):
                    old_exp.close_mmap()
                mlp_parent.experts = q3_mod
                zc_loaded += 1
                placed = True
            except Exception:
                pass

        if not placed:
            fallback_layers.append((li, mlp_parent, old_exp))

    # Remaining layers (e.g., 6-10 layers): load FULL 256E Q3 into regular CPU RAM + single contiguous GPU slab pool (ZERO SSD I/O & ZERO fragmentation!)
    q3_strata_loaded = 0
    per_fb = 0
    if fallback_layers:
        gc.collect()
        torch.cuda.empty_cache()
        cur_res_mib = max(torch.cuda.memory_allocated(gpu_device), torch.cuda.memory_reserved(gpu_device)) / (1024.0 ** 2)
        avail_slab_mib = min(384.0, max(96.0, float(safe_vram_target_mib) - cur_res_mib))
        per_e_bytes = max(1, exp_bytes // E)
        per_fb = min(64, max(32, int((avail_slab_mib * 1024.0 * 1024.0) // (len(fallback_layers) * per_e_bytes))))
        strata_pool: Optional[torch.Tensor] = None
        while per_fb >= 32:
            try:
                strata_pool = torch.empty((len(fallback_layers), per_fb, per_e_bytes), dtype=torch.uint8, device=gpu_device)
                break
            except torch.OutOfMemoryError:
                strata_pool = None
                torch.cuda.empty_cache()
                if per_fb == 32:
                    break
                per_fb = max(32, per_fb - 16)

        for si, (li, mlp_parent, old_exp) in enumerate(fallback_layers):
            bin_p = os.path.join(q3_dir, f"layer_{li:02d}.bin")
            raw_cpu = torch.from_numpy(np.fromfile(bin_p, dtype=np.uint8))
            slab_v = strata_pool[si] if strata_pool is not None else None
            q3s_mod = HipQ3StrataMoE(E, H, I, gpu_device, raw_cpu, gpu_cache_experts=per_fb, gpu_slab_view=slab_v)
            if hasattr(old_exp, "close_zero_copy"):
                old_exp.close_zero_copy()
            if hasattr(old_exp, "close_mmap"):
                old_exp.close_mmap()
            mlp_parent.experts = q3s_mod
            q3_strata_loaded += 1

    gc.collect()
    torch.cuda.empty_cache()
    vram_mib = torch.cuda.memory_allocated(gpu_device) / (1024.0 ** 2)
    vram_res_mib = torch.cuda.memory_reserved(gpu_device) / (1024.0 ** 2)
    try:
        hip_free_mib = torch.cuda.mem_get_info(gpu_device)[0] / (1024.0 ** 2)
    except Exception:
        hip_free_mib = -1.0
    rep = {
        "q3_enabled": True,
        "reused_from_disk": reused,
        "load_sec": round(time.perf_counter() - t_ld, 2),
        "vram_full_resident_layers": vram_loaded,
        "zero_copy_full_resident_layers": zc_loaded,
        "total_full_resident_layers": vram_loaded + zc_loaded,
        "cpu_ram_q3_strata_layers": q3_strata_loaded,
        "strata_experts_per_layer": per_fb,
        "q3_resident_gib": round((vram_loaded + zc_loaded) * exp_bytes / (1024.0 ** 3), 2),
        "gpu_vram_allocated_mib": round(vram_mib, 2),
        "gpu_vram_reserved_mib": round(vram_res_mib, 2),
        "hip_free_mib": round(hip_free_mib, 1),
    }
    print(f"[Q3 MoE Resident] {json.dumps(rep, ensure_ascii=False)}", flush=True)
    return rep


@torch.no_grad()
def convert_or_load_mtp_q3_resident(
    mtp_head: nn.Module,
    gpu_device: torch.device,
    offload_dir: str,
    clip: float = 0.85,
    use_zero_copy: bool = True,
    strata_experts: int = 0,
) -> Dict[str, Any]:
    """
    MTP 1層の 256E MoE (`mtp_head.layer.mlp.experts`) を Q3_G128_ASYM (312 MiB) へ変換・キャッシュし、
    CPU RAM 全常駐 + GPU スラブ (`strata_experts` 枠) または Zero-Copy Host RAM へ常駐させる。
    """
    hip = HipRuntime.get(cache_dir=os.path.join(offload_dir, "hip_cache"))
    if not hip.available:
        return {"mtp_q3_enabled": False, "reason": hip._init_error}

    layer = getattr(mtp_head, "layer", None)
    if layer is None or not hasattr(layer, "mlp") or not hasattr(layer.mlp, "experts"):
        return {"mtp_q3_enabled": False, "reason": "no mtp experts found"}

    exp = layer.mlp.experts
    if isinstance(exp, (HipQ3MoE, HipQ3StrataMoE)):
        return {
            "mtp_q3_enabled": True,
            "already_q3": True,
            "is_zero_copy": getattr(exp, "is_zero_copy", False),
            "is_strata": isinstance(exp, HipQ3StrataMoE),
        }

    E = int(exp.num_experts)
    H = int(exp.hidden_dim)
    I = int(exp.intermediate_dim)
    exp_bytes = HipQ3MoE.expected_blob_bytes(E, H, I)

    cache_dir = os.path.join(offload_dir, "mtp_cache")
    os.makedirs(cache_dir, exist_ok=True)
    bin_p = os.path.join(cache_dir, "mtp_moe_q3.bin")
    mf_p = os.path.join(cache_dir, "mtp_moe_q3_manifest.json")

    t0 = time.perf_counter()
    reused = False
    if os.path.exists(bin_p) and os.path.exists(mf_p):
        try:
            mf = json.load(open(mf_p, "r", encoding="utf-8"))
            if (
                mf.get("blob_bytes") == exp_bytes
                and abs(float(mf.get("clip", 0.0)) - clip) < 1e-4
                and os.path.getsize(bin_p) == exp_bytes
            ):
                reused = True
        except Exception:
            reused = False

    if not reused:
        gu_qw_list, gu_sm_list, dn_qw_list, dn_sm_list = [], [], [], []
        chunk_e = 64
        for e0 in range(0, E, chunk_e):
            e1 = min(e0 + chunk_e, E)
            gq = exp.gate_up_qweight[e0:e1].to(gpu_device)
            gs = exp.gate_up_scales[e0:e1].to(gpu_device)
            dq = exp.down_qweight[e0:e1].to(gpu_device)
            ds = exp.down_scales[e0:e1].to(gpu_device)

            w_gu = (
                torch.cat([(gq & 0xF).float() - 8.0, (gq >> 4).float() - 8.0], dim=-1) * gs.float()
            ).permute(0, 2, 1, 3).reshape(e1 - e0, 2 * I, H)
            q3_gq, q3_gs = pack_q3_g128_interleaved(w_gu, clip=clip)
            gu_qw_list.append(q3_gq.cpu())
            gu_sm_list.append(q3_gs.cpu())
            del gq, gs, w_gu, q3_gq, q3_gs

            w_dn = (
                torch.cat([(dq & 0xF).float() - 8.0, (dq >> 4).float() - 8.0], dim=-1) * ds.float()
            ).permute(0, 2, 1, 3).reshape(e1 - e0, H, I)
            q3_dq, q3_ds = pack_q3_g128_interleaved(w_dn, clip=clip)
            dn_qw_list.append(q3_dq.cpu())
            dn_sm_list.append(q3_ds.cpu())
            del dq, ds, w_dn, q3_dq, q3_ds

        with open(bin_p, "wb") as f:
            f.write(torch.cat(gu_qw_list, dim=0).numpy().tobytes())
            f.write(torch.cat(gu_sm_list, dim=0).numpy().tobytes())
            f.write(torch.cat(dn_qw_list, dim=0).numpy().tobytes())
            f.write(torch.cat(dn_sm_list, dim=0).numpy().tobytes())
        del gu_qw_list, gu_sm_list, dn_qw_list, dn_sm_list
        with open(mf_p, "w", encoding="utf-8") as mf_f:
            json.dump({"E": E, "H": H, "I": I, "blob_bytes": exp_bytes, "clip": clip}, mf_f, indent=2)
        torch.cuda.empty_cache()

    raw_np = np.fromfile(bin_p, dtype=np.uint8)
    raw_cpu = torch.from_numpy(raw_np)
    placed_zc = False
    placed_strata = False
    if use_zero_copy:
        try:
            dptr = hip.register_zero_copy(raw_cpu)
            q3_mod = HipQ3MoE(E, H, I, gpu_device, raw_cpu, dptr, is_zero_copy=True)
            placed_zc = True
        except Exception:
            placed_zc = False

    if not placed_zc:
        if strata_experts > 0:
            q3_mod = HipQ3StrataMoE(E, H, I, gpu_device, raw_cpu, gpu_cache_experts=int(strata_experts))
            placed_strata = True
        else:
            raw_gpu = raw_cpu.to(gpu_device)
            del raw_cpu
            q3_mod = HipQ3MoE(E, H, I, gpu_device, raw_gpu, raw_gpu.data_ptr(), is_zero_copy=False)

    layer.mlp.experts = q3_mod
    del exp
    gc.collect()
    torch.cuda.empty_cache()
    rep = {
        "mtp_q3_enabled": True,
        "reused_from_disk": reused,
        "load_sec": round(time.perf_counter() - t0, 2),
        "is_zero_copy": placed_zc,
        "is_strata": placed_strata,
        "strata_experts": int(strata_experts) if placed_strata else 0,
        "blob_mib": round(exp_bytes / (1024.0 ** 2), 2),
    }
    print(f"[MTP Q3 Resident] {json.dumps(rep, ensure_ascii=False)}", flush=True)
    return rep


def _hip_photon_can_use(pc: Any, hd: int) -> bool:
    """HIP / C99 PHOTON アテンションディスパッチ可否判定（通常圧縮・Leaf展開両対応）。"""
    if (
        not pc.initialized
        or pc.buf_dtype != torch.bfloat16
        or not bool(getattr(pc.cfg, "use_nope_routing", True))
        or pc.num_l2 > 256
        or hd > 256
    ):
        return False
    if pc.cfg.open_to_leaf and pc.num_l1 > 0:
        if pc._leaf_kv is None or pc.num_l1 > 1024:
            return False
        n_l2 = pc.num_l2
        k_op = max(1, min(n_l2, int(math.ceil(n_l2 * pc.cfg.router_open_l2_ratio)))) if n_l2 > 0 else 0
        tail = max(0, pc.num_l1 - pc._l2_built_up_to) if pc.num_l1 > 0 else 0
        n_cand = k_op * pc.cfg.l2_group_blocks + tail
        if n_cand > 512:
            return False
    return True


def _hip_photon_update_stats(pc: Any, k_open: int, tail_l1_start: int) -> None:
    """HIP / C99 PHOTON 実行時の `last_read_entries` を更新する。"""
    num_l1 = pc.num_l1
    num_l2 = pc.num_l2
    exact_entries = pc.sink_len + pc.recent_len
    if num_l1 == 0:
        pc.last_read_entries = exact_entries
        return
    closed_l2_entries = (num_l2 - k_open) * pc.cfg.l2_atoms if num_l2 > 0 else 0
    open_l1_blocks = (k_open * pc.cfg.l2_group_blocks if num_l2 > 0 else 0) + (num_l1 - tail_l1_start)
    if pc.cfg.open_to_leaf and pc.cfg.router_open_leaf_blocks > 0:
        k_leaf_eff = min(open_l1_blocks, pc.cfg.router_open_leaf_blocks)
        pc.last_read_entries = (
            exact_entries
            + closed_l2_entries
            + (open_l1_blocks - k_leaf_eff) * pc.cfg.l1_atoms
            + k_leaf_eff * pc.cfg.leaf_block_size
        )
    else:
        pc.last_read_entries = exact_entries + closed_l2_entries + open_l1_blocks * pc.cfg.l1_atoms


class C_Q4FuncTable(ctypes.Structure):
    _fields_ = [
        ("hc_group_rmsnorm", ctypes.c_uint64),
        ("quantize_pq", ctypes.c_uint64),
        ("hc_down_t1", ctypes.c_uint64),
        ("hc_down_t2", ctypes.c_uint64),
        ("hc_up_t1", ctypes.c_uint64),
        ("hc_up_t2", ctypes.c_uint64),
        ("q4_gemv_t1_v1", ctypes.c_uint64),
        ("q4_gemv_t1_v2", ctypes.c_uint64),
        ("q4_gemv_t2_v1", ctypes.c_uint64),
        ("q4_gemv_t2_v2", ctypes.c_uint64),
        ("q4_gemv_t1_v1_pq", ctypes.c_uint64),
        ("q4_gemv_t1_v2_pq", ctypes.c_uint64),
        ("q4_gemv_t2_v1_pq", ctypes.c_uint64),
        ("q4_gemv_t2_v2_pq", ctypes.c_uint64),
        ("gdn_t1", ctypes.c_uint64),
        ("gdn_multiT", ctypes.c_uint64),
        ("attn_rope_t1", ctypes.c_uint64),
        ("attn_rope_multiT", ctypes.c_uint64),
        ("attn_l2_route_t1", ctypes.c_uint64),
        ("attn_photon_gqa_t1", ctypes.c_uint64),
        ("hc_res_inj_norm_t1", ctypes.c_uint64),
        ("hc_res_inj_norm_multiT", ctypes.c_uint64),
        ("int8_gemv_t1_sm", ctypes.c_uint64),
        ("int8_gemv_multiT_sm", ctypes.c_uint64),
        ("router_t1", ctypes.c_uint64),
        ("router_multiT", ctypes.c_uint64),
        ("se_gu_silu_t1", ctypes.c_uint64),
        ("se_gu_silu_t2", ctypes.c_uint64),
        ("moe_dedup_t2", ctypes.c_uint64),
        ("moe_gu_t1", ctypes.c_uint64),
        ("moe_gu_t2_dedup", ctypes.c_uint64),
        ("moe_dn", ctypes.c_uint64),
        ("res_moe_norm_t1", ctypes.c_uint64),
        ("res_moe_norm_multiT", ctypes.c_uint64),
        ("res_moe_t1", ctypes.c_uint64),
        ("res_moe_multiT", ctypes.c_uint64),
        ("attn_l1_leaf_route_t1", ctypes.c_uint64),
        ("attn_photon_gqa_leaf_t1", ctypes.c_uint64),
        ("router_t2_dedup", ctypes.c_uint64),
        ("moe_dn_t2_dedup", ctypes.c_uint64),
        ("hc_down_t1_pq", ctypes.c_uint64),
        ("hc_down_t2_pq", ctypes.c_uint64),
        ("gdn_qk_multiT", ctypes.c_uint64),
        ("gdn_reg32_t1", ctypes.c_uint64),
        ("gdn_reg32_t2", ctypes.c_uint64),
        ("q4_gemv_multiT", ctypes.c_uint64),
        ("add_broadcast_bf16", ctypes.c_uint64),
        ("attn_exact_gqa_gate_t1", ctypes.c_uint64),
        ("lm_indexed_argmax_t1", ctypes.c_uint64),
        ("argmax_reduce_blocks", ctypes.c_uint64),
    ]


class C_Q4WorkspaceDesc(ctypes.Structure):
    _fields_ = [
        ("h0", ctypes.c_uint64),
        ("h1", ctypes.c_uint64),
        ("hc_norm", ctypes.c_uint64),
        ("hc_da", ctypes.c_uint64),
        ("hc_inj", ctypes.c_uint64),
        ("hc_mix", ctypes.c_uint64),
        ("gdn_in", ctypes.c_uint64),
        ("gdn_core", ctypes.c_uint64),
        ("blk_out", ctypes.c_uint64),
        ("attn_qkv", ctypes.c_uint64),
        ("q_rot", ctypes.c_uint64),
        ("k_rot", ctypes.c_uint64),
        ("attn_gated", ctypes.c_uint64),
        ("open_g_mask", ctypes.c_uint64),
        ("open_leaf_mask", ctypes.c_uint64),
        ("router", ctypes.c_uint64),
        ("topk_i", ctypes.c_uint64),
        ("topk_w", ctypes.c_uint64),
        ("se_gate", ctypes.c_uint64),
        ("se_act", ctypes.c_uint64),
        ("se_out", ctypes.c_uint64),
        ("moe_act", ctypes.c_uint64),
        ("moe_out", ctypes.c_uint64),
        ("pq_qx", ctypes.c_uint64),
        ("pq_csc", ctypes.c_uint64),
        ("pq_csum", ctypes.c_uint64),
        ("dedup_slots", ctypes.c_uint64),
        ("dedup_c0", ctypes.c_uint64),
        ("dedup_c1", ctypes.c_uint64),
        ("dedup_nu", ctypes.c_uint64),
        ("logits", ctypes.c_uint64),
        ("fhc_nw", ctypes.c_uint64),
        ("fhc_di_qw", ctypes.c_uint64),
        ("fhc_di_sm", ctypes.c_uint64),
        ("fhc_up_qw", ctypes.c_uint64),
        ("fhc_up_sm", ctypes.c_uint64),
        ("lm_qw", ctypes.c_uint64),
        ("lm_sm", ctypes.c_uint64),
        ("gdn_qk", ctypes.c_uint64),
        ("H", ctypes.c_int32),
        ("hc_c", ctypes.c_int32),
        ("f_d_out", ctypes.c_int32),
        ("lm_vocab", ctypes.c_int32),
        ("rotary_dim", ctypes.c_int32),
        ("open_g_mask_stride", ctypes.c_int32),
        ("gdn_in_stride", ctypes.c_int32),
        ("attn_qkv_stride", ctypes.c_int32),
        ("attn_nqh_hd", ctypes.c_int32),
        ("attn_k_rot_stride_elems", ctypes.c_int32),
        ("n_layers", ctypes.c_int32),
        ("open_leaf_mask_stride", ctypes.c_int32),
        ("f_eps", ctypes.c_float),
        ("f_inv_hc", ctypes.c_float),
    ]


class C_Q4LayerDesc(ctypes.Structure):
    _fields_ = [
        ("ahc_nw", ctypes.c_uint64),
        ("ahc_di_qw", ctypes.c_uint64),
        ("ahc_di_sm", ctypes.c_uint64),
        ("ahc_up_qw", ctypes.c_uint64),
        ("ahc_up_sm", ctypes.c_uint64),
        ("mhc_nw", ctypes.c_uint64),
        ("mhc_di_qw", ctypes.c_uint64),
        ("mhc_di_sm", ctypes.c_uint64),
        ("mhc_up_qw", ctypes.c_uint64),
        ("mhc_up_sm", ctypes.c_uint64),
        ("blk_a_qw", ctypes.c_uint64),
        ("blk_a_sm", ctypes.c_uint64),
        ("blk_b_qw", ctypes.c_uint64),
        ("blk_b_sm", ctypes.c_uint64),
        ("gdn_conv_w", ctypes.c_uint64),
        ("gdn_conv_b", ctypes.c_uint64),
        ("gdn_A_log", ctypes.c_uint64),
        ("gdn_dt_bias", ctypes.c_uint64),
        ("gdn_norm_w", ctypes.c_uint64),
        ("attn_q_nw", ctypes.c_uint64),
        ("attn_k_nw", ctypes.c_uint64),
        ("router_w8", ctypes.c_uint64),
        ("router_sc", ctypes.c_uint64),
        ("se_gu_qw", ctypes.c_uint64),
        ("se_gu_sm", ctypes.c_uint64),
        ("se_dn_qw", ctypes.c_uint64),
        ("se_dn_sm", ctypes.c_uint64),
        ("moe_gu_qw_ptrs", ctypes.c_uint64),
        ("moe_gu_sm_ptrs", ctypes.c_uint64),
        ("moe_dn_qw_ptrs", ctypes.c_uint64),
        ("moe_dn_sm_ptrs", ctypes.c_uint64),
        ("next_nw", ctypes.c_uint64),
        ("is_lin", ctypes.c_int32),
        ("ahc_d_out", ctypes.c_int32),
        ("ahc_di_out_f", ctypes.c_int32),
        ("mhc_d_out", ctypes.c_int32),
        ("mhc_di_out_f", ctypes.c_int32),
        ("blk_a_out_f", ctypes.c_int32),
        ("blk_b_in_f", ctypes.c_int32),
        ("gdn_kh", ctypes.c_int32),
        ("gdn_vh", ctypes.c_int32),
        ("gdn_kd", ctypes.c_int32),
        ("gdn_vd", ctypes.c_int32),
        ("gdn_state_len", ctypes.c_int32),
        ("gdn_ksz", ctypes.c_int32),
        ("gdn_apply_silu", ctypes.c_int32),
        ("gdn_z_off", ctypes.c_int32),
        ("gdn_b_off", ctypes.c_int32),
        ("gdn_a_off", ctypes.c_int32),
        ("gdn_use_sig", ctypes.c_int32),
        ("attn_q_out", ctypes.c_int32),
        ("attn_k_out", ctypes.c_int32),
        ("attn_hd", ctypes.c_int32),
        ("attn_nqh", ctypes.c_int32),
        ("attn_nkvh", ctypes.c_int32),
        ("n_exp", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("norm_topk", ctypes.c_int32),
        ("se_i", ctypes.c_int32),
        ("moe_i", ctypes.c_int32),
        ("gdn_idx", ctypes.c_int32),
        ("attn_idx", ctypes.c_int32),
        ("ahc_eps", ctypes.c_float),
        ("ahc_inv_hc", ctypes.c_float),
        ("mhc_eps", ctypes.c_float),
        ("mhc_inv_hc", ctypes.c_float),
        ("gdn_norm_eps", ctypes.c_float),
        ("attn_scaling", ctypes.c_float),
        ("attn_qk_eps", ctypes.c_float),
        ("next_eps", ctypes.c_float),
    ]


class C_Q4AttnDynDesc(ctypes.Structure):
    _fields_ = [
        ("exact_k", ctypes.c_uint64),
        ("exact_v", ctypes.c_uint64),
        ("exact_lw", ctypes.c_uint64),
        ("l1_kv", ctypes.c_uint64),
        ("l1_meta", ctypes.c_uint64),
        ("l2_k", ctypes.c_uint64),
        ("l2_v", ctypes.c_uint64),
        ("l2_lw", ctypes.c_uint64),
        ("l2_r", ctypes.c_uint64),
        ("leaf_kv", ctypes.c_uint64),
        ("wpos0", ctypes.c_int32),
        ("wpos1", ctypes.c_int32),
        ("exact_cap", ctypes.c_int32),
        ("num_l1", ctypes.c_int32),
        ("cap_l1", ctypes.c_int32),
        ("a1", ctypes.c_int32),
        ("num_l2", ctypes.c_int32),
        ("cap_l2", ctypes.c_int32),
        ("a2", ctypes.c_int32),
        ("l2_group_blocks", ctypes.c_int32),
        ("tail_l1_start", ctypes.c_int32),
        ("k_open", ctypes.c_int32),
        ("open_to_leaf", ctypes.c_int32),
        ("k_leaf", ctypes.c_int32),
        ("leaf_block_size", ctypes.c_int32),
        ("pad1", ctypes.c_int32),
        ("radius_gamma", ctypes.c_float),
        ("pad0", ctypes.c_float),
    ]


class C_Q4MtpDesc(ctypes.Structure):
    _fields_ = [
        ("norm_emb_p1", ctypes.c_uint64),
        ("norm_hid_p1", ctypes.c_uint64),
        ("fc_emb_qw", ctypes.c_uint64),
        ("fc_emb_sm", ctypes.c_uint64),
        ("fc_hid_qw", ctypes.c_uint64),
        ("fc_hid_sm", ctypes.c_uint64),
        ("ahc_nw", ctypes.c_uint64),
        ("ahc_di_qw", ctypes.c_uint64),
        ("ahc_di_sm", ctypes.c_uint64),
        ("ahc_up_qw", ctypes.c_uint64),
        ("ahc_up_sm", ctypes.c_uint64),
        ("mhc_nw", ctypes.c_uint64),
        ("mhc_di_qw", ctypes.c_uint64),
        ("mhc_di_sm", ctypes.c_uint64),
        ("mhc_up_qw", ctypes.c_uint64),
        ("mhc_up_sm", ctypes.c_uint64),
        ("fhc_nw", ctypes.c_uint64),
        ("fhc_di_qw", ctypes.c_uint64),
        ("fhc_di_sm", ctypes.c_uint64),
        ("fhc_up_qw", ctypes.c_uint64),
        ("fhc_up_sm", ctypes.c_uint64),
        ("qkv_qw", ctypes.c_uint64),
        ("qkv_sm", ctypes.c_uint64),
        ("q_nw", ctypes.c_uint64),
        ("k_nw", ctypes.c_uint64),
        ("ao_qw", ctypes.c_uint64),
        ("ao_sm", ctypes.c_uint64),
        ("router_w8", ctypes.c_uint64),
        ("router_sc", ctypes.c_uint64),
        ("se_gu_qw", ctypes.c_uint64),
        ("se_gu_sm", ctypes.c_uint64),
        ("se_dn_qw", ctypes.c_uint64),
        ("se_dn_sm", ctypes.c_uint64),
        ("moe_gu_qw_ptrs", ctypes.c_uint64),
        ("moe_gu_sm_ptrs", ctypes.c_uint64),
        ("moe_dn_qw_ptrs", ctypes.c_uint64),
        ("moe_dn_sm_ptrs", ctypes.c_uint64),
        ("lm_qw", ctypes.c_uint64),
        ("lm_sm", ctypes.c_uint64),
        ("short_vocab_ids", ctypes.c_uint64),
        ("en", ctypes.c_uint64),
        ("ep", ctypes.c_uint64),
        ("hn", ctypes.c_uint64),
        ("h0", ctypes.c_uint64),
        ("h1", ctypes.c_uint64),
        ("hc_norm", ctypes.c_uint64),
        ("hc_da", ctypes.c_uint64),
        ("hc_inj", ctypes.c_uint64),
        ("hc_mix", ctypes.c_uint64),
        ("qkv", ctypes.c_uint64),
        ("q_rot", ctypes.c_uint64),
        ("k_rot", ctypes.c_uint64),
        ("attn_gated", ctypes.c_uint64),
        ("blk_out", ctypes.c_uint64),
        ("router", ctypes.c_uint64),
        ("topk_i", ctypes.c_uint64),
        ("topk_w", ctypes.c_uint64),
        ("se_gate", ctypes.c_uint64),
        ("se_act", ctypes.c_uint64),
        ("se_out", ctypes.c_uint64),
        ("moe_act", ctypes.c_uint64),
        ("moe_out", ctypes.c_uint64),
        ("fhc_norm", ctypes.c_uint64),
        ("fhc_da", ctypes.c_uint64),
        ("fhc_mix", ctypes.c_uint64),
        ("pq_qx", ctypes.c_uint64),
        ("pq_csc", ctypes.c_uint64),
        ("pq_csum", ctypes.c_uint64),
        ("dedup_slots", ctypes.c_uint64),
        ("dedup_c0", ctypes.c_uint64),
        ("dedup_c1", ctypes.c_uint64),
        ("dedup_nu", ctypes.c_uint64),
        ("lm_blk_val", ctypes.c_uint64),
        ("lm_blk_idx", ctypes.c_uint64),
        ("lm_out_tok", ctypes.c_uint64),
        ("H", ctypes.c_int32),
        ("hc_c", ctypes.c_int32),
        ("d_out", ctypes.c_int32),
        ("ahc_di_out_f", ctypes.c_int32),
        ("mhc_di_out_f", ctypes.c_int32),
        ("f_d_out", ctypes.c_int32),
        ("nqh", ctypes.c_int32),
        ("nkvh", ctypes.c_int32),
        ("hd", ctypes.c_int32),
        ("q_out", ctypes.c_int32),
        ("k_out", ctypes.c_int32),
        ("qkv_stride", ctypes.c_int32),
        ("rotary_dim", ctypes.c_int32),
        ("n_exp", ctypes.c_int32),
        ("k_eff", ctypes.c_int32),
        ("norm_topk", ctypes.c_int32),
        ("se_i", ctypes.c_int32),
        ("moe_i", ctypes.c_int32),
        ("pre_fc_eps", ctypes.c_float),
        ("ahc_eps", ctypes.c_float),
        ("ahc_inv_hc", ctypes.c_float),
        ("mhc_eps", ctypes.c_float),
        ("mhc_inv_hc", ctypes.c_float),
        ("f_eps", ctypes.c_float),
        ("f_inv_hc", ctypes.c_float),
        ("qk_eps", ctypes.c_float),
        ("scaling", ctypes.c_float),
        ("pad1", ctypes.c_float),
    ]


class HipNativeDispatcher:
    """
    C99 ネイティブ HIP カーネルディスパッチャ (`qwen4_hip_dispatch.c` -> MSVC DLL).
    Python/ctypes のループ・引数マーシャリング (~20ms/step) を 1〜2 回の C 呼び出し (<0.5ms) に圧縮する。
    """

    _dll_cache: Dict[str, Any] = {}

    @staticmethod
    def _find_vcvars64() -> Optional[str]:
        roots = [
            r"C:\Program Files\Microsoft Visual Studio\2022",
            r"C:\Program Files (x86)\Microsoft Visual Studio\2022",
            r"C:\Program Files\Microsoft Visual Studio\2019",
        ]
        editions = ("Community", "Professional", "Enterprise", "BuildTools")
        for r in roots:
            for ed in editions:
                p = os.path.join(r, ed, "VC", "Auxiliary", "Build", "vcvars64.bat")
                if os.path.exists(p):
                    return p
        return None

    @classmethod
    def _load_or_build_dll(cls, cache_dir: Optional[str] = None) -> Any:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        src_path = os.path.join(base_dir, "qwen4_hip_dispatch.c")
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"C dispatcher source missing: {src_path}")
        with open(src_path, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()[:16]
        out_dir = cache_dir or os.path.join(base_dir, "qwen4_offload", "hip_cache")
        os.makedirs(out_dir, exist_ok=True)
        dll_path = os.path.join(out_dir, f"qwen4_hip_dispatch_{h}.dll")
        if dll_path in cls._dll_cache:
            return cls._dll_cache[dll_path]

        if not os.path.exists(dll_path):
            vcvars = cls._find_vcvars64()
            if not vcvars:
                raise RuntimeError("Visual Studio vcvars64.bat not found for compiling qwen4_hip_dispatch.c")
            obj_path = os.path.join(out_dir, f"qwen4_hip_dispatch_{h}.obj")
            cmd = (
                f'call "{vcvars}" && '
                f'cl /nologo /O2 /GS- /LD /Fe:"{dll_path}" /Fo:"{obj_path}" "{src_path}" '
                f'/link /NOENTRY /NODEFAULTLIB'
            )
            res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            if res.returncode != 0 or not os.path.exists(dll_path):
                raise RuntimeError(
                    f"Failed to compile qwen4_hip_dispatch.c (rc={res.returncode}):\n"
                    f"{res.stdout}\n{res.stderr}"
                )

        dll = ctypes.CDLL(dll_path)
        dll.q4_dispatch_sizeof_check.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        dll.q4_dispatch_sizeof_check.restype = ctypes.c_int
        sizes = (ctypes.c_int32 * 5)()
        dll.q4_dispatch_sizeof_check(sizes)
        exp_sizes = [
            ctypes.sizeof(C_Q4FuncTable),
            ctypes.sizeof(C_Q4WorkspaceDesc),
            ctypes.sizeof(C_Q4LayerDesc),
            ctypes.sizeof(C_Q4AttnDynDesc),
            ctypes.sizeof(C_Q4MtpDesc),
        ]
        if list(sizes) != exp_sizes:
            raise RuntimeError(f"C struct sizeof mismatch: C={list(sizes)} vs Py={exp_sizes}")

        dll.q4_dispatch_layers.argtypes = [
            ctypes.c_uint64,                    # hip_launch_fn_ptr
            ctypes.c_uint64,                    # stream_ptr
            ctypes.POINTER(C_Q4FuncTable),      # fn
            ctypes.POINTER(C_Q4WorkspaceDesc),  # ws
            ctypes.POINTER(C_Q4LayerDesc),      # layers
            ctypes.POINTER(C_Q4AttnDynDesc),    # attn_dyn
            ctypes.POINTER(ctypes.c_uint64),    # gdn_rec_ptrs
            ctypes.POINTER(ctypes.c_uint64),    # gdn_conv_ptrs
            ctypes.POINTER(ctypes.c_uint64),    # gdn_sr0_ptrs
            ctypes.POINTER(ctypes.c_uint64),    # gdn_sc0_ptrs
            ctypes.c_uint64,                    # cos_ptr
            ctypes.c_uint64,                    # sin_ptr
            ctypes.c_int32,                     # start_li
            ctypes.c_int32,                     # end_li
            ctypes.c_int32,                     # T
            ctypes.c_int32,                     # normed_ready_in
            ctypes.c_int32,                     # run_final
        ]
        dll.q4_dispatch_layers.restype = ctypes.c_int
        dll.q4_dispatch_mtp_step.argtypes = [
            ctypes.c_uint64,                    # hip_launch_fn_ptr
            ctypes.c_uint64,                    # stream_ptr
            ctypes.POINTER(C_Q4FuncTable),      # fn
            ctypes.POINTER(C_Q4MtpDesc),        # mtp
            ctypes.c_uint64,                    # h4_in_ptr
            ctypes.c_uint64,                    # emb_ptr
            ctypes.c_uint64,                    # cos_ptr
            ctypes.c_uint64,                    # sin_ptr
            ctypes.c_uint64,                    # kv_k_ptr
            ctypes.c_uint64,                    # kv_v_ptr
            ctypes.c_int32,                     # kv_cap
            ctypes.c_int32,                     # kv_len_before
            ctypes.c_int32,                     # short_vocab_active_len
            ctypes.c_int32,                     # T
        ]
        dll.q4_dispatch_mtp_step.restype = ctypes.c_int
        cls._dll_cache[dll_path] = dll
        return dll

    @staticmethod
    def build_func_table(hip_rt: "HipRuntime") -> C_Q4FuncTable:
        def _f(name: str) -> int:
            val = hip_rt.funcs[name].value
            if not val:
                raise RuntimeError(f"Missing HIP function handle for {name}")
            return int(val)

        return C_Q4FuncTable(
            hc_group_rmsnorm=_f("hc_group_rmsnorm_bf16"),
            quantize_pq=_f("quantize_bf16_g32_global"),
            hc_down_t1=_f("hc_q4_down_silu_inj_t1"),
            hc_down_t2=_f("hc_q4_down_silu_inj_t2"),
            hc_up_t1=_f("hc_q4_up_sigmoid_mix_t1"),
            hc_up_t2=_f("hc_q4_up_sigmoid_mix_t2"),
            q4_gemv_t1_v1=_f("q4_g32_gemv_t1_v1"),
            q4_gemv_t1_v2=_f("q4_g32_gemv_t1_v2"),
            q4_gemv_t2_v1=_f("q4_g32_gemv_t2_v1"),
            q4_gemv_t2_v2=_f("q4_g32_gemv_t2_v2"),
            q4_gemv_t1_v1_pq=_f("q4_g32_gemv_t1_v1_pq"),
            q4_gemv_t1_v2_pq=_f("q4_g32_gemv_t1_v2_pq"),
            q4_gemv_t2_v1_pq=_f("q4_g32_gemv_t2_v1_pq"),
            q4_gemv_t2_v2_pq=_f("q4_g32_gemv_t2_v2_pq"),
            gdn_t1=_f("gdn_conv1d_recurrence_gated_norm_t1"),
            gdn_multiT=_f("gdn_conv1d_recurrence_gated_norm_multiT"),
            attn_rope_t1=_f("attn_qkv_rmsnorm_rope_t1"),
            attn_rope_multiT=_f("attn_qkv_rmsnorm_rope_multiT"),
            attn_l2_route_t1=_f("attn_photon_l2_route_t1"),
            attn_photon_gqa_t1=_f("attn_photon_gqa_gate_t1"),
            hc_res_inj_norm_t1=_f("hc_residual_inject_rmsnorm_t1"),
            hc_res_inj_norm_multiT=_f("hc_residual_inject_rmsnorm_multiT"),
            int8_gemv_t1_sm=_f("int8_gemv_t1_small_m"),
            int8_gemv_multiT_sm=_f("int8_gemv_small_m_multiT"),
            router_t1=_f("router_softmax_topk_se_gate"),
            router_multiT=_f("router_softmax_topk_se_gate_multiT"),
            se_gu_silu_t1=_f("q4_sdot4_gate_up_silu_t1"),
            se_gu_silu_t2=_f("q4_sdot4_gate_up_silu_t2"),
            moe_dedup_t2=_f("moe_dedup_t2"),
            moe_gu_t1=_f("moe_q3_sdot4_gate_up_silu"),
            moe_gu_t2_dedup=_f("moe_q3_sdot4_gate_up_silu_t2_dedup"),
            moe_dn=_f("moe_q3_sdot4_down_weighted_sum"),
            res_moe_norm_t1=_f("hc_residual_inject_moe_rmsnorm_t1"),
            res_moe_norm_multiT=_f("hc_residual_inject_moe_rmsnorm_multiT"),
            res_moe_t1=_f("hc_residual_inject_moe_bf16"),
            res_moe_multiT=_f("hc_residual_inject_moe_multiT"),
            attn_l1_leaf_route_t1=_f("attn_photon_l1_leaf_route_t1"),
            attn_photon_gqa_leaf_t1=_f("attn_photon_gqa_leaf_gate_t1"),
            router_t2_dedup=_f("router_softmax_topk_se_gate_t2_dedup"),
            moe_dn_t2_dedup=_f("moe_q3_sdot4_down_weighted_sum_t2_dedup"),
            hc_down_t1_pq=_f("hc_q4_down_silu_inj_t1_pq"),
            hc_down_t2_pq=_f("hc_q4_down_silu_inj_t2_pq"),
            gdn_qk_multiT=_f("gdn_conv1d_qk_l2norm_multiT"),
            gdn_reg32_t1=_f("gdn_recur_vconv_norm_reg32_t1"),
            gdn_reg32_t2=_f("gdn_recur_vconv_norm_reg32_t2"),
            q4_gemv_multiT=_f("q4_sdot4_gemv_multiT"),
            add_broadcast_bf16=_f("add_broadcast_bf16"),
            attn_exact_gqa_gate_t1=_f("attn_exact_gqa_gate_t1"),
            lm_indexed_argmax_t1=_f("q4_g32_gemv_indexed_argmax_t1"),
            argmax_reduce_blocks=_f("argmax_reduce_blocks"),
        )

    def __init__(self, runner: "HipFastT1Runner", cache_dir: Optional[str] = None) -> None:
        self.dll = self._load_or_build_dll(cache_dir=cache_dir)
        hip_rt = runner.hip
        launch_fn = hip_rt.hip.hipModuleLaunchKernel
        self.launch_fn_ptr = int(ctypes.cast(launch_fn, ctypes.c_void_p).value or 0)
        if not self.launch_fn_ptr:
            raise RuntimeError("Failed to resolve hipModuleLaunchKernel function pointer")

        self.fn_table = self.build_func_table(hip_rt)

        fn_w, _fdi_q4, fdi_a, fdi_b, f_d_out, _fup_q4, fup_a, fup_b, f_eps, f_inv = runner._final_hc
        first_attn = next((e["attn"] for e in runner._layers if not e["is_lin"]), None)
        if first_attn is not None:
            _a_hd, _a_nqh, _a_nkvh = first_attn[6], first_attn[7], first_attn[8]
        else:
            _a_hd, _a_nqh, _a_nkvh = 256, 16, 2
        self.ws_desc = C_Q4WorkspaceDesc(
            h0=runner._ws_h0_buf.data_ptr(),
            h1=runner._ws_h1_buf.data_ptr(),
            hc_norm=runner._ws_hc_norm_buf.data_ptr(),
            hc_da=runner._ws_hc_da_buf.data_ptr(),
            hc_inj=runner._ws_hc_inj_buf.data_ptr(),
            hc_mix=runner._ws_hc_mix_buf.data_ptr(),
            gdn_in=runner._ws_gdn_in_buf.data_ptr(),
            gdn_core=runner._ws_gdn_core_buf.data_ptr(),
            blk_out=runner._ws_blk_out_buf.data_ptr(),
            attn_qkv=runner._ws_attn_qkv_buf.data_ptr(),
            q_rot=runner.ws_q_rot_multi.data_ptr() if runner.ws_q_rot_multi is not None else 0,
            k_rot=runner.ws_k_rot_multi.data_ptr() if runner.ws_k_rot_multi is not None else 0,
            attn_gated=runner.ws_attn_gated_multi.data_ptr() if runner.ws_attn_gated_multi is not None else 0,
            open_g_mask=runner.ws_photon_open_g_mask.data_ptr() if runner.ws_photon_open_g_mask is not None else 0,
            open_leaf_mask=runner.ws_photon_open_leaf_mask.data_ptr() if runner.ws_photon_open_leaf_mask is not None else 0,
            router=runner._ws_router_buf.data_ptr(),
            topk_i=runner._ws_topk_i_buf.data_ptr(),
            topk_w=runner._ws_topk_w_buf.data_ptr(),
            se_gate=runner._ws_se_gate_buf.data_ptr(),
            se_act=runner._ws_se_act_buf.data_ptr(),
            se_out=runner._ws_se_out_buf.data_ptr(),
            moe_act=runner._ws_moe_act_buf.data_ptr(),
            moe_out=runner._ws_moe_out_buf.data_ptr(),
            pq_qx=runner._ws_pq_qx.data_ptr(),
            pq_csc=runner._ws_pq_csc.data_ptr(),
            pq_csum=runner._ws_pq_csum.data_ptr(),
            dedup_slots=runner._ws_dedup_slots.data_ptr(),
            dedup_c0=runner._ws_dedup_c0.data_ptr(),
            dedup_c1=runner._ws_dedup_c1.data_ptr(),
            dedup_nu=runner._ws_dedup_nu.data_ptr(),
            logits=runner._ws_logits_buf.data_ptr(),
            fhc_nw=fn_w.data_ptr(),
            fhc_di_qw=fdi_a.data_ptr(),
            fhc_di_sm=fdi_b.data_ptr(),
            fhc_up_qw=fup_a.data_ptr(),
            fhc_up_sm=fup_b.data_ptr(),
            lm_qw=runner.lm_head.qw.data_ptr(),
            lm_sm=runner.lm_head.sm.data_ptr(),
            gdn_qk=(runner._ws_gdn_qk.data_ptr() if runner._ws_gdn_qk is not None else 0),
            H=runner.H,
            hc_c=runner.hc_count,
            f_d_out=f_d_out,
            lm_vocab=runner.lm_head.out_features,
            rotary_dim=runner._rotary_dim,
            open_g_mask_stride=(int(runner.ws_photon_open_g_mask.stride(0)) if runner.ws_photon_open_g_mask is not None else 0),
            gdn_in_stride=int(runner._ws_gdn_in_buf.shape[-1]),
            attn_qkv_stride=int(runner._ws_attn_qkv_buf.shape[-1]),
            attn_nqh_hd=_a_nqh * _a_hd,
            attn_k_rot_stride_elems=_a_nkvh * _a_hd,
            n_layers=len(runner._layers),
            open_leaf_mask_stride=(int(runner.ws_photon_open_leaf_mask.stride(0)) if runner.ws_photon_open_leaf_mask is not None else 0),
            f_eps=float(f_eps),
            f_inv_hc=float(f_inv),
        )

        n_layers = len(runner._layers)
        self.layer_arr = (C_Q4LayerDesc * n_layers)()
        gdn_counter = 0
        attn_counter = 0
        self._gdn_layers: List[int] = []
        self._attn_caches: List[Any] = []
        for li, lay in enumerate(runner._layers):
            ahc = lay["ahc"]
            mhc = lay["mhc"]
            mlp = lay["mlp"]
            nxt_nw, nxt_eps = lay["next_norm"]
            ld = self.layer_arr[li]
            ld.ahc_nw = ahc[0].data_ptr()
            ld.ahc_di_qw = ahc[2].data_ptr()
            ld.ahc_di_sm = ahc[3].data_ptr()
            ld.ahc_up_qw = ahc[6].data_ptr()
            ld.ahc_up_sm = ahc[7].data_ptr()
            ld.ahc_d_out = ahc[4]
            ld.ahc_di_out_f = int(ahc[2].shape[0])
            ld.ahc_eps = float(ahc[8])
            ld.ahc_inv_hc = float(ahc[9])

            ld.mhc_nw = mhc[0].data_ptr()
            ld.mhc_di_qw = mhc[2].data_ptr()
            ld.mhc_di_sm = mhc[3].data_ptr()
            ld.mhc_up_qw = mhc[6].data_ptr()
            ld.mhc_up_sm = mhc[7].data_ptr()
            ld.mhc_d_out = mhc[4]
            ld.mhc_di_out_f = int(mhc[2].shape[0])
            ld.mhc_eps = float(mhc[8])
            ld.mhc_inv_hc = float(mhc[9])

            if lay["is_lin"]:
                gdn = lay["gdn"]
                ld.is_lin = 1
                ld.gdn_idx = gdn_counter
                ld.attn_idx = -1
                self._gdn_layers.append(gdn[0])
                gdn_counter += 1
                ld.blk_a_qw = gdn[2].data_ptr()
                ld.blk_a_sm = gdn[3].data_ptr()
                ld.blk_a_out_f = int(gdn[2].shape[0])
                ld.blk_b_qw = gdn[14].data_ptr()
                ld.blk_b_sm = gdn[15].data_ptr()
                ld.blk_b_in_f = int(gdn[14].shape[1]) * 32
                ld.gdn_conv_w = gdn[5].data_ptr()
                ld.gdn_conv_b = gdn[6].data_ptr() if gdn[6] is not None else 0
                ld.gdn_A_log = gdn[8].data_ptr()
                ld.gdn_dt_bias = gdn[9].data_ptr()
                ld.gdn_norm_w = gdn[10].data_ptr()
                ld.gdn_norm_eps = float(gdn[11])
                ld.gdn_use_sig = 1 if gdn[12] else 0
                ld.gdn_kh = gdn[16]
                ld.gdn_vh = gdn[17]
                ld.gdn_kd = gdn[18]
                ld.gdn_vd = gdn[19]
                ld.gdn_state_len = int(gdn[5].shape[1])  # conv_state.shape[2] == conv_w.shape[1] (checked at runtime too)
                ld.gdn_ksz = int(gdn[5].shape[1])
                ld.gdn_apply_silu = 1 if gdn[7] else 0
                ld.gdn_z_off = gdn[21]
                ld.gdn_b_off = gdn[22]
                ld.gdn_a_off = gdn[23]
            else:
                attn = lay["attn"]
                ld.is_lin = 0
                ld.gdn_idx = -1
                ld.attn_idx = attn_counter
                self._attn_caches.append(attn[16])
                attn_counter += 1
                ld.blk_a_qw = attn[1].data_ptr()
                ld.blk_a_sm = attn[2].data_ptr()
                ld.blk_a_out_f = int(attn[1].shape[0])
                ld.blk_b_qw = attn[14].data_ptr()
                ld.blk_b_sm = attn[15].data_ptr()
                ld.blk_b_in_f = int(attn[14].shape[1]) * 32
                ld.attn_q_out = attn[3]
                ld.attn_k_out = attn[4]
                ld.attn_hd = attn[6]
                ld.attn_nqh = attn[7]
                ld.attn_nkvh = attn[8]
                ld.attn_scaling = float(attn[9])
                ld.attn_q_nw = attn[10].data_ptr()
                ld.attn_k_nw = attn[11].data_ptr()
                ld.attn_qk_eps = float(attn[12])

            exps = mlp[13]
            ld.router_w8 = mlp[1].data_ptr()
            ld.router_sc = mlp[2].data_ptr()
            ld.n_exp = mlp[3]
            ld.top_k = mlp[4]
            ld.norm_topk = 1 if mlp[5] else 0
            ld.se_gu_qw = mlp[7].data_ptr()
            ld.se_gu_sm = mlp[8].data_ptr()
            ld.se_dn_qw = mlp[10].data_ptr()
            ld.se_dn_sm = mlp[11].data_ptr()
            ld.se_i = mlp[12]
            ld.moe_i = exps.intermediate_dim
            ld.moe_gu_qw_ptrs = exps._gu_qw_ptrs.data_ptr()
            ld.moe_gu_sm_ptrs = exps._gu_sm_ptrs.data_ptr()
            ld.moe_dn_qw_ptrs = exps._dn_qw_ptrs.data_ptr()
            ld.moe_dn_sm_ptrs = exps._dn_sm_ptrs.data_ptr()
            ld.next_nw = nxt_nw.data_ptr() if nxt_nw is not None else 0
            ld.next_eps = float(nxt_eps)

        self.n_gdn = gdn_counter
        self.n_attn = attn_counter
        self.attn_dyn_arr = (C_Q4AttnDynDesc * max(1, attn_counter))()
        self.gdn_rec_ptrs = (ctypes.c_uint64 * max(1, gdn_counter))()
        self.gdn_conv_ptrs = (ctypes.c_uint64 * max(1, gdn_counter))()
        self.gdn_sr0_ptrs = (ctypes.c_uint64 * max(1, gdn_counter))()
        self.gdn_sc0_ptrs = (ctypes.c_uint64 * max(1, gdn_counter))()

    def sync_gdn_state_len(self, runner: "HipFastT1Runner", past_cache) -> None:
        if past_cache is None or getattr(self, "_gdn_slen_synced", False):
            return
        gdn_ci = 0
        for li, lay in enumerate(runner._layers):
            if lay["is_lin"]:
                cs = past_cache.get_conv_state(lay["gdn"][0], state_idx=0)
                if cs is not None:
                    self.layer_arr[li].gdn_state_len = int(cs.shape[2])
                gdn_ci += 1
        self._gdn_slen_synced = True

    def prepare_dynamic(
        self, runner: "HipFastT1Runner", past_cache, T: int, update_gdn_count: bool
    ) -> None:
        self.sync_gdn_state_len(runner, past_cache)
        has_layers = hasattr(past_cache, "layers")
        if update_gdn_count and has_layers:
            runner._defer_gdn_len(past_cache, 1)
        for gi, l_idx in enumerate(self._gdn_layers):
            cs = past_cache.get_conv_state(l_idx, state_idx=0)
            rs = past_cache.get_recurrent_state(l_idx, state_idx=0)
            self.gdn_conv_ptrs[gi] = cs.data_ptr()
            self.gdn_rec_ptrs[gi] = rs.data_ptr()
            if update_gdn_count and not has_layers:
                past_cache.increase_count(l_idx, 0)
            if T == 2:
                self.gdn_sc0_ptrs[gi] = runner._gdn_conv_save[gi][0].data_ptr()
                self.gdn_sr0_ptrs[gi] = runner._gdn_rec_save[gi][0].data_ptr()

        for ai, pc in enumerate(self._attn_caches):
            ad = self.attn_dyn_arr[ai]
            sink_t = pc.cfg.sink_tokens
            cap = pc.recent_cap
            rlen = pc.recent_len
            head = pc.recent_head
            ad.wpos0 = sink_t + ((head + rlen) % cap)
            ad.wpos1 = sink_t + ((head + rlen + 1) % cap) if T == 2 else 0
            pc.total_tokens_seen += T
            pc.recent_len = rlen + T

            num_l1 = pc.num_l1
            num_l2 = pc.num_l2
            k_open = max(1, min(num_l2, int(math.ceil(num_l2 * pc.cfg.router_open_l2_ratio)))) if num_l2 > 0 else 0
            tail_l1_start = pc._l2_built_up_to if num_l1 > 0 else 0
            _hip_photon_update_stats(pc, k_open, tail_l1_start)

            ad.exact_k = pc._exact_k.data_ptr()
            ad.exact_v = pc._exact_v.data_ptr()
            ad.exact_lw = pc._exact_lw.data_ptr()
            ad.exact_cap = pc.exact_cap
            ad.num_l1 = num_l1
            ad.cap_l1 = pc._cap_l1
            ad.a1 = pc.cfg.l1_atoms
            ad.num_l2 = num_l2
            ad.cap_l2 = pc._cap_l2
            ad.a2 = pc.cfg.l2_atoms
            ad.l2_group_blocks = pc.cfg.l2_group_blocks
            ad.tail_l1_start = tail_l1_start
            ad.k_open = k_open
            use_leaf = bool(pc.cfg.open_to_leaf and pc._leaf_kv is not None and pc.cfg.router_open_leaf_blocks > 0)
            ad.open_to_leaf = 1 if use_leaf else 0
            ad.k_leaf = int(pc.cfg.router_open_leaf_blocks) if use_leaf else 0
            ad.leaf_block_size = int(pc.cfg.leaf_block_size)
            ad.pad1 = 0
            ad.leaf_kv = pc._leaf_kv.data_ptr() if (use_leaf and num_l1 > 0) else 0
            ad.radius_gamma = float(pc.cfg.router_radius_gamma)
            if num_l1 > 0:
                ad.l1_kv = pc._l1_kv.data_ptr()
                ad.l1_meta = pc._l1_meta.data_ptr()
            else:
                ad.l1_kv = 0
                ad.l1_meta = 0
            if num_l2 > 0:
                ad.l2_k = pc._l2_k.data_ptr()
                ad.l2_v = pc._l2_v.data_ptr()
                ad.l2_lw = pc._l2_lw.data_ptr()
                ad.l2_r = pc._l2_r.data_ptr()
            else:
                ad.l2_k = 0
                ad.l2_v = 0
                ad.l2_lw = 0
                ad.l2_r = 0

    def dispatch(
        self, stream_ptr: int, cos_ptr: int, sin_ptr: int,
        start_li: int, end_li: int, T: int, normed_ready: int, run_final: int,
    ) -> None:
        rc = self.dll.q4_dispatch_layers(
            self.launch_fn_ptr,
            stream_ptr,
            ctypes.byref(self.fn_table),
            ctypes.byref(self.ws_desc),
            self.layer_arr,
            self.attn_dyn_arr,
            self.gdn_rec_ptrs,
            self.gdn_conv_ptrs,
            self.gdn_sr0_ptrs,
            self.gdn_sc0_ptrs,
            cos_ptr,
            sin_ptr,
            start_li,
            end_li,
            T,
            normed_ready,
            run_final,
        )
        if rc != 0:
            raise RuntimeError(f"q4_dispatch_layers failed with HIP rc={rc} (range={start_li}..{end_li}, T={T})")


class HipFastT1Runner:
    """
    T == 1 デコード専用のゼロアロケーション・40層ダイレクト HIP 実行ランナー。
    - `Qwen4MoeTextModel.forward` の 4 重デコレータ / マスク生成 / `nn.Module.__call__` を完全バイパス
    - 全 40 層で単一の共有スクラッチワークスペースを使い回し (`torch.empty` 600回 -> 0回)
    - Dense Q4 有効時は HC Down+SiLU/Inj / HC Up+SigmoidMix / ResidualInject+NextRMSNorm / SE GateUp+SiLU 融合で
      起動回数を 550回 -> 約260回へ半減しつつ帯域消費を 45% 削減
    """

    @staticmethod
    def _lin_tensors(mod: nn.Module) -> Tuple[bool, torch.Tensor, torch.Tensor]:
        if isinstance(mod, HipQ4Linear):
            return True, mod.qw, mod.sm
        return False, mod.w_int8, mod.row_scale

    @torch.no_grad()
    def __init__(self, model: nn.Module, gpu_device: torch.device, max_pos_cache: int = 4096):
        self.model = model
        self.device = gpu_device
        self.hip = HipRuntime.get()
        self.available = False

        if not self.hip.available or gpu_device.type != "cuda":
            return
        if not (hasattr(model, "model") and hasattr(model.model, "language_model") and hasattr(model, "lm_head")):
            return
        lm = model.model.language_model
        if not isinstance(model.lm_head, (HipInt8Linear, HipQ4Linear)):
            return

        self.lm = lm
        self.embed_tokens = lm.embed_tokens
        self.lm_head = model.lm_head
        self.lm_is_q4 = isinstance(model.lm_head, HipQ4Linear)
        self.hc_count = int(lm.config.hc_count)
        self.H = int(lm.config.hidden_size)
        self.max_pos_cache = max_pos_cache

        # Precompute RoPE cos/sin table for positions 0..max_pos_cache-1 (O(1) slice per decode step!)
        dummy_h = torch.empty((1, max_pos_cache, self.H), dtype=torch.bfloat16, device=gpu_device)
        pos_all = torch.arange(max_pos_cache, device=gpu_device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        cos_all, sin_all = lm.rotary_emb(dummy_h, pos_all)
        self._cos_tbl = cos_all.contiguous()  # (1, max_pos_cache, head_dim)
        self._sin_tbl = sin_all.contiguous()
        del dummy_h, pos_all

        # Final hyper_connection_mixer
        f_hc = lm.hyper_connection_mixer
        if not (hasattr(f_hc, "_hip_di_lin") and hasattr(f_hc, "_hip_up_lin")):
            return
        fdi_q4, fdi_a, fdi_b = self._lin_tensors(f_hc._hip_di_lin)
        fup_q4, fup_a, fup_b = self._lin_tensors(f_hc._hip_up_lin)
        self._final_hc = (
            f_hc._fast_hc_norm_w,
            fdi_q4, fdi_a, fdi_b, int(f_hc._hip_di_lin.out_features),
            fup_q4, fup_a, fup_b,
            float(f_hc.hc_norm.eps), 1.0 / float(f_hc.hc_count),
        )
        all_body_q4 = fdi_q4 and fup_q4

        # Pre-resolve all 40 layers into flat tuples (zero getattr / isinstance during decode!)
        self._layers: List[Dict[str, Any]] = []
        max_gdn_in = 0
        max_gdn_k_heads = 0
        max_attn_qkv = 0
        max_attn_nkvh = 0
        max_se_i = 0
        max_moe_i = 0
        max_router_out = 0
        max_ple_embed_dim = 0
        max_ple_kv_out = 0
        max_ple_ctx_len = 0

        for lay in lm.layers:
            ahc = lay.attn_hyper_connection
            mhc = lay.mlp_hyper_connection
            if not (hasattr(ahc, "_hip_di_lin") and hasattr(mhc, "_hip_di_lin")):
                return

            adi_q4, adi_a, adi_b = self._lin_tensors(ahc._hip_di_lin)
            aup_q4, aup_a, aup_b = self._lin_tensors(ahc._hip_up_lin)
            mdi_q4, mdi_a, mdi_b = self._lin_tensors(mhc._hip_di_lin)
            mup_q4, mup_a, mup_b = self._lin_tensors(mhc._hip_up_lin)
            all_body_q4 = all_body_q4 and adi_q4 and aup_q4 and mdi_q4 and mup_q4

            ple_mod = getattr(lay, "ple", None)
            ple_fast = None
            if ple_mod is not None and hasattr(ple_mod, "ple_embedding") and hasattr(ple_mod, "conv1d"):
                kp = ple_mod.key_proj
                vp = ple_mod.value_proj
                kv_mode = "none"
                kv_a = kv_b = None
                if isinstance(kp, HipQ4Linear) and isinstance(vp, HipQ4Linear):
                    k_out_p = int(kp.out_features)
                    kv_a = torch.cat([kp.qw, vp.qw], dim=0).contiguous()
                    kv_b = torch.cat([kp.sm, vp.sm], dim=0).contiguous()
                    ple_mod.register_buffer("_hip_kv_qw", kv_a, persistent=False)
                    ple_mod.register_buffer("_hip_kv_sm", kv_b, persistent=False)
                    kp.qw = kv_a[:k_out_p]
                    kp.sm = kv_b[:k_out_p]
                    vp.qw = kv_a[k_out_p:]
                    vp.sm = kv_b[k_out_p:]
                    kv_mode = "q4"
                elif isinstance(kp, HipInt8Linear) and isinstance(vp, HipInt8Linear):
                    k_out_p = int(kp.out_features)
                    kv_a = torch.cat([kp.w_int8, vp.w_int8], dim=0).contiguous()
                    kv_b = torch.cat([kp.row_scale, vp.row_scale], dim=0).contiguous()
                    ple_mod.register_buffer("_hip_kv_w8", kv_a, persistent=False)
                    ple_mod.register_buffer("_hip_kv_sc", kv_b, persistent=False)
                    kp.w_int8 = kv_a[:k_out_p]
                    kp.row_scale = kv_b[:k_out_p]
                    vp.w_int8 = kv_a[k_out_p:]
                    vp.row_scale = kv_b[k_out_p:]
                    kv_mode = "i8"

                ne = ple_mod.ple_embedding
                ne_emb = ne.ngram_embedding
                has_lookup_fn = hasattr(ne_emb, "lookup_ids_into_bf16")
                can_cpu_emb = has_lookup_fn or (hasattr(ne_emb, "weight") and ne_emb.weight.device.type == "cpu")
                if kv_mode != "none" and can_cpu_emb and self.H % 256 == 0 and (self.H // 256) <= 8:
                    nk_p1 = (1.0 + ple_mod.norm_key.weight.detach().float()).to(gpu_device).contiguous()
                    nq_p1 = (1.0 + ple_mod.norm_query.weight.detach().float()).to(gpu_device).contiguous()
                    nc_p1 = (1.0 + ple_mod.norm_conv.weight.detach().float()).to(gpu_device).contiguous()
                    pcw = ple_mod.conv1d.weight.squeeze(1).detach().to(device=gpu_device, dtype=torch.bfloat16).contiguous()
                    ple_mod.register_buffer("_hip_nk_p1", nk_p1, persistent=False)
                    ple_mod.register_buffer("_hip_nq_p1", nq_p1, persistent=False)
                    ple_mod.register_buffer("_hip_nc_p1", nc_p1, persistent=False)
                    ple_mod.register_buffer("_hip_cw", pcw, persistent=False)

                    mults = tuple(int(x) for x in ne.layer_multipliers.detach().to("cpu").numpy().tolist())
                    vsizes = tuple(int(x) for x in ne.ngram_heads_vocab_sizes.detach().to("cpu").numpy().tolist())
                    voffs = tuple(int(x) for x in ne.ngram_heads_offsets.detach().to("cpu").numpy().tolist())
                    ple_embed_dim = int(kp.in_features)
                    kv_out_total = int(kp.out_features + vp.out_features)
                    head_dim_ng = int(ne_emb.embedding_dim)
                    max_ple_embed_dim = max(max_ple_embed_dim, ple_embed_dim)
                    max_ple_kv_out = max(max_ple_kv_out, kv_out_total)
                    max_ple_ctx_len = max(max_ple_ctx_len, int(ne.context_len))
                    ple_fast = (
                        int(ple_mod.layer_idx),
                        (kv_mode == "q4"), kv_a, kv_b,
                        nk_p1, nq_p1, nc_p1, pcw,
                        int(ple_mod.short_conv_state_len),
                        int(ple_mod.conv1d.kernel_size[0]),
                        int(ple_mod.conv1d.dilation[0]),
                        float(ple_mod.norm_key.eps),
                        int(ne.ngram_size),
                        int(ne.context_len),
                        int(ne.heads_per_ngram),
                        int(ne.eos_token_id),
                        mults, vsizes, voffs,
                        ne_emb, has_lookup_fn,
                        ple_embed_dim, head_dim_ng,
                    )

            is_lin = (getattr(lay, "layer_type", "") == "linear_attention")
            entry: Dict[str, Any] = {
                "ple": ple_mod,
                "ple_fast": ple_fast,
                "is_lin": is_lin,
                "ahc": (
                    ahc._fast_hc_norm_w, adi_q4, adi_a, adi_b,
                    int(ahc._fast_d_out), aup_q4, aup_a, aup_b,
                    float(ahc.hc_norm.eps), 1.0 / float(ahc.hc_count),
                ),
                "mhc": (
                    mhc._fast_hc_norm_w, mdi_q4, mdi_a, mdi_b,
                    int(mhc._fast_d_out), mup_q4, mup_a, mup_b,
                    float(mhc.hc_norm.eps), 1.0 / float(mhc.hc_count),
                ),
            }

            if is_lin:
                g = lay.linear_attn
                if not (hasattr(g, "_hip_in_lin") and isinstance(g.out_proj, (HipInt8Linear, HipQ4Linear))):
                    return
                gin_q4, gin_a, gin_b = self._lin_tensors(g._hip_in_lin)
                gou_q4, gou_a, gou_b = self._lin_tensors(g.out_proj)
                all_body_q4 = all_body_q4 and gin_q4 and gou_q4
                splits_t = tuple(g._fused_in_splits)
                max_gdn_in = max(max_gdn_in, g._hip_in_lin.out_features)
                kh = int(g.key_dim // g.head_k_dim)
                vh = int(g.value_dim // g.head_v_dim)
                kd = int(g.head_k_dim)
                vd = int(g.head_v_dim)
                max_gdn_k_heads = max(max_gdn_k_heads, kh)
                can_fuse_cr = (len(splits_t) == 4 and kd == vd and kd <= 128 and ((vh // kh) * vd) <= 256)
                z_off = int(splits_t[0]) if len(splits_t) >= 4 else 0
                b_off = z_off + int(splits_t[1]) if len(splits_t) >= 4 else 0
                a_off = b_off + int(splits_t[2]) if len(splits_t) >= 4 else 0
                entry["gdn"] = (
                    int(g.layer_idx),
                    gin_q4, gin_a, gin_b, splits_t,
                    g._hip_conv_w, g._hip_conv_b, (g.activation == "silu"),
                    g._hip_A_log, g._hip_dt_bias, g._hip_norm_w,
                    float(getattr(g.norm, "variance_epsilon", getattr(g.norm, "eps", 1e-6))),
                    (getattr(g.norm, "activation", "sigmoid") == "sigmoid"),
                    gou_q4, gou_a, gou_b,
                    kh, vh, kd, vd,
                    can_fuse_cr, z_off, b_off, a_off,
                )
            else:
                a = lay.self_attn
                if not (
                    isinstance(a.q_proj, (HipInt8Linear, HipQ4Linear))
                    and isinstance(a.k_proj, (HipInt8Linear, HipQ4Linear))
                    and isinstance(a.v_proj, (HipInt8Linear, HipQ4Linear))
                    and isinstance(a.o_proj, (HipInt8Linear, HipQ4Linear))
                    and hasattr(a, "_fast_photon_cache")
                ):
                    return
                q_out, k_out, v_out = a.q_proj.out_features, a.k_proj.out_features, a.v_proj.out_features
                max_attn_qkv = max(max_attn_qkv, q_out + k_out + v_out)
                qkv_is_q4 = isinstance(a.q_proj, HipQ4Linear) and isinstance(a.k_proj, HipQ4Linear) and isinstance(a.v_proj, HipQ4Linear)
                if qkv_is_q4:
                    qkv_a = torch.cat([a.q_proj.qw, a.k_proj.qw, a.v_proj.qw], dim=0).contiguous()
                    qkv_b = torch.cat([a.q_proj.sm, a.k_proj.sm, a.v_proj.sm], dim=0).contiguous()
                    a.register_buffer("_hip_qkv_qw", qkv_a, persistent=False)
                    a.register_buffer("_hip_qkv_sm", qkv_b, persistent=False)
                    a.q_proj.qw = qkv_a[:q_out]
                    a.q_proj.sm = qkv_b[:q_out]
                    a.k_proj.qw = qkv_a[q_out : q_out + k_out]
                    a.k_proj.sm = qkv_b[q_out : q_out + k_out]
                    a.v_proj.qw = qkv_a[q_out + k_out :]
                    a.v_proj.sm = qkv_b[q_out + k_out :]
                else:
                    qkv_a = torch.cat([a.q_proj.w_int8, a.k_proj.w_int8, a.v_proj.w_int8], dim=0).contiguous()
                    qkv_b = torch.cat([a.q_proj.row_scale, a.k_proj.row_scale, a.v_proj.row_scale], dim=0).contiguous()
                    a.register_buffer("_hip_qkv_w8", qkv_a, persistent=False)
                    a.register_buffer("_hip_qkv_sc", qkv_b, persistent=False)
                    a.q_proj.w_int8 = qkv_a[:q_out]
                    a.q_proj.row_scale = qkv_b[:q_out]
                    a.k_proj.w_int8 = qkv_a[q_out : q_out + k_out]
                    a.k_proj.row_scale = qkv_b[q_out : q_out + k_out]
                    a.v_proj.w_int8 = qkv_a[q_out + k_out :]
                    a.v_proj.row_scale = qkv_b[q_out + k_out :]
                ao_q4, ao_a, ao_b = self._lin_tensors(a.o_proj)
                all_body_q4 = all_body_q4 and qkv_is_q4 and ao_q4
                q_nw_p1 = (1.0 + a.q_norm.weight.detach().float()).to(gpu_device).contiguous()
                k_nw_p1 = (1.0 + a.k_norm.weight.detach().float()).to(gpu_device).contiguous()
                a.register_buffer("_hip_q_nw_p1", q_nw_p1, persistent=False)
                a.register_buffer("_hip_k_nw_p1", k_nw_p1, persistent=False)
                hd = int(a.head_dim)
                nqh = q_out // (2 * hd)
                nkvh = k_out // hd
                max_attn_nkvh = max(max_attn_nkvh, nkvh)
                entry["attn"] = (
                    qkv_is_q4, qkv_a, qkv_b, q_out, k_out, v_out,
                    hd, nqh, nkvh, float(a.scaling),
                    q_nw_p1, k_nw_p1, float(a.q_norm.eps),
                    ao_q4, ao_a, ao_b,
                    a._fast_photon_cache,
                )

            mlp = lay.mlp
            se = mlp.shared_expert
            if not (hasattr(se, "_hip_gu_lin") and isinstance(se.down_proj, (HipInt8Linear, HipQ4Linear))):
                return
            se_i = se._hip_gu_lin.out_features // 2
            max_se_i = max(max_se_i, se_i)
            sgu_q4, sgu_a, sgu_b = self._lin_tensors(se._hip_gu_lin)
            sdn_q4, sdn_a, sdn_b = self._lin_tensors(se.down_proj)
            all_body_q4 = all_body_q4 and sgu_q4 and sdn_q4

            # Fuse router (gate.weight: [E, H]) + shared_expert_gate ([1, H])
            seg = mlp.shared_expert_gate
            if isinstance(seg, HipQ4Linear):
                seg_w = seg.dequant_bf16()
            elif isinstance(seg, HipInt8Linear):
                seg_w = (seg.w_int8.float() * seg.row_scale.unsqueeze(-1)).to(device=gpu_device, dtype=torch.bfloat16)
            else:
                seg_w = seg.weight.detach().to(device=gpu_device, dtype=torch.bfloat16)
            rw_bf = torch.cat([mlp.gate.weight.detach().to(device=gpu_device, dtype=torch.bfloat16), seg_w], dim=0).contiguous()
            max_router_out = max(max_router_out, rw_bf.shape[0])
            n_exp = int(mlp.gate.weight.shape[0])

            # Quantize Router [257, H] to INT8 when dense Q4 is enabled (2x faster sudot4, cos=0.9999+)
            r_lin = HipInt8Linear.from_weight_tensor(rw_bf, device=gpu_device) if all_body_q4 else None
            if r_lin is not None:
                mlp.register_buffer("_hip_fused_router_w8", r_lin.w_int8, persistent=False)
                mlp.register_buffer("_hip_fused_router_sc", r_lin.row_scale, persistent=False)
                rw_a, rw_b, rw_is_i8 = r_lin.w_int8, r_lin.row_scale, True
                del rw_bf
            else:
                mlp.register_buffer("_hip_fused_router_w", rw_bf, persistent=False)
                rw_a, rw_b, rw_is_i8 = rw_bf, None, False

            exps = mlp.experts
            is_q3_res = isinstance(exps, HipQ3MoE)
            is_q3_strata = isinstance(exps, HipQ3StrataMoE)
            if is_q3_res or is_q3_strata:
                max_moe_i = max(max_moe_i, exps.intermediate_dim)

            entry["mlp"] = (
                rw_is_i8, rw_a, rw_b, n_exp, int(mlp.gate.top_k), bool(mlp.gate.norm_topk_prob),
                sgu_q4, sgu_a, sgu_b, sdn_q4, sdn_a, sdn_b, se_i,
                exps, is_q3_res, is_q3_strata,
            )
            self._layers.append(entry)

        self.body_q4_mode = bool(all_body_q4)
        # Pre-link each layer's MLP residual exit to next layer's AHC RMSNorm (or final_hc RMSNorm)
        for li in range(len(self._layers)):
            if li + 1 < len(self._layers):
                nxt = self._layers[li + 1]
                if nxt["ple"] is None:
                    self._layers[li]["next_norm"] = (nxt["ahc"][0], nxt["ahc"][8])
                else:
                    self._layers[li]["next_norm"] = (None, 0.0)
            else:
                self._layers[li]["next_norm"] = (self._final_hc[0], self._final_hc[8])

        # Allocate shared zero-alloc scratch workspace (max_verify_t=3; T=1 uses [:1] slices!)
        d = gpu_device
        bf = torch.bfloat16
        hc_H = self.hc_count * self.H
        self.hc_H = hc_H
        d_out_hc = self._layers[0]["ahc"][4]
        max_vt = 3
        self.max_verify_t = max_vt

        self._ws_h0_buf = torch.empty((max_vt, hc_H), dtype=bf, device=d)
        self._ws_h1_buf = torch.empty((max_vt, hc_H), dtype=bf, device=d)
        self._ws_hc_norm_buf = torch.empty((max_vt, hc_H), dtype=bf, device=d)
        self._ws_hc_di_buf = torch.empty((max_vt, d_out_hc + self.hc_count), dtype=bf, device=d)
        self._ws_hc_da_buf = torch.empty((max_vt, d_out_hc), dtype=bf, device=d)
        self._ws_hc_inj_buf = torch.empty((max_vt, self.hc_count), dtype=bf, device=d)
        self._ws_hc_up_buf = torch.empty((max_vt, hc_H), dtype=bf, device=d)
        self._ws_hc_mix_buf = torch.empty((max_vt, self.H), dtype=bf, device=d)
        self._ws_fhc_di_buf = torch.empty((max_vt, d_out_hc), dtype=bf, device=d)
        self.ws_h4_out = torch.empty((max_vt, hc_H), dtype=bf, device=d)

        self.ws_h0 = self._ws_h0_buf[:1]
        self.ws_h1 = self._ws_h1_buf[:1]
        self.ws_hc_norm = self._ws_hc_norm_buf[:1]
        self.ws_hc_di = self._ws_hc_di_buf[:1]
        self.ws_hc_da = self._ws_hc_da_buf[:1]
        self.ws_hc_inj = self._ws_hc_inj_buf[:1]
        self.ws_hc_up = self._ws_hc_up_buf[:1]
        self.ws_hc_mix = self._ws_hc_mix_buf[:1]
        self.ws_fhc_di = self._ws_fhc_di_buf[:1]

        self._ws_gdn_in_buf = torch.empty((max_vt, max(1, max_gdn_in)), dtype=bf, device=d)
        self._ws_gdn_qkv_buf = torch.empty((max_vt, 8192), dtype=bf, device=d)
        self._ws_gdn_core_buf = torch.empty((max_vt, 4096), dtype=bf, device=d)
        self._ws_gdn_qk = torch.empty((4, max(1, max_gdn_k_heads) * 128), dtype=torch.float32, device=d) if max_gdn_k_heads > 0 else None
        self._ws_blk_out_buf = torch.empty((max_vt, self.H), dtype=bf, device=d)
        self._ws_attn_qkv_buf = torch.empty((max_vt, max(1, max_attn_qkv)), dtype=bf, device=d)
        self.ws_gdn_in = self._ws_gdn_in_buf[:1]
        self.ws_gdn_qkv = self._ws_gdn_qkv_buf[:1]
        self.ws_gdn_core = self._ws_gdn_core_buf[:1]
        self.ws_blk_out = self._ws_blk_out_buf[:1]
        self.ws_attn_qkv = self._ws_attn_qkv_buf[:1]

        self._rotary_dim = int(self._cos_tbl.shape[-1])
        first_attn = next((e["attn"] for e in self._layers if not e["is_lin"]), None)
        if first_attn is not None:
            _hd, _nqh, _nkvh = first_attn[6], first_attn[7], first_attn[8]
            self.ws_q_rot = torch.empty((_nqh, 1, _hd), dtype=bf, device=d)
            self.ws_k_rot = torch.empty((_nkvh, 1, _hd), dtype=bf, device=d)
            self.ws_attn_gated = torch.empty((1, _nqh * _hd), dtype=bf, device=d)
            self.ws_q_rot_multi = torch.empty((max_vt, _nqh, _hd), dtype=bf, device=d)
            self.ws_k_rot_multi = torch.empty((max_vt, _nkvh, _hd), dtype=bf, device=d)
            self.ws_attn_gated_multi = torch.empty((max_vt, _nqh * _hd), dtype=bf, device=d)
            self.ws_photon_open_g_mask = torch.empty((max(1, max_attn_nkvh), 256), dtype=torch.uint8, device=d)
            self.ws_photon_open_leaf_mask = torch.empty((max(1, max_attn_nkvh), 1024), dtype=torch.uint8, device=d)
        else:
            self.ws_q_rot = self.ws_k_rot = self.ws_attn_gated = self.ws_photon_open_g_mask = None
            self.ws_photon_open_leaf_mask = None
            self.ws_q_rot_multi = self.ws_k_rot_multi = self.ws_attn_gated_multi = None

        if max_ple_embed_dim > 0:
            self.ws_ple_emb_pin_multi = torch.empty((max_vt, max_ple_embed_dim), dtype=bf, pin_memory=True)
            self.ws_ple_emb_gpu_multi = torch.empty((max_vt, max_ple_embed_dim), dtype=bf, device=d)
            self.ws_ple_kv_multi = torch.empty((max_vt, max_ple_kv_out), dtype=bf, device=d)
            self.ws_ple_emb_pin = self.ws_ple_emb_pin_multi[:1]
            self.ws_ple_emb_gpu = self.ws_ple_emb_gpu_multi[:1]
            self.ws_ple_kv = self.ws_ple_kv_multi[:1]
            self.ws_ple_ctx_pin = torch.empty((1, max(1, max_ple_ctx_len)), dtype=torch.long, pin_memory=True)
        else:
            self.ws_ple_emb_pin_multi = self.ws_ple_emb_gpu_multi = self.ws_ple_kv_multi = None
            self.ws_ple_emb_pin = self.ws_ple_emb_gpu = self.ws_ple_kv = self.ws_ple_ctx_pin = None
        self._ple_ctx: Optional[List[int]] = None
        self._ple_ctx_cache_id: int = -1
        self._ple_ctx_pos: int = -999
        pf_entry = next(((li, e["ple_fast"]) for li, e in enumerate(self._layers) if li >= 1 and e["ple_fast"] is not None), None)
        if pf_entry is not None and hasattr(pf_entry[1][19], "start_lookup_ids"):
            self._ple_prefetch_li: int = pf_entry[0]
            self._ple_prefetch_fast = pf_entry[1]
            self._ple_prefetch_emb = pf_entry[1][19]
        else:
            self._ple_prefetch_li = -1
            self._ple_prefetch_fast = None
            self._ple_prefetch_emb = None

        self._ws_router_buf = torch.empty((max_vt, max(1, max_router_out)), dtype=bf, device=d)
        self._ws_topk_i_buf = torch.empty((max_vt * 32,), dtype=torch.int32, device=d)
        self._pin_topk_i_buf = torch.empty((max_vt * 32,), dtype=torch.int32, pin_memory=True)
        self._ws_topk_w_buf = torch.empty((max_vt * 32,), dtype=torch.float32, device=d)
        self._ws_se_gate_buf = torch.empty((max_vt,), dtype=torch.float32, device=d)
        self._ws_se_gu_buf = torch.empty((max_vt, max(1, 2 * max_se_i)), dtype=bf, device=d)
        self._ws_se_act_buf = torch.empty((max_vt, max(1, max_se_i)), dtype=bf, device=d)
        self._ws_se_out_buf = torch.empty((max_vt, self.H), dtype=bf, device=d)
        self._ws_moe_act_buf = torch.empty((max_vt * 32, max(1, max_moe_i)), dtype=torch.float32, device=d)
        self._ws_moe_out_buf = torch.empty((max_vt, self.H), dtype=bf, device=d)
        self._ws_logits_buf = torch.empty((max_vt, self.lm_head.out_features), dtype=bf, device=d)

        self.ws_router = self._ws_router_buf[:1]
        self.ws_topk_i = self._ws_topk_i_buf[:32]
        self._pin_topk_i = self._pin_topk_i_buf[:32]
        self.ws_topk_w = self._ws_topk_w_buf[:32]
        self.ws_se_gate = self._ws_se_gate_buf[:1]
        self.ws_se_gu = self._ws_se_gu_buf[:1]
        self.ws_se_act = self._ws_se_act_buf[:1]
        self.ws_se_out = self._ws_se_out_buf[:1]
        self.ws_moe_act = self._ws_moe_act_buf[:32]
        self.ws_moe_out = self._ws_moe_out_buf[:1]
        self.ws_logits = self._ws_logits_buf[:1]
        self.ws_lm_logits = self.ws_logits

        self._cpu_emb_weight = self.embed_tokens.weight if self.embed_tokens.weight.device.type == "cpu" else None
        self._emb_pin_multi = torch.empty((max_vt, self.H), dtype=bf, pin_memory=True) if self._cpu_emb_weight is not None else None
        self._emb_pin = self._emb_pin_multi[:1] if self._emb_pin_multi is not None else None
        self._emb_gpu_multi = torch.empty((max_vt, self.H), dtype=bf, device=d)
        self._emb_gpu = self._emb_gpu_multi[:1]

        # Lazy rollback buffers for Stage 3 speculative verify (allocated on first multi-T call!)
        self._gdn_layer_indices: List[int] = [e["gdn"][0] for e in self._layers if e["is_lin"]]
        self._gdn_rec_save: Optional[List[List[torch.Tensor]]] = None
        self._gdn_conv_save: Optional[List[List[torch.Tensor]]] = None
        self._ple_conv_save: Optional[List[torch.Tensor]] = None
        self._ple_ctx_saves: List[List[int]] = []
        self._ple_verify_pos: int = -999
        self._ple_verify_cache_id: int = -1
        self._ple_verify_lidx: int = -1
        self._ple_verify_statelen: int = 0
        self._rollback_save_slots: int = 0

        max_pq_in = max(hc_H, self.H, d_out_hc, self._final_hc[4], 4096, max_se_i)
        self._max_pq_in = max_pq_in
        self._ws_pq_qx = torch.empty((max_vt, max_pq_in), dtype=torch.int8, device=d)
        self._ws_pq_csc = torch.empty((max_vt, max_pq_in // 32), dtype=torch.float32, device=d)
        self._ws_pq_csum = torch.empty((max_vt, max_pq_in // 32), dtype=torch.float32, device=d)
        self._ws_dedup_slots = torch.empty((32,), dtype=torch.int32, device=d)
        self._ws_dedup_c0 = torch.empty((32,), dtype=torch.int32, device=d)
        self._ws_dedup_c1 = torch.empty((32,), dtype=torch.int32, device=d)
        self._ws_dedup_nu = torch.empty((1,), dtype=torch.int32, device=d)
        self._dedup_bufs = (self._ws_dedup_slots, self._ws_dedup_c0, self._ws_dedup_c1, self._ws_dedup_nu)
        self._ple_layer_indices: List[int] = [
            li for li, e in enumerate(self._layers) if (e["ple_fast"] is not None or e["ple"] is not None)
        ]
        self._attn_pcaches: List[Tuple[Any, int]] = [
            (e["attn"][16], e["attn"][6]) for e in self._layers if not e["is_lin"]
        ]
        self._pending_gdn_len_delta: int = 0
        self._pending_gdn_past_cache: Any = None
        n_attn_rb = max(1, len(self._attn_pcaches))
        self._rb_lw_ptrs_pin = torch.empty((n_attn_rb,), dtype=torch.int64, pin_memory=True)
        self._rb_slots_pin = torch.empty((n_attn_rb,), dtype=torch.int32, pin_memory=True)
        self._rb_lw_ptrs_gpu = torch.empty((n_attn_rb,), dtype=torch.int64, device=d)
        self._rb_slots_gpu = torch.empty((n_attn_rb,), dtype=torch.int32, device=d)

        self._c_disp: Optional[HipNativeDispatcher] = None
        can_c_disp = (
            self.body_q4_mode
            and self.lm_is_q4
            and (len(self._layers) > 0)
            and all(e["mlp"][14] and e["mlp"][0] and e["mlp"][6] and e["mlp"][9] for e in self._layers)
            and all(int(e["mlp"][1].shape[0]) <= 512 and (int(self.H) >= 1024 and (int(self.H) % 256 == 0)) for e in self._layers)
            and all(
                (
                    e["gdn"][20]
                    and int(e["gdn"][2].shape[0]) == int(self._ws_gdn_in_buf.shape[-1])
                    and int(e["gdn"][14].shape[1]) * 32 == int(e["gdn"][17]) * int(e["gdn"][19])
                )
                if e["is_lin"]
                else (
                    int(e["attn"][1].shape[0]) == int(self._ws_attn_qkv_buf.shape[-1])
                    and int(e["attn"][14].shape[1]) * 32 == int(e["attn"][7]) * int(e["attn"][6])
                )
                for e in self._layers
            )
            and all(self._layers[li]["ple_fast"] is not None for li in self._ple_layer_indices)
        )
        if can_c_disp:
            try:
                self._c_disp = HipNativeDispatcher(self)
            except Exception as _cd_exc:
                print(f"[HipNativeDispatcher] Disabled (fallback to Python): {_cd_exc}", flush=True)
                self._c_disp = None

        torch.cuda.empty_cache()
        self.available = True

    def _gemv(self, is_q4: bool, a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
        if is_q4:
            self.hip.launch_q4_gemv(a, b, x, out)
        else:
            self.hip.launch_int8_gemv(a, b, x, out)

    def _prepare_ple_ng_ids(
        self, ple_fast: tuple, past_cache, pos_idx: int, tok_id_int: int
    ) -> Optional[Tuple[torch.Tensor, List[int]]]:
        if past_cache is None:
            return None
        ple_l_idx = ple_fast[0]
        ple_state_len = ple_fast[8]
        ple_conv_state = past_cache.get_conv_state(ple_l_idx, state_idx=1)
        ple_ctx_state = past_cache.get_conv_state(ple_l_idx, state_idx=2)
        if (
            ple_conv_state is None
            or ple_ctx_state is None
            or ple_conv_state.shape[-1] != ple_state_len
        ):
            return None

        ng_sz, ctx_len, h_per_ng, eos_id = ple_fast[12], ple_fast[13], ple_fast[14], ple_fast[15]
        mults, vsizes, voffs = ple_fast[16], ple_fast[17], ple_fast[18]
        if id(past_cache) != self._ple_ctx_cache_id or pos_idx != self._ple_ctx_pos + 1 or self._ple_ctx is None:
            self._ple_ctx = [int(v) for v in ple_ctx_state[0].tolist()]
        p_ctx = self._ple_ctx
        stoks = [tok_id_int]
        blocked = False
        for j in range(1, ng_sz):
            pt = p_ctx[ctx_len - j]
            if pt == eos_id:
                blocked = True
            stoks.append(eos_id if blocked else pt)

        new_ctx = p_ctx[1:] + [tok_id_int]
        self._ple_ctx = new_ctx
        self._ple_ctx_pos = pos_idx
        self._ple_ctx_cache_id = id(past_cache)
        for ci, cv in enumerate(new_ctx):
            self.ws_ple_ctx_pin[0, ci] = cv
        ple_ctx_state.copy_(self.ws_ple_ctx_pin, non_blocking=True)

        ng_ids: List[int] = []
        mixed = (stoks[0] * mults[0]) & 0xFFFFFFFFFFFFFFFF
        for ng_i in range(2, ng_sz + 1):
            mixed ^= (stoks[ng_i - 1] * mults[ng_i - 1]) & 0xFFFFFFFFFFFFFFFF
            s_val = (mixed - 0x10000000000000000) if (mixed & 0x8000000000000000) else mixed
            h_start = (ng_i - 2) * h_per_ng
            for hi in range(h_start, h_start + h_per_ng):
                ng_ids.append((s_val % vsizes[hi]) + voffs[hi])
        return ple_conv_state, ng_ids

    def _launch_photon_hip_step(
        self,
        pcache: Any,
        q_t: torch.Tensor,
        k_t: torch.Tensor,
        qkv_row: torch.Tensor,
        out_row: torch.Tensor,
        wpos: int,
        nqh: int,
        nkvh: int,
        head_dim: int,
        q_out: int,
        k_out: int,
        scaling: float,
    ) -> None:
        """L2 ルーティング + 任意 L1 Leaf ルーティング + GQA Readout/Gate を HIP で実行する。"""
        hip = self.hip
        num_l1 = pcache.num_l1
        num_l2 = pcache.num_l2
        open_g_mask = None
        k_open = 0
        if num_l2 > 0:
            k_open = max(1, min(num_l2, int(math.ceil(num_l2 * pcache.cfg.router_open_l2_ratio))))
            open_g_mask = self.ws_photon_open_g_mask
            hip.launch_attn_photon_l2_route_t1(
                q_t, pcache._l2_k, pcache._l2_r, open_g_mask,
                nkvh, nqh // nkvh, head_dim, num_l2, pcache._cap_l2, pcache.cfg.l2_atoms, k_open,
                scaling, float(pcache.cfg.router_radius_gamma),
            )
        tail_l1_start = pcache._l2_built_up_to if num_l1 > 0 else 0
        use_leaf = bool(pcache.cfg.open_to_leaf and pcache._leaf_kv is not None and pcache.cfg.router_open_leaf_blocks > 0)
        if use_leaf and num_l1 > 0:
            open_leaf_mask = self.ws_photon_open_leaf_mask
            hip.launch_attn_photon_l1_leaf_route_t1(
                q_t, pcache._l1_kv, pcache._l1_meta, open_g_mask, open_leaf_mask,
                nkvh, nqh // nkvh, head_dim, num_l1, pcache._cap_l1, pcache.cfg.l1_atoms,
                num_l2, pcache.cfg.l2_group_blocks, tail_l1_start, pcache.cfg.router_open_leaf_blocks,
                scaling, float(pcache.cfg.router_radius_gamma),
            )
            hip.launch_attn_photon_gqa_leaf_gate_t1(
                q_t, k_t, qkv_row,
                pcache._exact_k, pcache._exact_v, pcache._exact_lw,
                pcache._l1_kv, pcache._l1_meta, pcache._leaf_kv,
                pcache._l2_k if num_l2 > 0 else None,
                pcache._l2_v if num_l2 > 0 else None,
                pcache._l2_lw if num_l2 > 0 else None,
                open_g_mask, open_leaf_mask, out_row,
                nqh, nkvh, head_dim, pcache.exact_cap, wpos,
                num_l1, pcache._cap_l1, pcache.cfg.l1_atoms, num_l2, pcache._cap_l2, pcache.cfg.l2_atoms,
                pcache.cfg.l2_group_blocks, tail_l1_start, pcache.cfg.leaf_block_size,
                q_out, k_out, scaling,
            )
        else:
            hip.launch_attn_photon_gqa_gate_t1(
                q_t, k_t, qkv_row,
                pcache._exact_k, pcache._exact_v, pcache._exact_lw,
                pcache._l1_kv if num_l1 > 0 else None,
                pcache._l1_meta if num_l1 > 0 else None,
                pcache._l2_k if num_l2 > 0 else None,
                pcache._l2_v if num_l2 > 0 else None,
                pcache._l2_lw if num_l2 > 0 else None,
                open_g_mask, out_row,
                nqh, nkvh, head_dim, pcache.exact_cap, wpos,
                num_l1, pcache._cap_l1, pcache.cfg.l1_atoms, num_l2, pcache._cap_l2, pcache.cfg.l2_atoms,
                pcache.cfg.l2_group_blocks, tail_l1_start, q_out, k_out, scaling,
            )
        _hip_photon_update_stats(pcache, k_open, tail_l1_start)

    def _run_hc(self, h_in: torch.Tensor, hc_tuple: tuple, already_normed: bool = False) -> None:
        norm_w, di_q4, di_a, di_b, d_out, up_q4, up_a, up_b, eps, inv_hc = hc_tuple
        hip = self.hip
        if not already_normed:
            hip.launch_hc_group_rmsnorm(h_in, norm_w, self.ws_hc_norm, self.hc_count, self.H, eps)
        if di_q4 and up_q4:
            di_out_f = int(di_a.shape[0])
            if self.hc_H >= 4096 and di_out_f <= 512:
                hip.launch_quantize_bf16_g32(
                    self.ws_hc_norm, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 1, self.hc_H
                )
                hip.launch_hc_q4_down_silu_inj_t1_pq(
                    di_a, di_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    self.ws_hc_da, self.ws_hc_inj, di_out_f, self.hc_H, d_out, self.hc_count, inv_hc, has_inj=1,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t1(
                    di_a, di_b, self.ws_hc_norm, self.ws_hc_da, self.ws_hc_inj, d_out, self.hc_count, inv_hc, has_inj=1
                )
            hip.launch_hc_q4_up_sigmoid_mix_t1(
                up_a, up_b, self.ws_hc_da, self.ws_hc_norm, self.ws_hc_mix, self.hc_count, self.H, d_out
            )
        else:
            self._gemv(di_q4, di_a, di_b, self.ws_hc_norm, self.ws_hc_di)
            hip.launch_hc_silu_inj(self.ws_hc_di, self.ws_hc_da, self.ws_hc_inj, 1, d_out, self.hc_count, inv_hc)
            self._gemv(up_q4, up_a, up_b, self.ws_hc_da, self.ws_hc_up)
            hip.launch_hc_sigmoid_mix(self.ws_hc_up, self.ws_hc_norm, self.ws_hc_mix, 1, self.hc_count, self.H)

    def _run_ple_step_t1(self, lay: dict, past_cache, pos_idx: int, tok_id_int: int, ple_pending) -> Any:
        hip = self.hip
        ple_fast = lay["ple_fast"]
        (
            _pl_idx, ple_is_q4, ple_kv_a, ple_kv_b,
            nk_p1, nq_p1, nc_p1, pcw,
            ple_state_len, ple_ksz, ple_dil, ple_eps,
            _ns, _cl, _hpn, _eos,
            _m, _vs, _vo, ne_emb, has_lookup_fn,
            _ed, ng_hdim,
        ) = ple_fast
        if ple_pending is not None:
            ple_conv_state = ple_pending[1]
            ne_emb.finish_lookup_into_bf16(ple_pending[2], self.ws_ple_emb_pin)
            ple_pending = None
        else:
            prep = self._prepare_ple_ng_ids(ple_fast, past_cache, pos_idx, tok_id_int)
            if prep is None:
                return None
            ple_conv_state, ng_ids = prep
            if has_lookup_fn:
                ne_emb.lookup_ids_into_bf16(ng_ids, self.ws_ple_emb_pin)
            else:
                self.ws_ple_emb_pin.view(-1, ng_hdim).copy_(ne_emb.weight[ng_ids])
        self.ws_ple_emb_gpu.copy_(self.ws_ple_emb_pin, non_blocking=True)
        self._gemv(ple_is_q4, ple_kv_a, ple_kv_b, self.ws_ple_emb_gpu, self.ws_ple_kv)
        hip.launch_ple_gate_conv_add_t1(
            self.ws_ple_kv, self.ws_h0, nk_p1, nq_p1, nc_p1, ple_conv_state, pcw,
            self.hc_count, self.H, ple_state_len, ple_ksz, ple_dil, ple_eps,
        )
        return ple_pending

    @torch.inference_mode()
    def step(self, input_ids: torch.Tensor, past_cache, pos_idx: int, tok_id_int: Optional[int] = None) -> torch.Tensor:
        """
        T == 1 の 1 トークン生成ステップをゼロアロケーション・40層ダイレクト HIP で実行し、
        logits (1, vocab_size) を返す (past_cache / Hopfield cache は in-place 更新)。
        """
        hip = self.hip
        H = self.H
        hc_c = self.hc_count

        # 1. Token embedding -> repeat into 4-stream ws_h0 (1, 8192) (zero GPU->CPU sync when tok_id_int provided!)
        if tok_id_int is not None and self._cpu_emb_weight is not None and self._emb_pin is not None:
            self._emb_pin[0].copy_(self._cpu_emb_weight[tok_id_int])
            self._emb_gpu.copy_(self._emb_pin, non_blocking=True)
            emb = self._emb_gpu
        else:
            emb = self.embed_tokens(input_ids).view(1, H)
        h_cur = self.ws_h0
        h_nxt = self.ws_h1
        h_cur.view(1, hc_c, H).copy_(emb.unsqueeze(1))

        # 2. O(1) RoPE cos/sin slice
        if pos_idx < self.max_pos_cache:
            cos = self._cos_tbl[:, pos_idx : pos_idx + 1, :]
            sin = self._sin_tbl[:, pos_idx : pos_idx + 1, :]
            cos0_ptr = cos[0].data_ptr()
            sin0_ptr = sin[0].data_ptr()
        else:
            pos_t = torch.full((3, 1, 1), pos_idx, device=self.device, dtype=torch.long)
            cos, sin = self.lm.rotary_emb(emb.unsqueeze(0), pos_t)
            cos0_c = cos[0].contiguous()
            sin0_c = sin[0].contiguous()
            cos0_ptr = cos0_c.data_ptr()
            sin0_ptr = sin0_c.data_ptr()

        # 2b. Start Layer 1+ PLE SSD prefetch BEFORE Layer 0 GPU work to overlap NVMe latency!
        ple_pending = None
        if self._ple_prefetch_fast is not None and self._ple_prefetch_emb is not None and tok_id_int is not None:
            prep = self._prepare_ple_ng_ids(self._ple_prefetch_fast, past_cache, pos_idx, tok_id_int)
            if prep is not None:
                ple_conv_state_p, ng_ids_p = prep
                ple_pending = (self._ple_prefetch_li, ple_conv_state_p, self._ple_prefetch_emb.start_lookup_ids(ng_ids_p))

        # 2c. C99 Native HIP Dispatcher fast path (when all 10 Attention caches fit ring buffer without flush)
        if (
            self._c_disp is not None
            and past_cache is not None
            and tok_id_int is not None
            and (self._ple_prefetch_fast is None or ple_pending is not None)
            and all(
                _hip_photon_can_use(pc, hd)
                and pc._active_snapshot is None
                and pc.sink_len == pc.cfg.sink_tokens
                and (pc.recent_len + 1) < pc.recent_cap
                for (pc, hd) in self._attn_pcaches
            )
        ):
            self._c_disp.prepare_dynamic(self, past_cache, 1, update_gdn_count=True)
            stream_ptr = int(torch.cuda.current_stream().cuda_stream)
            run_start = 0
            normed_ready_c = 0
            for ple_li in self._ple_layer_indices:
                if ple_li > run_start:
                    self._c_disp.dispatch(stream_ptr, cos0_ptr, sin0_ptr, run_start, ple_li, 1, normed_ready_c, 0)
                pend_arg = ple_pending if (ple_pending is not None and ple_pending[0] == ple_li) else None
                ple_pending = self._run_ple_step_t1(self._layers[ple_li], past_cache, pos_idx, tok_id_int, pend_arg)
                normed_ready_c = 0
                run_start = ple_li
            self._c_disp.dispatch(stream_ptr, cos0_ptr, sin0_ptr, run_start, len(self._layers), 1, normed_ready_c, 1)
            return self.ws_logits

        # 3. Direct 40-layer loop (zero nn.Module.__call__, zero torch.empty!)
        has_layers_pc = (past_cache is not None) and hasattr(past_cache, "layers")
        if has_layers_pc and self._gdn_layer_indices:
            self._defer_gdn_len(past_cache, 1)
        normed_ready = False
        for li, lay in enumerate(self._layers):
            ple_fast = lay["ple_fast"]
            if ple_fast is not None and tok_id_int is not None:
                (
                    _pl_idx, ple_is_q4, ple_kv_a, ple_kv_b,
                    nk_p1, nq_p1, nc_p1, pcw,
                    ple_state_len, ple_ksz, ple_dil, ple_eps,
                    _ns, _cl, _hpn, _eos,
                    _m, _vs, _vo, ne_emb, has_lookup_fn,
                    _ed, ng_hdim,
                ) = ple_fast
                if ple_pending is not None and ple_pending[0] == li:
                    ple_conv_state = ple_pending[1]
                    ne_emb.finish_lookup_into_bf16(ple_pending[2], self.ws_ple_emb_pin)
                    ple_pending = None
                    self.ws_ple_emb_gpu.copy_(self.ws_ple_emb_pin, non_blocking=True)
                    self._gemv(ple_is_q4, ple_kv_a, ple_kv_b, self.ws_ple_emb_gpu, self.ws_ple_kv)
                    hip.launch_ple_gate_conv_add_t1(
                        self.ws_ple_kv, h_cur, nk_p1, nq_p1, nc_p1, ple_conv_state, pcw,
                        hc_c, H, ple_state_len, ple_ksz, ple_dil, ple_eps,
                    )
                    normed_ready = False
                else:
                    prep = self._prepare_ple_ng_ids(ple_fast, past_cache, pos_idx, tok_id_int)
                    if prep is not None:
                        ple_conv_state, ng_ids = prep
                        if has_lookup_fn:
                            ne_emb.lookup_ids_into_bf16(ng_ids, self.ws_ple_emb_pin)
                        else:
                            self.ws_ple_emb_pin.view(-1, ng_hdim).copy_(ne_emb.weight[ng_ids])
                        self.ws_ple_emb_gpu.copy_(self.ws_ple_emb_pin, non_blocking=True)
                        self._gemv(ple_is_q4, ple_kv_a, ple_kv_b, self.ws_ple_emb_gpu, self.ws_ple_kv)
                        hip.launch_ple_gate_conv_add_t1(
                            self.ws_ple_kv, h_cur, nk_p1, nq_p1, nc_p1, ple_conv_state, pcw,
                            hc_c, H, ple_state_len, ple_ksz, ple_dil, ple_eps,
                        )
                        normed_ready = False
                    else:
                        h_cur.add_(lay["ple"](h_cur.unsqueeze(0), input_ids, past_cache, conv_mask=None).view(1, -1))
                        normed_ready = False
            elif lay["ple"] is not None:
                h_cur.add_(lay["ple"](h_cur.unsqueeze(0), input_ids, past_cache, conv_mask=None).view(1, -1))
                normed_ready = False

            # 3a. Attention / GDN HyperConnection + Block
            self._run_hc(h_cur, lay["ahc"], already_normed=normed_ready)

            if lay["is_lin"]:
                (
                    l_idx, gin_q4, gin_a, gin_b, splits, conv_w, conv_b, apply_silu,
                    A_log, dt_bias, norm_w, norm_eps, use_sig, gou_q4, gou_a, gou_b,
                    k_heads, v_heads, k_dim, v_dim, can_fuse_cr, z_off, b_off, a_off,
                ) = lay["gdn"]
                self._gemv(gin_q4, gin_a, gin_b, self.ws_hc_mix, self.ws_gdn_in)
                conv_state = past_cache.get_conv_state(l_idx, state_idx=0)
                if not has_layers_pc:
                    past_cache.increase_count(l_idx, 0)
                rec_state = past_cache.get_recurrent_state(l_idx, state_idx=0)
                if can_fuse_cr and conv_state is not None:
                    if k_dim == 128 and v_dim == 128 and self._ws_gdn_qk is not None:
                        hip.launch_gdn_reg32(
                            self.ws_gdn_in, conv_state, None, conv_w, conv_b, self._ws_gdn_qk,
                            A_log, dt_bias, norm_w, rec_state, None, self.ws_gdn_core,
                            1, k_heads, v_heads, conv_state.shape[2], conv_w.shape[1], apply_silu,
                            z_off, b_off, a_off, norm_eps, use_sig,
                        )
                    else:
                        hip.launch_gdn_conv1d_recurrence_gated_norm_t1(
                            self.ws_gdn_in, conv_state, conv_w, conv_b,
                            A_log, dt_bias, norm_w, rec_state, self.ws_gdn_core,
                            k_heads, v_heads, k_dim, v_dim,
                            conv_state.shape[2], conv_w.shape[1], apply_silu,
                            z_off, b_off, a_off, norm_eps, use_sig,
                        )
                else:
                    qkv_raw, z_out, b_raw, a_raw = self.ws_gdn_in.split(splits, dim=-1)
                    hip.launch_gdn_conv1d_t1(
                        conv_state, qkv_raw.contiguous().unsqueeze(0), conv_w, conv_b, self.ws_gdn_qkv.unsqueeze(0), apply_silu
                    )
                    hip.launch_gdn_recurrence_gated_norm(
                        self.ws_gdn_qkv, z_out.contiguous(), b_raw.contiguous(), a_raw.contiguous(),
                        A_log, dt_bias, norm_w, rec_state, None, self.ws_gdn_core,
                        1, k_heads, v_heads, k_dim, v_dim, norm_eps, use_sigmoid_gate=use_sig,
                    )
                self._gemv(gou_q4, gou_a, gou_b, self.ws_gdn_core, self.ws_blk_out)
            else:
                (
                    qkv_q4, qkv_a, qkv_b, q_out, k_out, v_out, head_dim, nqh, nkvh, scaling,
                    q_nw_p1, k_nw_p1, qk_eps, ao_q4, ao_a, ao_b, pcache,
                ) = lay["attn"]
                self._gemv(qkv_q4, qkv_a, qkv_b, self.ws_hc_mix, self.ws_attn_qkv)
                hip.launch_attn_rmsnorm_rope_t1(
                    self.ws_attn_qkv, q_nw_p1, k_nw_p1, cos, sin, self.ws_q_rot, self.ws_k_rot,
                    nqh, nkvh, head_dim, self._rotary_dim, qk_eps,
                )
                if _hip_photon_can_use(pcache, head_dim) and pcache._active_snapshot is None:
                    sink_t = pcache.cfg.sink_tokens
                    cap = pcache.recent_cap
                    if pcache.sink_len == sink_t and (pcache.recent_len + 1) < cap:
                        wpos = sink_t + ((pcache.recent_head + pcache.recent_len) % cap)
                        pcache.total_tokens_seen += 1
                        pcache.recent_len += 1
                    else:
                        v_s = self.ws_attn_qkv[0, q_out + k_out :].view(nkvh, 1, head_dim)
                        pcache.append(self.ws_k_rot, v_s)
                        wpos = -1

                    self._launch_photon_hip_step(
                        pcache, self.ws_q_rot, self.ws_k_rot, self.ws_attn_qkv, self.ws_attn_gated,
                        wpos, nqh, nkvh, head_dim, q_out, k_out, scaling,
                    )
                else:
                    v_s = self.ws_attn_qkv[0, q_out + k_out :].view(nkvh, 1, head_dim)
                    pcache.append(self.ws_k_rot, v_s)
                    out_h = pcache.top_down_readout(self.ws_q_rot, scaling=scaling)
                    hip.launch_attn_out_sigmoid_gate_t1(out_h, self.ws_attn_qkv, self.ws_attn_gated, nqh, head_dim)
                self._gemv(ao_q4, ao_a, ao_b, self.ws_attn_gated, self.ws_blk_out)

            # Residual inject 1 + fused MLP Group RMSNorm (1 kernel instead of 2!)
            mhc = lay["mhc"]
            hip.launch_hc_residual_inject_rmsnorm_t1(
                h_cur, self.ws_blk_out, self.ws_hc_inj, mhc[0], h_nxt, self.ws_hc_norm, hc_c, H, mhc[8]
            )

            # 3b. MLP HyperConnection (ws_hc_norm already holds mhc RMSNorm!)
            self._run_hc(h_nxt, mhc, already_normed=True)
            (
                rw_is_i8, rw_a, rw_b, n_exp, top_k, norm_topk,
                sgu_q4, sgu_a, sgu_b, sdn_q4, sdn_a, sdn_b, se_i,
                exps, is_q3_res, is_q3_strata,
            ) = lay["mlp"]

            # Fused router + shared_expert_gate
            if rw_is_i8:
                hip.launch_int8_gemv(rw_a, rw_b, self.ws_hc_mix, self.ws_router)
            else:
                hip.launch_bf16_gemv(rw_a, self.ws_hc_mix, self.ws_router)
            topk_i32 = self.ws_topk_i[:top_k]
            topk_w32 = self.ws_topk_w[:top_k]
            hip.launch_router_topk_se_gate(self.ws_router, topk_i32, topk_w32, self.ws_se_gate, n_exp, top_k, norm_topk)

            # Shared expert (zero-alloc; Q4 mode fuses gate_up + silu_mul in single kernel!)
            if sgu_q4:
                hip.launch_q4_gate_up_silu_t1(sgu_a, sgu_b, self.ws_hc_mix, self.ws_se_act, se_i, H)
            else:
                self._gemv(False, sgu_a, sgu_b, self.ws_hc_mix, self.ws_se_gu)
                hip.launch_silu_mul(self.ws_se_gu, self.ws_se_act, 1, se_i)
            self._gemv(sdn_q4, sdn_a, sdn_b, self.ws_se_act, self.ws_se_out)

            # Routed MoE Experts
            if is_q3_res:
                hip.launch_moe_q3(
                    exps._gu_qw_ptrs, exps._gu_sm_ptrs, exps._dn_qw_ptrs, exps._dn_sm_ptrs,
                    topk_i32, topk_w32,
                    self.ws_hc_mix, self.ws_moe_act[:top_k], self.ws_moe_out,
                    1, top_k, H, exps.intermediate_dim,
                )
            elif is_q3_strata:
                self._pin_topk_i[:top_k].copy_(topk_i32)
                slot_i32 = exps._fetch_slots_i32(self._pin_topk_i[:top_k].tolist())
                hip.launch_moe_q3(
                    exps._gu_qw_ptrs, exps._gu_sm_ptrs, exps._dn_qw_ptrs, exps._dn_sm_ptrs,
                    slot_i32, topk_w32,
                    self.ws_hc_mix, self.ws_moe_act[:top_k], self.ws_moe_out,
                    1, top_k, H, exps.intermediate_dim,
                )
            else:
                self.ws_moe_out.copy_(exps(self.ws_hc_mix, topk_i32.long().unsqueeze(0), topk_w32.to(torch.bfloat16).unsqueeze(0)))

            # Fused (moe_out + se_out * se_gate) + Residual inject 2 (+ next RMSNorm when eligible!)
            next_nw, next_eps = lay["next_norm"]
            if next_nw is not None:
                hip.launch_hc_residual_inject_moe_rmsnorm_t1(
                    h_nxt, self.ws_moe_out, self.ws_se_out, self.ws_se_gate, self.ws_hc_inj,
                    next_nw, h_cur, self.ws_hc_norm, hc_c, H, next_eps,
                )
                normed_ready = True
            else:
                hip.launch_hc_residual_inject_moe(h_nxt, self.ws_moe_out, self.ws_se_out, self.ws_se_gate, self.ws_hc_inj, h_cur, hc_c, H)
                normed_ready = False

        # 4. Final hyper_connection_mixer (no inject) + lm_head (Q4 or INT8 sudot4)
        fn_w, fdi_q4, fdi_a, fdi_b, f_d_out, fup_q4, fup_a, fup_b, f_eps, f_inv = self._final_hc
        if not normed_ready:
            hip.launch_hc_group_rmsnorm(h_cur, fn_w, self.ws_hc_norm, hc_c, H, f_eps)
        if fdi_q4 and fup_q4:
            if self.hc_H >= 4096 and f_d_out <= 512:
                hip.launch_quantize_bf16_g32(
                    self.ws_hc_norm, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 1, self.hc_H
                )
                hip.launch_hc_q4_down_silu_inj_t1_pq(
                    fdi_a, fdi_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    self.ws_hc_da, None, f_d_out, self.hc_H, f_d_out, hc_c, f_inv, has_inj=0,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t1(
                    fdi_a, fdi_b, self.ws_hc_norm, self.ws_hc_da, None, f_d_out, hc_c, f_inv, has_inj=0
                )
            hip.launch_hc_q4_up_sigmoid_mix_t1(
                fup_a, fup_b, self.ws_hc_da, self.ws_hc_norm, self.ws_hc_mix, hc_c, H, f_d_out
            )
        else:
            self._gemv(fdi_q4, fdi_a, fdi_b, self.ws_hc_norm, self.ws_fhc_di)
            self.ws_hc_da.copy_(F.silu(self.ws_fhc_di * f_inv))
            self._gemv(fup_q4, fup_a, fup_b, self.ws_hc_da, self.ws_hc_mix) if fup_q4 else (
                self._gemv(False, fup_a, fup_b, self.ws_hc_da, self.ws_hc_up),
                hip.launch_hc_sigmoid_mix(self.ws_hc_up, self.ws_hc_norm, self.ws_hc_mix, 1, hc_c, H),
            )
        if self.lm_is_q4:
            hip.launch_quantize_bf16_g32(self.ws_hc_mix, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 1, H)
            hip.launch_q4_gemv_pq(
                self.lm_head.qw, self.lm_head.sm, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, self.ws_logits, 1, H
            )
        else:
            hip.launch_int8_gemv(self.lm_head.w_int8, self.lm_head.row_scale, self.ws_hc_mix, self.ws_logits)
        return self.ws_logits

    def _ensure_rollback_buffers(self, need_saves: int, past_cache) -> None:
        if need_saves <= 0 or (self._rollback_save_slots >= need_saves and self._gdn_rec_save is not None):
            return
        if self._gdn_rec_save is None:
            self._gdn_rec_save = [[] for _ in self._gdn_layer_indices]
            self._gdn_conv_save = [[] for _ in self._gdn_layer_indices]
        assert self._gdn_conv_save is not None
        while self._rollback_save_slots < need_saves:
            for gi, l_idx in enumerate(self._gdn_layer_indices):
                rs = past_cache.get_recurrent_state(l_idx, state_idx=0)
                cs = past_cache.get_conv_state(l_idx, state_idx=0)
                self._gdn_rec_save[gi].append(torch.empty_like(rs) if rs is not None else torch.empty(0, device=self.device))
                self._gdn_conv_save[gi].append(torch.empty_like(cs) if cs is not None else torch.empty(0, device=self.device))
            if self._ple_prefetch_fast is not None:
                ple_cs = past_cache.get_conv_state(self._ple_prefetch_fast[0], state_idx=1)
                if ple_cs is not None:
                    if self._ple_conv_save is None:
                        self._ple_conv_save = []
                    self._ple_conv_save.append(torch.empty_like(ple_cs))
            self._rollback_save_slots += 1

    def _prepare_ple_ng_ids_multi(
        self, ple_fast: tuple, past_cache, pos_idx: int, tok_ids: Sequence[int]
    ) -> Optional[Tuple[torch.Tensor, List[int], List[List[int]]]]:
        if past_cache is None:
            return None
        ple_l_idx = ple_fast[0]
        ple_state_len = ple_fast[8]
        ple_conv_state = past_cache.get_conv_state(ple_l_idx, state_idx=1)
        ple_ctx_state = past_cache.get_conv_state(ple_l_idx, state_idx=2)
        if ple_conv_state is None or ple_ctx_state is None or ple_conv_state.shape[-1] != ple_state_len:
            return None

        ng_sz, ctx_len, h_per_ng, eos_id = ple_fast[12], ple_fast[13], ple_fast[14], ple_fast[15]
        mults, vsizes, voffs = ple_fast[16], ple_fast[17], ple_fast[18]
        if id(past_cache) != self._ple_ctx_cache_id or pos_idx != self._ple_ctx_pos + 1 or self._ple_ctx is None:
            self._ple_ctx = [int(v) for v in ple_ctx_state[0].tolist()]

        p_ctx = self._ple_ctx
        all_ng_ids: List[int] = []
        ctx_saves: List[List[int]] = []
        for tid_val in tok_ids:
            t_int = int(tid_val)
            stoks = [t_int]
            blocked = False
            for j in range(1, ng_sz):
                pt = p_ctx[ctx_len - j]
                if pt == eos_id:
                    blocked = True
                stoks.append(eos_id if blocked else pt)
            p_ctx = p_ctx[1:] + [t_int]
            ctx_saves.append(p_ctx)

            mixed = (stoks[0] * mults[0]) & 0xFFFFFFFFFFFFFFFF
            for ng_i in range(2, ng_sz + 1):
                mixed ^= (stoks[ng_i - 1] * mults[ng_i - 1]) & 0xFFFFFFFFFFFFFFFF
                s_val = (mixed - 0x10000000000000000) if (mixed & 0x8000000000000000) else mixed
                h_start = (ng_i - 2) * h_per_ng
                for hi in range(h_start, h_start + h_per_ng):
                    all_ng_ids.append((s_val % vsizes[hi]) + voffs[hi])

        self._ple_ctx = p_ctx
        self._ple_ctx_pos = pos_idx + len(tok_ids) - 1
        self._ple_ctx_cache_id = id(past_cache)
        self._ple_ctx_saves = ctx_saves
        self._ple_verify_pos = pos_idx
        self._ple_verify_cache_id = id(past_cache)
        self._ple_verify_lidx = ple_l_idx
        self._ple_verify_statelen = ple_state_len
        for ci, cv in enumerate(p_ctx):
            self.ws_ple_ctx_pin[0, ci] = cv
        ple_ctx_state.copy_(self.ws_ple_ctx_pin, non_blocking=True)
        return ple_conv_state, all_ng_ids, ctx_saves

    def _run_hc_multi(self, h_in: torch.Tensor, hc_tuple: tuple, T: int, already_normed: bool = False) -> None:
        norm_w, di_q4, di_a, di_b, d_out, up_q4, up_a, up_b, eps, inv_hc = hc_tuple
        hip = self.hip
        norm_v = self._ws_hc_norm_buf[:T]
        da_v = self._ws_hc_da_buf[:T]
        inj_v = self._ws_hc_inj_buf[:T]
        mix_v = self._ws_hc_mix_buf[:T]
        if not already_normed:
            hip.launch_hc_group_rmsnorm(h_in, norm_w, norm_v, self.hc_count, self.H, eps)
        if T == 2 and di_q4 and up_q4:
            di_out_f = int(di_a.shape[0])
            if self.hc_H >= 4096 and di_out_f <= 512:
                hip.launch_quantize_bf16_g32(norm_v, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 2, self.hc_H)
                hip.launch_hc_q4_down_silu_inj_t2_pq(
                    di_a, di_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    da_v, inj_v, di_out_f, self.hc_H, d_out, self.hc_count, inv_hc, has_inj=1,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t2(
                    di_a, di_b, norm_v, da_v, inj_v, d_out, self.hc_count, inv_hc, has_inj=1
                )
            hip.launch_hc_q4_up_sigmoid_mix_t2(
                up_a, up_b, da_v, norm_v, mix_v, self.hc_count, self.H, d_out
            )
        elif T == 1 and di_q4 and up_q4:
            di_out_f = int(di_a.shape[0])
            if self.hc_H >= 4096 and di_out_f <= 512:
                hip.launch_quantize_bf16_g32(norm_v, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 1, self.hc_H)
                hip.launch_hc_q4_down_silu_inj_t1_pq(
                    di_a, di_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    da_v, inj_v, di_out_f, self.hc_H, d_out, self.hc_count, inv_hc, has_inj=1,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t1(
                    di_a, di_b, norm_v, da_v, inj_v, d_out, self.hc_count, inv_hc, has_inj=1
                )
            hip.launch_hc_q4_up_sigmoid_mix_t1(
                up_a, up_b, da_v, norm_v, mix_v, self.hc_count, self.H, d_out
            )
        else:
            di_v = self._ws_hc_di_buf[:T]
            up_v = self._ws_hc_up_buf[:T]
            self._gemv(di_q4, di_a, di_b, norm_v, di_v)
            hip.launch_hc_silu_inj(di_v, da_v, inj_v, T, d_out, self.hc_count, inv_hc)
            self._gemv(up_q4, up_a, up_b, da_v, up_v)
            hip.launch_hc_sigmoid_mix(up_v, norm_v, mix_v, T, self.hc_count, self.H)

    def _run_ple_step_multi(self, lay: dict, past_cache, pos_idx: int, tok_ids: Sequence[int], ple_pending) -> Any:
        hip = self.hip
        T = len(tok_ids)
        ple_fast = lay["ple_fast"]
        (
            _pl_idx, ple_is_q4, ple_kv_a, ple_kv_b,
            nk_p1, nq_p1, nc_p1, pcw,
            ple_state_len, ple_ksz, ple_dil, ple_eps,
            _ns, _cl, _hpn, _eos,
            _m, _vs, _vo, ne_emb, has_lookup_fn,
            _ed, ng_hdim,
        ) = ple_fast
        ple_conv_state = None
        if ple_pending is not None:
            ple_conv_state = ple_pending[1]
            ne_emb.finish_lookup_into_bf16(ple_pending[2], self.ws_ple_emb_pin_multi[:T])
            ple_pending = None
        else:
            prep = self._prepare_ple_ng_ids_multi(ple_fast, past_cache, pos_idx, tok_ids)
            if prep is not None:
                ple_conv_state, all_ng_ids, _ = prep
                if has_lookup_fn:
                    ne_emb.lookup_ids_into_bf16(all_ng_ids, self.ws_ple_emb_pin_multi[:T])
                else:
                    self.ws_ple_emb_pin_multi[:T].view(-1, ng_hdim).copy_(ne_emb.weight[all_ng_ids])
        if ple_conv_state is not None:
            h_cur = self._ws_h0_buf[:T]
            self.ws_ple_emb_gpu_multi[:T].copy_(self.ws_ple_emb_pin_multi[:T], non_blocking=True)
            self._gemv(ple_is_q4, ple_kv_a, ple_kv_b, self.ws_ple_emb_gpu_multi[:T], self.ws_ple_kv_multi[:T])
            for ti in range(T):
                hip.launch_ple_gate_conv_add_t1(
                    self.ws_ple_kv_multi[ti : ti + 1], h_cur[ti : ti + 1], nk_p1, nq_p1, nc_p1,
                    ple_conv_state, pcw, self.hc_count, self.H, ple_state_len, ple_ksz, ple_dil, ple_eps,
                )
                if ti < T - 1 and self._ple_conv_save is not None:
                    self._ple_conv_save[ti].copy_(ple_conv_state)
        return ple_pending

    @torch.inference_mode()
    def step_multi(
        self, tok_ids: Sequence[int], past_cache, pos_idx: int, return_h4: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        T = 1..3 の投機検証ステップをゼロアロケーション・40層ダイレクト HIP で実行する。
        t = 0..T-2 の GDN conv/rec 状態および PLE conv/ctx 状態を退避し、O(1) ロールバックに備える。
        """
        T = len(tok_ids)
        if T == 1 and not return_h4:
            t_in = torch.tensor([[int(tok_ids[0])]], device=self.device, dtype=torch.long)
            return self.step(t_in, past_cache, pos_idx, tok_id_int=int(tok_ids[0])), None
        assert 1 <= T <= self.max_verify_t, f"T={T} exceeds max_verify_t={self.max_verify_t}"

        hip = self.hip
        H = self.H
        hc_c = self.hc_count
        if T > 1:
            self._ensure_rollback_buffers(T - 1, past_cache)

        # 1. Embeddings for T tokens -> 4-stream ws_h0 (T, 8192)
        if self._cpu_emb_weight is not None and self._emb_pin_multi is not None:
            for ti, tid_val in enumerate(tok_ids):
                self._emb_pin_multi[ti].copy_(self._cpu_emb_weight[int(tid_val)])
            self._emb_gpu_multi[:T].copy_(self._emb_pin_multi[:T], non_blocking=True)
            emb = self._emb_gpu_multi[:T]
        else:
            t_tensor = torch.tensor([list(tok_ids)], device=self.device, dtype=torch.long)
            emb = self.embed_tokens(t_tensor).view(T, H)

        h_cur = self._ws_h0_buf[:T]
        h_nxt = self._ws_h1_buf[:T]
        h_cur.view(T, hc_c, H).copy_(emb.unsqueeze(1))

        # 2. RoPE cos/sin for positions pos_idx..pos_idx+T-1
        if pos_idx + T <= self.max_pos_cache:
            cos_rows = self._cos_tbl[0, pos_idx : pos_idx + T, :].contiguous()
            sin_rows = self._sin_tbl[0, pos_idx : pos_idx + T, :].contiguous()
        else:
            pos_t = torch.arange(pos_idx, pos_idx + T, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
            cos_r, sin_r = self.lm.rotary_emb(emb.unsqueeze(0), pos_t)
            cos_rows = cos_r[0].contiguous()
            sin_rows = sin_r[0].contiguous()

        # 2b. Start Layer 1+ PLE Async QD=16 Batch Prefetch BEFORE Layer 0!
        ple_pending = None
        if self._ple_prefetch_fast is not None and self._ple_prefetch_emb is not None:
            prep = self._prepare_ple_ng_ids_multi(self._ple_prefetch_fast, past_cache, pos_idx, tok_ids)
            if prep is not None:
                ple_conv_state_p, all_ng_ids_p, _ = prep
                ple_pending = (self._ple_prefetch_li, ple_conv_state_p, self._ple_prefetch_emb.start_lookup_ids(all_ng_ids_p))

        # 2c. C99 Native HIP Dispatcher fast path for T == 2 verify (or T == 1 with return_h4)
        if (
            T in (1, 2)
            and self._c_disp is not None
            and past_cache is not None
            and (self._ple_prefetch_fast is None or ple_pending is not None)
            and all(
                _hip_photon_can_use(pc, hd)
                and pc.sink_len == pc.cfg.sink_tokens
                and (pc.recent_len + T) < pc.recent_cap
                for (pc, hd) in self._attn_pcaches
            )
        ):
            self._c_disp.prepare_dynamic(self, past_cache, T, update_gdn_count=False)
            stream_ptr = int(torch.cuda.current_stream().cuda_stream)
            cos_ptr = cos_rows.data_ptr()
            sin_ptr = sin_rows.data_ptr()
            run_start = 0
            normed_ready_c = 0
            for ple_li in self._ple_layer_indices:
                if ple_li > run_start:
                    self._c_disp.dispatch(stream_ptr, cos_ptr, sin_ptr, run_start, ple_li, T, normed_ready_c, 0)
                pend_arg = ple_pending if (ple_pending is not None and ple_pending[0] == ple_li) else None
                ple_pending = self._run_ple_step_multi(self._layers[ple_li], past_cache, pos_idx, tok_ids, pend_arg)
                normed_ready_c = 0
                run_start = ple_li
            self._c_disp.dispatch(stream_ptr, cos_ptr, sin_ptr, run_start, len(self._layers), T, normed_ready_c, 1)
            if return_h4:
                self.ws_h4_out[:T].copy_(h_cur)
            return self._ws_logits_buf[:T], (self.ws_h4_out[:T] if return_h4 else None)

        normed_ready = False
        gdn_save_i = 0
        inj_v = self._ws_hc_inj_buf[:T]
        mix_v = self._ws_hc_mix_buf[:T]
        norm_v = self._ws_hc_norm_buf[:T]
        blk_v = self._ws_blk_out_buf[:T]
        se_gate_v = self._ws_se_gate_buf[:T]
        se_out_v = self._ws_se_out_buf[:T]
        moe_out_v = self._ws_moe_out_buf[:T]

        for li, lay in enumerate(self._layers):
            ple_fast = lay["ple_fast"]
            if ple_fast is not None:
                (
                    _pl_idx, ple_is_q4, ple_kv_a, ple_kv_b,
                    nk_p1, nq_p1, nc_p1, pcw,
                    ple_state_len, ple_ksz, ple_dil, ple_eps,
                    _ns, _cl, _hpn, _eos,
                    _m, _vs, _vo, ne_emb, has_lookup_fn,
                    _ed, ng_hdim,
                ) = ple_fast
                ple_conv_state = None
                if ple_pending is not None and ple_pending[0] == li:
                    ple_conv_state = ple_pending[1]
                    ne_emb.finish_lookup_into_bf16(ple_pending[2], self.ws_ple_emb_pin_multi[:T])
                    ple_pending = None
                else:
                    prep = self._prepare_ple_ng_ids_multi(ple_fast, past_cache, pos_idx, tok_ids)
                    if prep is not None:
                        ple_conv_state, all_ng_ids, _ = prep
                        if has_lookup_fn:
                            ne_emb.lookup_ids_into_bf16(all_ng_ids, self.ws_ple_emb_pin_multi[:T])
                        else:
                            self.ws_ple_emb_pin_multi[:T].view(-1, ng_hdim).copy_(ne_emb.weight[all_ng_ids])

                if ple_conv_state is not None:
                    self.ws_ple_emb_gpu_multi[:T].copy_(self.ws_ple_emb_pin_multi[:T], non_blocking=True)
                    self._gemv(ple_is_q4, ple_kv_a, ple_kv_b, self.ws_ple_emb_gpu_multi[:T], self.ws_ple_kv_multi[:T])
                    for ti in range(T):
                        hip.launch_ple_gate_conv_add_t1(
                            self.ws_ple_kv_multi[ti : ti + 1], h_cur[ti : ti + 1], nk_p1, nq_p1, nc_p1,
                            ple_conv_state, pcw, hc_c, H, ple_state_len, ple_ksz, ple_dil, ple_eps,
                        )
                        if ti < T - 1 and self._ple_conv_save is not None:
                            self._ple_conv_save[ti].copy_(ple_conv_state)
                    normed_ready = False
                else:
                    t_tensor = torch.tensor([list(tok_ids)], device=self.device, dtype=torch.long)
                    h_cur.add_(lay["ple"](h_cur.unsqueeze(0), t_tensor, past_cache, conv_mask=None).view(T, -1))
                    normed_ready = False
            elif lay["ple"] is not None:
                t_tensor = torch.tensor([list(tok_ids)], device=self.device, dtype=torch.long)
                h_cur.add_(lay["ple"](h_cur.unsqueeze(0), t_tensor, past_cache, conv_mask=None).view(T, -1))
                normed_ready = False

            # 3a. Attention / GDN HyperConnection + Block
            self._run_hc_multi(h_cur, lay["ahc"], T, already_normed=normed_ready)

            if lay["is_lin"]:
                (
                    l_idx, gin_q4, gin_a, gin_b, splits, conv_w, conv_b, apply_silu,
                    A_log, dt_bias, norm_w, norm_eps, use_sig, gou_q4, gou_a, gou_b,
                    k_heads, v_heads, k_dim, v_dim, can_fuse_cr, z_off, b_off, a_off,
                ) = lay["gdn"]
                gdn_in_v = self._ws_gdn_in_buf[:T]
                gdn_core_v = self._ws_gdn_core_buf[:T]
                self._gemv(gin_q4, gin_a, gin_b, mix_v, gdn_in_v)
                conv_state = past_cache.get_conv_state(l_idx, state_idx=0)
                rec_state = past_cache.get_recurrent_state(l_idx, state_idx=0)
                sc0 = self._gdn_conv_save[gdn_save_i][0] if (T >= 2 and self._gdn_conv_save is not None) else None
                sc1 = self._gdn_conv_save[gdn_save_i][1] if (T >= 3 and self._gdn_conv_save is not None) else None
                sr0 = self._gdn_rec_save[gdn_save_i][0] if (T >= 2 and self._gdn_rec_save is not None) else None
                sr1 = self._gdn_rec_save[gdn_save_i][1] if (T >= 3 and self._gdn_rec_save is not None) else None
                if can_fuse_cr and conv_state is not None and rec_state is not None:
                    if T in (1, 2) and k_dim == 128 and v_dim == 128 and self._ws_gdn_qk is not None:
                        hip.launch_gdn_reg32(
                            gdn_in_v, conv_state, (sc0 if T == 2 else None), conv_w, conv_b, self._ws_gdn_qk,
                            A_log, dt_bias, norm_w, rec_state, (sr0 if T == 2 else None), gdn_core_v,
                            T, k_heads, v_heads, conv_state.shape[2], conv_w.shape[1], apply_silu,
                            z_off, b_off, a_off, norm_eps, use_sig,
                        )
                    elif T == 1:
                        hip.launch_gdn_conv1d_recurrence_gated_norm_t1(
                            gdn_in_v, conv_state, conv_w, conv_b, A_log, dt_bias, norm_w, rec_state, gdn_core_v,
                            k_heads, v_heads, k_dim, v_dim, conv_state.shape[2], conv_w.shape[1], apply_silu,
                            z_off, b_off, a_off, norm_eps, use_sig,
                        )
                    else:
                        hip.launch_gdn_conv1d_recurrence_gated_norm_multiT(
                            gdn_in_v, conv_state, sc0, sc1, conv_w, conv_b, A_log, dt_bias, norm_w, rec_state, sr0, sr1, gdn_core_v,
                            T, k_heads, v_heads, k_dim, v_dim, conv_state.shape[2], conv_w.shape[1], apply_silu,
                            z_off, b_off, a_off, norm_eps, use_sig,
                        )
                else:
                    qkv_raw, z_out, b_raw, a_raw = gdn_in_v.split(splits, dim=-1)
                    qkv_cv_v = self._ws_gdn_qkv_buf[:T]
                    for ti in range(T):
                        hip.launch_gdn_conv1d_t1(
                            conv_state, qkv_raw[ti : ti + 1].contiguous().unsqueeze(0), conv_w, conv_b,
                            qkv_cv_v[ti : ti + 1].unsqueeze(0), apply_silu,
                        )
                        if ti == 0 and sc0 is not None:
                            sc0.copy_(conv_state)
                        elif ti == 1 and sc1 is not None:
                            sc1.copy_(conv_state)
                        srec_ti = sr0 if ti == 0 else (sr1 if ti == 1 else None)
                        hip.launch_gdn_recurrence_gated_norm(
                            qkv_cv_v[ti : ti + 1], z_out[ti : ti + 1].contiguous(), b_raw[ti : ti + 1].contiguous(), a_raw[ti : ti + 1].contiguous(),
                            A_log, dt_bias, norm_w, rec_state, srec_ti, gdn_core_v[ti : ti + 1],
                            1, k_heads, v_heads, k_dim, v_dim, norm_eps, use_sigmoid_gate=use_sig,
                        )
                self._gemv(gou_q4, gou_a, gou_b, gdn_core_v, blk_v)
                gdn_save_i += 1
            else:
                (
                    qkv_q4, qkv_a, qkv_b, q_out, k_out, v_out, head_dim, nqh, nkvh, scaling,
                    q_nw_p1, k_nw_p1, qk_eps, ao_q4, ao_a, ao_b, pcache,
                ) = lay["attn"]
                attn_qkv_v = self._ws_attn_qkv_buf[:T]
                attn_gated_v = self.ws_attn_gated_multi[:T]
                self._gemv(qkv_q4, qkv_a, qkv_b, mix_v, attn_qkv_v)
                if T == 1:
                    hip.launch_attn_rmsnorm_rope_t1(
                        attn_qkv_v, q_nw_p1, k_nw_p1, cos_rows, sin_rows,
                        self.ws_q_rot_multi[0], self.ws_k_rot_multi[0],
                        nqh, nkvh, head_dim, self._rotary_dim, qk_eps,
                    )
                else:
                    hip.launch_attn_rmsnorm_rope_multiT(
                        attn_qkv_v, q_nw_p1, k_nw_p1, cos_rows, sin_rows,
                        self.ws_q_rot_multi[:T], self.ws_k_rot_multi[:T],
                        T, nqh, nkvh, head_dim, self._rotary_dim, qk_eps,
                    )

                if _hip_photon_can_use(pcache, head_dim):
                    sink_t = pcache.cfg.sink_tokens
                    cap = pcache.recent_cap
                    no_flush_all = (pcache.sink_len == sink_t and (pcache.recent_len + T) < cap)
                    for ti in range(T):
                        q_t = self.ws_q_rot_multi[ti]
                        k_t = self.ws_k_rot_multi[ti]
                        if no_flush_all:
                            wpos = sink_t + ((pcache.recent_head + pcache.recent_len) % cap)
                            pcache.total_tokens_seen += 1
                            pcache.recent_len += 1
                        else:
                            v_s = attn_qkv_v[ti, q_out + k_out :].view(nkvh, 1, head_dim)
                            pcache.append(k_t.unsqueeze(1), v_s)
                            wpos = -1
                        self._launch_photon_hip_step(
                            pcache, q_t, k_t, attn_qkv_v[ti : ti + 1], attn_gated_v[ti : ti + 1],
                            wpos, nqh, nkvh, head_dim, q_out, k_out, scaling,
                        )
                else:
                    for ti in range(T):
                        q_t = self.ws_q_rot_multi[ti].unsqueeze(1)
                        k_t = self.ws_k_rot_multi[ti].unsqueeze(1)
                        v_s = attn_qkv_v[ti, q_out + k_out :].view(nkvh, 1, head_dim)
                        pcache.append(k_t, v_s)
                        out_h = pcache.top_down_readout(q_t, scaling=scaling)
                        hip.launch_attn_out_sigmoid_gate_t1(out_h, attn_qkv_v[ti : ti + 1], attn_gated_v[ti : ti + 1], nqh, head_dim)
                self._gemv(ao_q4, ao_a, ao_b, attn_gated_v, blk_v)

            # Residual inject 1 + fused MLP Group RMSNorm
            mhc = lay["mhc"]
            if T == 1:
                hip.launch_hc_residual_inject_rmsnorm_t1(h_cur, blk_v, inj_v, mhc[0], h_nxt, norm_v, hc_c, H, mhc[8])
            else:
                hip.launch_hc_residual_inject_rmsnorm_multiT(h_cur, blk_v, inj_v, mhc[0], h_nxt, norm_v, T, hc_c, H, mhc[8])

            # 3b. MLP HyperConnection
            self._run_hc_multi(h_nxt, mhc, T, already_normed=True)
            (
                rw_is_i8, rw_a, rw_b, n_exp, top_k, norm_topk,
                sgu_q4, sgu_a, sgu_b, sdn_q4, sdn_a, sdn_b, se_i,
                exps, is_q3_res, is_q3_strata,
            ) = lay["mlp"]

            router_v = self._ws_router_buf[:T]
            if rw_is_i8:
                hip.launch_int8_gemv(rw_a, rw_b, mix_v, router_v)
            else:
                hip.launch_bf16_gemv(rw_a, mix_v, router_v)
            topk_i32 = self._ws_topk_i_buf[: T * top_k]
            topk_w32 = self._ws_topk_w_buf[: T * top_k]
            if T == 1:
                hip.launch_router_topk_se_gate(router_v, topk_i32, topk_w32, se_gate_v, n_exp, top_k, norm_topk)
            else:
                hip.launch_router_topk_se_gate_multiT(router_v, topk_i32, topk_w32, se_gate_v, T, n_exp, top_k, norm_topk)

            se_act_v = self._ws_se_act_buf[:T]
            if sgu_q4 and T == 2:
                hip.launch_q4_gate_up_silu_t2(sgu_a, sgu_b, mix_v, se_act_v, se_i, H)
            elif sgu_q4 and T == 1:
                hip.launch_q4_gate_up_silu_t1(sgu_a, sgu_b, mix_v, se_act_v, se_i, H)
            else:
                se_gu_v = self._ws_se_gu_buf[:T]
                self._gemv(sgu_q4, sgu_a, sgu_b, mix_v, se_gu_v)
                hip.launch_silu_mul(se_gu_v, se_act_v, T, se_i)
            self._gemv(sdn_q4, sdn_a, sdn_b, se_act_v, se_out_v)

            moe_act_v = self._ws_moe_act_buf[: T * top_k]
            if is_q3_res:
                hip.launch_moe_q3(
                    exps._gu_qw_ptrs, exps._gu_sm_ptrs, exps._dn_qw_ptrs, exps._dn_sm_ptrs,
                    topk_i32, topk_w32, mix_v, moe_act_v, moe_out_v, T, top_k, H, exps.intermediate_dim,
                    dedup_bufs=(self._dedup_bufs if T == 2 else None),
                )
            elif is_q3_strata:
                self._pin_topk_i_buf[: T * top_k].copy_(topk_i32)
                slot_i32 = exps._fetch_slots_i32(self._pin_topk_i_buf[: T * top_k].tolist())
                hip.launch_moe_q3(
                    exps._gu_qw_ptrs, exps._gu_sm_ptrs, exps._dn_qw_ptrs, exps._dn_sm_ptrs,
                    slot_i32, topk_w32, mix_v, moe_act_v, moe_out_v, T, top_k, H, exps.intermediate_dim,
                    dedup_bufs=(self._dedup_bufs if T == 2 else None),
                )
            else:
                moe_out_v.copy_(exps(mix_v, topk_i32.view(T, top_k).long(), topk_w32.view(T, top_k).to(torch.bfloat16)))

            next_nw, next_eps = lay["next_norm"]
            if next_nw is not None:
                if T == 1:
                    hip.launch_hc_residual_inject_moe_rmsnorm_t1(
                        h_nxt, moe_out_v, se_out_v, se_gate_v, inj_v, next_nw, h_cur, norm_v, hc_c, H, next_eps
                    )
                else:
                    hip.launch_hc_residual_inject_moe_rmsnorm_multiT(
                        h_nxt, moe_out_v, se_out_v, se_gate_v, inj_v, next_nw, h_cur, norm_v, T, hc_c, H, next_eps
                    )
                normed_ready = True
            else:
                if T == 1:
                    hip.launch_hc_residual_inject_moe(h_nxt, moe_out_v, se_out_v, se_gate_v, inj_v, h_cur, hc_c, H)
                else:
                    hip.launch_hc_residual_inject_moe_multiT(h_nxt, moe_out_v, se_out_v, se_gate_v, inj_v, h_cur, T, hc_c, H)
                normed_ready = False

        if return_h4:
            self.ws_h4_out[:T].copy_(h_cur)

        fn_w, fdi_q4, fdi_a, fdi_b, f_d_out, fup_q4, fup_a, fup_b, f_eps, f_inv = self._final_hc
        if not normed_ready:
            hip.launch_hc_group_rmsnorm(h_cur, fn_w, norm_v, hc_c, H, f_eps)
        da_v = self._ws_hc_da_buf[:T]
        if T == 2 and fdi_q4 and fup_q4:
            if self.hc_H >= 4096 and f_d_out <= 512:
                hip.launch_quantize_bf16_g32(norm_v, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 2, self.hc_H)
                hip.launch_hc_q4_down_silu_inj_t2_pq(
                    fdi_a, fdi_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    da_v, None, f_d_out, self.hc_H, f_d_out, hc_c, f_inv, has_inj=0,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t2(fdi_a, fdi_b, norm_v, da_v, None, f_d_out, hc_c, f_inv, has_inj=0)
            hip.launch_hc_q4_up_sigmoid_mix_t2(fup_a, fup_b, da_v, norm_v, mix_v, hc_c, H, f_d_out)
        elif T == 1 and fdi_q4 and fup_q4:
            if self.hc_H >= 4096 and f_d_out <= 512:
                hip.launch_quantize_bf16_g32(norm_v, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 1, self.hc_H)
                hip.launch_hc_q4_down_silu_inj_t1_pq(
                    fdi_a, fdi_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    da_v, None, f_d_out, self.hc_H, f_d_out, hc_c, f_inv, has_inj=0,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t1(fdi_a, fdi_b, norm_v, da_v, None, f_d_out, hc_c, f_inv, has_inj=0)
            hip.launch_hc_q4_up_sigmoid_mix_t1(fup_a, fup_b, da_v, norm_v, mix_v, hc_c, H, f_d_out)
        else:
            fdi_v = self._ws_fhc_di_buf[:T]
            up_v = self._ws_hc_up_buf[:T]
            self._gemv(fdi_q4, fdi_a, fdi_b, norm_v, fdi_v)
            da_v.copy_(F.silu(fdi_v * f_inv))
            self._gemv(fup_q4, fup_a, fup_b, da_v, up_v)
            hip.launch_hc_sigmoid_mix(up_v, norm_v, mix_v, T, hc_c, H)

        logits_v = self._ws_logits_buf[:T]
        if self.lm_is_q4:
            if T in (1, 2):
                hip.launch_quantize_bf16_g32(mix_v, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, T, H)
                hip.launch_q4_gemv_pq(
                    self.lm_head.qw, self.lm_head.sm, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, logits_v, T, H
                )
            else:
                hip.launch_q4_gemv(self.lm_head.qw, self.lm_head.sm, mix_v, logits_v)
        else:
            hip.launch_int8_gemv(self.lm_head.w_int8, self.lm_head.row_scale, mix_v, logits_v)
        return logits_v, (self.ws_h4_out[:T] if return_h4 else None)

    def _defer_gdn_len(self, past_cache, delta: int) -> None:
        if delta <= 0 or past_cache is None:
            return
        if self._pending_gdn_past_cache is not None and self._pending_gdn_past_cache is not past_cache:
            self.flush_pending_gdn_len()
        self._pending_gdn_past_cache = past_cache
        self._pending_gdn_len_delta += int(delta)

    @torch.no_grad()
    def flush_pending_gdn_len(self) -> None:
        delta = self._pending_gdn_len_delta
        pc = self._pending_gdn_past_cache
        self._pending_gdn_len_delta = 0
        self._pending_gdn_past_cache = None
        if delta <= 0 or pc is None:
            return
        if hasattr(pc, "layers"):
            for l_idx in self._gdn_layer_indices:
                pc.layers[l_idx].cumulative_length_linear.add_(delta)
        else:
            for l_idx in self._gdn_layer_indices:
                for _ in range(delta):
                    pc.increase_count(l_idx, 0)

    @torch.no_grad()
    def rollback_photon_caches(self, hooked_layers, hop_snaps, n_keep: int) -> None:
        if not hooked_layers:
            return
        batch_n = 0
        lw_pin = self._rb_lw_ptrs_pin
        sl_pin = self._rb_slots_pin
        max_b = min(int(lw_pin.numel()), 32)
        fallback_list: List[Tuple[Any, Any]] = []
        for m, snap in zip(hooked_layers, hop_snaps):
            pc = m._fast_photon_cache
            added = pc.total_tokens_seen - snap.total_tokens_seen
            num_rejected = added - n_keep
            if num_rejected <= 0:
                pc._active_snapshot = None
                continue
            if (
                num_rejected == 1
                and not snap.flushed
                and pc.sink_len == snap.sink_len
                and batch_n < max_b
            ):
                pc._active_snapshot = None
                new_recent_len = pc.recent_len - 1
                slot = pc.cfg.sink_tokens + ((pc.recent_head + new_recent_len) % pc.recent_cap)
                pc.recent_len = new_recent_len
                pc.total_tokens_seen -= 1
                ptr = int(pc._exact_lw.data_ptr())
                lw_pin[batch_n] = (ptr - 0x10000000000000000) if ptr >= 0x8000000000000000 else ptr
                sl_pin[batch_n] = int(slot)
                batch_n += 1
            else:
                fallback_list.append((pc, snap))
        if batch_n > 0:
            self._rb_lw_ptrs_gpu[:batch_n].copy_(lw_pin[:batch_n], non_blocking=True)
            self._rb_slots_gpu[:batch_n].copy_(sl_pin[:batch_n], non_blocking=True)
            self.hip.launch_photon_mask_exact_lw_batch(self._rb_lw_ptrs_gpu, self._rb_slots_gpu, batch_n)
        for pc, snap in fallback_list:
            pc.rollback(snap, num_accepted=n_keep)

    @torch.no_grad()
    def commit_or_rollback(self, past_cache, n_keep: int, verify_len: int) -> None:
        """
        step_multi(verify_len) 後に確定トークン数 n_keep (1 <= n_keep <= verify_len) に応じて
        30L GDN 状態と Layer 1 PLE 状態を O(1) ゼロコピー参照スワップで確定／巻き戻しする。
        """
        if past_cache is None:
            return
        has_layers = hasattr(past_cache, "layers")
        rollback_needed = (n_keep < verify_len)
        save_idx = n_keep - 1

        if has_layers:
            if self._gdn_layer_indices:
                self._defer_gdn_len(past_cache, n_keep)
            if rollback_needed and self._gdn_rec_save is not None and self._gdn_conv_save is not None:
                for gi, l_idx in enumerate(self._gdn_layer_indices):
                    lay_c = past_cache.layers[l_idx]
                    cur_rs = lay_c.recurrent_states[0]
                    sav_rs = self._gdn_rec_save[gi][save_idx]
                    if cur_rs is not None and sav_rs.numel() == cur_rs.numel():
                        lay_c.recurrent_states[0] = sav_rs
                        self._gdn_rec_save[gi][save_idx] = cur_rs
                    cur_cs = lay_c.conv_states[0]
                    sav_cs = self._gdn_conv_save[gi][save_idx]
                    if cur_cs is not None and sav_cs.numel() == cur_cs.numel():
                        lay_c.conv_states[0] = sav_cs
                        self._gdn_conv_save[gi][save_idx] = cur_cs
        else:
            for gi, l_idx in enumerate(self._gdn_layer_indices):
                for _ in range(n_keep):
                    past_cache.increase_count(l_idx, 0)
                if rollback_needed and self._gdn_rec_save is not None and self._gdn_conv_save is not None:
                    cur_rs = past_cache.get_recurrent_state(l_idx, state_idx=0)
                    sav_rs = self._gdn_rec_save[gi][save_idx]
                    if cur_rs is not None and sav_rs.numel() == cur_rs.numel():
                        cur_rs.copy_(sav_rs)
                    cur_cs = past_cache.get_conv_state(l_idx, state_idx=0)
                    sav_cs = self._gdn_conv_save[gi][save_idx]
                    if cur_cs is not None and sav_cs.numel() == cur_cs.numel():
                        cur_cs.copy_(sav_cs)

        if rollback_needed and self._ple_prefetch_fast is not None and save_idx < len(self._ple_ctx_saves):
            if self._ple_conv_save is not None and save_idx < len(self._ple_conv_save):
                pcs = past_cache.get_conv_state(self._ple_verify_lidx, state_idx=1)
                if pcs is not None:
                    pcs.copy_(self._ple_conv_save[save_idx])
            restored_ctx = self._ple_ctx_saves[save_idx]
            self._ple_ctx = list(restored_ctx)
            self._ple_ctx_pos = self._ple_verify_pos + save_idx
            self._ple_ctx_cache_id = id(past_cache)
            ple_ctx_state = past_cache.get_conv_state(self._ple_verify_lidx, state_idx=2)
            if ple_ctx_state is not None and self.ws_ple_ctx_pin is not None:
                for ci, cv in enumerate(restored_ctx):
                    self.ws_ple_ctx_pin[0, ci] = cv
                ple_ctx_state.copy_(self.ws_ple_ctx_pin, non_blocking=True)


def _gpt2_unicode_to_byte_map() -> Dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_mtp_short_vocab_ids(tokenizer: Any, offload_dir: Optional[str] = None) -> Optional[np.ndarray]:
    """
    Qwen4 248,320 語彙から日本語・コード・数式・JSON・制御トークンをカバーする
    約 75K 語彙サブセットを構築 (ディスクキャッシュ対応・初回 ~0.5s, 2回目 ~2ms)。
    投機的デコードのドラフト専用のため、メインモデルの厳密検証により精度は 100% 無劣化。
    """
    if tokenizer is None:
        return None
    cache_path = os.path.join(offload_dir, "mtp_cache", "short_vocab_v2.npy") if offload_dir else None
    if cache_path and os.path.exists(cache_path):
        try:
            arr = np.load(cache_path)
            if arr.ndim == 1 and arr.dtype == np.int32 and arr.size > 1000:
                return arr
        except Exception:
            pass

    bt = getattr(tokenizer, "_tokenizer", None)
    try:
        vocab_items = bt.get_vocab().items() if bt is not None else tokenizer.get_vocab().items()
    except Exception:
        return None

    bmap = _gpt2_unicode_to_byte_map()
    special: List[int] = []
    part: List[int] = []
    jp_kana: List[int] = []
    cjk_1char: List[int] = []
    cjk_all: List[int] = []
    ascii_all: List[int] = []

    for piece, i in vocab_items:
        if i < 256 or i >= 248000:
            special.append(i)
            continue
        try:
            s = bytes(bmap[ch] for ch in piece).decode("utf-8", errors="replace")
        except Exception:
            s = piece
        if not s or "\ufffd" in s:
            part.append(i)
            continue
        if all(ord(c) < 128 for c in s):
            ascii_all.append(i)
        elif any((0x3000 <= ord(c) <= 0x30FF) or (0xFF00 <= ord(c) <= 0xFFEF) for c in s):
            jp_kana.append(i)
        elif all(
            (ord(c) < 128)
            or (0x3000 <= ord(c) <= 0x30FF)
            or (0xFF00 <= ord(c) <= 0xFFEF)
            or (0x4E00 <= ord(c) <= 0x9FFF)
            or (0x2000 <= ord(c) <= 0x26FF)
            for c in s
        ):
            cjk_all.append(i)
            if len(s) == 1 and 0x4E00 <= ord(s[0]) <= 0x9FFF:
                cjk_1char.append(i)

    cjk_all.sort()
    ascii_all.sort()
    cjk_tail = [i for i in cjk_all if i >= 230000]
    keep = sorted(set(special + part + jp_kana + cjk_1char + cjk_tail + cjk_all[:20000] + ascii_all[:80000]))
    arr = np.asarray(keep, dtype=np.int32)
    if cache_path:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.save(cache_path, arr)
        except Exception:
            pass
    return arr


class HipFastMTPRunner:
    """
    Stage 3/4A: Qwen4 付属 MTP 1層専用のゼロアロケーション直接 HIP ランナー。
    - `Qwen4MTPHead` + `HipQ3MoE / Strata` + `HipQ4Linear` + `attn_exact_gqa_gate_t1` を統合
    - Stage 4A: ドラフト専用 Top-K (`K=6`) + Smart Short-Vocab Indexed Argmax (~75K) + MoE dedup を実装
    """

    @torch.no_grad()
    def __init__(
        self,
        mtp_head: nn.Module,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        gpu_device: torch.device,
        max_pos_cache: int = 4096,
        max_kv_cap: int = 4096,
        tokenizer: Any = None,
        offload_dir: Optional[str] = None,
        draft_top_k: int = 6,
    ):
        self.mtp_head = mtp_head
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head
        self.device = gpu_device
        self.hip = HipRuntime.get()
        self.available = False

        if not self.hip.available or gpu_device.type != "cuda":
            return
        if not isinstance(lm_head, (HipQ4Linear, HipInt8Linear)):
            return
        if not (hasattr(mtp_head, "layer") and hasattr(mtp_head, "fc_embedding") and hasattr(mtp_head, "fc_hidden")):
            return
        if not (isinstance(mtp_head.fc_embedding, (HipQ4Linear, HipInt8Linear)) and isinstance(mtp_head.fc_hidden, (HipQ4Linear, HipInt8Linear))):
            return

        self.H = int(mtp_head.hidden_size)
        self.hc_count = int(mtp_head.hc_count)
        self.hc_H = self.hc_count * self.H
        self.lm_is_q4 = isinstance(lm_head, HipQ4Linear)
        self.max_pos_cache = max_pos_cache
        self.max_t = 3

        # 1. Precompute MTP-specific RoPE table (respects mtp.rope_theta!)
        dummy_h = torch.empty((1, max_pos_cache, self.H), dtype=torch.bfloat16, device=gpu_device)
        pos_all = torch.arange(max_pos_cache, device=gpu_device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        cos_all, sin_all = mtp_head.rotary_emb(dummy_h, pos_all)
        self._cos_tbl = cos_all.contiguous()
        self._sin_tbl = sin_all.contiguous()
        self._rotary_dim = int(self._cos_tbl.shape[-1])
        del dummy_h, pos_all

        # 2. Pre-projection RMSNorm weights (Qwen4MoeTextRMSNorm uses 1.0 + weight!)
        self._norm_emb_p1 = (1.0 + mtp_head.pre_fc_norm_embedding.weight.detach().float()).to(device=gpu_device, dtype=torch.bfloat16).contiguous()
        self._norm_hid_p1 = (1.0 + mtp_head.pre_fc_norm_hidden.weight.detach().float()).to(device=gpu_device, dtype=torch.bfloat16).contiguous()
        self._pre_fc_eps = float(mtp_head.pre_fc_norm_embedding.eps)
        self._fc_emb = HipFastT1Runner._lin_tensors(mtp_head.fc_embedding)
        self._fc_hid = HipFastT1Runner._lin_tensors(mtp_head.fc_hidden)

        # 3. MTP DecoderLayer components
        lay = mtp_head.layer
        ahc = lay.attn_hyper_connection
        mhc = lay.mlp_hyper_connection
        fhc = mtp_head.hyper_connection_mixer
        if not (hasattr(ahc, "_hip_di_lin") and hasattr(mhc, "_hip_di_lin") and hasattr(fhc, "_hip_di_lin")):
            return
        self._ahc = (
            ahc._fast_hc_norm_w, *HipFastT1Runner._lin_tensors(ahc._hip_di_lin), int(ahc._fast_d_out),
            *HipFastT1Runner._lin_tensors(ahc._hip_up_lin), float(ahc.hc_norm.eps), 1.0 / float(ahc.hc_count),
        )
        self._mhc = (
            mhc._fast_hc_norm_w, *HipFastT1Runner._lin_tensors(mhc._hip_di_lin), int(mhc._fast_d_out),
            *HipFastT1Runner._lin_tensors(mhc._hip_up_lin), float(mhc.hc_norm.eps), 1.0 / float(mhc.hc_count),
        )
        self._fhc = (
            fhc._fast_hc_norm_w, *HipFastT1Runner._lin_tensors(fhc._hip_di_lin), int(fhc._hip_di_lin.out_features),
            *HipFastT1Runner._lin_tensors(fhc._hip_up_lin), float(fhc.hc_norm.eps), 1.0 / float(fhc.hc_count),
        )

        # Fused attention QKV
        a = lay.self_attn
        if not (
            isinstance(a.q_proj, (HipInt8Linear, HipQ4Linear))
            and isinstance(a.k_proj, (HipInt8Linear, HipQ4Linear))
            and isinstance(a.v_proj, (HipInt8Linear, HipQ4Linear))
            and isinstance(a.o_proj, (HipInt8Linear, HipQ4Linear))
        ):
            return
        q_out, k_out, v_out = a.q_proj.out_features, a.k_proj.out_features, a.v_proj.out_features
        qkv_is_q4 = isinstance(a.q_proj, HipQ4Linear) and isinstance(a.k_proj, HipQ4Linear) and isinstance(a.v_proj, HipQ4Linear)
        if qkv_is_q4:
            qkv_a = torch.cat([a.q_proj.qw, a.k_proj.qw, a.v_proj.qw], dim=0).contiguous()
            qkv_b = torch.cat([a.q_proj.sm, a.k_proj.sm, a.v_proj.sm], dim=0).contiguous()
            a.register_buffer("_hip_qkv_qw", qkv_a, persistent=False)
            a.register_buffer("_hip_qkv_sm", qkv_b, persistent=False)
        else:
            qkv_a = torch.cat([a.q_proj.w_int8, a.k_proj.w_int8, a.v_proj.w_int8], dim=0).contiguous()
            qkv_b = torch.cat([a.q_proj.row_scale, a.k_proj.row_scale, a.v_proj.row_scale], dim=0).contiguous()
            a.register_buffer("_hip_qkv_w8", qkv_a, persistent=False)
            a.register_buffer("_hip_qkv_sc", qkv_b, persistent=False)
        ao_t = HipFastT1Runner._lin_tensors(a.o_proj)
        q_nw_p1 = (1.0 + a.q_norm.weight.detach().float()).to(gpu_device).contiguous()
        k_nw_p1 = (1.0 + a.k_norm.weight.detach().float()).to(gpu_device).contiguous()
        hd = int(a.head_dim)
        nqh = q_out // (2 * hd)
        nkvh = k_out // hd
        self._attn = (
            qkv_is_q4, qkv_a, qkv_b, q_out, k_out, v_out, hd, nqh, nkvh, float(a.scaling),
            q_nw_p1, k_nw_p1, float(a.q_norm.eps), *ao_t,
        )

        # Router + SE + Q3 MoE (HipQ3MoE or HipQ3StrataMoE)
        mlp = lay.mlp
        se = mlp.shared_expert
        exps = mlp.experts
        is_q3_strata = isinstance(exps, HipQ3StrataMoE)
        if not (hasattr(se, "_hip_gu_lin") and isinstance(se.down_proj, (HipInt8Linear, HipQ4Linear)) and isinstance(exps, (HipQ3MoE, HipQ3StrataMoE))):
            return
        seg = mlp.shared_expert_gate
        if isinstance(seg, HipQ4Linear):
            seg_w = seg.dequant_bf16()
        elif isinstance(seg, HipInt8Linear):
            seg_w = (seg.w_int8.float() * seg.row_scale.unsqueeze(-1)).to(device=gpu_device, dtype=torch.bfloat16)
        else:
            seg_w = seg.weight.detach().to(device=gpu_device, dtype=torch.bfloat16)
        rw_bf = torch.cat([mlp.gate.weight.detach().to(device=gpu_device, dtype=torch.bfloat16), seg_w], dim=0).contiguous()
        r_lin = HipInt8Linear.from_weight_tensor(rw_bf, device=gpu_device)
        mlp.register_buffer("_hip_fused_router_w8", r_lin.w_int8, persistent=False)
        mlp.register_buffer("_hip_fused_router_sc", r_lin.row_scale, persistent=False)
        del rw_bf
        se_i = se._hip_gu_lin.out_features // 2
        self._mlp = (
            r_lin.w_int8, r_lin.row_scale, int(mlp.gate.weight.shape[0]), int(mlp.gate.top_k), bool(mlp.gate.norm_topk_prob),
            *HipFastT1Runner._lin_tensors(se._hip_gu_lin), *HipFastT1Runner._lin_tensors(se.down_proj), se_i, exps, is_q3_strata,
        )

        # 4. Pre-allocate Exact KV cache + tiny scratch (~6 MiB VRAM total!)
        bf = torch.bfloat16
        d = gpu_device
        self._kv_cap = max_kv_cap
        self._kv_len = 0
        self._kv_k = torch.empty((1, nkvh, max_kv_cap, hd), dtype=bf, device=d)
        self._kv_v = torch.empty((1, nkvh, max_kv_cap, hd), dtype=bf, device=d)
        mtp_head._kv_k = self._kv_k
        mtp_head._kv_v = self._kv_v
        mtp_head._kv_cap = max_kv_cap
        mtp_head._kv_len = 0

        self._cpu_emb_weight = embed_tokens.weight if getattr(embed_tokens, "weight", None) is not None and embed_tokens.weight.device.type == "cpu" else None
        self._emb_pin = torch.empty((self.max_t, self.H), dtype=bf, pin_memory=True) if self._cpu_emb_weight is not None else None
        self._emb_gpu = torch.empty((self.max_t, self.H), dtype=bf, device=d)
        self._ws_en = torch.empty((self.max_t, self.H), dtype=bf, device=d)
        self._ws_ep = torch.empty((self.max_t, self.H), dtype=bf, device=d)
        self._ws_hn = torch.empty((self.max_t, self.hc_H), dtype=bf, device=d)
        self._ws_h0 = torch.empty((self.max_t, self.hc_H), dtype=bf, device=d)
        self._ws_h1 = torch.empty((self.max_t, self.hc_H), dtype=bf, device=d)
        self._ws_hc_norm = torch.empty((self.max_t, self.hc_H), dtype=bf, device=d)
        d_out_hc = self._ahc[4]
        self._ws_hc_di = torch.empty((self.max_t, d_out_hc + self.hc_count), dtype=bf, device=d)
        self._ws_hc_da = torch.empty((self.max_t, d_out_hc), dtype=bf, device=d)
        self._ws_hc_inj = torch.empty((self.max_t, self.hc_count), dtype=bf, device=d)
        self._ws_hc_up = torch.empty((self.max_t, self.hc_H), dtype=bf, device=d)
        self._ws_hc_mix = torch.empty((self.max_t, self.H), dtype=bf, device=d)
        self._ws_qkv = torch.empty((self.max_t, q_out + k_out + v_out), dtype=bf, device=d)
        self._ws_q_rot = torch.empty((self.max_t, nqh, hd), dtype=bf, device=d)
        self._ws_k_rot = torch.empty((self.max_t, nkvh, hd), dtype=bf, device=d)
        self._ws_attn_gated = torch.empty((self.max_t, nqh * hd), dtype=bf, device=d)
        self._ws_blk_out = torch.empty((self.max_t, self.H), dtype=bf, device=d)
        self._ws_router = torch.empty((self.max_t, r_lin.out_features), dtype=bf, device=d)
        self._ws_topk_i = torch.empty((self.max_t * 32,), dtype=torch.int32, device=d)
        self._pin_topk_i = torch.empty((self.max_t * 32,), dtype=torch.int32, pin_memory=True)
        self._ws_topk_w = torch.empty((self.max_t * 32,), dtype=torch.float32, device=d)
        self._ws_se_gate = torch.empty((self.max_t,), dtype=torch.float32, device=d)
        self._ws_se_gu = torch.empty((self.max_t, 2 * se_i), dtype=bf, device=d)
        self._ws_se_act = torch.empty((self.max_t, se_i), dtype=bf, device=d)
        self._ws_se_out = torch.empty((self.max_t, self.H), dtype=bf, device=d)
        self._ws_moe_act = torch.empty((self.max_t * 32, exps.intermediate_dim), dtype=torch.float32, device=d)
        self._ws_moe_out = torch.empty((self.max_t, self.H), dtype=bf, device=d)
        self._ws_fhc_norm = torch.empty((1, self.hc_H), dtype=bf, device=d)
        self._ws_fhc_da = torch.empty((1, d_out_hc), dtype=bf, device=d)
        self._ws_fhc_di = torch.empty((1, d_out_hc), dtype=bf, device=d)
        self._ws_fhc_up = torch.empty((1, self.hc_H), dtype=bf, device=d)
        self._ws_fhc_mix = torch.empty((1, self.H), dtype=bf, device=d)
        self._ws_logits = torch.empty((1, lm_head.out_features), dtype=bf, device=d)
        self._draft_top_k = max(1, min(int(draft_top_k), int(mlp.gate.top_k)))
        self._ws_dedup_slots = torch.empty((32,), dtype=torch.int32, device=d)
        self._ws_dedup_c0 = torch.empty((32,), dtype=torch.int32, device=d)
        self._ws_dedup_c1 = torch.empty((32,), dtype=torch.int32, device=d)
        self._ws_dedup_nu = torch.empty((1,), dtype=torch.int32, device=d)
        self._dedup_bufs = (self._ws_dedup_slots, self._ws_dedup_c0, self._ws_dedup_c1, self._ws_dedup_nu)

        # Stage 4A: Smart Short-Vocab Indexed Argmax (~75K rows + 1024 dynamic prompt slots)
        self._short_vocab_gpu: Optional[torch.Tensor] = None
        self._short_vocab_base_len: int = 0
        self._short_vocab_active_len: int = 0
        self._short_vocab_base_set: set = set()
        self._short_vocab_seen: set = set()
        if self.lm_is_q4 and tokenizer is not None:
            sv_np = build_mtp_short_vocab_ids(tokenizer, offload_dir=offload_dir)
            if sv_np is not None and sv_np.size > 0:
                self._short_vocab_base_len = int(sv_np.size)
                self._short_vocab_active_len = self._short_vocab_base_len
                self._short_vocab_base_set = set(int(x) for x in sv_np.tolist())
                self._short_vocab_seen = set(self._short_vocab_base_set)
                self._short_vocab_gpu = torch.empty((self._short_vocab_base_len + 1024,), dtype=torch.int32, device=d)
                self._short_vocab_gpu[: self._short_vocab_base_len].copy_(torch.from_numpy(sv_np))
                n_chunks_lm = self.H >> 5
                lanes_lm = 16 if n_chunks_lm >= 32 else 8
                rpb_lm = (256 // lanes_lm) * 2
                max_blk_lm = (self._short_vocab_base_len + 1024 + rpb_lm - 1) // rpb_lm
                self._ws_lm_qx = torch.empty((self.H >> 2,), dtype=torch.int32, device=d)
                self._ws_lm_csc = torch.empty((n_chunks_lm,), dtype=torch.float32, device=d)
                self._ws_lm_csum = torch.empty((n_chunks_lm,), dtype=torch.float32, device=d)
                self._ws_lm_blk_val = torch.empty((max_blk_lm,), dtype=torch.float32, device=d)
                self._ws_lm_blk_idx = torch.empty((max_blk_lm,), dtype=torch.int32, device=d)
                self._ws_lm_out_tok = torch.empty((1,), dtype=torch.int32, device=d)

        max_pq_in = max(self.hc_H, self.H, 4096)
        self._ws_pq_qx = torch.empty((self.max_t, max_pq_in), dtype=torch.int8, device=d)
        self._ws_pq_csc = torch.empty((self.max_t, max_pq_in // 32), dtype=torch.float32, device=d)
        self._ws_pq_csum = torch.empty((self.max_t, max_pq_in // 32), dtype=torch.float32, device=d)

        self._c_mtp_dll: Any = None
        self._c_mtp_launch_ptr: int = 0
        self._c_mtp_fn_table: Optional[C_Q4FuncTable] = None
        self._c_mtp_desc: Optional[C_Q4MtpDesc] = None
        can_c_mtp = (
            self.lm_is_q4
            and (self._short_vocab_gpu is not None)
            and (not is_q3_strata)
            and self._fc_emb[0] and self._fc_hid[0]
            and self._ahc[1] and self._ahc[5]
            and self._mhc[1] and self._mhc[5]
            and self._fhc[1] and self._fhc[5]
            and self._attn[0] and self._attn[13]
            and self._mlp[5] and self._mlp[8]
            and (int(r_lin.w_int8.shape[0]) <= 512)
            and (self.H >= 1024 and (self.H % 256 == 0))
        )
        if can_c_mtp:
            self._c_mtp_dll = HipNativeDispatcher._load_or_build_dll()
            self._c_mtp_launch_ptr = int(ctypes.cast(self.hip.hip.hipModuleLaunchKernel, ctypes.c_void_p).value or 0)
            self._c_mtp_fn_table = HipNativeDispatcher.build_func_table(self.hip)
            self._c_mtp_desc = C_Q4MtpDesc(
                norm_emb_p1=self._norm_emb_p1.data_ptr(),
                norm_hid_p1=self._norm_hid_p1.data_ptr(),
                fc_emb_qw=self._fc_emb[1].data_ptr(),
                fc_emb_sm=self._fc_emb[2].data_ptr(),
                fc_hid_qw=self._fc_hid[1].data_ptr(),
                fc_hid_sm=self._fc_hid[2].data_ptr(),
                ahc_nw=self._ahc[0].data_ptr(),
                ahc_di_qw=self._ahc[2].data_ptr(),
                ahc_di_sm=self._ahc[3].data_ptr(),
                ahc_up_qw=self._ahc[6].data_ptr(),
                ahc_up_sm=self._ahc[7].data_ptr(),
                mhc_nw=self._mhc[0].data_ptr(),
                mhc_di_qw=self._mhc[2].data_ptr(),
                mhc_di_sm=self._mhc[3].data_ptr(),
                mhc_up_qw=self._mhc[6].data_ptr(),
                mhc_up_sm=self._mhc[7].data_ptr(),
                fhc_nw=self._fhc[0].data_ptr(),
                fhc_di_qw=self._fhc[2].data_ptr(),
                fhc_di_sm=self._fhc[3].data_ptr(),
                fhc_up_qw=self._fhc[6].data_ptr(),
                fhc_up_sm=self._fhc[7].data_ptr(),
                qkv_qw=self._attn[1].data_ptr(),
                qkv_sm=self._attn[2].data_ptr(),
                q_nw=self._attn[10].data_ptr(),
                k_nw=self._attn[11].data_ptr(),
                ao_qw=self._attn[14].data_ptr(),
                ao_sm=self._attn[15].data_ptr(),
                router_w8=self._mlp[0].data_ptr(),
                router_sc=self._mlp[1].data_ptr(),
                se_gu_qw=self._mlp[6].data_ptr(),
                se_gu_sm=self._mlp[7].data_ptr(),
                se_dn_qw=self._mlp[9].data_ptr(),
                se_dn_sm=self._mlp[10].data_ptr(),
                moe_gu_qw_ptrs=exps._gu_qw_ptrs.data_ptr(),
                moe_gu_sm_ptrs=exps._gu_sm_ptrs.data_ptr(),
                moe_dn_qw_ptrs=exps._dn_qw_ptrs.data_ptr(),
                moe_dn_sm_ptrs=exps._dn_sm_ptrs.data_ptr(),
                lm_qw=self.lm_head.qw.data_ptr(),
                lm_sm=self.lm_head.sm.data_ptr(),
                short_vocab_ids=self._short_vocab_gpu.data_ptr(),
                en=self._ws_en.data_ptr(),
                ep=self._ws_ep.data_ptr(),
                hn=self._ws_hn.data_ptr(),
                h0=self._ws_h0.data_ptr(),
                h1=self._ws_h1.data_ptr(),
                hc_norm=self._ws_hc_norm.data_ptr(),
                hc_da=self._ws_hc_da.data_ptr(),
                hc_inj=self._ws_hc_inj.data_ptr(),
                hc_mix=self._ws_hc_mix.data_ptr(),
                qkv=self._ws_qkv.data_ptr(),
                q_rot=self._ws_q_rot.data_ptr(),
                k_rot=self._ws_k_rot.data_ptr(),
                attn_gated=self._ws_attn_gated.data_ptr(),
                blk_out=self._ws_blk_out.data_ptr(),
                router=self._ws_router.data_ptr(),
                topk_i=self._ws_topk_i.data_ptr(),
                topk_w=self._ws_topk_w.data_ptr(),
                se_gate=self._ws_se_gate.data_ptr(),
                se_act=self._ws_se_act.data_ptr(),
                se_out=self._ws_se_out.data_ptr(),
                moe_act=self._ws_moe_act.data_ptr(),
                moe_out=self._ws_moe_out.data_ptr(),
                fhc_norm=self._ws_fhc_norm.data_ptr(),
                fhc_da=self._ws_fhc_da.data_ptr(),
                fhc_mix=self._ws_fhc_mix.data_ptr(),
                pq_qx=self._ws_pq_qx.data_ptr(),
                pq_csc=self._ws_pq_csc.data_ptr(),
                pq_csum=self._ws_pq_csum.data_ptr(),
                dedup_slots=self._ws_dedup_slots.data_ptr(),
                dedup_c0=self._ws_dedup_c0.data_ptr(),
                dedup_c1=self._ws_dedup_c1.data_ptr(),
                dedup_nu=self._ws_dedup_nu.data_ptr(),
                lm_blk_val=self._ws_lm_blk_val.data_ptr(),
                lm_blk_idx=self._ws_lm_blk_idx.data_ptr(),
                lm_out_tok=self._ws_lm_out_tok.data_ptr(),
                H=self.H,
                hc_c=self.hc_count,
                d_out=self._ahc[4],
                ahc_di_out_f=int(self._ahc[2].shape[0]),
                mhc_di_out_f=int(self._mhc[2].shape[0]),
                f_d_out=self._fhc[4],
                nqh=nqh,
                nkvh=nkvh,
                hd=hd,
                q_out=q_out,
                k_out=k_out,
                qkv_stride=q_out + k_out + v_out,
                rotary_dim=self._rotary_dim,
                n_exp=self._mlp[2],
                k_eff=self._draft_top_k,
                norm_topk=(1 if self._mlp[4] else 0),
                se_i=se_i,
                moe_i=int(exps.intermediate_dim),
                pre_fc_eps=float(self._pre_fc_eps),
                ahc_eps=float(self._ahc[8]),
                ahc_inv_hc=float(self._ahc[9]),
                mhc_eps=float(self._mhc[8]),
                mhc_inv_hc=float(self._mhc[9]),
                f_eps=float(self._fhc[8]),
                f_inv_hc=float(self._fhc[9]),
                qk_eps=float(self._attn[12]),
                scaling=float(self._attn[9]),
                pad1=0.0,
            )

        torch.cuda.empty_cache()
        self.available = True

    @property
    def kv_len(self) -> int:
        return self._kv_len

    def reset_kv(self) -> None:
        self._kv_len = 0
        self.mtp_head._kv_len = 0
        self._short_vocab_active_len = self._short_vocab_base_len
        self._short_vocab_seen = set(self._short_vocab_base_set)

    def truncate_kv(self, new_len: int) -> None:
        self._kv_len = max(0, min(int(new_len), self._kv_len))
        self.mtp_head._kv_len = self._kv_len

    def _gemv(self, is_q4: bool, a: torch.Tensor, b: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
        if is_q4:
            self.hip.launch_q4_gemv(a, b, x, out)
        else:
            self.hip.launch_int8_gemv(a, b, x, out)

    def _ensure_kv_cap(self, need: int) -> None:
        if need <= self._kv_cap:
            return
        new_cap = max(self._kv_cap * 2, need + 256)
        _, nkvh, _, hd = self._kv_k.shape
        new_k = torch.empty((1, nkvh, new_cap, hd), dtype=torch.bfloat16, device=self.device)
        new_v = torch.empty((1, nkvh, new_cap, hd), dtype=torch.bfloat16, device=self.device)
        if self._kv_len > 0:
            new_k[:, :, : self._kv_len, :].copy_(self._kv_k[:, :, : self._kv_len, :])
            new_v[:, :, : self._kv_len, :].copy_(self._kv_v[:, :, : self._kv_len, :])
        self._kv_k = new_k
        self._kv_v = new_v
        self._kv_cap = new_cap
        self.mtp_head._kv_k = new_k
        self.mtp_head._kv_v = new_v
        self.mtp_head._kv_cap = new_cap

    @torch.inference_mode()
    def prefill_kv(self, h4_stream: torch.Tensor, token_ids: torch.Tensor, pos_start: int) -> None:
        if token_ids.shape[1] == 0:
            return
        if self._short_vocab_gpu is not None:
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
                    self._short_vocab_active_len = start_idx + len(extras)
        self.mtp_head._kv_k = self._kv_k
        self.mtp_head._kv_v = self._kv_v
        self.mtp_head._kv_cap = self._kv_cap
        self.mtp_head._kv_len = self._kv_len
        self.mtp_head.forward_step(
            h4_stream=h4_stream, token_ids=token_ids, embed_tokens=self.embed_tokens,
            lm_head=None, pos_start=pos_start, compute_logits=False,
        )
        self._kv_k = self.mtp_head._kv_k
        self._kv_v = self.mtp_head._kv_v
        self._kv_cap = self.mtp_head._kv_cap
        self._kv_len = self.mtp_head._kv_len

    def _run_hc(self, h_in: torch.Tensor, hc_tuple: tuple, T: int, already_normed: bool = False) -> None:
        norm_w, di_q4, di_a, di_b, d_out, up_q4, up_a, up_b, eps, inv_hc = hc_tuple
        hip = self.hip
        norm_v = self._ws_hc_norm[:T]
        da_v = self._ws_hc_da[:T]
        inj_v = self._ws_hc_inj[:T]
        mix_v = self._ws_hc_mix[:T]
        if not already_normed:
            hip.launch_hc_group_rmsnorm(h_in, norm_w, norm_v, self.hc_count, self.H, eps)
        if T == 2 and di_q4 and up_q4:
            di_out_f = int(di_a.shape[0])
            if self.hc_H >= 4096 and di_out_f <= 512:
                hip.launch_quantize_bf16_g32(norm_v, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 2, self.hc_H)
                hip.launch_hc_q4_down_silu_inj_t2_pq(
                    di_a, di_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    da_v, inj_v, di_out_f, self.hc_H, d_out, self.hc_count, inv_hc, has_inj=1,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t2(di_a, di_b, norm_v, da_v, inj_v, d_out, self.hc_count, inv_hc, has_inj=1)
            hip.launch_hc_q4_up_sigmoid_mix_t2(up_a, up_b, da_v, norm_v, mix_v, self.hc_count, self.H, d_out)
        elif T == 1 and di_q4 and up_q4:
            di_out_f = int(di_a.shape[0])
            if self.hc_H >= 4096 and di_out_f <= 512:
                hip.launch_quantize_bf16_g32(norm_v, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 1, self.hc_H)
                hip.launch_hc_q4_down_silu_inj_t1_pq(
                    di_a, di_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    da_v, inj_v, di_out_f, self.hc_H, d_out, self.hc_count, inv_hc, has_inj=1,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t1(di_a, di_b, norm_v, da_v, inj_v, d_out, self.hc_count, inv_hc, has_inj=1)
            hip.launch_hc_q4_up_sigmoid_mix_t1(up_a, up_b, da_v, norm_v, mix_v, self.hc_count, self.H, d_out)
        else:
            di_v = self._ws_hc_di[:T]
            up_v = self._ws_hc_up[:T]
            self._gemv(di_q4, di_a, di_b, norm_v, di_v)
            hip.launch_hc_silu_inj(di_v, da_v, inj_v, T, d_out, self.hc_count, inv_hc)
            self._gemv(up_q4, up_a, up_b, da_v, up_v)
            hip.launch_hc_sigmoid_mix(up_v, norm_v, mix_v, T, self.hc_count, self.H)

    def _step_hidden(self, h4_buf: torch.Tensor, tok_ids: Sequence[int], pos_start: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        (1..3 トークン分の pending 同期 + 最終トークン fhc_mix 計算) をゼロアロケーション HIP で実行する。
        """
        T = len(tok_ids)
        assert 1 <= T <= self.max_t, f"T={T} exceeds max_t={self.max_t}"
        hip = self.hip
        H = self.H
        hc_c = self.hc_count

        # 1. Token embeddings -> pre_fc_norm_embedding + fc_embedding
        if self._cpu_emb_weight is not None and self._emb_pin is not None:
            for ti, tid_val in enumerate(tok_ids):
                self._emb_pin[ti].copy_(self._cpu_emb_weight[int(tid_val)])
            self._emb_gpu[:T].copy_(self._emb_pin[:T], non_blocking=True)
            emb = self._emb_gpu[:T]
        else:
            emb = self.embed_tokens(torch.tensor([list(tok_ids)], device=self.device, dtype=torch.long)).view(T, H)

        en_v = self._ws_en[:T]
        ep_v = self._ws_ep[:T]
        hip.launch_hc_group_rmsnorm(emb, self._norm_emb_p1, en_v, 1, H, self._pre_fc_eps)
        self._gemv(*self._fc_emb, en_v, ep_v)

        # 2. Pre-mixer 4-stream hidden -> pre_fc_norm_hidden + fc_hidden + broadcast add
        hn_v = self._ws_hn[:T]
        h0_v = self._ws_h0[:T]
        h4_in = h4_buf[:T] if h4_buf.is_contiguous() else h4_buf[:T].contiguous()
        hip.launch_hc_group_rmsnorm(h4_in, self._norm_hid_p1, hn_v, hc_c, H, self._pre_fc_eps)
        fch_q4, fch_a, fch_b = self._fc_hid
        for ti in range(T):
            self._gemv(fch_q4, fch_a, fch_b, hn_v[ti].view(hc_c, H), h0_v[ti].view(hc_c, H))
        h0_v.view(T, hc_c, H).add_(ep_v.view(T, 1, H))

        # 3. RoPE cos/sin for pos_start .. pos_start + T - 1
        if pos_start + T <= self.max_pos_cache:
            cos_rows = self._cos_tbl[0, pos_start : pos_start + T, :].contiguous()
            sin_rows = self._sin_tbl[0, pos_start : pos_start + T, :].contiguous()
        else:
            pos_t = torch.arange(pos_start, pos_start + T, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
            cos_r, sin_r = self.mtp_head.rotary_emb(emb.unsqueeze(0), pos_t)
            cos_rows = cos_r[0].contiguous()
            sin_rows = sin_r[0].contiguous()

        # 4. MTP Layer (AHC -> Exact KV Attn -> ResNorm -> MHC -> Router+SE+Q3MoE -> Res)
        self._run_hc(h0_v, self._ahc, T, already_normed=False)
        (
            qkv_q4, qkv_a, qkv_b, q_out, k_out, v_out, hd, nqh, nkvh, scaling,
            q_nw_p1, k_nw_p1, qk_eps, ao_q4, ao_a, ao_b,
        ) = self._attn
        qkv_v = self._ws_qkv[:T]
        self._gemv(qkv_q4, qkv_a, qkv_b, self._ws_hc_mix[:T], qkv_v)
        if T == 1:
            hip.launch_attn_rmsnorm_rope_t1(
                qkv_v, q_nw_p1, k_nw_p1, cos_rows, sin_rows,
                self._ws_q_rot[0], self._ws_k_rot[0], nqh, nkvh, hd, self._rotary_dim, qk_eps,
            )
        else:
            hip.launch_attn_rmsnorm_rope_multiT(
                qkv_v, q_nw_p1, k_nw_p1, cos_rows, sin_rows,
                self._ws_q_rot[:T], self._ws_k_rot[:T], T, nqh, nkvh, hd, self._rotary_dim, qk_eps,
            )

        self._ensure_kv_cap(self._kv_len + T)
        kv_k_2d = self._kv_k[0]
        kv_v_2d = self._kv_v[0]
        attn_gated_v = self._ws_attn_gated[:T]
        for ti in range(T):
            wpos = self._kv_len
            self._kv_len += 1
            hip.launch_attn_exact_gqa_gate_t1(
                self._ws_q_rot[ti], self._ws_k_rot[ti], qkv_v[ti : ti + 1],
                kv_k_2d, kv_v_2d, attn_gated_v[ti : ti + 1],
                nqh, nkvh, hd, self._kv_cap, wpos, self._kv_len, q_out, k_out, scaling,
            )
        self.mtp_head._kv_len = self._kv_len
        self._gemv(ao_q4, ao_a, ao_b, attn_gated_v, self._ws_blk_out[:T])

        h1_v = self._ws_h1[:T]
        norm_v = self._ws_hc_norm[:T]
        inj_v = self._ws_hc_inj[:T]
        if T == 1:
            hip.launch_hc_residual_inject_rmsnorm_t1(h0_v, self._ws_blk_out[:1], inj_v, self._mhc[0], h1_v, norm_v, hc_c, H, self._mhc[8])
        else:
            hip.launch_hc_residual_inject_rmsnorm_multiT(h0_v, self._ws_blk_out[:T], inj_v, self._mhc[0], h1_v, norm_v, T, hc_c, H, self._mhc[8])

        self._run_hc(h1_v, self._mhc, T, already_normed=True)
        rw_a, rw_b, n_exp, _top_k_full, norm_topk, sgu_q4, sgu_a, sgu_b, sdn_q4, sdn_a, sdn_b, se_i, exps, is_q3_strata = self._mlp
        k_eff = self._draft_top_k
        mix_v = self._ws_hc_mix[:T]
        router_v = self._ws_router[:T]
        hip.launch_int8_gemv(rw_a, rw_b, mix_v, router_v)
        topk_i32 = self._ws_topk_i[: T * k_eff]
        topk_w32 = self._ws_topk_w[: T * k_eff]
        se_gate_v = self._ws_se_gate[:T]
        if T == 1:
            hip.launch_router_topk_se_gate(router_v, topk_i32, topk_w32, se_gate_v, n_exp, k_eff, norm_topk)
        else:
            hip.launch_router_topk_se_gate_multiT(router_v, topk_i32, topk_w32, se_gate_v, T, n_exp, k_eff, norm_topk)

        se_act_v = self._ws_se_act[:T]
        if sgu_q4 and T == 2:
            hip.launch_q4_gate_up_silu_t2(sgu_a, sgu_b, mix_v, se_act_v, se_i, H)
        elif sgu_q4 and T == 1:
            hip.launch_q4_gate_up_silu_t1(sgu_a, sgu_b, mix_v, se_act_v, se_i, H)
        else:
            se_gu_v = self._ws_se_gu[:T]
            self._gemv(sgu_q4, sgu_a, sgu_b, mix_v, se_gu_v)
            hip.launch_silu_mul(se_gu_v, se_act_v, T, se_i)
        self._gemv(sdn_q4, sdn_a, sdn_b, se_act_v, self._ws_se_out[:T])

        if is_q3_strata:
            self._pin_topk_i[: T * k_eff].copy_(topk_i32)
            slot_i32 = exps._fetch_slots_i32(self._pin_topk_i[: T * k_eff].tolist())
            hip.launch_moe_q3(
                exps._gu_qw_ptrs, exps._gu_sm_ptrs, exps._dn_qw_ptrs, exps._dn_sm_ptrs,
                slot_i32, topk_w32, mix_v, self._ws_moe_act[: T * k_eff], self._ws_moe_out[:T],
                T, k_eff, H, exps.intermediate_dim, dedup_bufs=self._dedup_bufs,
            )
        else:
            hip.launch_moe_q3(
                exps._gu_qw_ptrs, exps._gu_sm_ptrs, exps._dn_qw_ptrs, exps._dn_sm_ptrs,
                topk_i32, topk_w32, mix_v, self._ws_moe_act[: T * k_eff], self._ws_moe_out[:T],
                T, k_eff, H, exps.intermediate_dim, dedup_bufs=self._dedup_bufs,
            )
        if T == 1:
            hip.launch_hc_residual_inject_moe(h1_v, self._ws_moe_out[:1], self._ws_se_out[:1], se_gate_v, inj_v, h0_v, hc_c, H)
        else:
            hip.launch_hc_residual_inject_moe_multiT(h1_v, self._ws_moe_out[:T], self._ws_se_out[:T], se_gate_v, inj_v, h0_v, T, hc_c, H)

        # 5. Final hyper_connection_mixer on LAST token ONLY
        h_last = h0_v[T - 1 : T]
        fn_w, fdi_q4, fdi_a, fdi_b, f_d_out, fup_q4, fup_a, fup_b, f_eps, f_inv = self._fhc
        hip.launch_hc_group_rmsnorm(h_last, fn_w, self._ws_fhc_norm, hc_c, H, f_eps)
        if fdi_q4 and fup_q4:
            if self.hc_H >= 4096 and f_d_out <= 512:
                hip.launch_quantize_bf16_g32(
                    self._ws_fhc_norm, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum, 1, self.hc_H
                )
                hip.launch_hc_q4_down_silu_inj_t1_pq(
                    fdi_a, fdi_b, self._ws_pq_qx, self._ws_pq_csc, self._ws_pq_csum,
                    self._ws_fhc_da, None, f_d_out, self.hc_H, f_d_out, hc_c, f_inv, has_inj=0,
                )
            else:
                hip.launch_hc_q4_down_silu_inj_t1(fdi_a, fdi_b, self._ws_fhc_norm, self._ws_fhc_da, None, f_d_out, hc_c, f_inv, has_inj=0)
            hip.launch_hc_q4_up_sigmoid_mix_t1(fup_a, fup_b, self._ws_fhc_da, self._ws_fhc_norm, self._ws_fhc_mix, hc_c, H, f_d_out)
        else:
            self._gemv(fdi_q4, fdi_a, fdi_b, self._ws_fhc_norm, self._ws_fhc_di)
            self._ws_fhc_da.copy_(F.silu(self._ws_fhc_di * f_inv))
            self._gemv(fup_q4, fup_a, fup_b, self._ws_fhc_da, self._ws_fhc_up)
            hip.launch_hc_sigmoid_mix(self._ws_fhc_up, self._ws_fhc_norm, self._ws_fhc_mix, 1, hc_c, H)
        return h_last, self._ws_fhc_mix

    @torch.inference_mode()
    def step_and_predict(self, h4_buf: torch.Tensor, tok_ids: Sequence[int], pos_start: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """(1..3 トークン分の pending 同期 + 最終トークンのフル語彙ドラフト logits 予測)"""
        h_last, fhc_mix = self._step_hidden(h4_buf, tok_ids, pos_start)
        if self.lm_is_q4:
            self.hip.launch_q4_gemv(self.lm_head.qw, self.lm_head.sm, fhc_mix, self._ws_logits)
        else:
            self.hip.launch_int8_gemv(self.lm_head.w_int8, self.lm_head.row_scale, fhc_mix, self._ws_logits)
        return h_last, self._ws_logits

    @torch.inference_mode()
    def step_and_predict_id(self, h4_buf: torch.Tensor, tok_ids: Sequence[int], pos_start: int) -> Tuple[torch.Tensor, int]:
        """Stage 4A 超高速ドラフト予測: Smart Short-Vocab Indexed Argmax で 1 トークン ID のみ直出力。"""
        T = len(tok_ids)
        if self._c_mtp_dll is not None and T in (1, 2):
            H = self.H
            if self._cpu_emb_weight is not None and self._emb_pin is not None:
                for ti, tid_val in enumerate(tok_ids):
                    self._emb_pin[ti].copy_(self._cpu_emb_weight[int(tid_val)])
                self._emb_gpu[:T].copy_(self._emb_pin[:T], non_blocking=True)
                emb = self._emb_gpu[:T]
            else:
                emb = self.embed_tokens(torch.tensor([list(tok_ids)], device=self.device, dtype=torch.long)).view(T, H)

            if pos_start + T <= self.max_pos_cache:
                cos_rows = self._cos_tbl[0, pos_start : pos_start + T, :].contiguous()
                sin_rows = self._sin_tbl[0, pos_start : pos_start + T, :].contiguous()
            else:
                pos_t = torch.arange(pos_start, pos_start + T, device=self.device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
                cos_r, sin_r = self.mtp_head.rotary_emb(emb.unsqueeze(0), pos_t)
                cos_rows = cos_r[0].contiguous()
                sin_rows = sin_r[0].contiguous()

            self._ensure_kv_cap(self._kv_len + T)
            h4_in = h4_buf[:T] if h4_buf[:T].is_contiguous() else h4_buf[:T].contiguous()
            stream_ptr = int(torch.cuda.current_stream().cuda_stream)
            rc = self._c_mtp_dll.q4_dispatch_mtp_step(
                self._c_mtp_launch_ptr,
                stream_ptr,
                ctypes.byref(self._c_mtp_fn_table),
                ctypes.byref(self._c_mtp_desc),
                h4_in.data_ptr(),
                emb.data_ptr(),
                cos_rows.data_ptr(),
                sin_rows.data_ptr(),
                self._kv_k.data_ptr(),
                self._kv_v.data_ptr(),
                int(self._kv_cap),
                int(self._kv_len),
                int(self._short_vocab_active_len),
                int(T),
            )
            if rc != 0:
                raise RuntimeError(f"q4_dispatch_mtp_step failed with HIP rc={rc} (T={T})")
            self._kv_len += T
            self.mtp_head._kv_len = self._kv_len
            return self._ws_h0[T - 1 : T], int(self._ws_lm_out_tok[0].item())

        h_last, fhc_mix = self._step_hidden(h4_buf, tok_ids, pos_start)
        if self._short_vocab_gpu is not None:
            self.hip.launch_q4_lm_head_indexed_argmax(
                self.lm_head.qw, self.lm_head.sm, fhc_mix,
                self._ws_lm_qx, self._ws_lm_csc, self._ws_lm_csum,
                self._short_vocab_gpu, self._short_vocab_active_len,
                self._ws_lm_blk_val, self._ws_lm_blk_idx, self._ws_lm_out_tok, self.H,
            )
            return h_last, int(self._ws_lm_out_tok[0].item())
        if self.lm_is_q4:
            self.hip.launch_q4_gemv(self.lm_head.qw, self.lm_head.sm, fhc_mix, self._ws_logits)
        else:
            self.hip.launch_int8_gemv(self.lm_head.w_int8, self.lm_head.row_scale, fhc_mix, self._ws_logits)
        return h_last, int(torch.argmax(self._ws_logits[0], dim=-1).item())


def _self_test_all_kernels() -> None:
    """カスタム HIP カーネル群の PyTorch 厳密一致テスト & マイクロベンチマーク。"""
    dev = torch.device("cuda:0")
    hip = HipRuntime.get()
    assert hip.available, f"HIP unavailable: {hip._init_error}"
    print(f"=== Testing qwen4_hip_kernels on {hip.arch} ===")

    # 1. HyperConnections kernels
    T, hc_c, H, d_out = 2, 4, 2048, 256
    x = torch.randn((T, hc_c * H), dtype=torch.bfloat16, device=dev)
    w_p1 = (1.0 + torch.randn((hc_c * H,), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
    normed = torch.empty_like(x)
    hip.launch_hc_group_rmsnorm(x, w_p1, normed, hc_c, H, 1e-6)
    xf = x.view(T, hc_c, H)
    rstd = torch.rsqrt(xf.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(torch.bfloat16)
    ref_normed = (xf * rstd).flatten(-2) * w_p1
    print(f"  [hc_group_rmsnorm] max_err={(normed.float()-ref_normed.float()).abs().max().item():.5f}")

    di = torch.randn((T, d_out + hc_c), dtype=torch.bfloat16, device=dev)
    down_act = torch.empty((T, d_out), dtype=torch.bfloat16, device=dev)
    inj = torch.empty((T, hc_c), dtype=torch.bfloat16, device=dev)
    hip.launch_hc_silu_inj(di, down_act, inj, T, d_out, hc_c, 0.25)
    ref_da = F.silu(di[:, :d_out] * 0.25)
    ref_inj = 2.0 * torch.sigmoid(di[:, d_out:] * 0.25)
    print(
        f"  [hc_silu_inj]      down_err={(down_act.float()-ref_da.float()).abs().max().item():.5f}, "
        f"inj_err={(inj.float()-ref_inj.float()).abs().max().item():.5f}"
    )

    up_out = torch.randn((T, hc_c * H), dtype=torch.bfloat16, device=dev)
    mixed = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    hip.launch_hc_sigmoid_mix(up_out, normed, mixed, T, hc_c, H)
    ref_mixed = (torch.sigmoid(up_out).view(T, hc_c, H) * normed.view(T, hc_c, H)).mean(dim=-2)
    print(f"  [hc_sigmoid_mix]   max_err={(mixed.float()-ref_mixed.float()).abs().max().item():.5f}")

    bout = torch.randn((T, H), dtype=torch.bfloat16, device=dev)
    res_out = torch.empty_like(x)
    hip.launch_hc_residual_inject(x, bout, inj, res_out, T, hc_c, H)
    ref_res = x + (bout.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
    print(f"  [hc_res_inject]    max_err={(res_out.float()-ref_res.float()).abs().max().item():.5f}")

    # 2. GDN conv1d (T=1) & GDN recurrence + gated RMSNorm (T=2)
    kh, vh, kd, vd = 16, 32, 128, 128
    C_qkv = kh * kd * 2 + vh * vd  # 8192
    st_c = torch.randn((1, C_qkv, 4), dtype=torch.bfloat16, device=dev)
    st_c_ref = st_c.clone()
    x_c = torch.randn((1, 1, C_qkv), dtype=torch.bfloat16, device=dev)
    cw = torch.randn((C_qkv, 4), dtype=torch.bfloat16, device=dev) * 0.1
    cb = torch.randn((C_qkv,), dtype=torch.bfloat16, device=dev) * 0.05
    out_c = torch.empty_like(x_c)
    hip.launch_gdn_conv1d_t1(st_c, x_c, cw, cb, out_c, True)
    hist = torch.cat([st_c_ref, x_c.transpose(1, 2)], dim=-1)
    st_c_ref.copy_(hist[:, :, -4:])
    ref_c = F.silu((hist[:, :, -4:].float() * cw.float().unsqueeze(0)).sum(-1) + cb.float().unsqueeze(0)).to(torch.bfloat16)
    print(
        f"  [gdn_conv1d_t1]    out_err={(out_c.squeeze(1).float()-ref_c.float()).abs().max().item():.5f}, "
        f"state_err={(st_c.float()-st_c_ref.float()).abs().max().item():.5f}"
    )

    qkv = torch.randn((T, C_qkv), dtype=torch.bfloat16, device=dev)
    z = torch.randn((T, vh * vd), dtype=torch.bfloat16, device=dev)
    b_t = torch.randn((T, vh), dtype=torch.bfloat16, device=dev)
    a_t = torch.randn((T, vh), dtype=torch.bfloat16, device=dev)
    A_log = torch.randn((vh,), dtype=torch.float32, device=dev) * 0.5
    dt_bias = torch.randn((vh,), dtype=torch.bfloat16, device=dev) * 0.1
    norm_w = torch.ones((vd,), dtype=torch.bfloat16, device=dev)
    state = torch.randn((1, vh, kd, vd), dtype=torch.float32, device=dev) * 0.05
    state_ref = state.clone()
    inter = torch.empty((T, vh, kd, vd), dtype=torch.float32, device=dev)
    out_gdn = torch.empty((T, vh * vd), dtype=torch.bfloat16, device=dev)

    hip.launch_gdn_recurrence_gated_norm(
        qkv, z, b_t, a_t, A_log, dt_bias, norm_w, state, inter, out_gdn, T, kh, vh, kd, vd, 1e-6,
        use_sigmoid_gate=False,
    )

    # PyTorch reference for GDN recurrence + gated norm
    q_r, k_r, v_r = torch.split(qkv, [kh * kd, kh * kd, vh * vd], dim=-1)
    q_r = q_r.view(1, T, kh, kd).repeat_interleave(vh // kh, dim=2).transpose(1, 2).float()
    k_r = k_r.view(1, T, kh, kd).repeat_interleave(vh // kh, dim=2).transpose(1, 2).float()
    v_r = v_r.view(1, T, vh, vd).transpose(1, 2).float()
    q_r = (q_r / torch.sqrt((q_r * q_r).sum(-1, keepdim=True) + 1e-6)) * (kd ** -0.5)
    k_r = k_r / torch.sqrt((k_r * k_r).sum(-1, keepdim=True) + 1e-6)
    g_r = (-A_log.exp() * F.softplus(a_t.float() + dt_bias.float())).exp().transpose(0, 1).unsqueeze(0)
    beta_r = b_t.float().sigmoid().transpose(0, 1).unsqueeze(0)
    ref_outs = []
    for ti in range(T):
        state_ref = state_ref * g_r[:, :, ti, None, None]
        kv_mem = torch.matmul(k_r[:, :, ti].unsqueeze(-2), state_ref).squeeze(-2)
        delta = (v_r[:, :, ti] - kv_mem) * beta_r[:, :, ti].unsqueeze(-1)
        state_ref = state_ref + k_r[:, :, ti].unsqueeze(-1) * delta.unsqueeze(-2)
        o_t = torch.matmul(q_r[:, :, ti].unsqueeze(-2), state_ref).squeeze(-2)
        ref_outs.append(o_t)
    ref_core = torch.stack(ref_outs, dim=2).transpose(1, 2).reshape(T * vh, vd)
    rstd_o = torch.rsqrt(ref_core.pow(2).mean(-1, keepdim=True) + 1e-6)
    ref_gdn = ((ref_core * rstd_o).to(torch.bfloat16) * norm_w * F.silu(z.reshape(T * vh, vd).float())).to(torch.bfloat16).reshape(T, vh * vd)
    torch.cuda.synchronize()
    print(
        f"  [gdn_recur_norm]   out_err={(out_gdn.float()-ref_gdn.float()).abs().max().item():.5f}, "
        f"state_err={(state-state_ref).abs().max().item():.6f}, inter_last_err={(inter[-1]-state_ref[0]).abs().max().item():.6f}"
    )

    # Benchmark GDN recurrence 30 layers!
    for _ in range(10):
        hip.launch_gdn_recurrence_gated_norm(qkv, z, b_t, a_t, A_log, dt_bias, norm_w, state, None, out_gdn, 1, kh, vh, kd, vd, 1e-6)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(300):
        hip.launch_gdn_recurrence_gated_norm(qkv, z, b_t, a_t, A_log, dt_bias, norm_w, state, None, out_gdn, 1, kh, vh, kd, vd, 1e-6)
    torch.cuda.synchronize()
    ms_gdn = (time.perf_counter() - t0) * 1000.0 / 300.0
    print(f"  [gdn_recur_norm]   T=1 speed: {ms_gdn:.3f} ms/layer => 30 layers = {ms_gdn*30:.2f} ms!!")

    # 3. Q4_G32_ASYM GEMV (V1, V2 for out_f>32768, and multiT T=2) & Fused Stage-1 Kernels
    for in_f, out_f in ((256, 8192), (512, 2048), (2048, 4096), (4096, 2048), (8192, 260), (2048, 36864)):
        lin = nn.Linear(in_f, out_f, bias=False, dtype=torch.bfloat16, device=dev)
        q4 = HipQ4Linear.from_linear(lin, device=dev)
        w_deq = q4.dequant_bf16()
        for t_cur in (1, 2):
            xt = torch.randn((t_cur, in_f), dtype=torch.bfloat16, device=dev)
            yt = q4(xt)
            y_deq = F.linear(xt, w_deq)
            y_fp = F.linear(xt.float(), lin.weight.float())
            cos = F.cosine_similarity(yt.float().flatten(), y_fp.flatten(), dim=0).item()
            deq_err = (yt.float() - y_deq.float()).abs().max().item()
            assert cos > 0.996 and deq_err < 0.08, f"q4_g32 GEMV failed ({in_f}x{out_f}, T={t_cur}): cos={cos}, deq_err={deq_err}"
            if t_cur == 1:
                print(f"  [q4_g32_gemv]      ({out_f:5d}x{in_f:4d}, T=1): cos={cos:.5f}, deq_max_err={deq_err:.5f}")

    # 4. Fused HC Q4 Down+SiLU+Inj & Up+SigmoidMix
    x_hc = torch.randn((1, hc_c * H), dtype=torch.bfloat16, device=dev)
    normed_hc = torch.empty_like(x_hc)
    hip.launch_hc_group_rmsnorm(x_hc, w_p1, normed_hc, hc_c, H, 1e-6)
    w_di = torch.randn((d_out + hc_c, hc_c * H), dtype=torch.bfloat16, device=dev) * 0.05
    q4_di = HipQ4Linear.from_weight_tensor(w_di, device=dev)
    da_out = torch.empty((1, d_out), dtype=torch.bfloat16, device=dev)
    inj_out = torch.empty((1, hc_c), dtype=torch.bfloat16, device=dev)
    hip.launch_hc_q4_down_silu_inj_t1(q4_di.qw, q4_di.sm, normed_hc, da_out, inj_out, d_out, hc_c, 0.25, has_inj=1)
    di_ref = q4_di(normed_hc)
    da_ref = F.silu(di_ref[:, :d_out] * 0.25)
    inj_ref = 2.0 * torch.sigmoid(di_ref[:, d_out:] * 0.25)
    print(
        f"  [hc_q4_down]       da_err={(da_out.float()-da_ref.float()).abs().max().item():.5f}, "
        f"inj_err={(inj_out.float()-inj_ref.float()).abs().max().item():.5f}"
    )

    # Test has_inj=0 (final HC)
    w_fdi = torch.randn((d_out, hc_c * H), dtype=torch.bfloat16, device=dev) * 0.05
    q4_fdi = HipQ4Linear.from_weight_tensor(w_fdi, device=dev)
    fda_out = torch.empty((1, d_out), dtype=torch.bfloat16, device=dev)
    hip.launch_hc_q4_down_silu_inj_t1(q4_fdi.qw, q4_fdi.sm, normed_hc, fda_out, None, d_out, hc_c, 0.25, has_inj=0)
    fda_ref = F.silu(q4_fdi(normed_hc) * 0.25)
    print(f"  [hc_q4_down_noinj] da_err={(fda_out.float()-fda_ref.float()).abs().max().item():.5f}")

    w_up = torch.randn((hc_c * H, d_out), dtype=torch.bfloat16, device=dev) * 0.05
    q4_up = HipQ4Linear.from_weight_tensor(w_up, device=dev)
    mix_out = torch.empty((1, H), dtype=torch.bfloat16, device=dev)
    hip.launch_hc_q4_up_sigmoid_mix_t1(q4_up.qw, q4_up.sm, da_out, normed_hc, mix_out, hc_c, H, d_out)
    mix_ref = (torch.sigmoid(q4_up(da_out)).view(hc_c, H) * normed_hc.view(hc_c, H)).mean(dim=0, keepdim=True)
    print(f"  [hc_q4_up_mix]     max_err={(mix_out.float()-mix_ref.float()).abs().max().item():.5f}")

    # 5. Fused Residual Inject + Next RMSNorm (both standard and MoE+SE)
    blk_t = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    nw_next = (1.0 + torch.randn((hc_c * H,), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
    h_out1 = torch.empty_like(x_hc)
    n_out1 = torch.empty_like(x_hc)
    hip.launch_hc_residual_inject_rmsnorm_t1(x_hc, blk_t, inj_out, nw_next, h_out1, n_out1, hc_c, H, 1e-6)
    h_ref1 = torch.empty_like(x_hc)
    n_ref1 = torch.empty_like(x_hc)
    hip.launch_hc_residual_inject(x_hc, blk_t, inj_out, h_ref1, 1, hc_c, H)
    hip.launch_hc_group_rmsnorm(h_ref1, nw_next, n_ref1, hc_c, H, 1e-6)
    print(
        f"  [res_inj_norm]     h_err={(h_out1.float()-h_ref1.float()).abs().max().item():.6f}, "
        f"norm_err={(n_out1.float()-n_ref1.float()).abs().max().item():.6f}"
    )

    moe_t = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    se_t = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    sg_t = torch.tensor([0.65], dtype=torch.float32, device=dev)
    h_out2 = torch.empty_like(x_hc)
    n_out2 = torch.empty_like(x_hc)
    hip.launch_hc_residual_inject_moe_rmsnorm_t1(x_hc, moe_t, se_t, sg_t, inj_out, nw_next, h_out2, n_out2, hc_c, H, 1e-6)
    h_ref2 = torch.empty_like(x_hc)
    n_ref2 = torch.empty_like(x_hc)
    hip.launch_hc_residual_inject_moe(x_hc, moe_t, se_t, sg_t, inj_out, h_ref2, hc_c, H)
    hip.launch_hc_group_rmsnorm(h_ref2, nw_next, n_ref2, hc_c, H, 1e-6)
    print(
        f"  [res_moe_norm]     h_err={(h_out2.float()-h_ref2.float()).abs().max().item():.6f}, "
        f"norm_err={(n_out2.float()-n_ref2.float()).abs().max().item():.6f}"
    )

    # 6. Fused SharedExpert Q4 Gate+Up+SiLU
    se_I = 512
    w_sgu = torch.randn((2 * se_I, H), dtype=torch.bfloat16, device=dev) * 0.05
    q4_sgu = HipQ4Linear.from_weight_tensor(w_sgu, device=dev)
    x_se = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    se_act = torch.empty((1, se_I), dtype=torch.bfloat16, device=dev)
    hip.launch_q4_gate_up_silu_t1(q4_sgu.qw, q4_sgu.sm, x_se, se_act, se_I, H)
    gu_ref = q4_sgu(x_se)
    act_ref = torch.empty_like(se_act)
    hip.launch_silu_mul(gu_ref, act_ref, 1, se_I)
    print(f"  [q4_se_gu_silu]    max_err={(se_act.float()-act_ref.float()).abs().max().item():.5f}")

    # 7. High-Occupancy Small-M INT8 GEMV (257x2048 Router)
    w_r8 = torch.randn((257, H), dtype=torch.bfloat16, device=dev) * 0.05
    i8_r = HipInt8Linear.from_weight_tensor(w_r8, device=dev)
    x_r = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    y_r_fast = i8_r(x_r)
    y_r_ref = F.linear(x_r.float(), (i8_r.w_int8.float() * i8_r.row_scale.unsqueeze(-1)).float())
    print(f"  [int8_small_m]     max_err={(y_r_fast.float()-y_r_ref.float()).abs().max().item():.5f}")

    # 8. Zero-Copy Fused GDN Conv1D + Recurrence + GatedNorm (T=1)
    splits_g = (kh * kd * 2 + vh * vd, vh * vd, vh, vh)
    gdn_in_buf = torch.randn((1, sum(splits_g)), dtype=torch.bfloat16, device=dev)
    gdn_in_buf[0, splits_g[0] + splits_g[1]:] *= 0.2
    cst_f = torch.randn((1, C_qkv, 4), dtype=torch.bfloat16, device=dev)
    cst_ref = cst_f.clone()
    rst_f = torch.randn((1, vh, kd, vd), dtype=torch.float32, device=dev) * 0.05
    rst_ref = rst_f.clone()
    out_gf = torch.empty((1, vh * vd), dtype=torch.bfloat16, device=dev)
    hip.launch_gdn_conv1d_recurrence_gated_norm_t1(
        gdn_in_buf, cst_f, cw, cb, A_log, dt_bias, norm_w, rst_f, out_gf,
        kh, vh, kd, vd, 4, 4, True,
        splits_g[0], splits_g[0] + splits_g[1], splits_g[0] + splits_g[1] + splits_g[2], 1e-6, False,
    )
    qkv_r2, z_r2, b_r2, a_r2 = gdn_in_buf.split(splits_g, dim=-1)
    qkv_cv_ref = torch.empty((1, 1, C_qkv), dtype=torch.bfloat16, device=dev)
    out_g_ref = torch.empty((1, vh * vd), dtype=torch.bfloat16, device=dev)
    hip.launch_gdn_conv1d_t1(cst_ref, qkv_r2.contiguous().unsqueeze(0), cw, cb, qkv_cv_ref, True)
    hip.launch_gdn_recurrence_gated_norm(
        qkv_cv_ref.squeeze(1), z_r2.contiguous(), b_r2.contiguous(), a_r2.contiguous(),
        A_log, dt_bias, norm_w, rst_ref, None, out_g_ref,
        1, kh, vh, kd, vd, 1e-6, use_sigmoid_gate=False,
    )
    gdn_f_err = (out_gf.float() - out_g_ref.float()).abs().max().item()
    gdn_st_err = (rst_f - rst_ref).abs().max().item()
    gdn_cs_err = (cst_f.float() - cst_ref.float()).abs().max().item()
    assert gdn_f_err < 0.02 and gdn_st_err < 1e-5 and gdn_cs_err == 0.0, (
        f"gdn_conv_recur failed: out={gdn_f_err}, rst={gdn_st_err}, cst={gdn_cs_err}"
    )
    print(f"  [gdn_conv_recur]   out_err={gdn_f_err:.5f}, rec_state_err={gdn_st_err:.6f}, conv_state_err={gdn_cs_err:.5f}")

    # 9. Fused PLE Gate + Norm + Dilated Conv1D + Residual Add (5 sequential steps testing dilation=3 taps)
    p_h_cur = torch.randn((1, hc_c * H), dtype=torch.bfloat16, device=dev)
    p_h_ref = p_h_cur.clone()
    p_st_k = torch.zeros((1, hc_c * H, 9), dtype=torch.bfloat16, device=dev)
    p_st_r = torch.zeros_like(p_st_k)
    p_nk_p1 = (1.0 + torch.randn((hc_c * H,), dtype=torch.float32, device=dev) * 0.1).contiguous()
    p_nq_p1 = (1.0 + torch.randn((hc_c * H,), dtype=torch.float32, device=dev) * 0.1).contiguous()
    p_nc_p1 = (1.0 + torch.randn((hc_c * H,), dtype=torch.float32, device=dev) * 0.1).contiguous()
    p_cw = (torch.randn((hc_c * H, 4), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
    max_ple_err = 0.0
    for _ in range(5):
        kv_step = torch.randn((1, hc_c * H + H), dtype=torch.bfloat16, device=dev)
        hip.launch_ple_gate_conv_add_t1(kv_step, p_h_cur, p_nk_p1, p_nq_p1, p_nc_p1, p_st_k, p_cw, hc_c, H, 9, 4, 3, 1e-6)
        k_s = kv_step[:, : hc_c * H].view(1, hc_c, H).float()
        v_s = kv_step[:, hc_c * H :].view(1, 1, H).float()
        q_s = p_h_ref.view(1, hc_c, H).float()
        kn_r = (k_s * torch.rsqrt(k_s.pow(2).mean(-1, keepdim=True) + 1e-6) * p_nk_p1.view(1, hc_c, H)).to(torch.bfloat16).float()
        qn_r = (q_s * torch.rsqrt(q_s.pow(2).mean(-1, keepdim=True) + 1e-6) * p_nq_p1.view(1, hc_c, H)).to(torch.bfloat16).float()
        g_r = (kn_r * qn_r).sum(dim=-1, keepdim=True) / math.sqrt(H)
        g_r = g_r.abs().clamp_min(1e-6).sqrt() * g_r.sign()
        gv_r = (torch.sigmoid(g_r) * v_s).to(torch.bfloat16).float()
        gvn_r = (gv_r * torch.rsqrt(gv_r.pow(2).mean(-1, keepdim=True) + 1e-6) * p_nc_p1.view(1, hc_c, H)).to(torch.bfloat16).reshape(1, hc_c * H, 1)
        full_seq = torch.cat([p_st_r, gvn_r], dim=-1)
        p_st_r.copy_(full_seq[:, :, -9:])
        cv_r = F.silu(F.conv1d(full_seq.float(), p_cw.float().unsqueeze(1), dilation=3, groups=hc_c * H)[:, :, -1:]).to(torch.bfloat16)
        p_h_ref = (p_h_ref.float() + gv_r.reshape(1, hc_c * H) + cv_r.squeeze(-1).float()).to(torch.bfloat16)
        max_ple_err = max(max_ple_err, (p_h_cur.float() - p_h_ref.float()).abs().max().item())
    ple_st_err = (p_st_k.float() - p_st_r.float()).abs().max().item()
    assert max_ple_err < 0.08 and ple_st_err < 0.05, f"ple_gate_conv_add failed: err={max_ple_err}, st={ple_st_err}"
    print(f"  [ple_conv_add_5st] max_err={max_ple_err:.5f}, state_err={ple_st_err:.5f}")

    # 9b. CPU N-gram hash parity vs Transformers Qwen4MoeTextNGramEmbedding
    from transformers.models.qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextNGramEmbedding
    ng_cfg = Qwen4MoeTextConfig(
        vocab_size=248320, hidden_size=2048, ple_embed_dim=2048, ngram_size=3,
        heads_per_ngram=8, ngram_vocab_size_base=200000, make_ngram_vocab_size_divisible_by=128,
        eos_token_id=248044, seed=42,
    )
    ng_ref = Qwen4MoeTextNGramEmbedding(ng_cfg, 2048, layer_idx=1, ple_layer_index=0).eval()
    mults_t = tuple(int(x) for x in ng_ref.layer_multipliers.numpy().tolist())
    vsizes_t = tuple(int(x) for x in ng_ref.ngram_heads_vocab_sizes.numpy().tolist())
    voffs_t = tuple(int(x) for x in ng_ref.ngram_heads_offsets.numpy().tolist())
    test_seq = [101, 248044, 50234, 199999, 248044, 12345, 247999, 248044, 99999]
    from types import SimpleNamespace
    class _MiniCtx:
        def __init__(self): self.ctx = None
        def get_conv_state(self, li, state_idx=2): return self.ctx if state_idx == 2 else None
        def update_conv_state(self, inp, li, state_idx=2, conv_kernel_size=2):
            full = inp if self.ctx is None else torch.cat([self.ctx, inp], dim=-1)
            self.ctx = full[:, -conv_kernel_size:]
            return full
    mc = _MiniCtx()
    mc.update_conv_state(torch.tensor([[10, 20]], dtype=torch.long), 1, state_idx=2, conv_kernel_size=2)
    p_ctx_cur = [10, 20]
    for tid_val in test_seq:
        ref_out = ng_ref(torch.tensor([[tid_val]], dtype=torch.long), mc)
        stoks = [tid_val]
        blk = False
        for j in range(1, ng_ref.ngram_size):
            pt = p_ctx_cur[ng_ref.context_len - j]
            if pt == ng_ref.eos_token_id:
                blk = True
            stoks.append(ng_ref.eos_token_id if blk else pt)
        p_ctx_cur = p_ctx_cur[1:] + [tid_val]
        ng_ids_fast = []
        mx = (stoks[0] * mults_t[0]) & 0xFFFFFFFFFFFFFFFF
        for ng_i in range(2, ng_ref.ngram_size + 1):
            mx ^= (stoks[ng_i - 1] * mults_t[ng_i - 1]) & 0xFFFFFFFFFFFFFFFF
            s_v = (mx - 0x10000000000000000) if (mx & 0x8000000000000000) else mx
            hs = (ng_i - 2) * ng_ref.heads_per_ngram
            for hi in range(hs, hs + ng_ref.heads_per_ngram):
                ng_ids_fast.append((s_v % vsizes_t[hi]) + voffs_t[hi])
        fast_out = ng_ref.ngram_embedding(torch.tensor([ng_ids_fast], dtype=torch.long)).reshape(-1)
        assert torch.equal(ref_out.reshape(-1), fast_out), f"N-gram mismatch at tok={tid_val}"
    print("  [ple_ngram_hash]   exact_match=True across 9 EOS/wrap tokens")

    # 10. Fused PHOTON GQA Decode + KV Append + Sigmoid Gate (Exact, Exact+L1+L2, + Flush)
    import qwen4_35b_photon_engine_v2 as eng
    pc_cfg = eng.Qwen4PhotonConfig(router_open_leaf_blocks=4, open_to_leaf=False)
    nqh_a, nkvh_a, hd_a = 16, 2, 256
    open_mask = torch.empty((nkvh_a, 256), dtype=torch.uint8, device=dev)
    max_ph_err = 0.0
    for init_len in (24, 240):
        pc_hip = eng.VectorizedQwen4HopfieldCache(pc_cfg, beta=0.0625)
        pc_ref = eng.VectorizedQwen4HopfieldCache(pc_cfg, beta=0.0625)
        k_init = torch.randn((nkvh_a, init_len, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
        v_init = torch.randn((nkvh_a, init_len, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
        pc_hip.append(k_init, v_init)
        pc_ref.append(k_init, v_init)
        if init_len == 240:
            assert pc_hip.num_l2 > 0 and pc_hip.num_l1 > pc_hip._l2_built_up_to, "Expected Exact + L1 + L2 populated"
        for _ in range(20):
            qkv_t = torch.randn((1, nqh_a * 2 * hd_a + 2 * nkvh_a * hd_a), dtype=torch.bfloat16, device=dev) * 0.3
            q_r = torch.randn((nqh_a, 1, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
            k_r = torch.randn((nkvh_a, 1, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
            out_g_hip = torch.empty((1, nqh_a * hd_a), dtype=torch.bfloat16, device=dev)
            v_new = qkv_t[0, nqh_a * 2 * hd_a + nkvh_a * hd_a :].view(nkvh_a, 1, hd_a)

            sink_t, cap = pc_hip.cfg.sink_tokens, pc_hip.recent_cap
            if pc_hip.sink_len == sink_t and (pc_hip.recent_len + 1) < cap:
                wpos = sink_t + ((pc_hip.recent_head + pc_hip.recent_len) % cap)
                pc_hip.total_tokens_seen += 1
                pc_hip.recent_len += 1
            else:
                pc_hip.append(k_r, v_new)
                wpos = -1

            k_op = max(1, min(pc_hip.num_l2, int(math.ceil(pc_hip.num_l2 * pc_hip.cfg.router_open_l2_ratio)))) if pc_hip.num_l2 > 0 else 0
            if pc_hip.num_l2 > 0:
                hip.launch_attn_photon_l2_route_t1(
                    q_r, pc_hip._l2_k, pc_hip._l2_r, open_mask,
                    nkvh_a, nqh_a // nkvh_a, hd_a, pc_hip.num_l2, pc_hip._cap_l2, pc_hip.cfg.l2_atoms, k_op,
                    0.0625, float(pc_hip.cfg.router_radius_gamma),
                )
            tail_l1 = pc_hip._l2_built_up_to if pc_hip.num_l1 > 0 else 0
            hip.launch_attn_photon_gqa_gate_t1(
                q_r, k_r, qkv_t, pc_hip._exact_k, pc_hip._exact_v, pc_hip._exact_lw,
                pc_hip._l1_kv if pc_hip.num_l1 > 0 else None,
                pc_hip._l1_meta if pc_hip.num_l1 > 0 else None,
                pc_hip._l2_k if pc_hip.num_l2 > 0 else None,
                pc_hip._l2_v if pc_hip.num_l2 > 0 else None,
                pc_hip._l2_lw if pc_hip.num_l2 > 0 else None,
                open_mask if pc_hip.num_l2 > 0 else None,
                out_g_hip, nqh_a, nkvh_a, hd_a, pc_hip.exact_cap, wpos,
                pc_hip.num_l1, pc_hip._cap_l1, pc_hip.cfg.l1_atoms, pc_hip.num_l2, pc_hip._cap_l2, pc_hip.cfg.l2_atoms,
                pc_hip.cfg.l2_group_blocks, tail_l1, nqh_a * 2 * hd_a, nkvh_a * hd_a, 0.0625,
            )
            pc_ref.append(k_r, v_new)
            out_h_ref = pc_ref.top_down_readout(q_r, scaling=0.0625)
            out_g_ref = torch.empty_like(out_g_hip)
            hip.launch_attn_out_sigmoid_gate_t1(out_h_ref, qkv_t, out_g_ref, nqh_a, hd_a)
            max_ph_err = max(max_ph_err, (out_g_hip.float() - out_g_ref.float()).abs().max().item())
    assert max_ph_err < 0.04, f"attn_photon_gqa failed: max_err={max_ph_err}"
    print(f"  [attn_photon_40st] max_err={max_ph_err:.5f} (Exact & L2->L1->Exact+Flush)")

    # 10b. Fused PHOTON GQA Decode with Selective Leaf Expansion (open_to_leaf=True)
    pc_leaf_cfg = eng.Qwen4PhotonConfig(router_open_leaf_blocks=4, open_to_leaf=True)
    leaf_mask = torch.empty((nkvh_a, 1024), dtype=torch.uint8, device=dev)
    max_leaf_err = 0.0
    for init_len in (24, 240):
        pc_hip_l = eng.VectorizedQwen4HopfieldCache(pc_leaf_cfg, beta=0.0625)
        pc_ref_l = eng.VectorizedQwen4HopfieldCache(pc_leaf_cfg, beta=0.0625)
        k_init = torch.randn((nkvh_a, init_len, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
        v_init = torch.randn((nkvh_a, init_len, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
        pc_hip_l.append(k_init, v_init)
        pc_ref_l.append(k_init, v_init)
        for _ in range(20):
            qkv_t = torch.randn((1, nqh_a * 2 * hd_a + 2 * nkvh_a * hd_a), dtype=torch.bfloat16, device=dev) * 0.3
            q_r = torch.randn((nqh_a, 1, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
            k_r = torch.randn((nkvh_a, 1, hd_a), dtype=torch.bfloat16, device=dev) * 0.2
            out_g_hip = torch.empty((1, nqh_a * hd_a), dtype=torch.bfloat16, device=dev)
            v_new = qkv_t[0, nqh_a * 2 * hd_a + nkvh_a * hd_a :].view(nkvh_a, 1, hd_a)

            sink_t, cap = pc_hip_l.cfg.sink_tokens, pc_hip_l.recent_cap
            if pc_hip_l.sink_len == sink_t and (pc_hip_l.recent_len + 1) < cap:
                wpos = sink_t + ((pc_hip_l.recent_head + pc_hip_l.recent_len) % cap)
                pc_hip_l.total_tokens_seen += 1
                pc_hip_l.recent_len += 1
            else:
                pc_hip_l.append(k_r, v_new)
                wpos = -1

            k_op = max(1, min(pc_hip_l.num_l2, int(math.ceil(pc_hip_l.num_l2 * pc_hip_l.cfg.router_open_l2_ratio)))) if pc_hip_l.num_l2 > 0 else 0
            if pc_hip_l.num_l2 > 0:
                hip.launch_attn_photon_l2_route_t1(
                    q_r, pc_hip_l._l2_k, pc_hip_l._l2_r, open_mask,
                    nkvh_a, nqh_a // nkvh_a, hd_a, pc_hip_l.num_l2, pc_hip_l._cap_l2, pc_hip_l.cfg.l2_atoms, k_op,
                    0.0625, float(pc_hip_l.cfg.router_radius_gamma),
                )
            tail_l1 = pc_hip_l._l2_built_up_to if pc_hip_l.num_l1 > 0 else 0
            if pc_hip_l.num_l1 > 0:
                hip.launch_attn_photon_l1_leaf_route_t1(
                    q_r, pc_hip_l._l1_kv, pc_hip_l._l1_meta, open_mask if pc_hip_l.num_l2 > 0 else None, leaf_mask,
                    nkvh_a, nqh_a // nkvh_a, hd_a, pc_hip_l.num_l1, pc_hip_l._cap_l1, pc_hip_l.cfg.l1_atoms,
                    pc_hip_l.num_l2, pc_hip_l.cfg.l2_group_blocks, tail_l1, pc_hip_l.cfg.router_open_leaf_blocks,
                    0.0625, float(pc_hip_l.cfg.router_radius_gamma),
                )
            hip.launch_attn_photon_gqa_leaf_gate_t1(
                q_r, k_r, qkv_t, pc_hip_l._exact_k, pc_hip_l._exact_v, pc_hip_l._exact_lw,
                pc_hip_l._l1_kv if pc_hip_l.num_l1 > 0 else None,
                pc_hip_l._l1_meta if pc_hip_l.num_l1 > 0 else None,
                pc_hip_l._leaf_kv if pc_hip_l.num_l1 > 0 else None,
                pc_hip_l._l2_k if pc_hip_l.num_l2 > 0 else None,
                pc_hip_l._l2_v if pc_hip_l.num_l2 > 0 else None,
                pc_hip_l._l2_lw if pc_hip_l.num_l2 > 0 else None,
                open_mask if pc_hip_l.num_l2 > 0 else None,
                leaf_mask if pc_hip_l.num_l1 > 0 else None,
                out_g_hip, nqh_a, nkvh_a, hd_a, pc_hip_l.exact_cap, wpos,
                pc_hip_l.num_l1, pc_hip_l._cap_l1, pc_hip_l.cfg.l1_atoms, pc_hip_l.num_l2, pc_hip_l._cap_l2, pc_hip_l.cfg.l2_atoms,
                pc_hip_l.cfg.l2_group_blocks, tail_l1, pc_hip_l.cfg.leaf_block_size,
                nqh_a * 2 * hd_a, nkvh_a * hd_a, 0.0625,
            )
            pc_ref_l.append(k_r, v_new)
            out_h_ref = pc_ref_l.top_down_readout(q_r, scaling=0.0625)
            out_g_ref = torch.empty_like(out_g_hip)
            hip.launch_attn_out_sigmoid_gate_t1(out_h_ref, qkv_t, out_g_ref, nqh_a, hd_a)
            max_leaf_err = max(max_leaf_err, (out_g_hip.float() - out_g_ref.float()).abs().max().item())
    assert max_leaf_err < 0.04, f"attn_photon_leaf failed: max_err={max_leaf_err}"
    print(f"  [attn_photon_leaf] max_err={max_leaf_err:.5f} (Leaf route+expand+Flush)")

    # 11. Stage 3 T=2/T=3 Kernels Parity & Latency Benchmark
    print("  --- Stage 3 Multi-T Parity & Speed ---")
    # 11a. q4_g32_gemv_t2_v1 & t2_v2 vs T=1 (strict bit-exact __fmaf_rn parity)
    max_q4_t2_e = 0.0
    for in_f_t, out_f_t in ((2048, 512), (2048, 2048), (2048, 12352), (2048, 49152)):
        q4_t = HipQ4Linear.from_weight_tensor(torch.randn((out_f_t, in_f_t), dtype=torch.bfloat16, device=dev) * 0.05, device=dev)
        x2 = torch.randn((2, in_f_t), dtype=torch.bfloat16, device=dev)
        y2 = q4_t(x2)
        y0_s, y1_s = q4_t(x2[:1]), q4_t(x2[1:])
        e2 = max((y2[:1].float() - y0_s.float()).abs().max().item(), (y2[1:].float() - y1_s.float()).abs().max().item())
        assert e2 == 0.0, f"q4_t2 mismatch ({out_f_t}x{in_f_t}): err={e2}"
        max_q4_t2_e = max(max_q4_t2_e, e2)
    print(f"  [q4_g32_t2_v1/v2]  vs T=1 max_err={max_q4_t2_e:.5f}")

    # 11a2. moe_q3_sdot4_gate_up_silu & down_weighted_sum (T=1 & T=2 parity + dequant Q3 ref cosine)
    e_m, h_m, i_m, k_m = 16, 2048, 512, 8
    w_gu_f = torch.randn((e_m, 2 * i_m, h_m), dtype=torch.bfloat16, device=dev) * 0.05
    w_dn_f = torch.randn((e_m, h_m, i_m), dtype=torch.bfloat16, device=dev) * 0.05
    gu_qw_t, gu_sm_t = pack_q3_g128_interleaved(w_gu_f, clip=0.85)
    dn_qw_t, dn_sm_t = pack_q3_g128_interleaved(w_dn_f, clip=0.85)
    def _deq_q3_ref(qw: torch.Tensor, sm: torch.Tensor, out_f: int, in_f: int) -> torch.Tensor:
        ng = in_f // 128
        bsh = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64)
        qwt = qw.view(e_m, out_f, ng, 4, 3).to(torch.int64)
        ksh2 = torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int64).view(4, 1)
        ksh1 = torch.arange(8, device=dev, dtype=torch.int64).view(8, 1)
        lo = torch.cat([
            (qwt[..., 0].unsqueeze(-1).unsqueeze(-1) >> (ksh2 + bsh)) & 3,
            (qwt[..., 1].unsqueeze(-1).unsqueeze(-1) >> (ksh2 + bsh)) & 3,
        ], dim=-2)
        hi = (qwt[..., 2].unsqueeze(-1).unsqueeze(-1) >> (ksh1 + bsh)) & 1
        q = (lo | (hi << 2)).reshape(e_m, out_f, ng, 128).float()
        return (q * sm[..., 0:1].float() + sm[..., 1:2].float()).reshape(e_m, out_f, in_f)

    w_gu_deq = _deq_q3_ref(gu_qw_t, gu_sm_t, 2 * i_m, h_m)
    w_dn_deq = _deq_q3_ref(dn_qw_t, dn_sm_t, h_m, i_m)
    raw_blob = torch.cat([
        gu_qw_t.view(torch.uint8).reshape(-1), gu_sm_t.view(torch.uint8).reshape(-1),
        dn_qw_t.view(torch.uint8).reshape(-1), dn_sm_t.view(torch.uint8).reshape(-1),
    ]).contiguous()
    q3_m = HipQ3MoE(e_m, h_m, i_m, dev, raw_blob, raw_blob.data_ptr(), is_zero_copy=False)
    x_m2 = torch.randn((2, h_m), dtype=torch.bfloat16, device=dev)
    idx_m2 = torch.tensor([0, 2, 4, 6, 8, 10, 12, 14, 1, 2, 5, 6, 9, 11, 13, 15], dtype=torch.int32, device=dev)
    w_m2 = torch.softmax(torch.randn((2, k_m), device=dev), dim=-1).reshape(-1).to(torch.float32)
    act_m2 = torch.empty((2 * k_m, i_m), dtype=torch.float32, device=dev)
    out_m2 = torch.empty((2, h_m), dtype=torch.bfloat16, device=dev)
    hip.launch_moe_q3(q3_m._gu_qw_ptrs, q3_m._gu_sm_ptrs, q3_m._dn_qw_ptrs, q3_m._dn_sm_ptrs, idx_m2, w_m2, x_m2, act_m2, out_m2, 2, k_m, h_m, i_m)
    out_m0 = torch.empty((1, h_m), dtype=torch.bfloat16, device=dev)
    out_m1 = torch.empty((1, h_m), dtype=torch.bfloat16, device=dev)
    hip.launch_moe_q3(q3_m._gu_qw_ptrs, q3_m._gu_sm_ptrs, q3_m._dn_qw_ptrs, q3_m._dn_sm_ptrs, idx_m2[:k_m], w_m2[:k_m], x_m2[:1], act_m2[:k_m], out_m0, 1, k_m, h_m, i_m)
    hip.launch_moe_q3(q3_m._gu_qw_ptrs, q3_m._gu_sm_ptrs, q3_m._dn_qw_ptrs, q3_m._dn_sm_ptrs, idx_m2[k_m:], w_m2[k_m:], x_m2[1:], act_m2[:k_m], out_m1, 1, k_m, h_m, i_m)
    moe_par_err = max((out_m2[:1].float() - out_m0.float()).abs().max().item(), (out_m2[1:].float() - out_m1.float()).abs().max().item())
    ref_m = torch.zeros((2, h_m), dtype=torch.float32, device=dev)
    for ti in range(2):
        for ki in range(k_m):
            eid = int(idx_m2[ti * k_m + ki].item())
            gu_o = F.linear(x_m2[ti].float(), w_gu_deq[eid])
            g_o, u_o = gu_o[:i_m], gu_o[i_m:]
            dn_o = F.linear(F.silu(g_o) * u_o, w_dn_deq[eid])
            ref_m[ti] += dn_o * w_m2[ti * k_m + ki]
    moe_cos = F.cosine_similarity(out_m2.float().flatten(), ref_m.flatten(), dim=0).item()
    assert moe_par_err == 0.0 and moe_cos > 0.997, f"moe_q3 failed: par={moe_par_err}, cos={moe_cos}"
    print(f"  [moe_q3 T=1/2]     vs T=1 max_err={moe_par_err:.5f}, deq_cos={moe_cos:.5f}")

    # 11a3. q4_g32_dequant_bf16 & moe_q3_prefill_grouped parity + speed
    q4_deq_test = HipQ4Linear.from_weight_tensor(torch.randn((8192, 2048), dtype=torch.bfloat16, device=dev) * 0.05, dev)
    wb_ref = q4_deq_test.qw.view(torch.uint8).view(q4_deq_test.out_features, q4_deq_test.nc, 4, 4)
    q_ref = torch.cat([(wb_ref & 0x0F), (wb_ref >> 4)], dim=-1).view(q4_deq_test.out_features, q4_deq_test.nc, 32).to(torch.float16)
    deq_ref = (q_ref * q4_deq_test.sm[..., 0:1] + q4_deq_test.sm[..., 1:2]).view(q4_deq_test.out_features, q4_deq_test.in_features).to(torch.bfloat16)
    deq_hip = q4_deq_test.dequant_bf16()
    deq_err = (deq_ref.float() - deq_hip.float()).abs().max().item()
    assert deq_err <= 0.03125, f"q4_g32_dequant_bf16 mismatch: err={deq_err}"
    print(f"  [q4_dequant_bf16]  max_err={deq_err:.5f}")

    x_g = torch.randn((64, h_m), dtype=torch.bfloat16, device=dev)
    idx_g = torch.randint(0, e_m, (64, k_m), device=dev)
    w_g = torch.softmax(torch.randn((64, k_m), device=dev), dim=-1)
    out_g_new = q3_m(x_g, idx_g, w_g)
    out_g_ref = torch.empty((64, h_m), dtype=torch.bfloat16, device=dev)
    act_g_ref = torch.empty((4 * k_m, i_m), dtype=torch.float32, device=dev)
    for s0 in range(0, 64, 4):
        hip.launch_moe_q3(
            q3_m._gu_qw_ptrs, q3_m._gu_sm_ptrs, q3_m._dn_qw_ptrs, q3_m._dn_sm_ptrs,
            idx_g[s0:s0+4].reshape(-1).to(torch.int32).contiguous(), w_g[s0:s0+4].reshape(-1).float().contiguous(),
            x_g[s0:s0+4], act_g_ref, out_g_ref[s0:s0+4], 4, k_m, h_m, i_m,
        )
    moe_grp_err = (out_g_new.float() - out_g_ref.float()).abs().max().item()
    moe_grp_cos = F.cosine_similarity(out_g_new.float().flatten(), out_g_ref.float().flatten(), dim=0).item()
    assert moe_grp_err <= 0.03125 and moe_grp_cos > 0.9999, f"moe_q3_grouped failed: err={moe_grp_err}, cos={moe_grp_cos}"
    print(f"  [moe_q3_grouped]   max_err={moe_grp_err:.5f}, cos={moe_grp_cos:.6f}")

    # 11b. hc_q4_down_silu_inj_t2, hc_q4_up_sigmoid_mix_t2, q4_sdot4_gate_up_silu_t2 vs T=1
    x_hc2 = torch.randn((2, hc_c * H), dtype=torch.bfloat16, device=dev)
    norm2 = torch.empty_like(x_hc2)
    hip.launch_hc_group_rmsnorm(x_hc2, w_p1, norm2, hc_c, H, 1e-6)
    da2 = torch.empty((2, d_out), dtype=torch.bfloat16, device=dev)
    inj2 = torch.empty((2, hc_c), dtype=torch.bfloat16, device=dev)
    hip.launch_hc_q4_down_silu_inj_t2(q4_di.qw, q4_di.sm, norm2, da2, inj2, d_out, hc_c, 0.25, has_inj=1)
    da_s = [torch.empty((1, d_out), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    inj_s = [torch.empty((1, hc_c), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    for ti in range(2):
        hip.launch_hc_q4_down_silu_inj_t1(q4_di.qw, q4_di.sm, norm2[ti : ti + 1], da_s[ti], inj_s[ti], d_out, hc_c, 0.25, has_inj=1)
    e_da = (da2.float() - torch.cat(da_s, 0).float()).abs().max().item()
    e_inj = (inj2.float() - torch.cat(inj_s, 0).float()).abs().max().item()
    assert e_da <= 0.02 and e_inj <= 0.02, f"hc_q4_down_t2 mismatch: da={e_da}, inj={e_inj}"

    mix2 = torch.empty((2, H), dtype=torch.bfloat16, device=dev)
    hip.launch_hc_q4_up_sigmoid_mix_t2(q4_up.qw, q4_up.sm, da2, norm2, mix2, hc_c, H, d_out)
    mix_s = [torch.empty((1, H), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    for ti in range(2):
        hip.launch_hc_q4_up_sigmoid_mix_t1(q4_up.qw, q4_up.sm, da2[ti : ti + 1], norm2[ti : ti + 1], mix_s[ti], hc_c, H, d_out)
    e_mix = (mix2.float() - torch.cat(mix_s, 0).float()).abs().max().item()
    assert e_mix <= 0.02, f"hc_q4_up_t2 mismatch: {e_mix}"

    x_se2 = torch.randn((2, H), dtype=torch.bfloat16, device=dev)
    se_act2 = torch.empty((2, se_I), dtype=torch.bfloat16, device=dev)
    hip.launch_q4_gate_up_silu_t2(q4_sgu.qw, q4_sgu.sm, x_se2, se_act2, se_I, H)
    se_s = [torch.empty((1, se_I), dtype=torch.bfloat16, device=dev) for _ in range(2)]
    for ti in range(2):
        hip.launch_q4_gate_up_silu_t1(q4_sgu.qw, q4_sgu.sm, x_se2[ti : ti + 1], se_s[ti], se_I, H)
    e_se = (se_act2.float() - torch.cat(se_s, 0).float()).abs().max().item()
    assert e_se <= 0.02, f"q4_se_gu_silu_t2 mismatch: {e_se}"
    print(f"  [hc+se_q4_t2]      vs T=1 max_err={max(e_da, e_inj, e_mix, e_se):.5f}")

    # 11c. int8_gemv_small_m_multiT + router_multiT + hc_res_inject_*_multiT + attn_rope_multiT vs T=1
    x_r2 = torch.randn((2, H), dtype=torch.bfloat16, device=dev)
    y_r2 = i8_r(x_r2)
    assert max((y_r2[:1].float() - i8_r(x_r2[:1]).float()).abs().max().item(), (y_r2[1:].float() - i8_r(x_r2[1:]).float()).abs().max().item()) == 0.0

    r_in2 = torch.randn((2, 257), dtype=torch.bfloat16, device=dev)
    tk_i2 = torch.empty((16,), dtype=torch.int32, device=dev)
    tk_w2 = torch.empty((16,), dtype=torch.float32, device=dev)
    sg2 = torch.empty((2,), dtype=torch.float32, device=dev)
    hip.launch_router_topk_se_gate_multiT(r_in2, tk_i2, tk_w2, sg2, 2, 256, 8, True)
    for ti in range(2):
        i_1 = torch.empty((8,), dtype=torch.int32, device=dev)
        w_1 = torch.empty((8,), dtype=torch.float32, device=dev)
        s_1 = torch.empty((1,), dtype=torch.float32, device=dev)
        hip.launch_router_topk_se_gate(r_in2[ti : ti + 1], i_1, w_1, s_1, 256, 8, True)
        assert torch.equal(tk_i2[ti * 8 : (ti + 1) * 8], i_1) and torch.equal(tk_w2[ti * 8 : (ti + 1) * 8], w_1) and torch.equal(sg2[ti : ti + 1], s_1)

    qkv2 = torch.randn((2, 16 * 2 * 256 + 2 * 2 * 256), dtype=torch.bfloat16, device=dev)
    qnw = torch.ones((256,), dtype=torch.float32, device=dev)
    knw = torch.ones((256,), dtype=torch.float32, device=dev)
    cos2 = torch.randn((2, 64), dtype=torch.bfloat16, device=dev)
    sin2 = torch.randn((2, 64), dtype=torch.bfloat16, device=dev)
    qm2 = torch.empty((2, 16, 256), dtype=torch.bfloat16, device=dev)
    km2 = torch.empty((2, 2, 256), dtype=torch.bfloat16, device=dev)
    hip.launch_attn_rmsnorm_rope_multiT(qkv2, qnw, knw, cos2, sin2, qm2, km2, 2, 16, 2, 256, 64, 1e-6)
    for ti in range(2):
        q1 = torch.empty((16, 1, 256), dtype=torch.bfloat16, device=dev)
        k1 = torch.empty((2, 1, 256), dtype=torch.bfloat16, device=dev)
        hip.launch_attn_rmsnorm_rope_t1(qkv2[ti : ti + 1], qnw, knw, cos2[ti : ti + 1], sin2[ti : ti + 1], q1, k1, 16, 2, 256, 64, 1e-6)
        assert (qm2[ti].float() - q1.squeeze(1).float()).abs().max().item() == 0.0
        assert (km2[ti].float() - k1.squeeze(1).float()).abs().max().item() == 0.0
    print("  [multiT_aux]       int8_sm+router+rope vs T=1 exact_match=True")

    # 11d. attn_exact_gqa_gate_t1 vs PyTorch SDPA + sigmoid(gate)
    kv_cap_e = 64
    ek_buf = torch.randn((2, kv_cap_e, 256), dtype=torch.bfloat16, device=dev) * 0.2
    ev_buf = torch.randn((2, kv_cap_e, 256), dtype=torch.bfloat16, device=dev) * 0.2
    out_ex = torch.empty((1, 16 * 256), dtype=torch.bfloat16, device=dev)
    wpos_e = 19
    hip.launch_attn_exact_gqa_gate_t1(
        qm2[0], km2[0], qkv2[:1], ek_buf, ev_buf, out_ex, 16, 2, 256, kv_cap_e, wpos_e, wpos_e + 1, 16 * 2 * 256, 2 * 256, 0.0625
    )
    k_all_e = ek_buf[:, : wpos_e + 1, :].unsqueeze(0)
    v_all_e = ev_buf[:, : wpos_e + 1, :].unsqueeze(0)
    q_sd = qm2[0].unsqueeze(0).unsqueeze(2)
    sd_o = F.scaled_dot_product_attention(q_sd, k_all_e, v_all_e, scale=0.0625, enable_gqa=True).squeeze(2).reshape(1, 16 * 256)
    g_sd = torch.sigmoid(qkv2[0, : 16 * 2 * 256].view(16, 2, 256)[:, 1, :].reshape(1, 16 * 256).float())
    ref_ex = (sd_o.float() * g_sd).to(torch.bfloat16)
    ex_err = (out_ex.float() - ref_ex.float()).abs().max().item()
    assert ex_err < 0.02, f"attn_exact_gqa_gate_t1 failed: err={ex_err}"
    print(f"  [attn_exact_gqa]   vs SDPA max_err={ex_err:.5f}")

    # 11e. gdn_conv1d_recurrence_gated_norm_multiT (T=2 and T=3) vs sequential T=1
    for tm in (2, 3):
        gi_m = torch.randn((tm, sum(splits_g)), dtype=torch.bfloat16, device=dev) * 0.5
        gi_m[:, splits_g[0] + splits_g[1]:] *= 0.2
        cs_m = torch.randn((1, C_qkv, 4), dtype=torch.bfloat16, device=dev)
        rs_m = torch.randn((1, vh, kd, vd), dtype=torch.float32, device=dev) * 0.05
        cs_seq = cs_m.clone()
        rs_seq = rs_m.clone()
        sc0 = torch.empty_like(cs_m)
        sc1 = torch.empty_like(cs_m) if tm == 3 else None
        sr0 = torch.empty_like(rs_m)
        sr1 = torch.empty_like(rs_m) if tm == 3 else None
        out_m = torch.empty((tm, vh * vd), dtype=torch.bfloat16, device=dev)
        hip.launch_gdn_conv1d_recurrence_gated_norm_multiT(
            gi_m, cs_m, sc0, sc1, cw, cb, A_log, dt_bias, norm_w, rs_m, sr0, sr1, out_m,
            tm, kh, vh, kd, vd, 4, 4, True,
            splits_g[0], splits_g[0] + splits_g[1], splits_g[0] + splits_g[1] + splits_g[2], 1e-6, False,
        )
        out_seq = torch.empty_like(out_m)
        rs_t0_ref = sc_t0_ref = None
        for ti in range(tm):
            hip.launch_gdn_conv1d_recurrence_gated_norm_t1(
                gi_m[ti : ti + 1], cs_seq, cw, cb, A_log, dt_bias, norm_w, rs_seq, out_seq[ti : ti + 1],
                kh, vh, kd, vd, 4, 4, True,
                splits_g[0], splits_g[0] + splits_g[1], splits_g[0] + splits_g[1] + splits_g[2], 1e-6, False,
            )
            if ti == 0:
                rs_t0_ref = rs_seq.clone()
                sc_t0_ref = cs_seq.clone()
        o_err = (out_m.float() - out_seq.float()).abs().max().item()
        f_err = (rs_m - rs_seq).abs().max().item()
        s0_err = (sr0 - rs_t0_ref).abs().max().item()
        c0_err = (sc0.float() - sc_t0_ref.float()).abs().max().item()
        assert o_err < 0.02 and f_err < 1e-5 and s0_err < 1e-5 and c0_err == 0.0, (
            f"gdn_multiT(T={tm}) mismatch: o={o_err}, f={f_err}, s0={s0_err}, c0={c0_err}"
        )
        print(f"  [gdn_multiT T={tm}]   out_err={o_err:.5f}, rec_t0_err={s0_err:.6f}, conv_t0_err={c0_err:.5f}, final_err={f_err:.6f}")

    # 11f. Micro-benchmark lm_head T=2 vs T=1 and GDN 30L T=2
    q4_lm_b = HipQ4Linear.from_weight_tensor(torch.randn((248320, 2048), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    x_lm1 = torch.randn((1, 2048), dtype=torch.bfloat16, device=dev)
    x_lm2 = torch.randn((2, 2048), dtype=torch.bfloat16, device=dev)
    o_lm1 = torch.empty((1, 248320), dtype=torch.bfloat16, device=dev)
    o_lm2 = torch.empty((2, 248320), dtype=torch.bfloat16, device=dev)
    for _ in range(10):
        hip.launch_q4_gemv(q4_lm_b.qw, q4_lm_b.sm, x_lm1, o_lm1)
        hip.launch_q4_gemv(q4_lm_b.qw, q4_lm_b.sm, x_lm2, o_lm2)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40): hip.launch_q4_gemv(q4_lm_b.qw, q4_lm_b.sm, x_lm1, o_lm1)
    torch.cuda.synchronize()
    lm_t1_ms = (time.perf_counter() - t0) * 1000.0 / 40
    t0 = time.perf_counter()
    for _ in range(40): hip.launch_q4_gemv(q4_lm_b.qw, q4_lm_b.sm, x_lm2, o_lm2)
    torch.cuda.synchronize()
    lm_t2_ms = (time.perf_counter() - t0) * 1000.0 / 40

    gi_b = torch.randn((2, sum(splits_g)), dtype=torch.bfloat16, device=dev) * 0.3
    for _ in range(15):
        hip.launch_gdn_conv1d_recurrence_gated_norm_multiT(
            gi_b, cs_m, sc0, None, cw, cb, A_log, dt_bias, norm_w, rs_m, sr0, None, out_m[:2],
            2, kh, vh, kd, vd, 4, 4, True, splits_g[0], splits_g[0] + splits_g[1], splits_g[0] + splits_g[1] + splits_g[2], 1e-6, False,
        )
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(120):
        hip.launch_gdn_conv1d_recurrence_gated_norm_multiT(
            gi_b, cs_m, sc0, None, cw, cb, A_log, dt_bias, norm_w, rs_m, sr0, None, out_m[:2],
            2, kh, vh, kd, vd, 4, 4, True, splits_g[0], splits_g[0] + splits_g[1], splits_g[0] + splits_g[1] + splits_g[2], 1e-6, False,
        )
    torch.cuda.synchronize()
    gdn_t2_ms30 = (time.perf_counter() - t0) * 1000.0 / 120 * 30
    print(f"  [speed Stage3]     lm_head: T=1 {lm_t1_ms:.2f}ms, T=2 {lm_t2_ms:.2f}ms | GDN 30L fused T=2: {gdn_t2_ms30:.2f}ms")

    # 12. Stage 4A Parity & Speed Tests (_pq, moe_dedup_t2, indexed_argmax, C99 dispatcher)
    pq_qx = torch.empty((2, 8192), dtype=torch.int8, device=dev)
    pq_csc = torch.empty((2, 256), dtype=torch.float32, device=dev)
    pq_csum = torch.empty((2, 256), dtype=torch.float32, device=dev)

    # 12a. _pq GEMV parity vs non-_pq (v1: 12352x2048, v2: 248320x2048) for T=1 and T=2
    q4_gin_b = HipQ4Linear.from_weight_tensor(torch.randn((12352, 2048), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    o_gin_ref = torch.empty((2, 12352), dtype=torch.bfloat16, device=dev)
    o_gin_pq = torch.empty((2, 12352), dtype=torch.bfloat16, device=dev)
    o_lm_pq1 = torch.empty((1, 248320), dtype=torch.bfloat16, device=dev)
    o_lm_pq2 = torch.empty((2, 248320), dtype=torch.bfloat16, device=dev)
    for tm in (1, 2):
        xm = x_lm1 if tm == 1 else x_lm2
        hip.launch_q4_gemv(q4_gin_b.qw, q4_gin_b.sm, xm, o_gin_ref[:tm])
        hip.launch_quantize_bf16_g32(xm, pq_qx, pq_csc, pq_csum, tm, 2048)
        hip.launch_q4_gemv_pq(q4_gin_b.qw, q4_gin_b.sm, pq_qx, pq_csc, pq_csum, o_gin_pq[:tm], tm, 2048)
        err_v1 = (o_gin_ref[:tm].float() - o_gin_pq[:tm].float()).abs().max().item()
        assert err_v1 == 0.0, f"q4_g32_gemv_t{tm}_v1_pq parity failed: err={err_v1}"

        o_l_ref = o_lm1 if tm == 1 else o_lm2
        o_l_pq = o_lm_pq1 if tm == 1 else o_lm_pq2
        hip.launch_q4_gemv(q4_lm_b.qw, q4_lm_b.sm, xm, o_l_ref)
        hip.launch_q4_gemv_pq(q4_lm_b.qw, q4_lm_b.sm, pq_qx, pq_csc, pq_csum, o_l_pq, tm, 2048)
        err_v2 = (o_l_ref.float() - o_l_pq.float()).abs().max().item()
        assert err_v2 == 0.0, f"q4_g32_gemv_t{tm}_v2_pq parity failed: err={err_v2}"

    # 12b. HC + SE _pq parity vs non-_pq for T=1 and T=2
    hc_norm_t = torch.randn((2, 8192), dtype=torch.bfloat16, device=dev)
    q4_hc_di = HipQ4Linear.from_weight_tensor(torch.randn((256 + 4, 8192), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    q4_hc_up = HipQ4Linear.from_weight_tensor(torch.randn((8192, 256), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    q4_se_gu = HipQ4Linear.from_weight_tensor(torch.randn((1024, 2048), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    da_ref = torch.empty((2, 256), dtype=torch.bfloat16, device=dev)
    da_pq = torch.empty((2, 256), dtype=torch.bfloat16, device=dev)
    inj_ref = torch.empty((2, 4), dtype=torch.bfloat16, device=dev)
    inj_pq = torch.empty((2, 4), dtype=torch.bfloat16, device=dev)
    mix_ref = torch.empty((2, 2048), dtype=torch.bfloat16, device=dev)
    mix_pq = torch.empty((2, 2048), dtype=torch.bfloat16, device=dev)
    se_ref = torch.empty((2, 512), dtype=torch.bfloat16, device=dev)
    se_pq = torch.empty((2, 512), dtype=torch.bfloat16, device=dev)
    for tm in (1, 2):
        hn_t = hc_norm_t[:tm]
        hip.launch_quantize_bf16_g32(hn_t, pq_qx, pq_csc, pq_csum, tm, 8192)
        if tm == 1:
            hip.launch_hc_q4_down_silu_inj_t1(q4_hc_di.qw, q4_hc_di.sm, hn_t, da_ref[:1], inj_ref[:1], 256, 4, 0.25, 1)
            hip.launch_hc_q4_down_silu_inj_t1_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, da_pq[:1], inj_pq[:1], 260, 8192, 256, 4, 0.25, 1)
            hip.launch_hc_q4_up_sigmoid_mix_t1(q4_hc_up.qw, q4_hc_up.sm, da_ref[:1], hn_t, mix_ref[:1], 4, 2048, 256)
            hip.launch_quantize_bf16_g32(da_pq[:1], pq_qx, pq_csc, pq_csum, 1, 256)
            hip.launch_hc_q4_up_sigmoid_mix_t1_pq(q4_hc_up.qw, q4_hc_up.sm, pq_qx, pq_csc, pq_csum, hn_t, mix_pq[:1], 4, 2048, 256)
            hip.launch_q4_gate_up_silu_t1(q4_se_gu.qw, q4_se_gu.sm, mix_ref[:1], se_ref[:1], 512, 2048)
            hip.launch_quantize_bf16_g32(mix_pq[:1], pq_qx, pq_csc, pq_csum, 1, 2048)
            hip.launch_q4_gate_up_silu_t1_pq(q4_se_gu.qw, q4_se_gu.sm, pq_qx, pq_csc, pq_csum, se_pq[:1], 512, 2048)
        else:
            hip.launch_hc_q4_down_silu_inj_t2(q4_hc_di.qw, q4_hc_di.sm, hn_t, da_ref, inj_ref, 256, 4, 0.25, 1)
            hip.launch_hc_q4_down_silu_inj_t2_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, da_pq, inj_pq, 260, 8192, 256, 4, 0.25, 1)
            hip.launch_hc_q4_up_sigmoid_mix_t2(q4_hc_up.qw, q4_hc_up.sm, da_ref, hn_t, mix_ref, 4, 2048, 256)
            hip.launch_quantize_bf16_g32(da_pq, pq_qx, pq_csc, pq_csum, 2, 256)
            hip.launch_hc_q4_up_sigmoid_mix_t2_pq(q4_hc_up.qw, q4_hc_up.sm, pq_qx, pq_csc, pq_csum, hn_t, mix_pq, 4, 2048, 256)
            hip.launch_q4_gate_up_silu_t2(q4_se_gu.qw, q4_se_gu.sm, mix_ref, se_ref, 512, 2048)
            hip.launch_quantize_bf16_g32(mix_pq, pq_qx, pq_csc, pq_csum, 2, 2048)
            hip.launch_q4_gate_up_silu_t2_pq(q4_se_gu.qw, q4_se_gu.sm, pq_qx, pq_csc, pq_csum, se_pq, 512, 2048)
        assert (da_ref[:tm].float() - da_pq[:tm].float()).abs().max().item() == 0.0
        assert (inj_ref[:tm].float() - inj_pq[:tm].float()).abs().max().item() == 0.0
        assert (mix_ref[:tm].float() - mix_pq[:tm].float()).abs().max().item() == 0.0
        assert (se_ref[:tm].float() - se_pq[:tm].float()).abs().max().item() == 0.0
    print(f"  [pq parity T=1/2]  max_err=0.00000 (v1/v2 GEMV + HC down/up + SE gate_up)")

    # 12c. moe_dedup_t2 parity + speed (reusing valid pack_q3_g128_interleaved q3_m)
    E_d, H_d, I_d, K_d = e_m, h_m, i_m, k_m
    exps_d = q3_m
    dedup_t = (
        torch.empty((32,), dtype=torch.int32, device=dev),
        torch.empty((32,), dtype=torch.int32, device=dev),
        torch.empty((32,), dtype=torch.int32, device=dev),
        torch.empty((1,), dtype=torch.int32, device=dev),
    )
    w_d = torch.softmax(torch.randn((2 * K_d,), dtype=torch.float32, device=dev), dim=0)
    act_d = torch.empty((2 * K_d, I_d), dtype=torch.float32, device=dev)
    out_m_ref = torch.empty((2, H_d), dtype=torch.bfloat16, device=dev)
    out_m_ded = torch.empty((2, H_d), dtype=torch.bfloat16, device=dev)
    slots_cases = {
        "8u": torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32, device=dev),
        "8u_rev": torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0], dtype=torch.int32, device=dev),
        "12u": torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 0, 2, 4, 6, 8, 9, 10, 11], dtype=torch.int32, device=dev),
        "16u": torch.arange(16, dtype=torch.int32, device=dev),
    }
    max_ded_err = 0.0
    for cname, s_ids in slots_cases.items():
        hip.launch_moe_q3(exps_d._gu_qw_ptrs, exps_d._gu_sm_ptrs, exps_d._dn_qw_ptrs, exps_d._dn_sm_ptrs, s_ids, w_d, x_lm2, act_d, out_m_ref, 2, K_d, H_d, I_d, dedup_bufs=None)
        hip.launch_moe_q3(exps_d._gu_qw_ptrs, exps_d._gu_sm_ptrs, exps_d._dn_qw_ptrs, exps_d._dn_sm_ptrs, s_ids, w_d, x_lm2, act_d, out_m_ded, 2, K_d, H_d, I_d, dedup_bufs=dedup_t)
        d_err = (out_m_ref.float() - out_m_ded.float()).abs().max().item()
        max_ded_err = max(max_ded_err, d_err)
        assert d_err == 0.0, f"moe_dedup_t2({cname}) parity failed: err={d_err}"
    # Verify router_softmax_topk_se_gate_t2_dedup matches router_multiT + moe_dedup_t2
    r_raw_d = torch.randn((2, 257), dtype=torch.bfloat16, device=dev)
    ri_ref = torch.empty((16,), dtype=torch.int32, device=dev); rw_ref = torch.empty((16,), dtype=torch.float32, device=dev); sg_ref = torch.empty((2,), dtype=torch.float32, device=dev)
    ri_ded = torch.empty((16,), dtype=torch.int32, device=dev); rw_ded = torch.empty((16,), dtype=torch.float32, device=dev); sg_ded = torch.empty((2,), dtype=torch.float32, device=dev)
    dedup_r = tuple(torch.empty_like(t) for t in dedup_t)
    hip.launch_router_topk_se_gate_multiT(r_raw_d, ri_ref, rw_ref, sg_ref, 2, 256, 8, True)
    pd0, pd1, pd2, pd3, pd4, ak_d = (
        ctypes.c_void_p(ri_ref.data_ptr()), ctypes.c_void_p(dedup_r[0].data_ptr()),
        ctypes.c_void_p(dedup_r[1].data_ptr()), ctypes.c_void_p(dedup_r[2].data_ptr()),
        ctypes.c_void_p(dedup_r[3].data_ptr()), ctypes.c_int(8),
    )
    p_d_args = (ctypes.c_void_p * 6)(
        ctypes.addressof(pd0), ctypes.addressof(pd1), ctypes.addressof(pd2),
        ctypes.addressof(pd3), ctypes.addressof(pd4), ctypes.addressof(ak_d),
    )
    hip.hip.hipModuleLaunchKernel(hip.funcs["moe_dedup_t2"], 1, 1, 1, 32, 1, 1, 0, hip._stream(), p_d_args, None)
    hip.launch_router_topk_dedup_t2(r_raw_d, ri_ded, rw_ded, sg_ded, dedup_t, 256, 8, True)
    assert torch.equal(ri_ref, ri_ded) and torch.equal(rw_ref, rw_ded) and torch.equal(sg_ref, sg_ded)
    nu_r = int(dedup_r[3].item())
    assert int(dedup_t[3].item()) == nu_r and torch.equal(dedup_r[0][:nu_r], dedup_t[0][:nu_r]) and torch.equal(dedup_r[1][:nu_r], dedup_t[1][:nu_r]) and torch.equal(dedup_r[2][:nu_r], dedup_t[2][:nu_r])
    torch.cuda.synchronize()
    tm_nod0 = time.perf_counter()
    for _ in range(40):
        hip.launch_moe_q3(exps_d._gu_qw_ptrs, exps_d._gu_sm_ptrs, exps_d._dn_qw_ptrs, exps_d._dn_sm_ptrs, slots_cases["8u"], w_d, x_lm2, act_d, out_m_ref, 2, K_d, H_d, I_d, dedup_bufs=None)
    torch.cuda.synchronize()
    ms_noded = (time.perf_counter() - tm_nod0) * 1000.0 / 40
    tm_ded0 = time.perf_counter()
    for _ in range(40):
        hip.launch_moe_q3(exps_d._gu_qw_ptrs, exps_d._gu_sm_ptrs, exps_d._dn_qw_ptrs, exps_d._dn_sm_ptrs, slots_cases["8u"], w_d, x_lm2, act_d, out_m_ded, 2, K_d, H_d, I_d, dedup_bufs=dedup_t)
    torch.cuda.synchronize()
    ms_ded = (time.perf_counter() - tm_ded0) * 1000.0 / 40
    print(f"  [moe_dedup_t2]     max_err={max_ded_err:.5f} + router_t2_dedup exact_match=True | 8u: {ms_noded:.3f}ms -> {ms_ded:.3f}ms")

    # 12d. launch_q4_lm_head_indexed_argmax parity & speed (75K vs 248K)
    sub_ids_np = np.sort(np.random.default_rng(42).choice(248320, size=75000, replace=False)).astype(np.int32)
    sub_ids_t = torch.from_numpy(sub_ids_np).to(device=dev, dtype=torch.int32)
    blk_val_t = torch.empty((4096,), dtype=torch.float32, device=dev)
    blk_idx_t = torch.empty((4096,), dtype=torch.int32, device=dev)
    out_tok_t = torch.empty((1,), dtype=torch.int32, device=dev)
    hip.launch_q4_gemv(q4_lm_b.qw, q4_lm_b.sm, x_lm1, o_lm1)
    ref_pos = int(o_lm1[0, sub_ids_t.long()].float().argmax().item())
    ref_tok = int(sub_ids_np[ref_pos])
    hip.launch_q4_lm_head_indexed_argmax(
        q4_lm_b.qw, q4_lm_b.sm, x_lm1, pq_qx, pq_csc, pq_csum, sub_ids_t, len(sub_ids_np), blk_val_t, blk_idx_t, out_tok_t, 2048
    )
    got_tok = int(out_tok_t.item())
    assert got_tok == ref_tok, f"indexed_argmax mismatch: got={got_tok} vs ref={ref_tok}"
    for _ in range(10):
        hip.launch_q4_lm_head_indexed_argmax(
            q4_lm_b.qw, q4_lm_b.sm, x_lm1, pq_qx, pq_csc, pq_csum, sub_ids_t, len(sub_ids_np), blk_val_t, blk_idx_t, out_tok_t, 2048
        )
        hip.launch_quantize_bf16_g32(x_lm1, pq_qx, pq_csc, pq_csum, 1, 2048)
        hip.launch_q4_gemv_pq(q4_lm_b.qw, q4_lm_b.sm, pq_qx, pq_csc, pq_csum, o_lm_pq1, 1, 2048)
        hip.launch_quantize_bf16_g32(x_lm2, pq_qx, pq_csc, pq_csum, 2, 2048)
        hip.launch_q4_gemv_pq(q4_lm_b.qw, q4_lm_b.sm, pq_qx, pq_csc, pq_csum, o_lm_pq2, 2, 2048)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(40):
        hip.launch_q4_lm_head_indexed_argmax(
            q4_lm_b.qw, q4_lm_b.sm, x_lm1, pq_qx, pq_csc, pq_csum, sub_ids_t, len(sub_ids_np), blk_val_t, blk_idx_t, out_tok_t, 2048
        )
    torch.cuda.synchronize()
    idx_75k_ms = (time.perf_counter() - t0) * 1000.0 / 40
    t0 = time.perf_counter()
    for _ in range(40):
        hip.launch_quantize_bf16_g32(x_lm1, pq_qx, pq_csc, pq_csum, 1, 2048)
        hip.launch_q4_gemv_pq(q4_lm_b.qw, q4_lm_b.sm, pq_qx, pq_csc, pq_csum, o_lm_pq1, 1, 2048)
    torch.cuda.synchronize()
    lm_pq1_ms = (time.perf_counter() - t0) * 1000.0 / 40
    t0 = time.perf_counter()
    for _ in range(40):
        hip.launch_quantize_bf16_g32(x_lm2, pq_qx, pq_csc, pq_csum, 2, 2048)
        hip.launch_q4_gemv_pq(q4_lm_b.qw, q4_lm_b.sm, pq_qx, pq_csc, pq_csum, o_lm_pq2, 2, 2048)
    torch.cuda.synchronize()
    lm_pq2_ms = (time.perf_counter() - t0) * 1000.0 / 40
    print(f"  [indexed_argmax]   exact_match=True (tok={got_tok}) | 75K={idx_75k_ms:.2f}ms vs lm_pq T1={lm_pq1_ms:.2f}ms / T2={lm_pq2_ms:.2f}ms")

    # 12e. Opt #4 Unit Tests: 64-lane hc_down_pq, gdn_reg32, photon_mask_exact_lw_batch, add_broadcast_bf16
    da_pq1 = torch.empty((1, 256), dtype=torch.bfloat16, device=dev)
    inj_pq1 = torch.empty((1, 4), dtype=torch.bfloat16, device=dev)
    da_pq2 = torch.empty((2, 256), dtype=torch.bfloat16, device=dev)
    inj_pq2 = torch.empty((2, 4), dtype=torch.bfloat16, device=dev)
    da_pq_seq = torch.empty((2, 256), dtype=torch.bfloat16, device=dev)
    inj_pq_seq = torch.empty((2, 4), dtype=torch.bfloat16, device=dev)
    x_hcd = torch.randn((2, 8192), dtype=torch.bfloat16, device=dev) * 0.2
    q4_hcd_test = HipQ4Linear.from_weight_tensor(torch.randn((260, 8192), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    for ti in range(2):
        hip.launch_quantize_bf16_g32(x_hcd[ti : ti + 1], pq_qx, pq_csc, pq_csum, 1, 8192)
        hip.launch_hc_q4_down_silu_inj_t1_pq(q4_hcd_test.qw, q4_hcd_test.sm, pq_qx, pq_csc, pq_csum, da_pq_seq[ti : ti + 1], inj_pq_seq[ti : ti + 1], 260, 8192, 256, 4, 0.25, 1)
    hip.launch_quantize_bf16_g32(x_hcd, pq_qx, pq_csc, pq_csum, 2, 8192)
    hip.launch_hc_q4_down_silu_inj_t2_pq(q4_hcd_test.qw, q4_hcd_test.sm, pq_qx, pq_csc, pq_csum, da_pq2, inj_pq2, 260, 8192, 256, 4, 0.25, 1)
    hip.launch_hc_q4_down_silu_inj_t1(q4_hcd_test.qw, q4_hcd_test.sm, x_hcd[:1], da_pq1, inj_pq1, 256, 4, 0.25, 1)
    assert (da_pq2 - da_pq_seq).abs().max().item() == 0.0, "hc_down_t2_pq vs t1_pq x2 mismatch"
    assert (inj_pq2 - inj_pq_seq).abs().max().item() == 0.0, "hc_down_t2_pq inj vs t1_pq x2 mismatch"
    assert (da_pq1 - da_pq_seq[:1]).abs().max().item() == 0.0, "hc_down_t1_pq vs t1 mismatch"
    del q4_hcd_test

    rb_lw_a = torch.zeros((1, 1, 64), dtype=torch.float32, device=dev)
    rb_lw_b = torch.zeros((1, 1, 64), dtype=torch.float32, device=dev)
    rb_ptrs = torch.tensor([rb_lw_a.data_ptr(), rb_lw_b.data_ptr()], dtype=torch.int64, device=dev)
    rb_slots = torch.tensor([17, 42], dtype=torch.int32, device=dev)
    hip.launch_photon_mask_exact_lw_batch(rb_ptrs, rb_slots, 2)
    assert math.isinf(rb_lw_a[0, 0, 17].item()) and rb_lw_a[0, 0, 17].item() < 0.0 and rb_lw_a[0, 0, 16].item() == 0.0
    assert math.isinf(rb_lw_b[0, 0, 42].item()) and rb_lw_b[0, 0, 42].item() < 0.0 and rb_lw_b[0, 0, 41].item() == 0.0

    bc_h = torch.randn((2, 4, 2048), dtype=torch.bfloat16, device=dev)
    bc_ep = torch.randn((2, 2048), dtype=torch.bfloat16, device=dev)
    bc_ref = bc_h + bc_ep.view(2, 1, 2048)
    hip.launch_add_broadcast_bf16(bc_h, bc_ep, 2, 4, 2048)
    assert (bc_h.float() - bc_ref.float()).abs().max().item() == 0.0, "add_broadcast_bf16 mismatch"

    gdn_qk_b = torch.empty((4, 16 * 128), dtype=torch.float32, device=dev)
    cs_r1 = torch.randn((1, 8192, 4), dtype=torch.bfloat16, device=dev) * 0.2
    rs_r1 = torch.randn((1, 32, 128, 128), dtype=torch.float32, device=dev) * 0.05
    cs_r2, rs_r2 = cs_r1.clone(), rs_r1.clone()
    cs_r3, rs_r3 = cs_r1.clone(), rs_r1.clone()
    cw_r = torch.randn((8192, 4), dtype=torch.bfloat16, device=dev) * 0.1
    cb_r = torch.randn((8192,), dtype=torch.bfloat16, device=dev) * 0.05
    al_r = torch.zeros((32,), dtype=torch.float32, device=dev)
    db_r = torch.zeros((32,), dtype=torch.float32, device=dev)
    nw_r = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    gin_r = torch.randn((2, 12352), dtype=torch.bfloat16, device=dev) * 0.2
    gout_r1 = torch.empty((2, 4096), dtype=torch.bfloat16, device=dev)
    gout_r2 = torch.empty((2, 4096), dtype=torch.bfloat16, device=dev)
    gout_leg = torch.empty((2, 4096), dtype=torch.bfloat16, device=dev)
    sc0_r = torch.empty_like(cs_r1); sr0_r = torch.empty_like(rs_r1)
    for ti in range(2):
        hip.launch_gdn_reg32(gin_r[ti : ti + 1], cs_r1, None, cw_r, cb_r, gdn_qk_b, al_r, db_r, nw_r, rs_r1, None, gout_r1[ti : ti + 1], 1, 16, 32, 4, 4, True, 8192, 12288, 12320, 1e-6, False)
    hip.launch_gdn_reg32(gin_r, cs_r2, sc0_r, cw_r, cb_r, gdn_qk_b, al_r, db_r, nw_r, rs_r2, sr0_r, gout_r2, 2, 16, 32, 4, 4, True, 8192, 12288, 12320, 1e-6, False)
    hip.launch_gdn_conv1d_recurrence_gated_norm_multiT(gin_r, cs_r3, sc0_r.clone(), None, cw_r, cb_r, al_r, db_r, nw_r, rs_r3, sr0_r.clone(), None, gout_leg, 2, 16, 32, 128, 128, 4, 4, True, 8192, 12288, 12320, 1e-6, False)
    r32_seq_err = (gout_r2.float() - gout_r1.float()).abs().max().item()
    r32_leg_err = (gout_r2.float() - gout_leg.float()).abs().max().item()
    r32_state_err = (rs_r2 - rs_r1).abs().max().item()
    assert r32_seq_err == 0.0 and r32_state_err <= 1e-6, f"gdn_reg32 T=2 vs T=1x2 mismatch: out={r32_seq_err}, st={r32_state_err}"
    assert r32_leg_err <= 0.05, f"gdn_reg32 vs legacy mismatch: {r32_leg_err}"
    print(f"  [Opt #4 units]     hc_down_pq=0.00000 | gdn_reg32 T2_vs_T1x2={r32_seq_err:.5f} vs_legacy={r32_leg_err:.4f} | mask_batch/bcast=OK")

    # 12f. HipNativeDispatcher DLL build + sizeof check (5 structs) + C vs Python 2-layer & MTP parity
    c_dll = HipNativeDispatcher._load_or_build_dll()
    launch_fn_ptr = int(ctypes.cast(hip.hip.hipModuleLaunchKernel, ctypes.c_void_p).value or 0)
    assert launch_fn_ptr != 0
    # Synthetic 2-layer minimal test reusing tensors above
    n_c_layers = 2
    H_t, hc_c_t, d_out_t, se_i_t, n_exp_t, top_k_t, vocab_t = 2048, 4, 256, 512, 16, 8, 12352
    h0_b = torch.randn((2, 8192), dtype=torch.bfloat16, device=dev) * 0.2
    h0_init = h0_b.clone()
    h1_b = torch.empty_like(h0_b)
    hc_n_b = torch.empty_like(h0_b)
    hc_da_b = torch.empty((2, d_out_t), dtype=torch.bfloat16, device=dev)
    hc_inj_b = torch.empty((2, hc_c_t), dtype=torch.bfloat16, device=dev)
    hc_mix_b = torch.empty((2, H_t), dtype=torch.bfloat16, device=dev)
    gdn_in_b = torch.empty((2, 12352), dtype=torch.bfloat16, device=dev)
    gdn_core_b = torch.empty((2, 4096), dtype=torch.bfloat16, device=dev)
    blk_out_b = torch.empty((2, H_t), dtype=torch.bfloat16, device=dev)
    attn_qkv_b = torch.empty((2, 9216), dtype=torch.bfloat16, device=dev)
    q_rot_b = torch.empty((2, 16, 256), dtype=torch.bfloat16, device=dev)
    k_rot_b = torch.empty((2, 2, 256), dtype=torch.bfloat16, device=dev)
    attn_gated_b = torch.empty((2, 4096), dtype=torch.bfloat16, device=dev)
    mask_b = torch.empty((2, 256), dtype=torch.uint8, device=dev)
    router_b = torch.empty((2, n_exp_t + 1), dtype=torch.bfloat16, device=dev)
    topk_i_b = torch.empty((2 * top_k_t,), dtype=torch.int32, device=dev)
    topk_w_b = torch.empty((2 * top_k_t,), dtype=torch.float32, device=dev)
    se_gate_b = torch.empty((2,), dtype=torch.float32, device=dev)
    se_act_b = torch.empty((2, se_i_t), dtype=torch.bfloat16, device=dev)
    se_out_b = torch.empty((2, H_t), dtype=torch.bfloat16, device=dev)
    moe_act_b = torch.empty((2 * top_k_t, I_d), dtype=torch.float32, device=dev)
    moe_out_b = torch.empty((2, H_t), dtype=torch.bfloat16, device=dev)
    logits_c_b = torch.empty((2, vocab_t), dtype=torch.bfloat16, device=dev)
    q4_proj4k = HipQ4Linear.from_weight_tensor(torch.randn((2048, 4096), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    q4_qkv_b = HipQ4Linear.from_weight_tensor(torch.randn((9216, 2048), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    q4_se_dn = HipQ4Linear.from_weight_tensor(torch.randn((2048, 512), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    q4_fhc_di = HipQ4Linear.from_weight_tensor(torch.randn((d_out_t, 8192), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    i8_router = HipInt8Linear.from_weight_tensor(torch.randn((n_exp_t + 1, 2048), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    nw_t = torch.ones((hc_c_t * H_t,), dtype=torch.bfloat16, device=dev)
    qn_t = torch.ones((256,), dtype=torch.float32, device=dev)
    cos_t = torch.randn((2, 64), dtype=torch.bfloat16, device=dev)
    sin_t = torch.randn((2, 64), dtype=torch.bfloat16, device=dev)
    ek_t = torch.randn((2, 64, 256), dtype=torch.bfloat16, device=dev) * 0.1
    ev_t = torch.randn((2, 64, 256), dtype=torch.bfloat16, device=dev) * 0.1
    elw_t = torch.ones((2, 64), dtype=torch.float32, device=dev)
    elw_t[:, 16:] = 0.0
    cs_c = torch.randn((1, 8192, 4), dtype=torch.bfloat16, device=dev)
    rs_c = torch.randn((1, 32, 128, 128), dtype=torch.float32, device=dev) * 0.05
    sc0_c = torch.empty_like(cs_c)
    sr0_c = torch.empty_like(rs_c)
    cs_py, rs_py = cs_c.clone(), rs_c.clone()
    ek_py, ev_py, elw_py = ek_t.clone(), ev_t.clone(), elw_t.clone()
    cw_c = torch.randn((8192, 4), dtype=torch.bfloat16, device=dev) * 0.1
    cb_c = torch.zeros((8192,), dtype=torch.bfloat16, device=dev)
    A_log_c = torch.zeros((32,), dtype=torch.float32, device=dev)
    dt_bias_c = torch.zeros((32,), dtype=torch.float32, device=dev)
    nw_gdn_c = torch.ones((128,), dtype=torch.bfloat16, device=dev)

    fn_tbl = HipNativeDispatcher.build_func_table(hip)
    leaf_mask_b = torch.empty((2, 1024), dtype=torch.uint8, device=dev)
    ws_d = C_Q4WorkspaceDesc(
        h0=h0_b.data_ptr(), h1=h1_b.data_ptr(), hc_norm=hc_n_b.data_ptr(), hc_da=hc_da_b.data_ptr(),
        hc_inj=hc_inj_b.data_ptr(), hc_mix=hc_mix_b.data_ptr(), gdn_in=gdn_in_b.data_ptr(), gdn_core=gdn_core_b.data_ptr(),
        blk_out=blk_out_b.data_ptr(), attn_qkv=attn_qkv_b.data_ptr(), q_rot=q_rot_b.data_ptr(), k_rot=k_rot_b.data_ptr(),
        attn_gated=attn_gated_b.data_ptr(), open_g_mask=mask_b.data_ptr(), open_leaf_mask=leaf_mask_b.data_ptr(), router=router_b.data_ptr(),
        topk_i=topk_i_b.data_ptr(), topk_w=topk_w_b.data_ptr(), se_gate=se_gate_b.data_ptr(),
        se_act=se_act_b.data_ptr(), se_out=se_out_b.data_ptr(), moe_act=moe_act_b.data_ptr(), moe_out=moe_out_b.data_ptr(),
        pq_qx=pq_qx.data_ptr(), pq_csc=pq_csc.data_ptr(), pq_csum=pq_csum.data_ptr(),
        dedup_slots=dedup_t[0].data_ptr(), dedup_c0=dedup_t[1].data_ptr(), dedup_c1=dedup_t[2].data_ptr(), dedup_nu=dedup_t[3].data_ptr(),
        logits=logits_c_b.data_ptr(), fhc_nw=nw_t.data_ptr(), fhc_di_qw=q4_fhc_di.qw.data_ptr(), fhc_di_sm=q4_fhc_di.sm.data_ptr(),
        fhc_up_qw=q4_hc_up.qw.data_ptr(), fhc_up_sm=q4_hc_up.sm.data_ptr(), lm_qw=q4_gin_b.qw.data_ptr(), lm_sm=q4_gin_b.sm.data_ptr(),
        gdn_qk=gdn_qk_b.data_ptr(),
        H=H_t, hc_c=hc_c_t, f_d_out=d_out_t, lm_vocab=vocab_t, rotary_dim=64,
        open_g_mask_stride=256, gdn_in_stride=12352, attn_qkv_stride=9216, attn_nqh_hd=4096, attn_k_rot_stride_elems=512,
        n_layers=n_c_layers, open_leaf_mask_stride=1024, f_eps=1e-6, f_inv_hc=0.25,
    )
    l_arr = (C_Q4LayerDesc * n_c_layers)()
    for li_t in range(n_c_layers):
        ld_t = l_arr[li_t]
        ld_t.ahc_nw = nw_t.data_ptr(); ld_t.ahc_di_qw = q4_hc_di.qw.data_ptr(); ld_t.ahc_di_sm = q4_hc_di.sm.data_ptr()
        ld_t.ahc_up_qw = q4_hc_up.qw.data_ptr(); ld_t.ahc_up_sm = q4_hc_up.sm.data_ptr()
        ld_t.ahc_d_out = d_out_t; ld_t.ahc_di_out_f = d_out_t + 4; ld_t.ahc_eps = 1e-6; ld_t.ahc_inv_hc = 0.25
        ld_t.mhc_nw = nw_t.data_ptr(); ld_t.mhc_di_qw = q4_hc_di.qw.data_ptr(); ld_t.mhc_di_sm = q4_hc_di.sm.data_ptr()
        ld_t.mhc_up_qw = q4_hc_up.qw.data_ptr(); ld_t.mhc_up_sm = q4_hc_up.sm.data_ptr()
        ld_t.mhc_d_out = d_out_t; ld_t.mhc_di_out_f = d_out_t + 4; ld_t.mhc_eps = 1e-6; ld_t.mhc_inv_hc = 0.25
        ld_t.router_w8 = i8_router.w_int8.data_ptr(); ld_t.router_sc = i8_router.row_scale.data_ptr()
        ld_t.n_exp = n_exp_t; ld_t.top_k = top_k_t; ld_t.norm_topk = 1
        ld_t.se_gu_qw = q4_se_gu.qw.data_ptr(); ld_t.se_gu_sm = q4_se_gu.sm.data_ptr()
        ld_t.se_dn_qw = q4_se_dn.qw.data_ptr(); ld_t.se_dn_sm = q4_se_dn.sm.data_ptr(); ld_t.se_i = se_i_t
        ld_t.moe_i = I_d; ld_t.moe_gu_qw_ptrs = exps_d._gu_qw_ptrs.data_ptr(); ld_t.moe_gu_sm_ptrs = exps_d._gu_sm_ptrs.data_ptr()
        ld_t.moe_dn_qw_ptrs = exps_d._dn_qw_ptrs.data_ptr(); ld_t.moe_dn_sm_ptrs = exps_d._dn_sm_ptrs.data_ptr()
        ld_t.next_nw = nw_t.data_ptr(); ld_t.next_eps = 1e-6
        if li_t == 0:
            ld_t.is_lin = 1; ld_t.gdn_idx = 0; ld_t.attn_idx = -1
            ld_t.blk_a_qw = q4_gin_b.qw.data_ptr(); ld_t.blk_a_sm = q4_gin_b.sm.data_ptr(); ld_t.blk_a_out_f = 12352
            ld_t.blk_b_qw = q4_proj4k.qw.data_ptr(); ld_t.blk_b_sm = q4_proj4k.sm.data_ptr(); ld_t.blk_b_in_f = 4096
            ld_t.gdn_conv_w = cw_c.data_ptr(); ld_t.gdn_conv_b = cb_c.data_ptr()
            ld_t.gdn_A_log = A_log_c.data_ptr(); ld_t.gdn_dt_bias = dt_bias_c.data_ptr(); ld_t.gdn_norm_w = nw_gdn_c.data_ptr()
            ld_t.gdn_norm_eps = 1e-6; ld_t.gdn_use_sig = 0
            ld_t.gdn_kh = 16; ld_t.gdn_vh = 32; ld_t.gdn_kd = 128; ld_t.gdn_vd = 128
            ld_t.gdn_state_len = 4; ld_t.gdn_ksz = 4; ld_t.gdn_apply_silu = 1
            ld_t.gdn_z_off = 8192; ld_t.gdn_b_off = 12288; ld_t.gdn_a_off = 12320
        else:
            ld_t.is_lin = 0; ld_t.gdn_idx = -1; ld_t.attn_idx = 0
            ld_t.blk_a_qw = q4_qkv_b.qw.data_ptr(); ld_t.blk_a_sm = q4_qkv_b.sm.data_ptr(); ld_t.blk_a_out_f = 9216
            ld_t.blk_b_qw = q4_proj4k.qw.data_ptr(); ld_t.blk_b_sm = q4_proj4k.sm.data_ptr(); ld_t.blk_b_in_f = 4096
            ld_t.attn_q_out = 8192; ld_t.attn_k_out = 512; ld_t.attn_hd = 256; ld_t.attn_nqh = 16; ld_t.attn_nkvh = 2
            ld_t.attn_scaling = 0.0625; ld_t.attn_q_nw = qn_t.data_ptr(); ld_t.attn_k_nw = qn_t.data_ptr(); ld_t.attn_qk_eps = 1e-6
    ad_arr = (C_Q4AttnDynDesc * 1)(C_Q4AttnDynDesc(
        exact_k=ek_t.data_ptr(), exact_v=ev_t.data_ptr(), exact_lw=elw_t.data_ptr(),
        l1_kv=0, l1_meta=0, l2_k=0, l2_v=0, l2_lw=0, l2_r=0, leaf_kv=0,
        wpos0=16, wpos1=17, exact_cap=64, num_l1=0, cap_l1=0, a1=16, num_l2=0, cap_l2=0, a2=64,
        l2_group_blocks=4, tail_l1_start=0, k_open=0, open_to_leaf=0, k_leaf=0, leaf_block_size=16, pad1=0,
        radius_gamma=0.25, pad0=0.0,
    ))
    l1_kv_c = torch.randn((2, 8, 16, 512), dtype=torch.bfloat16, device=dev) * 0.1
    l1_meta_c = torch.empty((2, 8, 2, 16), dtype=torch.float32, device=dev)
    l1_meta_c[:, :, 0, :] = 1.0
    l1_meta_c[:, :, 1, :] = 0.2
    l2_k_c = torch.randn((2, 2, 64, 256), dtype=torch.bfloat16, device=dev) * 0.1
    l2_v_c = torch.randn((2, 2, 64, 256), dtype=torch.bfloat16, device=dev) * 0.1
    l2_lw_c = torch.ones((2, 2, 64), dtype=torch.float32, device=dev)
    l2_r_c = torch.full((2, 2, 64), 0.2, dtype=torch.float32, device=dev)
    leaf_kv_c = torch.randn((2, 8, 16, 512), dtype=torch.bfloat16, device=dev) * 0.1
    ad_leaf_arr = (C_Q4AttnDynDesc * 1)(C_Q4AttnDynDesc(
        exact_k=ek_t.data_ptr(), exact_v=ev_t.data_ptr(), exact_lw=elw_t.data_ptr(),
        l1_kv=l1_kv_c.data_ptr(), l1_meta=l1_meta_c.data_ptr(),
        l2_k=l2_k_c.data_ptr(), l2_v=l2_v_c.data_ptr(), l2_lw=l2_lw_c.data_ptr(), l2_r=l2_r_c.data_ptr(),
        leaf_kv=leaf_kv_c.data_ptr(),
        wpos0=16, wpos1=17, exact_cap=64, num_l1=8, cap_l1=8, a1=16, num_l2=2, cap_l2=2, a2=64,
        l2_group_blocks=4, tail_l1_start=8, k_open=1, open_to_leaf=1, k_leaf=2, leaf_block_size=16, pad1=0,
        radius_gamma=0.25, pad0=0.0,
    ))
    gr_arr = (ctypes.c_uint64 * 1)(rs_c.data_ptr())
    gc_arr = (ctypes.c_uint64 * 1)(cs_c.data_ptr())
    gsr_arr = (ctypes.c_uint64 * 1)(sr0_c.data_ptr())
    gsc_arr = (ctypes.c_uint64 * 1)(sc0_c.data_ptr())
    s_ptr = int(torch.cuda.current_stream().cuda_stream)

    for use_leaf in (False, True):
        cur_ad = ad_leaf_arr if use_leaf else ad_arr
        for tm in (1, 2):
            h0_b.copy_(h0_init)
            cs_c.copy_(cs_py); rs_c.copy_(rs_py)
            ek_t.copy_(ek_py); ev_t.copy_(ev_py); elw_t.copy_(elw_py)
            rc_c = c_dll.q4_dispatch_layers(
                launch_fn_ptr, s_ptr, ctypes.byref(fn_tbl), ctypes.byref(ws_d),
                l_arr, cur_ad, gr_arr, gc_arr, gsr_arr, gsc_arr,
                cos_t.data_ptr(), sin_t.data_ptr(), 0, 2, tm, 0, 1,
            )
            assert rc_c == 0, f"q4_dispatch_layers(T={tm}, leaf={use_leaf}) returned rc={rc_c}"
            c_out = logits_c_b[:tm].clone()

            # Run equivalent Python sequence from identical initial state
            cs_run, rs_run = cs_py.clone(), rs_py.clone()
            ek_run, ev_run, elw_run = ek_py.clone(), ev_py.clone(), elw_py.clone()
            sc0_run, sr0_run = torch.empty_like(cs_run), torch.empty_like(rs_run)
            h_c = h0_init[:tm].clone()
            h_n = torch.empty_like(h_c)
            nready = False
            for li_t in range(2):
                if not nready:
                    hip.launch_hc_group_rmsnorm(h_c, nw_t, hc_n_b[:tm], 4, H_t, 1e-6)
                hip.launch_quantize_bf16_g32(hc_n_b[:tm], pq_qx, pq_csc, pq_csum, tm, 8192)
                if tm == 1:
                    hip.launch_hc_q4_down_silu_inj_t1_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b[:1], hc_inj_b[:1], d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
                    hip.launch_hc_q4_up_sigmoid_mix_t1(q4_hc_up.qw, q4_hc_up.sm, hc_da_b[:1], hc_n_b[:1], hc_mix_b[:1], 4, H_t, d_out_t)
                else:
                    hip.launch_hc_q4_down_silu_inj_t2_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b, hc_inj_b, d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
                    hip.launch_hc_q4_up_sigmoid_mix_t2(q4_hc_up.qw, q4_hc_up.sm, hc_da_b, hc_n_b, hc_mix_b, 4, H_t, d_out_t)
                if li_t == 0:
                    hip.launch_q4_gemv(q4_gin_b.qw, q4_gin_b.sm, hc_mix_b[:tm], gdn_in_b[:tm])
                    hip.launch_gdn_reg32(gdn_in_b[:tm], cs_run, (sc0_run if tm == 2 else None), cw_c, cb_c, gdn_qk_b, A_log_c, dt_bias_c, nw_gdn_c, rs_run, (sr0_run if tm == 2 else None), gdn_core_b[:tm], tm, 16, 32, 4, 4, True, 8192, 12288, 12320, 1e-6, False)
                    hip.launch_q4_gemv(q4_proj4k.qw, q4_proj4k.sm, gdn_core_b[:tm], blk_out_b[:tm])
                else:
                    hip.launch_q4_gemv(q4_qkv_b.qw, q4_qkv_b.sm, hc_mix_b[:tm], attn_qkv_b[:tm])
                    if tm == 1:
                        hip.launch_attn_rmsnorm_rope_t1(attn_qkv_b[:1], qn_t, qn_t, cos_t[0], sin_t[0], q_rot_b[0], k_rot_b[0], 16, 2, 256, 64, 1e-6)
                    else:
                        hip.launch_attn_rmsnorm_rope_multiT(attn_qkv_b, qn_t, qn_t, cos_t, sin_t, q_rot_b, k_rot_b, 2, 16, 2, 256, 64, 1e-6)
                    for ti_t in range(tm):
                        if use_leaf:
                            hip.launch_attn_photon_l2_route_t1(q_rot_b[ti_t], l2_k_c, l2_r_c, mask_b, 2, 8, 256, 2, 2, 64, 1, 0.0625, 0.25)
                            hip.launch_attn_photon_l1_leaf_route_t1(q_rot_b[ti_t], l1_kv_c, l1_meta_c, mask_b, leaf_mask_b, 2, 8, 256, 8, 8, 16, 2, 4, 8, 2, 0.0625, 0.25)
                            hip.launch_attn_photon_gqa_leaf_gate_t1(q_rot_b[ti_t], k_rot_b[ti_t], attn_qkv_b[ti_t:ti_t+1], ek_run, ev_run, elw_run, l1_kv_c, l1_meta_c, leaf_kv_c, l2_k_c, l2_v_c, l2_lw_c, mask_b, leaf_mask_b, attn_gated_b[ti_t:ti_t+1], 16, 2, 256, 64, 16 + ti_t, 8, 8, 16, 2, 2, 64, 4, 8, 16, 8192, 512, 0.0625)
                        else:
                            hip.launch_attn_photon_gqa_gate_t1(q_rot_b[ti_t], k_rot_b[ti_t], attn_qkv_b[ti_t:ti_t+1], ek_run, ev_run, elw_run, None, None, None, None, None, None, attn_gated_b[ti_t:ti_t+1], 16, 2, 256, 64, 16 + ti_t, 0, 0, 16, 0, 0, 64, 4, 0, 8192, 512, 0.0625)
                    hip.launch_q4_gemv(q4_proj4k.qw, q4_proj4k.sm, attn_gated_b[:tm], blk_out_b[:tm])
                if tm == 1:
                    hip.launch_hc_residual_inject_rmsnorm_t1(h_c, blk_out_b[:1], hc_inj_b[:1], nw_t, h_n, hc_n_b[:1], 4, H_t, 1e-6)
                    hip.launch_quantize_bf16_g32(hc_n_b[:1], pq_qx, pq_csc, pq_csum, 1, 8192)
                    hip.launch_hc_q4_down_silu_inj_t1_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b[:1], hc_inj_b[:1], d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
                    hip.launch_hc_q4_up_sigmoid_mix_t1(q4_hc_up.qw, q4_hc_up.sm, hc_da_b[:1], hc_n_b[:1], hc_mix_b[:1], 4, H_t, d_out_t)
                else:
                    hip.launch_hc_residual_inject_rmsnorm_multiT(h_c, blk_out_b, hc_inj_b, nw_t, h_n, hc_n_b, 2, 4, H_t, 1e-6)
                    hip.launch_quantize_bf16_g32(hc_n_b, pq_qx, pq_csc, pq_csum, 2, 8192)
                    hip.launch_hc_q4_down_silu_inj_t2_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b, hc_inj_b, d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
                    hip.launch_hc_q4_up_sigmoid_mix_t2(q4_hc_up.qw, q4_hc_up.sm, hc_da_b, hc_n_b, hc_mix_b, 4, H_t, d_out_t)
                hip.launch_int8_gemv(i8_router.w_int8, i8_router.row_scale, hc_mix_b[:tm], router_b[:tm])
                if tm == 1:
                    hip.launch_router_topk_se_gate(router_b[:1], topk_i_b[:top_k_t], topk_w_b[:top_k_t], se_gate_b[:1], n_exp_t, top_k_t, True)
                    hip.launch_q4_gate_up_silu_t1(q4_se_gu.qw, q4_se_gu.sm, hc_mix_b[:1], se_act_b[:1], se_i_t, H_t)
                else:
                    hip.launch_router_topk_se_gate_multiT(router_b, topk_i_b, topk_w_b, se_gate_b, 2, n_exp_t, top_k_t, True)
                    hip.launch_q4_gate_up_silu_t2(q4_se_gu.qw, q4_se_gu.sm, hc_mix_b, se_act_b, se_i_t, H_t)
                hip.launch_q4_gemv(q4_se_dn.qw, q4_se_dn.sm, se_act_b[:tm], se_out_b[:tm])
                hip.launch_moe_q3(exps_d._gu_qw_ptrs, exps_d._gu_sm_ptrs, exps_d._dn_qw_ptrs, exps_d._dn_sm_ptrs, topk_i_b[:tm*top_k_t], topk_w_b[:tm*top_k_t], hc_mix_b[:tm], moe_act_b[:tm*top_k_t], moe_out_b[:tm], tm, top_k_t, H_t, I_d, dedup_bufs=(dedup_t if tm == 2 else None))
                if tm == 1:
                    hip.launch_hc_residual_inject_moe_rmsnorm_t1(h_n, moe_out_b[:1], se_out_b[:1], se_gate_b[:1], hc_inj_b[:1], nw_t, h_c, hc_n_b[:1], 4, H_t, 1e-6)
                else:
                    hip.launch_hc_residual_inject_moe_rmsnorm_multiT(h_n, moe_out_b, se_out_b, se_gate_b, hc_inj_b, nw_t, h_c, hc_n_b, 2, 4, H_t, 1e-6)
                nready = True
            hip.launch_quantize_bf16_g32(hc_n_b[:tm], pq_qx, pq_csc, pq_csum, tm, 8192)
            if tm == 1:
                hip.launch_hc_q4_down_silu_inj_t1_pq(q4_fhc_di.qw, q4_fhc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b[:1], None, d_out_t, 8192, d_out_t, 4, 0.25, 0)
                hip.launch_hc_q4_up_sigmoid_mix_t1(q4_hc_up.qw, q4_hc_up.sm, hc_da_b[:1], hc_n_b[:1], hc_mix_b[:1], 4, H_t, d_out_t)
            else:
                hip.launch_hc_q4_down_silu_inj_t2_pq(q4_fhc_di.qw, q4_fhc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b, None, d_out_t, 8192, d_out_t, 4, 0.25, 0)
                hip.launch_hc_q4_up_sigmoid_mix_t2(q4_hc_up.qw, q4_hc_up.sm, hc_da_b, hc_n_b, hc_mix_b, 4, H_t, d_out_t)
            hip.launch_quantize_bf16_g32(hc_mix_b[:tm], pq_qx, pq_csc, pq_csum, tm, H_t)
            hip.launch_q4_gemv_pq(q4_gin_b.qw, q4_gin_b.sm, pq_qx, pq_csc, pq_csum, logits_c_b[:tm], tm, H_t)
            assert not torch.isnan(c_out).any() and not torch.isnan(logits_c_b[:tm]).any(), f"NaN in dispatcher output (T={tm}, leaf={use_leaf})"
            c_py_err = (c_out.float() - logits_c_b[:tm].float()).abs().max().item()
            assert c_py_err == 0.0, f"C vs Python dispatcher mismatch (T={tm}, leaf={use_leaf}): err={c_py_err}"

    # 12g. q4_dispatch_mtp_step C99 vs Python parity test (T=1, 2)
    q4_2k = HipQ4Linear.from_weight_tensor(torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev) * 0.02, device=dev)
    mtp_sv_ids = torch.randperm(vocab_t, dtype=torch.int32, device=dev)[:1024].contiguous()
    mtp_en = torch.empty((2, H_t), dtype=torch.bfloat16, device=dev)
    mtp_ep = torch.empty((2, H_t), dtype=torch.bfloat16, device=dev)
    mtp_hn = torch.empty((2, 8192), dtype=torch.bfloat16, device=dev)
    mtp_fhc_n = torch.empty((1, 8192), dtype=torch.bfloat16, device=dev)
    mtp_fhc_da = torch.empty((1, d_out_t), dtype=torch.bfloat16, device=dev)
    mtp_fhc_mix = torch.empty((1, H_t), dtype=torch.bfloat16, device=dev)
    mtp_blk_val = torch.empty((256,), dtype=torch.float32, device=dev)
    mtp_blk_idx = torch.empty((256,), dtype=torch.int32, device=dev)
    mtp_out_tok = torch.empty((1,), dtype=torch.int32, device=dev)
    mtp_py_tok = torch.empty((1,), dtype=torch.int32, device=dev)
    kv_k_init = torch.randn((1, 2, 64, 256), dtype=torch.bfloat16, device=dev) * 0.1
    kv_v_init = torch.randn((1, 2, 64, 256), dtype=torch.bfloat16, device=dev) * 0.1
    kv_k_c = torch.empty_like(kv_k_init); kv_v_c = torch.empty_like(kv_v_init)
    kv_k_p = torch.empty_like(kv_k_init); kv_v_p = torch.empty_like(kv_v_init)
    emb_mtp = torch.randn((2, H_t), dtype=torch.bfloat16, device=dev) * 0.2
    nw_emb_p1 = torch.ones((H_t,), dtype=torch.bfloat16, device=dev)
    mtp_desc = C_Q4MtpDesc(
        norm_emb_p1=nw_emb_p1.data_ptr(), norm_hid_p1=nw_t.data_ptr(),
        fc_emb_qw=q4_2k.qw.data_ptr(), fc_emb_sm=q4_2k.sm.data_ptr(),
        fc_hid_qw=q4_2k.qw.data_ptr(), fc_hid_sm=q4_2k.sm.data_ptr(),
        ahc_nw=nw_t.data_ptr(), ahc_di_qw=q4_hc_di.qw.data_ptr(), ahc_di_sm=q4_hc_di.sm.data_ptr(),
        ahc_up_qw=q4_hc_up.qw.data_ptr(), ahc_up_sm=q4_hc_up.sm.data_ptr(),
        mhc_nw=nw_t.data_ptr(), mhc_di_qw=q4_hc_di.qw.data_ptr(), mhc_di_sm=q4_hc_di.sm.data_ptr(),
        mhc_up_qw=q4_hc_up.qw.data_ptr(), mhc_up_sm=q4_hc_up.sm.data_ptr(),
        fhc_nw=nw_t.data_ptr(), fhc_di_qw=q4_fhc_di.qw.data_ptr(), fhc_di_sm=q4_fhc_di.sm.data_ptr(),
        fhc_up_qw=q4_hc_up.qw.data_ptr(), fhc_up_sm=q4_hc_up.sm.data_ptr(),
        qkv_qw=q4_qkv_b.qw.data_ptr(), qkv_sm=q4_qkv_b.sm.data_ptr(),
        q_nw=qn_t.data_ptr(), k_nw=qn_t.data_ptr(),
        ao_qw=q4_proj4k.qw.data_ptr(), ao_sm=q4_proj4k.sm.data_ptr(),
        router_w8=i8_router.w_int8.data_ptr(), router_sc=i8_router.row_scale.data_ptr(),
        se_gu_qw=q4_se_gu.qw.data_ptr(), se_gu_sm=q4_se_gu.sm.data_ptr(),
        se_dn_qw=q4_se_dn.qw.data_ptr(), se_dn_sm=q4_se_dn.sm.data_ptr(),
        moe_gu_qw_ptrs=exps_d._gu_qw_ptrs.data_ptr(), moe_gu_sm_ptrs=exps_d._gu_sm_ptrs.data_ptr(),
        moe_dn_qw_ptrs=exps_d._dn_qw_ptrs.data_ptr(), moe_dn_sm_ptrs=exps_d._dn_sm_ptrs.data_ptr(),
        lm_qw=q4_gin_b.qw.data_ptr(), lm_sm=q4_gin_b.sm.data_ptr(), short_vocab_ids=mtp_sv_ids.data_ptr(),
        en=mtp_en.data_ptr(), ep=mtp_ep.data_ptr(), hn=mtp_hn.data_ptr(),
        h0=h0_b.data_ptr(), h1=h1_b.data_ptr(), hc_norm=hc_n_b.data_ptr(), hc_da=hc_da_b.data_ptr(),
        hc_inj=hc_inj_b.data_ptr(), hc_mix=hc_mix_b.data_ptr(), qkv=attn_qkv_b.data_ptr(),
        q_rot=q_rot_b.data_ptr(), k_rot=k_rot_b.data_ptr(), attn_gated=attn_gated_b.data_ptr(), blk_out=blk_out_b.data_ptr(),
        router=router_b.data_ptr(), topk_i=topk_i_b.data_ptr(), topk_w=topk_w_b.data_ptr(),
        se_gate=se_gate_b.data_ptr(), se_act=se_act_b.data_ptr(), se_out=se_out_b.data_ptr(),
        moe_act=moe_act_b.data_ptr(), moe_out=moe_out_b.data_ptr(),
        fhc_norm=mtp_fhc_n.data_ptr(), fhc_da=mtp_fhc_da.data_ptr(), fhc_mix=mtp_fhc_mix.data_ptr(),
        pq_qx=pq_qx.data_ptr(), pq_csc=pq_csc.data_ptr(), pq_csum=pq_csum.data_ptr(),
        dedup_slots=dedup_t[0].data_ptr(), dedup_c0=dedup_t[1].data_ptr(), dedup_c1=dedup_t[2].data_ptr(), dedup_nu=dedup_t[3].data_ptr(),
        lm_blk_val=mtp_blk_val.data_ptr(), lm_blk_idx=mtp_blk_idx.data_ptr(), lm_out_tok=mtp_out_tok.data_ptr(),
        H=H_t, hc_c=hc_c_t, d_out=d_out_t, ahc_di_out_f=d_out_t + 4, mhc_di_out_f=d_out_t + 4, f_d_out=d_out_t,
        nqh=16, nkvh=2, hd=256, q_out=8192, k_out=512, qkv_stride=9216, rotary_dim=64,
        n_exp=n_exp_t, k_eff=6, norm_topk=1, se_i=se_i_t, moe_i=I_d,
        pre_fc_eps=1e-6, ahc_eps=1e-6, ahc_inv_hc=0.25, mhc_eps=1e-6, mhc_inv_hc=0.25,
        f_eps=1e-6, f_inv_hc=0.25, qk_eps=1e-6, scaling=0.0625, pad1=0.0,
    )
    for tm in (1, 2):
        kv_k_c.copy_(kv_k_init); kv_v_c.copy_(kv_v_init)
        kv_k_p.copy_(kv_k_init); kv_v_p.copy_(kv_v_init)
        rc_m = c_dll.q4_dispatch_mtp_step(
            launch_fn_ptr, s_ptr, ctypes.byref(fn_tbl), ctypes.byref(mtp_desc),
            h0_init[:tm].data_ptr(), emb_mtp[:tm].data_ptr(), cos_t[:tm].data_ptr(), sin_t[:tm].data_ptr(),
            kv_k_c.data_ptr(), kv_v_c.data_ptr(), 64, 16, 1024, tm,
        )
        assert rc_m == 0, f"q4_dispatch_mtp_step(T={tm}) rc={rc_m}"
        c_h_last = h0_b[tm - 1 : tm].clone()
        c_tok = int(mtp_out_tok[0].item())

        # Equivalent Python MTP sequence
        hip.launch_hc_group_rmsnorm(emb_mtp[:tm], nw_emb_p1, mtp_en[:tm], 1, H_t, 1e-6)
        hip.launch_q4_gemv(q4_2k.qw, q4_2k.sm, mtp_en[:tm], mtp_ep[:tm])
        hip.launch_hc_group_rmsnorm(h0_init[:tm], nw_t, mtp_hn[:tm], 4, H_t, 1e-6)
        h_m0 = torch.empty((tm, 8192), dtype=torch.bfloat16, device=dev)
        h_m1 = torch.empty_like(h_m0)
        for ti_t in range(tm):
            hip.launch_q4_gemv(q4_2k.qw, q4_2k.sm, mtp_hn[ti_t].view(4, H_t), h_m0[ti_t].view(4, H_t))
        h_m0.view(tm, 4, H_t).add_(mtp_ep[:tm].view(tm, 1, H_t))
        hip.launch_hc_group_rmsnorm(h_m0, nw_t, hc_n_b[:tm], 4, H_t, 1e-6)
        hip.launch_quantize_bf16_g32(hc_n_b[:tm], pq_qx, pq_csc, pq_csum, tm, 8192)
        if tm == 1:
            hip.launch_hc_q4_down_silu_inj_t1_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b[:1], hc_inj_b[:1], d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
            hip.launch_hc_q4_up_sigmoid_mix_t1(q4_hc_up.qw, q4_hc_up.sm, hc_da_b[:1], hc_n_b[:1], hc_mix_b[:1], 4, H_t, d_out_t)
        else:
            hip.launch_hc_q4_down_silu_inj_t2_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b, hc_inj_b, d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
            hip.launch_hc_q4_up_sigmoid_mix_t2(q4_hc_up.qw, q4_hc_up.sm, hc_da_b, hc_n_b, hc_mix_b, 4, H_t, d_out_t)
        hip.launch_q4_gemv(q4_qkv_b.qw, q4_qkv_b.sm, hc_mix_b[:tm], attn_qkv_b[:tm])
        if tm == 1:
            hip.launch_attn_rmsnorm_rope_t1(attn_qkv_b[:1], qn_t, qn_t, cos_t[0], sin_t[0], q_rot_b[0], k_rot_b[0], 16, 2, 256, 64, 1e-6)
        else:
            hip.launch_attn_rmsnorm_rope_multiT(attn_qkv_b, qn_t, qn_t, cos_t, sin_t, q_rot_b, k_rot_b, 2, 16, 2, 256, 64, 1e-6)
        for ti_t in range(tm):
            hip.launch_attn_exact_gqa_gate_t1(q_rot_b[ti_t], k_rot_b[ti_t], attn_qkv_b[ti_t:ti_t+1], kv_k_p[0], kv_v_p[0], attn_gated_b[ti_t:ti_t+1], 16, 2, 256, 64, 16 + ti_t, 16 + ti_t + 1, 8192, 512, 0.0625)
        hip.launch_q4_gemv(q4_proj4k.qw, q4_proj4k.sm, attn_gated_b[:tm], blk_out_b[:tm])
        if tm == 1:
            hip.launch_hc_residual_inject_rmsnorm_t1(h_m0, blk_out_b[:1], hc_inj_b[:1], nw_t, h_m1, hc_n_b[:1], 4, H_t, 1e-6)
            hip.launch_quantize_bf16_g32(hc_n_b[:1], pq_qx, pq_csc, pq_csum, 1, 8192)
            hip.launch_hc_q4_down_silu_inj_t1_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b[:1], hc_inj_b[:1], d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
            hip.launch_hc_q4_up_sigmoid_mix_t1(q4_hc_up.qw, q4_hc_up.sm, hc_da_b[:1], hc_n_b[:1], hc_mix_b[:1], 4, H_t, d_out_t)
        else:
            hip.launch_hc_residual_inject_rmsnorm_multiT(h_m0, blk_out_b, hc_inj_b, nw_t, h_m1, hc_n_b, 2, 4, H_t, 1e-6)
            hip.launch_quantize_bf16_g32(hc_n_b, pq_qx, pq_csc, pq_csum, 2, 8192)
            hip.launch_hc_q4_down_silu_inj_t2_pq(q4_hc_di.qw, q4_hc_di.sm, pq_qx, pq_csc, pq_csum, hc_da_b, hc_inj_b, d_out_t + 4, 8192, d_out_t, 4, 0.25, 1)
            hip.launch_hc_q4_up_sigmoid_mix_t2(q4_hc_up.qw, q4_hc_up.sm, hc_da_b, hc_n_b, hc_mix_b, 4, H_t, d_out_t)
        hip.launch_int8_gemv(i8_router.w_int8, i8_router.row_scale, hc_mix_b[:tm], router_b[:tm])
        if tm == 1:
            hip.launch_router_topk_se_gate(router_b[:1], topk_i_b[:6], topk_w_b[:6], se_gate_b[:1], n_exp_t, 6, True)
            hip.launch_q4_gate_up_silu_t1(q4_se_gu.qw, q4_se_gu.sm, hc_mix_b[:1], se_act_b[:1], se_i_t, H_t)
        else:
            hip.launch_router_topk_se_gate_multiT(router_b, topk_i_b, topk_w_b, se_gate_b, 2, n_exp_t, 6, True)
            hip.launch_q4_gate_up_silu_t2(q4_se_gu.qw, q4_se_gu.sm, hc_mix_b, se_act_b, se_i_t, H_t)
        hip.launch_q4_gemv(q4_se_dn.qw, q4_se_dn.sm, se_act_b[:tm], se_out_b[:tm])
        hip.launch_moe_q3(exps_d._gu_qw_ptrs, exps_d._gu_sm_ptrs, exps_d._dn_qw_ptrs, exps_d._dn_sm_ptrs, topk_i_b[:tm*6], topk_w_b[:tm*6], hc_mix_b[:tm], moe_act_b[:tm*6], moe_out_b[:tm], tm, 6, H_t, I_d, dedup_bufs=(dedup_t if tm == 2 else None))
        if tm == 1:
            hip.launch_hc_residual_inject_moe(h_m1, moe_out_b[:1], se_out_b[:1], se_gate_b[:1], hc_inj_b[:1], h_m0, 4, H_t)
        else:
            hip.launch_hc_residual_inject_moe_multiT(h_m1, moe_out_b, se_out_b, se_gate_b, hc_inj_b, h_m0, tm, 4, H_t)
        hip.launch_hc_group_rmsnorm(h_m0[tm - 1 : tm], nw_t, mtp_fhc_n, 4, H_t, 1e-6)
        hip.launch_quantize_bf16_g32(mtp_fhc_n, pq_qx, pq_csc, pq_csum, 1, 8192)
        hip.launch_hc_q4_down_silu_inj_t1_pq(q4_fhc_di.qw, q4_fhc_di.sm, pq_qx, pq_csc, pq_csum, mtp_fhc_da, None, d_out_t, 8192, d_out_t, 4, 0.25, 0)
        hip.launch_hc_q4_up_sigmoid_mix_t1(q4_hc_up.qw, q4_hc_up.sm, mtp_fhc_da, mtp_fhc_n, mtp_fhc_mix, 4, H_t, d_out_t)
        hip.launch_q4_lm_head_indexed_argmax(q4_gin_b.qw, q4_gin_b.sm, mtp_fhc_mix, pq_qx, pq_csc, pq_csum, mtp_sv_ids, 1024, mtp_blk_val, mtp_blk_idx, mtp_py_tok, H_t)
        p_tok = int(mtp_py_tok[0].item())
        h_err = (c_h_last.float() - h_m0[tm - 1 : tm].float()).abs().max().item()
        kv_err = max((kv_k_c - kv_k_p).abs().max().item(), (kv_v_c - kv_v_p).abs().max().item())
        assert h_err == 0.0 and c_tok == p_tok and kv_err == 0.0, f"MTP C vs Py mismatch (T={tm}): h_err={h_err}, tok={c_tok} vs {p_tok}, kv_err={kv_err}"

    # Measure CPU_enqueue time for C dispatch (2 layers x 20 calls = 40 layers worth) vs single C loop
    torch.cuda.synchronize()
    te0 = time.perf_counter()
    for _ in range(20):
        c_dll.q4_dispatch_layers(
            launch_fn_ptr, s_ptr, ctypes.byref(fn_tbl), ctypes.byref(ws_d),
            l_arr, ad_arr, gr_arr, gc_arr, gsr_arr, gsc_arr,
            cos_t.data_ptr(), sin_t.data_ptr(), 0, 2, 2, 0, 0,
        )
    c_enq_40l_ms = (time.perf_counter() - te0) * 1000.0
    torch.cuda.synchronize()
    print(f"  [C99 dispatch]     C vs Python max_err=0.00000 (T=1/2 Exact & Leaf) | q4_dispatch_mtp_step exact_match=True | 40L CPU_enqueue={c_enq_40l_ms:.2f}ms")


if __name__ == "__main__":
    _self_test_all_kernels()
