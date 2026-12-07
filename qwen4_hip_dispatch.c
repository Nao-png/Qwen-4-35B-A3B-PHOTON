/*
 * Native C99 HIP kernel dispatcher for Qwen4-35B-A3B decode (T=1) & MTP verify (T=2).
 * Single-kernel fused Q4+HC+SE body ops (~590 launches) + pre-quantized lm_head (_pq).
 * Compiled freestanding via VS2022 cl.exe /O2 /GS- /LD /link /NOENTRY /NODEFAULTLIB.
 */
#include <stdint.h>

#ifndef NULL
#define NULL ((void*)0)
#endif

#ifdef _MSC_VER
int _fltused = 0;
#endif

#ifdef _WIN32
#define Q4_EXPORT __declspec(dllexport)
#else
#define Q4_EXPORT
#endif

typedef int (*pfn_hipModuleLaunchKernel)(
    void* f,
    uint32_t gridDimX, uint32_t gridDimY, uint32_t gridDimZ,
    uint32_t blockDimX, uint32_t blockDimY, uint32_t blockDimZ,
    uint32_t sharedMemBytes,
    void* hStream,
    void** kernelParams,
    void** extra
);

typedef struct {
    uint64_t hc_group_rmsnorm;
    uint64_t quantize_pq;
    uint64_t hc_down_t1;
    uint64_t hc_down_t2;
    uint64_t hc_up_t1;
    uint64_t hc_up_t2;
    uint64_t q4_gemv_t1_v1;
    uint64_t q4_gemv_t1_v2;
    uint64_t q4_gemv_t2_v1;
    uint64_t q4_gemv_t2_v2;
    uint64_t q4_gemv_t1_v1_pq;
    uint64_t q4_gemv_t1_v2_pq;
    uint64_t q4_gemv_t2_v1_pq;
    uint64_t q4_gemv_t2_v2_pq;
    uint64_t gdn_t1;
    uint64_t gdn_multiT;
    uint64_t attn_rope_t1;
    uint64_t attn_rope_multiT;
    uint64_t attn_l2_route_t1;
    uint64_t attn_photon_gqa_t1;
    uint64_t hc_res_inj_norm_t1;
    uint64_t hc_res_inj_norm_multiT;
    uint64_t int8_gemv_t1_sm;
    uint64_t int8_gemv_multiT_sm;
    uint64_t router_t1;
    uint64_t router_multiT;
    uint64_t se_gu_silu_t1;
    uint64_t se_gu_silu_t2;
    uint64_t moe_dedup_t2;
    uint64_t moe_gu_t1;
    uint64_t moe_gu_t2_dedup;
    uint64_t moe_dn;
    uint64_t res_moe_norm_t1;
    uint64_t res_moe_norm_multiT;
    uint64_t res_moe_t1;
    uint64_t res_moe_multiT;
    uint64_t attn_l1_leaf_route_t1;
    uint64_t attn_photon_gqa_leaf_t1;
    uint64_t router_t2_dedup;
    uint64_t moe_dn_t2_dedup;
} Q4FuncTable;

typedef struct {
    uint64_t h0;
    uint64_t h1;
    uint64_t hc_norm;
    uint64_t hc_da;
    uint64_t hc_inj;
    uint64_t hc_mix;
    uint64_t gdn_in;
    uint64_t gdn_core;
    uint64_t blk_out;
    uint64_t attn_qkv;
    uint64_t q_rot;
    uint64_t k_rot;
    uint64_t attn_gated;
    uint64_t open_g_mask;
    uint64_t open_leaf_mask;
    uint64_t router;
    uint64_t topk_i;
    uint64_t topk_w;
    uint64_t se_gate;
    uint64_t se_act;
    uint64_t se_out;
    uint64_t moe_act;
    uint64_t moe_out;
    uint64_t pq_qx;
    uint64_t pq_csc;
    uint64_t pq_csum;
    uint64_t dedup_slots;
    uint64_t dedup_c0;
    uint64_t dedup_c1;
    uint64_t dedup_nu;
    uint64_t logits;
    uint64_t fhc_nw;
    uint64_t fhc_di_qw;
    uint64_t fhc_di_sm;
    uint64_t fhc_up_qw;
    uint64_t fhc_up_sm;
    uint64_t lm_qw;
    uint64_t lm_sm;
    int32_t H;
    int32_t hc_c;
    int32_t f_d_out;
    int32_t lm_vocab;
    int32_t rotary_dim;
    int32_t open_g_mask_stride;
    int32_t gdn_in_stride;
    int32_t attn_qkv_stride;
    int32_t attn_nqh_hd;
    int32_t attn_k_rot_stride_elems;
    int32_t n_layers;
    int32_t open_leaf_mask_stride;
    float f_eps;
    float f_inv_hc;
} Q4WorkspaceDesc;

typedef struct {
    uint64_t ahc_nw;
    uint64_t ahc_di_qw;
    uint64_t ahc_di_sm;
    uint64_t ahc_up_qw;
    uint64_t ahc_up_sm;
    uint64_t mhc_nw;
    uint64_t mhc_di_qw;
    uint64_t mhc_di_sm;
    uint64_t mhc_up_qw;
    uint64_t mhc_up_sm;
    uint64_t blk_a_qw;
    uint64_t blk_a_sm;
    uint64_t blk_b_qw;
    uint64_t blk_b_sm;
    uint64_t gdn_conv_w;
    uint64_t gdn_conv_b;
    uint64_t gdn_A_log;
    uint64_t gdn_dt_bias;
    uint64_t gdn_norm_w;
    uint64_t attn_q_nw;
    uint64_t attn_k_nw;
    uint64_t router_w8;
    uint64_t router_sc;
    uint64_t se_gu_qw;
    uint64_t se_gu_sm;
    uint64_t se_dn_qw;
    uint64_t se_dn_sm;
    uint64_t moe_gu_qw_ptrs;
    uint64_t moe_gu_sm_ptrs;
    uint64_t moe_dn_qw_ptrs;
    uint64_t moe_dn_sm_ptrs;
    uint64_t next_nw;
    int32_t is_lin;
    int32_t ahc_d_out;
    int32_t ahc_di_out_f;
    int32_t mhc_d_out;
    int32_t mhc_di_out_f;
    int32_t blk_a_out_f;
    int32_t blk_b_in_f;
    int32_t gdn_kh;
    int32_t gdn_vh;
    int32_t gdn_kd;
    int32_t gdn_vd;
    int32_t gdn_state_len;
    int32_t gdn_ksz;
    int32_t gdn_apply_silu;
    int32_t gdn_z_off;
    int32_t gdn_b_off;
    int32_t gdn_a_off;
    int32_t gdn_use_sig;
    int32_t attn_q_out;
    int32_t attn_k_out;
    int32_t attn_hd;
    int32_t attn_nqh;
    int32_t attn_nkvh;
    int32_t n_exp;
    int32_t top_k;
    int32_t norm_topk;
    int32_t se_i;
    int32_t moe_i;
    int32_t gdn_idx;
    int32_t attn_idx;
    float ahc_eps;
    float ahc_inv_hc;
    float mhc_eps;
    float mhc_inv_hc;
    float gdn_norm_eps;
    float attn_scaling;
    float attn_qk_eps;
    float next_eps;
} Q4LayerDesc;

typedef struct {
    uint64_t exact_k;
    uint64_t exact_v;
    uint64_t exact_lw;
    uint64_t l1_kv;
    uint64_t l1_meta;
    uint64_t l2_k;
    uint64_t l2_v;
    uint64_t l2_lw;
    uint64_t l2_r;
    uint64_t leaf_kv;
    int32_t wpos0;
    int32_t wpos1;
    int32_t exact_cap;
    int32_t num_l1;
    int32_t cap_l1;
    int32_t a1;
    int32_t num_l2;
    int32_t cap_l2;
    int32_t a2;
    int32_t l2_group_blocks;
    int32_t tail_l1_start;
    int32_t k_open;
    int32_t open_to_leaf;
    int32_t k_leaf;
    int32_t leaf_block_size;
    int32_t pad1;
    float radius_gamma;
    float pad0;
} Q4AttnDynDesc;

static int launch_quantize_pq(
    pfn_hipModuleLaunchKernel launch, void* stream,
    const Q4FuncTable* fn, const Q4WorkspaceDesc* ws,
    uint64_t x_ptr, int32_t T, int32_t in_f
) {
    void* p0 = (void*)(uintptr_t)x_ptr;
    void* p1 = (void*)(uintptr_t)ws->pq_qx;
    void* p2 = (void*)(uintptr_t)ws->pq_csc;
    void* p3 = (void*)(uintptr_t)ws->pq_csum;
    int32_t aI = in_f;
    void* args[5] = { &p0, &p1, &p2, &p3, &aI };
    return launch((void*)(uintptr_t)fn->quantize_pq, (uint32_t)T, 1, 1, 256, 1, 1, 0, stream, args, NULL);
}

static int launch_q4_gemv_fused(
    pfn_hipModuleLaunchKernel launch, void* stream,
    const Q4FuncTable* fn,
    uint64_t qw_ptr, uint64_t sm_ptr, uint64_t x_ptr, uint64_t out_ptr,
    int32_t T, int32_t out_f, int32_t in_f
) {
    int32_t n_chunks = in_f >> 5;
    int32_t lanes = (n_chunks >= 32) ? 16 : 8;
    int32_t rpb;
    uint64_t kfn;
    if (T == 1) {
        if (out_f > 32768 || (out_f == 2048 && in_f == 512)) { rpb = (256 / lanes) * 2; kfn = fn->q4_gemv_t1_v2; }
        else                                                   { rpb = (256 / lanes);     kfn = fn->q4_gemv_t1_v1; }
    } else {
        if (out_f >= 2048) { rpb = (256 / lanes) * 2; kfn = fn->q4_gemv_t2_v2; }
        else               { rpb = (256 / lanes);     kfn = fn->q4_gemv_t2_v1; }
    }
    uint32_t smem = (uint32_t)(T * (in_f + n_chunks * 8));
    void* pW = (void*)(uintptr_t)qw_ptr;
    void* pS = (void*)(uintptr_t)sm_ptr;
    void* pX = (void*)(uintptr_t)x_ptr;
    void* pO = (void*)(uintptr_t)out_ptr;
    int32_t aO = out_f, aI = in_f;
    void* args[6] = { &pW, &pS, &pX, &pO, &aO, &aI };
    uint32_t gx = (uint32_t)((out_f + rpb - 1) / rpb);
    return launch((void*)(uintptr_t)kfn, gx, 1, 1, 256, 1, 1, smem, stream, args, NULL);
}

static int launch_q4_gemv_pq_already_q(
    pfn_hipModuleLaunchKernel launch, void* stream,
    const Q4FuncTable* fn, const Q4WorkspaceDesc* ws,
    uint64_t qw_ptr, uint64_t sm_ptr, uint64_t out_ptr,
    int32_t T, int32_t out_f, int32_t in_f
) {
    int32_t n_chunks = in_f >> 5;
    int32_t lanes = (n_chunks >= 32) ? 16 : 8;
    int32_t rpb;
    uint64_t kfn;
    if (T == 1) {
        if (out_f > 32768) { rpb = (256 / lanes) * 2; kfn = fn->q4_gemv_t1_v2_pq; }
        else               { rpb = (256 / lanes);     kfn = fn->q4_gemv_t1_v1_pq; }
    } else {
        if (out_f >= 2048) { rpb = (256 / lanes) * 2; kfn = fn->q4_gemv_t2_v2_pq; }
        else               { rpb = (256 / lanes);     kfn = fn->q4_gemv_t2_v1_pq; }
    }
    void* pW = (void*)(uintptr_t)qw_ptr;
    void* pS = (void*)(uintptr_t)sm_ptr;
    void* pQ = (void*)(uintptr_t)ws->pq_qx;
    void* pC = (void*)(uintptr_t)ws->pq_csc;
    void* pM = (void*)(uintptr_t)ws->pq_csum;
    void* pO = (void*)(uintptr_t)out_ptr;
    int32_t aO = out_f, aI = in_f;
    void* args[8] = { &pW, &pS, &pQ, &pC, &pM, &pO, &aO, &aI };
    uint32_t gx = (uint32_t)((out_f + rpb - 1) / rpb);
    return launch((void*)(uintptr_t)kfn, gx, 1, 1, 256, 1, 1, 0, stream, args, NULL);
}

static int run_hc_fused(
    pfn_hipModuleLaunchKernel launch, void* stream,
    const Q4FuncTable* fn, const Q4WorkspaceDesc* ws,
    uint64_t h_in, uint64_t nw,
    uint64_t di_qw, uint64_t di_sm, int32_t di_out_f, int32_t d_out,
    uint64_t up_qw, uint64_t up_sm,
    float eps, float inv_hc, int32_t has_inj, int32_t T, int32_t already_normed
) {
    int rc;
    int32_t hc_H = ws->hc_c * ws->H;
    if (!already_normed) {
        void* pX = (void*)(uintptr_t)h_in;
        void* pW = (void*)(uintptr_t)nw;
        void* pO = (void*)(uintptr_t)ws->hc_norm;
        int32_t aC = ws->hc_c, aH = ws->H;
        float aE = eps;
        void* args[6] = { &pX, &pW, &pO, &aC, &aH, &aE };
        rc = launch((void*)(uintptr_t)fn->hc_group_rmsnorm, (uint32_t)ws->hc_c, (uint32_t)T, 1, 256, 1, 1, 0, stream, args, NULL);
        if (rc != 0) return rc;
    }

    {
        int32_t n_chunks = hc_H >> 5;
        int32_t lanes = (n_chunks >= 32) ? 16 : 8;
        int32_t rpb = 256 / lanes;
        uint32_t smem = (uint32_t)(T * (hc_H + n_chunks * 8));
        void* p0 = (void*)(uintptr_t)di_qw;
        void* p1 = (void*)(uintptr_t)di_sm;
        void* p2 = (void*)(uintptr_t)ws->hc_norm;
        void* p3 = (void*)(uintptr_t)ws->hc_da;
        void* p4 = (void*)(uintptr_t)(has_inj ? ws->hc_inj : 0ULL);
        int32_t aO = di_out_f, aI = hc_H, aD = d_out, aC = ws->hc_c, aHas = has_inj;
        float aIV = inv_hc;
        void* args[11] = { &p0, &p1, &p2, &p3, &p4, &aO, &aI, &aD, &aC, &aIV, &aHas };
        uint64_t kfn = (T == 1) ? fn->hc_down_t1 : fn->hc_down_t2;
        rc = launch((void*)(uintptr_t)kfn, (uint32_t)((di_out_f + rpb - 1) / rpb), 1, 1, 256, 1, 1, smem, stream, args, NULL);
        if (rc != 0) return rc;
    }

    {
        int32_t n_chunks = d_out >> 5;
        int32_t lanes = (n_chunks >= 32) ? 16 : 8;
        int32_t cols_per_blk = 256 / lanes;
        uint32_t smem = (uint32_t)(T * (d_out + n_chunks * 8));
        void* p0 = (void*)(uintptr_t)up_qw;
        void* p1 = (void*)(uintptr_t)up_sm;
        void* p2 = (void*)(uintptr_t)ws->hc_da;
        void* p3 = (void*)(uintptr_t)ws->hc_norm;
        void* p4 = (void*)(uintptr_t)ws->hc_mix;
        int32_t aC = ws->hc_c, aH = ws->H, aD = d_out;
        void* args[8] = { &p0, &p1, &p2, &p3, &p4, &aC, &aH, &aD };
        uint64_t kfn = (T == 1) ? fn->hc_up_t1 : fn->hc_up_t2;
        rc = launch((void*)(uintptr_t)kfn, (uint32_t)((ws->H + cols_per_blk - 1) / cols_per_blk), 1, 1, 256, 1, 1, smem, stream, args, NULL);
        if (rc != 0) return rc;
    }
    return 0;
}

Q4_EXPORT int q4_dispatch_sizeof_check(
    int32_t* out_sizes
) {
    out_sizes[0] = (int32_t)sizeof(Q4FuncTable);
    out_sizes[1] = (int32_t)sizeof(Q4WorkspaceDesc);
    out_sizes[2] = (int32_t)sizeof(Q4LayerDesc);
    out_sizes[3] = (int32_t)sizeof(Q4AttnDynDesc);
    return 0;
}

Q4_EXPORT int q4_dispatch_layers(
    uint64_t hip_launch_fn_ptr,
    uint64_t stream_ptr,
    const Q4FuncTable* fn,
    const Q4WorkspaceDesc* ws,
    const Q4LayerDesc* layers,
    const Q4AttnDynDesc* attn_dyn,
    const uint64_t* gdn_rec_ptrs,
    const uint64_t* gdn_conv_ptrs,
    const uint64_t* gdn_sr0_ptrs,
    const uint64_t* gdn_sc0_ptrs,
    uint64_t cos_ptr,
    uint64_t sin_ptr,
    int32_t start_li,
    int32_t end_li,
    int32_t T,
    int32_t normed_ready_in,
    int32_t run_final
) {
    if (T != 1 && T != 2) return -1;
    pfn_hipModuleLaunchKernel launch = (pfn_hipModuleLaunchKernel)(uintptr_t)hip_launch_fn_ptr;
    void* stream = (void*)(uintptr_t)stream_ptr;
    int rc = 0;
    int32_t normed_ready = normed_ready_in;
    uint64_t h_cur = ws->h0;
    uint64_t h_nxt = ws->h1;
    int32_t H = ws->H;
    int32_t hc_c = ws->hc_c;
    int32_t hc_H = hc_c * H;

    for (int32_t li = start_li; li < end_li; ++li) {
        const Q4LayerDesc* ld = &layers[li];

        /* 1. Attention / GDN HyperConnection (single fused kernels) */
        rc = run_hc_fused(
            launch, stream, fn, ws,
            h_cur, ld->ahc_nw, ld->ahc_di_qw, ld->ahc_di_sm, ld->ahc_di_out_f, ld->ahc_d_out,
            ld->ahc_up_qw, ld->ahc_up_sm, ld->ahc_eps, ld->ahc_inv_hc, 1, T, normed_ready
        );
        if (rc != 0) return rc;

        if (ld->is_lin) {
            int32_t gi = ld->gdn_idx;
            rc = launch_q4_gemv_fused(
                launch, stream, fn,
                ld->blk_a_qw, ld->blk_a_sm, ws->hc_mix, ws->gdn_in, T, ld->blk_a_out_f, H
            );
            if (rc != 0) return rc;

            int32_t rep = ld->gdn_vh / ld->gdn_kh;
            uint32_t gdn_bx = (uint32_t)(rep * ld->gdn_vd);
            if (T == 1) {
                void* p0 = (void*)(uintptr_t)ws->gdn_in;
                void* p1 = (void*)(uintptr_t)gdn_conv_ptrs[gi];
                void* p2 = (void*)(uintptr_t)ld->gdn_conv_w;
                void* p3 = (void*)(uintptr_t)ld->gdn_conv_b;
                void* p4 = (void*)(uintptr_t)ld->gdn_A_log;
                void* p5 = (void*)(uintptr_t)ld->gdn_dt_bias;
                void* p6 = (void*)(uintptr_t)ld->gdn_norm_w;
                void* p7 = (void*)(uintptr_t)gdn_rec_ptrs[gi];
                void* p8 = (void*)(uintptr_t)ws->gdn_core;
                int32_t aKH = ld->gdn_kh, aVH = ld->gdn_vh, aKD = ld->gdn_kd, aVD = ld->gdn_vd;
                int32_t aSL = ld->gdn_state_len, aKS = ld->gdn_ksz, aAS = ld->gdn_apply_silu;
                int32_t aZO = ld->gdn_z_off, aBO = ld->gdn_b_off, aAO = ld->gdn_a_off;
                float aEps = ld->gdn_norm_eps;
                int32_t aSig = ld->gdn_use_sig;
                void* args[21] = {
                    &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &p8,
                    &aKH, &aVH, &aKD, &aVD, &aSL, &aKS, &aAS, &aZO, &aBO, &aAO, &aEps, &aSig
                };
                rc = launch((void*)(uintptr_t)fn->gdn_t1, (uint32_t)ld->gdn_kh, 1, 1, gdn_bx, 1, 1, 0, stream, args, NULL);
            } else {
                void* p0 = (void*)(uintptr_t)ws->gdn_in;
                void* p1 = (void*)(uintptr_t)gdn_conv_ptrs[gi];
                void* p2 = (void*)(uintptr_t)gdn_sc0_ptrs[gi];
                void* p3 = NULL;
                void* p4 = (void*)(uintptr_t)ld->gdn_conv_w;
                void* p5 = (void*)(uintptr_t)ld->gdn_conv_b;
                void* p6 = (void*)(uintptr_t)ld->gdn_A_log;
                void* p7 = (void*)(uintptr_t)ld->gdn_dt_bias;
                void* p8 = (void*)(uintptr_t)ld->gdn_norm_w;
                void* p9 = (void*)(uintptr_t)gdn_rec_ptrs[gi];
                void* p10 = (void*)(uintptr_t)gdn_sr0_ptrs[gi];
                void* p11 = NULL;
                void* p12 = (void*)(uintptr_t)ws->gdn_core;
                int32_t aT = T, aGS = ws->gdn_in_stride;
                int32_t aKH = ld->gdn_kh, aVH = ld->gdn_vh, aKD = ld->gdn_kd, aVD = ld->gdn_vd;
                int32_t aSL = ld->gdn_state_len, aKS = ld->gdn_ksz, aAS = ld->gdn_apply_silu;
                int32_t aZO = ld->gdn_z_off, aBO = ld->gdn_b_off, aAO = ld->gdn_a_off;
                float aEps = ld->gdn_norm_eps;
                int32_t aSig = ld->gdn_use_sig;
                void* args[27] = {
                    &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &p8, &p9, &p10, &p11, &p12,
                    &aT, &aGS, &aKH, &aVH, &aKD, &aVD, &aSL, &aKS, &aAS, &aZO, &aBO, &aAO, &aEps, &aSig
                };
                rc = launch((void*)(uintptr_t)fn->gdn_multiT, (uint32_t)ld->gdn_kh, 1, 1, gdn_bx, 1, 1, 0, stream, args, NULL);
            }
            if (rc != 0) return rc;

            rc = launch_q4_gemv_fused(
                launch, stream, fn, ld->blk_b_qw, ld->blk_b_sm, ws->gdn_core, ws->blk_out, T, H, ld->blk_b_in_f
            );
            if (rc != 0) return rc;
        } else {
            int32_t ai = ld->attn_idx;
            const Q4AttnDynDesc* ad = &attn_dyn[ai];

            rc = launch_q4_gemv_fused(
                launch, stream, fn,
                ld->blk_a_qw, ld->blk_a_sm, ws->hc_mix, ws->attn_qkv, T, ld->blk_a_out_f, H
            );
            if (rc != 0) return rc;

            {
                void* p0 = (void*)(uintptr_t)ws->attn_qkv;
                void* p1 = (void*)(uintptr_t)ld->attn_q_nw;
                void* p2 = (void*)(uintptr_t)ld->attn_k_nw;
                void* p3 = (void*)(uintptr_t)cos_ptr;
                void* p4 = (void*)(uintptr_t)sin_ptr;
                void* p5 = (void*)(uintptr_t)ws->q_rot;
                void* p6 = (void*)(uintptr_t)ws->k_rot;
                int32_t aQ = ld->attn_nqh, aK = ld->attn_nkvh, aD = ld->attn_hd, aR = ws->rotary_dim;
                float aE = ld->attn_qk_eps;
                void* args[12] = { &p0, &p1, &p2, &p3, &p4, &p5, &p6, &aQ, &aK, &aD, &aR, &aE };
                uint64_t kfn = (T == 1) ? fn->attn_rope_t1 : fn->attn_rope_multiT;
                rc = launch(
                    (void*)(uintptr_t)kfn,
                    (uint32_t)(ld->attn_nqh + ld->attn_nkvh), (uint32_t)T, 1,
                    (uint32_t)ld->attn_hd, 1, 1, 0, stream, args, NULL
                );
                if (rc != 0) return rc;
            }

            int32_t kv_groups = ld->attn_nqh / ld->attn_nkvh;
            uint64_t mask_ptr = (ad->num_l2 > 0) ? ws->open_g_mask : 0ULL;
            int32_t mask_stride = (ad->num_l2 > 0) ? ws->open_g_mask_stride : 0;
            uint64_t leaf_mask_ptr = (ad->open_to_leaf && ad->num_l1 > 0 && ad->k_leaf > 0) ? ws->open_leaf_mask : 0ULL;
            int32_t leaf_mask_stride = (leaf_mask_ptr != 0ULL) ? ws->open_leaf_mask_stride : 0;
            for (int32_t ti = 0; ti < T; ++ti) {
                uint64_t q_t = ws->q_rot + (uint64_t)ti * (uint64_t)ws->attn_nqh_hd * 2ULL;
                uint64_t k_t = ws->k_rot + (uint64_t)ti * (uint64_t)ws->attn_k_rot_stride_elems * 2ULL;
                uint64_t qkv_t = ws->attn_qkv + (uint64_t)ti * (uint64_t)ws->attn_qkv_stride * 2ULL;
                uint64_t gate_t = ws->attn_gated + (uint64_t)ti * (uint64_t)ws->attn_nqh_hd * 2ULL;
                int32_t wpos = (ti == 0) ? ad->wpos0 : ad->wpos1;

                if (ad->num_l2 > 0) {
                    void* r0 = (void*)(uintptr_t)q_t;
                    void* r1 = (void*)(uintptr_t)ad->l2_k;
                    void* r2 = (void*)(uintptr_t)ad->l2_r;
                    void* r3 = (void*)(uintptr_t)mask_ptr;
                    int32_t aKV = kv_groups, aH = ld->attn_hd, aN2 = ad->num_l2, aC2 = ad->cap_l2;
                    int32_t aA2 = ad->a2, aKO = ad->k_open, aMS = mask_stride;
                    float aSc = ld->attn_scaling, aRg = ad->radius_gamma;
                    void* rargs[13] = { &r0, &r1, &r2, &r3, &aKV, &aH, &aN2, &aC2, &aA2, &aKO, &aMS, &aSc, &aRg };
                    rc = launch(
                        (void*)(uintptr_t)fn->attn_l2_route_t1,
                        (uint32_t)ld->attn_nkvh, 1, 1, 256, 1, 1, 0, stream, rargs, NULL
                    );
                    if (rc != 0) return rc;
                }

                if (leaf_mask_ptr != 0ULL) {
                    void* lr0 = (void*)(uintptr_t)q_t;
                    void* lr1 = (void*)(uintptr_t)ad->l1_kv;
                    void* lr2 = (void*)(uintptr_t)ad->l1_meta;
                    void* lr3 = (void*)(uintptr_t)mask_ptr;
                    void* lr4 = (void*)(uintptr_t)leaf_mask_ptr;
                    int32_t aKV = kv_groups, aH = ld->attn_hd, aN1 = ad->num_l1, aC1 = ad->cap_l1, aA1 = ad->a1;
                    int32_t aN2 = ad->num_l2, aGB = ad->l2_group_blocks, aTL = ad->tail_l1_start, aKL = ad->k_leaf;
                    int32_t aMS = mask_stride, aLMS = leaf_mask_stride;
                    float aSc = ld->attn_scaling, aRg = ad->radius_gamma;
                    void* lrargs[18] = {
                        &lr0, &lr1, &lr2, &lr3, &lr4,
                        &aKV, &aH, &aN1, &aC1, &aA1, &aN2, &aGB, &aTL, &aKL, &aMS, &aLMS, &aSc, &aRg
                    };
                    rc = launch(
                        (void*)(uintptr_t)fn->attn_l1_leaf_route_t1,
                        (uint32_t)ld->attn_nkvh, 1, 1, 256, 1, 1, 0, stream, lrargs, NULL
                    );
                    if (rc != 0) return rc;

                    void* g0 = (void*)(uintptr_t)q_t;
                    void* g1 = (void*)(uintptr_t)k_t;
                    void* g2 = (void*)(uintptr_t)qkv_t;
                    void* g3 = (void*)(uintptr_t)ad->exact_k;
                    void* g4 = (void*)(uintptr_t)ad->exact_v;
                    void* g5 = (void*)(uintptr_t)ad->exact_lw;
                    void* g6 = (void*)(uintptr_t)ad->l1_kv;
                    void* g7 = (void*)(uintptr_t)ad->l1_meta;
                    void* g8 = (void*)(uintptr_t)ad->leaf_kv;
                    void* g9 = (void*)(uintptr_t)(ad->num_l2 > 0 ? ad->l2_k : 0ULL);
                    void* g10 = (void*)(uintptr_t)(ad->num_l2 > 0 ? ad->l2_v : 0ULL);
                    void* g11 = (void*)(uintptr_t)(ad->num_l2 > 0 ? ad->l2_lw : 0ULL);
                    void* g12 = (void*)(uintptr_t)mask_ptr;
                    void* g13 = (void*)(uintptr_t)leaf_mask_ptr;
                    void* g14 = (void*)(uintptr_t)gate_t;
                    int32_t a0 = ld->attn_nqh, a1_ = ld->attn_nkvh, a2_ = ld->attn_hd, a3_ = ad->exact_cap, a4_ = wpos;
                    int32_t a5 = ad->num_l1, a6 = ad->cap_l1, a7 = ad->a1, a8 = ad->num_l2, a9 = ad->cap_l2, a10 = ad->a2;
                    int32_t a11 = ad->l2_group_blocks, a12 = ad->tail_l1_start, a13 = ad->leaf_block_size;
                    int32_t a14 = ld->attn_q_out, a15 = ld->attn_k_out, a16 = mask_stride, a17 = leaf_mask_stride;
                    void* gargs[34] = {
                        &g0, &g1, &g2, &g3, &g4, &g5, &g6, &g7, &g8, &g9, &g10, &g11, &g12, &g13, &g14,
                        &a0, &a1_, &a2_, &a3_, &a4_, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13, &a14, &a15, &a16, &a17, &aSc
                    };
                    rc = launch(
                        (void*)(uintptr_t)fn->attn_photon_gqa_leaf_t1,
                        (uint32_t)ld->attn_nqh, 1, 1, 256, 1, 1, 0, stream, gargs, NULL
                    );
                    if (rc != 0) return rc;
                } else {
                    void* g0 = (void*)(uintptr_t)q_t;
                    void* g1 = (void*)(uintptr_t)k_t;
                    void* g2 = (void*)(uintptr_t)qkv_t;
                    void* g3 = (void*)(uintptr_t)ad->exact_k;
                    void* g4 = (void*)(uintptr_t)ad->exact_v;
                    void* g5 = (void*)(uintptr_t)ad->exact_lw;
                    void* g6 = (void*)(uintptr_t)(ad->num_l1 > 0 ? ad->l1_kv : 0ULL);
                    void* g7 = (void*)(uintptr_t)(ad->num_l1 > 0 ? ad->l1_meta : 0ULL);
                    void* g8 = (void*)(uintptr_t)(ad->num_l2 > 0 ? ad->l2_k : 0ULL);
                    void* g9 = (void*)(uintptr_t)(ad->num_l2 > 0 ? ad->l2_v : 0ULL);
                    void* g10 = (void*)(uintptr_t)(ad->num_l2 > 0 ? ad->l2_lw : 0ULL);
                    void* g11 = (void*)(uintptr_t)mask_ptr;
                    void* g12 = (void*)(uintptr_t)gate_t;
                    int32_t a0 = ld->attn_nqh, a1_ = ld->attn_nkvh, a2_ = ld->attn_hd, a3_ = ad->exact_cap, a4_ = wpos;
                    int32_t a5 = ad->num_l1, a6 = ad->cap_l1, a7 = ad->a1, a8 = ad->num_l2, a9 = ad->cap_l2, a10 = ad->a2;
                    int32_t a11 = ad->l2_group_blocks, a12 = ad->tail_l1_start, a13 = ld->attn_q_out, a14 = ld->attn_k_out, a15 = mask_stride;
                    float aSc = ld->attn_scaling;
                    void* gargs[30] = {
                        &g0, &g1, &g2, &g3, &g4, &g5, &g6, &g7, &g8, &g9, &g10, &g11, &g12,
                        &a0, &a1_, &a2_, &a3_, &a4_, &a5, &a6, &a7, &a8, &a9, &a10, &a11, &a12, &a13, &a14, &a15, &aSc
                    };
                    rc = launch(
                        (void*)(uintptr_t)fn->attn_photon_gqa_t1,
                        (uint32_t)ld->attn_nqh, 1, 1, 256, 1, 1, 0, stream, gargs, NULL
                    );
                    if (rc != 0) return rc;
                }
            }

            rc = launch_q4_gemv_fused(
                launch, stream, fn, ld->blk_b_qw, ld->blk_b_sm, ws->attn_gated, ws->blk_out, T, H, ld->blk_b_in_f
            );
            if (rc != 0) return rc;
        }

        /* 2. Residual Inject 1 + fused MHC Group RMSNorm */
        {
            void* p0 = (void*)(uintptr_t)h_cur;
            void* p1 = (void*)(uintptr_t)ws->blk_out;
            void* p2 = (void*)(uintptr_t)ws->hc_inj;
            void* p3 = (void*)(uintptr_t)ld->mhc_nw;
            void* p4 = (void*)(uintptr_t)h_nxt;
            void* p5 = (void*)(uintptr_t)ws->hc_norm;
            int32_t aC = hc_c, aH = H;
            float aE = ld->mhc_eps;
            void* args[9] = { &p0, &p1, &p2, &p3, &p4, &p5, &aC, &aH, &aE };
            uint64_t kfn = (T == 1) ? fn->hc_res_inj_norm_t1 : fn->hc_res_inj_norm_multiT;
            rc = launch((void*)(uintptr_t)kfn, (uint32_t)hc_c, (uint32_t)T, 1, 256, 1, 1, 0, stream, args, NULL);
            if (rc != 0) return rc;
        }

        /* 3. MLP HyperConnection (already_normed = 1, single fused kernels) */
        rc = run_hc_fused(
            launch, stream, fn, ws,
            h_nxt, ld->mhc_nw, ld->mhc_di_qw, ld->mhc_di_sm, ld->mhc_di_out_f, ld->mhc_d_out,
            ld->mhc_up_qw, ld->mhc_up_sm, ld->mhc_eps, ld->mhc_inv_hc, 1, T, 1
        );
        if (rc != 0) return rc;

        /* 4. Router INT8 + Softmax/TopK + Shared Expert Gate */
        {
            int32_t r_out = ld->n_exp + 1;
            void* pW = (void*)(uintptr_t)ld->router_w8;
            void* pS = (void*)(uintptr_t)ld->router_sc;
            void* pX = (void*)(uintptr_t)ws->hc_mix;
            void* pO = (void*)(uintptr_t)ws->router;
            int32_t aO = r_out, aI = H;
            uint32_t smem = (uint32_t)(16 + T * H);
            if (T == 1) {
                void* args[6] = { &pW, &pS, &pX, &pO, &aO, &aI };
                rc = launch((void*)(uintptr_t)fn->int8_gemv_t1_sm, (uint32_t)((r_out + 3) / 4), 1, 1, 256, 1, 1, smem, stream, args, NULL);
            } else {
                int32_t aT = T;
                void* args[7] = { &pW, &pS, &pX, &pO, &aT, &aO, &aI };
                rc = launch((void*)(uintptr_t)fn->int8_gemv_multiT_sm, (uint32_t)((r_out + 3) / 4), 1, 1, 256, 1, 1, smem, stream, args, NULL);
            }
            if (rc != 0) return rc;
        }
        {
            void* p0 = (void*)(uintptr_t)ws->router;
            void* p1 = (void*)(uintptr_t)ws->topk_i;
            void* p2 = (void*)(uintptr_t)ws->topk_w;
            void* p3 = (void*)(uintptr_t)ws->se_gate;
            int32_t aE = ld->n_exp, aK = ld->top_k, aN = ld->norm_topk;
            if (T == 1) {
                void* args[7] = { &p0, &p1, &p2, &p3, &aE, &aK, &aN };
                rc = launch((void*)(uintptr_t)fn->router_t1, 1, 1, 1, 256, 1, 1, 0, stream, args, NULL);
            } else {
                void* p4 = (void*)(uintptr_t)ws->dedup_slots;
                void* p5 = (void*)(uintptr_t)ws->dedup_c0;
                void* p6 = (void*)(uintptr_t)ws->dedup_c1;
                void* p7 = (void*)(uintptr_t)ws->dedup_nu;
                void* args[11] = { &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &aE, &aK, &aN };
                rc = launch((void*)(uintptr_t)fn->router_t2_dedup, 1, 1, 1, 256, 1, 1, 0, stream, args, NULL);
            }
            if (rc != 0) return rc;
        }

        /* 5. Shared Expert (single fused gate_up_silu + se_dn) */
        {
            int32_t n_chunks = H >> 5;
            int32_t lanes = (n_chunks >= 32) ? 32 : 8;
            int32_t rpb = 256 / lanes;
            uint32_t smem = (uint32_t)(T * (H + n_chunks * 8));
            void* p0 = (void*)(uintptr_t)ld->se_gu_qw;
            void* p1 = (void*)(uintptr_t)ld->se_gu_sm;
            void* p2 = (void*)(uintptr_t)ws->hc_mix;
            void* p3 = (void*)(uintptr_t)ws->se_act;
            int32_t aI = ld->se_i, aH = H;
            void* args[6] = { &p0, &p1, &p2, &p3, &aI, &aH };
            uint64_t kfn = (T == 1) ? fn->se_gu_silu_t1 : fn->se_gu_silu_t2;
            rc = launch((void*)(uintptr_t)kfn, (uint32_t)((ld->se_i + rpb - 1) / rpb), 1, 1, 256, 1, 1, smem, stream, args, NULL);
            if (rc != 0) return rc;
        }
        rc = launch_q4_gemv_fused(
            launch, stream, fn, ld->se_dn_qw, ld->se_dn_sm, ws->se_act, ws->se_out, T, H, ld->se_i
        );
        if (rc != 0) return rc;

        /* 6. Routed MoE Q3 (with fused router_t2_dedup + moe_gu_t2_dedup + moe_dn_t2_dedup for T == 2) */
        {
            int32_t K = ld->top_k;
            int32_t I = ld->moe_i;
            int32_t ng_h = H / 128;
            int32_t ng_i = I / 128;
            if (T == 2) {
                void* p0 = (void*)(uintptr_t)ld->moe_gu_qw_ptrs;
                void* p1 = (void*)(uintptr_t)ld->moe_gu_sm_ptrs;
                void* d1 = (void*)(uintptr_t)ws->dedup_slots;
                void* d2 = (void*)(uintptr_t)ws->dedup_c0;
                void* d3 = (void*)(uintptr_t)ws->dedup_c1;
                void* d4 = (void*)(uintptr_t)ws->dedup_nu;
                void* p5 = (void*)(uintptr_t)ws->hc_mix;
                void* p6 = (void*)(uintptr_t)ws->moe_act;
                int32_t aH = H, aI = I, aNGh = ng_h;
                void* gargs[12] = { &p0, &p1, &d1, &d2, &d3, &d4, &p5, &p6, &K, &aH, &aI, &aNGh };
                uint32_t smem1 = (uint32_t)(2 * (H + ng_h * 8));
                rc = launch(
                    (void*)(uintptr_t)fn->moe_gu_t2_dedup,
                    (uint32_t)((I + 31) / 32), (uint32_t)(2 * K), 1, 256, 1, 1, smem1, stream, gargs, NULL
                );
                if (rc != 0) return rc;

                void* q0 = (void*)(uintptr_t)ld->moe_dn_qw_ptrs;
                void* q1 = (void*)(uintptr_t)ld->moe_dn_sm_ptrs;
                void* q6 = (void*)(uintptr_t)ws->topk_w;
                void* q7 = (void*)(uintptr_t)ws->moe_act;
                void* q8 = (void*)(uintptr_t)ws->moe_out;
                int32_t aNGi = ng_i;
                void* qargs[13] = { &q0, &q1, &d1, &d2, &d3, &d4, &q6, &q7, &q8, &K, &aH, &aI, &aNGi };
                uint32_t smem2 = (uint32_t)(2 * K * (I + ng_i * 8));
                rc = launch(
                    (void*)(uintptr_t)fn->moe_dn_t2_dedup,
                    (uint32_t)((H + 63) / 64), 1, 1, 256, 1, 1, smem2, stream, qargs, NULL
                );
                if (rc != 0) return rc;
            } else {
                void* p0 = (void*)(uintptr_t)ld->moe_gu_qw_ptrs;
                void* p1 = (void*)(uintptr_t)ld->moe_gu_sm_ptrs;
                void* p2 = (void*)(uintptr_t)ws->topk_i;
                void* p3 = (void*)(uintptr_t)ws->hc_mix;
                void* p4 = (void*)(uintptr_t)ws->moe_act;
                int32_t aT = T, aK = K, aH = H, aI = I, aNGh = ng_h;
                void* gargs[10] = { &p0, &p1, &p2, &p3, &p4, &aT, &aK, &aH, &aI, &aNGh };
                uint32_t smem1 = (uint32_t)(H + ng_h * 8);
                rc = launch(
                    (void*)(uintptr_t)fn->moe_gu_t1,
                    (uint32_t)((I + 31) / 32), (uint32_t)(T * K), 1, 256, 1, 1, smem1, stream, gargs, NULL
                );
                if (rc != 0) return rc;

                void* q0 = (void*)(uintptr_t)ld->moe_dn_qw_ptrs;
                void* q1 = (void*)(uintptr_t)ld->moe_dn_sm_ptrs;
                void* q2 = (void*)(uintptr_t)ws->topk_i;
                void* q3 = (void*)(uintptr_t)ws->topk_w;
                void* q4 = (void*)(uintptr_t)ws->moe_act;
                void* q5 = (void*)(uintptr_t)ws->moe_out;
                int32_t aNGi = ng_i;
                void* qargs[11] = { &q0, &q1, &q2, &q3, &q4, &q5, &aT, &aK, &aH, &aI, &aNGi };
                uint32_t smem2 = (uint32_t)(K * (I + ng_i * 8));
                rc = launch(
                    (void*)(uintptr_t)fn->moe_dn,
                    (uint32_t)((H + 63) / 64), (uint32_t)T, 1, 256, 1, 1, smem2, stream, qargs, NULL
                );
                if (rc != 0) return rc;
            }
        }

        /* 7. Fused Residual Inject 2 + optional next RMSNorm */
        if (ld->next_nw != 0ULL) {
            void* p0 = (void*)(uintptr_t)h_nxt;
            void* p1 = (void*)(uintptr_t)ws->moe_out;
            void* p2 = (void*)(uintptr_t)ws->se_out;
            void* p3 = (void*)(uintptr_t)ws->se_gate;
            void* p4 = (void*)(uintptr_t)ws->hc_inj;
            void* p5 = (void*)(uintptr_t)ld->next_nw;
            void* p6 = (void*)(uintptr_t)h_cur;
            void* p7 = (void*)(uintptr_t)ws->hc_norm;
            int32_t aC = hc_c, aH = H;
            float aE = ld->next_eps;
            void* args[11] = { &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7, &aC, &aH, &aE };
            uint64_t kfn = (T == 1) ? fn->res_moe_norm_t1 : fn->res_moe_norm_multiT;
            rc = launch((void*)(uintptr_t)kfn, (uint32_t)hc_c, (uint32_t)T, 1, 256, 1, 1, 0, stream, args, NULL);
            if (rc != 0) return rc;
            normed_ready = 1;
        } else {
            void* p0 = (void*)(uintptr_t)h_nxt;
            void* p1 = (void*)(uintptr_t)ws->moe_out;
            void* p2 = (void*)(uintptr_t)ws->se_out;
            void* p3 = (void*)(uintptr_t)ws->se_gate;
            void* p4 = (void*)(uintptr_t)ws->hc_inj;
            void* p5 = (void*)(uintptr_t)h_cur;
            int32_t aC = hc_c, aH = H;
            void* args[8] = { &p0, &p1, &p2, &p3, &p4, &p5, &aC, &aH };
            uint64_t kfn = (T == 1) ? fn->res_moe_t1 : fn->res_moe_multiT;
            rc = launch(
                (void*)(uintptr_t)kfn, (uint32_t)((hc_H + 255) / 256), (uint32_t)T, 1, 256, 1, 1, 0, stream, args, NULL
            );
            if (rc != 0) return rc;
            normed_ready = 0;
        }
    }

    if (run_final) {
        rc = run_hc_fused(
            launch, stream, fn, ws,
            h_cur, ws->fhc_nw, ws->fhc_di_qw, ws->fhc_di_sm, ws->f_d_out, ws->f_d_out,
            ws->fhc_up_qw, ws->fhc_up_sm, ws->f_eps, ws->f_inv_hc, 0, T, normed_ready
        );
        if (rc != 0) return rc;

        rc = launch_quantize_pq(launch, stream, fn, ws, ws->hc_mix, T, H);
        if (rc != 0) return rc;
        rc = launch_q4_gemv_pq_already_q(
            launch, stream, fn, ws, ws->lm_qw, ws->lm_sm, ws->logits, T, ws->lm_vocab, H
        );
        if (rc != 0) return rc;
    }

    return 0;
}
