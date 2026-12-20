/*
 * Fused IEEE-754 bit-exact CUDA kernels for BehaviorBenchX WOSAC Realism Metrics.
 *
 * Implements GPU batch acceleration matching BBX_NO_FMA CPU semantics:
 *   1. wosac_interaction_batch_cuda:
 *      1 block per (scenario, rollout, timestep); loads scenario agents into shared
 *      memory (N <= 128 fast path + global fallback for N > 128), computes exact
 *      8-vertex Minkowski rounded-box signed distance, collision indication, and
 *      exact time-to-collision (TTC) in ONE single CUDA launch!
 *   2. wosac_map_batch_cuda:
 *      Builds per-scenario flat road-edge segments + 32-segment chunk AABBs once,
 *      then launches 1 warp per 32 consecutive timesteps of each (eval_agent, rollout)
 *      (plus reference trajectory) with warp-AABB chunk pruning and warp-shuffle
 *      segment broadcast (zero shared memory pressure, >90% chunk pruning, exact
 *      tie-breaking and convexity sign).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace pufferlib {

namespace {

constexpr float kLargeDist = 1e10f;
constexpr float kMaxTTC = 5.0f;
constexpr float kCollThresh = 0.0f;
constexpr float kSmallOverlap = 0.5f;
constexpr float kMaxHeadingDiff = 1.3089969389957472f;       // 75 deg in rad
constexpr float kMaxHeadingDiffSmall = 0.17453292519943295f; // 10 deg in rad

// Exact IEEE-754 round-to-nearest-even (no FMA) arithmetic helpers matching BBX_NO_FMA CPU
__device__ __forceinline__ float rn_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float rn_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float rn_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float rn_div(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ float rn_sqrt(float a) { return __fsqrt_rn(a); }

__device__ __forceinline__ float bbx_sign_f32_dev(float v) {
    return (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
}

struct DevBoxCache {
    float cx[4], cy[4];
    float ncx[4], ncy[4];
    int start_pos, start_neg;
    float dpx, dpy;
    float dnx, dny;
};

__device__ __forceinline__ void build_dev_box_cache(
    float x, float y, float shrunk_l, float shrunk_w, float c, float s, DevBoxCache& bc
) {
    const float l2 = rn_mul(shrunk_l, 0.5f);
    const float w2 = rn_mul(shrunk_w, 0.5f);
    const float lc = rn_mul(l2, c), ls = rn_mul(l2, s);
    const float wc = rn_mul(w2, c), ws = rn_mul(w2, s);

    bc.cx[0] = rn_add(rn_sub(lc, ws), x);   bc.cy[0] = rn_add(rn_add(ls, wc), y);
    bc.cx[1] = rn_add(rn_sub(-lc, ws), x);  bc.cy[1] = rn_add(rn_add(-ls, wc), y);
    bc.cx[2] = rn_add(rn_add(-lc, ws), x);  bc.cy[2] = rn_add(rn_sub(-ls, wc), y);
    bc.cx[3] = rn_add(rn_add(lc, ws), x);   bc.cy[3] = rn_add(rn_sub(ls, wc), y);

    int s_pos = 0, s_neg = 0;
    float min_yp = bc.cy[0];
    float min_yn = -bc.cy[0];
    bc.ncx[0] = -bc.cx[0];
    bc.ncy[0] = -bc.cy[0];
    #pragma unroll
    for (int i = 1; i < 4; ++i) {
        bc.ncx[i] = -bc.cx[i];
        bc.ncy[i] = -bc.cy[i];
        if (bc.cy[i] < min_yp) { min_yp = bc.cy[i]; s_pos = i; }
        if (bc.ncy[i] < min_yn) { min_yn = bc.ncy[i]; s_neg = i; }
    }
    bc.start_pos = s_pos;
    bc.start_neg = s_neg;

    const int p1 = (s_pos + 1) & 3;
    const float epx = rn_sub(bc.cx[p1], bc.cx[s_pos]);
    const float epy = rn_sub(bc.cy[p1], bc.cy[s_pos]);
    const float epl = rn_sqrt(rn_add(rn_mul(epx, epx), rn_mul(epy, epy)));
    bc.dpx = rn_div(epx, epl);
    bc.dpy = rn_div(epy, epl);

    const int n1 = (s_neg + 1) & 3;
    const float enx = rn_sub(bc.ncx[n1], bc.ncx[s_neg]);
    const float eny = rn_sub(bc.ncy[n1], bc.ncy[s_neg]);
    const float enl = rn_sqrt(rn_add(rn_mul(enx, enx), rn_mul(eny, eny)));
    bc.dnx = rn_div(enx, enl);
    bc.dny = rn_div(eny, enl);
}

__device__ __forceinline__ float exact_rounded_box_sd_dev(
    const DevBoxCache& b1, float shrink1,
    const DevBoxCache& b2, float shrink2
) {
    constexpr int kOrd1[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    constexpr int kOrd2[8] = {0, 1, 1, 2, 2, 3, 3, 0};

    const bool cond = rn_sub(rn_mul(b1.dpx, b2.dny), rn_mul(b1.dpy, b2.dnx)) >= 0.0f;
    const int s1 = b1.start_pos;
    const int s2 = b2.start_neg;

    float px[8], py[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int o1 = cond ? kOrd2[m] : kOrd1[m];
        const int o2 = cond ? kOrd1[m] : kOrd2[m];
        const int i1 = (s1 + o1) & 3;
        const int i2 = (s2 + o2) & 3;
        px[m] = rn_add(b1.cx[i1], b2.ncx[i2]);
        py[m] = rn_add(b1.cy[i1], b2.ncy[i2]);
    }

    bool is_inside = true;
    float min_d = CUDART_INF_F;
    bool has_nan = false;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int nxt = (m + 1) & 7;
        const float evx = rn_sub(px[nxt], px[m]);
        const float evy = rn_sub(py[nxt], py[m]);
        const float elen = rn_sqrt(rn_add(rn_mul(evx, evx), rn_mul(evy, evy)));
        const float tx = rn_div(evx, elen);
        const float ty = rn_div(evy, elen);
        const float nx = -ty;
        const float ny = tx;
        const float v2qx = -px[m];
        const float v2qy = -py[m];
        const float vdist = rn_sqrt(rn_add(rn_mul(v2qx, v2qx), rn_mul(v2qy, v2qy)));
        const float perp = -rn_add(rn_mul(nx, v2qx), rn_mul(ny, v2qy));
        if (!(perp <= 0.0f)) is_inside = false;
        const float proj = rn_div(rn_add(rn_mul(tx, v2qx), rn_mul(ty, v2qy)), elen);
        if (isnan(vdist)) has_nan = true;
        if (vdist < min_d) min_d = vdist;
        if (proj >= 0.0f && proj <= 1.0f) {
            const float ed = fabsf(perp);
            if (isnan(ed)) has_nan = true;
            else if (ed < min_d) min_d = ed;
        }
    }
    if (has_nan) return CUDART_NAN_F;
    const float sd = is_inside ? -min_d : min_d;
    return rn_sub(rn_sub(sd, shrink1), shrink2);
}

// ============================================================================
// 1. WOSAC Interaction Batch CUDA Kernel (Nearest Obj + Collision + TTC)
// ============================================================================

constexpr int kInterMaxSmem = 128;

__global__ void wosac_interaction_smem_kernel(
    const float* __restrict__ cx_p,       // (N_tot, R_full, T)
    const float* __restrict__ cy_p,
    const float* __restrict__ h_p,
    const bool* __restrict__ v_p,         // nullable (if !has_valid)
    const float* __restrict__ len_p,      // (N_tot,)
    const float* __restrict__ wid_p,      // (N_tot,)
    const int64_t* __restrict__ ag_ord_p, // (N_tot,)
    const int64_t* __restrict__ sag_s_p,  // (S,)
    const int64_t* __restrict__ sag_e_p,  // (S,)
    const int64_t* __restrict__ ev2res_p, // (N_tot,)
    const bool* __restrict__ rv_p,        // (N_tot, T)
    int64_t R_full,
    int64_t R_use,
    int64_t T,
    float crf_half,
    float inv_dt,
    bool has_valid,
    float* __restrict__ dist_p,           // (E, R_use, T)
    uint8_t* __restrict__ coll_p,         // (E, R_use)
    float* __restrict__ ttc_p             // (E, R_use, T)
) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const int64_t s = static_cast<int64_t>(blockIdx.z);
    const int64_t ag0 = sag_s_p[s];
    const int64_t ag1 = sag_e_p[s];
    const int N = static_cast<int>(ag1 - ag0);
    if (N <= 1 || N > kInterMaxSmem) return;

    __shared__ float s_x[kInterMaxSmem];
    __shared__ float s_y[kInterMaxSmem];
    __shared__ float s_h[kInterMaxSmem];
    __shared__ float s_c[kInterMaxSmem];
    __shared__ float s_s[kInterMaxSmem];
    __shared__ float s_sl[kInterMaxSmem];
    __shared__ float s_sw[kInterMaxSmem];
    __shared__ float s_shr[kInterMaxSmem];
    __shared__ float s_rmax[kInterMaxSmem];
    __shared__ float s_hl[kInterMaxSmem];
    __shared__ float s_hw[kInterMaxSmem];
    __shared__ float s_spd[kInterMaxSmem];
    __shared__ uint8_t s_val[kInterMaxSmem];
    __shared__ int64_t s_re[kInterMaxSmem];
    __shared__ int64_t s_orig[kInterMaxSmem];
    __shared__ int s_nv;

    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) s_nv = 0;
    __syncthreads();

    const bool do_ttc = (t >= 1 && t <= T - 2);
    if (tid < N) {
        const int64_t orig_n = ag_ord_p[ag0 + tid];
        const int64_t off = (orig_n * R_full + r) * T + t;
        const float x = cx_p[off];
        const float y = cy_p[off];
        const float h = h_p[off];
        const uint8_t val = (!has_valid || v_p[off]) ? 1u : 0u;
        const float l = len_p[orig_n];
        const float w = wid_p[orig_n];
        const float min_lw = (l < w) ? l : w;
        const float shr = rn_mul(min_lw, crf_half);
        const float sl = rn_sub(l, rn_mul(2.0f, shr));
        const float sw = rn_sub(w, rn_mul(2.0f, shr));
        const float rmax = rn_add(rn_mul(0.5f, rn_sqrt(rn_add(rn_mul(sl, sl), rn_mul(sw, sw)))), shr);

        s_x[tid] = x;
        s_y[tid] = y;
        s_h[tid] = h;
        s_c[tid] = cosf(h);
        s_s[tid] = sinf(h);
        s_sl[tid] = sl;
        s_sw[tid] = sw;
        s_shr[tid] = shr;
        s_rmax[tid] = rmax;
        s_hl[tid] = rn_mul(l, 0.5f);
        s_hw[tid] = rn_mul(w, 0.5f);
        s_val[tid] = val;
        s_re[tid] = ev2res_p[orig_n];
        s_orig[tid] = orig_n;

        if (do_ttc) {
            const float dx = rn_mul(rn_sub(cx_p[off + 1], cx_p[off - 1]), 0.5f);
            const float dy = rn_mul(rn_sub(cy_p[off + 1], cy_p[off - 1]), 0.5f);
            s_spd[tid] = rn_mul(rn_sqrt(rn_add(rn_mul(dx, dx), rn_mul(dy, dy))), inv_dt);
        } else {
            s_spd[tid] = 0.0f;
        }
        if (val) atomicAdd(&s_nv, 1);
    }
    __syncthreads();

    if (tid >= N) return;
    const int64_t re = s_re[tid];
    if (re < 0) return;

    const int64_t RT = R_use * T;
    const int64_t rt = r * T + t;
    const int64_t orig_e = s_orig[tid];

    // 1. Nearest-object signed distance + collision indication
    float best_sd = kLargeDist;
    if (s_val[tid] && s_nv > 1) {
        const float ex = s_x[tid];
        const float ey = s_y[tid];
        const float rmax_e = s_rmax[tid];
        float best_d2 = CUDART_INF_F;
        int best_k = -1;
        for (int k = 0; k < N; ++k) {
            if (k == tid || !s_val[k]) continue;
            const float dx = rn_sub(ex, s_x[k]);
            const float dy = rn_sub(ey, s_y[k]);
            const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
            if (d2 < best_d2 || best_k < 0) {
                best_d2 = d2;
                best_k = k;
            }
        }
        if (best_k >= 0) {
            DevBoxCache bc_e, bc_k;
            build_dev_box_cache(ex, ey, s_sl[tid], s_sw[tid], s_c[tid], s_s[tid], bc_e);
            build_dev_box_cache(s_x[best_k], s_y[best_k], s_sl[best_k], s_sw[best_k], s_c[best_k], s_s[best_k], bc_k);
            best_sd = exact_rounded_box_sd_dev(bc_e, s_shr[tid], bc_k, s_shr[best_k]);
            if (!isnan(best_sd)) {
                if (best_sd > kLargeDist) best_sd = kLargeDist;
                for (int k = 0; k < N; ++k) {
                    if (k == tid || k == best_k || !s_val[k]) continue;
                    const float dx = rn_sub(ex, s_x[k]);
                    const float dy = rn_sub(ey, s_y[k]);
                    const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                    const float lim_hi = rn_add(rn_mul(rn_add(rn_add(rn_add(best_sd, 1e-4f), rmax_e), s_rmax[k]), 1.0002f), 1e-3f);
                    const float thresh2 = (lim_hi < 0.0f) ? -1.0f : rn_mul(lim_hi, lim_hi);
                    if (d2 > thresh2) continue;
                    build_dev_box_cache(s_x[k], s_y[k], s_sl[k], s_sw[k], s_c[k], s_s[k], bc_k);
                    const float sd = exact_rounded_box_sd_dev(bc_e, s_shr[tid], bc_k, s_shr[k]);
                    if (isnan(sd)) {
                        best_sd = sd;
                        break;
                    }
                    if (sd < best_sd) best_sd = sd;
                }
            }
        }
    }
    dist_p[re * RT + rt] = best_sd;
    if (rv_p[orig_e * T + t] && best_sd < kCollThresh) {
        coll_p[re * R_use + r] = 1u;
    }

    // 2. Time-to-collision (TTC)
    float out_ttc = kMaxTTC;
    if (do_ttc) {
        const float espd = s_spd[tid];
        if (espd > 0.0f) {
            const float ex = s_x[tid];
            const float ey = s_y[tid];
            const float eh = s_h[tid];
            const float ehl = s_hl[tid];
            const float ehw = s_hw[tid];
            const float cn = s_c[tid];
            const float sn = -s_s[tid];
            const float max_ld_cap = isfinite(espd)
                ? rn_add(rn_mul(rn_mul(kMaxTTC, espd), 1.001f), 1e-3f)
                : CUDART_INF_F;

            // Default best_spd matches CPU argmin default (first valid agent in scenario, or agent 0)
            float best_spd = s_spd[0];
            if (has_valid) {
                for (int k = 0; k < N; ++k) {
                    if (s_val[k]) {
                        best_spd = s_spd[k];
                        break;
                    }
                }
            }
            float best_ld = kLargeDist;
            for (int k = 0; k < N; ++k) {
                if (!s_val[k]) continue;
                const float yd = fabsf(rn_sub(s_h[k], eh));
                if (!(yd <= kMaxHeadingDiff)) continue;
                const float rx = rn_sub(s_x[k], ex);
                const float ry = rn_sub(s_y[k], ey);
                const float rotx = rn_sub(rn_mul(cn, rx), rn_mul(sn, ry));
                const float rx_m_ehl = rn_sub(rotx, ehl);
                if (!(rx_m_ehl > 0.0f)) continue;
                const float roty = rn_add(rn_mul(sn, rx), rn_mul(cn, ry));
                const float abs_roty = fabsf(roty);
                const float sy_ub = (yd < 1.0f) ? yd : 1.0f;
                const float hl_abs = fabsf(s_hl[k]);
                const float hw_abs = fabsf(s_hw[k]);
                const float lat_off_ub = rn_add(rn_add(rn_mul(hl_abs, sy_ub), hw_abs), 1e-5f);
                if (!(rn_sub(rn_sub(abs_roty, ehw), lat_off_ub) < 0.0f)) continue;
                const float lb = rn_sub(rx_m_ehl, rn_add(rn_add(hl_abs, rn_mul(hw_abs, sy_ub)), 1e-5f));
                if (!(lb <= max_ld_cap) || lb > best_ld) continue;

                const float ac = fabsf(cosf(yd));
                const float as = fabsf(sinf(yd));
                const float long_dist = rn_sub(rx_m_ehl, rn_add(rn_mul(s_hl[k], ac), rn_mul(s_hw[k], as)));
                if (!(long_dist > 0.0f)) continue;
                const float lat_ov = rn_sub(rn_sub(abs_roty, ehw), rn_add(rn_mul(s_hl[k], as), rn_mul(s_hw[k], ac)));
                if (!(lat_ov < 0.0f)) continue;
                if (!(lat_ov < -kSmallOverlap || yd <= kMaxHeadingDiffSmall)) continue;
                if (long_dist < best_ld) {
                    best_ld = long_dist;
                    best_spd = s_spd[k];
                }
            }
            const float rel_spd = rn_sub(espd, best_spd);
            if (rel_spd > 0.0f) {
                const float ttc = rn_div(best_ld, rel_spd);
                out_ttc = (ttc < kMaxTTC) ? ttc : kMaxTTC;
            }
        }
    }
    ttc_p[re * RT + rt] = out_ttc;
}

// Global-memory fallback for rare scenarios with N > 128 agents (1 thread per eval agent per (r, t))
__global__ void wosac_interaction_large_kernel(
    const float* __restrict__ cx_p,
    const float* __restrict__ cy_p,
    const float* __restrict__ h_p,
    const bool* __restrict__ v_p,
    const float* __restrict__ len_p,
    const float* __restrict__ wid_p,
    const int64_t* __restrict__ ag_ord_p,
    const int64_t* __restrict__ sag_s_p,
    const int64_t* __restrict__ sag_e_p,
    const int64_t* __restrict__ ev2res_p,
    const bool* __restrict__ rv_p,
    int64_t R_full,
    int64_t R_use,
    int64_t T,
    float crf_half,
    float inv_dt,
    bool has_valid,
    float* __restrict__ dist_p,
    uint8_t* __restrict__ coll_p,
    float* __restrict__ ttc_p
) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const int64_t s = static_cast<int64_t>(blockIdx.z);
    const int64_t ag0 = sag_s_p[s];
    const int64_t ag1 = sag_e_p[s];
    const int64_t N = ag1 - ag0;
    if (N <= kInterMaxSmem) return;

    const int64_t RT = R_use * T;
    const int64_t rt = r * T + t;
    const bool do_ttc = (t >= 1 && t <= T - 2);

    for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
        const int64_t orig_e = ag_ord_p[ag0 + n];
        const int64_t re = ev2res_p[orig_e];
        if (re < 0) continue;

        const int64_t off_e = (orig_e * R_full + r) * T + t;
        const bool e_val = (!has_valid || v_p[off_e]);
        const float ex = cx_p[off_e];
        const float ey = cy_p[off_e];
        const float eh = h_p[off_e];
        const float ec = cosf(eh), es = sinf(eh);
        const float el = len_p[orig_e], ew = wid_p[orig_e];
        const float eshr = rn_mul((el < ew ? el : ew), crf_half);
        const float esl = rn_sub(el, rn_mul(2.0f, eshr));
        const float esw = rn_sub(ew, rn_mul(2.0f, eshr));
        const float ermax = rn_add(rn_mul(0.5f, rn_sqrt(rn_add(rn_mul(esl, esl), rn_mul(esw, esw)))), eshr);

        float best_sd = kLargeDist;
        if (e_val) {
            float best_d2 = CUDART_INF_F;
            int64_t best_k = -1;
            for (int64_t k = 0; k < N; ++k) {
                if (k == n) continue;
                const int64_t ok = ag_ord_p[ag0 + k];
                const int64_t off_k = (ok * R_full + r) * T + t;
                if (has_valid && !v_p[off_k]) continue;
                const float dx = rn_sub(ex, cx_p[off_k]);
                const float dy = rn_sub(ey, cy_p[off_k]);
                const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                if (d2 < best_d2 || best_k < 0) {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            if (best_k >= 0) {
                DevBoxCache bc_e, bc_k;
                build_dev_box_cache(ex, ey, esl, esw, ec, es, bc_e);
                const int64_t ob = ag_ord_p[ag0 + best_k];
                const int64_t off_b = (ob * R_full + r) * T + t;
                const float bl = len_p[ob], bw = wid_p[ob];
                const float bshr = rn_mul((bl < bw ? bl : bw), crf_half);
                const float bsl = rn_sub(bl, rn_mul(2.0f, bshr));
                const float bsw = rn_sub(bw, rn_mul(2.0f, bshr));
                build_dev_box_cache(cx_p[off_b], cy_p[off_b], bsl, bsw, cosf(h_p[off_b]), sinf(h_p[off_b]), bc_k);
                best_sd = exact_rounded_box_sd_dev(bc_e, eshr, bc_k, bshr);
                if (!isnan(best_sd)) {
                    if (best_sd > kLargeDist) best_sd = kLargeDist;
                    for (int64_t k = 0; k < N; ++k) {
                        if (k == n || k == best_k) continue;
                        const int64_t ok = ag_ord_p[ag0 + k];
                        const int64_t off_k = (ok * R_full + r) * T + t;
                        if (has_valid && !v_p[off_k]) continue;
                        const float dx = rn_sub(ex, cx_p[off_k]);
                        const float dy = rn_sub(ey, cy_p[off_k]);
                        const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                        const float kl = len_p[ok], kw = wid_p[ok];
                        const float kshr = rn_mul((kl < kw ? kl : kw), crf_half);
                        const float ksl = rn_sub(kl, rn_mul(2.0f, kshr));
                        const float ksw = rn_sub(kw, rn_mul(2.0f, kshr));
                        const float krmax = rn_add(rn_mul(0.5f, rn_sqrt(rn_add(rn_mul(ksl, ksl), rn_mul(ksw, ksw)))), kshr);
                        const float lim_hi = rn_add(rn_mul(rn_add(rn_add(rn_add(best_sd, 1e-4f), ermax), krmax), 1.0002f), 1e-3f);
                        const float thresh2 = (lim_hi < 0.0f) ? -1.0f : rn_mul(lim_hi, lim_hi);
                        if (d2 > thresh2) continue;
                        build_dev_box_cache(cx_p[off_k], cy_p[off_k], ksl, ksw, cosf(h_p[off_k]), sinf(h_p[off_k]), bc_k);
                        const float sd = exact_rounded_box_sd_dev(bc_e, eshr, bc_k, kshr);
                        if (isnan(sd)) { best_sd = sd; break; }
                        if (sd < best_sd) best_sd = sd;
                    }
                }
            }
        }
        dist_p[re * RT + rt] = best_sd;
        if (rv_p[orig_e * T + t] && best_sd < kCollThresh) {
            coll_p[re * R_use + r] = 1u;
        }

        float out_ttc = kMaxTTC;
        if (do_ttc) {
            const float edx = rn_mul(rn_sub(cx_p[off_e + 1], cx_p[off_e - 1]), 0.5f);
            const float edy = rn_mul(rn_sub(cy_p[off_e + 1], cy_p[off_e - 1]), 0.5f);
            const float espd = rn_mul(rn_sqrt(rn_add(rn_mul(edx, edx), rn_mul(edy, edy))), inv_dt);
            if (espd > 0.0f) {
                const float ehl = rn_mul(el, 0.5f), ehw = rn_mul(ew, 0.5f);
                const float cn = ec, sn = -es;
                const float max_ld_cap = isfinite(espd)
                    ? rn_add(rn_mul(rn_mul(kMaxTTC, espd), 1.001f), 1e-3f)
                    : CUDART_INF_F;
                float best_spd = 0.0f;
                for (int64_t k = 0; k < N; ++k) {
                    const int64_t ok = ag_ord_p[ag0 + k];
                    const int64_t off_k = (ok * R_full + r) * T + t;
                    if (!has_valid || v_p[off_k]) {
                        const float kdx = rn_mul(rn_sub(cx_p[off_k + 1], cx_p[off_k - 1]), 0.5f);
                        const float kdy = rn_mul(rn_sub(cy_p[off_k + 1], cy_p[off_k - 1]), 0.5f);
                        best_spd = rn_mul(rn_sqrt(rn_add(rn_mul(kdx, kdx), rn_mul(kdy, kdy))), inv_dt);
                        break;
                    }
                }
                float best_ld = kLargeDist;
                for (int64_t k = 0; k < N; ++k) {
                    const int64_t ok = ag_ord_p[ag0 + k];
                    const int64_t off_k = (ok * R_full + r) * T + t;
                    if (has_valid && !v_p[off_k]) continue;
                    const float yd = fabsf(rn_sub(h_p[off_k], eh));
                    if (!(yd <= kMaxHeadingDiff)) continue;
                    const float rx = rn_sub(cx_p[off_k], ex);
                    const float ry = rn_sub(cy_p[off_k], ey);
                    const float rotx = rn_sub(rn_mul(cn, rx), rn_mul(sn, ry));
                    const float rx_m_ehl = rn_sub(rotx, ehl);
                    if (!(rx_m_ehl > 0.0f)) continue;
                    const float roty = rn_add(rn_mul(sn, rx), rn_mul(cn, ry));
                    const float abs_roty = fabsf(roty);
                    const float khl = rn_mul(len_p[ok], 0.5f), khw = rn_mul(wid_p[ok], 0.5f);
                    const float sy_ub = (yd < 1.0f) ? yd : 1.0f;
                    const float hl_abs = fabsf(khl), hw_abs = fabsf(khw);
                    const float lat_off_ub = rn_add(rn_add(rn_mul(hl_abs, sy_ub), hw_abs), 1e-5f);
                    if (!(rn_sub(rn_sub(abs_roty, ehw), lat_off_ub) < 0.0f)) continue;
                    const float lb = rn_sub(rx_m_ehl, rn_add(rn_add(hl_abs, rn_mul(hw_abs, sy_ub)), 1e-5f));
                    if (!(lb <= max_ld_cap) || lb > best_ld) continue;

                    const float ac = fabsf(cosf(yd));
                    const float as = fabsf(sinf(yd));
                    const float long_dist = rn_sub(rx_m_ehl, rn_add(rn_mul(khl, ac), rn_mul(khw, as)));
                    if (!(long_dist > 0.0f)) continue;
                    const float lat_ov = rn_sub(rn_sub(abs_roty, ehw), rn_add(rn_mul(khl, as), rn_mul(khw, ac)));
                    if (!(lat_ov < 0.0f)) continue;
                    if (!(lat_ov < -kSmallOverlap || yd <= kMaxHeadingDiffSmall)) continue;
                    if (long_dist < best_ld) {
                        best_ld = long_dist;
                        const float kdx = rn_mul(rn_sub(cx_p[off_k + 1], cx_p[off_k - 1]), 0.5f);
                        const float kdy = rn_mul(rn_sub(cy_p[off_k + 1], cy_p[off_k - 1]), 0.5f);
                        best_spd = rn_mul(rn_sqrt(rn_add(rn_mul(kdx, kdx), rn_mul(kdy, kdy))), inv_dt);
                    }
                }
                const float rel_spd = rn_sub(espd, best_spd);
                if (rel_spd > 0.0f) {
                    const float ttc = rn_div(best_ld, rel_spd);
                    out_ttc = (ttc < kMaxTTC) ? ttc : kMaxTTC;
                }
            }
        }
        ttc_p[re * RT + rt] = out_ttc;
    }
}

// ============================================================================
// 2. WOSAC Map Batch CUDA Kernel (Warp-AABB 32-Seg Chunk Pruning + Broadcast)
// ============================================================================

__device__ __forceinline__ float warp_reduce_min(float v) {
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float box_to_box_d2_dev(
    float ax0, float ax1, float ay0, float ay1,
    float bx0, float bx1, float by0, float by1
) {
    float dx = 0.0f;
    if (ax1 < bx0) dx = bx0 - ax1;
    else if (bx1 < ax0) dx = ax0 - bx1;
    float dy = 0.0f;
    if (ay1 < by0) dy = by0 - ay1;
    else if (by1 < ay0) dy = ay0 - by1;
    return dx * dx + dy * dy;
}

__device__ __forceinline__ float finalize_corner_sd_dev(
    float px, float py, float best_d2, float best_rt, int32_t best_k,
    const float* __restrict__ st_x,
    const float* __restrict__ st_y,
    const float* __restrict__ ste_x,
    const float* __restrict__ ste_y,
    const int32_t* __restrict__ pidx,
    const int32_t* __restrict__ nidx,
    const uint8_t* __restrict__ flags
) {
    const float dist_2d = rn_sqrt(best_d2);
    const float spx_k = rn_sub(px, st_x[best_k]);
    const float spy_k = rn_sub(py, st_y[best_k]);
    const float n_k = bbx_sign_f32_dev(rn_sub(rn_mul(spx_k, ste_y[best_k]), rn_mul(spy_k, ste_x[best_k])));
    const uint8_t fl = flags[best_k];  // bit0=pv, bit1=nv, bit2=cb, bit3=ca

    float sign_k = n_k;
    if (best_rt < 0.0f && (fl & 1u)) {
        const int32_t pi = pidx[best_k];
        const float n_p = bbx_sign_f32_dev(
            rn_sub(rn_mul(rn_sub(px, st_x[pi]), ste_y[pi]), rn_mul(rn_sub(py, st_y[pi]), ste_x[pi])));
        sign_k = (fl & 4u) ? ((n_k > n_p) ? n_k : n_p) : ((n_k < n_p) ? n_k : n_p);
    } else if (best_rt > 1.0f && (fl & 2u)) {
        const int32_t ni = nidx[best_k];
        const float n_n = bbx_sign_f32_dev(
            rn_sub(rn_mul(rn_sub(px, st_x[ni]), ste_y[ni]), rn_mul(rn_sub(py, st_y[ni]), ste_x[ni])));
        sign_k = (fl & 8u) ? ((n_k > n_n) ? n_k : n_n) : ((n_k < n_n) ? n_k : n_n);
    }
    return rn_mul(sign_k, dist_2d);
}

// 1 warp = 32 consecutive timesteps of 1 (eval_agent e, rollout r_slot).
// r_slot in [0, R_sim_use) => sim rollout; r_slot == R_sim_use => ref trajectory!
__global__ void wosac_map_warp_kernel(
    const float* __restrict__ sim_x,       // (N_tot, R_sim_full, T)
    const float* __restrict__ sim_y,
    const float* __restrict__ sim_h,
    const float* __restrict__ ref_x,       // (N_tot, T)
    const float* __restrict__ ref_y,
    const float* __restrict__ ref_h,
    const bool* __restrict__ ref_valid,    // (N_tot, T)
    const float* __restrict__ len_p,       // (N_tot,)
    const float* __restrict__ wid_p,       // (N_tot,)
    const int64_t* __restrict__ ev_idx_p,  // (E,)
    const int32_t* __restrict__ ev_scen_p, // (E,) scenario index s in [0, S)
    const int32_t* __restrict__ scen_seg_s,// (S,)
    const int32_t* __restrict__ scen_seg_e,// (S,)
    const int32_t* __restrict__ scen_chk_s,// (S,)
    const int32_t* __restrict__ scen_chk_e,// (S,)
    const float* __restrict__ st_x,        // (TotalSegs,)
    const float* __restrict__ st_y,
    const float* __restrict__ ste_x,
    const float* __restrict__ ste_y,
    const float* __restrict__ invd,
    const int32_t* __restrict__ pidx,
    const int32_t* __restrict__ nidx,
    const uint8_t* __restrict__ flags,     // bit0=pv, bit1=nv, bit2=cb, bit3=ca
    const float4* __restrict__ chk_aabb,   // (TotalChunks,) (minx, maxx, miny, maxy)
    int64_t E,
    int64_t R_sim_full,
    int64_t R_sim_use,
    int64_t T,
    int t_chunks,
    float offroad_thresh,
    float* __restrict__ sim_dist,          // (E, R_sim_use, T)
    uint8_t* __restrict__ sim_off,         // (E, R_sim_use)
    float* __restrict__ ref_dist,          // (E, T)
    uint8_t* __restrict__ ref_off          // (E,)
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t wp_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t total_r = R_sim_use + 1;  // last slot = ref
    const int64_t total_wps = E * total_r * t_chunks;
    if (wp_id >= total_wps) return;

    const int tc = static_cast<int>(wp_id % t_chunks);
    const int64_t er = wp_id / t_chunks;
    const int64_t r_slot = er % total_r;
    const int64_t e = er / total_r;
    const bool is_ref = (r_slot == R_sim_use);
    const int64_t t = static_cast<int64_t>(tc) * 32 + lane;
    const int64_t orig_n = ev_idx_p[e];
    const int32_t scen = ev_scen_p[e];

    const int32_t seg0 = scen_seg_s[scen];
    const int32_t seg1 = scen_seg_e[scen];
    const int32_t chk0 = scen_chk_s[scen];
    const int32_t chk1 = scen_chk_e[scen];

    if (seg1 <= seg0) {
        if (t < T) {
            const bool rv = ref_valid[orig_n * T + t];
            if (is_ref) {
                const float v = rv ? kLargeDist : -kLargeDist;
                ref_dist[e * T + t] = v;
                if (rv && v > offroad_thresh) ref_off[e] = 1u;
            } else {
                sim_dist[(e * R_sim_use + r_slot) * T + t] = kLargeDist;
                if (rv && kLargeDist > offroad_thresh) sim_off[e * R_sim_use + r_slot] = 1u;
            }
        }
        return;
    }

    bool active = (t < T);
    bool rv_t = false;
    float px[4], py[4];
    float qmin_x = CUDART_INF_F, qmax_x = -CUDART_INF_F;
    float qmin_y = CUDART_INF_F, qmax_y = -CUDART_INF_F;

    if (active) {
        rv_t = ref_valid[orig_n * T + t];
        if (is_ref && !rv_t) {
            ref_dist[e * T + t] = -kLargeDist;
            active = false;
        } else {
            const float x = is_ref ? ref_x[orig_n * T + t] : sim_x[(orig_n * R_sim_full + r_slot) * T + t];
            const float y = is_ref ? ref_y[orig_n * T + t] : sim_y[(orig_n * R_sim_full + r_slot) * T + t];
            const float h = is_ref ? ref_h[orig_n * T + t] : sim_h[(orig_n * R_sim_full + r_slot) * T + t];
            const float l2 = rn_mul(len_p[orig_n], 0.5f);
            const float w2 = rn_mul(wid_p[orig_n], 0.5f);
            const float cf = cosf(h);
            const float sf = sinf(h);
            const float lc = rn_mul(l2, cf), ls = rn_mul(l2, sf);
            const float wc = rn_mul(w2, cf), ws = rn_mul(w2, sf);

            px[0] = rn_add(rn_sub(lc, ws), x);   py[0] = rn_add(rn_add(ls, wc), y);
            px[1] = rn_add(rn_sub(-lc, ws), x);  py[1] = rn_add(rn_add(-ls, wc), y);
            px[2] = rn_add(rn_add(-lc, ws), x);  py[2] = rn_add(rn_sub(-ls, wc), y);
            px[3] = rn_add(rn_add(lc, ws), x);   py[3] = rn_add(rn_sub(ls, wc), y);

            if (!isfinite(px[0]) || !isfinite(py[0]) || !isfinite(px[1]) || !isfinite(py[1]) ||
                !isfinite(px[2]) || !isfinite(py[2]) || !isfinite(px[3]) || !isfinite(py[3])) {
                if (is_ref) ref_dist[e * T + t] = CUDART_NAN_F;
                else sim_dist[(e * R_sim_use + r_slot) * T + t] = CUDART_NAN_F;
                active = false;
            } else {
                qmin_x = fminf(fminf(px[0], px[1]), fminf(px[2], px[3]));
                qmax_x = fmaxf(fmaxf(px[0], px[1]), fmaxf(px[2], px[3]));
                qmin_y = fminf(fminf(py[0], py[1]), fminf(py[2], py[3]));
                qmax_y = fmaxf(fmaxf(py[0], py[1]), fmaxf(py[2], py[3]));
            }
        }
    }

    const float wmin_x = warp_reduce_min(qmin_x);
    const float wmax_x = warp_reduce_max(qmax_x);
    const float wmin_y = warp_reduce_min(qmin_y);
    const float wmax_y = warp_reduce_max(qmax_y);
    if (wmin_x > wmax_x) return;

    const float wcx = 0.5f * (wmin_x + wmax_x);
    const float wcy = 0.5f * (wmin_y + wmax_y);

    float best_d2[4] = {CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F};
    float best_rt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t best_k[4] = {seg0, seg0, seg0, seg0};

    // Helper: evaluate all <=32 segments of chunk ch via coalesced load + warp shuffle broadcast
    auto eval_chunk = [&](int32_t ch) {
        const int32_t s_base = seg0 + (ch - chk0) * 32;
        const int32_t s_cnt = min(32, seg1 - s_base);
        const int32_t my_s = s_base + lane;
        const float lsx = (lane < s_cnt) ? st_x[my_s] : 0.0f;
        const float lsy = (lane < s_cnt) ? st_y[my_s] : 0.0f;
        const float lex = (lane < s_cnt) ? ste_x[my_s] : 0.0f;
        const float ley = (lane < s_cnt) ? ste_y[my_s] : 0.0f;
        const float linv = (lane < s_cnt) ? invd[my_s] : 0.0f;

        for (int j = 0; j < s_cnt; ++j) {
            const float sx = __shfl_sync(0xffffffffu, lsx, j);
            const float sy = __shfl_sync(0xffffffffu, lsy, j);
            const float ex = __shfl_sync(0xffffffffu, lex, j);
            const float ey = __shfl_sync(0xffffffffu, ley, j);
            const float inv = __shfl_sync(0xffffffffu, linv, j);
            const int32_t seg_idx = s_base + j;
            if (active) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float spx = rn_sub(px[c], sx);
                    const float spy = rn_sub(py[c], sy);
                    const float rt = rn_mul(rn_add(rn_mul(spx, ex), rn_mul(spy, ey)), inv);
                    const float tc_v = (rt < 0.0f) ? 0.0f : ((rt > 1.0f) ? 1.0f : rt);
                    const float dx = rn_sub(spx, rn_mul(ex, tc_v));
                    const float dy = rn_sub(spy, rn_mul(ey, tc_v));
                    const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                    if (d2 < best_d2[c] || (d2 == best_d2[c] && seg_idx < best_k[c])) {
                        best_d2[c] = d2;
                        best_rt[c] = rt;
                        best_k[c] = seg_idx;
                    }
                }
            }
        }
    };

    // Pass 1: find nearest chunk AABB to warp center to seed tight warp_thresh immediately
    const int32_t n_chunks = chk1 - chk0;
    float seed_d2 = CUDART_INF_F;
    int32_t seed_ch = chk0;
    for (int32_t base = chk0; base < chk1; base += 32) {
        const int32_t ch = base + lane;
        if (ch < chk1) {
            const float4 bb = chk_aabb[ch];
            const float cd2 = box_to_box_d2_dev(wcx, wcx, wcy, wcy, bb.x, bb.y, bb.z, bb.w);
            if (cd2 < seed_d2) {
                seed_d2 = cd2;
                seed_ch = ch;
            }
        }
    }
    // Warp argmin for seed_ch
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float od = __shfl_xor_sync(0xffffffffu, seed_d2, off);
        const int32_t oc = __shfl_xor_sync(0xffffffffu, seed_ch, off);
        if (od < seed_d2 || (od == seed_d2 && oc < seed_ch)) {
            seed_d2 = od;
            seed_ch = oc;
        }
    }
    eval_chunk(seed_ch);

    auto compute_warp_thresh = [&]() -> float {
        float lmax = 0.0f;
        if (active) {
            lmax = fmaxf(fmaxf(best_d2[0], best_d2[1]), fmaxf(best_d2[2], best_d2[3]));
        }
        const float wm = warp_reduce_max(lmax);
        return wm * 1.001f + 1e-3f;
    };
    float warp_thresh = compute_warp_thresh();

    // Pass 2: exact pruned scan over all chunks (32 chunks tested per ballot)
    for (int32_t base = chk0; base < chk1; base += 32) {
        const int32_t ch = base + lane;
        bool hit = false;
        if (ch < chk1 && ch != seed_ch) {
            const float4 bb = chk_aabb[ch];
            const float bd2 = box_to_box_d2_dev(wmin_x, wmax_x, wmin_y, wmax_y, bb.x, bb.y, bb.z, bb.w);
            hit = (bd2 <= warp_thresh);
        }
        unsigned mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= mask - 1u;
            const int32_t cur_ch = base + bit;
            // Re-check against tightened warp_thresh
            const float4 bb = chk_aabb[cur_ch];
            const float bd2 = box_to_box_d2_dev(wmin_x, wmax_x, wmin_y, wmax_y, bb.x, bb.y, bb.z, bb.w);
            if (bd2 > warp_thresh) continue;
            eval_chunk(cur_ch);
            warp_thresh = compute_warp_thresh();
        }
    }

    if (active) {
        float d[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            d[c] = finalize_corner_sd_dev(
                px[c], py[c], best_d2[c], best_rt[c], best_k[c],
                st_x, st_y, ste_x, ste_y, pidx, nidx, flags
            );
        }
        float res_v;
        if (isnan(d[0]) || isnan(d[1]) || isnan(d[2]) || isnan(d[3])) {
            res_v = CUDART_NAN_F;
        } else {
            const float m01 = (d[0] >= d[1]) ? d[0] : d[1];
            const float m23 = (d[2] >= d[3]) ? d[2] : d[3];
            res_v = (m01 >= m23) ? m01 : m23;
        }
        if (is_ref) {
            ref_dist[e * T + t] = res_v;
            if (rv_t && res_v > offroad_thresh) ref_off[e] = 1u;
        } else {
            sim_dist[(e * R_sim_use + r_slot) * T + t] = res_v;
            if (rv_t && res_v > offroad_thresh) sim_off[e * R_sim_use + r_slot] = 1u;
        }
    }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> wosac_interaction_batch_cuda(
    torch::Tensor center_x,
    torch::Tensor center_y,
    torch::Tensor heading,
    torch::Tensor valid,
    torch::Tensor length,
    torch::Tensor width,
    torch::Tensor agent_order,
    torch::Tensor scen_ag_starts,
    torch::Tensor scen_ag_ends,
    torch::Tensor eval_to_result,
    torch::Tensor ref_valid,
    int64_t E,
    int64_t R_use,
    double corner_rounding_factor,
    double seconds_per_step,
    bool has_large_scen
) {
    TORCH_CHECK(center_x.is_cuda() && center_y.is_cuda() && heading.is_cuda(),
                "wosac_interaction_batch_cuda requires CUDA tensors");
    c10::cuda::CUDAGuard device_guard(center_x.device());

    auto cx_c = center_x.to(torch::kFloat32).contiguous();
    auto cy_c = center_y.to(torch::kFloat32).contiguous();
    auto h_c = heading.to(torch::kFloat32).contiguous();
    const bool has_valid = (valid.numel() > 0);
    auto v_c = has_valid ? valid.to(torch::kBool).contiguous() : valid;
    auto len_c = length.to(torch::kFloat32).contiguous();
    auto wid_c = width.to(torch::kFloat32).contiguous();
    auto ag_ord_c = agent_order.to(torch::kInt64).contiguous();
    auto sag_s_c = scen_ag_starts.to(torch::kInt64).contiguous();
    auto sag_e_c = scen_ag_ends.to(torch::kInt64).contiguous();
    auto ev2res_c = eval_to_result.to(torch::kInt64).contiguous();
    auto rv_c = ref_valid.to(torch::kBool).contiguous();

    const int64_t R_full = cx_c.size(1);
    const int64_t T = cx_c.size(2);
    const int64_t S = sag_s_c.size(0);

    auto fopts = cx_c.options().dtype(torch::kFloat32);
    auto u8opts = cx_c.options().dtype(torch::kUInt8);
    auto dist_out = torch::full({E, R_use, T}, kLargeDist, fopts);
    auto coll_u8 = torch::zeros({E, R_use}, u8opts);
    auto ttc_out = torch::full({E, R_use, T}, kMaxTTC, fopts);

    if (E == 0 || R_use == 0 || T == 0 || S == 0) {
        return std::make_tuple(dist_out, coll_u8.to(torch::kBool), ttc_out);
    }

    const float crf_half = static_cast<float>(0.5 * corner_rounding_factor);
    const float inv_dt = static_cast<float>(1.0 / seconds_per_step);
    auto stream = at::cuda::getCurrentCUDAStream();

    dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(R_use), static_cast<unsigned int>(S));
    wosac_interaction_smem_kernel<<<grid, 128, 0, stream>>>(
        cx_c.data_ptr<float>(),
        cy_c.data_ptr<float>(),
        h_c.data_ptr<float>(),
        has_valid ? v_c.data_ptr<bool>() : nullptr,
        len_c.data_ptr<float>(),
        wid_c.data_ptr<float>(),
        ag_ord_c.data_ptr<int64_t>(),
        sag_s_c.data_ptr<int64_t>(),
        sag_e_c.data_ptr<int64_t>(),
        ev2res_c.data_ptr<int64_t>(),
        rv_c.data_ptr<bool>(),
        R_full, R_use, T, crf_half, inv_dt, has_valid,
        dist_out.data_ptr<float>(),
        coll_u8.data_ptr<uint8_t>(),
        ttc_out.data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // Also handle any rare scenario with N > 128 agents (ZERO D2H sync via host flag)
    if (has_large_scen) {
        wosac_interaction_large_kernel<<<grid, 128, 0, stream>>>(
            cx_c.data_ptr<float>(),
            cy_c.data_ptr<float>(),
            h_c.data_ptr<float>(),
            has_valid ? v_c.data_ptr<bool>() : nullptr,
            len_c.data_ptr<float>(),
            wid_c.data_ptr<float>(),
            ag_ord_c.data_ptr<int64_t>(),
            sag_s_c.data_ptr<int64_t>(),
            sag_e_c.data_ptr<int64_t>(),
            ev2res_c.data_ptr<int64_t>(),
            rv_c.data_ptr<bool>(),
            R_full, R_use, T, crf_half, inv_dt, has_valid,
            dist_out.data_ptr<float>(),
            coll_u8.data_ptr<uint8_t>(),
            ttc_out.data_ptr<float>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return std::make_tuple(dist_out, coll_u8.to(torch::kBool), ttc_out);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> wosac_map_batch_cuda(
    torch::Tensor sim_x,
    torch::Tensor sim_y,
    torch::Tensor sim_heading,
    torch::Tensor ref_x,
    torch::Tensor ref_y,
    torch::Tensor ref_heading,
    torch::Tensor ref_valid,
    torch::Tensor length,
    torch::Tensor width,
    torch::Tensor eval_indices,
    torch::Tensor eval_scen_ids,
    torch::Tensor scen_seg_starts,
    torch::Tensor scen_seg_ends,
    torch::Tensor scen_chk_starts,
    torch::Tensor scen_chk_ends,
    torch::Tensor st_x,
    torch::Tensor st_y,
    torch::Tensor ste_x,
    torch::Tensor ste_y,
    torch::Tensor invd,
    torch::Tensor pidx,
    torch::Tensor nidx,
    torch::Tensor flags,
    torch::Tensor chk_aabb,
    int64_t R_sim_use,
    double offroad_threshold
) {
    TORCH_CHECK(sim_x.is_cuda() && ref_x.is_cuda(), "wosac_map_batch_cuda requires CUDA tensors");
    c10::cuda::CUDAGuard device_guard(sim_x.device());

    auto sx_c = sim_x.to(torch::kFloat32).contiguous();
    auto sy_c = sim_y.to(torch::kFloat32).contiguous();
    auto sh_c = sim_heading.to(torch::kFloat32).contiguous();
    auto rx_c = ref_x.to(torch::kFloat32).contiguous();
    auto ry_c = ref_y.to(torch::kFloat32).contiguous();
    auto rh_c = ref_heading.to(torch::kFloat32).contiguous();
    auto rv_c = ref_valid.to(torch::kBool).contiguous();
    auto len_c = length.to(torch::kFloat32).contiguous();
    auto wid_c = width.to(torch::kFloat32).contiguous();
    auto ev_idx_c = eval_indices.to(torch::kInt64).contiguous();
    auto ev_scen_c = eval_scen_ids.to(torch::kInt32).contiguous();
    auto ss_s_c = scen_seg_starts.to(torch::kInt32).contiguous();
    auto ss_e_c = scen_seg_ends.to(torch::kInt32).contiguous();
    auto sc_s_c = scen_chk_starts.to(torch::kInt32).contiguous();
    auto sc_e_c = scen_chk_ends.to(torch::kInt32).contiguous();
    auto stx_c = st_x.to(torch::kFloat32).contiguous();
    auto sty_c = st_y.to(torch::kFloat32).contiguous();
    auto stex_c = ste_x.to(torch::kFloat32).contiguous();
    auto stey_c = ste_y.to(torch::kFloat32).contiguous();
    auto invd_c = invd.to(torch::kFloat32).contiguous();
    auto pidx_c = pidx.to(torch::kInt32).contiguous();
    auto nidx_c = nidx.to(torch::kInt32).contiguous();
    auto fl_c = flags.to(torch::kUInt8).contiguous();
    auto aabb_c = chk_aabb.to(torch::kFloat32).contiguous();

    const int64_t R_sim_full = sx_c.size(1);
    const int64_t T = sx_c.size(2);
    const int64_t E = ev_idx_c.size(0);

    auto fopts = sx_c.options().dtype(torch::kFloat32);
    auto u8opts = sx_c.options().dtype(torch::kUInt8);
    auto sim_dist = torch::empty({E, R_sim_use, T}, fopts);
    auto sim_off = torch::zeros({E, R_sim_use}, u8opts);
    auto ref_dist = torch::empty({E, 1, T}, fopts);
    auto ref_off = torch::zeros({E, 1}, u8opts);

    if (E == 0 || T == 0) {
        return std::make_tuple(sim_dist, sim_off.to(torch::kBool), ref_dist, ref_off.to(torch::kBool));
    }

    const int t_chunks = static_cast<int>((T + 31) / 32);
    const int64_t total_wps = E * (R_sim_use + 1) * t_chunks;
    constexpr int WARPS = 4;
    dim3 block(32, WARPS);
    dim3 grid(static_cast<unsigned int>((total_wps + WARPS - 1) / WARPS));
    auto stream = at::cuda::getCurrentCUDAStream();

    wosac_map_warp_kernel<<<grid, block, 0, stream>>>(
        sx_c.data_ptr<float>(), sy_c.data_ptr<float>(), sh_c.data_ptr<float>(),
        rx_c.data_ptr<float>(), ry_c.data_ptr<float>(), rh_c.data_ptr<float>(),
        rv_c.data_ptr<bool>(), len_c.data_ptr<float>(), wid_c.data_ptr<float>(),
        ev_idx_c.data_ptr<int64_t>(), ev_scen_c.data_ptr<int32_t>(),
        ss_s_c.data_ptr<int32_t>(), ss_e_c.data_ptr<int32_t>(),
        sc_s_c.data_ptr<int32_t>(), sc_e_c.data_ptr<int32_t>(),
        stx_c.data_ptr<float>(), sty_c.data_ptr<float>(),
        stex_c.data_ptr<float>(), stey_c.data_ptr<float>(),
        invd_c.data_ptr<float>(), pidx_c.data_ptr<int32_t>(),
        nidx_c.data_ptr<int32_t>(), fl_c.data_ptr<uint8_t>(),
        reinterpret_cast<const float4*>(aabb_c.data_ptr<float>()),
        E, R_sim_full, R_sim_use, T, t_chunks, static_cast<float>(offroad_threshold),
        sim_dist.data_ptr<float>(), sim_off.data_ptr<uint8_t>(),
        ref_dist.data_ptr<float>(), ref_off.data_ptr<uint8_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return std::make_tuple(sim_dist, sim_off.to(torch::kBool), ref_dist, ref_off.to(torch::kBool));
}

// ============================================================================
// 3. Full-GPU WOSAC Kinematics + Displacement + Histogram LL + Bernoulli Reduce
// Eliminates ~40 MB D2H transfers and all CPU kinematics / histogram passes,
// returning ONE compact (15, E) float64 summary (~150 KB D2H) with exact
// IEEE-754 float64 parity matching wosac_*_mt_cpu!
// ============================================================================

__device__ __forceinline__ double bbx_wrap_angle_py_dev(double angle) {
    if (!isfinite(angle)) return CUDART_NAN;
    constexpr double kPi = 3.141592653589793238462643383279502884;
    constexpr double kTwoPi = 2.0 * kPi;
    double r = fmod(angle + kPi, kTwoPi);
    if (r < 0.0) {
        r += kTwoPi;
        if (r == kTwoPi) r = 0.0;
    }
    return r - kPi;
}

__global__ void wosac_kinematics_valid_cuda_kernel(
    const float* __restrict__ sim_x,     // (N, R_full, T)
    const float* __restrict__ sim_y,
    const float* __restrict__ sim_h,
    const float* __restrict__ ref_x,     // (N, 1, T)
    const float* __restrict__ ref_y,
    const float* __restrict__ ref_h,
    const bool* __restrict__ ref_v,      // (N, 1, T)
    const int64_t* __restrict__ ev_idx,  // (E,)
    const bool* __restrict__ ev_is_veh,  // nullable (E,)
    int64_t E,
    int64_t R_full,
    int64_t R_use,
    int64_t T,
    double dt,
    double* __restrict__ sim_ls,         // (E, R_use, T)
    double* __restrict__ sim_la,
    double* __restrict__ sim_as,
    double* __restrict__ sim_aa,
    double* __restrict__ sim_dhs,        // (E, R_use, T) scratch
    double* __restrict__ ref_ls,         // (E, 1, T)
    double* __restrict__ ref_la,
    double* __restrict__ ref_as,
    double* __restrict__ ref_aa,
    double* __restrict__ ref_dhs,        // (E, 1, T) scratch
    bool* __restrict__ out_ref_v,        // (E, T)
    bool* __restrict__ out_spd_v,        // (E, T)
    bool* __restrict__ out_acc_v,        // (E, T)
    bool* __restrict__ out_ttc_v         // (E, T)
) {
    const int64_t e = static_cast<int64_t>(blockIdx.x);
    const int64_t r = static_cast<int64_t>(blockIdx.y);  // 0..R_use-1 = sim, R_use = ref
    if (e >= E) return;

    const int64_t orig_n = ev_idx[e];
    const bool is_ref = (r == R_use);
    const float* xp = is_ref ? (ref_x + orig_n * T) : (sim_x + (orig_n * R_full + r) * T);
    const float* yp = is_ref ? (ref_y + orig_n * T) : (sim_y + (orig_n * R_full + r) * T);
    const float* hp = is_ref ? (ref_h + orig_n * T) : (sim_h + (orig_n * R_full + r) * T);

    double* lsr = is_ref ? (ref_ls + e * T) : (sim_ls + (e * R_use + r) * T);
    double* lar = is_ref ? (ref_la + e * T) : (sim_la + (e * R_use + r) * T);
    double* asr = is_ref ? (ref_as + e * T) : (sim_as + (e * R_use + r) * T);
    double* aar = is_ref ? (ref_aa + e * T) : (sim_aa + (e * R_use + r) * T);
    double* dhs = is_ref ? (ref_dhs + e * T) : (sim_dhs + (e * R_use + r) * T);

    const double qnan = CUDART_NAN;
    const double dt2 = __dmul_rn(dt, dt);
    const int tid = static_cast<int>(threadIdx.x);

    // Pass 1: linear speed, angular speed, dh_step, and validity masks
    for (int64_t t = tid; t < T; t += blockDim.x) {
        if (T <= 2 || t == 0 || t == T - 1) {
            lsr[t] = qnan;
            asr[t] = qnan;
            dhs[t] = qnan;
        } else {
            const float dxt = __fdiv_rn(__fsub_rn(xp[t + 1], xp[t - 1]), 2.0f);
            const float dyt = __fdiv_rn(__fsub_rn(yp[t + 1], yp[t - 1]), 2.0f);
            const double dx = static_cast<double>(dxt);
            const double dy = static_cast<double>(dyt);
            lsr[t] = __ddiv_rn(sqrt(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy))), dt);

            const float dht = __fdiv_rn(__fsub_rn(hp[t + 1], hp[t - 1]), 2.0f);
            const double dh_step = __ddiv_rn(bbx_wrap_angle_py_dev(__dmul_rn(static_cast<double>(dht), 2.0)), 2.0);
            dhs[t] = dh_step;
            asr[t] = __ddiv_rn(dh_step, dt);
        }

        if (is_ref) {
            const bool* rv = ref_v + orig_n * T;
            const bool v_cur = rv[t];
            out_ref_v[e * T + t] = v_cur;
            const bool is_veh = (ev_is_veh != nullptr) ? ev_is_veh[e] : true;
            out_ttc_v[e * T + t] = v_cur && is_veh;
            const bool sv = (t >= 1 && t < T - 1) && rv[t - 1] && rv[t + 1];
            out_spd_v[e * T + t] = sv;
            const bool av = (t >= 2 && t < T - 2) && rv[t - 2] && rv[t] && rv[t + 2];
            out_acc_v[e * T + t] = av;
        }
    }
    __syncthreads();

    // Pass 2: linear accel & angular accel (no aliasing, safe for any T!)
    for (int64_t t = tid; t < T; t += blockDim.x) {
        if (T > 4 && t >= 2 && t < T - 2) {
            lar[t] = __ddiv_rn(__ddiv_rn(__dsub_rn(lsr[t + 1], lsr[t - 1]), 2.0), dt);
            const double d2h_cd = __ddiv_rn(__dsub_rn(dhs[t + 1], dhs[t - 1]), 2.0);
            const double d2h_step = __ddiv_rn(bbx_wrap_angle_py_dev(__dmul_rn(d2h_cd, 2.0)), 2.0);
            aar[t] = __ddiv_rn(d2h_step, dt2);
        } else {
            lar[t] = qnan;
            aar[t] = qnan;
        }
    }
}

// 1 block per eval agent e (blockDim.x = 128): computes exact ADE & minADE
__global__ void wosac_disp_error_cuda_kernel(
    const float* __restrict__ sim_x,     // (N, R_full, T)
    const float* __restrict__ sim_y,
    const float* __restrict__ ref_x,     // (N, 1, T)
    const float* __restrict__ ref_y,
    const bool* __restrict__ ref_v,      // (N, 1, T)
    const int64_t* __restrict__ ev_idx,  // (E,)
    int64_t E,
    int64_t R_full,
    int64_t R_use,
    int64_t T,
    double* __restrict__ out_ade,        // (E,)
    double* __restrict__ out_min_ade     // (E,)
) {
    const int64_t e = static_cast<int64_t>(blockIdx.x);
    if (e >= E) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t orig_n = ev_idx[e];
    const float* rx = ref_x + orig_n * T;
    const float* ry = ref_y + orig_n * T;
    const bool* rv = ref_v + orig_n * T;

    __shared__ double s_buf[128];

    // Count valid timesteps
    int64_t vcnt = 0;
    for (int64_t t = tid; t < T; t += blockDim.x) {
        vcnt += rv[t] ? 1 : 0;
    }
    s_buf[tid] = static_cast<double>(vcnt);
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const double denom = (s_buf[0] > 1.0) ? s_buf[0] : 1.0;

    double sum_ade = 0.0;
    double best_ade = CUDART_INF;
    bool any_nan = false;

    for (int64_t r = 0; r < R_use; ++r) {
        const float* sx = sim_x + (orig_n * R_full + r) * T;
        const float* sy = sim_y + (orig_n * R_full + r) * T;
        double local_sum = 0.0;
        for (int64_t t = tid; t < T; t += blockDim.x) {
            if (rv[t]) {
                const double ddx = static_cast<double>(__fsub_rn(sx[t], rx[t]));
                const double ddy = static_cast<double>(__fsub_rn(sy[t], ry[t]));
                const float h = __double2float_rn(sqrt(__dadd_rn(__dmul_rn(ddx, ddx), __dmul_rn(ddy, ddy))));
                local_sum += static_cast<double>(h);
            }
        }
        s_buf[tid] = local_sum;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) s_buf[tid] += s_buf[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            const double a = s_buf[0] / denom;
            sum_ade += a;
            if (isnan(a)) {
                any_nan = true;
            } else if (!any_nan && a < best_ade) {
                best_ade = a;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ade[e] = sum_ade / static_cast<double>(R_use);
        out_min_ade[e] = any_nan ? CUDART_NAN : best_ade;
    }
}

// Device bin finder matching wosac_histogram_ll_timeseries_mt_impl exact IEEE-754 edge conventions
__device__ __forceinline__ int wosac_find_bin_dev(
    double v, double min_val, double max_val, double inv_step,
    const double* __restrict__ edges, int last_bin, bool valid_range
) {
    if (!valid_range) return last_bin;
    const double vc = (v < min_val) ? min_val : ((v > max_val) ? max_val : v);
    int b = static_cast<int>((vc - min_val) * inv_step);
    if (b < 0) b = 0;
    else if (b > last_bin) b = last_bin;
    while (b < last_bin && vc >= edges[b + 1]) ++b;
    while (b > 0 && vc < edges[b]) --b;
    return b;
}

// Fused histogram log-likelihood + validity-masked temporal mean on GPU (1 block per eval agent)
template <typename TVal>
__global__ void wosac_hist_ll_reduce_indep_kernel(
    const TVal* __restrict__ log_p,     // (E, 1, T)
    const TVal* __restrict__ sim_p,     // (E, R_stored, T)
    const bool* __restrict__ valid_p,   // (E, T)
    double* __restrict__ out_ll,        // (E,)
    int64_t E,
    int64_t R_stored,
    int64_t R_effective,
    int64_t T,
    double min_val,
    double max_val,
    int num_bins,
    double additive_smoothing
) {
    extern __shared__ unsigned char smem_raw[];
    double* s_edges = reinterpret_cast<double*>(smem_raw);                    // num_bins + 1
    double* s_logp = s_edges + (num_bins + 1);                                // num_bins
    int* s_counts = reinterpret_cast<int*>(s_logp + num_bins);                // num_bins
    int* s_valid_cnt = s_counts + num_bins;                                   // 1

    const int64_t a = static_cast<int64_t>(blockIdx.x);
    if (a >= E) return;

    const int tid = static_cast<int>(threadIdx.x);
    const bool valid_range = (num_bins > 1 && max_val > min_val);
    const double step = valid_range ? ((max_val - min_val) / static_cast<double>(num_bins)) : 0.0;
    const double inv_step = (valid_range && step > 0.0) ? (1.0 / step) : 0.0;
    const int last_bin = num_bins - 1;

    for (int b = tid; b <= num_bins; b += blockDim.x) {
        if (b == 0) s_edges[0] = min_val;
        else if (b == num_bins) s_edges[num_bins] = max_val;
        else s_edges[b] = static_cast<double>(b) * step + min_val;
    }
    for (int b = tid; b < num_bins; b += blockDim.x) {
        s_counts[b] = 0;
    }
    if (tid == 0) *s_valid_cnt = 0;
    __syncthreads();

    const int64_t RT = R_stored * T;
    const TVal* sp = sim_p + a * RT;
    int local_valid = 0;
    for (int64_t idx = tid; idx < RT; idx += blockDim.x) {
        const double sv = static_cast<double>(sp[idx]);
        if (isnan(sv)) continue;
        const int b = wosac_find_bin_dev(sv, min_val, max_val, inv_step, s_edges, last_bin, valid_range);
        atomicAdd(&s_counts[b], 1);
        ++local_valid;
    }
    if (local_valid > 0) atomicAdd(s_valid_cnt, local_valid);
    __syncthreads();

    const int64_t mult = (R_stored == 1 && R_effective > 1) ? R_effective : 1;
    const double smooth_total = static_cast<double>(num_bins) * additive_smoothing;
    const double denom = static_cast<double>(static_cast<int64_t>(*s_valid_cnt) * mult) + smooth_total;
    for (int b = tid; b < num_bins; b += blockDim.x) {
        s_logp[b] = log((static_cast<double>(static_cast<int64_t>(s_counts[b]) * mult) + additive_smoothing) / denom);
    }
    __syncthreads();

    // Thread 0 computes exact validity-masked temporal mean over t = 0..T-1
    if (tid == 0) {
        const TVal* lp = log_p + a * T;
        const bool* vp = valid_p + a * T;
        double sum = 0.0;
        int64_t vsum = 0;
        for (int64_t t = 0; t < T; ++t) {
            if (!vp[t]) continue;
            const double lv = static_cast<double>(lp[t]);
            const int lb = isnan(lv) ? last_bin : wosac_find_bin_dev(lv, min_val, max_val, inv_step, s_edges, last_bin, valid_range);
            sum += s_logp[lb];
            ++vsum;
        }
        out_ll[a] = (vsum == 0) ? CUDART_NAN : (sum / static_cast<double>(vsum));
    }
}

template <typename TVal>
__global__ void wosac_hist_ll_reduce_perstep_kernel(
    const TVal* __restrict__ log_p,     // (E, 1, T)
    const TVal* __restrict__ sim_p,     // (E, R_stored, T)
    const bool* __restrict__ valid_p,   // (E, T)
    double* __restrict__ out_ll,        // (E,)
    int64_t E,
    int64_t R_stored,
    int64_t R_effective,
    int64_t T,
    double min_val,
    double max_val,
    int num_bins,
    double additive_smoothing
) {
    extern __shared__ unsigned char smem_raw[];
    double* s_edges = reinterpret_cast<double*>(smem_raw);  // num_bins + 1
    double* s_sum = s_edges + (num_bins + 1);               // blockDim.x (128)
    int* s_vcnt = reinterpret_cast<int*>(s_sum + 128);      // 128

    const int64_t a = static_cast<int64_t>(blockIdx.x);
    if (a >= E) return;

    const int tid = static_cast<int>(threadIdx.x);
    const bool valid_range = (num_bins > 1 && max_val > min_val);
    const double step = valid_range ? ((max_val - min_val) / static_cast<double>(num_bins)) : 0.0;
    const double inv_step = (valid_range && step > 0.0) ? (1.0 / step) : 0.0;
    const int last_bin = num_bins - 1;
    const double smooth_total = static_cast<double>(num_bins) * additive_smoothing;
    const bool broadcast_det = (R_stored == 1 && R_effective > 1);

    for (int b = tid; b <= num_bins; b += blockDim.x) {
        if (b == 0) s_edges[0] = min_val;
        else if (b == num_bins) s_edges[num_bins] = max_val;
        else s_edges[b] = static_cast<double>(b) * step + min_val;
    }
    __syncthreads();

    const TVal* sp = sim_p + a * R_stored * T;
    const TVal* lp = log_p + a * T;
    const bool* vp = valid_p + a * T;

    double local_sum = 0.0;
    int local_vcnt = 0;

    if (broadcast_det) {
        const double denom_valid = static_cast<double>(R_effective) + smooth_total;
        const double log_p_match = log((static_cast<double>(R_effective) + additive_smoothing) / denom_valid);
        const double log_p_miss = log(additive_smoothing / denom_valid);
        const double log_p_nan = log(1.0 / static_cast<double>(num_bins));
        for (int64_t t = tid; t < T; t += blockDim.x) {
            if (!vp[t]) continue;
            const double sv = static_cast<double>(sp[t]);
            double ll_t;
            if (isnan(sv)) {
                ll_t = log_p_nan;
            } else {
                const double lv = static_cast<double>(lp[t]);
                const int lb = isnan(lv) ? last_bin : wosac_find_bin_dev(lv, min_val, max_val, inv_step, s_edges, last_bin, valid_range);
                const int sb = wosac_find_bin_dev(sv, min_val, max_val, inv_step, s_edges, last_bin, valid_range);
                ll_t = (lb == sb) ? log_p_match : log_p_miss;
            }
            local_sum += ll_t;
            ++local_vcnt;
        }
    } else {
        for (int64_t t = tid; t < T; t += blockDim.x) {
            if (!vp[t]) continue;
            const double lv = static_cast<double>(lp[t]);
            const int lb = isnan(lv) ? last_bin : wosac_find_bin_dev(lv, min_val, max_val, inv_step, s_edges, last_bin, valid_range);
            int64_t match_cnt = 0;
            int64_t valid_cnt = 0;
            if (!valid_range) {
                for (int64_t r = 0; r < R_stored; ++r) {
                    const double sv = static_cast<double>(sp[r * T + t]);
                    if (!isnan(sv)) { ++valid_cnt; ++match_cnt; }
                }
            } else if (lb == 0) {
                const double hi = s_edges[1];
                for (int64_t r = 0; r < R_stored; ++r) {
                    const double sv = static_cast<double>(sp[r * T + t]);
                    if (isnan(sv)) continue;
                    ++valid_cnt;
                    if (sv < hi) ++match_cnt;
                }
            } else if (lb == last_bin) {
                const double lo = s_edges[last_bin];
                for (int64_t r = 0; r < R_stored; ++r) {
                    const double sv = static_cast<double>(sp[r * T + t]);
                    if (isnan(sv)) continue;
                    ++valid_cnt;
                    if (sv >= lo) ++match_cnt;
                }
            } else {
                const double lo = s_edges[lb];
                const double hi = s_edges[lb + 1];
                for (int64_t r = 0; r < R_stored; ++r) {
                    const double sv = static_cast<double>(sp[r * T + t]);
                    if (isnan(sv)) continue;
                    ++valid_cnt;
                    if (sv >= lo && sv < hi) ++match_cnt;
                }
            }
            const double denom = static_cast<double>(valid_cnt) + smooth_total;
            local_sum += log((static_cast<double>(match_cnt) + additive_smoothing) / denom);
            ++local_vcnt;
        }
    }

    s_sum[tid] = local_sum;
    s_vcnt[tid] = local_vcnt;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_vcnt[tid] += s_vcnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_ll[a] = (s_vcnt[0] == 0) ? CUDART_NAN : (s_sum[0] / static_cast<double>(s_vcnt[0]));
    }
}

__global__ void wosac_bernoulli_reduce_kernel(
    const bool* __restrict__ sim_coll,  // (E, R_use)
    const bool* __restrict__ ref_coll,  // (E, 1)
    const bool* __restrict__ sim_off,   // (E, R_use)
    const bool* __restrict__ ref_off,   // (E, 1)
    double* __restrict__ out_mat,       // (15, E) — writes rows 9..14
    int64_t E,
    int64_t R_use,
    int64_t R_effective
) {
    const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E) return;

    constexpr double kSmooth = 0.001;
    const int64_t mult = (R_use == 1 && R_effective > 1) ? R_effective : 1;
    const double denom = static_cast<double>(R_effective) + 2.0 * kSmooth;

    int64_t c1 = 0, o1 = 0;
    for (int64_t r = 0; r < R_use; ++r) {
        c1 += sim_coll[e * R_use + r] ? 1 : 0;
        o1 += sim_off[e * R_use + r] ? 1 : 0;
    }
    const int64_t c1_eff = c1 * mult;
    const int64_t o1_eff = o1 * mult;
    const bool rc = ref_coll[e];
    const bool ro = ref_off[e];

    out_mat[9 * E + e] = static_cast<double>(c1) / static_cast<double>(R_use);
    out_mat[10 * E + e] = rc ? 1.0 : 0.0;
    out_mat[11 * E + e] = log((static_cast<double>(rc ? c1_eff : (R_effective - c1_eff)) + kSmooth) / denom);

    out_mat[12 * E + e] = static_cast<double>(o1) / static_cast<double>(R_use);
    out_mat[13 * E + e] = ro ? 1.0 : 0.0;
    out_mat[14 * E + e] = log((static_cast<double>(ro ? o1_eff : (R_effective - o1_eff)) + kSmooth) / denom);
}

template <typename TVal>
static void launch_wosac_hist_reduce(
    const TVal* log_p,
    const TVal* sim_p,
    const bool* valid_p,
    double* out_ll,
    int64_t E,
    int64_t R_use,
    int64_t R_effective,
    int64_t T,
    double min_val,
    double max_val,
    int64_t num_bins,
    double smooth,
    bool indep,
    cudaStream_t stream
) {
    TORCH_CHECK(num_bins >= 1 && num_bins <= 2048, "wosac_hist_ll_reduce supports 1 <= num_bins <= 2048");
    const int nb = static_cast<int>(num_bins);
    if (indep) {
        const size_t smem = static_cast<size_t>(2 * nb + 1) * sizeof(double) + static_cast<size_t>(nb + 1) * sizeof(int);
        wosac_hist_ll_reduce_indep_kernel<TVal><<<static_cast<unsigned int>(E), 128, smem, stream>>>(
            log_p, sim_p, valid_p, out_ll, E, R_use, R_effective, T, min_val, max_val, nb, smooth
        );
    } else {
        const size_t smem = static_cast<size_t>(nb + 1 + 128) * sizeof(double) + 128 * sizeof(int);
        wosac_hist_ll_reduce_perstep_kernel<TVal><<<static_cast<unsigned int>(E), 128, smem, stream>>>(
            log_p, sim_p, valid_p, out_ll, E, R_use, R_effective, T, min_val, max_val, nb, smooth
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor wosac_kin_disp_hist_reduce_cuda(
    torch::Tensor sim_x,
    torch::Tensor sim_y,
    torch::Tensor sim_heading,
    torch::Tensor ref_x,
    torch::Tensor ref_y,
    torch::Tensor ref_heading,
    torch::Tensor ref_valid,
    torch::Tensor eval_indices,
    torch::Tensor eval_is_vehicle,
    torch::Tensor sim_sd,
    torch::Tensor ref_sd,
    torch::Tensor sim_ttc,
    torch::Tensor ref_ttc,
    torch::Tensor sim_re,
    torch::Tensor ref_re,
    torch::Tensor sim_coll,
    torch::Tensor ref_coll,
    torch::Tensor sim_off,
    torch::Tensor ref_off,
    int64_t R_use,
    int64_t R_effective,
    double seconds_per_step,
    std::vector<double> hist_min,
    std::vector<double> hist_max,
    std::vector<int64_t> hist_bins,
    std::vector<double> hist_smooth,
    std::vector<int64_t> hist_indep
) {
    TORCH_CHECK(sim_x.is_cuda() && ref_x.is_cuda(), "wosac_kin_disp_hist_reduce_cuda requires CUDA tensors");
    TORCH_CHECK(hist_min.size() == 7 && hist_max.size() == 7 && hist_bins.size() == 7 &&
                hist_smooth.size() == 7 && hist_indep.size() == 7,
                "Expected 7 histogram metric configs");
    c10::cuda::CUDAGuard device_guard(sim_x.device());

    auto sx_c = sim_x.to(torch::kFloat32).contiguous();
    auto sy_c = sim_y.to(torch::kFloat32).contiguous();
    auto sh_c = sim_heading.to(torch::kFloat32).contiguous();
    auto rx_c = ref_x.to(torch::kFloat32).contiguous();
    auto ry_c = ref_y.to(torch::kFloat32).contiguous();
    auto rh_c = ref_heading.to(torch::kFloat32).contiguous();
    auto rv_c = ref_valid.to(torch::kBool).contiguous();
    auto ev_c = eval_indices.to(torch::kInt64).contiguous();
    const bool has_veh = (eval_is_vehicle.numel() > 0);
    auto veh_c = has_veh ? eval_is_vehicle.to(torch::kBool).contiguous() : eval_is_vehicle;

    auto ssd_c = sim_sd.to(torch::kFloat32).contiguous();
    auto rsd_c = ref_sd.to(torch::kFloat32).contiguous();
    auto sttc_c = sim_ttc.to(torch::kFloat32).contiguous();
    auto rttc_c = ref_ttc.to(torch::kFloat32).contiguous();
    auto sre_c = sim_re.to(torch::kFloat32).contiguous();
    auto rre_c = ref_re.to(torch::kFloat32).contiguous();
    auto sc_c = sim_coll.to(torch::kBool).contiguous();
    auto rc_c = ref_coll.to(torch::kBool).contiguous();
    auto so_c = sim_off.to(torch::kBool).contiguous();
    auto ro_c = ref_off.to(torch::kBool).contiguous();

    const int64_t R_full = sx_c.size(1);
    const int64_t T = sx_c.size(2);
    const int64_t E = ev_c.size(0);

    auto f64opts = sx_c.options().dtype(torch::kFloat64);
    auto bopts = sx_c.options().dtype(torch::kBool);
    auto out_mat = torch::empty({15, E}, f64opts);
    if (E == 0 || T == 0) return out_mat;

    auto sim_ls = torch::empty({E, R_use, T}, f64opts);
    auto sim_la = torch::empty({E, R_use, T}, f64opts);
    auto sim_as = torch::empty({E, R_use, T}, f64opts);
    auto sim_aa = torch::empty({E, R_use, T}, f64opts);
    auto sim_dhs = torch::empty({E, R_use, T}, f64opts);
    auto ref_ls = torch::empty({E, 1, T}, f64opts);
    auto ref_la = torch::empty({E, 1, T}, f64opts);
    auto ref_as = torch::empty({E, 1, T}, f64opts);
    auto ref_aa = torch::empty({E, 1, T}, f64opts);
    auto ref_dhs = torch::empty({E, 1, T}, f64opts);
    auto ev_ref_v = torch::empty({E, T}, bopts);
    auto ev_spd_v = torch::empty({E, T}, bopts);
    auto ev_acc_v = torch::empty({E, T}, bopts);
    auto ev_ttc_v = torch::empty({E, T}, bopts);

    auto stream = at::cuda::getCurrentCUDAStream();
    double* out_p = out_mat.data_ptr<double>();

    // 1. Kinematics + validity masks
    {
        dim3 grid(static_cast<unsigned int>(E), static_cast<unsigned int>(R_use + 1));
        wosac_kinematics_valid_cuda_kernel<<<grid, 128, 0, stream>>>(
            sx_c.data_ptr<float>(), sy_c.data_ptr<float>(), sh_c.data_ptr<float>(),
            rx_c.data_ptr<float>(), ry_c.data_ptr<float>(), rh_c.data_ptr<float>(),
            rv_c.data_ptr<bool>(), ev_c.data_ptr<int64_t>(),
            has_veh ? veh_c.data_ptr<bool>() : nullptr,
            E, R_full, R_use, T, seconds_per_step,
            sim_ls.data_ptr<double>(), sim_la.data_ptr<double>(),
            sim_as.data_ptr<double>(), sim_aa.data_ptr<double>(), sim_dhs.data_ptr<double>(),
            ref_ls.data_ptr<double>(), ref_la.data_ptr<double>(),
            ref_as.data_ptr<double>(), ref_aa.data_ptr<double>(), ref_dhs.data_ptr<double>(),
            ev_ref_v.data_ptr<bool>(), ev_spd_v.data_ptr<bool>(),
            ev_acc_v.data_ptr<bool>(), ev_ttc_v.data_ptr<bool>()
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 2. ADE & minADE -> rows 0, 1
    wosac_disp_error_cuda_kernel<<<static_cast<unsigned int>(E), 128, 0, stream>>>(
        sx_c.data_ptr<float>(), sy_c.data_ptr<float>(),
        rx_c.data_ptr<float>(), ry_c.data_ptr<float>(),
        rv_c.data_ptr<bool>(), ev_c.data_ptr<int64_t>(),
        E, R_full, R_use, T, out_p + 0 * E, out_p + 1 * E
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 3. All 7 histogram log-likelihoods + masked temporal means -> rows 2..8
    launch_wosac_hist_reduce<double>(
        ref_ls.data_ptr<double>(), sim_ls.data_ptr<double>(), ev_spd_v.data_ptr<bool>(),
        out_p + 2 * E, E, R_use, R_effective, T, hist_min[0], hist_max[0], hist_bins[0], hist_smooth[0], hist_indep[0] != 0, stream);
    launch_wosac_hist_reduce<double>(
        ref_la.data_ptr<double>(), sim_la.data_ptr<double>(), ev_acc_v.data_ptr<bool>(),
        out_p + 3 * E, E, R_use, R_effective, T, hist_min[1], hist_max[1], hist_bins[1], hist_smooth[1], hist_indep[1] != 0, stream);
    launch_wosac_hist_reduce<double>(
        ref_as.data_ptr<double>(), sim_as.data_ptr<double>(), ev_spd_v.data_ptr<bool>(),
        out_p + 4 * E, E, R_use, R_effective, T, hist_min[2], hist_max[2], hist_bins[2], hist_smooth[2], hist_indep[2] != 0, stream);
    launch_wosac_hist_reduce<double>(
        ref_aa.data_ptr<double>(), sim_aa.data_ptr<double>(), ev_acc_v.data_ptr<bool>(),
        out_p + 5 * E, E, R_use, R_effective, T, hist_min[3], hist_max[3], hist_bins[3], hist_smooth[3], hist_indep[3] != 0, stream);
    launch_wosac_hist_reduce<float>(
        rsd_c.data_ptr<float>(), ssd_c.data_ptr<float>(), ev_ref_v.data_ptr<bool>(),
        out_p + 6 * E, E, R_use, R_effective, T, hist_min[4], hist_max[4], hist_bins[4], hist_smooth[4], hist_indep[4] != 0, stream);
    launch_wosac_hist_reduce<float>(
        rttc_c.data_ptr<float>(), sttc_c.data_ptr<float>(), ev_ttc_v.data_ptr<bool>(),
        out_p + 7 * E, E, R_use, R_effective, T, hist_min[5], hist_max[5], hist_bins[5], hist_smooth[5], hist_indep[5] != 0, stream);
    launch_wosac_hist_reduce<float>(
        rre_c.data_ptr<float>(), sre_c.data_ptr<float>(), ev_ref_v.data_ptr<bool>(),
        out_p + 8 * E, E, R_use, R_effective, T, hist_min[6], hist_max[6], hist_bins[6], hist_smooth[6], hist_indep[6] != 0, stream);

    // 4. Scenario-level collision & offroad Bernoulli -> rows 9..14
    {
        const int blocks = static_cast<int>((E + 255) / 256);
        wosac_bernoulli_reduce_kernel<<<blocks, 256, 0, stream>>>(
            sc_c.data_ptr<bool>(), rc_c.data_ptr<bool>(),
            so_c.data_ptr<bool>(), ro_c.data_ptr<bool>(),
            out_p, E, R_use, R_effective
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return out_mat;
}

TORCH_LIBRARY_IMPL(pufferlib, CUDA, m) {
    m.impl("wosac_interaction_batch_cuda", &wosac_interaction_batch_cuda);
    m.impl("wosac_map_batch_cuda", &wosac_map_batch_cuda);
    m.impl("wosac_kin_disp_hist_reduce_cuda", &wosac_kin_disp_hist_reduce_cuda);
}

}  // namespace pufferlib
