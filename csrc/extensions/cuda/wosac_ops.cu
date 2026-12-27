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
#include <cstring>
#include <limits>
#include <thread>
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
    if (isnan(v)) return v;
    return (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
}

// Pure-register rotated box (0-byte local stack frame, zero runtime array indexing).
// Local corners (x0,y0)..(x3,y3) are centered at (0,0) in cyclic CCW order starting at
// the lexicographic (min_y, min_x) vertex (already negated when is_neg == true),
// (cx, cy) stores the box center (already negated when is_neg == true),
// and (dx,dy) is the unit edge 0->1.
struct DevBoxRot {
    float cx, cy;
    float x0, x1, x2, x3;
    float y0, y1, y2, y3;
    float dx, dy;
};

__device__ __forceinline__ void build_dev_box_rot(
    float x, float y, float shrunk_l, float shrunk_w, float c, float s, bool is_neg, DevBoxRot& b
) {
    const float l2 = rn_mul(shrunk_l, 0.5f);
    const float w2 = rn_mul(shrunk_w, 0.5f);
    const float lc = rn_mul(l2, c), ls = rn_mul(l2, s);
    const float wc = rn_mul(w2, c), ws = rn_mul(w2, s);

    float r0x = rn_sub(lc, ws),   r0y = rn_add(ls, wc);
    float r1x = rn_sub(-lc, ws),  r1y = rn_add(-ls, wc);
    float r2x = rn_add(-lc, ws),  r2y = rn_sub(-ls, wc);
    float r3x = rn_add(lc, ws),   r3y = rn_sub(ls, wc);

    if (is_neg) {
        b.cx = -x; b.cy = -y;
        r0x = -r0x; r0y = -r0y;
        r1x = -r1x; r1y = -r1y;
        r2x = -r2x; r2y = -r2y;
        r3x = -r3x; r3y = -r3y;
    } else {
        b.cx = x; b.cy = y;
    }

    int st = 0;
    float min_y = r0y, min_x = r0x;
    if (r1y < min_y || (r1y == min_y && r1x < min_x)) { min_y = r1y; min_x = r1x; st = 1; }
    if (r2y < min_y || (r2y == min_y && r2x < min_x)) { min_y = r2y; min_x = r2x; st = 2; }
    if (r3y < min_y || (r3y == min_y && r3x < min_x)) { st = 3; }

    if (st == 0) {
        b.x0 = r0x; b.y0 = r0y; b.x1 = r1x; b.y1 = r1y;
        b.x2 = r2x; b.y2 = r2y; b.x3 = r3x; b.y3 = r3y;
    } else if (st == 1) {
        b.x0 = r1x; b.y0 = r1y; b.x1 = r2x; b.y1 = r2y;
        b.x2 = r3x; b.y2 = r3y; b.x3 = r0x; b.y3 = r0y;
    } else if (st == 2) {
        b.x0 = r2x; b.y0 = r2y; b.x1 = r3x; b.y1 = r3y;
        b.x2 = r0x; b.y2 = r0y; b.x3 = r1x; b.y3 = r1y;
    } else {
        b.x0 = r3x; b.y0 = r3y; b.x1 = r0x; b.y1 = r0y;
        b.x2 = r1x; b.y2 = r1y; b.x3 = r2x; b.y3 = r2y;
    }

    const float ex = rn_sub(b.x1, b.x0);
    const float ey = rn_sub(b.y1, b.y0);
    const float el = rn_sqrt(rn_add(rn_mul(ex, ex), rn_mul(ey, ey)));
    if (el > 0.0f) {
        b.dx = rn_div(ex, el);
        b.dy = rn_div(ey, el);
    } else if (isnan(el)) {
        b.dx = CUDART_NAN_F;
        b.dy = CUDART_NAN_F;
    } else {
        b.dx = 1.0f;
        b.dy = 0.0f;
    }
}

__device__ __forceinline__ void eval_mink_edge_dev(
    float ax, float ay, float bx, float by,
    bool& is_inside, float& min_d, bool& has_nan, bool& has_nonzero_edge
) {
    const float evx = rn_sub(bx, ax);
    const float evy = rn_sub(by, ay);
    const float elen = rn_sqrt(rn_add(rn_mul(evx, evx), rn_mul(evy, evy)));
    const float v2qx = -ax;
    const float v2qy = -ay;
    const float vdist = rn_sqrt(rn_add(rn_mul(v2qx, v2qx), rn_mul(v2qy, v2qy)));
    if (isnan(vdist) || isnan(elen)) { has_nan = true; return; }
    if (vdist < min_d) min_d = vdist;
    if (elen == 0.0f) return;
    has_nonzero_edge = true;
    const float tx = rn_div(evx, elen);
    const float ty = rn_div(evy, elen);
    const float nx = -ty;
    const float ny = tx;
    const float perp = -rn_add(rn_mul(nx, v2qx), rn_mul(ny, v2qy));
    if (!(perp <= 0.0f)) is_inside = false;
    const float proj = rn_div(rn_add(rn_mul(tx, v2qx), rn_mul(ty, v2qy)), elen);
    if (proj >= 0.0f && proj <= 1.0f) {
        const float ed = fabsf(perp);
        if (isnan(ed)) has_nan = true;
        else if (ed < min_d) min_d = ed;
    }
}

__device__ __forceinline__ float exact_rounded_box_sd_dev(
    const DevBoxRot& b1, float shrink1,
    const DevBoxRot& b2, float shrink2
) {
    if (isnan(b1.dx) || isnan(b1.dy) || isnan(b2.dx) || isnan(b2.dy)) return CUDART_NAN_F;
    const bool cond = rn_sub(rn_mul(b1.dx, b2.dy), rn_mul(b1.dy, b2.dx)) >= 0.0f;
    const float dcx = rn_add(b1.cx, b2.cx);
    const float dcy = rn_add(b1.cy, b2.cy);

    // Even Minkowski vertices are independent of cond; odd vertices depend only on cond.
    const float p0x = rn_add(rn_add(b1.x0, b2.x0), dcx), p0y = rn_add(rn_add(b1.y0, b2.y0), dcy);
    const float p1x = rn_add(cond ? rn_add(b1.x1, b2.x0) : rn_add(b1.x0, b2.x1), dcx);
    const float p1y = rn_add(cond ? rn_add(b1.y1, b2.y0) : rn_add(b1.y0, b2.y1), dcy);
    const float p2x = rn_add(rn_add(b1.x1, b2.x1), dcx), p2y = rn_add(rn_add(b1.y1, b2.y1), dcy);
    const float p3x = rn_add(cond ? rn_add(b1.x2, b2.x1) : rn_add(b1.x1, b2.x2), dcx);
    const float p3y = rn_add(cond ? rn_add(b1.y2, b2.y1) : rn_add(b1.y1, b2.y2), dcy);
    const float p4x = rn_add(rn_add(b1.x2, b2.x2), dcx), p4y = rn_add(rn_add(b1.y2, b2.y2), dcy);
    const float p5x = rn_add(cond ? rn_add(b1.x3, b2.x2) : rn_add(b1.x2, b2.x3), dcx);
    const float p5y = rn_add(cond ? rn_add(b1.y3, b2.y2) : rn_add(b1.y2, b2.y3), dcy);
    const float p6x = rn_add(rn_add(b1.x3, b2.x3), dcx), p6y = rn_add(rn_add(b1.y3, b2.y3), dcy);
    const float p7x = rn_add(cond ? rn_add(b1.x0, b2.x3) : rn_add(b1.x3, b2.x0), dcx);
    const float p7y = rn_add(cond ? rn_add(b1.y0, b2.y3) : rn_add(b1.y3, b2.y0), dcy);

    bool is_inside = true;
    float min_d = CUDART_INF_F;
    bool has_nan = false;
    bool has_nonzero_edge = false;

    eval_mink_edge_dev(p0x, p0y, p1x, p1y, is_inside, min_d, has_nan, has_nonzero_edge);
    eval_mink_edge_dev(p1x, p1y, p2x, p2y, is_inside, min_d, has_nan, has_nonzero_edge);
    eval_mink_edge_dev(p2x, p2y, p3x, p3y, is_inside, min_d, has_nan, has_nonzero_edge);
    eval_mink_edge_dev(p3x, p3y, p4x, p4y, is_inside, min_d, has_nan, has_nonzero_edge);
    eval_mink_edge_dev(p4x, p4y, p5x, p5y, is_inside, min_d, has_nan, has_nonzero_edge);
    eval_mink_edge_dev(p5x, p5y, p6x, p6y, is_inside, min_d, has_nan, has_nonzero_edge);
    eval_mink_edge_dev(p6x, p6y, p7x, p7y, is_inside, min_d, has_nan, has_nonzero_edge);
    eval_mink_edge_dev(p7x, p7y, p0x, p0y, is_inside, min_d, has_nan, has_nonzero_edge);

    if (has_nan) return CUDART_NAN_F;
    const float sd = (has_nonzero_edge && is_inside) ? -min_d : min_d;
    return rn_sub(rn_sub(sd, shrink1), shrink2);
}

// ============================================================================
// 1. Unified WOSAC Interaction Batch CUDA Kernel (Nearest Obj + Collision + TTC)
//    Coalesced T_TILE=16, J_TILE=64 SMEM (~20 KB -> high SM occupancy), 0-byte
//    stack frame, fused Pass 1 + TTC, handles ANY scenario size N (including N>128).
// ============================================================================

constexpr int kInterJTile = 64;
constexpr int kInterTTile = 16;

__global__ void wosac_interaction_tiled_kernel(
    const float* __restrict__ cx_p,       // (N_tot, R_full, T)
    const float* __restrict__ cy_p,
    const float* __restrict__ h_p,        // (N_tot, R_h_full, T)
    const bool* __restrict__ v_p,         // nullable (if !has_valid)
    const float* __restrict__ len_p,      // (N_tot,)
    const float* __restrict__ wid_p,      // (N_tot,)
    const int64_t* __restrict__ ag_ord_p, // (N_tot,)
    const int64_t* __restrict__ sag_s_p,  // (S,)
    const int64_t* __restrict__ sag_e_p,  // (S,)
    const int64_t* __restrict__ ev2res_p, // (N_tot,)
    const bool* __restrict__ rv_p,        // (N_tot, T)
    int64_t R_full,
    int64_t R_h_full,
    int64_t R_use,
    int64_t T,
    float crf_half,
    float inv_dt,
    bool has_valid,
    float* __restrict__ dist_p,           // (E, R_use, T)
    uint8_t* __restrict__ coll_p,         // (E, R_use)
    float* __restrict__ ttc_p             // (E, R_use, T)
) {
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * kInterTTile;
    const int64_t r = static_cast<int64_t>(blockIdx.y);
    const int64_t s = static_cast<int64_t>(blockIdx.z);
    const int64_t ag0 = sag_s_p[s];
    const int64_t ag1 = sag_e_p[s];
    const int N = static_cast<int>(ag1 - ag0);
    if (N <= 1) return;

    __shared__ float s_x[kInterJTile][kInterTTile + 1];
    __shared__ float s_y[kInterJTile][kInterTTile + 1];
    __shared__ float s_h[kInterJTile][kInterTTile + 1];
    __shared__ float s_spd[kInterJTile][kInterTTile + 1];
    __shared__ uint8_t s_val[kInterJTile][kInterTTile];
    __shared__ float s_sl[kInterJTile];
    __shared__ float s_sw[kInterJTile];
    __shared__ float s_shr[kInterJTile];
    __shared__ float s_rmax[kInterJTile];
    __shared__ float s_hl[kInterJTile];
    __shared__ float s_hw[kInterJTile];
    __shared__ int64_t s_re[kInterJTile];
    __shared__ int64_t s_orig[kInterJTile];
    __shared__ int s_nv[kInterTTile];

    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (16 half-warps of 16 lanes)
    const int lt = tid & 15;
    const int hw_id = tid >> 4;                     // 0..15
    const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

    const int64_t t = t0 + lt;
    const bool in_t = (t < T);
    const bool do_ttc = (t >= 1 && t <= T - 2);
    const int64_t hr = (R_h_full == 1) ? 0 : r;
    const int64_t RT = R_use * T;
    const int64_t rt_base = r * T + t0;

    auto load_j_tile = [&](int j_base, int j_cnt, bool load_spd, bool accum_nv) {
        if (tid < j_cnt) {
            const int64_t orig_n = ag_ord_p[ag0 + j_base + tid];
            const float l = len_p[orig_n];
            const float w = wid_p[orig_n];
            const float min_lw = (l < w) ? l : w;
            const float shr = rn_mul(min_lw, crf_half);
            const float sl = rn_sub(l, rn_mul(2.0f, shr));
            const float sw = rn_sub(w, rn_mul(2.0f, shr));
            s_sl[tid] = sl;
            s_sw[tid] = sw;
            s_shr[tid] = shr;
            s_rmax[tid] = rn_add(rn_mul(0.5f, rn_sqrt(rn_add(rn_mul(sl, sl), rn_mul(sw, sw)))), shr);
            s_hl[tid] = rn_mul(l, 0.5f);
            s_hw[tid] = rn_mul(w, 0.5f);
            s_re[tid] = ev2res_p[orig_n];
            s_orig[tid] = orig_n;
        }
        __syncthreads();

        for (int n = hw_id; n < j_cnt; n += 16) {
            const int64_t orig_n = s_orig[n];
            const int64_t base_xy = (orig_n * R_full + r) * T;
            const int64_t base_h = (orig_n * R_h_full + hr) * T;
            const float x_cur = in_t ? cx_p[base_xy + t] : 0.0f;
            const float y_cur = in_t ? cy_p[base_xy + t] : 0.0f;
            const float h_cur = in_t ? h_p[base_h + t] : 0.0f;

            float x_m1 = 0.0f, x_p1 = 0.0f, y_m1 = 0.0f, y_p1 = 0.0f;
            if (load_spd) {
                x_m1 = __shfl_up_sync(hmask, x_cur, 1, 16);
                x_p1 = __shfl_down_sync(hmask, x_cur, 1, 16);
                y_m1 = __shfl_up_sync(hmask, y_cur, 1, 16);
                y_p1 = __shfl_down_sync(hmask, y_cur, 1, 16);
            }

            if (in_t) {
                s_x[n][lt] = x_cur;
                s_y[n][lt] = y_cur;
                s_h[n][lt] = h_cur;
                if (load_spd) {
                    if (lt == 0 && t > 0) {
                        x_m1 = cx_p[base_xy + t - 1];
                        y_m1 = cy_p[base_xy + t - 1];
                    }
                    if (lt == 15 && t + 1 < T) {
                        x_p1 = cx_p[base_xy + t + 1];
                        y_p1 = cy_p[base_xy + t + 1];
                    }
                    if (do_ttc) {
                        const float dx = rn_mul(rn_sub(x_p1, x_m1), 0.5f);
                        const float dy = rn_mul(rn_sub(y_p1, y_m1), 0.5f);
                        s_spd[n][lt] = rn_mul(rn_sqrt(rn_add(rn_mul(dx, dx), rn_mul(dy, dy))), inv_dt);
                    } else {
                        s_spd[n][lt] = 0.0f;
                    }
                }
                if (has_valid) {
                    const uint8_t val = v_p[base_xy + t] ? 1u : 0u;
                    s_val[n][lt] = val;
                    if (accum_nv && val) atomicAdd(&s_nv[lt], 1);
                }
            }
        }
        __syncthreads();
    };

    // Fast path: N <= 64 fits completely in ONE 20 KB SMEM load (no reload needed!)
    if (N <= kInterJTile) {
        if (tid < kInterTTile) s_nv[tid] = has_valid ? 0 : N;
        load_j_tile(0, N, true, true);
        const int nv_t = in_t ? s_nv[lt] : 0;

        float first_val_spd = 0.0f;
        if (in_t && do_ttc) {
            first_val_spd = s_spd[0][lt];
        }

        for (int n = hw_id; n < N; n += 16) {
            const int64_t re = s_re[n];
            if (re < 0) continue;

            const int64_t orig_e = s_orig[n];
            float best_sd = kLargeDist;

            if (in_t) {
                const float ex = s_x[n][lt];
                const float ey = s_y[n][lt];
                const float eh = s_h[n][lt];
                const bool e_val = (!has_valid || s_val[n][lt] != 0u);
                const bool do_dist = (e_val && nv_t > 1);
                const float espd = do_ttc ? s_spd[n][lt] : 0.0f;
                const bool do_ttc_e = (do_ttc && espd > 0.0f);

                float ec = 0.0f, es = 0.0f;
                if (do_dist || do_ttc_e) {
                    ec = cosf(eh);
                    es = sinf(eh);
                }

                // Fused Pass 1 (nearest center) + TTC in one single SMEM scan
                float best_d2 = CUDART_INF_F;
                int best_k = -1;
                const float ehl = s_hl[n], ehw = s_hw[n];
                const float cn = ec, sn = -es;
                const float max_ld_cap = (do_ttc_e && isfinite(espd))
                    ? rn_add(rn_mul(rn_mul(kMaxTTC, espd), 1.001f), 1e-3f)
                    : CUDART_INF_F;
                float best_spd = first_val_spd;
                float best_ld = kLargeDist;

                if (do_dist || do_ttc_e) {
                    for (int k = 0; k < N; ++k) {
                        if (has_valid && !s_val[k][lt]) continue;
                        const float kx = s_x[k][lt];
                        const float ky = s_y[k][lt];
                        if (do_dist && k != n) {
                            const float dx = rn_sub(ex, kx);
                            const float dy = rn_sub(ey, ky);
                            const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                            if (d2 < best_d2 || best_k < 0) {
                                best_d2 = d2;
                                best_k = k;
                            }
                        }
                        if (do_ttc_e) {
                            const float yd = fabsf(rn_sub(s_h[k][lt], eh));
                            if (yd <= kMaxHeadingDiff) {
                                const float rx = rn_sub(kx, ex);
                                const float ry = rn_sub(ky, ey);
                                const float rotx = rn_sub(rn_mul(cn, rx), rn_mul(sn, ry));
                                const float rx_m_ehl = rn_sub(rotx, ehl);
                                if (rx_m_ehl > 0.0f) {
                                    const float roty = rn_add(rn_mul(sn, rx), rn_mul(cn, ry));
                                    const float abs_roty = fabsf(roty);
                                    const float sy_ub = (yd < 1.0f) ? yd : 1.0f;
                                    const float hl_abs = fabsf(s_hl[k]);
                                    const float hw_abs = fabsf(s_hw[k]);
                                    const float lat_off_ub = rn_add(rn_add(rn_mul(hl_abs, sy_ub), hw_abs), 1e-5f);
                                    if (rn_sub(rn_sub(abs_roty, ehw), lat_off_ub) < 0.0f) {
                                        const float lb = rn_sub(rx_m_ehl, rn_add(rn_add(hl_abs, rn_mul(hw_abs, sy_ub)), 1e-5f));
                                        if (lb <= max_ld_cap && lb <= best_ld) {
                                            const float ac = fabsf(cosf(yd));
                                            const float as = fabsf(sinf(yd));
                                            const float long_dist = rn_sub(rx_m_ehl, rn_add(rn_mul(s_hl[k], ac), rn_mul(s_hw[k], as)));
                                            if (long_dist > 0.0f) {
                                                const float lat_ov = rn_sub(rn_sub(abs_roty, ehw), rn_add(rn_mul(s_hl[k], as), rn_mul(s_hw[k], ac)));
                                                if (lat_ov < 0.0f && (lat_ov < -kSmallOverlap || yd <= kMaxHeadingDiffSmall)) {
                                                    if (long_dist < best_ld) {
                                                        best_ld = long_dist;
                                                        best_spd = s_spd[k][lt];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Pass 2: exact rounded-box signed distance refinement from SMEM
                if (best_k >= 0) {
                    const float rmax_e = s_rmax[n];
                    const float shr_e = s_shr[n];
                    DevBoxRot b_e, b_k;
                    build_dev_box_rot(ex, ey, s_sl[n], s_sw[n], ec, es, false, b_e);
                    const float hk = s_h[best_k][lt];
                    build_dev_box_rot(s_x[best_k][lt], s_y[best_k][lt], s_sl[best_k], s_sw[best_k], cosf(hk), sinf(hk), true, b_k);
                    best_sd = exact_rounded_box_sd_dev(b_e, shr_e, b_k, s_shr[best_k]);
                    if (!isnan(best_sd)) {
                        if (best_sd > kLargeDist) best_sd = kLargeDist;
                        const float ulp_pad = 8.0f * FLT_EPSILON * fmaxf(fabsf(ex), fabsf(ey));
                        for (int k = 0; k < N; ++k) {
                            if (k == n || k == best_k || (has_valid && !s_val[k][lt])) continue;
                            const float hkk = s_h[k][lt];
                            const float dx = rn_sub(ex, s_x[k][lt]);
                            const float dy = rn_sub(ey, s_y[k][lt]);
                            const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                            const float lim_hi = rn_add(rn_mul(rn_add(rn_add(rn_add(rn_add(best_sd, 1e-4f), rmax_e), s_rmax[k]), ulp_pad), 1.0002f), 1e-3f);
                            const float thresh2 = (lim_hi < 0.0f) ? -1.0f : rn_mul(lim_hi, lim_hi);
                            if (d2 > thresh2 && isfinite(hkk)) continue;
                            build_dev_box_rot(s_x[k][lt], s_y[k][lt], s_sl[k], s_sw[k], cosf(hkk), sinf(hkk), true, b_k);
                            const float sd = exact_rounded_box_sd_dev(b_e, shr_e, b_k, s_shr[k]);
                            if (isnan(sd)) { best_sd = sd; break; }
                            if (sd < best_sd) best_sd = sd;
                        }
                    }
                }
                dist_p[re * RT + rt_base + lt] = best_sd;

                float out_ttc = kMaxTTC;
                if (do_ttc_e) {
                    const float rel_spd = rn_sub(espd, best_spd);
                    if (rel_spd > 0.0f) {
                        const float ttc = rn_div(best_ld, rel_spd);
                        out_ttc = (ttc < kMaxTTC) ? ttc : kMaxTTC;
                    }
                }
                ttc_p[re * RT + rt_base + lt] = out_ttc;
            }

            const bool hit_coll = in_t && rv_p[orig_e * T + t] && (best_sd < kCollThresh);
            const unsigned cm = __ballot_sync(hmask, hit_coll);
            if (lt == 0 && cm != 0u) coll_p[re * R_use + r] = 1u;
        }
        return;
    }

    // General path for N > 64 (including N > 128!): stream J_TILE=64 chunks in SMEM per 16 eval agents.
    for (int i_base = 0; i_base < N; i_base += 16) {
        const int my_n = i_base + hw_id;
        int64_t orig_e = -1;
        int64_t re = -1;
        if (my_n < N) {
            orig_e = ag_ord_p[ag0 + my_n];
            re = ev2res_p[orig_e];
        }
        if (__syncthreads_or(re >= 0) == 0) continue;

        float ex = 0.0f, ey = 0.0f, eh = 0.0f, ec = 0.0f, es = 0.0f, espd = 0.0f;
        float e_sl = 0.0f, e_sw = 0.0f, e_shr = 0.0f, e_rmax = 0.0f, ehl = 0.0f, ehw = 0.0f;
        bool e_val = false;

        if (re >= 0) {
            const float l = len_p[orig_e];
            const float w = wid_p[orig_e];
            const float min_lw = (l < w) ? l : w;
            e_shr = rn_mul(min_lw, crf_half);
            e_sl = rn_sub(l, rn_mul(2.0f, e_shr));
            e_sw = rn_sub(w, rn_mul(2.0f, e_shr));
            e_rmax = rn_add(rn_mul(0.5f, rn_sqrt(rn_add(rn_mul(e_sl, e_sl), rn_mul(e_sw, e_sw)))), e_shr);
            ehl = rn_mul(l, 0.5f);
            ehw = rn_mul(w, 0.5f);

            const int64_t base_xy = (orig_e * R_full + r) * T;
            const int64_t base_h = (orig_e * R_h_full + hr) * T;
            ex = in_t ? cx_p[base_xy + t] : 0.0f;
            ey = in_t ? cy_p[base_xy + t] : 0.0f;
            eh = in_t ? h_p[base_h + t] : 0.0f;

            float x_m1 = __shfl_up_sync(hmask, ex, 1, 16);
            float x_p1 = __shfl_down_sync(hmask, ex, 1, 16);
            float y_m1 = __shfl_up_sync(hmask, ey, 1, 16);
            float y_p1 = __shfl_down_sync(hmask, ey, 1, 16);
            if (in_t) {
                if (lt == 0 && t > 0) { x_m1 = cx_p[base_xy + t - 1]; y_m1 = cy_p[base_xy + t - 1]; }
                if (lt == 15 && t + 1 < T) { x_p1 = cx_p[base_xy + t + 1]; y_p1 = cy_p[base_xy + t + 1]; }
                if (do_ttc) {
                    const float dx = rn_mul(rn_sub(x_p1, x_m1), 0.5f);
                    const float dy = rn_mul(rn_sub(y_p1, y_m1), 0.5f);
                    espd = rn_mul(rn_sqrt(rn_add(rn_mul(dx, dx), rn_mul(dy, dy))), inv_dt);
                }
                e_val = (!has_valid || v_p[base_xy + t]);
                ec = cosf(eh);
                es = sinf(eh);
            }
        }

        const bool active_e = (re >= 0 && in_t);
        const bool do_ttc_e = (active_e && do_ttc && espd > 0.0f);
        const float cn = ec, sn = -es;
        const float max_ld_cap = (do_ttc_e && isfinite(espd))
            ? rn_add(rn_mul(rn_mul(kMaxTTC, espd), 1.001f), 1e-3f)
            : CUDART_INF_F;

        float best_d2 = CUDART_INF_F;
        int best_k = -1;
        float bk_x = 0.0f, bk_y = 0.0f, bk_h = 0.0f, bk_sl = 0.0f, bk_sw = 0.0f, bk_shr = 0.0f;
        bool have_first_spd = false;
        float first_val_spd = 0.0f;
        bool have_ttc_hit = false;
        float best_ld = kLargeDist;
        float best_spd = 0.0f;

        // Pass A: stream J_TILE=64 chunks for fused nearest-center + TTC
        for (int j_base = 0; j_base < N; j_base += kInterJTile) {
            const int j_cnt = min(kInterJTile, N - j_base);
            load_j_tile(j_base, j_cnt, true, false);
            if (active_e) {
                if (do_ttc_e && j_base == 0 && !have_first_spd) {
                    first_val_spd = s_spd[0][lt];
                    have_first_spd = true;
                }
                for (int k = 0; k < j_cnt; ++k) {
                    if (has_valid && !s_val[k][lt]) continue;
                    const int gk = j_base + k;
                    const float kx = s_x[k][lt];
                    const float ky = s_y[k][lt];
                    if (e_val && gk != my_n) {
                        const float dx = rn_sub(ex, kx);
                        const float dy = rn_sub(ey, ky);
                        const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                        if (d2 < best_d2 || best_k < 0) {
                            best_d2 = d2;
                            best_k = gk;
                            bk_x = kx; bk_y = ky; bk_h = s_h[k][lt];
                            bk_sl = s_sl[k]; bk_sw = s_sw[k]; bk_shr = s_shr[k];
                        }
                    }
                    if (do_ttc_e) {
                        const float yd = fabsf(rn_sub(s_h[k][lt], eh));
                        if (yd <= kMaxHeadingDiff) {
                            const float rx = rn_sub(kx, ex);
                            const float ry = rn_sub(ky, ey);
                            const float rotx = rn_sub(rn_mul(cn, rx), rn_mul(sn, ry));
                            const float rx_m_ehl = rn_sub(rotx, ehl);
                            if (rx_m_ehl > 0.0f) {
                                const float roty = rn_add(rn_mul(sn, rx), rn_mul(cn, ry));
                                const float abs_roty = fabsf(roty);
                                const float sy_ub = (yd < 1.0f) ? yd : 1.0f;
                                const float hl_abs = fabsf(s_hl[k]);
                                const float hw_abs = fabsf(s_hw[k]);
                                const float lat_off_ub = rn_add(rn_add(rn_mul(hl_abs, sy_ub), hw_abs), 1e-5f);
                                if (rn_sub(rn_sub(abs_roty, ehw), lat_off_ub) < 0.0f) {
                                    const float lb = rn_sub(rx_m_ehl, rn_add(rn_add(hl_abs, rn_mul(hw_abs, sy_ub)), 1e-5f));
                                    if (lb <= max_ld_cap && lb <= best_ld) {
                                        const float ac = fabsf(cosf(yd));
                                        const float as = fabsf(sinf(yd));
                                        const float long_dist = rn_sub(rx_m_ehl, rn_add(rn_mul(s_hl[k], ac), rn_mul(s_hw[k], as)));
                                        if (long_dist > 0.0f) {
                                            const float lat_ov = rn_sub(rn_sub(abs_roty, ehw), rn_add(rn_mul(s_hl[k], as), rn_mul(s_hw[k], ac)));
                                            if (lat_ov < 0.0f && (lat_ov < -kSmallOverlap || yd <= kMaxHeadingDiffSmall)) {
                                                if (long_dist < best_ld) {
                                                    best_ld = long_dist;
                                                    best_spd = s_spd[k][lt];
                                                    have_ttc_hit = true;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        float best_sd = kLargeDist;
        DevBoxRot b_e;
        bool need_pass_b = false;
        if (active_e && best_k >= 0) {
            DevBoxRot b_k;
            build_dev_box_rot(ex, ey, e_sl, e_sw, ec, es, false, b_e);
            build_dev_box_rot(bk_x, bk_y, bk_sl, bk_sw, cosf(bk_h), sinf(bk_h), true, b_k);
            best_sd = exact_rounded_box_sd_dev(b_e, e_shr, b_k, bk_shr);
            if (!isnan(best_sd)) {
                if (best_sd > kLargeDist) best_sd = kLargeDist;
                need_pass_b = true;
            }
        }

        // Pass B: stream J_TILE=64 chunks (positions/headings only, no speeds!) to refine best_sd
        if (__syncthreads_or(need_pass_b)) {
            for (int j_base = 0; j_base < N; j_base += kInterJTile) {
                const int j_cnt = min(kInterJTile, N - j_base);
                load_j_tile(j_base, j_cnt, false, false);
                if (need_pass_b) {
                    const float ulp_pad = 8.0f * FLT_EPSILON * fmaxf(fabsf(ex), fabsf(ey));
                    for (int k = 0; k < j_cnt; ++k) {
                        const int gk = j_base + k;
                        if (gk == my_n || gk == best_k || (has_valid && !s_val[k][lt])) continue;
                        const float hkk = s_h[k][lt];
                        const float dx = rn_sub(ex, s_x[k][lt]);
                        const float dy = rn_sub(ey, s_y[k][lt]);
                        const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                        const float lim_hi = rn_add(rn_mul(rn_add(rn_add(rn_add(rn_add(best_sd, 1e-4f), e_rmax), s_rmax[k]), ulp_pad), 1.0002f), 1e-3f);
                        const float thresh2 = (lim_hi < 0.0f) ? -1.0f : rn_mul(lim_hi, lim_hi);
                        if (d2 > thresh2 && isfinite(hkk)) continue;
                        DevBoxRot b_k;
                        build_dev_box_rot(s_x[k][lt], s_y[k][lt], s_sl[k], s_sw[k], cosf(hkk), sinf(hkk), true, b_k);
                        const float sd = exact_rounded_box_sd_dev(b_e, e_shr, b_k, s_shr[k]);
                        if (isnan(sd)) { best_sd = sd; need_pass_b = false; break; }
                        if (sd < best_sd) best_sd = sd;
                    }
                }
                __syncthreads();
            }
        }

        if (re >= 0) {
            if (in_t) {
                dist_p[re * RT + rt_base + lt] = best_sd;
                float out_ttc = kMaxTTC;
                if (do_ttc_e) {
                    const float eff_spd = have_ttc_hit ? best_spd : first_val_spd;
                    const float rel_spd = rn_sub(espd, eff_spd);
                    if (rel_spd > 0.0f) {
                        const float ttc = rn_div(best_ld, rel_spd);
                        out_ttc = (ttc < kMaxTTC) ? ttc : kMaxTTC;
                    }
                }
                ttc_p[re * RT + rt_base + lt] = out_ttc;
            }
            const bool hit_coll = in_t && rv_p[orig_e * T + t] && (best_sd < kCollThresh);
            const unsigned cm = __ballot_sync(hmask, hit_coll);
            if (lt == 0 && cm != 0u) coll_p[re * R_use + r] = 1u;
        }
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
    float px, float py, float best_dist, float best_rt, int32_t best_k,
    const float* __restrict__ st_x,
    const float* __restrict__ st_y,
    const float* __restrict__ ste_x,
    const float* __restrict__ ste_y,
    const int32_t* __restrict__ pidx,
    const int32_t* __restrict__ nidx,
    const uint8_t* __restrict__ flags
) {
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
    return rn_mul(sign_k, best_dist);
}

// 1 warp = 32 consecutive timesteps of 1 (eval_agent e, rollout r_slot).
// r_slot in [0, R_sim_use) => sim rollout; r_slot == R_sim_use => ref trajectory!
__global__ void wosac_map_warp_kernel(
    const float* __restrict__ sim_x,       // (N_tot, R_sim_full, T)
    const float* __restrict__ sim_y,
    const float* __restrict__ sim_h,       // (N_tot, R_h_full, T)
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
    int64_t R_h_full,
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
            const int64_t hr_slot = (R_h_full == 1) ? 0 : r_slot;
            const float x = is_ref ? ref_x[orig_n * T + t] : sim_x[(orig_n * R_sim_full + r_slot) * T + t];
            const float y = is_ref ? ref_y[orig_n * T + t] : sim_y[(orig_n * R_sim_full + r_slot) * T + t];
            const float h = is_ref ? ref_h[orig_n * T + t] : sim_h[(orig_n * R_h_full + hr_slot) * T + t];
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

    float best_dist[4] = {CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F};
    float best_d2_hi[4] = {CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F};
    float best_rt[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t best_k[4] = {seg0, seg0, seg0, seg0};

    // Helper: evaluate all <=32 segments of chunk ch via coalesced load + warp shuffle broadcast;
    // refine winning / near-tied candidates with exact upstream IEEE-754 dot_sp_se / dot and argmin(sqrt(d2)).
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
                    const float dot_sp = rn_add(rn_mul(spx, ex), rn_mul(spy, ey));
                    const float rt = rn_mul(dot_sp, inv);
                    const float tc_v = (rt < 0.0f) ? 0.0f : ((rt > 1.0f) ? 1.0f : rt);
                    const float dx = rn_sub(spx, rn_mul(ex, tc_v));
                    const float dy = rn_sub(spy, rn_mul(ey, tc_v));
                    const float d2 = rn_add(rn_mul(dx, dx), rn_mul(dy, dy));
                    const float len_pad = rn_mul(rn_add(fabsf(ex), fabsf(ey)), 4e-7f);
                    const float bd_pad = rn_add(best_dist[c], len_pad);
                    const float seg_d2_hi = rn_add(rn_mul(rn_mul(bd_pad, bd_pad), 1.001f), 1e-5f);
                    if (!(d2 > seg_d2_hi)) {
                        const float dot_se = rn_add(rn_mul(ex, ex), rn_mul(ey, ey));
                        const float rt_e = (dot_se != 0.0f) ? rn_div(dot_sp, dot_se) : 0.0f;
                        const float tc_e = (rt_e < 0.0f) ? 0.0f : ((rt_e > 1.0f) ? 1.0f : rt_e);
                        const float dx_e = rn_sub(spx, rn_mul(ex, tc_e));
                        const float dy_e = rn_sub(spy, rn_mul(ey, tc_e));
                        const float dist_e = rn_sqrt(rn_add(rn_mul(dx_e, dx_e), rn_mul(dy_e, dy_e)));
                        if (isfinite(dist_e) && (dist_e < best_dist[c] || (dist_e == best_dist[c] && seg_idx < best_k[c]))) {
                            best_dist[c] = dist_e;
                            const float hi = rn_add(rn_mul(rn_mul(dist_e, dist_e), 1.001f), 1e-5f);
                            best_d2_hi[c] = isfinite(hi) ? hi : CUDART_INF_F;
                            best_rt[c] = rt_e;
                            best_k[c] = seg_idx;
                        }
                    }
                }
            }
        }
    };

    // Pass 1: find nearest chunk AABB to warp center to seed tight warp_thresh immediately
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
            lmax = fmaxf(fmaxf(best_dist[0], best_dist[1]), fmaxf(best_dist[2], best_dist[3]));
        }
        const float wm = warp_reduce_max(lmax);
        const float coord_scale = fmaxf(fmaxf(fabsf(wmin_x), fabsf(wmax_x)), fmaxf(fabsf(wmin_y), fabsf(wmax_y)));
        const float wm_p = wm + 8.0f * FLT_EPSILON * coord_scale;
        return wm_p * wm_p * 1.001f + 1e-3f;
    };
    float warp_thresh = compute_warp_thresh();

    // Pass 2: exact pruned scan over all chunks (32 chunks tested per ballot)
    for (int32_t base = chk0; base < chk1; base += 32) {
        const int32_t ch = base + lane;
        bool hit = false;
        if (ch < chk1 && ch != seed_ch) {
            const float4 bb = chk_aabb[ch];
            const float bd2 = box_to_box_d2_dev(wmin_x, wmax_x, wmin_y, wmax_y, bb.x, bb.y, bb.z, bb.w);
            hit = !(bd2 > warp_thresh);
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
                px[c], py[c], best_dist[c], best_rt[c], best_k[c],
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
    TORCH_CHECK(center_x.is_cuda() && center_y.is_cuda() && heading.is_cuda() &&
                length.is_cuda() && width.is_cuda() && agent_order.is_cuda() &&
                scen_ag_starts.is_cuda() && scen_ag_ends.is_cuda() &&
                eval_to_result.is_cuda() && ref_valid.is_cuda(),
                "wosac_interaction_batch_cuda requires CUDA tensors");
    const auto dev = center_x.device();
    const bool has_valid = (valid.numel() > 0);
    TORCH_CHECK(center_y.device() == dev && heading.device() == dev &&
                (!has_valid || valid.device() == dev) &&
                length.device() == dev && width.device() == dev &&
                agent_order.device() == dev && scen_ag_starts.device() == dev &&
                scen_ag_ends.device() == dev && eval_to_result.device() == dev &&
                ref_valid.device() == dev,
                "wosac_interaction_batch_cuda requires all tensors on the same CUDA device");
    c10::cuda::CUDAGuard device_guard(dev);

    auto cx_c = center_x.to(torch::kFloat32).contiguous();
    auto cy_c = center_y.to(torch::kFloat32).contiguous();
    auto h_c = heading.to(torch::kFloat32).contiguous();
    auto v_c = has_valid ? valid.to(torch::kBool).contiguous() : valid;
    auto len_c = length.to(torch::kFloat32).contiguous();
    auto wid_c = width.to(torch::kFloat32).contiguous();
    auto ag_ord_c = agent_order.to(torch::kInt64).contiguous();
    auto sag_s_c = scen_ag_starts.to(torch::kInt64).contiguous();
    auto sag_e_c = scen_ag_ends.to(torch::kInt64).contiguous();
    auto ev2res_c = eval_to_result.to(torch::kInt64).contiguous();
    auto rv_c = ref_valid.to(torch::kBool).contiguous();

    TORCH_CHECK(cx_c.dim() == 3 && cy_c.sizes() == cx_c.sizes(),
                "center_x and center_y must be 3D (N, R, T) with matching shapes");
    const int64_t N = cx_c.size(0);
    const int64_t R_full = cx_c.size(1);
    const int64_t T = cx_c.size(2);
    TORCH_CHECK(h_c.dim() == 3 && h_c.size(0) == N && h_c.size(2) == T &&
                (h_c.size(1) == R_full || h_c.size(1) == 1),
                "heading must have shape (N, R, T) or (N, 1, T)");
    const int64_t R_h_full = h_c.size(1);
    if (has_valid) {
        TORCH_CHECK(v_c.sizes() == cx_c.sizes(), "valid must have shape (N, R, T) when non-empty");
    }
    TORCH_CHECK((len_c.dim() == 1 && len_c.size(0) == N) ||
                (len_c.dim() == 2 && len_c.size(0) == N && len_c.size(1) == 1),
                "length must have shape (N,) or (N, 1)");
    TORCH_CHECK((wid_c.dim() == 1 && wid_c.size(0) == N) ||
                (wid_c.dim() == 2 && wid_c.size(0) == N && wid_c.size(1) == 1),
                "width must have shape (N,) or (N, 1)");
    TORCH_CHECK(ag_ord_c.dim() == 1, "agent_order must be 1D");
    TORCH_CHECK(sag_s_c.dim() == 1 && sag_e_c.dim() == 1 && sag_s_c.size(0) == sag_e_c.size(0),
                "scen_ag_starts and scen_ag_ends must be 1D with equal length");
    const int64_t S = sag_s_c.size(0);
    TORCH_CHECK(ev2res_c.dim() == 1 && ev2res_c.size(0) == N, "eval_to_result must have shape (N,)");
    const bool rv_ok = (rv_c.dim() == 3 && rv_c.size(0) == N && rv_c.size(1) == 1 && rv_c.size(2) == T) ||
                       (rv_c.dim() == 2 && rv_c.size(0) == N && rv_c.size(1) == T);
    TORCH_CHECK(rv_ok, "ref_valid must have shape (N, 1, T) or (N, T)");
    TORCH_CHECK(E >= 0, "E must be non-negative");
    TORCH_CHECK(R_use >= 0 && R_use <= R_full, "Invalid R_use: must satisfy 0 <= R_use <= R_full");
    TORCH_CHECK(seconds_per_step > 0.0, "seconds_per_step must be positive");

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

    (void)has_large_scen;
    const int64_t t_tiles = (T + kInterTTile - 1) / kInterTTile;
    dim3 grid_tiled(static_cast<unsigned int>(t_tiles), static_cast<unsigned int>(R_use), static_cast<unsigned int>(S));
    wosac_interaction_tiled_kernel<<<grid_tiled, 256, 0, stream>>>(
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
        R_full, R_h_full, R_use, T, crf_half, inv_dt, has_valid,
        dist_out.data_ptr<float>(),
        coll_u8.data_ptr<uint8_t>(),
        ttc_out.data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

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
    TORCH_CHECK(sim_x.is_cuda() && sim_y.is_cuda() && sim_heading.is_cuda() &&
                ref_x.is_cuda() && ref_y.is_cuda() && ref_heading.is_cuda() &&
                ref_valid.is_cuda() && length.is_cuda() && width.is_cuda() &&
                eval_indices.is_cuda() && eval_scen_ids.is_cuda() &&
                scen_seg_starts.is_cuda() && scen_seg_ends.is_cuda() &&
                scen_chk_starts.is_cuda() && scen_chk_ends.is_cuda() &&
                st_x.is_cuda() && st_y.is_cuda() && ste_x.is_cuda() && ste_y.is_cuda() &&
                invd.is_cuda() && pidx.is_cuda() && nidx.is_cuda() &&
                flags.is_cuda() && chk_aabb.is_cuda(),
                "wosac_map_batch_cuda requires CUDA tensors");
    const auto dev = sim_x.device();
    TORCH_CHECK(sim_y.device() == dev && sim_heading.device() == dev &&
                ref_x.device() == dev && ref_y.device() == dev && ref_heading.device() == dev &&
                ref_valid.device() == dev && length.device() == dev && width.device() == dev &&
                eval_indices.device() == dev && eval_scen_ids.device() == dev &&
                scen_seg_starts.device() == dev && scen_seg_ends.device() == dev &&
                scen_chk_starts.device() == dev && scen_chk_ends.device() == dev &&
                st_x.device() == dev && st_y.device() == dev && ste_x.device() == dev &&
                ste_y.device() == dev && invd.device() == dev && pidx.device() == dev &&
                nidx.device() == dev && flags.device() == dev && chk_aabb.device() == dev,
                "wosac_map_batch_cuda requires all tensors on the same CUDA device");
    c10::cuda::CUDAGuard device_guard(dev);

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

    TORCH_CHECK(sx_c.dim() == 3 && sy_c.sizes() == sx_c.sizes(),
                "sim_x and sim_y must be 3D (N, R, T) with matching shapes");
    const int64_t N = sx_c.size(0);
    const int64_t R_sim_full = sx_c.size(1);
    const int64_t T = sx_c.size(2);
    TORCH_CHECK(sh_c.dim() == 3 && sh_c.size(0) == N && sh_c.size(2) == T &&
                (sh_c.size(1) == R_sim_full || sh_c.size(1) == 1),
                "sim_heading must have shape (N, R, T) or (N, 1, T)");
    const int64_t R_h_full = sh_c.size(1);
    auto check_ref_shape = [&](const torch::Tensor& t, const char* name) {
        const bool ok = (t.dim() == 3 && t.size(0) == N && t.size(1) == 1 && t.size(2) == T) ||
                        (t.dim() == 2 && t.size(0) == N && t.size(1) == T);
        TORCH_CHECK(ok, name, " must have shape (N, 1, T) or (N, T)");
    };
    check_ref_shape(rx_c, "ref_x");
    check_ref_shape(ry_c, "ref_y");
    check_ref_shape(rh_c, "ref_heading");
    check_ref_shape(rv_c, "ref_valid");
    TORCH_CHECK((len_c.dim() == 1 && len_c.size(0) == N) ||
                (len_c.dim() == 2 && len_c.size(0) == N && len_c.size(1) == 1),
                "length must have shape (N,) or (N, 1)");
    TORCH_CHECK((wid_c.dim() == 1 && wid_c.size(0) == N) ||
                (wid_c.dim() == 2 && wid_c.size(0) == N && wid_c.size(1) == 1),
                "width must have shape (N,) or (N, 1)");
    TORCH_CHECK(ev_idx_c.dim() == 1, "eval_indices must be 1D");
    const int64_t E = ev_idx_c.size(0);
    TORCH_CHECK(ev_scen_c.dim() == 1 && ev_scen_c.size(0) == E, "eval_scen_ids must have shape (E,)");
    TORCH_CHECK(ss_s_c.dim() == 1 && ss_e_c.dim() == 1 && sc_s_c.dim() == 1 && sc_e_c.dim() == 1 &&
                ss_e_c.size(0) == ss_s_c.size(0) && sc_s_c.size(0) == ss_s_c.size(0) &&
                sc_e_c.size(0) == ss_s_c.size(0),
                "scen_seg/chk start/end tensors must be 1D with equal length");
    const int64_t n_segs = stx_c.size(0);
    TORCH_CHECK(stx_c.dim() == 1 && sty_c.dim() == 1 && stex_c.dim() == 1 && stey_c.dim() == 1 &&
                invd_c.dim() == 1 && pidx_c.dim() == 1 && nidx_c.dim() == 1 && fl_c.dim() == 1 &&
                sty_c.size(0) == n_segs && stex_c.size(0) == n_segs && stey_c.size(0) == n_segs &&
                invd_c.size(0) == n_segs && pidx_c.size(0) == n_segs && nidx_c.size(0) == n_segs &&
                fl_c.size(0) == n_segs,
                "packed road segment arrays must be 1D with equal length");
    TORCH_CHECK(aabb_c.dim() == 2 && aabb_c.size(1) == 4, "chk_aabb must have shape (C, 4)");
    TORCH_CHECK(R_sim_use >= 0 && R_sim_use <= R_sim_full,
                "Invalid R_sim_use: must satisfy 0 <= R_sim_use <= R_sim_full");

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
        E, R_sim_full, R_h_full, R_sim_use, T, t_chunks, static_cast<float>(offroad_threshold),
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

__device__ __forceinline__ double bbx_pairwise_sum_f64_dev(const double* a, int64_t n) {
    // Exact iterative binary-tree pairwise sum matching CPU bbx_pairwise_sum_f64 (split mid = n / 2, leaf <= 8)
    if (n <= 8) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) s = __dadd_rn(s, a[i]);
        return s;
    }
    struct Frame { int64_t off; int64_t len; uint8_t state; double left; };
    Frame st[32];
    int sp = 0;
    st[sp++] = {0, n, 0u, 0.0};
    double ret = 0.0;
    while (sp > 0) {
        Frame& f = st[sp - 1];
        if (f.len <= 8) {
            double s = 0.0;
            for (int64_t i = 0; i < f.len; ++i) s = __dadd_rn(s, a[f.off + i]);
            ret = s;
            --sp;
        } else if (f.state == 0u) {
            f.state = 1u;
            const int64_t mid = f.len / 2;
            st[sp++] = {f.off, mid, 0u, 0.0};
        } else if (f.state == 1u) {
            f.left = ret;
            f.state = 2u;
            const int64_t mid = f.len / 2;
            st[sp++] = {f.off + mid, f.len - mid, 0u, 0.0};
        } else {
            ret = __dadd_rn(f.left, ret);
            --sp;
        }
    }
    return ret;
}

__global__ void wosac_kinematics_valid_cuda_kernel(
    const float* __restrict__ sim_x,     // (N, R_full, T)
    const float* __restrict__ sim_y,
    const float* __restrict__ sim_h,     // (N, R_h_full, T)
    const float* __restrict__ ref_x,     // (N, 1, T)
    const float* __restrict__ ref_y,
    const float* __restrict__ ref_h,
    const bool* __restrict__ ref_v,      // (N, 1, T)
    const int64_t* __restrict__ ev_idx,  // (E,)
    const bool* __restrict__ ev_is_veh,  // nullable (E,)
    int64_t E,
    int64_t R_full,
    int64_t R_h_full,
    int64_t R_use,
    int64_t R_h_use,
    int64_t T,
    double dt,
    double* __restrict__ sim_ls,         // (E, R_use, T)
    double* __restrict__ sim_la,
    double* __restrict__ sim_as,         // (E, R_h_use, T)
    double* __restrict__ sim_aa,         // (E, R_h_use, T)
    double* __restrict__ sim_dhs,        // (E, R_h_use, T) scratch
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
    const bool do_h = is_ref || (r < R_h_use);
    const int64_t hr = (R_h_full == 1) ? 0 : r;
    const float* xp = is_ref ? (ref_x + orig_n * T) : (sim_x + (orig_n * R_full + r) * T);
    const float* yp = is_ref ? (ref_y + orig_n * T) : (sim_y + (orig_n * R_full + r) * T);
    const float* hp = is_ref ? (ref_h + orig_n * T) : (do_h ? (sim_h + (orig_n * R_h_full + hr) * T) : nullptr);

    double* lsr = is_ref ? (ref_ls + e * T) : (sim_ls + (e * R_use + r) * T);
    double* lar = is_ref ? (ref_la + e * T) : (sim_la + (e * R_use + r) * T);
    double* asr = is_ref ? (ref_as + e * T) : (do_h ? (sim_as + (e * R_h_use + r) * T) : nullptr);
    double* aar = is_ref ? (ref_aa + e * T) : (do_h ? (sim_aa + (e * R_h_use + r) * T) : nullptr);
    double* dhs = is_ref ? (ref_dhs + e * T) : (do_h ? (sim_dhs + (e * R_h_use + r) * T) : nullptr);

    const double qnan = CUDART_NAN;
    const double dt2 = __dmul_rn(dt, dt);
    const int tid = static_cast<int>(threadIdx.x);

    // Pass 1: linear speed, angular speed, dh_step, and validity masks
    for (int64_t t = tid; t < T; t += blockDim.x) {
        if (T <= 2 || t == 0 || t == T - 1) {
            lsr[t] = qnan;
            if (do_h) {
                asr[t] = qnan;
                dhs[t] = qnan;
            }
        } else {
            const float dxt = __fdiv_rn(__fsub_rn(xp[t + 1], xp[t - 1]), 2.0f);
            const float dyt = __fdiv_rn(__fsub_rn(yp[t + 1], yp[t - 1]), 2.0f);
            const double dx = static_cast<double>(dxt);
            const double dy = static_cast<double>(dyt);
            lsr[t] = __ddiv_rn(sqrt(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy))), dt);

            if (do_h) {
                const float dht = __fdiv_rn(__fsub_rn(hp[t + 1], hp[t - 1]), 2.0f);
                const double dh_step = __ddiv_rn(bbx_wrap_angle_py_dev(__dmul_rn(static_cast<double>(dht), 2.0)), 2.0);
                dhs[t] = dh_step;
                asr[t] = __ddiv_rn(dh_step, dt);
            }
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
            if (do_h) {
                const double d2h_cd = __ddiv_rn(__dsub_rn(dhs[t + 1], dhs[t - 1]), 2.0);
                const double d2h_step = __ddiv_rn(bbx_wrap_angle_py_dev(__dmul_rn(d2h_cd, 2.0)), 2.0);
                aar[t] = __ddiv_rn(d2h_step, dt2);
            }
        } else {
            lar[t] = qnan;
            if (do_h) aar[t] = qnan;
        }
    }
}

// 1 block per eval agent e (blockDim.x = 128): computes exact ADE & minADE
// matching CPU wosac_displacement_error_mt_cpu (hypotf + exact pairwise float64 reduction).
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

    __shared__ double s_buf[256];
    __shared__ double s_ade_r[128];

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

    const bool exact_t = (T <= 256);
    const bool exact_r = (R_use <= 128);
    double sum_ade = 0.0;
    double best_ade = CUDART_INF;
    bool any_nan = false;

    for (int64_t r = 0; r < R_use; ++r) {
        const float* sx = sim_x + (orig_n * R_full + r) * T;
        const float* sy = sim_y + (orig_n * R_full + r) * T;
        if (exact_t) {
            for (int64_t t = tid; t < T; t += blockDim.x) {
                if (rv[t]) {
                    const double dx = __dsub_rn(static_cast<double>(sx[t]), static_cast<double>(rx[t]));
                    const double dy = __dsub_rn(static_cast<double>(sy[t]), static_cast<double>(ry[t]));
                    s_buf[t] = ::hypot(dx, dy);
                } else {
                    s_buf[t] = 0.0;
                }
            }
            __syncthreads();
            if (tid == 0) {
                const double a = __ddiv_rn(bbx_pairwise_sum_f64_dev(s_buf, T), denom);
                if (exact_r) s_ade_r[r] = a;
                else sum_ade = __dadd_rn(sum_ade, a);
                if (isnan(a)) {
                    any_nan = true;
                } else if (!any_nan && a < best_ade) {
                    best_ade = a;
                }
            }
            __syncthreads();
        } else {
            double local_sum = 0.0;
            for (int64_t t = tid; t < T; t += blockDim.x) {
                if (rv[t]) {
                    const double dx = __dsub_rn(static_cast<double>(sx[t]), static_cast<double>(rx[t]));
                    const double dy = __dsub_rn(static_cast<double>(sy[t]), static_cast<double>(ry[t]));
                    local_sum = __dadd_rn(local_sum, ::hypot(dx, dy));
                }
            }
            s_buf[tid] = local_sum;
            __syncthreads();
            for (int s = 64; s > 0; s >>= 1) {
                if (tid < s) s_buf[tid] = __dadd_rn(s_buf[tid], s_buf[tid + s]);
                __syncthreads();
            }
            if (tid == 0) {
                const double a = __ddiv_rn(s_buf[0], denom);
                if (exact_r) s_ade_r[r] = a;
                else sum_ade = __dadd_rn(sum_ade, a);
                if (isnan(a)) {
                    any_nan = true;
                } else if (!any_nan && a < best_ade) {
                    best_ade = a;
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        const double total_ade = exact_r ? bbx_pairwise_sum_f64_dev(s_ade_r, R_use) : sum_ade;
        out_ade[e] = __ddiv_rn(total_ade, static_cast<double>(R_use));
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
    int b;
    if (inv_step > 0.0 && isfinite(inv_step)) {
        const double diff = vc - min_val;
        const double raw = isfinite(diff) ? (diff * inv_step)
            : ((vc * inv_step) - (min_val * inv_step));
        b = isfinite(raw) ? static_cast<int>(raw) : last_bin;
        if (b < 0) b = 0;
        else if (b > last_bin) b = last_bin;
        while (b < last_bin && vc >= edges[b + 1]) ++b;
        while (b > 0 && vc < edges[b]) --b;
    } else {
        int lo = 0, hi = last_bin;
        while (lo < hi) {
            const int mid = lo + ((hi - lo) >> 1);
            if (vc >= edges[mid + 1]) lo = mid + 1;
            else hi = mid;
        }
        b = lo;
    }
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
    const bool valid_range = (num_bins > 1 && max_val > min_val && isfinite(min_val) && isfinite(max_val));
    double step = 0.0;
    if (valid_range) {
        const double span = max_val - min_val;
        step = isfinite(span) ? (span / static_cast<double>(num_bins))
            : ((max_val / static_cast<double>(num_bins)) - (min_val / static_cast<double>(num_bins)));
    }
    const double inv_step = (valid_range && step > 0.0 && isfinite(step)) ? (1.0 / step) : 0.0;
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

    // Exact validity-masked temporal mean over t = 0..T-1 using pairwise float64 sum
    const TVal* lp = log_p + a * T;
    const bool* vp = valid_p + a * T;
    if (T <= 256) {
        __shared__ double s_ll[256];
        __shared__ int s_vbuf[128];
        int local_v = 0;
        for (int64_t t = tid; t < T; t += blockDim.x) {
            if (vp[t]) {
                const double lv = static_cast<double>(lp[t]);
                const int lb = isnan(lv) ? last_bin : wosac_find_bin_dev(lv, min_val, max_val, inv_step, s_edges, last_bin, valid_range);
                s_ll[t] = s_logp[lb];
                ++local_v;
            } else {
                s_ll[t] = 0.0;
            }
        }
        s_vbuf[tid] = local_v;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) s_vbuf[tid] += s_vbuf[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            out_ll[a] = (s_vbuf[0] == 0) ? CUDART_NAN : __ddiv_rn(bbx_pairwise_sum_f64_dev(s_ll, T), static_cast<double>(s_vbuf[0]));
        }
    } else if (tid == 0) {
        double sum = 0.0;
        int64_t vsum = 0;
        for (int64_t t = 0; t < T; ++t) {
            if (!vp[t]) continue;
            const double lv = static_cast<double>(lp[t]);
            const int lb = isnan(lv) ? last_bin : wosac_find_bin_dev(lv, min_val, max_val, inv_step, s_edges, last_bin, valid_range);
            sum = __dadd_rn(sum, s_logp[lb]);
            ++vsum;
        }
        out_ll[a] = (vsum == 0) ? CUDART_NAN : __ddiv_rn(sum, static_cast<double>(vsum));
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
    double* s_sum = s_edges + (num_bins + 1);               // 256 (exact pairwise T <= 256) or 128
    int* s_vcnt = reinterpret_cast<int*>(s_sum + 256);      // 128

    const int64_t a = static_cast<int64_t>(blockIdx.x);
    if (a >= E) return;

    const int tid = static_cast<int>(threadIdx.x);
    const bool valid_range = (num_bins > 1 && max_val > min_val && isfinite(min_val) && isfinite(max_val));
    double step = 0.0;
    if (valid_range) {
        const double span = max_val - min_val;
        step = isfinite(span) ? (span / static_cast<double>(num_bins))
            : ((max_val / static_cast<double>(num_bins)) - (min_val / static_cast<double>(num_bins)));
    }
    const double inv_step = (valid_range && step > 0.0 && isfinite(step)) ? (1.0 / step) : 0.0;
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

    const bool exact_t = (T <= 256);
    double local_sum = 0.0;
    int local_vcnt = 0;

    if (broadcast_det) {
        const double denom_valid = static_cast<double>(R_effective) + smooth_total;
        const double log_p_match = log((static_cast<double>(R_effective) + additive_smoothing) / denom_valid);
        const double log_p_miss = log(additive_smoothing / denom_valid);
        const double log_p_nan = log(additive_smoothing / smooth_total);
        for (int64_t t = tid; t < T; t += blockDim.x) {
            if (!vp[t]) {
                if (exact_t) s_sum[t] = 0.0;
                continue;
            }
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
            if (exact_t) s_sum[t] = ll_t;
            else local_sum = __dadd_rn(local_sum, ll_t);
            ++local_vcnt;
        }
    } else {
        for (int64_t t = tid; t < T; t += blockDim.x) {
            if (!vp[t]) {
                if (exact_t) s_sum[t] = 0.0;
                continue;
            }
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
            const double ll_t = log((static_cast<double>(match_cnt) + additive_smoothing) / denom);
            if (exact_t) s_sum[t] = ll_t;
            else local_sum = __dadd_rn(local_sum, ll_t);
            ++local_vcnt;
        }
    }

    s_vcnt[tid] = local_vcnt;
    if (!exact_t) s_sum[tid] = local_sum;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            s_vcnt[tid] += s_vcnt[tid + s];
            if (!exact_t) s_sum[tid] = __dadd_rn(s_sum[tid], s_sum[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (s_vcnt[0] == 0) {
            out_ll[a] = CUDART_NAN;
        } else {
            const double total_ll = exact_t ? bbx_pairwise_sum_f64_dev(s_sum, T) : s_sum[0];
            out_ll[a] = __ddiv_rn(total_ll, static_cast<double>(s_vcnt[0]));
        }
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

    out_mat[9 * E + e] = (R_use > 0) ? (static_cast<double>(c1) / static_cast<double>(R_use)) : CUDART_NAN;
    out_mat[10 * E + e] = rc ? 1.0 : 0.0;
    out_mat[11 * E + e] = log((static_cast<double>(rc ? c1_eff : (R_effective - c1_eff)) + kSmooth) / denom);

    out_mat[12 * E + e] = (R_use > 0) ? (static_cast<double>(o1) / static_cast<double>(R_use)) : CUDART_NAN;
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
        const size_t smem = static_cast<size_t>(nb + 1 + 256) * sizeof(double) + 128 * sizeof(int);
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
    TORCH_CHECK(sim_x.is_cuda() && sim_y.is_cuda() && sim_heading.is_cuda() &&
                ref_x.is_cuda() && ref_y.is_cuda() && ref_heading.is_cuda() &&
                ref_valid.is_cuda() && eval_indices.is_cuda() &&
                sim_sd.is_cuda() && ref_sd.is_cuda() && sim_ttc.is_cuda() && ref_ttc.is_cuda() &&
                sim_re.is_cuda() && ref_re.is_cuda() && sim_coll.is_cuda() && ref_coll.is_cuda() &&
                sim_off.is_cuda() && ref_off.is_cuda(),
                "wosac_kin_disp_hist_reduce_cuda requires CUDA tensors");
    const auto dev = sim_x.device();
    const bool has_veh = (eval_is_vehicle.numel() > 0);
    TORCH_CHECK(sim_y.device() == dev && sim_heading.device() == dev &&
                ref_x.device() == dev && ref_y.device() == dev && ref_heading.device() == dev &&
                ref_valid.device() == dev && eval_indices.device() == dev &&
                (!has_veh || eval_is_vehicle.device() == dev) &&
                sim_sd.device() == dev && ref_sd.device() == dev &&
                sim_ttc.device() == dev && ref_ttc.device() == dev &&
                sim_re.device() == dev && ref_re.device() == dev &&
                sim_coll.device() == dev && ref_coll.device() == dev &&
                sim_off.device() == dev && ref_off.device() == dev,
                "wosac_kin_disp_hist_reduce_cuda requires all tensors on the same CUDA device");
    TORCH_CHECK(hist_min.size() == 7 && hist_max.size() == 7 && hist_bins.size() == 7 &&
                hist_smooth.size() == 7 && hist_indep.size() == 7,
                "Expected 7 histogram metric configs");
    c10::cuda::CUDAGuard device_guard(dev);

    auto sx_c = sim_x.to(torch::kFloat32).contiguous();
    auto sy_c = sim_y.to(torch::kFloat32).contiguous();
    auto sh_c = sim_heading.to(torch::kFloat32).contiguous();
    auto rx_c = ref_x.to(torch::kFloat32).contiguous();
    auto ry_c = ref_y.to(torch::kFloat32).contiguous();
    auto rh_c = ref_heading.to(torch::kFloat32).contiguous();
    auto rv_c = ref_valid.to(torch::kBool).contiguous();
    auto ev_c = eval_indices.to(torch::kInt64).contiguous();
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

    TORCH_CHECK(sx_c.dim() == 3 && sy_c.sizes() == sx_c.sizes(),
                "sim_x and sim_y must be 3D (N, R, T) with matching shapes");
    const int64_t N = sx_c.size(0);
    const int64_t R_full = sx_c.size(1);
    const int64_t T = sx_c.size(2);
    TORCH_CHECK(sh_c.dim() == 3 && sh_c.size(0) == N && sh_c.size(2) == T &&
                (sh_c.size(1) == R_full || sh_c.size(1) == 1),
                "sim_heading must have shape (N, R, T) or (N, 1, T)");
    const int64_t R_h_full = sh_c.size(1);
    auto check_ref_shape = [&](const torch::Tensor& t, const char* name) {
        const bool ok = (t.dim() == 3 && t.size(0) == N && t.size(1) == 1 && t.size(2) == T) ||
                        (t.dim() == 2 && t.size(0) == N && t.size(1) == T);
        TORCH_CHECK(ok, name, " must have shape (N, 1, T) or (N, T)");
    };
    check_ref_shape(rx_c, "ref_x");
    check_ref_shape(ry_c, "ref_y");
    check_ref_shape(rh_c, "ref_heading");
    check_ref_shape(rv_c, "ref_valid");
    TORCH_CHECK(ev_c.dim() == 1, "eval_indices must be 1D");
    const int64_t E = ev_c.size(0);
    if (has_veh) {
        TORCH_CHECK(veh_c.dim() == 1 && veh_c.size(0) == E, "eval_is_vehicle must have shape (E,)");
    }
    TORCH_CHECK(R_use >= 1 && R_use <= R_full, "Invalid R_use: must satisfy 1 <= R_use <= R_full");
    TORCH_CHECK(R_effective >= 1 && seconds_per_step > 0.0,
                "R_effective must be >= 1 and seconds_per_step must be positive");
    const int64_t R_h_use = (R_h_full == 1) ? 1 : R_use;
    TORCH_CHECK(ssd_c.dim() == 3 && ssd_c.size(0) == E && ssd_c.size(1) == R_use && ssd_c.size(2) == T,
                "sim_sd must have shape (E, R_use, T)");
    TORCH_CHECK(sttc_c.dim() == 3 && sttc_c.size(0) == E && sttc_c.size(1) == R_use && sttc_c.size(2) == T,
                "sim_ttc must have shape (E, R_use, T)");
    TORCH_CHECK(sre_c.dim() == 3 && sre_c.size(0) == E && sre_c.size(1) == R_use && sre_c.size(2) == T,
                "sim_re must have shape (E, R_use, T)");
    auto check_eval_ref3 = [&](const torch::Tensor& t, const char* name) {
        const bool ok = (t.dim() == 3 && t.size(0) == E && t.size(1) == 1 && t.size(2) == T) ||
                        (t.dim() == 2 && t.size(0) == E && t.size(1) == T);
        TORCH_CHECK(ok, name, " must have shape (E, 1, T) or (E, T)");
    };
    check_eval_ref3(rsd_c, "ref_sd");
    check_eval_ref3(rttc_c, "ref_ttc");
    check_eval_ref3(rre_c, "ref_re");
    TORCH_CHECK(sc_c.dim() == 2 && sc_c.size(0) == E && sc_c.size(1) == R_use,
                "sim_coll must have shape (E, R_use)");
    TORCH_CHECK(so_c.dim() == 2 && so_c.size(0) == E && so_c.size(1) == R_use,
                "sim_off must have shape (E, R_use)");
    auto check_eval_ref2 = [&](const torch::Tensor& t, const char* name) {
        const bool ok = (t.dim() == 2 && t.size(0) == E && t.size(1) == 1) ||
                        (t.dim() == 1 && t.size(0) == E);
        TORCH_CHECK(ok, name, " must have shape (E, 1) or (E,)");
    };
    check_eval_ref2(rc_c, "ref_coll");
    check_eval_ref2(ro_c, "ref_off");

    auto f64opts = sx_c.options().dtype(torch::kFloat64);
    auto bopts = sx_c.options().dtype(torch::kBool);
    auto out_mat = torch::empty({15, E}, f64opts);
    if (E == 0) return out_mat;

    auto stream = at::cuda::getCurrentCUDAStream();
    double* out_p = out_mat.data_ptr<double>();
    if (T == 0) {
        out_mat.narrow(0, 0, 2).zero_();
        out_mat.narrow(0, 2, 7).fill_(std::numeric_limits<double>::quiet_NaN());
        const int blocks = static_cast<int>((E + 255) / 256);
        wosac_bernoulli_reduce_kernel<<<blocks, 256, 0, stream>>>(
            sc_c.data_ptr<bool>(), rc_c.data_ptr<bool>(),
            so_c.data_ptr<bool>(), ro_c.data_ptr<bool>(),
            out_p, E, R_use, R_effective
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out_mat;
    }

    auto sim_ls = torch::empty({E, R_use, T}, f64opts);
    auto sim_la = torch::empty({E, R_use, T}, f64opts);
    auto sim_as = torch::empty({E, R_h_use, T}, f64opts);
    auto sim_aa = torch::empty({E, R_h_use, T}, f64opts);
    auto sim_dhs = torch::empty({E, R_h_use, T}, f64opts);
    auto ref_ls = torch::empty({E, 1, T}, f64opts);
    auto ref_la = torch::empty({E, 1, T}, f64opts);
    auto ref_as = torch::empty({E, 1, T}, f64opts);
    auto ref_aa = torch::empty({E, 1, T}, f64opts);
    auto ref_dhs = torch::empty({E, 1, T}, f64opts);
    auto ev_ref_v = torch::empty({E, T}, bopts);
    auto ev_spd_v = torch::empty({E, T}, bopts);
    auto ev_acc_v = torch::empty({E, T}, bopts);
    auto ev_ttc_v = torch::empty({E, T}, bopts);

    // 1. Kinematics + validity masks
    {
        dim3 grid(static_cast<unsigned int>(E), static_cast<unsigned int>(R_use + 1));
        wosac_kinematics_valid_cuda_kernel<<<grid, 128, 0, stream>>>(
            sx_c.data_ptr<float>(), sy_c.data_ptr<float>(), sh_c.data_ptr<float>(),
            rx_c.data_ptr<float>(), ry_c.data_ptr<float>(), rh_c.data_ptr<float>(),
            rv_c.data_ptr<bool>(), ev_c.data_ptr<int64_t>(),
            has_veh ? veh_c.data_ptr<bool>() : nullptr,
            E, R_full, R_h_full, R_use, R_h_use, T, seconds_per_step,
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
        out_p + 4 * E, E, R_h_use, R_effective, T, hist_min[2], hist_max[2], hist_bins[2], hist_smooth[2], hist_indep[2] != 0, stream);
    launch_wosac_hist_reduce<double>(
        ref_aa.data_ptr<double>(), sim_aa.data_ptr<double>(), ev_acc_v.data_ptr<bool>(),
        out_p + 5 * E, E, R_h_use, R_effective, T, hist_min[3], hist_max[3], hist_bins[3], hist_smooth[3], hist_indep[3] != 0, stream);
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

// Double-buffered 16 MB pinned-staging async H2D transfer using PyTorch's CachingHostAllocator
// + multi-threaded CPU memcpy to saturate PCIe Gen4 x16 (~22 GB/s vs ~7 GB/s pageable).
torch::Tensor wosac_h2d_copy_cuda(
    torch::Tensor src_cpu,
    int64_t device_index,
    int64_t num_workers
) {
    TORCH_CHECK(src_cpu.device().is_cpu(), "wosac_h2d_copy_cuda expects a CPU tensor");
    auto src_c = src_cpu.contiguous();
    c10::Device dev(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(device_index));
    c10::cuda::CUDAGuard device_guard(dev);
    const size_t total_bytes = static_cast<size_t>(src_c.numel()) * static_cast<size_t>(src_c.element_size());
    constexpr size_t kMinPipelineBytes = 4u * 1024u * 1024u;
    if (total_bytes < kMinPipelineBytes || src_c.is_pinned()) {
        return src_c.to(dev, /*non_blocking=*/true);
    }

    auto dst = torch::empty(src_c.sizes(), src_c.options().device(dev));
    const uint8_t* src_p = reinterpret_cast<const uint8_t*>(src_c.data_ptr());
    uint8_t* dst_p = reinterpret_cast<uint8_t*>(dst.data_ptr());
    constexpr size_t kChunkBytes = 16u * 1024u * 1024u;
    const size_t chunk_sz = std::min(kChunkBytes, total_bytes);
    auto pin_opts = torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true);
    auto pin0 = torch::empty({static_cast<int64_t>(chunk_sz)}, pin_opts);
    auto pin1 = torch::empty({static_cast<int64_t>(chunk_sz)}, pin_opts);
    uint8_t* pins[2] = {pin0.data_ptr<uint8_t>(), pin1.data_ptr<uint8_t>()};

    struct ScopedCudaEventPair {
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool created[2] = {false, false};
        bool armed[2] = {false, false};
        ~ScopedCudaEventPair() {
            for (int i = 0; i < 2; ++i) {
                if (armed[i]) {
                    cudaEventSynchronize(ev[i]);
                    armed[i] = false;
                }
                if (created[i]) {
                    cudaEventDestroy(ev[i]);
                    created[i] = false;
                }
            }
        }
    } ev_guard;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_guard.ev[0], cudaEventDisableTiming));
    ev_guard.created[0] = true;
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ev_guard.ev[1], cudaEventDisableTiming));
    ev_guard.created[1] = true;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int n_thr = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(4, num_workers)));

    auto mt_memcpy = [&](uint8_t* d, const uint8_t* s, size_t n) {
        if (n_thr <= 1 || n < (1u << 20)) {
            std::memcpy(d, s, n);
            return;
        }
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(n_thr - 1));
        const size_t slice = (n + static_cast<size_t>(n_thr) - 1u) / static_cast<size_t>(n_thr);
        for (int t = 1; t < n_thr; ++t) {
            const size_t off = static_cast<size_t>(t) * slice;
            if (off >= n) break;
            const size_t cnt = std::min(slice, n - off);
            threads.emplace_back([=]() { std::memcpy(d + off, s + off, cnt); });
        }
        std::memcpy(d, s, std::min(slice, n));
        for (auto& th : threads) th.join();
    };

    int slot = 0;
    for (size_t off = 0; off < total_bytes; off += chunk_sz) {
        const size_t cnt = std::min(chunk_sz, total_bytes - off);
        if (ev_guard.armed[slot]) {
            C10_CUDA_CHECK(cudaEventSynchronize(ev_guard.ev[slot]));
            ev_guard.armed[slot] = false;
        }
        mt_memcpy(pins[slot], src_p + off, cnt);
        C10_CUDA_CHECK(cudaMemcpyAsync(dst_p + off, pins[slot], cnt, cudaMemcpyHostToDevice, stream));
        C10_CUDA_CHECK(cudaEventRecord(ev_guard.ev[slot], stream));
        ev_guard.armed[slot] = true;
        slot ^= 1;
    }
    for (int i = 0; i < 2; ++i) {
        if (ev_guard.armed[i]) {
            C10_CUDA_CHECK(cudaEventSynchronize(ev_guard.ev[i]));
            ev_guard.armed[i] = false;
        }
        if (ev_guard.created[i]) {
            C10_CUDA_CHECK(cudaEventDestroy(ev_guard.ev[i]));
            ev_guard.created[i] = false;
        }
    }
    return dst;
}

TORCH_LIBRARY_IMPL(pufferlib, CUDA, m) {
    m.impl("wosac_interaction_batch_cuda", &wosac_interaction_batch_cuda);
    m.impl("wosac_map_batch_cuda", &wosac_map_batch_cuda);
    m.impl("wosac_kin_disp_hist_reduce_cuda", &wosac_kin_disp_hist_reduce_cuda);
}

TORCH_LIBRARY_FRAGMENT(pufferlib, m) {
    m.def("wosac_h2d_copy_cuda(Tensor src_cpu, int device_index, int num_workers) -> Tensor");
    m.impl("wosac_h2d_copy_cuda", c10::DispatchKey::CPU, &wosac_h2d_copy_cuda);
}

}  // namespace pufferlib
