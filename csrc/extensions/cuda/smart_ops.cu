/*
 * Fused C++20 / CUDA kernels for BehaviorBenchX SMART prediction pipeline.
 *
 * Implements algo_exact drop-in GPU acceleration for:
 *   1. radius_2d_cuda: 2-pass exact FMA radius / radius_graph search (zero dense N*M buffer).
 *   2. radius_2d_csr_rel_feat_cuda & temporal_csr_rel_feat_cuda: fused 2-pass CSR + relative
 *      geometry edge-feature kernels (eliminating redundant sort/index_select/nonzero chains).
 *   3. fourier_embed_eval_cuda: single-dispatch fused FourierEmbedding eval with cuBLAS
 *      strided-batched GEMM and warp-shuffle LayerNorm.
 *   4. build_csr_cuda: sorts edges by dst into CSR (dst_ptr, src_sorted, edge_perm).
 *   5. csr_graph_attn_warp_kernel: Flash-style warp online-softmax sparse graph attention.
 *   6. smart_attn_layer_eval / smart_decoder_step_eval / smart_decoder_full_eval:
 *      direct cuBLAS GEMMs + fused warp-shuffle LN/residual/bias/ReLU/gate kernels on a
 *      single reusable GPU workspace (zero per-layer ATen dispatch/allocation overhead).
 */

#include <ATen/ATen.h>
#include <ATen/cuda/CUDABlas.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <vector>

namespace pufferlib {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

__device__ __forceinline__ float wrap_angle_f32(float angle) {
    float w = fmodf(angle + kPi, kTwoPi);
    if (w < 0.0f) {
        w += kTwoPi;
        if (w == kTwoPi) w = 0.0f;
    }
    float res = w - kPi;
    if (res >= kPi) res = -kPi;
    return res;
}

__device__ __forceinline__ float bbx_relu_f32(float v) {
    return (!(v <= 0.0f)) ? v : 0.0f;
}

__device__ __forceinline__ float bbx_max_nan_prop_f32(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (a >= b) ? a : b;
}

__device__ __forceinline__ bool bbx_argmax_better_f32(
    float cand_v, int64_t cand_i, float cur_v, int64_t cur_i
) {
    const bool cn = isnan(cand_v);
    const bool bn = isnan(cur_v);
    if (cn || bn) {
        if (cn && !bn) return true;
        if (!cn && bn) return false;
        return cand_i < cur_i;
    }
    return (cand_v > cur_v) || (cand_v == cur_v && cand_i < cur_i);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

__device__ __forceinline__ float subwarp16_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 8, 16);
    val += __shfl_xor_sync(0xffffffff, val, 4, 16);
    val += __shfl_xor_sync(0xffffffff, val, 2, 16);
    val += __shfl_xor_sync(0xffffffff, val, 1, 16);
    return val;
}

__device__ __forceinline__ float subwarp16_reduce_sum_masked(float val, unsigned mask) {
    val += __shfl_xor_sync(mask, val, 8, 16);
    val += __shfl_xor_sync(mask, val, 4, 16);
    val += __shfl_xor_sync(mask, val, 2, 16);
    val += __shfl_xor_sync(mask, val, 1, 16);
    return val;
}

__device__ __forceinline__ float subwarp8_reduce_sum_masked(float val, unsigned mask) {
    val += __shfl_xor_sync(mask, val, 4, 8);
    val += __shfl_xor_sync(mask, val, 2, 8);
    val += __shfl_xor_sync(mask, val, 1, 8);
    return val;
}

inline torch::Tensor ensure_f32_contig(const torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat32 && t.is_contiguous()) return t;
    return t.to(torch::kFloat32).contiguous();
}

inline torch::Tensor ensure_i64_contig(const torch::Tensor& t) {
    if (t.scalar_type() == torch::kInt64 && t.is_contiguous()) return t;
    return t.to(torch::kInt64).contiguous();
}

inline void check_cublas(cublasStatus_t status, const char* msg) {
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, msg, " (cublasStatus=", static_cast<int>(status), ")");
}

// Row-major Y(M, N) = alpha * X(M, K) @ W(K, N) + beta * Y(M, N)
inline void cublas_gemm_nn_beta(
    cublasHandle_t handle,
    int64_t M,
    int64_t N,
    int64_t K,
    const float* X,
    const float* W,
    float* Y,
    float beta
) {
    if (M == 0 || N == 0 || K == 0) return;
    const float alpha = 1.0f;
    check_cublas(
        cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            static_cast<int>(N),
            static_cast<int>(M),
            static_cast<int>(K),
            &alpha,
            W,
            static_cast<int>(N),
            X,
            static_cast<int>(K),
            &beta,
            Y,
            static_cast<int>(N)
        ),
        "cublasSgemm (NN) failed"
    );
}

// Row-major Y(M, N) = X(M, K) @ W(N, K)^T
inline void cublas_gemm_nt(
    cublasHandle_t handle,
    int64_t M,
    int64_t N,
    int64_t K,
    const float* X,
    const float* W,
    float* Y
) {
    if (M == 0 || N == 0 || K == 0) return;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(
        cublasSgemm(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            static_cast<int>(N),
            static_cast<int>(M),
            static_cast<int>(K),
            &alpha,
            W,
            static_cast<int>(K),
            X,
            static_cast<int>(K),
            &beta,
            Y,
            static_cast<int>(N)
        ),
        "cublasSgemm (NT) failed"
    );
}

// Row-major batched C(B, M, N) = A(B, M, K) @ Bmat(B, K, N)
inline void cublas_bmm_nn(
    cublasHandle_t handle,
    int64_t B,
    int64_t M,
    int64_t N,
    int64_t K,
    const float* A,
    const float* Bmat,
    float* C
) {
    if (B == 0 || M == 0 || N == 0 || K == 0) return;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    check_cublas(
        cublasSgemmStridedBatched(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            static_cast<int>(N),
            static_cast<int>(M),
            static_cast<int>(K),
            &alpha,
            Bmat,
            static_cast<int>(N),
            K * N,
            A,
            static_cast<int>(K),
            M * K,
            &beta,
            C,
            static_cast<int>(N),
            M * N,
            static_cast<int>(B)
        ),
        "cublasSgemmStridedBatched (NN) failed"
    );
}

// ============================================================================
// Fused FP32 Shared-Memory NT GEMM + Bias + Optional ReLU + Optional KV Write
// for K == 64 and N % 32 == 0.
// Eliminates CUDA 13.x cuBLAS ampere_sgemm_64x64_tn heuristic cliff (~80us -> ~2.5us
// at M=129..239, N=256) AND fuses away separate bias/ReLU & KV cache copy launches!
// ============================================================================
template <bool DO_RELU, bool WRITE_KV, bool FUSE_LN = false>
__global__ void gemm_nt_k64_bias_kernel(
    const float* __restrict__ X,       // (M, 64) 16B aligned
    const float* __restrict__ W,       // (N, 64) 16B aligned
    const float* __restrict__ bias,    // (N,) nullable
    float* __restrict__ Y,             // (M, N)
    float* __restrict__ kv_cache,      // optional (M, kv_agent_stride)
    int64_t kv_agent_stride,
    int64_t kv_q_off,
    int kv_col_lo,
    int kv_col_hi,
    int64_t M,
    int N,
    const float* __restrict__ ln_g = nullptr,
    const float* __restrict__ ln_b = nullptr,
    float ln_eps = 1e-5f
) {
    __shared__ float sX[16][64];
    __shared__ float sW[32][65];  // +1 pad eliminates 32-way bank conflicts on sW[tx][k]

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..3
    const int tid = (ty << 5) + tx;  // 0..127
    const int n0 = static_cast<int>(blockIdx.x) << 5;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) << 4;
    const int r0 = ty << 2;

    if constexpr (FUSE_LN) {
        const float g_lo = ln_g[tx], g_hi = ln_g[tx + 32];
        const float b_lo = ln_b[tx], b_hi = ln_b[tx + 32];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int64_t m = m0 + r0 + i;
            if (m < M) {
                const float* __restrict__ xrow = X + m * 64;
                const float v_lo = xrow[tx];
                const float v_hi = xrow[tx + 32];
                const float mean = warp_reduce_sum(v_lo + v_hi) * (1.0f / 64.0f);
                const float d_lo = v_lo - mean;
                const float d_hi = v_hi - mean;
                const float inv = rsqrtf(warp_reduce_sum(d_lo * d_lo + d_hi * d_hi) * (1.0f / 64.0f) + ln_eps);
                sX[r0 + i][tx] = fmaf(d_lo * inv, g_lo, b_lo);
                sX[r0 + i][tx + 32] = fmaf(d_hi * inv, g_hi, b_hi);
            } else {
                sX[r0 + i][tx] = 0.0f;
                sX[r0 + i][tx + 32] = 0.0f;
            }
        }
    } else {
        // Load sX[16][64] (256 float4s, 2 per thread)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + (j << 7);
            const int r = idx >> 4;       // 0..15
            const int c4 = idx & 15;      // 0..15
            const int64_t m = m0 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < M) {
                v = reinterpret_cast<const float4*>(X + m * 64)[c4];
            }
            reinterpret_cast<float4*>(&sX[r][0])[c4] = v;
        }
    }

    // Load sW[32][64] (512 float4s, 4 per thread; N is a multiple of 32)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + (j << 7);
        const int r = idx >> 4;       // 0..31
        const int c4 = idx & 15;      // 0..15
        const float4 wv = reinterpret_cast<const float4*>(W + static_cast<int64_t>(n0 + r) * 64)[c4];
        const int c = c4 << 2;
        sW[r][c + 0] = wv.x;
        sW[r][c + 1] = wv.y;
        sW[r][c + 2] = wv.z;
        sW[r][c + 3] = wv.w;
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 64; ++k) {
        const float wv = sW[tx][k];
        acc0 = fmaf(sX[r0 + 0][k], wv, acc0);
        acc1 = fmaf(sX[r0 + 1][k], wv, acc1);
        acc2 = fmaf(sX[r0 + 2][k], wv, acc2);
        acc3 = fmaf(sX[r0 + 3][k], wv, acc3);
    }

    const int n = n0 + tx;
    const float bv = (bias != nullptr) ? bias[n] : 0.0f;
    float vals[4] = {acc0 + bv, acc1 + bv, acc2 + bv, acc3 + bv};
    if constexpr (DO_RELU) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) vals[i] = bbx_relu_f32(vals[i]);
    }
    const bool do_kv = WRITE_KV && (n >= kv_col_lo) && (n < kv_col_hi);
    const int64_t kv_col_off = kv_q_off + (n - kv_col_lo);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            Y[m * N + n] = vals[i];
            if (do_kv) {
                kv_cache[m * kv_agent_stride + kv_col_off] = vals[i];
            }
        }
    }
}

inline bool can_use_gemm_nt_k64(int64_t M, int64_t N, int64_t K, const float* X, const float* W) {
    return (K == 64) && (M > 0) && (N > 0) && ((N & 31) == 0) &&
           (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) == 0u);
}

// Fused LayerNorm(X, ln_g, ln_b) -> NT GEMM (M, 64) @ (64, 64)^T -> Y(M, 64)
// 64-row block tiling (8 warps x 8 rows/warp): 4x fewer W loads, 2x register reuse, 100% uniform load balance!
__global__ void fused_ln_gemm_nt_k64_n64_kernel(
    const float* __restrict__ X,     // (M, 64) 16B aligned
    const float* __restrict__ ln_g,  // (64,)
    const float* __restrict__ ln_b,  // (64,)
    const float* __restrict__ W,     // (64, 64) 16B aligned
    float* __restrict__ Y,           // (M, 64)
    int64_t M,
    float eps
) {
    __shared__ float sX[64][64];
    __shared__ float sW[64][65];

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int tid = (ty << 5) + tx;  // 0..255
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) << 6;

    // Load sW[64][64] (1024 float4s = 4 per thread across 256 threads)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + (j << 8);
        const int r = idx >> 4;   // 0..63
        const int c4 = idx & 15;  // 0..15
        const float4 wv = reinterpret_cast<const float4*>(W + static_cast<int64_t>(r) * 64)[c4];
        const int c = c4 << 2;
        sW[r][c + 0] = wv.x;
        sW[r][c + 1] = wv.y;
        sW[r][c + 2] = wv.z;
        sW[r][c + 3] = wv.w;
    }

    // Load X rows for warp ty (8 rows per warp, 2 cols per lane) and LayerNorm in registers -> sX
    const int r0 = ty << 3;
    const float g_lo = ln_g[tx], g_hi = ln_g[tx + 32];
    const float b_lo = ln_b[tx], b_hi = ln_b[tx + 32];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            const float* __restrict__ xrow = X + m * 64;
            const float v_lo = xrow[tx];
            const float v_hi = xrow[tx + 32];
            const float mean = warp_reduce_sum(v_lo + v_hi) * (1.0f / 64.0f);
            const float d_lo = v_lo - mean;
            const float d_hi = v_hi - mean;
            const float inv = rsqrtf(warp_reduce_sum(d_lo * d_lo + d_hi * d_hi) * (1.0f / 64.0f) + eps);
            sX[r0 + i][tx] = fmaf(d_lo * inv, g_lo, b_lo);
            sX[r0 + i][tx + 32] = fmaf(d_hi * inv, g_hi, b_hi);
        } else {
            sX[r0 + i][tx] = 0.0f;
            sX[r0 + i][tx + 32] = 0.0f;
        }
    }
    __syncthreads();

    float olo[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ohi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 8
    for (int k = 0; k < 64; ++k) {
        const float wlo = sW[tx][k];
        const float whi = sW[tx + 32][k];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float xv = sX[r0 + i][k];
            olo[i] = fmaf(xv, wlo, olo[i]);
            ohi[i] = fmaf(xv, whi, ohi[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            float* __restrict__ yrow = Y + m * 64;
            yrow[tx] = olo[i];
            yrow[tx + 32] = ohi[i];
        }
    }
}

// Fused Fourier sincosf + GEMM1 + bias + LN + ReLU + transpose h1_t(cn, D, 64) for F==64, H==64
// 64-row block tiling (8 warps, 2x16 warp layout -> 4x4 register tile per thread with float4 LDS.128):
// 5x fewer shared-memory LDS instructions (2 LDS.128 per 16 FFMAs vs 10 LDS.32), 0 bank conflicts,
// float4 coalesced STG.128 stores, ~24.5 KB SMEM -> 3 blocks/SM (24 warps/SM)!
// Single-kernel FULLY FUSED FourierEmbedding for F=64, H=64:
//   sincosf + GEMM1(129x64) + b0 + LN + ReLU -> GEMM2(D*64x64) + b1_sum (+ cat_sum) -> out_LN + ReLU -> GEMM3(64x64) + out_b
// - ZERO workspace VRAM (eliminates h1_t and mid completely; no CHUNK_E loop; 1 launch per Fourier call!)
// - ZERO global/L2 traffic for h1_t (~13+ GB/batch saved!)
// - 100% row-independent (ZERO cuBLAS split-K / M-dependent dispatch -> exact 0.0 bs128 vs bs4 parity!)
// - 32 KB union SMEM + <=80 regs -> 3 blocks/SM (24 warps/SM) on Ada sm_89 with 0-ULP parity vs two-kernel path
__global__ __launch_bounds__(256, 3) void fused_fourier_all_f64_h64_kernel(
    const float* __restrict__ c_in,      // (N, D)
    const float* __restrict__ freq_2pi,  // (D, 64)
    const float* __restrict__ w0,        // (D, feat_stride, 64) 16B aligned
    const float* __restrict__ b0,        // (D, 64)
    const float* __restrict__ ln_w,      // (D, 64)
    const float* __restrict__ ln_b,      // (D, 64)
    const float* __restrict__ w1,        // (D, 64, 64) 16B aligned [d, k, n]
    const float* __restrict__ b1_sum,    // (64,)
    const float* __restrict__ cat_sum,   // optional (N, 64) nullable
    const float* __restrict__ out_ln_w,  // (64,)
    const float* __restrict__ out_ln_b,  // (64,)
    const float* __restrict__ out_w,     // (64, 64) 16B aligned [n, k]
    const float* __restrict__ out_b,     // (64,)
    float* __restrict__ out,             // (N, 64)
    int64_t N,
    int D,
    int feat_stride,
    float ln_eps,
    float out_ln_eps
) {
    union SharedBuf {
        struct {
            float s_cos[32][64];  // 8192 B
            float s_sin[32][64];  // 8192 B
            float sW1[32][64];    // 8192 B
            float s_freq[64];     //  256 B
            float s_c[64];        //  256 B
        } p1;                     // 25088 B
        struct {
            float sH[64][64];     // 16384 B (swizzled [k][r ^ (k & 60)])
            float sW[64][64];     // 16384 B (GEMM2: [k][n]; GEMM3: swizzled [k][n ^ (k & 60)])
        } p2;                     // 32768 B
    };
    __shared__ SharedBuf sb;

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..7
    const int tid = (ty << 5) + tx;  // 0..255
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) << 6;  // 64 rows per block

    const int rg = tx >> 4;
    const int cg = tx & 15;
    const int r_base = (ty << 3) + (rg << 2);
    const int c_base = cg << 2;
    const unsigned mask16 = rg ? 0xffff0000u : 0x0000ffffu;

    float acc2[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc2[i][0] = 0.0f; acc2[i][1] = 0.0f; acc2[i][2] = 0.0f; acc2[i][3] = 0.0f;
    }

    for (int d = 0; d < D; ++d) {
        if (tid < 64) {
            sb.p1.s_freq[tid] = freq_2pi[d * 64 + tid];
        } else if (tid < 128) {
            const int r = tid - 64;
            const int64_t m = m0 + r;
            sb.p1.s_c[r] = (m < N) ? c_in[m * D + d] : 0.0f;
        }
        __syncthreads();

        float acc1[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc1[i][0] = 0.0f; acc1[i][1] = 0.0f; acc1[i][2] = 0.0f; acc1[i][3] = 0.0f;
        }

        const float* __restrict__ w0_d = w0 + static_cast<int64_t>(d) * feat_stride * 64;

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int f_base = half << 5;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int idx = tid + (j << 8);
                const int f = idx >> 6;
                const int r = idx & 63;
                float sv, cv;
                sincosf(sb.p1.s_c[r] * sb.p1.s_freq[f_base + f], &sv, &cv);
                sb.p1.s_cos[f][r] = cv;
                sb.p1.s_sin[f][r] = sv;
            }
            const float* __restrict__ w0_cos = w0_d + f_base * 64;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = tid + (j << 8);
                const int r = idx >> 4;
                const int c4 = idx & 15;
                reinterpret_cast<float4*>(&sb.p1.sW1[r][0])[c4] = reinterpret_cast<const float4*>(w0_cos + r * 64)[c4];
            }
            __syncthreads();

            #pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                const float4 wv = *reinterpret_cast<const float4*>(&sb.p1.sW1[k][c_base]);
                const float4 cv = *reinterpret_cast<const float4*>(&sb.p1.s_cos[k][r_base]);
                acc1[0][0] = fmaf(cv.x, wv.x, acc1[0][0]); acc1[0][1] = fmaf(cv.x, wv.y, acc1[0][1]);
                acc1[0][2] = fmaf(cv.x, wv.z, acc1[0][2]); acc1[0][3] = fmaf(cv.x, wv.w, acc1[0][3]);
                acc1[1][0] = fmaf(cv.y, wv.x, acc1[1][0]); acc1[1][1] = fmaf(cv.y, wv.y, acc1[1][1]);
                acc1[1][2] = fmaf(cv.y, wv.z, acc1[1][2]); acc1[1][3] = fmaf(cv.y, wv.w, acc1[1][3]);
                acc1[2][0] = fmaf(cv.z, wv.x, acc1[2][0]); acc1[2][1] = fmaf(cv.z, wv.y, acc1[2][1]);
                acc1[2][2] = fmaf(cv.z, wv.z, acc1[2][2]); acc1[2][3] = fmaf(cv.z, wv.w, acc1[2][3]);
                acc1[3][0] = fmaf(cv.w, wv.x, acc1[3][0]); acc1[3][1] = fmaf(cv.w, wv.y, acc1[3][1]);
                acc1[3][2] = fmaf(cv.w, wv.z, acc1[3][2]); acc1[3][3] = fmaf(cv.w, wv.w, acc1[3][3]);
            }
            __syncthreads();

            const float* __restrict__ w0_sin = w0_d + (64 + f_base) * 64;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = tid + (j << 8);
                const int r = idx >> 4;
                const int c4 = idx & 15;
                reinterpret_cast<float4*>(&sb.p1.sW1[r][0])[c4] = reinterpret_cast<const float4*>(w0_sin + r * 64)[c4];
            }
            __syncthreads();

            #pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                const float4 wv = *reinterpret_cast<const float4*>(&sb.p1.sW1[k][c_base]);
                const float4 sv = *reinterpret_cast<const float4*>(&sb.p1.s_sin[k][r_base]);
                acc1[0][0] = fmaf(sv.x, wv.x, acc1[0][0]); acc1[0][1] = fmaf(sv.x, wv.y, acc1[0][1]);
                acc1[0][2] = fmaf(sv.x, wv.z, acc1[0][2]); acc1[0][3] = fmaf(sv.x, wv.w, acc1[0][3]);
                acc1[1][0] = fmaf(sv.y, wv.x, acc1[1][0]); acc1[1][1] = fmaf(sv.y, wv.y, acc1[1][1]);
                acc1[1][2] = fmaf(sv.y, wv.z, acc1[1][2]); acc1[1][3] = fmaf(sv.y, wv.w, acc1[1][3]);
                acc1[2][0] = fmaf(sv.z, wv.x, acc1[2][0]); acc1[2][1] = fmaf(sv.z, wv.y, acc1[2][1]);
                acc1[2][2] = fmaf(sv.z, wv.z, acc1[2][2]); acc1[2][3] = fmaf(sv.z, wv.w, acc1[2][3]);
                acc1[3][0] = fmaf(sv.w, wv.x, acc1[3][0]); acc1[3][1] = fmaf(sv.w, wv.y, acc1[3][1]);
                acc1[3][2] = fmaf(sv.w, wv.z, acc1[3][2]); acc1[3][3] = fmaf(sv.w, wv.w, acc1[3][3]);
            }
            if (half == 0) __syncthreads();
        }

        // Capture s_c[r_base..+3] into registers BEFORE switching union from p1 -> p2!
        const float4 cv_raw = *reinterpret_cast<const float4*>(&sb.p1.s_c[r_base]);
        __syncthreads();

        // Raw feature k=128 + b0 -> 16-lane subwarp LN -> ReLU -> write directly into swizzled sb.p2.sH!
        const float4 wr = *reinterpret_cast<const float4*>(w0_d + 128 * 64 + c_base);
        const float4 b0v = *reinterpret_cast<const float4*>(b0 + d * 64 + c_base);
        const float4 lwv = *reinterpret_cast<const float4*>(ln_w + d * 64 + c_base);
        const float4 lbv = *reinterpret_cast<const float4*>(ln_b + d * 64 + c_base);
        const float c_arr[4] = {cv_raw.x, cv_raw.y, cv_raw.z, cv_raw.w};

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = r_base + i;
            const int64_t m = m0 + r;
            const int r_swz = r ^ c_base;
            if (m < N) {
                const float cv = c_arr[i];
                const float v0 = fmaf(cv, wr.x, acc1[i][0]) + b0v.x;
                const float v1 = fmaf(cv, wr.y, acc1[i][1]) + b0v.y;
                const float v2 = fmaf(cv, wr.z, acc1[i][2]) + b0v.z;
                const float v3 = fmaf(cv, wr.w, acc1[i][3]) + b0v.w;
                float s = (v0 + v1) + (v2 + v3);
                s += __shfl_xor_sync(mask16, s, 8);
                s += __shfl_xor_sync(mask16, s, 4);
                s += __shfl_xor_sync(mask16, s, 2);
                s += __shfl_xor_sync(mask16, s, 1);
                const float mean = s * (1.0f / 64.0f);
                const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
                float sq = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
                sq += __shfl_xor_sync(mask16, sq, 8);
                sq += __shfl_xor_sync(mask16, sq, 4);
                sq += __shfl_xor_sync(mask16, sq, 2);
                sq += __shfl_xor_sync(mask16, sq, 1);
                const float inv = rsqrtf(sq * (1.0f / 64.0f) + ln_eps);
                sb.p2.sH[c_base + 0][r_swz] = bbx_relu_f32(fmaf(d0 * inv, lwv.x, lbv.x));
                sb.p2.sH[c_base + 1][r_swz] = bbx_relu_f32(fmaf(d1 * inv, lwv.y, lbv.y));
                sb.p2.sH[c_base + 2][r_swz] = bbx_relu_f32(fmaf(d2 * inv, lwv.z, lbv.z));
                sb.p2.sH[c_base + 3][r_swz] = bbx_relu_f32(fmaf(d3 * inv, lwv.w, lbv.w));
            } else {
                sb.p2.sH[c_base + 0][r_swz] = 0.0f;
                sb.p2.sH[c_base + 1][r_swz] = 0.0f;
                sb.p2.sH[c_base + 2][r_swz] = 0.0f;
                sb.p2.sH[c_base + 3][r_swz] = 0.0f;
            }
        }

        // Load w1[d] into sb.p2.sW (coalesced LDG.128, disjoint from sb.p2.sH)
        const float* __restrict__ w1_d = w1 + static_cast<int64_t>(d) * 4096;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tid + (j << 8);
            const int r = idx >> 4;
            const int c4 = idx & 15;
            reinterpret_cast<float4*>(&sb.p2.sW[r][0])[c4] = reinterpret_cast<const float4*>(w1_d + r * 64)[c4];
        }
        __syncthreads();

        // GEMM2 accumulate directly into persistent acc2[4][4]
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            const float4 wv = *reinterpret_cast<const float4*>(&sb.p2.sW[k][c_base]);
            const float4 xv = *reinterpret_cast<const float4*>(&sb.p2.sH[k][r_base ^ (k & 60)]);
            acc2[0][0] = fmaf(xv.x, wv.x, acc2[0][0]); acc2[0][1] = fmaf(xv.x, wv.y, acc2[0][1]);
            acc2[0][2] = fmaf(xv.x, wv.z, acc2[0][2]); acc2[0][3] = fmaf(xv.x, wv.w, acc2[0][3]);
            acc2[1][0] = fmaf(xv.y, wv.x, acc2[1][0]); acc2[1][1] = fmaf(xv.y, wv.y, acc2[1][1]);
            acc2[1][2] = fmaf(xv.y, wv.z, acc2[1][2]); acc2[1][3] = fmaf(xv.y, wv.w, acc2[1][3]);
            acc2[2][0] = fmaf(xv.z, wv.x, acc2[2][0]); acc2[2][1] = fmaf(xv.z, wv.y, acc2[2][1]);
            acc2[2][2] = fmaf(xv.z, wv.z, acc2[2][2]); acc2[2][3] = fmaf(xv.z, wv.w, acc2[2][3]);
            acc2[3][0] = fmaf(xv.w, wv.x, acc2[3][0]); acc2[3][1] = fmaf(xv.w, wv.y, acc2[3][1]);
            acc2[3][2] = fmaf(xv.w, wv.z, acc2[3][2]); acc2[3][3] = fmaf(xv.w, wv.w, acc2[3][3]);
        }
        __syncthreads();
    }

    // Stage B: in-register + b1_sum (+ cat_sum) -> 16-lane subwarp out_LN -> ReLU -> swizzled sb.p2.sH
    const float4 b1v = *reinterpret_cast<const float4*>(b1_sum + c_base);
    const float4 lwv = *reinterpret_cast<const float4*>(out_ln_w + c_base);
    const float4 lbv = *reinterpret_cast<const float4*>(out_ln_b + c_base);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r_base + i;
        const int64_t m = m0 + r;
        const int r_swz = r ^ c_base;
        if (m < N) {
            float v0 = acc2[i][0] + b1v.x;
            float v1 = acc2[i][1] + b1v.y;
            float v2 = acc2[i][2] + b1v.z;
            float v3 = acc2[i][3] + b1v.w;
            if (cat_sum != nullptr) {
                const float4 cv = *reinterpret_cast<const float4*>(cat_sum + m * 64 + c_base);
                v0 += cv.x; v1 += cv.y; v2 += cv.z; v3 += cv.w;
            }
            float s = (v0 + v1) + (v2 + v3);
            s += __shfl_xor_sync(mask16, s, 8);
            s += __shfl_xor_sync(mask16, s, 4);
            s += __shfl_xor_sync(mask16, s, 2);
            s += __shfl_xor_sync(mask16, s, 1);
            const float mean = s * (1.0f / 64.0f);
            const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
            float sq = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
            sq += __shfl_xor_sync(mask16, sq, 8);
            sq += __shfl_xor_sync(mask16, sq, 4);
            sq += __shfl_xor_sync(mask16, sq, 2);
            sq += __shfl_xor_sync(mask16, sq, 1);
            const float inv = rsqrtf(sq * (1.0f / 64.0f) + out_ln_eps);
            sb.p2.sH[c_base + 0][r_swz] = bbx_relu_f32(fmaf(d0 * inv, lwv.x, lbv.x));
            sb.p2.sH[c_base + 1][r_swz] = bbx_relu_f32(fmaf(d1 * inv, lwv.y, lbv.y));
            sb.p2.sH[c_base + 2][r_swz] = bbx_relu_f32(fmaf(d2 * inv, lwv.z, lbv.z));
            sb.p2.sH[c_base + 3][r_swz] = bbx_relu_f32(fmaf(d3 * inv, lwv.w, lbv.w));
        } else {
            sb.p2.sH[c_base + 0][r_swz] = 0.0f;
            sb.p2.sH[c_base + 1][r_swz] = 0.0f;
            sb.p2.sH[c_base + 2][r_swz] = 0.0f;
            sb.p2.sH[c_base + 3][r_swz] = 0.0f;
        }
    }

    // Load out_w[n][k..k+3] -> swizzled transposed sb.p2.sW[k..k+3][n ^ k]
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + (j << 8);
        const int n = idx >> 4;
        const int c4 = idx & 15;
        const int k = c4 << 2;
        const float4 wv = reinterpret_cast<const float4*>(out_w + static_cast<int64_t>(n) * 64)[c4];
        const int n_swz = n ^ k;
        sb.p2.sW[k + 0][n_swz] = wv.x;
        sb.p2.sW[k + 1][n_swz] = wv.y;
        sb.p2.sW[k + 2][n_swz] = wv.z;
        sb.p2.sW[k + 3][n_swz] = wv.w;
    }
    __syncthreads();

    // Stage C: GEMM3(64x64) + out_b -> coalesced float4 STG.128 store
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc2[i][0] = 0.0f; acc2[i][1] = 0.0f; acc2[i][2] = 0.0f; acc2[i][3] = 0.0f;
    }
    #pragma unroll 8
    for (int k = 0; k < 64; ++k) {
        const int swz = k & 60;
        const float4 wv = *reinterpret_cast<const float4*>(&sb.p2.sW[k][c_base ^ swz]);
        const float4 xv = *reinterpret_cast<const float4*>(&sb.p2.sH[k][r_base ^ swz]);
        acc2[0][0] = fmaf(xv.x, wv.x, acc2[0][0]); acc2[0][1] = fmaf(xv.x, wv.y, acc2[0][1]);
        acc2[0][2] = fmaf(xv.x, wv.z, acc2[0][2]); acc2[0][3] = fmaf(xv.x, wv.w, acc2[0][3]);
        acc2[1][0] = fmaf(xv.y, wv.x, acc2[1][0]); acc2[1][1] = fmaf(xv.y, wv.y, acc2[1][1]);
        acc2[1][2] = fmaf(xv.y, wv.z, acc2[1][2]); acc2[1][3] = fmaf(xv.y, wv.w, acc2[1][3]);
        acc2[2][0] = fmaf(xv.z, wv.x, acc2[2][0]); acc2[2][1] = fmaf(xv.z, wv.y, acc2[2][1]);
        acc2[2][2] = fmaf(xv.z, wv.z, acc2[2][2]); acc2[2][3] = fmaf(xv.z, wv.w, acc2[2][3]);
        acc2[3][0] = fmaf(xv.w, wv.x, acc2[3][0]); acc2[3][1] = fmaf(xv.w, wv.y, acc2[3][1]);
        acc2[3][2] = fmaf(xv.w, wv.z, acc2[3][2]); acc2[3][3] = fmaf(xv.w, wv.w, acc2[3][3]);
    }
    const float4 obv = *reinterpret_cast<const float4*>(out_b + c_base);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r_base + i;
        if (m < N) {
            float4 out4;
            out4.x = acc2[i][0] + obv.x;
            out4.y = acc2[i][1] + obv.y;
            out4.z = acc2[i][2] + obv.z;
            out4.w = acc2[i][3] + obv.w;
            *reinterpret_cast<float4*>(out + m * 64 + c_base) = out4;
        }
    }
}

// ============================================================================
// Fused Rollout MLP / Argmax / Prefix-Sum Kernels for smart_decoder_rollout_cuda
// ============================================================================

// Fused Linear(64 -> 64) + bias + LayerNorm(64) + ReLU (16 rows/block)
__global__ void fused_linear64_64_bias_ln_relu_kernel(
    const float* __restrict__ X,     // (M, 64) 16B aligned
    const float* __restrict__ W,     // (64, 64) 16B aligned
    const float* __restrict__ b,     // (64,)
    const float* __restrict__ ln_w,  // (64,)
    const float* __restrict__ ln_b,  // (64,)
    float* __restrict__ Y,           // (M, 64)
    int64_t M,
    float eps
) {
    __shared__ float sX[16][64];
    __shared__ float sW[64][65];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = (ty << 5) + tx;
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) << 4;

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = tid + (j << 7);
        const int r = idx >> 4;
        const int c4 = idx & 15;
        const int64_t m = m0 + r;
        float4 v = (m < M) ? reinterpret_cast<const float4*>(X + m * 64)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(&sX[r][0])[c4] = v;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = tid + (j << 7);
        const int r = idx >> 4;
        const int c4 = idx & 15;
        const float4 wv = reinterpret_cast<const float4*>(W + static_cast<int64_t>(r) * 64)[c4];
        const int c = c4 << 2;
        sW[r][c + 0] = wv.x; sW[r][c + 1] = wv.y; sW[r][c + 2] = wv.z; sW[r][c + 3] = wv.w;
    }
    __syncthreads();

    const int r0 = ty << 2;
    float olo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ohi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 8
    for (int k = 0; k < 64; ++k) {
        const float wlo = sW[tx][k];
        const float whi = sW[tx + 32][k];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xv = sX[r0 + i][k];
            olo[i] = fmaf(xv, wlo, olo[i]);
            ohi[i] = fmaf(xv, whi, ohi[i]);
        }
    }
    const float b_lo = b[tx], b_hi = b[tx + 32];
    const float lw_lo = ln_w[tx], lw_hi = ln_w[tx + 32];
    const float lb_lo = ln_b[tx], lb_hi = ln_b[tx + 32];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            const float v_lo = olo[i] + b_lo;
            const float v_hi = ohi[i] + b_hi;
            const float mean = warp_reduce_sum(v_lo + v_hi) * (1.0f / 64.0f);
            const float d_lo = v_lo - mean;
            const float d_hi = v_hi - mean;
            const float inv = rsqrtf(warp_reduce_sum(d_lo * d_lo + d_hi * d_hi) * (1.0f / 64.0f) + eps);
            float* __restrict__ yrow = Y + m * 64;
            yrow[tx] = bbx_relu_f32(fmaf(d_lo * inv, lw_lo, lb_lo));
            yrow[tx + 32] = bbx_relu_f32(fmaf(d_hi * inv, lw_hi, lb_hi));
        }
    }
}

// Fused add_bias + greedy argmax over V columns (1 block of 256 threads per row)
// Exact NaN-propagating lowest-index tie-breaking matching torch.argmax.
__global__ void add_bias_argmax_kernel(
    const float* __restrict__ logits,  // (N, V)
    const float* __restrict__ bias,    // (V,)
    int64_t* __restrict__ out_idx,     // (N,)
    int64_t N,
    int64_t V
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* __restrict__ lrow = logits + row * V;

    float best_v = -INFINITY;
    int64_t best_i = V;
    bool has_val = false;
    for (int64_t c = tid; c < V; c += 256) {
        const float v = lrow[c] + bias[c];
        if (!has_val || bbx_argmax_better_f32(v, c, best_v, best_i)) {
            best_v = v;
            best_i = c;
            has_val = true;
        }
    }

    // Warp reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int64_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (oi < V && (best_i >= V || bbx_argmax_better_f32(ov, oi, best_v, best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int64_t s_idx[8];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int64_t bi = (lane < 8) ? s_idx[lane] : V;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int64_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (oi < V && (bi >= V || bbx_argmax_better_f32(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            out_idx[row] = (bi < V) ? bi : 0;
        }
    }
}

// Fused gather(all_token_embs[type, tok]) + concat(x_a_nxt) + Linear(128->128) + bias + LN(128) + ReLU
__global__ void fused_gather_linear128_128_ln_relu_kernel(
    const float* __restrict__ all_token_embs,  // (3, V, 64)
    const int64_t* __restrict__ agent_types,   // (N,)
    const int64_t* __restrict__ next_tok_idx,  // (N,)
    const float* __restrict__ x_a_nxt,         // (N, 64)
    const float* __restrict__ W,               // (128, 128) 16B aligned
    const float* __restrict__ b,               // (128,)
    const float* __restrict__ ln_w,            // (128,)
    const float* __restrict__ ln_b,            // (128,)
    float* __restrict__ out,                   // (N, 128)
    int64_t N,
    int64_t V,
    float eps
) {
    __shared__ float sX[16][128];
    __shared__ float sW[32][65];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = (ty << 5) + tx;
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) << 4;
    const int r0 = ty << 2;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < N) {
            const int64_t atype = agent_types[m];
            const int64_t tidx = next_tok_idx[m];
            const float* __restrict__ tok = all_token_embs + (atype * V + tidx) * 64;
            const float* __restrict__ xa = x_a_nxt + m * 64;
            sX[r0 + i][tx] = tok[tx];
            sX[r0 + i][tx + 32] = tok[tx + 32];
            sX[r0 + i][tx + 64] = xa[tx];
            sX[r0 + i][tx + 96] = xa[tx + 32];
        } else {
            sX[r0 + i][tx] = 0.0f;
            sX[r0 + i][tx + 32] = 0.0f;
            sX[r0 + i][tx + 64] = 0.0f;
            sX[r0 + i][tx + 96] = 0.0f;
        }
    }
    __syncthreads();

    float v_out[4][4];
    #pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            // Load W[nb*32 .. nb*32+31, kh*64 .. kh*64+63] (512 float4s = 4 per thread)
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = tid + (j << 7);
                const int r = idx >> 4;
                const int c4 = idx & 15;
                const float4 wv = reinterpret_cast<const float4*>(
                    W + static_cast<int64_t>(nb * 32 + r) * 128 + kh * 64
                )[c4];
                const int c = c4 << 2;
                sW[r][c + 0] = wv.x; sW[r][c + 1] = wv.y; sW[r][c + 2] = wv.z; sW[r][c + 3] = wv.w;
            }
            __syncthreads();

            const int k_base = kh << 6;
            #pragma unroll 8
            for (int k = 0; k < 64; ++k) {
                const float wv = sW[tx][k];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[i] = fmaf(sX[r0 + i][k_base + k], wv, acc[i]);
                }
            }
            __syncthreads();
        }
        const float bv = b[nb * 32 + tx];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v_out[nb][i] = acc[i] + bv;
        }
    }

    const float lw0 = ln_w[tx], lw1 = ln_w[tx + 32], lw2 = ln_w[tx + 64], lw3 = ln_w[tx + 96];
    const float lb0 = ln_b[tx], lb1 = ln_b[tx + 32], lb2 = ln_b[tx + 64], lb3 = ln_b[tx + 96];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < N) {
            const float x0 = v_out[0][i], x1 = v_out[1][i], x2 = v_out[2][i], x3 = v_out[3][i];
            const float mean = warp_reduce_sum((x0 + x1) + (x2 + x3)) * (1.0f / 128.0f);
            const float d0 = x0 - mean, d1 = x1 - mean, d2 = x2 - mean, d3 = x3 - mean;
            const float inv = rsqrtf(
                warp_reduce_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * (1.0f / 128.0f) + eps
            );
            float* __restrict__ orow = out + m * 128;
            orow[tx] = bbx_relu_f32(fmaf(d0 * inv, lw0, lb0));
            orow[tx + 32] = bbx_relu_f32(fmaf(d1 * inv, lw1, lb1));
            orow[tx + 64] = bbx_relu_f32(fmaf(d2 * inv, lw2, lb2));
            orow[tx + 96] = bbx_relu_f32(fmaf(d3 * inv, lw3, lb3));
        }
    }
}

// Fused Linear(128 -> 64) + bias + LN(64) + ReLU
__global__ void fused_linear128_64_bias_ln_relu_kernel(
    const float* __restrict__ X,     // (M, 128) 16B aligned
    const float* __restrict__ W,     // (64, 128) 16B aligned
    const float* __restrict__ b,     // (64,)
    const float* __restrict__ ln_w,  // (64,)
    const float* __restrict__ ln_b,  // (64,)
    float* __restrict__ Y,           // (M, 64)
    int64_t M,
    float eps
) {
    __shared__ float sX[16][128];
    __shared__ float sW[64][65];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = (ty << 5) + tx;
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) << 4;

    // Load sX[16][128] (512 float4s = 4 per thread)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + (j << 7);
        const int r = idx >> 5;
        const int c4 = idx & 31;
        const int64_t m = m0 + r;
        float4 v = (m < M) ? reinterpret_cast<const float4*>(X + m * 128)[c4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        reinterpret_cast<float4*>(&sX[r][0])[c4] = v;
    }

    const int r0 = ty << 2;
    float olo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ohi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + (j << 7);
            const int r = idx >> 4;
            const int c4 = idx & 15;
            const float4 wv = reinterpret_cast<const float4*>(
                W + static_cast<int64_t>(r) * 128 + kh * 64
            )[c4];
            const int c = c4 << 2;
            sW[r][c + 0] = wv.x; sW[r][c + 1] = wv.y; sW[r][c + 2] = wv.z; sW[r][c + 3] = wv.w;
        }
        __syncthreads();

        const int k_base = kh << 6;
        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            const float wlo = sW[tx][k];
            const float whi = sW[tx + 32][k];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xv = sX[r0 + i][k_base + k];
                olo[i] = fmaf(xv, wlo, olo[i]);
                ohi[i] = fmaf(xv, whi, ohi[i]);
            }
        }
        if (kh == 0) __syncthreads();
    }

    const float b_lo = b[tx], b_hi = b[tx + 32];
    const float lw_lo = ln_w[tx], lw_hi = ln_w[tx + 32];
    const float lb_lo = ln_b[tx], lb_hi = ln_b[tx + 32];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            const float v_lo = olo[i] + b_lo;
            const float v_hi = ohi[i] + b_hi;
            const float mean = warp_reduce_sum(v_lo + v_hi) * (1.0f / 64.0f);
            const float d_lo = v_lo - mean;
            const float d_hi = v_hi - mean;
            const float inv = rsqrtf(warp_reduce_sum(d_lo * d_lo + d_hi * d_hi) * (1.0f / 64.0f) + eps);
            float* __restrict__ yrow = Y + m * 64;
            yrow[tx] = bbx_relu_f32(fmaf(d_lo * inv, lw_lo, lb_lo));
            yrow[tx + 32] = bbx_relu_f32(fmaf(d_hi * inv, lw_hi, lb_hi));
        }
    }
}

// Single-launch 3-block exclusive prefix sum for (temporal, a2a, pl2a) CSR dst_ptrs + d_totals[3]!
__global__ void prefix_sum_3_i32_kernel(
    const int32_t* __restrict__ c0, int32_t* __restrict__ p0, bool act0,
    const int32_t* __restrict__ c1, int32_t* __restrict__ p1, bool act1,
    const int32_t* __restrict__ c2, int32_t* __restrict__ p2, bool act2,
    int32_t* __restrict__ d_totals,
    int64_t N
) {
    __shared__ int32_t s_warp_sum[8];
    __shared__ int32_t s_warp_off[8];

    const int b = static_cast<int>(blockIdx.x);
    const int32_t* counts = (b == 0) ? c0 : ((b == 1) ? c1 : c2);
    int32_t* dst_ptr = (b == 0) ? p0 : ((b == 1) ? p1 : p2);
    const bool active = (b == 0) ? act0 : ((b == 1) ? act1 : act2);

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid == 0) dst_ptr[0] = 0;
    if (!active) {
        for (int64_t i = tid; i < N; i += 256) dst_ptr[i + 1] = 0;
        if (tid == 0) d_totals[b] = 0;
        return;
    }

    int32_t carry = 0;
    for (int64_t base = 0; base < N; base += 256) {
        int32_t v = (base + tid < N) ? counts[base + tid] : 0;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int32_t nv = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += nv;
        }
        if (lane == 31) s_warp_sum[warp] = v;
        __syncthreads();
        if (tid < 8) {
            int32_t ex = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < tid) ex += s_warp_sum[j];
            }
            s_warp_off[tid] = ex;
        }
        __syncthreads();
        if (base + tid < N) {
            dst_ptr[base + tid + 1] = carry + s_warp_off[warp] + v;
        }
        carry += s_warp_off[7] + s_warp_sum[7];
        __syncthreads();
    }
    if (tid == 0) d_totals[b] = carry;
}

// Strided temporal mask count & fill (reads mask(N, T) directly without slicing/copying!)
__global__ void temporal_count_strided_kernel(
    const bool* __restrict__ mask,
    int32_t* __restrict__ counts,
    int64_t num_agents,
    int T_stride,
    int r_start,
    int win_len
) {
    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= num_agents) return;
    const bool* row = mask + a * T_stride + r_start;
    int cnt = 0;
    for (int r = 0; r < win_len; ++r) {
        cnt += row[r] ? 1 : 0;
    }
    counts[a] = cnt;
}

__global__ void temporal_csr_rel_feat_fill_strided_kernel(
    const bool* __restrict__ mask,
    const float* __restrict__ pos_a,       // (N, T, 2)
    const float* __restrict__ head_a,      // (N, T)
    const float* __restrict__ head_vec_q,  // (N, 2)
    const int32_t* __restrict__ dst_ptr,
    int32_t* __restrict__ out_src,
    float* __restrict__ out_feat,
    int64_t num_agents,
    int num_tokens,
    int r_start,
    int q,
    int win_len
) {
    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= num_agents) return;

    const int32_t start = dst_ptr[a];
    const int32_t end = dst_ptr[a + 1];
    if (start == end) return;

    const bool* mrow = mask + a * num_tokens + r_start;
    const float* prow = pos_a + a * num_tokens * 2;
    const float* hrow = head_a + a * num_tokens;

    const float qx = prow[q * 2 + 0];
    const float qy = prow[q * 2 + 1];
    const float hq = hrow[q];
    const float hvx = head_vec_q[a * 2 + 0];
    const float hvy = head_vec_q[a * 2 + 1];

    int32_t pos = start;
    for (int rel_r = 0; rel_r < win_len; ++rel_r) {
        if (!mrow[rel_r]) continue;
        const int abs_r = r_start + rel_r;
        const float dx = prow[abs_r * 2 + 0] - qx;
        const float dy = prow[abs_r * 2 + 1] - qy;
        const float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        const float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
        const float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
        const float bearing = atan2f(cross, dot);
        const float rel_h = wrap_angle_f32(hrow[abs_r] - hq);
        out_src[pos] = static_cast<int32_t>(a * win_len + rel_r);
        const int64_t foff = static_cast<int64_t>(pos) * 4;
        out_feat[foff + 0] = dist;
        out_feat[foff + 1] = bearing;
        out_feat[foff + 2] = rel_h;
        out_feat[foff + 3] = static_cast<float>(abs_r - q);
        ++pos;
    }
}

// Fused gate projection + sigmoid blend + output projection for hd == 32, hidden == 64:
// Collapses 5 launches (g1_gemm + splitK + gate_blend + out_gemm + splitK) into ONE!
__global__ void fused_gate_blend_out_hd32_h64_kernel(
    const float* __restrict__ agg,      // (M, 32) 16B aligned
    const float* __restrict__ W12,      // (32, 32) 16B aligned
    const float* __restrict__ qgs_buf,  // (M, qgs_stride)
    int64_t qgs_stride,
    int64_t g2_off,
    int64_t s_off,
    const float* __restrict__ W13,      // (64, 32) 16B aligned
    float* __restrict__ attn_out,       // (M, 64)
    int64_t M
) {
    __shared__ float sAgg[16][33];
    __shared__ float sGated[16][33];
    __shared__ float sW12[32][33];
    __shared__ float sW13[64][33];

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..3
    const int tid = (ty << 5) + tx;  // 0..127
    const int64_t m0 = static_cast<int64_t>(blockIdx.x) << 4;

    // Load sAgg[16][32] (128 float4s, 1 per thread)
    {
        const int r = tid >> 3;
        const int c4 = tid & 7;
        const int64_t m = m0 + r;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (m < M) {
            v = reinterpret_cast<const float4*>(agg + m * 32)[c4];
        }
        const int c = c4 << 2;
        sAgg[r][c + 0] = v.x;
        sAgg[r][c + 1] = v.y;
        sAgg[r][c + 2] = v.z;
        sAgg[r][c + 3] = v.w;
    }
    // Load sW12[32][32] (256 float4s, 2 per thread)
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int idx = tid + (j << 7);
        const int r = idx >> 3;
        const int c4 = idx & 7;
        const float4 wv = reinterpret_cast<const float4*>(W12 + r * 32)[c4];
        const int c = c4 << 2;
        sW12[r][c + 0] = wv.x;
        sW12[r][c + 1] = wv.y;
        sW12[r][c + 2] = wv.z;
        sW12[r][c + 3] = wv.w;
    }
    // Load sW13[64][32] (512 float4s, 4 per thread)
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + (j << 7);
        const int r = idx >> 3;
        const int c4 = idx & 7;
        const float4 wv = reinterpret_cast<const float4*>(W13 + r * 32)[c4];
        const int c = c4 << 2;
        sW13[r][c + 0] = wv.x;
        sW13[r][c + 1] = wv.y;
        sW13[r][c + 2] = wv.z;
        sW13[r][c + 3] = wv.w;
    }
    __syncthreads();

    // Phase 1: g1 = agg @ W12^T -> gated = agg + sigmoid(g1 + g2) * (s - agg)
    const int r0 = ty << 2;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 32; ++k) {
        const float wv = sW12[tx][k];
        g0 = fmaf(sAgg[r0 + 0][k], wv, g0);
        g1 = fmaf(sAgg[r0 + 1][k], wv, g1);
        g2 = fmaf(sAgg[r0 + 2][k], wv, g2);
        g3 = fmaf(sAgg[r0 + 3][k], wv, g3);
    }
    const float gs[4] = {g0, g1, g2, g3};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            const float a = sAgg[r0 + i][tx];
            const float* __restrict__ qrow = qgs_buf + m * qgs_stride;
            const float g_logit = gs[i] + qrow[g2_off + tx];
            const float gate = 1.0f / (1.0f + expf(-g_logit));
            const float s_val = qrow[s_off + tx];
            sGated[r0 + i][tx] = a + gate * (s_val - a);
        } else {
            sGated[r0 + i][tx] = 0.0f;
        }
    }
    __syncthreads();

    // Phase 2: attn_out = gated @ W13^T (cols tx and tx + 32)
    float o0_lo = 0.0f, o1_lo = 0.0f, o2_lo = 0.0f, o3_lo = 0.0f;
    float o0_hi = 0.0f, o1_hi = 0.0f, o2_hi = 0.0f, o3_hi = 0.0f;
    #pragma unroll 8
    for (int k = 0; k < 32; ++k) {
        const float wlo = sW13[tx][k];
        const float whi = sW13[tx + 32][k];
        const float x0 = sGated[r0 + 0][k];
        const float x1 = sGated[r0 + 1][k];
        const float x2 = sGated[r0 + 2][k];
        const float x3 = sGated[r0 + 3][k];
        o0_lo = fmaf(x0, wlo, o0_lo); o0_hi = fmaf(x0, whi, o0_hi);
        o1_lo = fmaf(x1, wlo, o1_lo); o1_hi = fmaf(x1, whi, o1_hi);
        o2_lo = fmaf(x2, wlo, o2_lo); o2_hi = fmaf(x2, whi, o2_hi);
        o3_lo = fmaf(x3, wlo, o3_lo); o3_hi = fmaf(x3, whi, o3_hi);
    }
    const float olo[4] = {o0_lo, o1_lo, o2_lo, o3_lo};
    const float ohi[4] = {o0_hi, o1_hi, o2_hi, o3_hi};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            float* __restrict__ orow = attn_out + m * 64;
            orow[tx] = olo[i];
            orow[tx + 32] = ohi[i];
        }
    }
}

// Single-launch FP32 NT GEMM for K == 256, N % 32 == 0 (eliminates splitKreduce + cuBLAS overhead on ff2!)
__global__ void gemm_nt_k256_kernel(
    const float* __restrict__ X,  // (M, 256) 16B aligned
    const float* __restrict__ W,  // (N, 256) 16B aligned
    float* __restrict__ Y,        // (M, N)
    int64_t M,
    int N
) {
    __shared__ float sX[16][64];
    __shared__ float sW[32][65];

    const int tx = threadIdx.x;  // 0..31
    const int ty = threadIdx.y;  // 0..3
    const int tid = (ty << 5) + tx;  // 0..127
    const int n0 = static_cast<int>(blockIdx.x) << 5;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) << 4;
    const int r0 = ty << 2;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    #pragma unroll
    for (int kb = 0; kb < 256; kb += 64) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = tid + (j << 7);
            const int r = idx >> 4;
            const int c4 = idx & 15;
            const int64_t m = m0 + r;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < M) {
                v = reinterpret_cast<const float4*>(X + m * 256 + kb)[c4];
            }
            reinterpret_cast<float4*>(&sX[r][0])[c4] = v;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tid + (j << 7);
            const int r = idx >> 4;
            const int c4 = idx & 15;
            const float4 wv = reinterpret_cast<const float4*>(W + static_cast<int64_t>(n0 + r) * 256 + kb)[c4];
            const int c = c4 << 2;
            sW[r][c + 0] = wv.x;
            sW[r][c + 1] = wv.y;
            sW[r][c + 2] = wv.z;
            sW[r][c + 3] = wv.w;
        }
        __syncthreads();

        #pragma unroll 8
        for (int k = 0; k < 64; ++k) {
            const float wv = sW[tx][k];
            acc0 = fmaf(sX[r0 + 0][k], wv, acc0);
            acc1 = fmaf(sX[r0 + 1][k], wv, acc1);
            acc2 = fmaf(sX[r0 + 2][k], wv, acc2);
            acc3 = fmaf(sX[r0 + 3][k], wv, acc3);
        }
        __syncthreads();
    }

    const int n = n0 + tx;
    const float vals[4] = {acc0, acc1, acc2, acc3};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t m = m0 + r0 + i;
        if (m < M) {
            Y[m * N + n] = vals[i];
        }
    }
}

// ============================================================================
// Warp-shuffle LayerNorm & Fused Elementwise / Residual Kernels
// (16-lane float4 2-rows/warp fast paths for dim == 64; 32-lane float4 for dim == 128)
// ============================================================================

__global__ void layernorm_h64_f4_kernel(
    const float* __restrict__ src,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ dst,
    int64_t num_rows,
    float eps
) {
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int sub = lane & 15;
    const int64_t row = ((static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y) << 1) + half;
    if (row >= num_rows) return;
    const unsigned mask16 = half ? 0xffff0000u : 0x0000ffffu;

    const float4 xv = reinterpret_cast<const float4*>(src + row * 64)[sub];
    const float sum = (xv.x + xv.y) + (xv.z + xv.w);
    const float mean = subwarp16_reduce_sum_masked(sum, mask16) * (1.0f / 64.0f);
    const float d0 = xv.x - mean;
    const float d1 = xv.y - mean;
    const float d2 = xv.z - mean;
    const float d3 = xv.w - mean;
    const float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
    const float inv_std = rsqrtf(subwarp16_reduce_sum_masked(var_sum, mask16) * (1.0f / 64.0f) + eps);
    const float4 gv = reinterpret_cast<const float4*>(gamma)[sub];
    const float4 bv = reinterpret_cast<const float4*>(beta)[sub];
    float4 yv;
    yv.x = fmaf(d0 * inv_std, gv.x, bv.x);
    yv.y = fmaf(d1 * inv_std, gv.y, bv.y);
    yv.z = fmaf(d2 * inv_std, gv.z, bv.z);
    yv.w = fmaf(d3 * inv_std, gv.w, bv.w);
    reinterpret_cast<float4*>(dst + row * 64)[sub] = yv;
}

__global__ void layernorm_f32_kernel(
    const float* __restrict__ src,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ dst,
    int64_t num_rows,
    int dim,
    float eps
) {
    int warp_in_block = threadIdx.y;
    int lane = threadIdx.x;
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    if (row >= num_rows) return;

    const float* x_row = src + row * dim;
    float* y_row = dst + row * dim;

    if (dim == 128 &&
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(y_row) |
           reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(beta)) & 15u) == 0u)) {
        const float4 xv = reinterpret_cast<const float4*>(x_row)[lane];
        float sum = (xv.x + xv.y) + (xv.z + xv.w);
        float mean = warp_reduce_sum(sum) * (1.0f / 128.0f);
        float d0 = xv.x - mean;
        float d1 = xv.y - mean;
        float d2 = xv.z - mean;
        float d3 = xv.w - mean;
        float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
        float inv_std = rsqrtf(warp_reduce_sum(var_sum) * (1.0f / 128.0f) + eps);
        const float4 gv = reinterpret_cast<const float4*>(gamma)[lane];
        const float4 bv = reinterpret_cast<const float4*>(beta)[lane];
        float4 yv;
        yv.x = fmaf(d0 * inv_std, gv.x, bv.x);
        yv.y = fmaf(d1 * inv_std, gv.y, bv.y);
        yv.z = fmaf(d2 * inv_std, gv.z, bv.z);
        yv.w = fmaf(d3 * inv_std, gv.w, bv.w);
        reinterpret_cast<float4*>(y_row)[lane] = yv;
        return;
    }

    if (dim <= 256) {
        float vals[8];
        int k = 0;
        float sum = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float v = x_row[c];
            vals[k++] = v;
            sum += v;
        }
        float mean = warp_reduce_sum(sum) / static_cast<float>(dim);
        float var_sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            float d = vals[j] - mean;
            var_sum += d * d;
        }
        float inv_std = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(dim) + eps);
        int j = 0;
        for (int c = lane; c < dim; c += 32) {
            y_row[c] = (vals[j++] - mean) * inv_std * gamma[c] + beta[c];
        }
    } else {
        float sum = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            sum += x_row[c];
        }
        float mean = warp_reduce_sum(sum) / static_cast<float>(dim);
        float var_sum = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float d = x_row[c] - mean;
            var_sum += d * d;
        }
        float inv_std = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(dim) + eps);
        for (int c = lane; c < dim; c += 32) {
            y_row[c] = (x_row[c] - mean) * inv_std * gamma[c] + beta[c];
        }
    }
}

inline void launch_layernorm_f32(
    const float* src,
    const float* gamma,
    const float* beta,
    float* dst,
    int64_t num_rows,
    int dim,
    float eps,
    cudaStream_t stream
) {
    if (num_rows <= 0) return;
    constexpr int WARPS = 4;
    if (dim == 64 &&
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) |
           reinterpret_cast<uintptr_t>(gamma) | reinterpret_cast<uintptr_t>(beta)) & 15u) == 0u)) {
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((num_rows + 2 * WARPS - 1) / (2 * WARPS)));
        layernorm_h64_f4_kernel<<<grid, block, 0, stream>>>(src, gamma, beta, dst, num_rows, eps);
    } else {
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((num_rows + WARPS - 1) / WARPS));
        layernorm_f32_kernel<<<grid, block, 0, stream>>>(src, gamma, beta, dst, num_rows, dim, eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Zero-div 2D float4 bias + optional ReLU kernel (falls back cleanly for cols % 4 != 0)
__global__ void add_bias_2d_f4_kernel(
    float* __restrict__ data,
    const float* __restrict__ bias,
    int64_t num_rows,
    int cols4,
    bool do_relu
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= num_rows) return;
    float4* __restrict__ d4 = reinterpret_cast<float4*>(data + row * (cols4 << 2));
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(bias);
    for (int c = threadIdx.x; c < cols4; c += blockDim.x) {
        float4 v = d4[c];
        float4 b = b4[c];
        v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w;
        if (do_relu) {
            v.x = bbx_relu_f32(v.x);
            v.y = bbx_relu_f32(v.y);
            v.z = bbx_relu_f32(v.z);
            v.w = bbx_relu_f32(v.w);
        }
        d4[c] = v;
    }
}

__global__ void add_bias_2d_scalar_kernel(
    float* __restrict__ data,
    const float* __restrict__ bias,
    int64_t num_rows,
    int cols,
    bool do_relu
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= num_rows) return;
    float* __restrict__ row_p = data + row * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = row_p[c] + bias[c];
        row_p[c] = do_relu ? bbx_relu_f32(v) : v;
    }
}

inline void launch_add_bias_opt_relu(
    float* data,
    const float* bias,
    int64_t num_rows,
    int cols,
    bool do_relu,
    cudaStream_t stream
) {
    if (num_rows <= 0 || cols <= 0) return;
    const bool aligned16 =
        ((cols & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(data) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0u);
    if (aligned16) {
        const int cols4 = cols >> 2;
        const int tx = (cols4 >= 64) ? 64 : 32;
        const int ty = 256 / tx;
        dim3 block(tx, ty);
        dim3 grid(static_cast<unsigned int>((num_rows + ty - 1) / ty));
        add_bias_2d_f4_kernel<<<grid, block, 0, stream>>>(data, bias, num_rows, cols4, do_relu);
    } else {
        constexpr int tx = 32;
        constexpr int ty = 8;
        dim3 block(tx, ty);
        dim3 grid(static_cast<unsigned int>((num_rows + ty - 1) / ty));
        add_bias_2d_scalar_kernel<<<grid, block, 0, stream>>>(data, bias, num_rows, cols, do_relu);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

__global__ void fused_res_bias_ln_ln_h64_f4_kernel(
    const float* __restrict__ x_dst,
    const float* __restrict__ attn_nobias,
    const float* __restrict__ b_out,
    const float* __restrict__ g1,
    const float* __restrict__ b1,
    const float* __restrict__ g2,
    const float* __restrict__ b2,
    float* __restrict__ x1_out,
    float* __restrict__ ff_in_out,
    int64_t num_rows
) {
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int sub = lane & 15;
    const int64_t row = ((static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y) << 1) + half;
    if (row >= num_rows) return;
    const unsigned mask16 = half ? 0xffff0000u : 0x0000ffffu;

    const float4 av = reinterpret_cast<const float4*>(attn_nobias + row * 64)[sub];
    const float4 bo = reinterpret_cast<const float4*>(b_out)[sub];
    const float v0 = av.x + bo.x, v1 = av.y + bo.y, v2 = av.z + bo.z, v3 = av.w + bo.w;
    const float mean1 = subwarp16_reduce_sum_masked((v0 + v1) + (v2 + v3), mask16) * (1.0f / 64.0f);
    const float d0 = v0 - mean1, d1 = v1 - mean1, d2 = v2 - mean1, d3 = v3 - mean1;
    const float inv1 = rsqrtf(
        subwarp16_reduce_sum_masked(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))), mask16) * (1.0f / 64.0f) + 1e-5f);

    const float4 xv = reinterpret_cast<const float4*>(x_dst + row * 64)[sub];
    const float4 g1v = reinterpret_cast<const float4*>(g1)[sub];
    const float4 b1v = reinterpret_cast<const float4*>(b1)[sub];
    float4 x1v;
    x1v.x = xv.x + fmaf(d0 * inv1, g1v.x, b1v.x);
    x1v.y = xv.y + fmaf(d1 * inv1, g1v.y, b1v.y);
    x1v.z = xv.z + fmaf(d2 * inv1, g1v.z, b1v.z);
    x1v.w = xv.w + fmaf(d3 * inv1, g1v.w, b1v.w);
    reinterpret_cast<float4*>(x1_out + row * 64)[sub] = x1v;

    const float mean2 = subwarp16_reduce_sum_masked((x1v.x + x1v.y) + (x1v.z + x1v.w), mask16) * (1.0f / 64.0f);
    const float e0 = x1v.x - mean2, e1 = x1v.y - mean2, e2 = x1v.z - mean2, e3 = x1v.w - mean2;
    const float inv2 = rsqrtf(
        subwarp16_reduce_sum_masked(fmaf(e0, e0, fmaf(e1, e1, fmaf(e2, e2, e3 * e3))), mask16) * (1.0f / 64.0f) + 1e-5f);
    const float4 g2v = reinterpret_cast<const float4*>(g2)[sub];
    const float4 b2v = reinterpret_cast<const float4*>(b2)[sub];
    float4 ffv;
    ffv.x = fmaf(e0 * inv2, g2v.x, b2v.x);
    ffv.y = fmaf(e1 * inv2, g2v.y, b2v.y);
    ffv.z = fmaf(e2 * inv2, g2v.z, b2v.z);
    ffv.w = fmaf(e3 * inv2, g2v.w, b2v.w);
    reinterpret_cast<float4*>(ff_in_out + row * 64)[sub] = ffv;
}

__global__ void fused_res_bias_ln_h64_f4_kernel(
    const float* __restrict__ x1,
    const float* __restrict__ ff_nobias,
    const float* __restrict__ b_ff2,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int64_t num_rows
) {
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int sub = lane & 15;
    const int64_t row = ((static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y) << 1) + half;
    if (row >= num_rows) return;
    const unsigned mask16 = half ? 0xffff0000u : 0x0000ffffu;

    const float4 fv = reinterpret_cast<const float4*>(ff_nobias + row * 64)[sub];
    const float4 bf = reinterpret_cast<const float4*>(b_ff2)[sub];
    const float v0 = fv.x + bf.x, v1 = fv.y + bf.y, v2 = fv.z + bf.z, v3 = fv.w + bf.w;
    const float mean = subwarp16_reduce_sum_masked((v0 + v1) + (v2 + v3), mask16) * (1.0f / 64.0f);
    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float inv = rsqrtf(
        subwarp16_reduce_sum_masked(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))), mask16) * (1.0f / 64.0f) + 1e-5f);
    const float4 x1v = reinterpret_cast<const float4*>(x1 + row * 64)[sub];
    const float4 gv = reinterpret_cast<const float4*>(gamma)[sub];
    const float4 bv = reinterpret_cast<const float4*>(beta)[sub];
    float4 ov;
    ov.x = x1v.x + fmaf(d0 * inv, gv.x, bv.x);
    ov.y = x1v.y + fmaf(d1 * inv, gv.y, bv.y);
    ov.z = x1v.z + fmaf(d2 * inv, gv.z, bv.z);
    ov.w = x1v.w + fmaf(d3 * inv, gv.w, bv.w);
    reinterpret_cast<float4*>(out + row * 64)[sub] = ov;
}

// Fuses: attn_out += b_out -> LN(attn_out, g1, b1) -> x1 = x_dst + ln1 -> ff_in = LN(x1, g2, b2)
__global__ void fused_res_bias_ln_ln_kernel(
    const float* __restrict__ x_dst,
    const float* __restrict__ attn_nobias,
    const float* __restrict__ b_out,
    const float* __restrict__ g1,
    const float* __restrict__ b1,
    const float* __restrict__ g2,
    const float* __restrict__ b2,
    float* __restrict__ x1_out,
    float* __restrict__ ff_in_out,
    int64_t num_rows,
    int dim
) {
    int warp_in_block = threadIdx.y;
    int lane = threadIdx.x;
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    if (row >= num_rows) return;

    const float* x_row = x_dst + row * dim;
    const float* a_row = attn_nobias + row * dim;
    float* x1_row = x1_out + row * dim;
    float* ff_row = ff_in_out + row * dim;

    if (dim <= 256) {
        float vals[8];
        int k = 0;
        float sum1 = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float v = a_row[c] + b_out[c];
            vals[k++] = v;
            sum1 += v;
        }
        float mean1 = warp_reduce_sum(sum1) / static_cast<float>(dim);
        float var1 = 0.0f;
        for (int j = 0; j < k; ++j) {
            float d = vals[j] - mean1;
            var1 += d * d;
        }
        float inv1 = rsqrtf(warp_reduce_sum(var1) / static_cast<float>(dim) + 1e-5f);

        float sum2 = 0.0f;
        int j = 0;
        for (int c = lane; c < dim; c += 32) {
            float ln1 = (vals[j] - mean1) * inv1 * g1[c] + b1[c];
            float x1v = x_row[c] + ln1;
            x1_row[c] = x1v;
            vals[j++] = x1v;
            sum2 += x1v;
        }
        float mean2 = warp_reduce_sum(sum2) / static_cast<float>(dim);
        float var2 = 0.0f;
        for (int i = 0; i < k; ++i) {
            float d = vals[i] - mean2;
            var2 += d * d;
        }
        float inv2 = rsqrtf(warp_reduce_sum(var2) / static_cast<float>(dim) + 1e-5f);
        j = 0;
        for (int c = lane; c < dim; c += 32) {
            ff_row[c] = (vals[j++] - mean2) * inv2 * g2[c] + b2[c];
        }
    } else {
        float sum1 = 0.0f;
        for (int c = lane; c < dim; c += 32) sum1 += a_row[c] + b_out[c];
        float mean1 = warp_reduce_sum(sum1) / static_cast<float>(dim);
        float var1 = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float d = (a_row[c] + b_out[c]) - mean1;
            var1 += d * d;
        }
        float inv1 = rsqrtf(warp_reduce_sum(var1) / static_cast<float>(dim) + 1e-5f);
        float sum2 = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float x1v = x_row[c] + ((a_row[c] + b_out[c]) - mean1) * inv1 * g1[c] + b1[c];
            x1_row[c] = x1v;
            sum2 += x1v;
        }
        float mean2 = warp_reduce_sum(sum2) / static_cast<float>(dim);
        float var2 = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float d = x1_row[c] - mean2;
            var2 += d * d;
        }
        float inv2 = rsqrtf(warp_reduce_sum(var2) / static_cast<float>(dim) + 1e-5f);
        for (int c = lane; c < dim; c += 32) {
            ff_row[c] = (x1_row[c] - mean2) * inv2 * g2[c] + b2[c];
        }
    }
}

// Fuses: ff_out += b_ff2 -> LN(ff_out, g, b) -> out = x1 + ln
__global__ void fused_res_bias_ln_kernel(
    const float* __restrict__ x1,
    const float* __restrict__ ff_nobias,
    const float* __restrict__ b_ff2,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int64_t num_rows,
    int dim
) {
    int warp_in_block = threadIdx.y;
    int lane = threadIdx.x;
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    if (row >= num_rows) return;

    const float* x1_row = x1 + row * dim;
    const float* f_row = ff_nobias + row * dim;
    float* o_row = out + row * dim;

    if (dim <= 256) {
        float vals[8];
        int k = 0;
        float sum = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float v = f_row[c] + b_ff2[c];
            vals[k++] = v;
            sum += v;
        }
        float mean = warp_reduce_sum(sum) / static_cast<float>(dim);
        float var_sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            float d = vals[j] - mean;
            var_sum += d * d;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(dim) + 1e-5f);
        int j = 0;
        for (int c = lane; c < dim; c += 32) {
            o_row[c] = x1_row[c] + (vals[j++] - mean) * inv * gamma[c] + beta[c];
        }
    } else {
        float sum = 0.0f;
        for (int c = lane; c < dim; c += 32) sum += f_row[c] + b_ff2[c];
        float mean = warp_reduce_sum(sum) / static_cast<float>(dim);
        float var_sum = 0.0f;
        for (int c = lane; c < dim; c += 32) {
            float d = (f_row[c] + b_ff2[c]) - mean;
            var_sum += d * d;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(dim) + 1e-5f);
        for (int c = lane; c < dim; c += 32) {
            o_row[c] = x1_row[c] + ((f_row[c] + b_ff2[c]) - mean) * inv * gamma[c] + beta[c];
        }
    }
}

// Copy [hd .. 3*hd) from strided qkvgs_buf (N, 5*hd) into kv_cache[:, q] (N, T, 2*hd)
// Zero-div 2D float4-friendly copy kernel
__global__ void copy_kv_to_cache_slice_kernel(
    const float* __restrict__ qkvgs_buf,
    int64_t src_stride,
    int64_t src_col_off,
    float* __restrict__ kv_cache,
    int64_t cache_agent_stride,
    int64_t cache_q_off,
    int64_t num_agents,
    int hd2
) {
    int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (a >= num_agents) return;
    const float* __restrict__ src = qkvgs_buf + a * src_stride + src_col_off;
    float* __restrict__ dst = kv_cache + a * cache_agent_stride + cache_q_off;
    for (int c = threadIdx.x; c < hd2; c += blockDim.x) {
        dst[c] = src[c];
    }
}

// Transpose (A, B, D) <-> (B, A, D) with zero 64-bit divisions
__global__ void transpose_3d_01_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t A,
    int64_t B,
    int D
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= A * B) return;
    int64_t a = row / B;
    int64_t b = row - a * B;
    const float* __restrict__ srow = src + row * D;
    float* __restrict__ drow = dst + (b * A + a) * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        drow[c] = srow[c];
    }
}

}  // namespace

// ============================================================================
// 1. Exact 2-pass CUDA 2D radius / radius_graph (matches torch_cluster fmaf)
// ============================================================================

__device__ __forceinline__ int find_graph_idx(int64_t idx, const int64_t* __restrict__ ptr, int num_graphs) {
    int lo = 0;
    int hi = num_graphs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (ptr[mid] <= idx) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

__global__ void radius_2d_count_kernel(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const int64_t* __restrict__ ptr_x,
    const int64_t* __restrict__ ptr_y,
    int64_t* __restrict__ counts,
    int64_t num_y,
    int num_graphs,
    float r_sq,
    int max_num_neighbors,
    bool exclude_self
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_y) return;

    int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_y, num_graphs);
    int64_t xs = ptr_x[g];
    int64_t xe = ptr_x[g + 1];
    float y0 = y[i * 2];
    float y1 = y[i * 2 + 1];

    int cnt = 0;
    for (int64_t j = xs; j < xe; ++j) {
        if (exclude_self && j == i) continue;
        float dx = x[j * 2] - y0;
        float dy = x[j * 2 + 1] - y1;
        float d2 = fmaf(dy, dy, dx * dx);
        if (d2 < r_sq) {
            ++cnt;
            if (max_num_neighbors > 0 && cnt >= max_num_neighbors) {
                break;
            }
        }
    }
    counts[i] = cnt;
}

__global__ void radius_2d_fill_kernel(
    const float* __restrict__ x,
    const float* __restrict__ y,
    const int64_t* __restrict__ ptr_x,
    const int64_t* __restrict__ ptr_y,
    const int64_t* __restrict__ offsets,
    int64_t* __restrict__ out_row,
    int64_t* __restrict__ out_col,
    int64_t num_y,
    int num_graphs,
    float r_sq,
    int max_num_neighbors,
    bool exclude_self,
    bool swap_out
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_y) return;

    int64_t start = (i == 0) ? 0 : offsets[i - 1];
    int64_t end = offsets[i];
    if (start == end) return;

    int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_y, num_graphs);
    int64_t xs = ptr_x[g];
    int64_t xe = ptr_x[g + 1];
    float y0 = y[i * 2];
    float y1 = y[i * 2 + 1];

    int64_t pos = start;
    for (int64_t j = xs; j < xe; ++j) {
        if (exclude_self && j == i) continue;
        float dx = x[j * 2] - y0;
        float dy = x[j * 2 + 1] - y1;
        float d2 = fmaf(dy, dy, dx * dx);
        if (d2 < r_sq) {
            if (swap_out) {
                out_row[pos] = j;
                out_col[pos] = i;
            } else {
                out_row[pos] = i;
                out_col[pos] = j;
            }
            ++pos;
            if (pos >= end) break;
        }
    }
}

torch::Tensor radius_2d_cuda(
    torch::Tensor x,
    torch::Tensor y,
    torch::Tensor ptr_x,
    torch::Tensor ptr_y,
    double r,
    int64_t max_num_neighbors,
    bool exclude_self,
    bool swap_out
) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda() && ptr_x.is_cuda() && ptr_y.is_cuda(),
                "radius_2d_cuda requires CUDA tensors");
    const auto dev = x.device();
    TORCH_CHECK(y.device() == dev && ptr_x.device() == dev && ptr_y.device() == dev,
                "radius_2d_cuda requires all tensors on the same CUDA device");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && y.dtype() == torch::kFloat32, "float32 required");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 2 && y.dim() == 2 && y.size(1) == 2, "2D (N, 2) required");
    TORCH_CHECK(ptr_x.dim() == 1 && ptr_y.dim() == 1 && ptr_x.size(0) == ptr_y.size(0) && ptr_x.size(0) >= 1,
                "ptr_x and ptr_y must be 1D with matching length >= 1");
    c10::cuda::CUDAGuard device_guard(dev);

    auto x_c = x.contiguous();
    auto y_c = y.contiguous();
    auto px_c = ptr_x.to(torch::kInt64).contiguous();
    auto py_c = ptr_y.to(torch::kInt64).contiguous();

    int64_t num_y = y_c.size(0);
    int num_graphs = static_cast<int>(px_c.size(0) - 1);
    auto opts_i64 = x_c.options().dtype(torch::kInt64);

    if (num_y == 0 || x_c.size(0) == 0 || num_graphs <= 0 || !(r > 0.0)) {
        return torch::empty({2, 0}, opts_i64);
    }

    auto counts = torch::empty({num_y}, opts_i64);
    float r_sq = static_cast<float>(r) * static_cast<float>(r);
    int threads = 256;
    int blocks = static_cast<int>((num_y + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    radius_2d_count_kernel<<<blocks, threads, 0, stream>>>(
        x_c.data_ptr<float>(),
        y_c.data_ptr<float>(),
        px_c.data_ptr<int64_t>(),
        py_c.data_ptr<int64_t>(),
        counts.data_ptr<int64_t>(),
        num_y,
        num_graphs,
        r_sq,
        static_cast<int>(max_num_neighbors),
        exclude_self
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto offsets = counts.cumsum(0);
    int64_t total_edges = offsets[num_y - 1].item<int64_t>();
    auto out = torch::empty({2, total_edges}, opts_i64);
    if (total_edges == 0) {
        return out;
    }

    radius_2d_fill_kernel<<<blocks, threads, 0, stream>>>(
        x_c.data_ptr<float>(),
        y_c.data_ptr<float>(),
        px_c.data_ptr<int64_t>(),
        py_c.data_ptr<int64_t>(),
        offsets.data_ptr<int64_t>(),
        out[0].data_ptr<int64_t>(),
        out[1].data_ptr<int64_t>(),
        num_y,
        num_graphs,
        r_sq,
        static_cast<int>(max_num_neighbors),
        exclude_self,
        swap_out
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// ============================================================================
// 1b. Fused 2-pass Radius -> CSR + Relative Geometry Features (dist, bearing, dhead)
// Warp-per-dst (32 lanes scan consecutive src nodes -> 100% coalesced 128B loads,
// fills all 128 SMs even at small batch sizes, bit-exact ascending j order via
// __ballot_sync + __popc prefix scan).
// ============================================================================

__global__ void radius_2d_count_warp_kernel(
    const float* __restrict__ pos_src,
    const float* __restrict__ pos_dst,
    const int64_t* __restrict__ ptr_src,
    const int64_t* __restrict__ ptr_dst,
    int32_t* __restrict__ counts,
    int64_t num_dst,
    int num_graphs,
    int pos_dim_s,
    int pos_dim_d,
    float r_sq,
    int max_num_neighbors,
    bool exclude_self
) {
    const int lane = threadIdx.x;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (i >= num_dst) return;

    int64_t xs = 0, xe = 0;
    float y0 = 0.0f, y1 = 0.0f;
    if (lane == 0) {
        const int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_dst, num_graphs);
        xs = ptr_src[g];
        xe = ptr_src[g + 1];
        y0 = pos_dst[i * pos_dim_d];
        y1 = pos_dst[i * pos_dim_d + 1];
    }
    xs = __shfl_sync(0xffffffffu, xs, 0);
    xe = __shfl_sync(0xffffffffu, xe, 0);
    y0 = __shfl_sync(0xffffffffu, y0, 0);
    y1 = __shfl_sync(0xffffffffu, y1, 0);

    const bool use_f2 = (pos_dim_s == 2) && ((reinterpret_cast<uintptr_t>(pos_src) & 7u) == 0u);
    const float2* __restrict__ pos_src_f2 = reinterpret_cast<const float2*>(pos_src);

    int cnt = 0;
    for (int64_t base = xs; base < xe; base += 32) {
        const int64_t j = base + lane;
        bool hit = false;
        if (j < xe && !(exclude_self && j == i)) {
            float sx, sy;
            if (use_f2) {
                const float2 p = pos_src_f2[j];
                sx = p.x;
                sy = p.y;
            } else {
                sx = pos_src[j * pos_dim_s];
                sy = pos_src[j * pos_dim_s + 1];
            }
            const float dx = sx - y0;
            const float dy = sy - y1;
            const float d2 = fmaf(dy, dy, dx * dx);
            hit = (d2 < r_sq);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (mask) {
            cnt += __popc(mask);
            if (max_num_neighbors > 0 && cnt >= max_num_neighbors) {
                cnt = max_num_neighbors;
                break;
            }
        }
    }
    if (lane == 0) {
        counts[i] = cnt;
    }
}

__global__ void radius_2d_csr_rel_feat_fill_warp_kernel(
    const float* __restrict__ pos_src,
    const float* __restrict__ head_src,
    const float* __restrict__ pos_dst,
    const float* __restrict__ head_dst,
    const float* __restrict__ head_vec_dst,
    const int64_t* __restrict__ ptr_src,
    const int64_t* __restrict__ ptr_dst,
    const int32_t* __restrict__ dst_ptr,
    int32_t* __restrict__ out_src,
    float* __restrict__ out_feat,
    int64_t num_dst,
    int num_graphs,
    int pos_dim_s,
    int pos_dim_d,
    float r_sq,
    bool exclude_self
) {
    const int lane = threadIdx.x;
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (i >= num_dst) return;

    int32_t pos = 0, end = 0;
    if (lane == 0) {
        pos = dst_ptr[i];
        end = dst_ptr[i + 1];
    }
    pos = __shfl_sync(0xffffffffu, pos, 0);
    end = __shfl_sync(0xffffffffu, end, 0);
    if (pos >= end) return;

    int64_t xs = 0, xe = 0;
    float y0 = 0.0f, y1 = 0.0f, h_dst = 0.0f, hvx = 0.0f, hvy = 0.0f;
    if (lane == 0) {
        const int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_dst, num_graphs);
        xs = ptr_src[g];
        xe = ptr_src[g + 1];
        y0 = pos_dst[i * pos_dim_d];
        y1 = pos_dst[i * pos_dim_d + 1];
        h_dst = head_dst[i];
        hvx = head_vec_dst[i * 2];
        hvy = head_vec_dst[i * 2 + 1];
    }
    xs = __shfl_sync(0xffffffffu, xs, 0);
    xe = __shfl_sync(0xffffffffu, xe, 0);
    y0 = __shfl_sync(0xffffffffu, y0, 0);
    y1 = __shfl_sync(0xffffffffu, y1, 0);
    h_dst = __shfl_sync(0xffffffffu, h_dst, 0);
    hvx = __shfl_sync(0xffffffffu, hvx, 0);
    hvy = __shfl_sync(0xffffffffu, hvy, 0);

    const bool use_f2 = (pos_dim_s == 2) && ((reinterpret_cast<uintptr_t>(pos_src) & 7u) == 0u);
    const float2* __restrict__ pos_src_f2 = reinterpret_cast<const float2*>(pos_src);
    const unsigned lane_mask_lt = (1u << lane) - 1u;

    for (int64_t base = xs; base < xe; base += 32) {
        const int64_t j = base + lane;
        bool hit = false;
        float dx = 0.0f, dy = 0.0f;
        if (j < xe && !(exclude_self && j == i)) {
            float sx, sy;
            if (use_f2) {
                const float2 p = pos_src_f2[j];
                sx = p.x;
                sy = p.y;
            } else {
                sx = pos_src[j * pos_dim_s];
                sy = pos_src[j * pos_dim_s + 1];
            }
            dx = sx - y0;
            dy = sy - y1;
            const float d2 = fmaf(dy, dy, dx * dx);
            hit = (d2 < r_sq);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (mask) {
            const int prefix = __popc(mask & lane_mask_lt);
            const int32_t out_idx = pos + prefix;
            if (hit && out_idx < end) {
                out_src[out_idx] = static_cast<int32_t>(j);
                const float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
                const float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
                const float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
                const float bearing = atan2f(cross, dot);
                const float rel_h = wrap_angle_f32(head_src[j] - h_dst);
                const int64_t foff = static_cast<int64_t>(out_idx) * 3;
                out_feat[foff + 0] = dist;
                out_feat[foff + 1] = bearing;
                out_feat[foff + 2] = rel_h;
            }
            pos += __popc(mask);
            if (pos >= end) break;
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> radius_2d_csr_rel_feat_cuda(
    torch::Tensor pos_src,
    torch::Tensor head_src,
    torch::Tensor pos_dst,
    torch::Tensor head_dst,
    torch::Tensor head_vec_dst,
    torch::Tensor ptr_src,
    torch::Tensor ptr_dst,
    double r,
    int64_t max_num_neighbors,
    bool exclude_self
) {
    TORCH_CHECK(pos_src.is_cuda() && head_src.is_cuda() && pos_dst.is_cuda() &&
                head_dst.is_cuda() && head_vec_dst.is_cuda() && ptr_src.is_cuda() && ptr_dst.is_cuda(),
                "radius_2d_csr_rel_feat_cuda requires CUDA tensors");
    const auto dev = pos_dst.device();
    TORCH_CHECK(pos_src.device() == dev && head_src.device() == dev && head_dst.device() == dev &&
                head_vec_dst.device() == dev && ptr_src.device() == dev && ptr_dst.device() == dev,
                "radius_2d_csr_rel_feat_cuda requires all tensors on the same CUDA device");
    TORCH_CHECK(pos_src.dim() == 2 && pos_src.size(1) >= 2, "pos_src must be (M, >=2)");
    TORCH_CHECK(pos_dst.dim() == 2 && pos_dst.size(1) >= 2, "pos_dst must be (N, >=2)");
    TORCH_CHECK(head_src.dim() == 1 && head_src.size(0) == pos_src.size(0), "head_src shape mismatch");
    TORCH_CHECK(head_dst.dim() == 1 && head_dst.size(0) == pos_dst.size(0), "head_dst shape mismatch");
    TORCH_CHECK(head_vec_dst.dim() == 2 && head_vec_dst.size(0) == pos_dst.size(0) && head_vec_dst.size(1) == 2,
                "head_vec_dst shape mismatch");
    TORCH_CHECK(ptr_src.dim() == 1 && ptr_dst.dim() == 1 && ptr_src.size(0) == ptr_dst.size(0) && ptr_src.size(0) >= 1,
                "ptr_src and ptr_dst must be 1D with matching length >= 1");
    c10::cuda::CUDAGuard device_guard(dev);

    auto ps = ensure_f32_contig(pos_src);
    auto hs = ensure_f32_contig(head_src);
    auto pd = ensure_f32_contig(pos_dst);
    auto hd_t = ensure_f32_contig(head_dst);
    auto hvd = ensure_f32_contig(head_vec_dst);
    auto ptrs = ensure_i64_contig(ptr_src);
    auto ptrd = ensure_i64_contig(ptr_dst);

    int64_t num_dst = pd.size(0);
    int num_graphs = static_cast<int>(ptrs.size(0) - 1);
    int pos_dim_s = static_cast<int>(ps.size(1));
    int pos_dim_d = static_cast<int>(pd.size(1));
    auto opts_i32 = pd.options().dtype(torch::kInt32);
    auto opts_f32 = pd.options().dtype(torch::kFloat32);

    auto dst_ptr = torch::zeros({num_dst + 1}, opts_i32);
    if (num_dst == 0 || ps.size(0) == 0 || num_graphs <= 0 || !(r > 0.0)) {
        return std::make_tuple(dst_ptr, torch::empty({0}, opts_i32), torch::empty({0, 3}, opts_f32));
    }

    auto counts = torch::empty({num_dst}, opts_i32);
    float r_sq = static_cast<float>(r) * static_cast<float>(r);
    constexpr int R_WARPS = 4;
    dim3 rblock(32, R_WARPS);
    dim3 rgrid(static_cast<unsigned int>((num_dst + R_WARPS - 1) / R_WARPS));
    auto stream = at::cuda::getCurrentCUDAStream();

    radius_2d_count_warp_kernel<<<rgrid, rblock, 0, stream>>>(
        ps.data_ptr<float>(),
        pd.data_ptr<float>(),
        ptrs.data_ptr<int64_t>(),
        ptrd.data_ptr<int64_t>(),
        counts.data_ptr<int32_t>(),
        num_dst,
        num_graphs,
        pos_dim_s,
        pos_dim_d,
        r_sq,
        static_cast<int>(max_num_neighbors),
        exclude_self
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto dst_tail = dst_ptr.narrow(0, 1, num_dst);
    at::cumsum_out(dst_tail, counts, 0);
    int64_t total_edges = static_cast<int64_t>(dst_ptr[num_dst].item<int32_t>());
    auto out_src = torch::empty({total_edges}, opts_i32);
    auto out_feat = torch::empty({total_edges, 3}, opts_f32);
    if (total_edges == 0) {
        return std::make_tuple(dst_ptr, out_src, out_feat);
    }

    radius_2d_csr_rel_feat_fill_warp_kernel<<<rgrid, rblock, 0, stream>>>(
        ps.data_ptr<float>(),
        hs.data_ptr<float>(),
        pd.data_ptr<float>(),
        hd_t.data_ptr<float>(),
        hvd.data_ptr<float>(),
        ptrs.data_ptr<int64_t>(),
        ptrd.data_ptr<int64_t>(),
        dst_ptr.data_ptr<int32_t>(),
        out_src.data_ptr<int32_t>(),
        out_feat.data_ptr<float>(),
        num_dst,
        num_graphs,
        pos_dim_s,
        pos_dim_d,
        r_sq,
        exclude_self
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(dst_ptr, out_src, out_feat);
}

// ============================================================================
// 1c. Fused Temporal Window -> CSR + 4-dim Relative Geometry Features
// ============================================================================

__global__ void temporal_count_kernel(
    const bool* __restrict__ mask_win,
    int32_t* __restrict__ counts,
    int64_t num_agents,
    int win_len
) {
    int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= num_agents) return;
    const bool* row = mask_win + a * win_len;
    int cnt = 0;
    for (int r = 0; r < win_len; ++r) {
        cnt += row[r] ? 1 : 0;
    }
    counts[a] = cnt;
}

__global__ void temporal_csr_rel_feat_fill_kernel(
    const bool* __restrict__ mask_win,
    const float* __restrict__ pos_a,       // (N, T, pos_dim >= 2)
    const float* __restrict__ head_a,      // (N, T)
    const float* __restrict__ head_vec_q,  // (N, 2)
    const int32_t* __restrict__ dst_ptr,
    int32_t* __restrict__ out_src,
    float* __restrict__ out_feat,
    int64_t num_agents,
    int num_tokens,
    int pos_dim,
    int r_start,
    int q,
    int win_len
) {
    int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= num_agents) return;

    int32_t start = dst_ptr[a];
    int32_t end = dst_ptr[a + 1];
    if (start == end) return;

    const bool* mrow = mask_win + a * win_len;
    const float* prow = pos_a + a * num_tokens * pos_dim;
    const float* hrow = head_a + a * num_tokens;

    float qx = prow[q * pos_dim + 0];
    float qy = prow[q * pos_dim + 1];
    float hq = hrow[q];
    float hvx = head_vec_q[a * 2 + 0];
    float hvy = head_vec_q[a * 2 + 1];

    int32_t pos = start;
    for (int rel_r = 0; rel_r < win_len; ++rel_r) {
        if (!mrow[rel_r]) continue;
        int abs_r = r_start + rel_r;
        float dx = prow[abs_r * pos_dim + 0] - qx;
        float dy = prow[abs_r * pos_dim + 1] - qy;
        float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
        float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
        float bearing = atan2f(cross, dot);
        float rel_h = wrap_angle_f32(hrow[abs_r] - hq);
        out_src[pos] = static_cast<int32_t>(a * win_len + rel_r);
        int64_t foff = static_cast<int64_t>(pos) * 4;
        out_feat[foff + 0] = dist;
        out_feat[foff + 1] = bearing;
        out_feat[foff + 2] = rel_h;
        out_feat[foff + 3] = static_cast<float>(abs_r - q);
        ++pos;
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> temporal_csr_rel_feat_cuda(
    torch::Tensor mask_win,
    torch::Tensor pos_a,
    torch::Tensor head_a,
    torch::Tensor head_vec_q,
    int64_t r_start,
    int64_t q
) {
    TORCH_CHECK(mask_win.is_cuda() && pos_a.is_cuda(), "temporal_csr_rel_feat_cuda requires CUDA tensors");
    TORCH_CHECK(pos_a.dim() == 3 && pos_a.size(2) >= 2, "pos_a must be (N, T, >=2)");
    c10::cuda::CUDAGuard device_guard(pos_a.device());

    auto mw = mask_win.to(torch::kBool).contiguous();
    auto pa = pos_a.to(torch::kFloat32).contiguous();
    auto ha = head_a.to(torch::kFloat32).contiguous();
    auto hvq = head_vec_q.to(torch::kFloat32).contiguous();

    int64_t num_agents = mw.size(0);
    int64_t win_len = mw.size(1);
    int64_t num_tokens = pa.size(1);
    int pos_dim = static_cast<int>(pa.size(2));
    auto opts_i32 = pa.options().dtype(torch::kInt32);
    auto opts_f32 = pa.options().dtype(torch::kFloat32);

    auto dst_ptr = torch::zeros({num_agents + 1}, opts_i32);
    if (num_agents == 0 || win_len == 0) {
        return std::make_tuple(dst_ptr, torch::empty({0}, opts_i32), torch::empty({0, 4}, opts_f32));
    }

    auto counts = torch::empty({num_agents}, opts_i32);
    int threads = 256;
    int blocks = static_cast<int>((num_agents + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    temporal_count_kernel<<<blocks, threads, 0, stream>>>(
        mw.data_ptr<bool>(), counts.data_ptr<int32_t>(), num_agents, static_cast<int>(win_len)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto dst_tail = dst_ptr.narrow(0, 1, num_agents);
    at::cumsum_out(dst_tail, counts, 0);
    int64_t total_edges = static_cast<int64_t>(dst_ptr[num_agents].item<int32_t>());
    auto out_src = torch::empty({total_edges}, opts_i32);
    auto out_feat = torch::empty({total_edges, 4}, opts_f32);
    if (total_edges == 0) {
        return std::make_tuple(dst_ptr, out_src, out_feat);
    }

    temporal_csr_rel_feat_fill_kernel<<<blocks, threads, 0, stream>>>(
        mw.data_ptr<bool>(),
        pa.data_ptr<float>(),
        ha.data_ptr<float>(),
        hvq.data_ptr<float>(),
        dst_ptr.data_ptr<int32_t>(),
        out_src.data_ptr<int32_t>(),
        out_feat.data_ptr<float>(),
        num_agents,
        static_cast<int>(num_tokens),
        pos_dim,
        static_cast<int>(r_start),
        static_cast<int>(q),
        static_cast<int>(win_len)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(dst_ptr, out_src, out_feat);
}

// ============================================================================
// 1c-bis. Single-Sync Combined Step Edge Builder (temporal + a2a + pl2a)
// Launches all 3 count+cumsum passes asynchronously and performs ONE single
// 12-byte D2H sync per step instead of 3 (3x fewer CPU-GPU stalls).
// ============================================================================
__global__ void gather_3_i32_kernel(
    const int32_t* __restrict__ p0, int64_t idx0,
    const int32_t* __restrict__ p1, int64_t idx1,
    const int32_t* __restrict__ p2, int64_t idx2,
    int32_t* __restrict__ out3
) {
    out3[0] = (p0 != nullptr) ? p0[idx0] : 0;
    out3[1] = (p1 != nullptr) ? p1[idx1] : 0;
    out3[2] = (p2 != nullptr) ? p2[idx2] : 0;
}

std::vector<torch::Tensor> smart_step_edges_cuda(
    torch::Tensor mask_win,
    torch::Tensor pos_a,
    torch::Tensor head_a,
    torch::Tensor pos_q,
    torch::Tensor head_q,
    torch::Tensor head_vec_q,
    torch::Tensor pos_pl,
    torch::Tensor orient_pl,
    torch::Tensor ptr_agent,
    torch::Tensor ptr_pl,
    int64_t r_start,
    int64_t q,
    double a2a_radius,
    int64_t a2a_max_neighbors,
    double pl2a_radius,
    int64_t pl2a_max_neighbors
) {
    TORCH_CHECK(mask_win.is_cuda() && pos_a.is_cuda() && head_a.is_cuda() &&
                pos_q.is_cuda() && head_q.is_cuda() && head_vec_q.is_cuda() &&
                pos_pl.is_cuda() && orient_pl.is_cuda() && ptr_agent.is_cuda() && ptr_pl.is_cuda(),
                "smart_step_edges_cuda requires CUDA tensors");
    TORCH_CHECK(pos_a.dim() == 3 && pos_a.size(2) >= 2, "pos_a must be (N, T, >=2)");
    TORCH_CHECK(head_a.dim() == 2 && head_a.size(0) == pos_a.size(0) && head_a.size(1) == pos_a.size(1), "head_a shape mismatch");
    TORCH_CHECK(pos_q.dim() == 2 && pos_q.size(0) == pos_a.size(0) && pos_q.size(1) >= 2, "pos_q must be (N, >=2)");
    TORCH_CHECK(head_q.dim() == 1 && head_q.size(0) == pos_q.size(0), "head_q shape mismatch");
    TORCH_CHECK(head_vec_q.dim() == 2 && head_vec_q.size(0) == pos_q.size(0) && head_vec_q.size(1) == 2, "head_vec_q shape mismatch");
    TORCH_CHECK(pos_pl.dim() == 2 && pos_pl.size(1) >= 2, "pos_pl must be (M, >=2)");
    TORCH_CHECK(orient_pl.dim() == 1 && orient_pl.size(0) == pos_pl.size(0), "orient_pl shape mismatch");
    TORCH_CHECK(ptr_agent.dim() == 1 && ptr_pl.dim() == 1 && ptr_agent.size(0) == ptr_pl.size(0) && ptr_agent.size(0) >= 2,
                "ptr_agent and ptr_pl must be 1D with matching length >= 2");
    TORCH_CHECK(mask_win.dim() == 2 && mask_win.size(0) == pos_q.size(0), "mask_win shape mismatch");
    TORCH_CHECK(r_start >= 0 && q >= r_start && q < pos_a.size(1) && r_start + mask_win.size(1) <= pos_a.size(1),
                "Invalid r_start / q / mask_win bounds");
    c10::cuda::CUDAGuard device_guard(pos_q.device());

    auto mw = (mask_win.scalar_type() == torch::kBool && mask_win.is_contiguous())
        ? mask_win : mask_win.to(torch::kBool).contiguous();
    auto pa = ensure_f32_contig(pos_a);
    auto ha = ensure_f32_contig(head_a);
    auto pq = ensure_f32_contig(pos_q);
    auto hq = ensure_f32_contig(head_q);
    auto hvq = ensure_f32_contig(head_vec_q);
    auto ppl = ensure_f32_contig(pos_pl);
    auto opl = ensure_f32_contig(orient_pl);
    auto ptra = ensure_i64_contig(ptr_agent);
    auto ptrp = ensure_i64_contig(ptr_pl);

    const int64_t N = pq.size(0);
    const int64_t M = ppl.size(0);
    const int64_t win_len = mw.size(1);
    const int64_t num_tokens = pa.size(1);
    const int num_graphs = static_cast<int>(ptra.size(0) - 1);
    const int pos_dim_a = static_cast<int>(pa.size(2));
    const int pos_dim_q = static_cast<int>(pq.size(1));
    const int pos_dim_pl = static_cast<int>(ppl.size(1));
    auto opts_i32 = pq.options().dtype(torch::kInt32);
    auto opts_f32 = pq.options().dtype(torch::kFloat32);

    auto dst_ptr_t = torch::zeros({N + 1}, opts_i32);
    auto dst_ptr_a = torch::zeros({N + 1}, opts_i32);
    auto dst_ptr_p = torch::zeros({N + 1}, opts_i32);

    if (N == 0 || num_graphs <= 0) {
        auto e0_i = torch::empty({0}, opts_i32);
        return {
            dst_ptr_t, e0_i, torch::empty({0, 4}, opts_f32),
            dst_ptr_a, e0_i, torch::empty({0, 3}, opts_f32),
            dst_ptr_p, e0_i, torch::empty({0, 3}, opts_f32),
        };
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((N + threads - 1) / threads);
    constexpr int R_WARPS = 4;
    dim3 rblock(32, R_WARPS);
    dim3 rgrid(static_cast<unsigned int>((N + R_WARPS - 1) / R_WARPS));
    const float r_a2a_sq = (a2a_radius > 0.0) ? (static_cast<float>(a2a_radius) * static_cast<float>(a2a_radius)) : 0.0f;
    const float r_pl2a_sq = (pl2a_radius > 0.0) ? (static_cast<float>(pl2a_radius) * static_cast<float>(pl2a_radius)) : 0.0f;

    // 1. All 3 count + cumsum passes queued back-to-back with ZERO host syncs
    auto counts_t = torch::empty({N}, opts_i32);
    auto counts_a = torch::empty({N}, opts_i32);
    auto counts_p = torch::empty({N}, opts_i32);

    if (win_len > 0) {
        temporal_count_kernel<<<blocks, threads, 0, stream>>>(
            mw.data_ptr<bool>(), counts_t.data_ptr<int32_t>(), N, static_cast<int>(win_len)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto tail_t = dst_ptr_t.narrow(0, 1, N);
        at::cumsum_out(tail_t, counts_t, 0);
    }

    if (r_a2a_sq > 0.0f) {
        radius_2d_count_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            pq.data_ptr<float>(), pq.data_ptr<float>(),
            ptra.data_ptr<int64_t>(), ptra.data_ptr<int64_t>(),
            counts_a.data_ptr<int32_t>(), N, num_graphs, pos_dim_q, pos_dim_q,
            r_a2a_sq, static_cast<int>(a2a_max_neighbors), true
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto tail_a = dst_ptr_a.narrow(0, 1, N);
        at::cumsum_out(tail_a, counts_a, 0);
    }

    if (M > 0 && r_pl2a_sq > 0.0f) {
        radius_2d_count_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            ppl.data_ptr<float>(), pq.data_ptr<float>(),
            ptrp.data_ptr<int64_t>(), ptra.data_ptr<int64_t>(),
            counts_p.data_ptr<int32_t>(), N, num_graphs, pos_dim_pl, pos_dim_q,
            r_pl2a_sq, static_cast<int>(pl2a_max_neighbors), false
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        auto tail_p = dst_ptr_p.narrow(0, 1, N);
        at::cumsum_out(tail_p, counts_p, 0);
    }

    // 2. ONE single 12-byte D2H sync for all 3 edge totals
    auto totals_dev = torch::empty({3}, opts_i32);
    gather_3_i32_kernel<<<1, 1, 0, stream>>>(
        win_len > 0 ? dst_ptr_t.data_ptr<int32_t>() : nullptr, N,
        dst_ptr_a.data_ptr<int32_t>(), N,
        M > 0 ? dst_ptr_p.data_ptr<int32_t>() : nullptr, N,
        totals_dev.data_ptr<int32_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    int32_t h_totals[3] = {0, 0, 0};
    C10_CUDA_CHECK(cudaMemcpyAsync(h_totals, totals_dev.data_ptr<int32_t>(), 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));

    const int64_t e_t = static_cast<int64_t>(h_totals[0]);
    const int64_t e_a = static_cast<int64_t>(h_totals[1]);
    const int64_t e_p = static_cast<int64_t>(h_totals[2]);

    // 3. Allocate all 3 edge outputs & launch all 3 fill kernels back-to-back
    auto src_t = torch::empty({e_t}, opts_i32);
    auto rel_t = torch::empty({e_t, 4}, opts_f32);
    if (e_t > 0) {
        temporal_csr_rel_feat_fill_kernel<<<blocks, threads, 0, stream>>>(
            mw.data_ptr<bool>(), pa.data_ptr<float>(), ha.data_ptr<float>(), hvq.data_ptr<float>(),
            dst_ptr_t.data_ptr<int32_t>(), src_t.data_ptr<int32_t>(), rel_t.data_ptr<float>(),
            N, static_cast<int>(num_tokens), pos_dim_a, static_cast<int>(r_start), static_cast<int>(q), static_cast<int>(win_len)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto src_a = torch::empty({e_a}, opts_i32);
    auto rel_a = torch::empty({e_a, 3}, opts_f32);
    if (e_a > 0) {
        radius_2d_csr_rel_feat_fill_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            pq.data_ptr<float>(), hq.data_ptr<float>(),
            pq.data_ptr<float>(), hq.data_ptr<float>(), hvq.data_ptr<float>(),
            ptra.data_ptr<int64_t>(), ptra.data_ptr<int64_t>(),
            dst_ptr_a.data_ptr<int32_t>(), src_a.data_ptr<int32_t>(), rel_a.data_ptr<float>(),
            N, num_graphs, pos_dim_q, pos_dim_q, r_a2a_sq, true
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto src_p = torch::empty({e_p}, opts_i32);
    auto rel_p = torch::empty({e_p, 3}, opts_f32);
    if (e_p > 0) {
        radius_2d_csr_rel_feat_fill_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            ppl.data_ptr<float>(), opl.data_ptr<float>(),
            pq.data_ptr<float>(), hq.data_ptr<float>(), hvq.data_ptr<float>(),
            ptrp.data_ptr<int64_t>(), ptra.data_ptr<int64_t>(),
            dst_ptr_p.data_ptr<int32_t>(), src_p.data_ptr<int32_t>(), rel_p.data_ptr<float>(),
            N, num_graphs, pos_dim_pl, pos_dim_q, r_pl2a_sq, false
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {dst_ptr_t, src_t, rel_t, dst_ptr_a, src_a, rel_a, dst_ptr_p, src_p, rel_p};
}

// ============================================================================
// 1c-bis. Fused t == 0 multi-step (H_tok) edge builder:
// Eliminates Python build_temporal_edge / build_interaction_edge / build_map2agent_edge,
// pos_pl.repeat(H_tok, 1), dense_to_sparse, subgraph, 3x build_csr, and 3x index_select
// with ONE single 12-byte D2H sync for all 3 edge totals!
// ============================================================================

__global__ void t0_temporal_count_kernel(
    const bool* __restrict__ mask_h,  // (N, H_tok)
    int32_t* __restrict__ counts,     // (N * H_tok,)
    int64_t N,
    int H_tok,
    int t_window
) {
    const int64_t dst = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_flat = N * H_tok;
    if (dst >= n_flat) return;
    const int64_t n = dst / H_tok;
    const int q_h = static_cast<int>(dst - n * H_tok);
    const bool* mrow = mask_h + n * H_tok;
    if (!mrow[q_h]) {
        counts[dst] = 0;
        return;
    }
    const int r0 = (q_h > t_window) ? (q_h - t_window) : 0;
    int cnt = 0;
    for (int r_h = r0; r_h < q_h; ++r_h) {
        if (mrow[r_h]) ++cnt;
    }
    counts[dst] = cnt;
}

__global__ void t0_temporal_fill_kernel(
    const bool* __restrict__ mask_h,      // (N, H_tok)
    const float* __restrict__ pos_h,      // (N, H_tok, pos_dim)
    const float* __restrict__ head_h,     // (N, H_tok)
    const float* __restrict__ head_vec_h, // (N, H_tok, 2)
    const int32_t* __restrict__ dst_ptr,  // (N * H_tok + 1,)
    int32_t* __restrict__ out_src,
    float* __restrict__ out_feat,         // (E_t, 4)
    int64_t N,
    int H_tok,
    int pos_dim,
    int t_window
) {
    const int64_t dst = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_flat = N * H_tok;
    if (dst >= n_flat) return;
    int32_t pos = dst_ptr[dst];
    const int32_t end = dst_ptr[dst + 1];
    if (pos >= end) return;

    const int64_t n = dst / H_tok;
    const int q_h = static_cast<int>(dst - n * H_tok);
    const bool* mrow = mask_h + n * H_tok;
    const float* prow = pos_h + n * H_tok * pos_dim;
    const float* hrow = head_h + n * H_tok;
    const float qx = prow[q_h * pos_dim + 0];
    const float qy = prow[q_h * pos_dim + 1];
    const float qh = hrow[q_h];
    const float hvx = head_vec_h[dst * 2 + 0];
    const float hvy = head_vec_h[dst * 2 + 1];
    const int r0 = (q_h > t_window) ? (q_h - t_window) : 0;

    for (int r_h = r0; r_h < q_h && pos < end; ++r_h) {
        if (!mrow[r_h]) continue;
        const float dx = prow[r_h * pos_dim + 0] - qx;
        const float dy = prow[r_h * pos_dim + 1] - qy;
        const float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        const float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
        const float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
        const float bearing = atan2f(cross, dot);
        const float rel_h = wrap_angle_f32(hrow[r_h] - qh);
        out_src[pos] = static_cast<int32_t>(n * H_tok + r_h);
        const int64_t foff = static_cast<int64_t>(pos) * 4;
        out_feat[foff + 0] = dist;
        out_feat[foff + 1] = bearing;
        out_feat[foff + 2] = rel_h;
        out_feat[foff + 3] = static_cast<float>(r_h - q_h);
        ++pos;
    }
}

__global__ void t0_a2a_count_warp_kernel(
    const float* __restrict__ pos_h,   // (N, H_tok, pos_dim)
    const bool* __restrict__ mask_h,   // (N, H_tok)
    const int64_t* __restrict__ ptr_a, // (G + 1,)
    int32_t* __restrict__ counts,      // (H_tok * N,)
    int64_t N,
    int H_tok,
    int num_graphs,
    int pos_dim,
    float r_sq,
    int max_num_neighbors
) {
    const int lane = threadIdx.x;
    const int64_t dst = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t n_flat = N * H_tok;
    if (dst >= n_flat) return;

    const int h = static_cast<int>(dst / N);
    const int64_t i = dst - static_cast<int64_t>(h) * N;

    int64_t xs = 0, xe = 0;
    float y0 = 0.0f, y1 = 0.0f;
    int dst_ok = 0;
    if (lane == 0) {
        dst_ok = mask_h[i * H_tok + h] ? 1 : 0;
        if (dst_ok) {
            const int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_a, num_graphs);
            xs = ptr_a[g];
            xe = ptr_a[g + 1];
            const int64_t pi = (i * H_tok + h) * pos_dim;
            y0 = pos_h[pi + 0];
            y1 = pos_h[pi + 1];
        }
    }
    dst_ok = __shfl_sync(0xffffffffu, dst_ok, 0);
    if (!dst_ok) {
        if (lane == 0) counts[dst] = 0;
        return;
    }
    xs = __shfl_sync(0xffffffffu, xs, 0);
    xe = __shfl_sync(0xffffffffu, xe, 0);
    y0 = __shfl_sync(0xffffffffu, y0, 0);
    y1 = __shfl_sync(0xffffffffu, y1, 0);

    int raw_cnt = 0;
    int kept_cnt = 0;
    for (int64_t base = xs; base < xe; base += 32) {
        const int64_t j = base + lane;
        bool in_r = false;
        bool src_ok = false;
        if (j < xe && j != i) {
            const int64_t pj = (j * H_tok + h) * pos_dim;
            const float dx = pos_h[pj + 0] - y0;
            const float dy = pos_h[pj + 1] - y1;
            const float d2 = fmaf(dy, dy, dx * dx);
            in_r = (d2 < r_sq);
            if (in_r) src_ok = mask_h[j * H_tok + h];
        }
        const unsigned rmask = __ballot_sync(0xffffffffu, in_r);
        if (rmask) {
            if (max_num_neighbors > 0 && raw_cnt + __popc(rmask) > max_num_neighbors) {
                const int rem = max_num_neighbors - raw_cnt;
                const unsigned lane_lt = (1u << lane) - 1u;
                const int rank = __popc(rmask & lane_lt);
                const bool take = in_r && src_ok && (rank < rem);
                kept_cnt += __popc(__ballot_sync(0xffffffffu, take));
                break;
            }
            raw_cnt += __popc(rmask);
            kept_cnt += __popc(__ballot_sync(0xffffffffu, src_ok));
            if (max_num_neighbors > 0 && raw_cnt >= max_num_neighbors) break;
        }
    }
    if (lane == 0) counts[dst] = kept_cnt;
}

__global__ void t0_a2a_fill_warp_kernel(
    const float* __restrict__ pos_h,      // (N, H_tok, pos_dim)
    const float* __restrict__ head_h,     // (N, H_tok)
    const float* __restrict__ head_vec_h, // (N, H_tok, 2)
    const bool* __restrict__ mask_h,      // (N, H_tok)
    const int64_t* __restrict__ ptr_a,    // (G + 1,)
    const int32_t* __restrict__ dst_ptr,  // (H_tok * N + 1,)
    int32_t* __restrict__ out_src,
    float* __restrict__ out_feat,         // (E_a, 3)
    int64_t N,
    int H_tok,
    int num_graphs,
    int pos_dim,
    float r_sq,
    int max_num_neighbors
) {
    const int lane = threadIdx.x;
    const int64_t dst = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t n_flat = N * H_tok;
    if (dst >= n_flat) return;

    int32_t pos = 0, end = 0;
    if (lane == 0) {
        pos = dst_ptr[dst];
        end = dst_ptr[dst + 1];
    }
    pos = __shfl_sync(0xffffffffu, pos, 0);
    end = __shfl_sync(0xffffffffu, end, 0);
    if (pos >= end) return;

    const int h = static_cast<int>(dst / N);
    const int64_t i = dst - static_cast<int64_t>(h) * N;
    const int64_t h_off = static_cast<int64_t>(h) * N;

    int64_t xs = 0, xe = 0;
    float y0 = 0.0f, y1 = 0.0f, h_dst = 0.0f, hvx = 0.0f, hvy = 0.0f;
    if (lane == 0) {
        const int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_a, num_graphs);
        xs = ptr_a[g];
        xe = ptr_a[g + 1];
        const int64_t idx_ih = i * H_tok + h;
        y0 = pos_h[idx_ih * pos_dim + 0];
        y1 = pos_h[idx_ih * pos_dim + 1];
        h_dst = head_h[idx_ih];
        hvx = head_vec_h[idx_ih * 2 + 0];
        hvy = head_vec_h[idx_ih * 2 + 1];
    }
    xs = __shfl_sync(0xffffffffu, xs, 0);
    xe = __shfl_sync(0xffffffffu, xe, 0);
    y0 = __shfl_sync(0xffffffffu, y0, 0);
    y1 = __shfl_sync(0xffffffffu, y1, 0);
    h_dst = __shfl_sync(0xffffffffu, h_dst, 0);
    hvx = __shfl_sync(0xffffffffu, hvx, 0);
    hvy = __shfl_sync(0xffffffffu, hvy, 0);

    const unsigned lane_lt = (1u << lane) - 1u;
    int raw_cnt = 0;
    for (int64_t base = xs; base < xe; base += 32) {
        const int64_t j = base + lane;
        bool in_r = false;
        bool src_ok = false;
        float dx = 0.0f, dy = 0.0f;
        if (j < xe && j != i) {
            const int64_t idx_jh = j * H_tok + h;
            dx = pos_h[idx_jh * pos_dim + 0] - y0;
            dy = pos_h[idx_jh * pos_dim + 1] - y1;
            const float d2 = fmaf(dy, dy, dx * dx);
            in_r = (d2 < r_sq);
            if (in_r) src_ok = mask_h[idx_jh];
        }
        const unsigned rmask = __ballot_sync(0xffffffffu, in_r);
        if (rmask) {
            bool emit = in_r && src_ok;
            if (max_num_neighbors > 0 && raw_cnt + __popc(rmask) > max_num_neighbors) {
                const int rem = max_num_neighbors - raw_cnt;
                emit = emit && (__popc(rmask & lane_lt) < rem);
            }
            const unsigned emask = __ballot_sync(0xffffffffu, emit);
            if (emask) {
                const int32_t out_idx = pos + __popc(emask & lane_lt);
                if (emit && out_idx < end) {
                    out_src[out_idx] = static_cast<int32_t>(h_off + j);
                    const float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
                    const float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
                    const float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
                    const float bearing = atan2f(cross, dot);
                    const float rel_h = wrap_angle_f32(head_h[j * H_tok + h] - h_dst);
                    const int64_t foff = static_cast<int64_t>(out_idx) * 3;
                    out_feat[foff + 0] = dist;
                    out_feat[foff + 1] = bearing;
                    out_feat[foff + 2] = rel_h;
                }
                pos += __popc(emask);
            }
            raw_cnt += __popc(rmask);
            if (pos >= end || (max_num_neighbors > 0 && raw_cnt >= max_num_neighbors)) break;
        }
    }
}

__global__ void t0_pl2a_count_warp_kernel(
    const float* __restrict__ pos_pl,   // (M, pos_dim_pl) UNREPEATED!
    const float* __restrict__ pos_h,    // (N, H_tok, pos_dim_a)
    const bool* __restrict__ mask_h,    // (N, H_tok)
    const int64_t* __restrict__ ptr_pl, // (G + 1,)
    const int64_t* __restrict__ ptr_a,  // (G + 1,)
    int32_t* __restrict__ counts,       // (H_tok * N,)
    int64_t N,
    int H_tok,
    int num_graphs,
    int pos_dim_pl,
    int pos_dim_a,
    float r_sq,
    int max_num_neighbors
) {
    const int lane = threadIdx.x;
    const int64_t dst = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t n_flat = N * H_tok;
    if (dst >= n_flat) return;

    const int h = static_cast<int>(dst / N);
    const int64_t i = dst - static_cast<int64_t>(h) * N;

    int64_t xs = 0, xe = 0;
    float y0 = 0.0f, y1 = 0.0f;
    int dst_ok = 0;
    if (lane == 0) {
        dst_ok = mask_h[i * H_tok + h] ? 1 : 0;
        if (dst_ok) {
            const int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_a, num_graphs);
            xs = ptr_pl[g];
            xe = ptr_pl[g + 1];
            const int64_t pi = (i * H_tok + h) * pos_dim_a;
            y0 = pos_h[pi + 0];
            y1 = pos_h[pi + 1];
        }
    }
    dst_ok = __shfl_sync(0xffffffffu, dst_ok, 0);
    if (!dst_ok) {
        if (lane == 0) counts[dst] = 0;
        return;
    }
    xs = __shfl_sync(0xffffffffu, xs, 0);
    xe = __shfl_sync(0xffffffffu, xe, 0);
    y0 = __shfl_sync(0xffffffffu, y0, 0);
    y1 = __shfl_sync(0xffffffffu, y1, 0);

    const bool use_f2 = (pos_dim_pl == 2) && ((reinterpret_cast<uintptr_t>(pos_pl) & 7u) == 0u);
    const float2* __restrict__ pos_pl_f2 = reinterpret_cast<const float2*>(pos_pl);
    int cnt = 0;
    for (int64_t base = xs; base < xe; base += 32) {
        const int64_t j = base + lane;
        bool hit = false;
        if (j < xe) {
            float sx, sy;
            if (use_f2) {
                const float2 p = pos_pl_f2[j];
                sx = p.x; sy = p.y;
            } else {
                sx = pos_pl[j * pos_dim_pl];
                sy = pos_pl[j * pos_dim_pl + 1];
            }
            const float dx = sx - y0;
            const float dy = sy - y1;
            hit = (fmaf(dy, dy, dx * dx) < r_sq);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (mask) {
            cnt += __popc(mask);
            if (max_num_neighbors > 0 && cnt >= max_num_neighbors) {
                cnt = max_num_neighbors;
                break;
            }
        }
    }
    if (lane == 0) counts[dst] = cnt;
}

__global__ void t0_pl2a_fill_warp_kernel(
    const float* __restrict__ pos_pl,     // (M, pos_dim_pl) UNREPEATED!
    const float* __restrict__ orient_pl,  // (M,)
    const float* __restrict__ pos_h,      // (N, H_tok, pos_dim_a)
    const float* __restrict__ head_h,     // (N, H_tok)
    const float* __restrict__ head_vec_h, // (N, H_tok, 2)
    const int64_t* __restrict__ ptr_pl,   // (G + 1,)
    const int64_t* __restrict__ ptr_a,    // (G + 1,)
    const int32_t* __restrict__ dst_ptr,  // (H_tok * N + 1,)
    int32_t* __restrict__ out_src,
    float* __restrict__ out_feat,         // (E_p, 3)
    int64_t N,
    int H_tok,
    int num_graphs,
    int pos_dim_pl,
    int pos_dim_a,
    float r_sq
) {
    const int lane = threadIdx.x;
    const int64_t dst = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    const int64_t n_flat = N * H_tok;
    if (dst >= n_flat) return;

    int32_t pos = 0, end = 0;
    if (lane == 0) {
        pos = dst_ptr[dst];
        end = dst_ptr[dst + 1];
    }
    pos = __shfl_sync(0xffffffffu, pos, 0);
    end = __shfl_sync(0xffffffffu, end, 0);
    if (pos >= end) return;

    const int h = static_cast<int>(dst / N);
    const int64_t i = dst - static_cast<int64_t>(h) * N;

    int64_t xs = 0, xe = 0;
    float y0 = 0.0f, y1 = 0.0f, h_dst = 0.0f, hvx = 0.0f, hvy = 0.0f;
    if (lane == 0) {
        const int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_a, num_graphs);
        xs = ptr_pl[g];
        xe = ptr_pl[g + 1];
        const int64_t idx_ih = i * H_tok + h;
        y0 = pos_h[idx_ih * pos_dim_a + 0];
        y1 = pos_h[idx_ih * pos_dim_a + 1];
        h_dst = head_h[idx_ih];
        hvx = head_vec_h[idx_ih * 2 + 0];
        hvy = head_vec_h[idx_ih * 2 + 1];
    }
    xs = __shfl_sync(0xffffffffu, xs, 0);
    xe = __shfl_sync(0xffffffffu, xe, 0);
    y0 = __shfl_sync(0xffffffffu, y0, 0);
    y1 = __shfl_sync(0xffffffffu, y1, 0);
    h_dst = __shfl_sync(0xffffffffu, h_dst, 0);
    hvx = __shfl_sync(0xffffffffu, hvx, 0);
    hvy = __shfl_sync(0xffffffffu, hvy, 0);

    const bool use_f2 = (pos_dim_pl == 2) && ((reinterpret_cast<uintptr_t>(pos_pl) & 7u) == 0u);
    const float2* __restrict__ pos_pl_f2 = reinterpret_cast<const float2*>(pos_pl);
    const unsigned lane_lt = (1u << lane) - 1u;
    for (int64_t base = xs; base < xe; base += 32) {
        const int64_t j = base + lane;
        bool hit = false;
        float dx = 0.0f, dy = 0.0f;
        if (j < xe) {
            float sx, sy;
            if (use_f2) {
                const float2 p = pos_pl_f2[j];
                sx = p.x; sy = p.y;
            } else {
                sx = pos_pl[j * pos_dim_pl];
                sy = pos_pl[j * pos_dim_pl + 1];
            }
            dx = sx - y0;
            dy = sy - y1;
            hit = (fmaf(dy, dy, dx * dx) < r_sq);
        }
        const unsigned mask = __ballot_sync(0xffffffffu, hit);
        if (mask) {
            const int32_t out_idx = pos + __popc(mask & lane_lt);
            if (hit && out_idx < end) {
                out_src[out_idx] = static_cast<int32_t>(j);
                const float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
                const float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
                const float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
                const float bearing = atan2f(cross, dot);
                const float rel_h = wrap_angle_f32(orient_pl[j] - h_dst);
                const int64_t foff = static_cast<int64_t>(out_idx) * 3;
                out_feat[foff + 0] = dist;
                out_feat[foff + 1] = bearing;
                out_feat[foff + 2] = rel_h;
            }
            pos += __popc(mask);
            if (pos >= end) break;
        }
    }
}

std::vector<torch::Tensor> smart_t0_edges_cuda(
    torch::Tensor mask_h,
    torch::Tensor pos_h,
    torch::Tensor head_h,
    torch::Tensor head_vec_h,
    torch::Tensor pos_pl,
    torch::Tensor orient_pl,
    torch::Tensor ptr_agent,
    torch::Tensor ptr_pl,
    int64_t t_window,
    double a2a_radius,
    int64_t a2a_max_neighbors,
    double pl2a_radius,
    int64_t pl2a_max_neighbors
) {
    TORCH_CHECK(mask_h.is_cuda() && pos_h.is_cuda() && head_h.is_cuda() && head_vec_h.is_cuda() &&
                pos_pl.is_cuda() && orient_pl.is_cuda() && ptr_agent.is_cuda() && ptr_pl.is_cuda(),
                "smart_t0_edges_cuda requires CUDA tensors");
    const auto dev = pos_h.device();
    TORCH_CHECK(mask_h.device() == dev && head_h.device() == dev && head_vec_h.device() == dev &&
                pos_pl.device() == dev && orient_pl.device() == dev &&
                ptr_agent.device() == dev && ptr_pl.device() == dev,
                "smart_t0_edges_cuda requires all tensors on the same CUDA device");
    TORCH_CHECK(pos_h.dim() == 3 && pos_h.size(2) >= 2,
                "pos_h must have shape (N, H_tok, >=2)");
    const int64_t N_in = pos_h.size(0);
    const int64_t H_tok_in = pos_h.size(1);
    TORCH_CHECK(mask_h.dim() == 2 && mask_h.size(0) == N_in && mask_h.size(1) == H_tok_in,
                "mask_h must have shape (N, H_tok)");
    TORCH_CHECK(head_h.dim() == 2 && head_h.size(0) == N_in && head_h.size(1) == H_tok_in,
                "head_h must have shape (N, H_tok)");
    TORCH_CHECK(head_vec_h.dim() == 3 && head_vec_h.size(0) == N_in && head_vec_h.size(1) == H_tok_in &&
                head_vec_h.size(2) == 2,
                "head_vec_h must have shape (N, H_tok, 2)");
    TORCH_CHECK(pos_pl.dim() == 2 && pos_pl.size(1) >= 2,
                "pos_pl must have shape (M, >=2)");
    const int64_t M_in = pos_pl.size(0);
    TORCH_CHECK(orient_pl.dim() == 1 && orient_pl.size(0) == M_in,
                "orient_pl must have shape (M,)");
    TORCH_CHECK(ptr_agent.dim() == 1 && ptr_agent.size(0) >= 1,
                "ptr_agent must be 1D with length >= 1");
    TORCH_CHECK(ptr_pl.dim() == 1 && ptr_pl.size(0) == ptr_agent.size(0),
                "ptr_pl must be 1D with same length as ptr_agent");
    TORCH_CHECK(t_window >= 0 && a2a_max_neighbors >= 0 && pl2a_max_neighbors >= 0 &&
                a2a_radius >= 0.0 && pl2a_radius >= 0.0,
                "smart_t0_edges_cuda requires non-negative window, radius, and max_neighbors");
    c10::cuda::CUDAGuard device_guard(dev);

    auto mh = (mask_h.scalar_type() == torch::kBool && mask_h.is_contiguous())
        ? mask_h : mask_h.to(torch::kBool).contiguous();
    auto ph = ensure_f32_contig(pos_h);
    auto hh = ensure_f32_contig(head_h);
    auto hvh = ensure_f32_contig(head_vec_h);
    auto ppl = ensure_f32_contig(pos_pl);
    auto opl = ensure_f32_contig(orient_pl);
    auto ptra = ensure_i64_contig(ptr_agent);
    auto ptrp = ensure_i64_contig(ptr_pl);

    const int64_t N = ph.size(0);
    const int64_t H_tok = ph.size(1);
    const int64_t M = ppl.size(0);
    const int64_t n_flat = N * H_tok;
    const int num_graphs = static_cast<int>(ptra.size(0) - 1);
    const int pos_dim_a = static_cast<int>(ph.size(2));
    const int pos_dim_pl = static_cast<int>(ppl.size(1));
    auto opts_i32 = ph.options().dtype(torch::kInt32);
    auto opts_f32 = ph.options().dtype(torch::kFloat32);

    auto dst_ptr_t = torch::zeros({n_flat + 1}, opts_i32);
    auto dst_ptr_a = torch::zeros({n_flat + 1}, opts_i32);
    auto dst_ptr_p = torch::zeros({n_flat + 1}, opts_i32);
    if (n_flat == 0 || num_graphs <= 0) {
        auto e0_i = torch::empty({0}, opts_i32);
        return {
            dst_ptr_t, e0_i, torch::empty({0, 4}, opts_f32),
            dst_ptr_a, e0_i, torch::empty({0, 3}, opts_f32),
            dst_ptr_p, e0_i, torch::empty({0, 3}, opts_f32),
        };
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((n_flat + threads - 1) / threads);
    constexpr int R_WARPS = 4;
    dim3 rblock(32, R_WARPS);
    dim3 rgrid(static_cast<unsigned int>((n_flat + R_WARPS - 1) / R_WARPS));
    const float r_a2a_sq = (a2a_radius > 0.0) ? (static_cast<float>(a2a_radius) * static_cast<float>(a2a_radius)) : 0.0f;
    const float r_pl2a_sq = (pl2a_radius > 0.0) ? (static_cast<float>(pl2a_radius) * static_cast<float>(pl2a_radius)) : 0.0f;

    auto counts_t = torch::empty({n_flat}, opts_i32);
    auto counts_a = torch::empty({n_flat}, opts_i32);
    auto counts_p = torch::empty({n_flat}, opts_i32);

    t0_temporal_count_kernel<<<blocks, threads, 0, stream>>>(
        mh.data_ptr<bool>(), counts_t.data_ptr<int32_t>(), N, static_cast<int>(H_tok), static_cast<int>(t_window)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (r_a2a_sq > 0.0f) {
        t0_a2a_count_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            ph.data_ptr<float>(), mh.data_ptr<bool>(), ptra.data_ptr<int64_t>(),
            counts_a.data_ptr<int32_t>(), N, static_cast<int>(H_tok), num_graphs, pos_dim_a,
            r_a2a_sq, static_cast<int>(a2a_max_neighbors)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    if (M > 0 && r_pl2a_sq > 0.0f) {
        t0_pl2a_count_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            ppl.data_ptr<float>(), ph.data_ptr<float>(), mh.data_ptr<bool>(),
            ptrp.data_ptr<int64_t>(), ptra.data_ptr<int64_t>(),
            counts_p.data_ptr<int32_t>(), N, static_cast<int>(H_tok), num_graphs, pos_dim_pl, pos_dim_a,
            r_pl2a_sq, static_cast<int>(pl2a_max_neighbors)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto totals_dev = torch::empty({3}, opts_i32);
    prefix_sum_3_i32_kernel<<<3, 256, 0, stream>>>(
        counts_t.data_ptr<int32_t>(), dst_ptr_t.data_ptr<int32_t>(), true,
        counts_a.data_ptr<int32_t>(), dst_ptr_a.data_ptr<int32_t>(), r_a2a_sq > 0.0f,
        counts_p.data_ptr<int32_t>(), dst_ptr_p.data_ptr<int32_t>(), M > 0 && r_pl2a_sq > 0.0f,
        totals_dev.data_ptr<int32_t>(), n_flat
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    int32_t h_totals[3] = {0, 0, 0};
    C10_CUDA_CHECK(cudaMemcpyAsync(h_totals, totals_dev.data_ptr<int32_t>(), 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));

    const int64_t e_t = static_cast<int64_t>(h_totals[0]);
    const int64_t e_a = static_cast<int64_t>(h_totals[1]);
    const int64_t e_p = static_cast<int64_t>(h_totals[2]);

    auto src_t = torch::empty({e_t}, opts_i32);
    auto rel_t = torch::empty({e_t, 4}, opts_f32);
    if (e_t > 0) {
        t0_temporal_fill_kernel<<<blocks, threads, 0, stream>>>(
            mh.data_ptr<bool>(), ph.data_ptr<float>(), hh.data_ptr<float>(), hvh.data_ptr<float>(),
            dst_ptr_t.data_ptr<int32_t>(), src_t.data_ptr<int32_t>(), rel_t.data_ptr<float>(),
            N, static_cast<int>(H_tok), pos_dim_a, static_cast<int>(t_window)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto src_a = torch::empty({e_a}, opts_i32);
    auto rel_a = torch::empty({e_a, 3}, opts_f32);
    if (e_a > 0) {
        t0_a2a_fill_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            ph.data_ptr<float>(), hh.data_ptr<float>(), hvh.data_ptr<float>(), mh.data_ptr<bool>(),
            ptra.data_ptr<int64_t>(), dst_ptr_a.data_ptr<int32_t>(), src_a.data_ptr<int32_t>(), rel_a.data_ptr<float>(),
            N, static_cast<int>(H_tok), num_graphs, pos_dim_a, r_a2a_sq, static_cast<int>(a2a_max_neighbors)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    auto src_p = torch::empty({e_p}, opts_i32);
    auto rel_p = torch::empty({e_p, 3}, opts_f32);
    if (e_p > 0) {
        t0_pl2a_fill_warp_kernel<<<rgrid, rblock, 0, stream>>>(
            ppl.data_ptr<float>(), opl.data_ptr<float>(), ph.data_ptr<float>(), hh.data_ptr<float>(), hvh.data_ptr<float>(),
            ptrp.data_ptr<int64_t>(), ptra.data_ptr<int64_t>(), dst_ptr_p.data_ptr<int32_t>(),
            src_p.data_ptr<int32_t>(), rel_p.data_ptr<float>(),
            N, static_cast<int>(H_tok), num_graphs, pos_dim_pl, pos_dim_a, r_pl2a_sq
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    return {dst_ptr_t, src_t, rel_t, dst_ptr_a, src_a, rel_a, dst_ptr_p, src_p, rel_p};
}

// ============================================================================
// 1d. Tiled L2-Resident Fused FourierEmbedding eval CUDA op (v2)
// - Optional 16B-aligned feat_stride (e.g. 129 -> 132) unlocks LDG.128 cuBLAS SGEMM
// - Fused bias+LN+ReLU transposes h1(D, cn, H) -> (cn, D, H) into dead feat_ptr (0 extra VRAM)
//   so all D second-stage GEMMs collapse into ONE single (cn, D*H) @ (D*H, H) SGEMM!
// - float4 (LDG.128/STG.128) fast paths for H == 128
// ============================================================================

__global__ void fourier_feat_2d_kernel(
    const float* __restrict__ c_in,      // (N_total, D), offset to chunk start
    const float* __restrict__ freq_2pi,  // (D, F)
    float* __restrict__ feat_out,        // (D, cn, feat_stride)
    int64_t cn,
    int D,
    int F,
    int feat_stride,
    bool use_smem
) {
    extern __shared__ float s_freq[];
    const int d = static_cast<int>(blockIdx.y);
    if (use_smem) {
        if (threadIdx.y == 0) {
            const float* __restrict__ fd = freq_2pi + d * F;
            for (int f = threadIdx.x; f < F; f += 32) {
                s_freq[f] = fd[f];
            }
        }
        __syncthreads();
    }
    const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (n >= cn) return;

    const float c = c_in[n * D + d];
    float* __restrict__ dst = feat_out + (static_cast<int64_t>(d) * cn + n) * feat_stride;
    const float* __restrict__ fsrc = use_smem ? s_freq : (freq_2pi + d * F);
    for (int f = threadIdx.x; f < F; f += 32) {
        float s, cs;
        sincosf(c * fsrc[f], &s, &cs);
        dst[f] = cs;
        dst[F + f] = s;
    }
    const int raw_idx = 2 * F;
    if (threadIdx.x == 0) {
        dst[raw_idx] = c;
    }
    for (int pad_idx = raw_idx + 1 + static_cast<int>(threadIdx.x); pad_idx < feat_stride; pad_idx += static_cast<int>(blockDim.x)) {
        dst[pad_idx] = 0.0f;
    }
}

__global__ void fourier_bias_ln_relu_transpose_2d_h64_f4_kernel(
    const float* __restrict__ h_in,  // (D, cn, 64)
    float* __restrict__ h_out,       // (cn, D, 64)
    const float* __restrict__ b0,    // (D, 64)
    const float* __restrict__ ln_w,  // (D, 64)
    const float* __restrict__ ln_b,  // (D, 64)
    int64_t cn,
    int D,
    float eps
) {
    const int d = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int sub = lane & 15;
    const int64_t n = ((static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y) << 1) + half;
    if (n >= cn) return;
    const unsigned mask16 = half ? 0xffff0000u : 0x0000ffffu;

    const float4 xv = reinterpret_cast<const float4*>(h_in + (static_cast<int64_t>(d) * cn + n) * 64)[sub];
    const float4 bv = reinterpret_cast<const float4*>(b0 + d * 64)[sub];
    const float v0 = xv.x + bv.x, v1 = xv.y + bv.y, v2 = xv.z + bv.z, v3 = xv.w + bv.w;
    const float mean = subwarp16_reduce_sum_masked((v0 + v1) + (v2 + v3), mask16) * (1.0f / 64.0f);
    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float inv = rsqrtf(
        subwarp16_reduce_sum_masked(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))), mask16) * (1.0f / 64.0f) + eps);
    const float4 lw = reinterpret_cast<const float4*>(ln_w + d * 64)[sub];
    const float4 lb = reinterpret_cast<const float4*>(ln_b + d * 64)[sub];
    float4 yv;
    yv.x = bbx_relu_f32(fmaf(d0 * inv, lw.x, lb.x));
    yv.y = bbx_relu_f32(fmaf(d1 * inv, lw.y, lb.y));
    yv.z = bbx_relu_f32(fmaf(d2 * inv, lw.z, lb.z));
    yv.w = bbx_relu_f32(fmaf(d3 * inv, lw.w, lb.w));
    reinterpret_cast<float4*>(h_out + (n * D + d) * 64)[sub] = yv;
}

__global__ void fourier_mid_ln_relu_inplace_h64_f4_kernel(
    float* __restrict__ mid,             // (cn, 64)
    const float* __restrict__ b1_sum,    // (64,)
    const float* __restrict__ out_ln_w,  // (64,)
    const float* __restrict__ out_ln_b,  // (64,)
    int64_t cn,
    float eps
) {
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int sub = lane & 15;
    const int64_t n = ((static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y) << 1) + half;
    if (n >= cn) return;
    const unsigned mask16 = half ? 0xffff0000u : 0x0000ffffu;

    float4* __restrict__ row4 = reinterpret_cast<float4*>(mid + n * 64);
    const float4 xv = row4[sub];
    const float4 bv = reinterpret_cast<const float4*>(b1_sum)[sub];
    const float v0 = xv.x + bv.x, v1 = xv.y + bv.y, v2 = xv.z + bv.z, v3 = xv.w + bv.w;
    const float mean = subwarp16_reduce_sum_masked((v0 + v1) + (v2 + v3), mask16) * (1.0f / 64.0f);
    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float inv = rsqrtf(
        subwarp16_reduce_sum_masked(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3))), mask16) * (1.0f / 64.0f) + eps);
    const float4 lw = reinterpret_cast<const float4*>(out_ln_w)[sub];
    const float4 lb = reinterpret_cast<const float4*>(out_ln_b)[sub];
    float4 yv;
    yv.x = bbx_relu_f32(fmaf(d0 * inv, lw.x, lb.x));
    yv.y = bbx_relu_f32(fmaf(d1 * inv, lw.y, lb.y));
    yv.z = bbx_relu_f32(fmaf(d2 * inv, lw.z, lb.z));
    yv.w = bbx_relu_f32(fmaf(d3 * inv, lw.w, lb.w));
    row4[sub] = yv;
}

// 2D grid (blockIdx.y = d, blockIdx.x = n_tile):
// Reads h_in(D, cn, H), applies bias + LN + ReLU, writes transposed h_out(cn, D, H)
// (100% coalesced 128-float contiguous write per warp!) so GEMM2 is ONE single GEMM.
__global__ void fourier_bias_ln_relu_transpose_2d_kernel(
    const float* __restrict__ h_in,  // (D, cn, H)
    float* __restrict__ h_out,       // (cn, D, H)
    const float* __restrict__ b0,    // (D, H)
    const float* __restrict__ ln_w,  // (D, H)
    const float* __restrict__ ln_b,  // (D, H)
    int64_t cn,
    int D,
    int H,
    float eps
) {
    const int d = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (n >= cn) return;

    const float* __restrict__ src_row = h_in + (static_cast<int64_t>(d) * cn + n) * H;
    float* __restrict__ dst_row = h_out + (n * D + d) * H;
    const float* __restrict__ b0_d = b0 + d * H;
    const float* __restrict__ lw_d = ln_w + d * H;
    const float* __restrict__ lb_d = ln_b + d * H;

    if (H == 128 &&
        (((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row) |
           reinterpret_cast<uintptr_t>(b0_d) | reinterpret_cast<uintptr_t>(lw_d) |
           reinterpret_cast<uintptr_t>(lb_d)) & 15u) == 0u)) {
        const float4 xv = reinterpret_cast<const float4*>(src_row)[lane];
        const float4 bv = reinterpret_cast<const float4*>(b0_d)[lane];
        float v0 = xv.x + bv.x;
        float v1 = xv.y + bv.y;
        float v2 = xv.z + bv.z;
        float v3 = xv.w + bv.w;
        float sum = (v0 + v1) + (v2 + v3);
        float mean = warp_reduce_sum(sum) * (1.0f / 128.0f);
        float d0 = v0 - mean;
        float d1 = v1 - mean;
        float d2 = v2 - mean;
        float d3 = v3 - mean;
        float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
        float inv = rsqrtf(warp_reduce_sum(var_sum) * (1.0f / 128.0f) + eps);
        const float4 lw = reinterpret_cast<const float4*>(lw_d)[lane];
        const float4 lb = reinterpret_cast<const float4*>(lb_d)[lane];
        float4 yv;
        yv.x = bbx_relu_f32(fmaf(d0 * inv, lw.x, lb.x));
        yv.y = bbx_relu_f32(fmaf(d1 * inv, lw.y, lb.y));
        yv.z = bbx_relu_f32(fmaf(d2 * inv, lw.z, lb.z));
        yv.w = bbx_relu_f32(fmaf(d3 * inv, lw.w, lb.w));
        reinterpret_cast<float4*>(dst_row)[lane] = yv;
        return;
    }

    if (H <= 256) {
        float vals[8];
        int k = 0;
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float v = src_row[c] + b0_d[c];
            vals[k++] = v;
            sum += v;
        }
        float mean = warp_reduce_sum(sum) / static_cast<float>(H);
        float var_sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            float diff = vals[j] - mean;
            var_sum += diff * diff;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(H) + eps);
        int j = 0;
        for (int c = lane; c < H; c += 32) {
            float out_v = (vals[j++] - mean) * inv * lw_d[c] + lb_d[c];
            dst_row[c] = bbx_relu_f32(out_v);
        }
    } else {
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) sum += src_row[c] + b0_d[c];
        float mean = warp_reduce_sum(sum) / static_cast<float>(H);
        float var_sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float diff = (src_row[c] + b0_d[c]) - mean;
            var_sum += diff * diff;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(H) + eps);
        for (int c = lane; c < H; c += 32) {
            float out_v = ((src_row[c] + b0_d[c]) - mean) * inv * lw_d[c] + lb_d[c];
            dst_row[c] = bbx_relu_f32(out_v);
        }
    }
}

// In-place mid(cn, H) += b1_sum -> out_ln -> ReLU (zero h2 buffer!)
__global__ void fourier_mid_ln_relu_inplace_kernel(
    float* __restrict__ mid,             // (cn, H)
    const float* __restrict__ b1_sum,    // (H,)
    const float* __restrict__ out_ln_w,  // (H,)
    const float* __restrict__ out_ln_b,  // (H,)
    int64_t cn,
    int H,
    float eps
) {
    const int lane = threadIdx.x;
    const int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (n >= cn) return;

    float* __restrict__ row = mid + n * H;
    if (H == 128 &&
        (((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(b1_sum) |
           reinterpret_cast<uintptr_t>(out_ln_w) | reinterpret_cast<uintptr_t>(out_ln_b)) & 15u) == 0u)) {
        const float4 xv = reinterpret_cast<const float4*>(row)[lane];
        const float4 bv = reinterpret_cast<const float4*>(b1_sum)[lane];
        float v0 = xv.x + bv.x;
        float v1 = xv.y + bv.y;
        float v2 = xv.z + bv.z;
        float v3 = xv.w + bv.w;
        float sum = (v0 + v1) + (v2 + v3);
        float mean = warp_reduce_sum(sum) * (1.0f / 128.0f);
        float d0 = v0 - mean;
        float d1 = v1 - mean;
        float d2 = v2 - mean;
        float d3 = v3 - mean;
        float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)));
        float inv = rsqrtf(warp_reduce_sum(var_sum) * (1.0f / 128.0f) + eps);
        const float4 lw = reinterpret_cast<const float4*>(out_ln_w)[lane];
        const float4 lb = reinterpret_cast<const float4*>(out_ln_b)[lane];
        float4 yv;
        yv.x = bbx_relu_f32(fmaf(d0 * inv, lw.x, lb.x));
        yv.y = bbx_relu_f32(fmaf(d1 * inv, lw.y, lb.y));
        yv.z = bbx_relu_f32(fmaf(d2 * inv, lw.z, lb.z));
        yv.w = bbx_relu_f32(fmaf(d3 * inv, lw.w, lb.w));
        reinterpret_cast<float4*>(row)[lane] = yv;
        return;
    }

    if (H <= 256) {
        float vals[8];
        int k = 0;
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float v = row[c] + b1_sum[c];
            vals[k++] = v;
            sum += v;
        }
        float mean = warp_reduce_sum(sum) / static_cast<float>(H);
        float var_sum = 0.0f;
        for (int j = 0; j < k; ++j) {
            float diff = vals[j] - mean;
            var_sum += diff * diff;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(H) + eps);
        int j = 0;
        for (int c = lane; c < H; c += 32) {
            float v = (vals[j++] - mean) * inv * out_ln_w[c] + out_ln_b[c];
            row[c] = bbx_relu_f32(v);
        }
    } else {
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float v = row[c] + b1_sum[c];
            row[c] = v;
            sum += v;
        }
        float mean = warp_reduce_sum(sum) / static_cast<float>(H);
        float var_sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float diff = row[c] - mean;
            var_sum += diff * diff;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(H) + eps);
        for (int c = lane; c < H; c += 32) {
            float v = (row[c] - mean) * inv * out_ln_w[c] + out_ln_b[c];
            row[c] = bbx_relu_f32(v);
        }
    }
}

torch::Tensor fourier_embed_eval_cuda(
    torch::Tensor c_in,
    torch::Tensor freq_2pi,
    torch::Tensor w0,
    torch::Tensor b0,
    torch::Tensor ln_w,
    torch::Tensor ln_b,
    double ln_eps,
    torch::Tensor w1,
    torch::Tensor b1_sum,
    torch::Tensor out_ln_w,
    torch::Tensor out_ln_b,
    double out_ln_eps,
    torch::Tensor out_w,
    torch::Tensor out_b
) {
    TORCH_CHECK(
        c_in.is_cuda() && freq_2pi.is_cuda() && w0.is_cuda() && b0.is_cuda() &&
        ln_w.is_cuda() && ln_b.is_cuda() && w1.is_cuda() && b1_sum.is_cuda() &&
        out_ln_w.is_cuda() && out_ln_b.is_cuda() && out_w.is_cuda() && out_b.is_cuda(),
        "fourier_embed_eval_cuda requires all tensors on CUDA"
    );
    TORCH_CHECK(c_in.dim() == 2 && freq_2pi.dim() == 2 && c_in.size(1) == freq_2pi.size(0), "c_in must be (N, D)");
    c10::cuda::CUDAGuard device_guard(c_in.device());

    int64_t N = c_in.size(0);
    int64_t D = freq_2pi.size(0);
    int64_t F = freq_2pi.size(1);
    TORCH_CHECK(out_w.dim() == 2, "out_w must be 2D (H, H)");
    int64_t H = out_w.size(0);
    TORCH_CHECK(D > 0 && F > 0 && H > 0, "fourier_embed_eval_cuda requires D > 0, F > 0, H > 0");
    TORCH_CHECK(out_w.size(1) == H && out_b.numel() == H && b1_sum.numel() == H &&
                out_ln_w.numel() == H && out_ln_b.numel() == H,
                "output/LN weight shapes must match H");
    TORCH_CHECK(b0.numel() == D * H && ln_w.numel() == D * H && ln_b.numel() == D * H,
                "b0/ln_w/ln_b numel must equal D * H");
    const int64_t feat_dim = 2 * F + 1;
    TORCH_CHECK(w0.dim() == 3 && w0.size(0) == D && w0.size(1) >= feat_dim && w0.size(2) == H,
                "w0 must be (D, >=2*F+1, H)");
    TORCH_CHECK(w1.dim() == 3 && w1.size(0) == D && w1.size(1) == H && w1.size(2) == H,
                "w1 must be (D, H, H)");
    const int64_t feat_stride = w0.size(1);

    auto opts_f32 = c_in.options().dtype(torch::kFloat32);
    if (N == 0) {
        return torch::empty({0, H}, opts_f32);
    }

    auto c_c = ensure_f32_contig(c_in);
    auto freq_c = ensure_f32_contig(freq_2pi);
    auto w0_c = ensure_f32_contig(w0);
    auto b0_c = ensure_f32_contig(b0);
    auto lnw_c = ensure_f32_contig(ln_w);
    auto lnb_c = ensure_f32_contig(ln_b);
    auto w1_c = ensure_f32_contig(w1);
    auto b1_c = ensure_f32_contig(b1_sum);
    auto olnw_c = ensure_f32_contig(out_ln_w);
    auto olnb_c = ensure_f32_contig(out_ln_b);
    auto ow_c = ensure_f32_contig(out_w);
    auto ob_c = ensure_f32_contig(out_b);

    const float* c_ptr = c_c.data_ptr<float>();
    const float* freq_ptr = freq_c.data_ptr<float>();
    const float* w0_ptr = w0_c.data_ptr<float>();
    const float* b0_ptr = b0_c.data_ptr<float>();
    const float* lnw_ptr = lnw_c.data_ptr<float>();
    const float* lnb_ptr = lnb_c.data_ptr<float>();
    const float* w1_ptr = w1_c.data_ptr<float>();
    const float* b1_ptr = b1_c.data_ptr<float>();
    const float* olnw_ptr = olnw_c.data_ptr<float>();
    const float* olnb_ptr = olnb_c.data_ptr<float>();
    const float* ow_ptr = ow_c.data_ptr<float>();
    const float* ob_ptr = ob_c.data_ptr<float>();

    auto out = torch::empty({N, H}, opts_f32);
    auto stream = at::cuda::getCurrentCUDAStream();
    float* out_ptr = out.data_ptr<float>();

    const bool use_fused_f64_h64 = (F == 64) && (H == 64) &&
        (((reinterpret_cast<uintptr_t>(w0_ptr) |
           reinterpret_cast<uintptr_t>(b0_ptr) |
           reinterpret_cast<uintptr_t>(lnw_ptr) |
           reinterpret_cast<uintptr_t>(lnb_ptr) |
           reinterpret_cast<uintptr_t>(w1_ptr) |
           reinterpret_cast<uintptr_t>(b1_ptr) |
           reinterpret_cast<uintptr_t>(olnw_ptr) |
           reinterpret_cast<uintptr_t>(olnb_ptr) |
           reinterpret_cast<uintptr_t>(ow_ptr) |
           reinterpret_cast<uintptr_t>(ob_ptr) |
           reinterpret_cast<uintptr_t>(out_ptr)) & 15u) == 0u);

    if (use_fused_f64_h64) {
        dim3 block(32, 8);
        dim3 grid(static_cast<unsigned int>((N + 63) >> 6));
        fused_fourier_all_f64_h64_kernel<<<grid, block, 0, stream>>>(
            c_ptr, freq_ptr, w0_ptr, b0_ptr, lnw_ptr, lnb_ptr,
            w1_ptr, b1_ptr, nullptr, olnw_ptr, olnb_ptr, ow_ptr, ob_ptr, out_ptr,
            N, static_cast<int>(D), static_cast<int>(feat_stride),
            static_cast<float>(ln_eps), static_cast<float>(out_ln_eps)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }

    // Tile N so peak active working set stays bounded for general (F, H) fallback
    const int64_t feat_slot_w = std::max<int64_t>(feat_stride, H);
    const int64_t elems_per_row = std::max<int64_t>(1, D * (feat_slot_w + H) + H);
    const int64_t max_chunk_l2 = std::max<int64_t>(1024, (10LL * 1024 * 1024) / elems_per_row);
    const int64_t chunk_n = std::min<int64_t>(N, std::min<int64_t>(32768, max_chunk_l2));

    const int64_t sz_feat = D * chunk_n * feat_slot_w;
    const int64_t sz_h1 = D * chunk_n * H;
    const int64_t sz_mid = chunk_n * H;

    auto ws = torch::empty({sz_feat + sz_h1 + sz_mid}, opts_f32);
    float* feat_ptr = ws.data_ptr<float>();
    float* h1_ptr = feat_ptr + sz_feat;
    float* mid_ptr = h1_ptr + sz_h1;

    auto handle = at::cuda::getCurrentCUDABlasHandle();

    const bool use_smem = (F <= 2048);
    const size_t smem_bytes = use_smem ? static_cast<size_t>(F) * sizeof(float) : 0u;
    constexpr int WARPS = 8;

    for (int64_t n0 = 0; n0 < N; n0 += chunk_n) {
        const int64_t cn = std::min<int64_t>(chunk_n, N - n0);
        float* out_chunk = out_ptr + n0 * H;

        // 1. Build (D, cn, feat_stride) Fourier features (16B aligned when padded)
        {
            dim3 block(32, WARPS);
            dim3 grid(static_cast<unsigned int>((cn + WARPS - 1) / WARPS), static_cast<unsigned int>(D));
            fourier_feat_2d_kernel<<<grid, block, smem_bytes, stream>>>(
                c_ptr + n0 * D, freq_ptr, feat_ptr, cn,
                static_cast<int>(D), static_cast<int>(F), static_cast<int>(feat_stride), use_smem
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        // 2. Batched GEMM1: (D, cn, feat_stride) @ (D, feat_stride, H) -> h1(D, cn, H)
        cublas_bmm_nn(handle, D, cn, H, feat_stride, feat_ptr, w0_ptr, h1_ptr);

        // 3. Fused bias + LN + ReLU + transpose h1(D, cn, H) -> h1_t(cn, D, H) in dead feat_ptr!
        {
            const bool h64_ok = (H == 64) &&
                (((reinterpret_cast<uintptr_t>(h1_ptr) | reinterpret_cast<uintptr_t>(feat_ptr) |
                   reinterpret_cast<uintptr_t>(b0_ptr) | reinterpret_cast<uintptr_t>(lnw_ptr) |
                   reinterpret_cast<uintptr_t>(lnb_ptr)) & 15u) == 0u);
            dim3 block(32, WARPS);
            if (h64_ok) {
                dim3 grid(static_cast<unsigned int>((cn + 2 * WARPS - 1) / (2 * WARPS)), static_cast<unsigned int>(D));
                fourier_bias_ln_relu_transpose_2d_h64_f4_kernel<<<grid, block, 0, stream>>>(
                    h1_ptr, feat_ptr, b0_ptr, lnw_ptr, lnb_ptr, cn,
                    static_cast<int>(D), static_cast<float>(ln_eps)
                );
            } else {
                dim3 grid(static_cast<unsigned int>((cn + WARPS - 1) / WARPS), static_cast<unsigned int>(D));
                fourier_bias_ln_relu_transpose_2d_kernel<<<grid, block, 0, stream>>>(
                    h1_ptr, feat_ptr, b0_ptr, lnw_ptr, lnb_ptr, cn,
                    static_cast<int>(D), static_cast<int>(H), static_cast<float>(ln_eps)
                );
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        // 4. Single concatenated GEMM2: h1_t(cn, D*H) @ w1(D*H, H) -> mid(cn, H)
        cublas_gemm_nn_beta(handle, cn, H, D * H, feat_ptr, w1_ptr, mid_ptr, 0.0f);

        // 5. In-place mid += b1_sum -> out_LN -> ReLU
        {
            const bool h64_ok = (H == 64) &&
                (((reinterpret_cast<uintptr_t>(mid_ptr) | reinterpret_cast<uintptr_t>(b1_ptr) |
                   reinterpret_cast<uintptr_t>(olnw_ptr) | reinterpret_cast<uintptr_t>(olnb_ptr)) & 15u) == 0u);
            dim3 block(32, WARPS);
            if (h64_ok) {
                dim3 grid(static_cast<unsigned int>((cn + 2 * WARPS - 1) / (2 * WARPS)));
                fourier_mid_ln_relu_inplace_h64_f4_kernel<<<grid, block, 0, stream>>>(
                    mid_ptr, b1_ptr, olnw_ptr, olnb_ptr, cn, static_cast<float>(out_ln_eps)
                );
            } else {
                dim3 grid(static_cast<unsigned int>((cn + WARPS - 1) / WARPS));
                fourier_mid_ln_relu_inplace_kernel<<<grid, block, 0, stream>>>(
                    mid_ptr, b1_ptr, olnw_ptr, olnb_ptr, cn, static_cast<int>(H), static_cast<float>(out_ln_eps)
                );
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        // 6. Final Linear: out_chunk(cn, H) = mid(cn, H) @ out_w(H, H)^T + out_b
        if (can_use_gemm_nt_k64(cn, H, H, mid_ptr, ow_ptr)) {
            dim3 gblock(32, 4);
            dim3 ggrid(static_cast<unsigned int>(H >> 5), static_cast<unsigned int>((cn + 15) >> 4));
            gemm_nt_k64_bias_kernel<false, false><<<ggrid, gblock, 0, stream>>>(
                mid_ptr, ow_ptr, ob_ptr, out_chunk, nullptr, 0, 0, 0, 0, cn, static_cast<int>(H)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            cublas_gemm_nt(handle, cn, H, H, mid_ptr, ow_ptr, out_chunk);
            launch_add_bias_opt_relu(out_chunk, ob_ptr, cn, static_cast<int>(H), false, stream);
        }
    }
    return out;
}

// ============================================================================
// 2. CSR edge builder (group edges by dst once for all SMART layers)
// ============================================================================

__global__ void count_dst_kernel(
    const int64_t* __restrict__ dst,
    int32_t* __restrict__ counts,
    int64_t num_edges,
    int64_t num_dst
) {
    int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e < num_edges) {
        const int64_t d = dst[e];
        if (d >= 0 && d < num_dst) {
            atomicAdd(&counts[d], 1);
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> build_csr_cuda(
    torch::Tensor edge_index,
    int64_t num_dst
) {
    TORCH_CHECK(edge_index.is_cuda(), "build_csr_cuda requires CUDA tensor");
    TORCH_CHECK(edge_index.dim() == 2 && edge_index.size(0) == 2,
                "build_csr_cuda requires edge_index of shape (2, E)");
    TORCH_CHECK(edge_index.scalar_type() == torch::kInt64,
                "build_csr_cuda requires int64 edge_index");
    TORCH_CHECK(num_dst >= 0, "build_csr_cuda requires non-negative num_dst");
    c10::cuda::CUDAGuard device_guard(edge_index.device());

    auto opts_i32 = edge_index.options().dtype(torch::kInt32);
    auto opts_i64 = edge_index.options().dtype(torch::kInt64);
    int64_t num_edges = edge_index.size(1);
    TORCH_CHECK(num_edges <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "build_csr_cuda edge count exceeds int32 limit");

    if (num_edges == 0) {
        auto dst_ptr = torch::zeros({num_dst + 1}, opts_i32);
        auto src_sorted = torch::empty({0}, opts_i32);
        auto perm = torch::empty({0}, opts_i64);
        return std::make_tuple(dst_ptr, src_sorted, perm);
    }
    TORCH_CHECK(num_dst > 0, "build_csr_cuda received non-empty edges with num_dst == 0");

    auto src = edge_index[0];
    auto dst = edge_index[1].contiguous();
    auto sorted_pair = at::sort(dst, /*dim=*/0, /*descending=*/false);
    auto dst_sorted = std::get<0>(sorted_pair);
    auto perm = std::get<1>(sorted_pair);
    auto stream = at::cuda::getCurrentCUDAStream();
    int64_t h_minmax[2] = {0, 0};
    C10_CUDA_CHECK(cudaMemcpyAsync(&h_minmax[0], dst_sorted.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(&h_minmax[1], dst_sorted.data_ptr<int64_t>() + (num_edges - 1), sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK(h_minmax[0] >= 0 && h_minmax[1] < num_dst,
                "build_csr_cuda dst index out of bounds [0, ", num_dst, "): got [", h_minmax[0], ", ", h_minmax[1], "]");
    auto src_sorted = src.index_select(0, perm).to(torch::kInt32).contiguous();

    auto counts = torch::zeros({num_dst}, opts_i32);
    int threads = 256;
    int blocks = static_cast<int>((num_edges + threads - 1) / threads);
    count_dst_kernel<<<blocks, threads, 0, stream>>>(
        dst.data_ptr<int64_t>(), counts.data_ptr<int32_t>(), num_edges, num_dst
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto dst_ptr = torch::empty({num_dst + 1}, opts_i32);
    dst_ptr[0].zero_();
    auto dst_tail = dst_ptr.narrow(0, 1, num_dst);
    at::cumsum_out(dst_tail, counts, 0);
    return std::make_tuple(dst_ptr, src_sorted, perm);
}

// ============================================================================
// 3. Flash-style online-softmax CSR sparse graph attention CUDA kernels
// - Fused b_krvr addition in registers (eliminates ~500 MB DRAM roundtrip!)
// - Direct strided temporal cache read (kv_dst_stride_delta + kv_base_off)
// - 16-lane sub-warp (2 adjacent heads of same dst per warp) for head_dim <= 16:
//   ZERO warp divergence, 128B coalesced loads, 2x occupancy & expf throughput!
// ============================================================================

// 8-lane sub-warp (4 adjacent heads of same dst per warp) for head_dim <= 8 && num_heads % 4 == 0:
// 100% active lanes for head_dim == 8 (SMART_epoch_030: num_heads=4, head_dim=8 -> 1 warp = all 4 heads!),
// 2x fewer dst_ptr/src_idx loads, 3-shuffle reduction, 0-ULP identical to subwarp16.
__global__ void csr_graph_attn_subwarp8_kernel(
    const float* __restrict__ q,
    int64_t q_stride,
    const float* __restrict__ kv,
    int64_t kv_stride,
    int64_t kv_dst_stride_delta,
    int64_t kv_base_off,
    const float* __restrict__ krvr,
    int64_t krvr_stride,
    const float* __restrict__ b_krvr,
    const int32_t* __restrict__ dst_ptr,
    const int32_t* __restrict__ src_idx,
    float* __restrict__ out,
    int64_t num_dst,
    int num_heads,
    int head_dim,
    float scale
) {
    const int warp_in_block = threadIdx.y;
    const int lane = threadIdx.x;
    const int quarter = lane >> 3;      // 0..3
    const int sub_lane = lane & 7;      // 0..7
    const unsigned mask8 = 0xffu << (quarter << 3);
    const int q_heads = num_heads >> 2;

    const int64_t wp_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    const int64_t total_wps = num_dst * q_heads;
    if (wp_id >= total_wps) return;

    const int64_t dst = (q_heads == 1) ? wp_id : (wp_id / q_heads);
    const int h_grp = (q_heads == 1) ? 0 : static_cast<int>(wp_id - dst * q_heads);
    const int h = (h_grp << 2) + quarter;
    const int hd = num_heads * head_dim;
    const int h_off = h * head_dim;
    const bool active = (sub_lane < head_dim);

    const int32_t e_start = dst_ptr[dst];
    const int32_t e_end = dst_ptr[dst + 1];

    if (e_start >= e_end) {
        if (active) {
            out[dst * hd + h_off + sub_lane] = 0.0f;
        }
        return;
    }

    const float q_val = active ? q[dst * q_stride + h_off + sub_lane] : 0.0f;
    const float* __restrict__ kv_base = kv + dst * kv_dst_stride_delta + kv_base_off + h_off;
    float m_val = -INFINITY;
    bool has_m = false;
    float l_val = 0.0f;
    float acc = 0.0f;

    if (krvr != nullptr) {
        const float bk_val = (b_krvr != nullptr && active) ? b_krvr[h_off + sub_lane] : 0.0f;
        const float bv_val = (b_krvr != nullptr && active) ? b_krvr[hd + h_off + sub_lane] : 0.0f;
        for (int32_t e = e_start; e < e_end; ++e) {
            const int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* __restrict__ kv_row = kv_base + s * kv_stride;
            const float* __restrict__ r_row = krvr + static_cast<int64_t>(e) * krvr_stride + h_off;

            const float k_val = active ? (kv_row[sub_lane] + r_row[sub_lane] + bk_val) : 0.0f;
            const float prod = subwarp8_reduce_sum_masked(q_val * k_val, mask8);

            const float sim = prod * scale;
            const float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
            const float alpha = (!has_m) ? 0.0f
                : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
            const float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
            has_m = true;
            l_val = l_val * alpha + p;
            const float v_val = active ? (kv_row[hd + sub_lane] + r_row[hd + sub_lane] + bv_val) : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    } else {
        for (int32_t e = e_start; e < e_end; ++e) {
            const int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* __restrict__ kv_row = kv_base + s * kv_stride;

            const float k_val = active ? kv_row[sub_lane] : 0.0f;
            const float prod = subwarp8_reduce_sum_masked(q_val * k_val, mask8);

            const float sim = prod * scale;
            const float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
            const float alpha = (!has_m) ? 0.0f
                : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
            const float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
            has_m = true;
            l_val = l_val * alpha + p;
            const float v_val = active ? kv_row[hd + sub_lane] : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    }

    if (active) {
        out[dst * hd + h_off + sub_lane] = (l_val == 0.0f && !isnan(l_val)) ? CUDART_NAN_F : (acc / (l_val + 1e-16f));
    }
}

// Fused LN(r) + W_krvr(64x64) + 8-lane sub-warp CSR Graph Attention for hidden==64, num_heads==4, head_dim==8:
// Eliminates BOTH ws.r_n and ws.krvr VRAM allocations (~4.04 GiB on MapEnc bs=128) AND 100% of
// ws.krvr HBM write+read traffic (~34 GB on bs=64), with ZERO bank conflicts (sX[8][8][64] + float4 k+=4
// broadcast + float4 sW[16][64] LDS.128 + E_BLK=8 + 4-edge hoisted HBM prefetch -> 32 KB SMEM (3 blocks/SM)
// and exact 0-ULP bit-for-bit parity with fused_ln_gemm + csr_graph_attn_subwarp8!
__global__ __launch_bounds__(256, 3) void csr_graph_attn_subwarp8_fused_krvr_k64_kernel(
    const float* __restrict__ q,
    int64_t q_stride,
    const float* __restrict__ kv,
    int64_t kv_stride,
    int64_t kv_dst_stride_delta,
    int64_t kv_base_off,
    const float* __restrict__ r_sorted,   // (E, 64) 16B aligned
    const float* __restrict__ ln_g,       // (64,)
    const float* __restrict__ ln_b,       // (64,)
    const float* __restrict__ w_krvr,     // (64, 64) 16B aligned
    const float* __restrict__ b_krvr,     // (64,) nullable
    const int32_t* __restrict__ dst_ptr,
    const int32_t* __restrict__ src_idx,
    float* __restrict__ out,
    int64_t num_dst,
    float scale,
    float eps
) {
    __shared__ float4 sW[16][64];    // [k/4][n] packed float4: 16 KB, 0 bank conflicts on STS.128 & LDS.128!
    __shared__ float sX[8][8][64];   // [warp][edge_j][k]: 16 KB -> 32 KB total SMEM (3 blocks/SM)!

    const int lane = threadIdx.x;    // 0..31 (quarter=head 0..3, sub_lane=dim 0..7)
    const int wy = threadIdx.y;      // 0..7 (warp id within block)
    const int tid = (wy << 5) + lane;

    // ALL 256 threads load w_krvr[n][k..k+3] -> sW[k/4][n] via coalesced LDG.128 + STS.128!
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = tid + (j << 8);
        const int n = idx >> 4;   // 0..63
        const int k4 = idx & 15;  // 0..15
        sW[k4][n] = reinterpret_cast<const float4*>(w_krvr + static_cast<int64_t>(n) * 64)[k4];
    }
    __syncthreads();

    const int64_t dst = (static_cast<int64_t>(blockIdx.x) << 3) + wy;
    if (dst >= num_dst) return;

    const int32_t e_start = dst_ptr[dst];
    const int32_t e_end = dst_ptr[dst + 1];
    if (e_start >= e_end) {
        out[dst * 32 + lane] = 0.0f;
        return;
    }

    const int quarter = lane >> 3;
    const unsigned mask8 = 0xffu << (quarter << 3);
    const float q_val = q[dst * q_stride + lane];
    const float* __restrict__ kv_base = kv + dst * kv_dst_stride_delta + kv_base_off;
    const float g_lo = ln_g[lane], g_hi = ln_g[lane + 32];
    const float b_lo = ln_b[lane], b_hi = ln_b[lane + 32];
    const float bk_val = (b_krvr != nullptr) ? b_krvr[lane] : 0.0f;
    const float bv_val = (b_krvr != nullptr) ? b_krvr[lane + 32] : 0.0f;

    float m_val = -INFINITY;
    bool has_m = false;
    float l_val = 0.0f;
    float acc = 0.0f;

    for (int32_t eb = e_start; eb < e_end; eb += 8) {
        const int cnt = ((e_end - eb) < 8) ? static_cast<int>(e_end - eb) : 8;

        if (cnt == 8) {
            // Hoist 4 edges of r_sorted reads at a time for HBM/L2 memory-level parallelism
            #pragma unroll
            for (int g = 0; g < 8; g += 4) {
                float vlo[4], vhi[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float* __restrict__ rrow = r_sorted + static_cast<int64_t>(eb + g + i) * 64;
                    vlo[i] = __ldg(rrow + lane);
                    vhi[i] = __ldg(rrow + lane + 32);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float mean = warp_reduce_sum(vlo[i] + vhi[i]) * (1.0f / 64.0f);
                    const float d_lo = vlo[i] - mean;
                    const float d_hi = vhi[i] - mean;
                    const float inv = rsqrtf(warp_reduce_sum(d_lo * d_lo + d_hi * d_hi) * (1.0f / 64.0f) + eps);
                    sX[wy][g + i][lane] = fmaf(d_lo * inv, g_lo, b_lo);
                    sX[wy][g + i][lane + 32] = fmaf(d_hi * inv, g_hi, b_hi);
                }
            }
        } else {
            for (int j = 0; j < cnt; ++j) {
                const float* __restrict__ rrow = r_sorted + static_cast<int64_t>(eb + j) * 64;
                const float v_lo = __ldg(rrow + lane);
                const float v_hi = __ldg(rrow + lane + 32);
                const float mean = warp_reduce_sum(v_lo + v_hi) * (1.0f / 64.0f);
                const float d_lo = v_lo - mean;
                const float d_hi = v_hi - mean;
                const float inv = rsqrtf(warp_reduce_sum(d_lo * d_lo + d_hi * d_hi) * (1.0f / 64.0f) + eps);
                sX[wy][j][lane] = fmaf(d_lo * inv, g_lo, b_lo);
                sX[wy][j][lane + 32] = fmaf(d_hi * inv, g_hi, b_hi);
            }
        }
        __syncwarp();

        float kr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float vr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (cnt == 8) {
            #pragma unroll 4
            for (int k4 = 0; k4 < 16; ++k4) {
                const float4 wk = sW[k4][lane];
                const float4 wv = sW[k4][lane + 32];
                const int k = k4 << 2;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xv = *reinterpret_cast<const float4*>(&sX[wy][j][k]);
                    kr[j] = fmaf(xv.x, wk.x, kr[j]); vr[j] = fmaf(xv.x, wv.x, vr[j]);
                    kr[j] = fmaf(xv.y, wk.y, kr[j]); vr[j] = fmaf(xv.y, wv.y, vr[j]);
                    kr[j] = fmaf(xv.z, wk.z, kr[j]); vr[j] = fmaf(xv.z, wv.z, vr[j]);
                    kr[j] = fmaf(xv.w, wk.w, kr[j]); vr[j] = fmaf(xv.w, wv.w, vr[j]);
                }
            }
            // Hoist 4 edges of kv_row reads at a time before sequential online softmax
            #pragma unroll
            for (int g = 0; g < 8; g += 4) {
                float kp[4], vp[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int64_t s = static_cast<int64_t>(__ldg(src_idx + eb + g + i));
                    const float* __restrict__ kv_row = kv_base + s * kv_stride;
                    kp[i] = __ldg(kv_row + lane);
                    vp[i] = __ldg(kv_row + 32 + lane);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float k_val = kp[i] + kr[g + i] + bk_val;
                    const float prod = subwarp8_reduce_sum_masked(q_val * k_val, mask8);
                    const float sim = prod * scale;
                    const float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
                    const float alpha = (!has_m) ? 0.0f
                        : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
                    const float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
                    has_m = true;
                    l_val = l_val * alpha + p;
                    const float v_val = vp[i] + vr[g + i] + bv_val;
                    acc = acc * alpha + p * v_val;
                    m_val = new_m;
                }
            }
        } else {
            #pragma unroll 4
            for (int k4 = 0; k4 < 16; ++k4) {
                const float4 wk = sW[k4][lane];
                const float4 wv = sW[k4][lane + 32];
                const int k = k4 << 2;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < cnt) {
                        const float4 xv = *reinterpret_cast<const float4*>(&sX[wy][j][k]);
                        kr[j] = fmaf(xv.x, wk.x, kr[j]); vr[j] = fmaf(xv.x, wv.x, vr[j]);
                        kr[j] = fmaf(xv.y, wk.y, kr[j]); vr[j] = fmaf(xv.y, wv.y, vr[j]);
                        kr[j] = fmaf(xv.z, wk.z, kr[j]); vr[j] = fmaf(xv.z, wv.z, vr[j]);
                        kr[j] = fmaf(xv.w, wk.w, kr[j]); vr[j] = fmaf(xv.w, wv.w, vr[j]);
                    }
                }
            }
            for (int j = 0; j < cnt; ++j) {
                const int64_t s = static_cast<int64_t>(__ldg(src_idx + eb + j));
                const float* __restrict__ kv_row = kv_base + s * kv_stride;
                const float k_val = __ldg(kv_row + lane) + kr[j] + bk_val;
                const float prod = subwarp8_reduce_sum_masked(q_val * k_val, mask8);
                const float sim = prod * scale;
                const float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
                const float alpha = (!has_m) ? 0.0f
                    : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
                const float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
                has_m = true;
                l_val = l_val * alpha + p;
                const float v_val = __ldg(kv_row + 32 + lane) + vr[j] + bv_val;
                acc = acc * alpha + p * v_val;
                m_val = new_m;
            }
        }
        __syncwarp();
    }

    out[dst * 32 + lane] = (l_val == 0.0f && !isnan(l_val)) ? CUDART_NAN_F : (acc / (l_val + 1e-16f));
}

__global__ void csr_graph_attn_subwarp16_kernel(
    const float* __restrict__ q,
    int64_t q_stride,
    const float* __restrict__ kv,
    int64_t kv_stride,
    int64_t kv_dst_stride_delta,
    int64_t kv_base_off,
    const float* __restrict__ krvr,
    int64_t krvr_stride,
    const float* __restrict__ b_krvr,
    const int32_t* __restrict__ dst_ptr,
    const int32_t* __restrict__ src_idx,
    float* __restrict__ out,
    int64_t num_dst,
    int num_heads,
    int head_dim,
    float scale
) {
    const int warp_in_block = threadIdx.y;
    const int lane = threadIdx.x;
    const int half = lane >> 4;
    const int sub_lane = lane & 15;
    const int half_heads = num_heads >> 1;

    const int64_t wp_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    const int64_t total_wps = num_dst * half_heads;
    if (wp_id >= total_wps) return;

    const int64_t dst = wp_id / half_heads;
    const int h_pair = static_cast<int>(wp_id - dst * half_heads);
    const int h = (h_pair << 1) + half;
    const int hd = num_heads * head_dim;
    const int h_off = h * head_dim;
    const bool active = (sub_lane < head_dim);

    const int32_t e_start = dst_ptr[dst];
    const int32_t e_end = dst_ptr[dst + 1];

    if (e_start >= e_end) {
        if (active) {
            out[dst * hd + h_off + sub_lane] = 0.0f;
        }
        return;
    }

    const float q_val = active ? q[dst * q_stride + h_off + sub_lane] : 0.0f;
    const float* __restrict__ kv_base = kv + dst * kv_dst_stride_delta + kv_base_off + h_off;
    float m_val = -INFINITY;
    bool has_m = false;
    float l_val = 0.0f;
    float acc = 0.0f;

    if (krvr != nullptr) {
        const float bk_val = (b_krvr != nullptr && active) ? b_krvr[h_off + sub_lane] : 0.0f;
        const float bv_val = (b_krvr != nullptr && active) ? b_krvr[hd + h_off + sub_lane] : 0.0f;
        for (int32_t e = e_start; e < e_end; ++e) {
            const int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* __restrict__ kv_row = kv_base + s * kv_stride;
            const float* __restrict__ r_row = krvr + static_cast<int64_t>(e) * krvr_stride + h_off;

            const float k_val = active ? (kv_row[sub_lane] + r_row[sub_lane] + bk_val) : 0.0f;
            const float prod = subwarp16_reduce_sum(q_val * k_val);

            const float sim = prod * scale;
            const float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
            const float alpha = (!has_m) ? 0.0f
                : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
            const float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
            has_m = true;
            l_val = l_val * alpha + p;
            const float v_val = active ? (kv_row[hd + sub_lane] + r_row[hd + sub_lane] + bv_val) : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    } else {
        for (int32_t e = e_start; e < e_end; ++e) {
            const int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* __restrict__ kv_row = kv_base + s * kv_stride;

            const float k_val = active ? kv_row[sub_lane] : 0.0f;
            const float prod = subwarp16_reduce_sum(q_val * k_val);

            const float sim = prod * scale;
            const float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
            const float alpha = (!has_m) ? 0.0f
                : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
            const float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
            has_m = true;
            l_val = l_val * alpha + p;
            const float v_val = active ? kv_row[hd + sub_lane] : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    }

    if (active) {
        out[dst * hd + h_off + sub_lane] = (l_val == 0.0f && !isnan(l_val)) ? CUDART_NAN_F : (acc / (l_val + 1e-16f));
    }
}

__global__ void csr_graph_attn_warp_kernel(
    const float* __restrict__ q,
    int64_t q_stride,
    const float* __restrict__ kv,
    int64_t kv_stride,
    int64_t kv_dst_stride_delta,
    int64_t kv_base_off,
    const float* __restrict__ krvr,
    int64_t krvr_stride,
    const float* __restrict__ b_krvr,
    const int32_t* __restrict__ dst_ptr,
    const int32_t* __restrict__ src_idx,
    float* __restrict__ out,
    int64_t num_dst,
    int num_heads,
    int head_dim,
    float scale
) {
    int warp_in_block = threadIdx.y;
    int lane = threadIdx.x;
    int64_t pair_id = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    int64_t total_pairs = num_dst * num_heads;
    if (pair_id >= total_pairs) return;

    int64_t dst = pair_id / num_heads;
    int h = static_cast<int>(pair_id - dst * num_heads);
    int hd = num_heads * head_dim;
    int h_off = h * head_dim;

    int32_t e_start = dst_ptr[dst];
    int32_t e_end = dst_ptr[dst + 1];

    if (e_start >= e_end) {
        if (lane < head_dim) {
            out[dst * hd + h_off + lane] = 0.0f;
        }
        return;
    }

    float q_val = (lane < head_dim) ? q[dst * q_stride + h_off + lane] : 0.0f;
    const float* __restrict__ kv_base = kv + dst * kv_dst_stride_delta + kv_base_off + h_off;
    float m_val = -INFINITY;
    bool has_m = false;
    float l_val = 0.0f;
    float acc = 0.0f;
    bool active = (lane < head_dim);

    if (krvr != nullptr) {
        const float bk_val = (b_krvr != nullptr && active) ? b_krvr[h_off + lane] : 0.0f;
        const float bv_val = (b_krvr != nullptr && active) ? b_krvr[hd + h_off + lane] : 0.0f;
        for (int32_t e = e_start; e < e_end; ++e) {
            int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* kv_row = kv_base + s * kv_stride;
            const float* r_row = krvr + static_cast<int64_t>(e) * krvr_stride + h_off;

            float k_val = active ? (kv_row[lane] + r_row[lane] + bk_val) : 0.0f;
            float prod = warp_reduce_sum(q_val * k_val);

            float sim = prod * scale;
            float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
            float alpha = (!has_m) ? 0.0f
                : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
            float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
            has_m = true;
            l_val = l_val * alpha + p;
            float v_val = active ? (kv_row[hd + lane] + r_row[hd + lane] + bv_val) : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    } else {
        for (int32_t e = e_start; e < e_end; ++e) {
            int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* kv_row = kv_base + s * kv_stride;

            float k_val = active ? kv_row[lane] : 0.0f;
            float prod = warp_reduce_sum(q_val * k_val);

            float sim = prod * scale;
            float new_m = has_m ? bbx_max_nan_prop_f32(m_val, sim) : sim;
            float alpha = (!has_m) ? 0.0f
                : ((m_val == new_m && isinf(m_val)) ? (m_val > 0.0f ? CUDART_NAN_F : 1.0f) : expf(m_val - new_m));
            float p = (sim == new_m && isinf(sim) && sim < 0.0f) ? 0.0f : expf(sim - new_m);
            has_m = true;
            l_val = l_val * alpha + p;
            float v_val = active ? kv_row[hd + lane] : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    }

    if (active) {
        out[dst * hd + h_off + lane] = (l_val == 0.0f && !isnan(l_val)) ? CUDART_NAN_F : (acc / (l_val + 1e-16f));
    }
}

// ============================================================================
// 4. Fused sigmoid gate blend kernel: out = agg + sigmoid(g1 + g2) * (s - agg)
// Zero-div 2D row/col kernel
// ============================================================================

__global__ void gate_blend_strided_kernel(
    const float* __restrict__ agg,
    const float* __restrict__ g1,
    const float* __restrict__ qgs_buf,
    int64_t qgs_stride,
    int64_t g2_col_off,
    int64_t s_col_off,
    float* __restrict__ out,
    int64_t num_rows,
    int hd
) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= num_rows) return;
    const float* __restrict__ a_row = agg + row * hd;
    const float* __restrict__ g1_row = g1 + row * hd;
    const float* __restrict__ qgs_row = qgs_buf + row * qgs_stride;
    float* __restrict__ o_row = out + row * hd;
    for (int col = threadIdx.x; col < hd; col += blockDim.x) {
        float a = a_row[col];
        float g_logit = g1_row[col] + qgs_row[g2_col_off + col];
        float g = 1.0f / (1.0f + expf(-g_logit));
        float s = qgs_row[s_col_off + col];
        o_row[col] = a + g * (s - a);
    }
}

// ============================================================================
// 5. Direct-cuBLAS + Fused-Warp AttentionLayer & Single-Workspace Decoders
// ============================================================================

struct AttnWorkspace {
    torch::Tensor storage;
    float* x_dst_n = nullptr;
    float* qgs_buf = nullptr;
    float* agg = nullptr;
    float* g1 = nullptr;
    float* gated = nullptr;
    float* attn_out = nullptr;
    float* x1 = nullptr;
    float* ff_in = nullptr;
    float* ff_mid = nullptr;
    float* ff_out = nullptr;
    float* r_n = nullptr;
    float* krvr = nullptr;
    float* ping = nullptr;
    float* pong = nullptr;

    void allocate(
        int64_t n_dst,
        int64_t hidden,
        int64_t hd,
        int64_t ff_dim,
        int64_t max_edges,
        const torch::TensorOptions& opts,
        bool need_edge_bufs = true
    ) {
        int64_t sz_xdst_n = n_dst * hidden;
        int64_t sz_qgs = n_dst * 5 * hd;
        int64_t sz_hd = n_dst * hd;
        int64_t sz_ff_mid = n_dst * ff_dim;
        int64_t eff_edges = need_edge_bufs ? max_edges : 0;
        int64_t sz_r_n = eff_edges * hidden;
        int64_t sz_krvr = eff_edges * 2 * hd;

        int64_t total =
            sz_xdst_n + sz_qgs + 3 * sz_hd + 4 * sz_xdst_n + sz_ff_mid + sz_r_n + sz_krvr + 2 * sz_xdst_n;
        storage = torch::empty({std::max<int64_t>(total, 1)}, opts);
        float* p = storage.data_ptr<float>();
        x_dst_n = p; p += sz_xdst_n;
        qgs_buf = p; p += sz_qgs;
        agg = p; p += sz_hd;
        g1 = p; p += sz_hd;
        gated = p; p += sz_hd;
        attn_out = p; p += sz_xdst_n;
        x1 = p; p += sz_xdst_n;
        ff_in = p; p += sz_xdst_n;
        ff_mid = p; p += sz_ff_mid;
        ff_out = p; p += sz_xdst_n;
        r_n = (sz_r_n > 0) ? p : nullptr; p += sz_r_n;
        krvr = (sz_krvr > 0) ? p : nullptr; p += sz_krvr;
        ping = p; p += sz_xdst_n;
        pong = p;
    }
};

// Direct-cuBLAS + fused-warp AttentionLayer execution on preallocated workspace (zero ATen allocs!)
static void run_attn_layer_fast(
    const float* x_dst_ptr,
    int64_t n_dst,
    int64_t hidden,
    const float* x_src_ptr,        // nullable if has_kv_pre or is_self_attn
    int64_t n_src,
    bool has_kv_pre,
    const float* kv_pre_ptr,       // nullable when has_kv_pre && num_edges == 0
    int64_t kv_pre_stride,
    int64_t kv_dst_stride_delta,   // non-zero for direct strided temporal kv_t_cache read
    int64_t kv_base_off,
    const float* r_sorted_ptr,     // nullable
    int64_t num_edges,
    const int32_t* dst_ptr,
    const int32_t* src_sorted,
    const torch::Tensor* w,
    int64_t num_heads,
    int64_t head_dim,
    double scale,
    bool is_self_attn,
    bool has_pos_emb,
    float* out_ptr,
    float* kv_cache_slice_ptr,     // optional direct write target: (n_dst, cache_agent_stride)
    int64_t kv_cache_agent_stride,
    int64_t kv_cache_q_off,
    AttnWorkspace& ws,
    cublasHandle_t handle,
    cudaStream_t stream
) {
    if (n_dst == 0) return;
    int64_t hd = num_heads * head_dim;
    int64_t ff_dim = w[19].size(0);
    constexpr int WARPS = 4;

    // 1. Pre-LayerNorm + Q/K/V/G2/S projection (fused when hidden == 64 -> eliminates 194 LN launches!)
    const float* ln_dst_g = w[2].data_ptr<float>();
    const float* ln_dst_b = w[3].data_ptr<float>();

    int64_t qgs_stride = 0;
    int64_t g2_off = 0;
    int64_t s_off = 0;
    int64_t kv_stride = 2 * hd;
    int64_t eff_kv_delta = 0;
    int64_t eff_kv_base = 0;
    const float* kv_data_ptr = nullptr;
    torch::Tensor tmp_kv_src;

    if (has_kv_pre) {
        if (kv_cache_slice_ptr != nullptr) {
            const float* w25_p = w[25].data_ptr<float>();
            const float* b26_p = w[26].data_ptr<float>();
            if (can_use_gemm_nt_k64(n_dst, 5 * hd, hidden, x_dst_ptr, w25_p)) {
                dim3 gblock(32, 4);
                dim3 ggrid(static_cast<unsigned int>((5 * hd) >> 5), static_cast<unsigned int>((n_dst + 15) >> 4));
                gemm_nt_k64_bias_kernel<false, true, true><<<ggrid, gblock, 0, stream>>>(
                    x_dst_ptr, w25_p, b26_p, ws.qgs_buf,
                    kv_cache_slice_ptr, kv_cache_agent_stride, kv_cache_q_off,
                    static_cast<int>(hd), static_cast<int>(3 * hd),
                    n_dst, static_cast<int>(5 * hd), ln_dst_g, ln_dst_b, 1e-5f
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                launch_layernorm_f32(x_dst_ptr, ln_dst_g, ln_dst_b, ws.x_dst_n, n_dst, static_cast<int>(hidden), 1e-5f, stream);
                cublas_gemm_nt(handle, n_dst, 5 * hd, hidden, ws.x_dst_n, w25_p, ws.qgs_buf);
                launch_add_bias_opt_relu(ws.qgs_buf, b26_p, n_dst, static_cast<int>(5 * hd), false, stream);
                dim3 block(64, 4);
                dim3 grid(static_cast<unsigned int>((n_dst + 3) / 4));
                copy_kv_to_cache_slice_kernel<<<grid, block, 0, stream>>>(
                    ws.qgs_buf, 5 * hd, hd, kv_cache_slice_ptr, kv_cache_agent_stride, kv_cache_q_off, n_dst, static_cast<int>(2 * hd)
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            qgs_stride = 5 * hd;
            g2_off = 3 * hd;
            s_off = 4 * hd;
        } else {
            const float* w6_p = w[6].data_ptr<float>();
            const float* b7_p = w[7].data_ptr<float>();
            if (can_use_gemm_nt_k64(n_dst, 3 * hd, hidden, x_dst_ptr, w6_p)) {
                dim3 gblock(32, 4);
                dim3 ggrid(static_cast<unsigned int>((3 * hd) >> 5), static_cast<unsigned int>((n_dst + 15) >> 4));
                gemm_nt_k64_bias_kernel<false, false, true><<<ggrid, gblock, 0, stream>>>(
                    x_dst_ptr, w6_p, b7_p, ws.qgs_buf,
                    nullptr, 0, 0, 0, 0, n_dst, static_cast<int>(3 * hd), ln_dst_g, ln_dst_b, 1e-5f
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                launch_layernorm_f32(x_dst_ptr, ln_dst_g, ln_dst_b, ws.x_dst_n, n_dst, static_cast<int>(hidden), 1e-5f, stream);
                cublas_gemm_nt(handle, n_dst, 3 * hd, hidden, ws.x_dst_n, w6_p, ws.qgs_buf);
                launch_add_bias_opt_relu(ws.qgs_buf, b7_p, n_dst, static_cast<int>(3 * hd), false, stream);
            }
            qgs_stride = 3 * hd;
            g2_off = hd;
            s_off = 2 * hd;
        }
        kv_data_ptr = kv_pre_ptr;
        kv_stride = kv_pre_stride;
        eff_kv_delta = kv_dst_stride_delta;
        eff_kv_base = kv_base_off;
    } else if (is_self_attn) {
        const float* w25_p = w[25].data_ptr<float>();
        const float* b26_p = w[26].data_ptr<float>();
        if (can_use_gemm_nt_k64(n_dst, 5 * hd, hidden, x_dst_ptr, w25_p)) {
            dim3 gblock(32, 4);
            dim3 ggrid(static_cast<unsigned int>((5 * hd) >> 5), static_cast<unsigned int>((n_dst + 15) >> 4));
            if (kv_cache_slice_ptr != nullptr) {
                gemm_nt_k64_bias_kernel<false, true, true><<<ggrid, gblock, 0, stream>>>(
                    x_dst_ptr, w25_p, b26_p, ws.qgs_buf,
                    kv_cache_slice_ptr, kv_cache_agent_stride, kv_cache_q_off,
                    static_cast<int>(hd), static_cast<int>(3 * hd),
                    n_dst, static_cast<int>(5 * hd), ln_dst_g, ln_dst_b, 1e-5f
                );
            } else {
                gemm_nt_k64_bias_kernel<false, false, true><<<ggrid, gblock, 0, stream>>>(
                    x_dst_ptr, w25_p, b26_p, ws.qgs_buf,
                    nullptr, 0, 0, 0, 0, n_dst, static_cast<int>(5 * hd), ln_dst_g, ln_dst_b, 1e-5f
                );
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            launch_layernorm_f32(x_dst_ptr, ln_dst_g, ln_dst_b, ws.x_dst_n, n_dst, static_cast<int>(hidden), 1e-5f, stream);
            cublas_gemm_nt(handle, n_dst, 5 * hd, hidden, ws.x_dst_n, w25_p, ws.qgs_buf);
            launch_add_bias_opt_relu(ws.qgs_buf, b26_p, n_dst, static_cast<int>(5 * hd), false, stream);
            if (kv_cache_slice_ptr != nullptr) {
                dim3 block(64, 4);
                dim3 grid(static_cast<unsigned int>((n_dst + 3) / 4));
                copy_kv_to_cache_slice_kernel<<<grid, block, 0, stream>>>(
                    ws.qgs_buf, 5 * hd, hd, kv_cache_slice_ptr, kv_cache_agent_stride, kv_cache_q_off, n_dst, static_cast<int>(2 * hd)
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
        qgs_stride = 5 * hd;
        g2_off = 3 * hd;
        s_off = 4 * hd;
        kv_stride = 5 * hd;
        kv_data_ptr = ws.qgs_buf + hd;
    } else {
        const float* w6_p = w[6].data_ptr<float>();
        const float* b7_p = w[7].data_ptr<float>();
        if (can_use_gemm_nt_k64(n_dst, 3 * hd, hidden, x_dst_ptr, w6_p)) {
            dim3 gblock(32, 4);
            dim3 ggrid(static_cast<unsigned int>((3 * hd) >> 5), static_cast<unsigned int>((n_dst + 15) >> 4));
            gemm_nt_k64_bias_kernel<false, false, true><<<ggrid, gblock, 0, stream>>>(
                x_dst_ptr, w6_p, b7_p, ws.qgs_buf,
                nullptr, 0, 0, 0, 0, n_dst, static_cast<int>(3 * hd), ln_dst_g, ln_dst_b, 1e-5f
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            launch_layernorm_f32(x_dst_ptr, ln_dst_g, ln_dst_b, ws.x_dst_n, n_dst, static_cast<int>(hidden), 1e-5f, stream);
            cublas_gemm_nt(handle, n_dst, 3 * hd, hidden, ws.x_dst_n, w6_p, ws.qgs_buf);
            launch_add_bias_opt_relu(ws.qgs_buf, b7_p, n_dst, static_cast<int>(3 * hd), false, stream);
        }
        qgs_stride = 3 * hd;
        g2_off = hd;
        s_off = 2 * hd;

        auto tmp_src_n = torch::empty({n_src, hidden}, w[0].options());
        tmp_kv_src = torch::empty({n_src, 2 * hd}, w[0].options());
        if (n_src > 0) {
            launch_layernorm_f32(
                x_src_ptr, w[0].data_ptr<float>(), w[1].data_ptr<float>(),
                tmp_src_n.data_ptr<float>(), n_src, static_cast<int>(hidden), 1e-5f, stream
            );
            cublas_gemm_nt(handle, n_src, 2 * hd, hidden, tmp_src_n.data_ptr<float>(), w[8].data_ptr<float>(), tmp_kv_src.data_ptr<float>());
            launch_add_bias_opt_relu(tmp_kv_src.data_ptr<float>(), w[9].data_ptr<float>(), n_src, static_cast<int>(2 * hd), false, stream);
        }
        kv_data_ptr = tmp_kv_src.data_ptr<float>();
        kv_stride = 2 * hd;
    }

    // 2. Sparse CSR graph attention (single-kernel fused LN(r)+W_krvr+subwarp8 when h=4,d=8,H=64!)
    if (num_edges == 0) {
        cudaMemsetAsync(ws.agg, 0, static_cast<size_t>(n_dst * hd) * sizeof(float), stream);
    } else {
        TORCH_CHECK(head_dim <= 32, "csr_graph_attn_warp_kernel requires head_dim <= 32");
        TORCH_CHECK(kv_data_ptr != nullptr, "csr_graph_attn_warp_kernel requires non-null KV buffer when num_edges > 0");
        const bool can_fuse_krvr_attn =
            has_pos_emb && r_sorted_ptr != nullptr &&
            (hidden == 64) && (num_heads == 4) && (head_dim == 8) &&
            (((reinterpret_cast<uintptr_t>(r_sorted_ptr) |
               reinterpret_cast<uintptr_t>(w[10].data_ptr<float>())) & 15u) == 0u);
        if (can_fuse_krvr_attn) {
            constexpr int ATTN_WARPS = 8;
            dim3 block(32, ATTN_WARPS);
            dim3 grid(static_cast<unsigned int>((n_dst + ATTN_WARPS - 1) / ATTN_WARPS));
            const float* b_krvr_ptr = (w[11].numel() > 0) ? w[11].data_ptr<float>() : nullptr;
            csr_graph_attn_subwarp8_fused_krvr_k64_kernel<<<grid, block, 0, stream>>>(
                ws.qgs_buf, qgs_stride,
                kv_data_ptr, kv_stride, eff_kv_delta, eff_kv_base,
                r_sorted_ptr, w[4].data_ptr<float>(), w[5].data_ptr<float>(),
                w[10].data_ptr<float>(), b_krvr_ptr,
                dst_ptr, src_sorted, ws.agg,
                n_dst, static_cast<float>(scale), 1e-5f
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            const float* krvr_ptr = nullptr;
            const float* b_krvr_ptr = nullptr;
            if (has_pos_emb && r_sorted_ptr != nullptr) {
                TORCH_CHECK(ws.krvr != nullptr, "AttnWorkspace krvr buffer required for non-fused path");
                const float* w10_p = w[10].data_ptr<float>();
                const bool can_fuse_ln_krvr = (hidden == 64) && (2 * hd == 64) &&
                    (((reinterpret_cast<uintptr_t>(r_sorted_ptr) | reinterpret_cast<uintptr_t>(w10_p)) & 15u) == 0u);
                if (can_fuse_ln_krvr) {
                    dim3 gblock(32, 8);
                    dim3 ggrid(static_cast<unsigned int>((num_edges + 63) >> 6));
                    fused_ln_gemm_nt_k64_n64_kernel<<<ggrid, gblock, 0, stream>>>(
                        r_sorted_ptr, w[4].data_ptr<float>(), w[5].data_ptr<float>(),
                        w10_p, ws.krvr, num_edges, 1e-5f
                    );
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                } else {
                    launch_layernorm_f32(
                        r_sorted_ptr, w[4].data_ptr<float>(), w[5].data_ptr<float>(),
                        ws.r_n, num_edges, static_cast<int>(hidden), 1e-5f, stream
                    );
                    if (can_use_gemm_nt_k64(num_edges, 2 * hd, hidden, ws.r_n, w10_p)) {
                        dim3 gblock(32, 4);
                        dim3 ggrid(static_cast<unsigned int>((2 * hd) >> 5), static_cast<unsigned int>((num_edges + 15) >> 4));
                        gemm_nt_k64_bias_kernel<false, false><<<ggrid, gblock, 0, stream>>>(
                            ws.r_n, w10_p, nullptr, ws.krvr, nullptr, 0, 0, 0, 0, num_edges, static_cast<int>(2 * hd)
                        );
                        C10_CUDA_KERNEL_LAUNCH_CHECK();
                    } else {
                        cublas_gemm_nt(handle, num_edges, 2 * hd, hidden, ws.r_n, w10_p, ws.krvr);
                    }
                }
                krvr_ptr = ws.krvr;
                b_krvr_ptr = (w[11].numel() > 0) ? w[11].data_ptr<float>() : nullptr;
            }
            if (head_dim <= 8 && (num_heads & 3) == 0) {
                const int64_t total_wps = n_dst * (num_heads >> 2);
                constexpr int ATTN_WARPS = 8;
                dim3 block(32, ATTN_WARPS);
                dim3 grid(static_cast<unsigned int>((total_wps + ATTN_WARPS - 1) / ATTN_WARPS));
                csr_graph_attn_subwarp8_kernel<<<grid, block, 0, stream>>>(
                    ws.qgs_buf, qgs_stride,
                    kv_data_ptr, kv_stride, eff_kv_delta, eff_kv_base,
                    krvr_ptr, 2 * hd, b_krvr_ptr,
                    dst_ptr, src_sorted, ws.agg,
                    n_dst, static_cast<int>(num_heads), static_cast<int>(head_dim), static_cast<float>(scale)
                );
            } else if (head_dim <= 16 && (num_heads & 1) == 0) {
                const int64_t total_wps = n_dst * (num_heads >> 1);
                constexpr int ATTN_WARPS = 8;
                dim3 block(32, ATTN_WARPS);
                dim3 grid(static_cast<unsigned int>((total_wps + ATTN_WARPS - 1) / ATTN_WARPS));
                csr_graph_attn_subwarp16_kernel<<<grid, block, 0, stream>>>(
                    ws.qgs_buf, qgs_stride,
                    kv_data_ptr, kv_stride, eff_kv_delta, eff_kv_base,
                    krvr_ptr, 2 * hd, b_krvr_ptr,
                    dst_ptr, src_sorted, ws.agg,
                    n_dst, static_cast<int>(num_heads), static_cast<int>(head_dim), static_cast<float>(scale)
                );
            } else {
                int64_t total_pairs = n_dst * num_heads;
                dim3 block(32, WARPS);
                dim3 grid(static_cast<unsigned int>((total_pairs + WARPS - 1) / WARPS));
                csr_graph_attn_warp_kernel<<<grid, block, 0, stream>>>(
                    ws.qgs_buf, qgs_stride,
                    kv_data_ptr, kv_stride, eff_kv_delta, eff_kv_base,
                    krvr_ptr, 2 * hd, b_krvr_ptr,
                    dst_ptr, src_sorted, ws.agg,
                    n_dst, static_cast<int>(num_heads), static_cast<int>(head_dim), static_cast<float>(scale)
                );
            }
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    }

    // 3. Gate projection + fused sigmoid blend + out projection
    {
        const float* w12_p = w[12].data_ptr<float>();
        const float* w13_p = w[13].data_ptr<float>();
        const bool can_fuse_gate_out =
            (hd == 32) && (hidden == 64) &&
            (((reinterpret_cast<uintptr_t>(ws.agg) | reinterpret_cast<uintptr_t>(w12_p) |
               reinterpret_cast<uintptr_t>(w13_p)) & 15u) == 0u);
        if (can_fuse_gate_out) {
            dim3 gblock(32, 4);
            dim3 ggrid(static_cast<unsigned int>((n_dst + 15) >> 4));
            fused_gate_blend_out_hd32_h64_kernel<<<ggrid, gblock, 0, stream>>>(
                ws.agg, w12_p, ws.qgs_buf, qgs_stride, g2_off, s_off, w13_p, ws.attn_out, n_dst
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            cublas_gemm_nt(handle, n_dst, hd, hd, ws.agg, w12_p, ws.g1);
            {
                const int tx = (hd <= 32) ? 32 : 64;
                const int ty = 256 / tx;
                dim3 block(tx, ty);
                dim3 grid(static_cast<unsigned int>((n_dst + ty - 1) / ty));
                gate_blend_strided_kernel<<<grid, block, 0, stream>>>(
                    ws.agg, ws.g1, ws.qgs_buf, qgs_stride, g2_off, s_off, ws.gated, n_dst, static_cast<int>(hd)
                );
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
            cublas_gemm_nt(handle, n_dst, hidden, hd, ws.gated, w13_p, ws.attn_out);
        }
    }

    // 4. Fused (attn_out + b_out) -> attn_postnorm -> + x_dst -> x1 -> ff_prenorm -> ff_in
    {
        const float* b14 = w[14].data_ptr<float>();
        const float* g15 = w[15].data_ptr<float>();
        const float* b16 = w[16].data_ptr<float>();
        const float* g17 = w[17].data_ptr<float>();
        const float* b18 = w[18].data_ptr<float>();
        const bool h64_ok = (hidden == 64) &&
            (((reinterpret_cast<uintptr_t>(x_dst_ptr) | reinterpret_cast<uintptr_t>(ws.attn_out) |
               reinterpret_cast<uintptr_t>(b14) | reinterpret_cast<uintptr_t>(g15) |
               reinterpret_cast<uintptr_t>(b16) | reinterpret_cast<uintptr_t>(g17) |
               reinterpret_cast<uintptr_t>(b18) | reinterpret_cast<uintptr_t>(ws.x1) |
               reinterpret_cast<uintptr_t>(ws.ff_in)) & 15u) == 0u);
        dim3 block(32, WARPS);
        if (h64_ok) {
            dim3 grid(static_cast<unsigned int>((n_dst + 2 * WARPS - 1) / (2 * WARPS)));
            fused_res_bias_ln_ln_h64_f4_kernel<<<grid, block, 0, stream>>>(
                x_dst_ptr, ws.attn_out, b14, g15, b16, g17, b18, ws.x1, ws.ff_in, n_dst
            );
        } else {
            dim3 grid(static_cast<unsigned int>((n_dst + WARPS - 1) / WARPS));
            fused_res_bias_ln_ln_kernel<<<grid, block, 0, stream>>>(
                x_dst_ptr, ws.attn_out, b14, g15, b16, g17, b18, ws.x1, ws.ff_in, n_dst, static_cast<int>(hidden)
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 5. FFN: ff1 + bias + ReLU -> ff2 -> fused (+ b_ff2 -> ff_postnorm -> + x1 -> out_ptr)
    {
        const float* w19_p = w[19].data_ptr<float>();
        const float* b20_p = w[20].data_ptr<float>();
        if (can_use_gemm_nt_k64(n_dst, ff_dim, hidden, ws.ff_in, w19_p)) {
            dim3 gblock(32, 4);
            dim3 ggrid(static_cast<unsigned int>(ff_dim >> 5), static_cast<unsigned int>((n_dst + 15) >> 4));
            gemm_nt_k64_bias_kernel<true, false><<<ggrid, gblock, 0, stream>>>(
                ws.ff_in, w19_p, b20_p, ws.ff_mid,
                nullptr, 0, 0, 0, 0, n_dst, static_cast<int>(ff_dim)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            cublas_gemm_nt(handle, n_dst, ff_dim, hidden, ws.ff_in, w19_p, ws.ff_mid);
            launch_add_bias_opt_relu(ws.ff_mid, b20_p, n_dst, static_cast<int>(ff_dim), true, stream);
        }
    }
    {
        const float* w21_p = w[21].data_ptr<float>();
        const bool can_ff2 = (ff_dim == 256) && (hidden > 0) && ((hidden & 31) == 0) &&
            (((reinterpret_cast<uintptr_t>(ws.ff_mid) | reinterpret_cast<uintptr_t>(w21_p)) & 15u) == 0u);
        if (can_ff2) {
            dim3 gblock(32, 4);
            dim3 ggrid(static_cast<unsigned int>(hidden >> 5), static_cast<unsigned int>((n_dst + 15) >> 4));
            gemm_nt_k256_kernel<<<ggrid, gblock, 0, stream>>>(
                ws.ff_mid, w21_p, ws.ff_out, n_dst, static_cast<int>(hidden)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            cublas_gemm_nt(handle, n_dst, hidden, ff_dim, ws.ff_mid, w21_p, ws.ff_out);
        }
    }
    {
        const float* b22 = w[22].data_ptr<float>();
        const float* g23 = w[23].data_ptr<float>();
        const float* b24 = w[24].data_ptr<float>();
        const bool h64_ok = (hidden == 64) &&
            (((reinterpret_cast<uintptr_t>(ws.x1) | reinterpret_cast<uintptr_t>(ws.ff_out) |
               reinterpret_cast<uintptr_t>(b22) | reinterpret_cast<uintptr_t>(g23) |
               reinterpret_cast<uintptr_t>(b24) | reinterpret_cast<uintptr_t>(out_ptr)) & 15u) == 0u);
        dim3 block(32, WARPS);
        if (h64_ok) {
            dim3 grid(static_cast<unsigned int>((n_dst + 2 * WARPS - 1) / (2 * WARPS)));
            fused_res_bias_ln_h64_f4_kernel<<<grid, block, 0, stream>>>(
                ws.x1, ws.ff_out, b22, g23, b24, out_ptr, n_dst
            );
        } else {
            dim3 grid(static_cast<unsigned int>((n_dst + WARPS - 1) / WARPS));
            fused_res_bias_ln_kernel<<<grid, block, 0, stream>>>(
                ws.x1, ws.ff_out, b22, g23, b24, out_ptr, n_dst, static_cast<int>(hidden)
            );
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

std::tuple<torch::Tensor, torch::Tensor> smart_attn_layer_eval(
    torch::Tensor x_dst,
    c10::optional<torch::Tensor> x_src,
    c10::optional<torch::Tensor> kv_pre,
    c10::optional<torch::Tensor> r_sorted,
    torch::Tensor dst_ptr,
    torch::Tensor src_sorted,
    std::vector<torch::Tensor> weights,
    int64_t num_heads,
    int64_t head_dim,
    double scale,
    bool is_self_attn,
    bool has_pos_emb,
    bool return_kv
) {
    TORCH_CHECK(x_dst.is_cuda(), "smart_attn_layer_eval requires CUDA tensor");
    c10::cuda::CUDAGuard device_guard(x_dst.device());

    int64_t n_dst = x_dst.size(0);
    int64_t hidden = x_dst.size(1);
    int64_t hd = num_heads * head_dim;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto handle = at::cuda::getCurrentCUDABlasHandle();

    if (n_dst == 0) {
        torch::Tensor kv_out;
        if (return_kv) {
            if (!kv_pre.has_value() && !is_self_attn && x_src.has_value() && x_src->size(0) > 0) {
                auto x_src_n = at::layer_norm(x_src->contiguous(), {hidden}, weights[0], weights[1], 1e-5, true);
                kv_out = at::linear(x_src_n, weights[8], weights[9]).contiguous();
            } else {
                kv_out = torch::empty({0, 2 * hd}, x_dst.options());
            }
        } else {
            kv_out = torch::empty({0}, x_dst.options());
        }
        return std::make_tuple(torch::empty({0, hidden}, x_dst.options()), kv_out);
    }

    auto x_dst_c = x_dst.contiguous();
    auto dp_c = dst_ptr.contiguous();
    auto ss_c = src_sorted.contiguous();
    torch::Tensor x_src_c, kv_pre_c, r_c;
    const float* x_src_ptr = nullptr;
    int64_t n_src = 0;
    const float* kv_pre_ptr = nullptr;
    int64_t kv_pre_stride = 2 * hd;
    const float* r_ptr = nullptr;
    int64_t num_edges = ss_c.size(0);

    if (x_src.has_value()) {
        x_src_c = x_src->contiguous();
        x_src_ptr = x_src_c.data_ptr<float>();
        n_src = x_src_c.size(0);
    }
    if (kv_pre.has_value()) {
        kv_pre_c = kv_pre->contiguous();
        kv_pre_ptr = kv_pre_c.data_ptr<float>();
        kv_pre_stride = kv_pre_c.stride(0);
    }
    if (r_sorted.has_value() && r_sorted->size(0) > 0) {
        r_c = r_sorted->contiguous();
        r_ptr = r_c.data_ptr<float>();
    }

    const bool need_edge_bufs = !(
        has_pos_emb && hidden == 64 && num_heads == 4 && head_dim == 8 &&
        (r_ptr == nullptr || (((reinterpret_cast<uintptr_t>(r_ptr) |
                                reinterpret_cast<uintptr_t>(weights[10].data_ptr<float>())) & 15u) == 0u))
    );
    AttnWorkspace ws;
    ws.allocate(n_dst, hidden, hd, weights[19].size(0), num_edges, x_dst_c.options(), need_edge_bufs);
    auto out = torch::empty({n_dst, hidden}, x_dst_c.options());

    torch::Tensor kv_out;
    float* kv_slice_ptr = nullptr;
    if (return_kv && (kv_pre.has_value() || is_self_attn)) {
        kv_out = torch::empty({n_dst, 2 * hd}, x_dst_c.options());
        kv_slice_ptr = kv_out.data_ptr<float>();
    } else if (return_kv && !is_self_attn && x_src.has_value()) {
        // Compute bipartite KV separately for return_kv
        auto x_src_n = at::layer_norm(x_src_c, {hidden}, weights[0], weights[1], 1e-5, true);
        kv_out = at::linear(x_src_n, weights[8], weights[9]).contiguous();
        kv_pre_ptr = kv_out.data_ptr<float>();
        kv_pre_stride = 2 * hd;
    } else {
        kv_out = torch::empty({0}, x_dst_c.options());
    }

    run_attn_layer_fast(
        x_dst_c.data_ptr<float>(),
        n_dst,
        hidden,
        x_src_ptr,
        n_src,
        kv_pre.has_value() || (kv_pre_ptr != nullptr),
        kv_pre_ptr,
        kv_pre_stride,
        0,
        0,
        r_ptr,
        num_edges,
        dp_c.data_ptr<int32_t>(),
        ss_c.data_ptr<int32_t>(),
        weights.data(),
        num_heads,
        head_dim,
        scale,
        is_self_attn,
        has_pos_emb,
        out.data_ptr<float>(),
        kv_slice_ptr,
        2 * hd,
        0,
        ws,
        handle,
        stream
    );
    return std::make_tuple(out, kv_out);
}

// Single C++ dispatch for an ENTIRE multi-layer SMART autoregressive step (t >= 1):
// ZERO per-layer ATen allocs or dispatch overhead!
torch::Tensor smart_decoder_step_eval(
    torch::Tensor h_q,
    std::vector<torch::Tensor> kv_t_caches,     // num_layers x (N, T, 2*HD)
    std::vector<torch::Tensor> pt2a_kv_caches,  // num_pt2a_layers x (M, 2*HD)
    int64_t r_start,
    int64_t q,
    bool write_cache,
    torch::Tensor r_t_sorted,
    torch::Tensor dst_ptr_t,
    torch::Tensor src_sorted_t,
    torch::Tensor r_pl2a_sorted,
    torch::Tensor dst_ptr_pl2a,
    torch::Tensor src_sorted_pl2a,
    torch::Tensor r_a2a_sorted,
    torch::Tensor dst_ptr_a2a,
    torch::Tensor src_sorted_a2a,
    std::vector<torch::Tensor> all_weights,     // flat: 3 * num_layers * 27 tensors
    int64_t num_layers,
    int64_t num_heads,
    int64_t head_dim,
    double scale
) {
    TORCH_CHECK(h_q.is_cuda(), "smart_decoder_step_eval requires CUDA tensor");
    TORCH_CHECK(h_q.dim() == 2, "smart_decoder_step_eval requires 2D h_q");
    TORCH_CHECK(num_layers >= 0, "smart_decoder_step_eval requires num_layers >= 0");
    c10::cuda::CUDAGuard device_guard(h_q.device());
    int64_t n_dst = h_q.size(0);
    int64_t hidden = h_q.size(1);
    if (n_dst == 0 || num_layers == 0) {
        return h_q.clone();
    }
    constexpr int64_t W_PER_LAYER = 27;
    int64_t hd = num_heads * head_dim;
    int64_t hd2 = 2 * hd;
    int64_t num_pt2a = static_cast<int64_t>(pt2a_kv_caches.size());
    TORCH_CHECK(num_pt2a > 0, "smart_decoder_step_eval requires non-empty pt2a_kv_caches");
    TORCH_CHECK(static_cast<int64_t>(kv_t_caches.size()) >= num_layers,
                "smart_decoder_step_eval requires kv_t_caches.size() >= num_layers");
    TORCH_CHECK(static_cast<int64_t>(all_weights.size()) >= num_layers * 3 * W_PER_LAYER,
                "smart_decoder_step_eval requires at least num_layers * 3 * 27 weight tensors");
    for (int64_t i = 0; i < num_pt2a; ++i) {
        TORCH_CHECK(pt2a_kv_caches[i].is_cuda() && pt2a_kv_caches[i].dim() == 2 &&
                    pt2a_kv_caches[i].size(1) == hd2 && pt2a_kv_caches[i].stride(1) == 1,
                    "smart_decoder_step_eval invalid pt2a_kv_caches[", i, "]");
    }
    for (int64_t i = 0; i < num_layers; ++i) {
        TORCH_CHECK(kv_t_caches[i].is_cuda() && kv_t_caches[i].is_contiguous() && kv_t_caches[i].dim() == 3 &&
                    kv_t_caches[i].size(0) == n_dst && kv_t_caches[i].size(2) == hd2,
                    "smart_decoder_step_eval invalid kv_t_caches[", i, "]");
    }
    int64_t win_len = q - r_start;

    auto h_c = h_q.contiguous();
    auto rt_c = r_t_sorted.contiguous();
    auto dpt_c = dst_ptr_t.contiguous();
    auto sst_c = src_sorted_t.contiguous();
    auto rp_c = r_pl2a_sorted.contiguous();
    auto dpp_c = dst_ptr_pl2a.contiguous();
    auto ssp_c = src_sorted_pl2a.contiguous();
    auto ra_c = r_a2a_sorted.contiguous();
    auto dpa_c = dst_ptr_a2a.contiguous();
    auto ssa_c = src_sorted_a2a.contiguous();

    int64_t e_t = sst_c.size(0);
    int64_t e_p = ssp_c.size(0);
    int64_t e_a = ssa_c.size(0);
    int64_t max_edges = std::max({e_t, e_p, e_a});
    int64_t max_ff_dim = all_weights[19].size(0);
    for (int64_t i = 0; i < num_layers * 3; ++i) {
        max_ff_dim = std::max(max_ff_dim, all_weights[i * W_PER_LAYER + 19].size(0));
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    auto handle = at::cuda::getCurrentCUDABlasHandle();

    bool need_edge_bufs = !(hidden == 64 && num_heads == 4 && head_dim == 8);
    if (!need_edge_bufs) {
        if ((e_t > 0 && (reinterpret_cast<uintptr_t>(rt_c.data_ptr<float>()) & 15u) != 0u) ||
            (e_p > 0 && (reinterpret_cast<uintptr_t>(rp_c.data_ptr<float>()) & 15u) != 0u) ||
            (e_a > 0 && (reinterpret_cast<uintptr_t>(ra_c.data_ptr<float>()) & 15u) != 0u)) {
            need_edge_bufs = true;
        }
        for (int64_t i = 0; !need_edge_bufs && i < num_layers * 3; ++i) {
            if ((reinterpret_cast<uintptr_t>(all_weights[i * W_PER_LAYER + 10].data_ptr<float>()) & 15u) != 0u) {
                need_edge_bufs = true;
            }
        }
    }
    AttnWorkspace ws;
    ws.allocate(n_dst, hidden, hd, max_ff_dim, max_edges, h_c.options(), need_edge_bufs);
    auto final_out = torch::empty({n_dst, hidden}, h_c.options());

    // Direct strided read from kv_t_caches[i] — ZERO kv_win_buf allocation, ZERO gather copies!
    TORCH_CHECK(r_start >= 0 && win_len >= 0, "smart_decoder_step_eval requires 0 <= r_start <= q");

    const torch::Tensor* w_base = all_weights.data();
    const float* cur_in = h_c.data_ptr<float>();

    for (int64_t i = 0; i < num_layers; ++i) {
        int64_t base = i * 3 * W_PER_LAYER;
        const torch::Tensor* w_t = w_base + base;
        const torch::Tensor* w_p = w_base + base + W_PER_LAYER;
        const torch::Tensor* w_a = w_base + base + 2 * W_PER_LAYER;

        int64_t T_cap = kv_t_caches[i].size(1);
        TORCH_CHECK(q <= T_cap && (!write_cache || q < T_cap), "smart_decoder_step_eval q out of kv_t_cache bounds");
        float* cache_ptr = kv_t_caches[i].data_ptr<float>();

        // 1) Temporal attention reading directly from strided kv_t_caches[i] (0 copy launches!)
        run_attn_layer_fast(
            cur_in, n_dst, hidden,
            nullptr, 0,
            /*has_kv_pre=*/true,
            win_len > 0 ? cache_ptr : nullptr,
            hd2,
            win_len > 0 ? ((T_cap - win_len) * hd2) : 0,
            win_len > 0 ? (r_start * hd2) : 0,
            e_t > 0 ? rt_c.data_ptr<float>() : nullptr, e_t,
            dpt_c.data_ptr<int32_t>(), sst_c.data_ptr<int32_t>(),
            w_t, num_heads, head_dim, scale, /*is_self_attn=*/false, /*has_pos_emb=*/true,
            ws.ping,
            write_cache ? cache_ptr : nullptr, T_cap * hd2, q * hd2,
            ws, handle, stream
        );

        // 2) Map-to-agent attention
        const auto& pt_kv = pt2a_kv_caches[i % num_pt2a];
        run_attn_layer_fast(
            ws.ping, n_dst, hidden,
            nullptr, 0,
            /*has_kv_pre=*/true, pt_kv.size(0) > 0 ? pt_kv.data_ptr<float>() : nullptr, pt_kv.stride(0),
            0, 0,
            e_p > 0 ? rp_c.data_ptr<float>() : nullptr, e_p,
            dpp_c.data_ptr<int32_t>(), ssp_c.data_ptr<int32_t>(),
            w_p, num_heads, head_dim, scale, /*is_self_attn=*/false, /*has_pos_emb=*/true,
            ws.pong,
            nullptr, 0, 0,
            ws, handle, stream
        );

        // 3) Agent-to-agent self-attention (last layer writes directly into final_out!)
        float* step_out = (i + 1 == num_layers) ? final_out.data_ptr<float>() : ws.ping;
        run_attn_layer_fast(
            ws.pong, n_dst, hidden,
            nullptr, 0,
            /*has_kv_pre=*/false, nullptr, 0,
            0, 0,
            e_a > 0 ? ra_c.data_ptr<float>() : nullptr, e_a,
            dpa_c.data_ptr<int32_t>(), ssa_c.data_ptr<int32_t>(),
            w_a, num_heads, head_dim, scale, /*is_self_attn=*/true, /*has_pos_emb=*/true,
            step_out,
            nullptr, 0, 0,
            ws, handle, stream
        );
        cur_in = step_out;
    }
    return final_out;
}

// Single C++ dispatch for multi-token SMART stack (t == 0 or teacher-forced forward)
torch::Tensor smart_decoder_full_eval(
    torch::Tensor feat_a,                       // (N, T, hidden)
    std::vector<torch::Tensor> pt2a_kv_caches,  // num_pt2a_layers x (M, 2*HD)
    std::vector<torch::Tensor> kv_t_caches,     // empty if not saving; else num_layers x (N, T_max, 2*HD)
    torch::Tensor r_t_sorted,
    torch::Tensor dst_ptr_t,
    torch::Tensor src_sorted_t,
    torch::Tensor r_pl2a_sorted,
    torch::Tensor dst_ptr_pl2a,
    torch::Tensor src_sorted_pl2a,
    torch::Tensor r_a2a_sorted,
    torch::Tensor dst_ptr_a2a,
    torch::Tensor src_sorted_a2a,
    std::vector<torch::Tensor> all_weights,
    int64_t num_layers,
    int64_t num_heads,
    int64_t head_dim,
    double scale
) {
    TORCH_CHECK(feat_a.is_cuda(), "smart_decoder_full_eval requires CUDA tensor");
    TORCH_CHECK(feat_a.dim() == 3, "smart_decoder_full_eval requires 3D feat_a");
    TORCH_CHECK(num_layers >= 0, "smart_decoder_full_eval requires num_layers >= 0");
    c10::cuda::CUDAGuard device_guard(feat_a.device());
    constexpr int64_t W_PER_LAYER = 27;
    int64_t num_agent = feat_a.size(0);
    int64_t num_tokens = feat_a.size(1);
    int64_t hidden = feat_a.size(2);
    if (num_agent == 0 || num_tokens == 0 || num_layers == 0) {
        return feat_a.clone();
    }
    int64_t n_flat = num_agent * num_tokens;
    int64_t hd = num_heads * head_dim;
    int64_t hd2 = 2 * hd;
    int64_t num_pt2a = static_cast<int64_t>(pt2a_kv_caches.size());
    bool save_kv = !kv_t_caches.empty();
    TORCH_CHECK(num_pt2a > 0, "smart_decoder_full_eval requires non-empty pt2a_kv_caches");
    for (int64_t i = 0; i < num_pt2a; ++i) {
        TORCH_CHECK(pt2a_kv_caches[i].is_cuda() && pt2a_kv_caches[i].dim() == 2 &&
                    pt2a_kv_caches[i].size(1) == hd2 && pt2a_kv_caches[i].stride(1) == 1,
                    "smart_decoder_full_eval invalid pt2a_kv_caches[", i, "]");
    }
    TORCH_CHECK(static_cast<int64_t>(all_weights.size()) >= num_layers * 3 * W_PER_LAYER,
                "smart_decoder_full_eval requires at least num_layers * 3 * 27 weight tensors");
    if (save_kv) {
        TORCH_CHECK(static_cast<int64_t>(kv_t_caches.size()) >= num_layers,
                    "smart_decoder_full_eval requires kv_t_caches.size() >= num_layers");
        for (int64_t i = 0; i < num_layers; ++i) {
            TORCH_CHECK(kv_t_caches[i].is_cuda() && kv_t_caches[i].dim() == 3 &&
                        kv_t_caches[i].size(0) == num_agent && kv_t_caches[i].size(1) >= num_tokens &&
                        kv_t_caches[i].size(2) == hd2,
                        "smart_decoder_full_eval invalid kv_t_caches[", i, "]");
        }
    }

    auto h_c = feat_a.contiguous();
    auto rt_c = r_t_sorted.contiguous();
    auto dpt_c = dst_ptr_t.contiguous();
    auto sst_c = src_sorted_t.contiguous();
    auto rp_c = r_pl2a_sorted.contiguous();
    auto dpp_c = dst_ptr_pl2a.contiguous();
    auto ssp_c = src_sorted_pl2a.contiguous();
    auto ra_c = r_a2a_sorted.contiguous();
    auto dpa_c = dst_ptr_a2a.contiguous();
    auto ssa_c = src_sorted_a2a.contiguous();

    int64_t e_t = sst_c.size(0);
    int64_t e_p = ssp_c.size(0);
    int64_t e_a = ssa_c.size(0);
    int64_t max_edges = std::max({e_t, e_p, e_a});
    int64_t max_ff_dim = all_weights[19].size(0);
    for (int64_t i = 0; i < num_layers * 3; ++i) {
        max_ff_dim = std::max(max_ff_dim, all_weights[i * W_PER_LAYER + 19].size(0));
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    auto handle = at::cuda::getCurrentCUDABlasHandle();

    bool need_edge_bufs = !(hidden == 64 && num_heads == 4 && head_dim == 8);
    if (!need_edge_bufs) {
        if ((e_t > 0 && (reinterpret_cast<uintptr_t>(rt_c.data_ptr<float>()) & 15u) != 0u) ||
            (e_p > 0 && (reinterpret_cast<uintptr_t>(rp_c.data_ptr<float>()) & 15u) != 0u) ||
            (e_a > 0 && (reinterpret_cast<uintptr_t>(ra_c.data_ptr<float>()) & 15u) != 0u)) {
            need_edge_bufs = true;
        }
        for (int64_t i = 0; !need_edge_bufs && i < num_layers * 3; ++i) {
            if ((reinterpret_cast<uintptr_t>(all_weights[i * W_PER_LAYER + 10].data_ptr<float>()) & 15u) != 0u) {
                need_edge_bufs = true;
            }
        }
    }
    AttnWorkspace ws;
    ws.allocate(n_flat, hidden, hd, max_ff_dim, max_edges, h_c.options(), need_edge_bufs);
    auto final_out = torch::empty({num_agent, num_tokens, hidden}, h_c.options());

    const torch::Tensor* w_base = all_weights.data();
    const float* cur_in = h_c.data_ptr<float>();

    for (int64_t i = 0; i < num_layers; ++i) {
        int64_t base = i * 3 * W_PER_LAYER;
        const torch::Tensor* w_t = w_base + base;
        const torch::Tensor* w_p = w_base + base + W_PER_LAYER;
        const torch::Tensor* w_a = w_base + base + 2 * W_PER_LAYER;

        // 1) Temporal self-attention on (N*T, hidden), optionally writing [0..num_tokens) to kv_t_caches[i]
        run_attn_layer_fast(
            cur_in, n_flat, hidden,
            nullptr, 0,
            /*has_kv_pre=*/false, nullptr, 0,
            0, 0,
            e_t > 0 ? rt_c.data_ptr<float>() : nullptr, e_t,
            dpt_c.data_ptr<int32_t>(), sst_c.data_ptr<int32_t>(),
            w_t, num_heads, head_dim, scale, /*is_self_attn=*/true, /*has_pos_emb=*/true,
            ws.ping,
            nullptr, 0, 0,
            ws, handle, stream
        );
        if (save_kv) {
            // ws.qgs_buf currently holds (N*T, 5*hd); copy [hd..3*hd) into kv_t_caches[i][:, :num_tokens]
            auto kv_tmp = torch::from_blob(
                ws.qgs_buf, {num_agent, num_tokens, 5 * hd}, h_c.options()
            ).narrow(2, hd, hd2);
            kv_t_caches[i].narrow(1, 0, num_tokens).copy_(kv_tmp);
        }

        // Transpose (N, T, H) -> (T, N, H) into ws.pong
        {
            dim3 block(64, 4);
            dim3 grid(static_cast<unsigned int>((n_flat + 3) / 4));
            transpose_3d_01_kernel<<<grid, block, 0, stream>>>(
                ws.ping, ws.pong, num_agent, num_tokens, static_cast<int>(hidden)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        // 2) Map-to-agent attention on (T*N, hidden) -> ws.ping
        const auto& pt_kv = pt2a_kv_caches[i % num_pt2a];
        run_attn_layer_fast(
            ws.pong, n_flat, hidden,
            nullptr, 0,
            /*has_kv_pre=*/true, pt_kv.size(0) > 0 ? pt_kv.data_ptr<float>() : nullptr, pt_kv.stride(0),
            0, 0,
            e_p > 0 ? rp_c.data_ptr<float>() : nullptr, e_p,
            dpp_c.data_ptr<int32_t>(), ssp_c.data_ptr<int32_t>(),
            w_p, num_heads, head_dim, scale, /*is_self_attn=*/false, /*has_pos_emb=*/true,
            ws.ping,
            nullptr, 0, 0,
            ws, handle, stream
        );

        // 3) Agent-to-agent self-attention on (T*N, hidden) -> ws.pong
        run_attn_layer_fast(
            ws.ping, n_flat, hidden,
            nullptr, 0,
            /*has_kv_pre=*/false, nullptr, 0,
            0, 0,
            e_a > 0 ? ra_c.data_ptr<float>() : nullptr, e_a,
            dpa_c.data_ptr<int32_t>(), ssa_c.data_ptr<int32_t>(),
            w_a, num_heads, head_dim, scale, /*is_self_attn=*/true, /*has_pos_emb=*/true,
            ws.pong,
            nullptr, 0, 0,
            ws, handle, stream
        );

        // Transpose (T, N, H) -> (N, T, H) into final_out (last layer) or ws.ping
        float* next_buf = (i + 1 == num_layers) ? final_out.data_ptr<float>() : ws.ping;
        {
            dim3 block(64, 4);
            dim3 grid(static_cast<unsigned int>((n_flat + 3) / 4));
            transpose_3d_01_kernel<<<grid, block, 0, stream>>>(
                ws.pong, next_buf, num_tokens, num_agent, static_cast<int>(hidden)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        cur_in = next_buf;
    }
    return final_out;
}

// ============================================================================
// 6. Fused Autoregressive Step Post-Processing Kernel
// Collapses ~25 tiny PyTorch launches per step (codebook gather, rotate+translate,
// 4-corner mean, atan2 heading, pred_traj/pred_head/pos_a/head_a/head_vector_a
// updates, and next-step motion feature computation) into ONE single CUDA kernel!
// Uses exact non-FMA __fmul_rn/__fadd_rn/__fsub_rn matching PyTorch ops.
// ============================================================================
__global__ void smart_step_postprocess_kernel(
    const float* __restrict__ traj_all_buf,   // (3, V, shift+1, 4, 2)
    const int64_t* __restrict__ agent_types,  // (N,)
    const int64_t* __restrict__ next_tok_idx, // (N,)
    float* __restrict__ pos_a,                // (N, T, 2)
    float* __restrict__ head_a,               // (N, T)
    float* __restrict__ head_vector_a,        // (N, T, 2)
    float* __restrict__ pred_traj,            // (N, num_future, 2)
    float* __restrict__ pred_head,            // (N, num_future)
    int64_t* __restrict__ next_tok_out,       // (N, num_recurrent)
    float* __restrict__ feat_nxt_in,          // (N, 2)
    int64_t N,
    int64_t V,
    int64_t T,
    int64_t num_future,
    int64_t num_recurrent,
    int64_t q,
    int64_t nxt,
    int64_t t_step,
    int shift,
    bool compute_next_feat
) {
    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= N) return;

    const int64_t atype = agent_types[a];
    const int64_t tidx = next_tok_idx[a];
    next_tok_out[a * num_recurrent + t_step] = tidx;
    if (atype < 0 || atype >= 3 || tidx < 0 || tidx >= V) return;

    const float ox = pos_a[(a * T + q) * 2 + 0];
    const float oy = pos_a[(a * T + q) * 2 + 1];
    const float cos_t = head_vector_a[(a * T + q) * 2 + 0];
    const float sin_t = head_vector_a[(a * T + q) * 2 + 1];

    const float* __restrict__ tok_base =
        traj_all_buf + (atype * V + tidx) * static_cast<int64_t>(shift + 1) * 8;

    float last_mx = 0.0f;
    float last_my = 0.0f;
    float last_head = 0.0f;

    for (int s = 1; s <= shift; ++s) {
        const float* __restrict__ seg = tok_base + static_cast<int64_t>(s) * 8;
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float wx0 = 0.0f, wy0 = 0.0f, wx3 = 0.0f, wy3 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float tx = seg[c * 2 + 0];
            const float ty = seg[c * 2 + 1];
            const float wx = __fadd_rn(__fsub_rn(__fmul_rn(tx, cos_t), __fmul_rn(ty, sin_t)), ox);
            const float wy = __fadd_rn(__fadd_rn(__fmul_rn(tx, sin_t), __fmul_rn(ty, cos_t)), oy);
            sum_x = __fadd_rn(sum_x, wx);
            sum_y = __fadd_rn(sum_y, wy);
            if (c == 0) { wx0 = wx; wy0 = wy; }
            if (c == 3) { wx3 = wx; wy3 = wy; }
        }
        const float mx = sum_x * 0.25f;
        const float my = sum_y * 0.25f;
        const float hd = atan2f(__fsub_rn(wy0, wy3), __fsub_rn(wx0, wx3));
        const int64_t out_t = t_step * shift + (s - 1);
        pred_traj[(a * num_future + out_t) * 2 + 0] = mx;
        pred_traj[(a * num_future + out_t) * 2 + 1] = my;
        pred_head[a * num_future + out_t] = hd;
        if (s == shift) {
            last_mx = mx;
            last_my = my;
            last_head = hd;
        }
    }

    pos_a[(a * T + nxt) * 2 + 0] = last_mx;
    pos_a[(a * T + nxt) * 2 + 1] = last_my;
    head_a[a * T + nxt] = last_head;

    if (compute_next_feat) {
        const float hvx = cosf(last_head);
        const float hvy = sinf(last_head);
        head_vector_a[(a * T + nxt) * 2 + 0] = hvx;
        head_vector_a[(a * T + nxt) * 2 + 1] = hvy;
        const float dx = __fsub_rn(last_mx, ox);
        const float dy = __fsub_rn(last_my, oy);
        const float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        const float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
        const float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
        feat_nxt_in[a * 2 + 0] = dist;
        feat_nxt_in[a * 2 + 1] = atan2f(cross, dot);
    }
}

void smart_step_postprocess_cuda(
    torch::Tensor traj_all_buf,
    torch::Tensor agent_types,
    torch::Tensor next_token_idx,
    torch::Tensor pos_a,
    torch::Tensor head_a,
    torch::Tensor head_vector_a,
    torch::Tensor pred_traj,
    torch::Tensor pred_head,
    torch::Tensor next_token_out,
    torch::Tensor feat_nxt_in,
    int64_t q,
    int64_t nxt,
    int64_t t_step,
    int64_t shift,
    bool compute_next_feat
) {
    TORCH_CHECK(pos_a.is_cuda() && traj_all_buf.is_cuda(), "smart_step_postprocess_cuda requires CUDA tensors");
    TORCH_CHECK(pos_a.is_contiguous() && head_a.is_contiguous() && head_vector_a.is_contiguous() &&
                pred_traj.is_contiguous() && pred_head.is_contiguous() && next_token_out.is_contiguous() &&
                feat_nxt_in.is_contiguous(), "smart_step_postprocess_cuda outputs must be contiguous");
    TORCH_CHECK(pos_a.dim() == 3 && pos_a.size(2) == 2, "pos_a must be (N, T, 2)");
    c10::cuda::CUDAGuard device_guard(pos_a.device());

    const int64_t N = pos_a.size(0);
    if (N == 0) return;

    auto tb = ensure_f32_contig(traj_all_buf);
    auto at = ensure_i64_contig(agent_types);
    auto nt = ensure_i64_contig(next_token_idx);

    const int64_t V = tb.size(1);
    const int64_t T = pos_a.size(1);
    const int64_t num_future = pred_traj.size(1);
    const int64_t num_recurrent = next_token_out.size(1);
    TORCH_CHECK(tb.dim() >= 3 && tb.size(0) == 3 && V > 0 && shift >= 1 && tb.size(2) >= shift + 1,
                "smart_step_postprocess_cuda invalid traj_all_buf or shift");
    TORCH_CHECK(at.dim() == 1 && at.size(0) == N && nt.dim() == 1 && nt.size(0) == N,
                "smart_step_postprocess_cuda agent_types / next_token_idx shape mismatch");
    TORCH_CHECK(head_a.dim() == 2 && head_a.size(0) == N && head_a.size(1) == T &&
                head_vector_a.dim() == 3 && head_vector_a.size(0) == N && head_vector_a.size(1) == T && head_vector_a.size(2) == 2,
                "smart_step_postprocess_cuda head_a / head_vector_a shape mismatch");
    TORCH_CHECK(pred_traj.dim() == 3 && pred_traj.size(0) == N && pred_traj.size(2) == 2 &&
                pred_head.dim() == 2 && pred_head.size(0) == N && pred_head.size(1) == num_future &&
                next_token_out.dim() == 2 && next_token_out.size(0) == N &&
                feat_nxt_in.dim() == 2 && feat_nxt_in.size(0) == N && feat_nxt_in.size(1) == 2,
                "smart_step_postprocess_cuda output tensor shape mismatch");
    TORCH_CHECK(q >= 0 && q < T && nxt >= 0 && nxt < T && t_step >= 0 && t_step < num_recurrent &&
                t_step * shift + shift <= num_future,
                "smart_step_postprocess_cuda time indices out of bounds");

    auto stream = at::cuda::getCurrentCUDAStream();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((N + threads - 1) / threads);
    smart_step_postprocess_kernel<<<blocks, threads, 0, stream>>>(
        tb.data_ptr<float>(),
        at.data_ptr<int64_t>(),
        nt.data_ptr<int64_t>(),
        pos_a.data_ptr<float>(),
        head_a.data_ptr<float>(),
        head_vector_a.data_ptr<float>(),
        pred_traj.data_ptr<float>(),
        pred_head.data_ptr<float>(),
        next_token_out.data_ptr<int64_t>(),
        feat_nxt_in.data_ptr<float>(),
        N, V, T, num_future, num_recurrent, q, nxt, t_step, static_cast<int>(shift), compute_next_feat
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ============================================================================
// 7. Single-Dispatch Fused Autoregressive SMART Rollout (t = 0..num_recurrent-1)
// Eliminates ALL per-step Python/ATen dispatches (~750 aten::empty, ~114 addmm,
// ~170 cat, ~93 layer_norm, ~51 cumsum, ~40 index, ~16 argmax) in 100% pure FP32!
// ============================================================================

__global__ void smart_step_postprocess_rollout_kernel(
    const float* __restrict__ traj_all_buf,   // (3, V, shift+1, 4, 2)
    const int64_t* __restrict__ agent_types,  // (N,)
    const int64_t* __restrict__ next_tok_idx, // (N,)
    float* __restrict__ pos_a,                // (N, T, 2)
    float* __restrict__ head_a,               // (N, T)
    float* __restrict__ head_vector_a,        // (N, T, 2)
    float* __restrict__ pred_traj,            // (N, num_future, 2)
    float* __restrict__ pred_head,            // (N, num_future)
    int64_t* __restrict__ next_tok_out,       // (N, num_recurrent)
    float* __restrict__ feat_nxt_in,          // (N, 2)
    float* __restrict__ pos_q_nxt,            // (N, 2) contiguous for next step!
    float* __restrict__ head_q_nxt,           // (N,) contiguous for next step!
    float* __restrict__ head_vec_q_nxt,       // (N, 2) contiguous for next step!
    int64_t N,
    int64_t V,
    int64_t T,
    int64_t num_future,
    int64_t num_recurrent,
    int64_t q,
    int64_t nxt,
    int64_t t_step,
    int shift,
    bool compute_next_feat
) {
    const int64_t a = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (a >= N) return;

    const int64_t atype = agent_types[a];
    const int64_t tidx = next_tok_idx[a];
    next_tok_out[a * num_recurrent + t_step] = tidx;
    if (atype < 0 || atype >= 3 || tidx < 0 || tidx >= V) return;

    const float ox = pos_a[(a * T + q) * 2 + 0];
    const float oy = pos_a[(a * T + q) * 2 + 1];
    const float cos_t = head_vector_a[(a * T + q) * 2 + 0];
    const float sin_t = head_vector_a[(a * T + q) * 2 + 1];

    const float* __restrict__ tok_base =
        traj_all_buf + (atype * V + tidx) * static_cast<int64_t>(shift + 1) * 8;

    float last_mx = 0.0f;
    float last_my = 0.0f;
    float last_head = 0.0f;

    for (int s = 1; s <= shift; ++s) {
        const float* __restrict__ seg = tok_base + static_cast<int64_t>(s) * 8;
        float sum_x = 0.0f;
        float sum_y = 0.0f;
        float wx0 = 0.0f, wy0 = 0.0f, wx3 = 0.0f, wy3 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float tx = seg[c * 2 + 0];
            const float ty = seg[c * 2 + 1];
            const float wx = __fadd_rn(__fsub_rn(__fmul_rn(tx, cos_t), __fmul_rn(ty, sin_t)), ox);
            const float wy = __fadd_rn(__fadd_rn(__fmul_rn(tx, sin_t), __fmul_rn(ty, cos_t)), oy);
            sum_x = __fadd_rn(sum_x, wx);
            sum_y = __fadd_rn(sum_y, wy);
            if (c == 0) { wx0 = wx; wy0 = wy; }
            if (c == 3) { wx3 = wx; wy3 = wy; }
        }
        const float mx = sum_x * 0.25f;
        const float my = sum_y * 0.25f;
        const float hd = atan2f(__fsub_rn(wy0, wy3), __fsub_rn(wx0, wx3));
        const int64_t out_t = t_step * shift + (s - 1);
        pred_traj[(a * num_future + out_t) * 2 + 0] = mx;
        pred_traj[(a * num_future + out_t) * 2 + 1] = my;
        pred_head[a * num_future + out_t] = hd;
        if (s == shift) {
            last_mx = mx;
            last_my = my;
            last_head = hd;
        }
    }

    pos_a[(a * T + nxt) * 2 + 0] = last_mx;
    pos_a[(a * T + nxt) * 2 + 1] = last_my;
    head_a[a * T + nxt] = last_head;

    if (compute_next_feat) {
        const float hvx = cosf(last_head);
        const float hvy = sinf(last_head);
        head_vector_a[(a * T + nxt) * 2 + 0] = hvx;
        head_vector_a[(a * T + nxt) * 2 + 1] = hvy;
        pos_q_nxt[a * 2 + 0] = last_mx;
        pos_q_nxt[a * 2 + 1] = last_my;
        head_q_nxt[a] = last_head;
        head_vec_q_nxt[a * 2 + 0] = hvx;
        head_vec_q_nxt[a * 2 + 1] = hvy;

        const float dx = __fsub_rn(last_mx, ox);
        const float dy = __fsub_rn(last_my, oy);
        const float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
        const float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
        const float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
        feat_nxt_in[a * 2 + 0] = dist;
        feat_nxt_in[a * 2 + 1] = atan2f(cross, dot);
    }
}

struct FourierPackedPtrs {
    const float* freq = nullptr;
    const float* w0 = nullptr;
    const float* b0 = nullptr;
    const float* lnw = nullptr;
    const float* lnb = nullptr;
    const float* w1 = nullptr;
    const float* b1 = nullptr;
    const float* olnw = nullptr;
    const float* olnb = nullptr;
    const float* ow = nullptr;
    const float* ob = nullptr;
    int D = 0;
    int feat_stride = 0;
    float ln_eps = 1e-5f;
    float out_ln_eps = 1e-5f;
};

static FourierPackedPtrs unpack_fourier_f64_h64(
    const std::vector<torch::Tensor>& wt, double ln_eps, double out_ln_eps
) {
    TORCH_CHECK(wt.size() == 11, "Expected 11 Fourier tensors");
    TORCH_CHECK(wt[0].size(1) == 64 && wt[1].size(2) == 64, "Rollout Fourier fast path requires F==64, H==64");
    FourierPackedPtrs p;
    p.freq = wt[0].data_ptr<float>();
    p.w0 = wt[1].data_ptr<float>();
    p.b0 = wt[2].data_ptr<float>();
    p.lnw = wt[3].data_ptr<float>();
    p.lnb = wt[4].data_ptr<float>();
    p.w1 = wt[5].data_ptr<float>();
    p.b1 = wt[6].data_ptr<float>();
    p.olnw = wt[7].data_ptr<float>();
    p.olnb = wt[8].data_ptr<float>();
    p.ow = wt[9].data_ptr<float>();
    p.ob = wt[10].data_ptr<float>();
    p.D = static_cast<int>(wt[0].size(0));
    p.feat_stride = static_cast<int>(wt[1].size(1));
    p.ln_eps = static_cast<float>(ln_eps);
    p.out_ln_eps = static_cast<float>(out_ln_eps);
    return p;
}

static inline torch::Tensor ensure_f32_contig_aligned16(const torch::Tensor& t) {
    auto c = ensure_f32_contig(t);
    if (c.numel() > 0 && ((reinterpret_cast<uintptr_t>(c.data_ptr<float>()) & 15u) != 0u)) {
        return c.clone();
    }
    return c;
}

static void run_fourier_f64_h64_ws(
    const float* c_ptr,
    int64_t N,
    const FourierPackedPtrs& fp,
    const float* cat_sum_ptr,
    float* out_ptr,
    torch::Tensor& fws,
    int64_t& fws_cap,
    const torch::TensorOptions& opts_f32,
    cublasHandle_t handle,
    cudaStream_t stream
) {
    if (N <= 0) return;
    (void)fws;
    (void)fws_cap;
    (void)opts_f32;
    (void)handle;
    const uintptr_t align_or =
        reinterpret_cast<uintptr_t>(fp.w0) |
        reinterpret_cast<uintptr_t>(fp.b0) |
        reinterpret_cast<uintptr_t>(fp.lnw) |
        reinterpret_cast<uintptr_t>(fp.lnb) |
        reinterpret_cast<uintptr_t>(fp.w1) |
        reinterpret_cast<uintptr_t>(fp.b1) |
        reinterpret_cast<uintptr_t>(fp.olnw) |
        reinterpret_cast<uintptr_t>(fp.olnb) |
        reinterpret_cast<uintptr_t>(fp.ow) |
        reinterpret_cast<uintptr_t>(fp.ob) |
        reinterpret_cast<uintptr_t>(cat_sum_ptr) |
        reinterpret_cast<uintptr_t>(out_ptr);
    TORCH_CHECK((align_or & 15u) == 0u, "run_fourier_f64_h64_ws requires 16-byte aligned Fourier buffers");
    dim3 block(32, 8);
    dim3 grid(static_cast<unsigned int>((N + 63) >> 6));
    fused_fourier_all_f64_h64_kernel<<<grid, block, 0, stream>>>(
        c_ptr, fp.freq, fp.w0, fp.b0, fp.lnw, fp.lnb,
        fp.w1, fp.b1, cat_sum_ptr, fp.olnw, fp.olnb, fp.ow, fp.ob, out_ptr,
        N, fp.D, fp.feat_stride, fp.ln_eps, fp.out_ln_eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void smart_decoder_rollout_cuda(
    torch::Tensor h_query_0,
    std::vector<torch::Tensor> kv_t_caches,
    std::vector<torch::Tensor> pt2a_kv_caches,
    torch::Tensor traj_all_buf,
    torch::Tensor all_token_embs,
    torch::Tensor agent_types,
    torch::Tensor static_cat_sum_1,
    torch::Tensor mask,
    torch::Tensor pos_a,
    torch::Tensor head_a,
    torch::Tensor head_vector_a,
    torch::Tensor pos_pl,
    torch::Tensor orient_pl,
    torch::Tensor ptr_agent,
    torch::Tensor ptr_pl,
    torch::Tensor pred_traj,
    torch::Tensor pred_head,
    torch::Tensor next_token_out,
    std::vector<torch::Tensor> all_attn_weights,
    std::vector<torch::Tensor> r_t_weights,
    std::vector<torch::Tensor> r_a2a_weights,
    std::vector<torch::Tensor> r_pt2a_weights,
    std::vector<torch::Tensor> x_a_weights,
    std::vector<double> fourier_eps,
    std::vector<torch::Tensor> head_fusion_weights,
    std::vector<double> head_fusion_eps,
    int64_t H_tok,
    int64_t num_recurrent,
    int64_t shift,
    int64_t t_window,
    int64_t num_layers,
    int64_t num_heads,
    int64_t head_dim,
    double scale,
    double a2a_radius,
    int64_t a2a_max_neighbors,
    double pl2a_radius,
    int64_t pl2a_max_neighbors
) {
    TORCH_CHECK(h_query_0.is_cuda(), "smart_decoder_rollout_cuda requires CUDA tensors");
    TORCH_CHECK(h_query_0.dim() == 2, "smart_decoder_rollout_cuda requires 2D h_query_0");
    TORCH_CHECK(num_recurrent >= 0, "smart_decoder_rollout_cuda requires num_recurrent >= 0");
    TORCH_CHECK(t_window >= 0, "smart_decoder_rollout_cuda requires t_window >= 0");
    c10::cuda::CUDAGuard device_guard(h_query_0.device());

    const int64_t N = h_query_0.size(0);
    const int64_t hidden = h_query_0.size(1);
    if (N == 0 || num_recurrent == 0) return;

    TORCH_CHECK(hidden == 64, "smart_decoder_rollout_cuda requires hidden_dim == 64");
    TORCH_CHECK(r_t_weights.size() == 11 && r_a2a_weights.size() == 11 &&
                r_pt2a_weights.size() == 11 && x_a_weights.size() == 11,
                "Expected 11 Fourier weight tensors for each of r_t, r_a2a, r_pt2a, x_a");
    TORCH_CHECK(fourier_eps.size() == 8, "Expected 8 fourier_eps");
    TORCH_CHECK(head_fusion_weights.size() == 16 && head_fusion_eps.size() == 3, "Expected 16 head_fusion_weights and 3 eps");
    TORCH_CHECK(pos_a.is_cuda() && head_a.is_cuda() && head_vector_a.is_cuda() &&
                pred_traj.is_cuda() && pred_head.is_cuda() && next_token_out.is_cuda(),
                "In-place rollout state/output tensors must be CUDA tensors");
    TORCH_CHECK(pos_a.is_contiguous() && head_a.is_contiguous() && head_vector_a.is_contiguous() &&
                pred_traj.is_contiguous() && pred_head.is_contiguous() && next_token_out.is_contiguous(),
                "In-place rollout state/output tensors must be contiguous");

    auto hq0_c = ensure_f32_contig_aligned16(h_query_0);
    auto tb_c = ensure_f32_contig(traj_all_buf);
    auto ate_c = ensure_f32_contig(all_token_embs);
    auto at_c = ensure_i64_contig(agent_types);
    auto cat_c = ensure_f32_contig_aligned16(static_cat_sum_1);
    auto mask_c = (mask.scalar_type() == torch::kBool && mask.is_contiguous()) ? mask : mask.to(torch::kBool).contiguous();
    auto ppl_c = ensure_f32_contig(pos_pl);
    auto opl_c = ensure_f32_contig(orient_pl);
    auto ptra_c = ensure_i64_contig(ptr_agent);
    auto ptrp_c = ensure_i64_contig(ptr_pl);

    std::vector<torch::Tensor> rt_c(11), ra_c(11), rp_c(11), xa_c(11), hfw_c(16);
    for (int i = 0; i < 11; ++i) {
        rt_c[i] = ensure_f32_contig_aligned16(r_t_weights[i]);
        ra_c[i] = ensure_f32_contig_aligned16(r_a2a_weights[i]);
        rp_c[i] = ensure_f32_contig_aligned16(r_pt2a_weights[i]);
        xa_c[i] = ensure_f32_contig_aligned16(x_a_weights[i]);
    }
    for (int i = 0; i < 16; ++i) {
        hfw_c[i] = ensure_f32_contig_aligned16(head_fusion_weights[i]);
    }

    const FourierPackedPtrs fp_t = unpack_fourier_f64_h64(rt_c, fourier_eps[0], fourier_eps[1]);
    const FourierPackedPtrs fp_a = unpack_fourier_f64_h64(ra_c, fourier_eps[2], fourier_eps[3]);
    const FourierPackedPtrs fp_p = unpack_fourier_f64_h64(rp_c, fourier_eps[4], fourier_eps[5]);
    const FourierPackedPtrs fp_x = unpack_fourier_f64_h64(xa_c, fourier_eps[6], fourier_eps[7]);

    TORCH_CHECK(tb_c.dim() >= 3 && tb_c.size(0) == 3 && shift >= 1 && tb_c.size(2) >= shift + 1,
                "smart_decoder_rollout_cuda invalid traj_all_buf or shift");
    TORCH_CHECK(pos_a.dim() == 3 && pos_a.size(0) == N && pos_a.size(2) == 2,
                "smart_decoder_rollout_cuda pos_a must be (N, T, 2)");
    const int64_t V = tb_c.size(1);
    const int64_t T = pos_a.size(1);
    TORCH_CHECK(head_a.dim() == 2 && head_a.size(0) == N && head_a.size(1) == T &&
                head_vector_a.dim() == 3 && head_vector_a.size(0) == N && head_vector_a.size(1) == T && head_vector_a.size(2) == 2 &&
                mask_c.dim() == 2 && mask_c.size(0) == N && mask_c.size(1) == T &&
                at_c.dim() == 1 && at_c.size(0) == N &&
                pred_traj.dim() == 3 && pred_traj.size(0) == N && pred_traj.size(2) == 2 &&
                pred_head.dim() == 2 && pred_head.size(0) == N &&
                next_token_out.dim() == 2 && next_token_out.size(0) == N &&
                ppl_c.dim() == 2 && ppl_c.size(1) >= 2 &&
                ptra_c.dim() == 1 && ptra_c.size(0) >= 2 &&
                ptrp_c.dim() == 1 && ptrp_c.size(0) == ptra_c.size(0),
                "smart_decoder_rollout_cuda tensor shape mismatch");
    const int64_t M = ppl_c.size(0);
    const int64_t num_future = pred_traj.size(1);
    TORCH_CHECK(pred_head.size(1) == num_future, "smart_decoder_rollout_cuda pred_head shape mismatch");
    const int num_graphs = static_cast<int>(ptra_c.size(0) - 1);
    const int pos_dim_pl = static_cast<int>(ppl_c.size(1));
    const int64_t hd = num_heads * head_dim;
    const int64_t hd2 = 2 * hd;
    const int64_t num_pt2a = static_cast<int64_t>(pt2a_kv_caches.size());
    constexpr int64_t W_PER_LAYER = 27;
    TORCH_CHECK(num_layers > 0 && num_pt2a > 0 && shift >= 1 && H_tok >= 1 && V > 0,
                "smart_decoder_rollout_cuda invalid layer/token configuration");
    for (int64_t i = 0; i < num_pt2a; ++i) {
        TORCH_CHECK(pt2a_kv_caches[i].is_cuda() && pt2a_kv_caches[i].dim() == 2 &&
                    pt2a_kv_caches[i].size(1) == hd2 && pt2a_kv_caches[i].stride(1) == 1,
                    "smart_decoder_rollout_cuda invalid pt2a_kv_caches[", i, "]");
    }
    TORCH_CHECK(static_cast<int64_t>(kv_t_caches.size()) >= num_layers &&
                static_cast<int64_t>(all_attn_weights.size()) >= num_layers * 3 * W_PER_LAYER,
                "smart_decoder_rollout_cuda insufficient kv_t_caches or all_attn_weights");
    TORCH_CHECK(H_tok + num_recurrent - 1 < T && num_recurrent * shift <= num_future &&
                next_token_out.size(1) >= num_recurrent,
                "smart_decoder_rollout_cuda horizon exceeds allocated buffer size");
    for (int64_t i = 0; i < num_layers; ++i) {
        TORCH_CHECK(kv_t_caches[i].is_cuda() && kv_t_caches[i].is_contiguous() && kv_t_caches[i].dim() == 3 &&
                    kv_t_caches[i].size(0) == N && kv_t_caches[i].size(1) >= H_tok + num_recurrent - 1 &&
                    kv_t_caches[i].size(2) == hd2,
                    "smart_decoder_rollout_cuda invalid kv_t_caches[", i, "]");
    }

    int64_t max_ff_dim = all_attn_weights[19].size(0);
    for (int64_t i = 0; i < num_layers * 3; ++i) {
        max_ff_dim = std::max(max_ff_dim, all_attn_weights[i * W_PER_LAYER + 19].size(0));
    }

    auto opts_f32 = hq0_c.options().dtype(torch::kFloat32);
    auto opts_i32 = hq0_c.options().dtype(torch::kInt32);
    auto opts_i64 = hq0_c.options().dtype(torch::kInt64);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto handle = at::cuda::getCurrentCUDABlasHandle();

    // Persistent rollout state buffers (allocated ONCE for all num_recurrent steps!)
    auto h_cur_buf = torch::empty({N, 64}, opts_f32);
    auto head_mid_buf = torch::empty({N, 64}, opts_f32);
    auto logits_buf = torch::empty({N, V}, opts_f32);
    auto next_tok_buf = torch::empty({N}, opts_i64);
    auto feat_nxt_buf = torch::empty({N, 2}, opts_f32);
    auto x_a_nxt_buf = torch::empty({N, 64}, opts_f32);
    auto fus_mid128_buf = torch::empty({N, 128}, opts_f32);
    auto fus_mid64_buf = torch::empty({N, 64}, opts_f32);
    auto pos_q_buf = torch::empty({N, 2}, opts_f32);
    auto head_q_buf = torch::empty({N}, opts_f32);
    auto head_vec_q_buf = torch::empty({N, 2}, opts_f32);

    // Persistent CSR count / ptr / totals buffers + pinned host staging
    auto counts_t = torch::empty({N}, opts_i32);
    auto counts_a = torch::empty({N}, opts_i32);
    auto counts_p = torch::empty({N}, opts_i32);
    auto dst_ptr_t = torch::empty({N + 1}, opts_i32);
    auto dst_ptr_a = torch::empty({N + 1}, opts_i32);
    auto dst_ptr_p = torch::empty({N + 1}, opts_i32);
    auto d_totals = torch::empty({3}, opts_i32);
    auto h_totals_t = torch::empty({3}, torch::TensorOptions().dtype(torch::kInt32).pinned_memory(true));
    int32_t* h_totals = h_totals_t.data_ptr<int32_t>();

    // Grow-only dynamic edge & Fourier & Attention workspaces (zero realloc after warmup step!)
    torch::Tensor src_t_buf, rel_t_buf, emb_t_buf;
    torch::Tensor src_a_buf, rel_a_buf, emb_a_buf;
    torch::Tensor src_p_buf, rel_p_buf, emb_p_buf;
    int64_t cap_t = 0, cap_a = 0, cap_p = 0;

    torch::Tensor fws_buf;
    int64_t fws_cap = 0;

    AttnWorkspace attn_ws;
    int64_t attn_ws_edge_cap = -1;

    // Pointers to live head & fusion weights
    const float* hw0 = hfw_c[0].data_ptr<float>();
    const float* hb0 = hfw_c[1].data_ptr<float>();
    const float* hlnw = hfw_c[2].data_ptr<float>();
    const float* hlnb = hfw_c[3].data_ptr<float>();
    const float* hw1 = hfw_c[4].data_ptr<float>();
    const float* hb1 = hfw_c[5].data_ptr<float>();
    const float head_ln_eps = static_cast<float>(head_fusion_eps[0]);

    const float* fw0 = hfw_c[6].data_ptr<float>();
    const float* fb0 = hfw_c[7].data_ptr<float>();
    const float* fln0w = hfw_c[8].data_ptr<float>();
    const float* fln0b = hfw_c[9].data_ptr<float>();
    const float* fw1 = hfw_c[10].data_ptr<float>();
    const float* fb1 = hfw_c[11].data_ptr<float>();
    const float* fln1w = hfw_c[12].data_ptr<float>();
    const float* fln1b = hfw_c[13].data_ptr<float>();
    const float* fw2 = hfw_c[14].data_ptr<float>();
    const float* fb2 = hfw_c[15].data_ptr<float>();
    const float fus_ln0_eps = static_cast<float>(head_fusion_eps[1]);
    const float fus_ln1_eps = static_cast<float>(head_fusion_eps[2]);

    const float r_a2a_sq = (a2a_radius > 0.0) ? (static_cast<float>(a2a_radius) * static_cast<float>(a2a_radius)) : 0.0f;
    const float r_pl2a_sq = (pl2a_radius > 0.0) ? (static_cast<float>(pl2a_radius) * static_cast<float>(pl2a_radius)) : 0.0f;
    const int threads_n = 256;
    const int blocks_n = static_cast<int>((N + threads_n - 1) / threads_n);
    constexpr int R_WARPS = 4;
    dim3 rblock(32, R_WARPS);
    dim3 rgrid(static_cast<unsigned int>((N + R_WARPS - 1) / R_WARPS));
    dim3 b16(32, 4);
    dim3 g16(static_cast<unsigned int>((N + 15) >> 4));

    const torch::Tensor* w_base = all_attn_weights.data();

    // Helper lambda: token_predict_head(h_in) + argmax + postprocess + (if compute_nxt: x_a_emb + gather_fusion_emb -> h_cur_buf)
    auto run_head_post_embed = [&](const float* h_in_ptr, int64_t q, int64_t nxt, int64_t t_step, bool compute_nxt) {
        // 1) token_predict_head: Linear(64->64)+b+LN+ReLU -> Linear(64->V) -> fused bias+argmax
        fused_linear64_64_bias_ln_relu_kernel<<<g16, b16, 0, stream>>>(
            h_in_ptr, hw0, hb0, hlnw, hlnb, head_mid_buf.data_ptr<float>(), N, head_ln_eps
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        cublas_gemm_nt(handle, N, V, 64, head_mid_buf.data_ptr<float>(), hw1, logits_buf.data_ptr<float>());
        add_bias_argmax_kernel<<<static_cast<unsigned int>(N), 256, 0, stream>>>(
            logits_buf.data_ptr<float>(), hb1, next_tok_buf.data_ptr<int64_t>(), N, V
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 2) postprocess: update pos_a, head_a, head_vector_a, pred_traj, pred_head, next_token_out,
        //    feat_nxt_buf, AND contiguous (pos_q_buf, head_q_buf, head_vec_q_buf) for next step!
        smart_step_postprocess_rollout_kernel<<<blocks_n, threads_n, 0, stream>>>(
            tb_c.data_ptr<float>(), at_c.data_ptr<int64_t>(), next_tok_buf.data_ptr<int64_t>(),
            pos_a.data_ptr<float>(), head_a.data_ptr<float>(), head_vector_a.data_ptr<float>(),
            pred_traj.data_ptr<float>(), pred_head.data_ptr<float>(), next_token_out.data_ptr<int64_t>(),
            feat_nxt_buf.data_ptr<float>(),
            pos_q_buf.data_ptr<float>(), head_q_buf.data_ptr<float>(), head_vec_q_buf.data_ptr<float>(),
            N, V, T, num_future, num_recurrent, q, nxt, t_step, static_cast<int>(shift), compute_nxt
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        if (compute_nxt) {
            // 3) x_a_emb(feat_nxt_buf, cat_sum=static_cat_sum_1) -> x_a_nxt_buf
            run_fourier_f64_h64_ws(
                feat_nxt_buf.data_ptr<float>(), N, fp_x, cat_c.data_ptr<float>(),
                x_a_nxt_buf.data_ptr<float>(), fws_buf, fws_cap, opts_f32, handle, stream
            );
            // 4) Fused gather(all_token_embs[type, tok]) + concat(x_a_nxt) + fusion_emb(128->128->64->64) -> h_cur_buf
            fused_gather_linear128_128_ln_relu_kernel<<<g16, b16, 0, stream>>>(
                ate_c.data_ptr<float>(), at_c.data_ptr<int64_t>(), next_tok_buf.data_ptr<int64_t>(),
                x_a_nxt_buf.data_ptr<float>(), fw0, fb0, fln0w, fln0b,
                fus_mid128_buf.data_ptr<float>(), N, V, fus_ln0_eps
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            fused_linear128_64_bias_ln_relu_kernel<<<g16, b16, 0, stream>>>(
                fus_mid128_buf.data_ptr<float>(), fw1, fb1, fln1w, fln1b,
                fus_mid64_buf.data_ptr<float>(), N, fus_ln1_eps
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            dim3 ggrid2(2, static_cast<unsigned int>((N + 15) >> 4));
            gemm_nt_k64_bias_kernel<false, false, false><<<ggrid2, b16, 0, stream>>>(
                fus_mid64_buf.data_ptr<float>(), fw2, fb2, h_cur_buf.data_ptr<float>(),
                nullptr, 0, 0, 0, 0, N, 64
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    };

    // Step t = 0: head + postprocess + embed next token (from h_query_0)
    run_head_post_embed(hq0_c.data_ptr<float>(), H_tok - 1, H_tok, 0, num_recurrent > 1);

    // Steps t = 1 .. num_recurrent - 1
    for (int64_t t = 1; t < num_recurrent; ++t) {
        const int64_t q = H_tok - 1 + t;
        const int64_t nxt = H_tok + t;
        const int64_t r_start = std::max<int64_t>(0, q - t_window);
        const int64_t win_len = q - r_start;
        const bool compute_nxt = (t + 1 < num_recurrent);

        // 1. Edge count kernels + single 3-block prefix-sum+totals kernel -> ONE 12-byte D2H sync
        if (win_len > 0) {
            temporal_count_strided_kernel<<<blocks_n, threads_n, 0, stream>>>(
                mask_c.data_ptr<bool>(), counts_t.data_ptr<int32_t>(), N,
                static_cast<int>(T), static_cast<int>(r_start), static_cast<int>(win_len)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if (r_a2a_sq > 0.0f) {
            radius_2d_count_warp_kernel<<<rgrid, rblock, 0, stream>>>(
                pos_q_buf.data_ptr<float>(), pos_q_buf.data_ptr<float>(),
                ptra_c.data_ptr<int64_t>(), ptra_c.data_ptr<int64_t>(),
                counts_a.data_ptr<int32_t>(), N, num_graphs, 2, 2,
                r_a2a_sq, static_cast<int>(a2a_max_neighbors), true
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        if (M > 0 && r_pl2a_sq > 0.0f) {
            radius_2d_count_warp_kernel<<<rgrid, rblock, 0, stream>>>(
                ppl_c.data_ptr<float>(), pos_q_buf.data_ptr<float>(),
                ptrp_c.data_ptr<int64_t>(), ptra_c.data_ptr<int64_t>(),
                counts_p.data_ptr<int32_t>(), N, num_graphs, pos_dim_pl, 2,
                r_pl2a_sq, static_cast<int>(pl2a_max_neighbors), false
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        prefix_sum_3_i32_kernel<<<3, 256, 0, stream>>>(
            counts_t.data_ptr<int32_t>(), dst_ptr_t.data_ptr<int32_t>(), win_len > 0,
            counts_a.data_ptr<int32_t>(), dst_ptr_a.data_ptr<int32_t>(), r_a2a_sq > 0.0f,
            counts_p.data_ptr<int32_t>(), dst_ptr_p.data_ptr<int32_t>(), M > 0 && r_pl2a_sq > 0.0f,
            d_totals.data_ptr<int32_t>(), N
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        C10_CUDA_CHECK(cudaMemcpyAsync(h_totals, d_totals.data_ptr<int32_t>(), 3 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        C10_CUDA_CHECK(cudaStreamSynchronize(stream));

        const int64_t e_t = static_cast<int64_t>(h_totals[0]);
        const int64_t e_a = static_cast<int64_t>(h_totals[1]);
        const int64_t e_p = static_cast<int64_t>(h_totals[2]);

        // Ensure grow-only edge & Fourier output capacities
        if (e_t > cap_t) {
            cap_t = std::max<int64_t>(e_t, e_t + (e_t >> 2) + 64);
            src_t_buf = torch::empty({cap_t}, opts_i32);
            rel_t_buf = torch::empty({cap_t, 4}, opts_f32);
            emb_t_buf = torch::empty({cap_t, 64}, opts_f32);
        }
        if (e_a > cap_a) {
            cap_a = std::max<int64_t>(e_a, e_a + (e_a >> 2) + 64);
            src_a_buf = torch::empty({cap_a}, opts_i32);
            rel_a_buf = torch::empty({cap_a, 3}, opts_f32);
            emb_a_buf = torch::empty({cap_a, 64}, opts_f32);
        }
        if (e_p > cap_p) {
            cap_p = std::max<int64_t>(e_p, e_p + (e_p >> 2) + 64);
            src_p_buf = torch::empty({cap_p}, opts_i32);
            rel_p_buf = torch::empty({cap_p, 3}, opts_f32);
            emb_p_buf = torch::empty({cap_p, 64}, opts_f32);
        }

        // 2. Fill CSR edges & relative features + run 3x fused Fourier embeddings
        if (e_t > 0) {
            temporal_csr_rel_feat_fill_strided_kernel<<<blocks_n, threads_n, 0, stream>>>(
                mask_c.data_ptr<bool>(), pos_a.data_ptr<float>(), head_a.data_ptr<float>(),
                head_vec_q_buf.data_ptr<float>(), dst_ptr_t.data_ptr<int32_t>(),
                src_t_buf.data_ptr<int32_t>(), rel_t_buf.data_ptr<float>(),
                N, static_cast<int>(T), static_cast<int>(r_start), static_cast<int>(q), static_cast<int>(win_len)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            run_fourier_f64_h64_ws(
                rel_t_buf.data_ptr<float>(), e_t, fp_t, nullptr,
                emb_t_buf.data_ptr<float>(), fws_buf, fws_cap, opts_f32, handle, stream
            );
        }
        if (e_a > 0) {
            radius_2d_csr_rel_feat_fill_warp_kernel<<<rgrid, rblock, 0, stream>>>(
                pos_q_buf.data_ptr<float>(), head_q_buf.data_ptr<float>(),
                pos_q_buf.data_ptr<float>(), head_q_buf.data_ptr<float>(), head_vec_q_buf.data_ptr<float>(),
                ptra_c.data_ptr<int64_t>(), ptra_c.data_ptr<int64_t>(),
                dst_ptr_a.data_ptr<int32_t>(), src_a_buf.data_ptr<int32_t>(), rel_a_buf.data_ptr<float>(),
                N, num_graphs, 2, 2, r_a2a_sq, true
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            run_fourier_f64_h64_ws(
                rel_a_buf.data_ptr<float>(), e_a, fp_a, nullptr,
                emb_a_buf.data_ptr<float>(), fws_buf, fws_cap, opts_f32, handle, stream
            );
        }
        if (e_p > 0) {
            radius_2d_csr_rel_feat_fill_warp_kernel<<<rgrid, rblock, 0, stream>>>(
                ppl_c.data_ptr<float>(), opl_c.data_ptr<float>(),
                pos_q_buf.data_ptr<float>(), head_q_buf.data_ptr<float>(), head_vec_q_buf.data_ptr<float>(),
                ptrp_c.data_ptr<int64_t>(), ptra_c.data_ptr<int64_t>(),
                dst_ptr_p.data_ptr<int32_t>(), src_p_buf.data_ptr<int32_t>(), rel_p_buf.data_ptr<float>(),
                N, num_graphs, pos_dim_pl, 2, r_pl2a_sq, false
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            run_fourier_f64_h64_ws(
                rel_p_buf.data_ptr<float>(), e_p, fp_p, nullptr,
                emb_p_buf.data_ptr<float>(), fws_buf, fws_cap, opts_f32, handle, stream
            );
        }

        // 3. Ensure grow-only AttnWorkspace capacity & run all num_layers x 3 attention layers
        bool rollout_need_edge_bufs = !(hidden == 64 && num_heads == 4 && head_dim == 8);
        if (!rollout_need_edge_bufs) {
            for (int64_t i = 0; i < num_layers * 3; ++i) {
                if ((reinterpret_cast<uintptr_t>(w_base[i * W_PER_LAYER + 10].data_ptr<float>()) & 15u) != 0u) {
                    rollout_need_edge_bufs = true;
                    break;
                }
            }
        }
        const int64_t max_edges = rollout_need_edge_bufs ? std::max({e_t, e_a, e_p}) : 0;
        if (max_edges > attn_ws_edge_cap) {
            attn_ws_edge_cap = rollout_need_edge_bufs
                ? std::max<int64_t>(max_edges, max_edges + (max_edges >> 2) + 64)
                : 0;
            attn_ws.allocate(N, hidden, hd, max_ff_dim, attn_ws_edge_cap, opts_f32, rollout_need_edge_bufs);
        }

        const float* cur_in = h_cur_buf.data_ptr<float>();
        for (int64_t i = 0; i < num_layers; ++i) {
            const int64_t base = i * 3 * W_PER_LAYER;
            const torch::Tensor* w_t = w_base + base;
            const torch::Tensor* w_p = w_base + base + W_PER_LAYER;
            const torch::Tensor* w_a = w_base + base + 2 * W_PER_LAYER;

            const int64_t T_cap = kv_t_caches[i].size(1);
            float* cache_ptr = kv_t_caches[i].data_ptr<float>();

            run_attn_layer_fast(
                cur_in, N, hidden,
                nullptr, 0,
                /*has_kv_pre=*/true,
                win_len > 0 ? cache_ptr : nullptr,
                hd2,
                win_len > 0 ? ((T_cap - win_len) * hd2) : 0,
                win_len > 0 ? (r_start * hd2) : 0,
                e_t > 0 ? emb_t_buf.data_ptr<float>() : nullptr, e_t,
                dst_ptr_t.data_ptr<int32_t>(), e_t > 0 ? src_t_buf.data_ptr<int32_t>() : nullptr,
                w_t, num_heads, head_dim, scale, /*is_self_attn=*/false, /*has_pos_emb=*/true,
                attn_ws.ping,
                compute_nxt ? cache_ptr : nullptr, T_cap * hd2, q * hd2,
                attn_ws, handle, stream
            );

            const auto& pt_kv = pt2a_kv_caches[i % num_pt2a];
            run_attn_layer_fast(
                attn_ws.ping, N, hidden,
                nullptr, 0,
                /*has_kv_pre=*/true, pt_kv.size(0) > 0 ? pt_kv.data_ptr<float>() : nullptr, pt_kv.stride(0),
                0, 0,
                e_p > 0 ? emb_p_buf.data_ptr<float>() : nullptr, e_p,
                dst_ptr_p.data_ptr<int32_t>(), e_p > 0 ? src_p_buf.data_ptr<int32_t>() : nullptr,
                w_p, num_heads, head_dim, scale, /*is_self_attn=*/false, /*has_pos_emb=*/true,
                attn_ws.pong,
                nullptr, 0, 0,
                attn_ws, handle, stream
            );

            float* step_out = (i + 1 == num_layers) ? h_cur_buf.data_ptr<float>() : attn_ws.ping;
            run_attn_layer_fast(
                attn_ws.pong, N, hidden,
                nullptr, 0,
                /*has_kv_pre=*/false, nullptr, 0,
                0, 0,
                e_a > 0 ? emb_a_buf.data_ptr<float>() : nullptr, e_a,
                dst_ptr_a.data_ptr<int32_t>(), e_a > 0 ? src_a_buf.data_ptr<int32_t>() : nullptr,
                w_a, num_heads, head_dim, scale, /*is_self_attn=*/true, /*has_pos_emb=*/true,
                step_out,
                nullptr, 0, 0,
                attn_ws, handle, stream
            );
            cur_in = step_out;
        }

        // 4. Predict next token + postprocess + embed next token
        run_head_post_embed(h_cur_buf.data_ptr<float>(), q, nxt, t, compute_nxt);
    }
}

TORCH_LIBRARY_IMPL(pufferlib, CUDA, m) {
    m.impl("radius_2d_cuda", &radius_2d_cuda);
    m.impl("radius_2d_csr_rel_feat_cuda", &radius_2d_csr_rel_feat_cuda);
    m.impl("temporal_csr_rel_feat_cuda", &temporal_csr_rel_feat_cuda);
    m.impl("smart_step_edges_cuda", &smart_step_edges_cuda);
    m.impl("smart_t0_edges_cuda", &smart_t0_edges_cuda);
    m.impl("fourier_embed_eval_cuda", &fourier_embed_eval_cuda);
    m.impl("build_csr_cuda", &build_csr_cuda);
    m.impl("smart_attn_layer_eval", &smart_attn_layer_eval);
    m.impl("smart_decoder_step_eval", &smart_decoder_step_eval);
    m.impl("smart_decoder_full_eval", &smart_decoder_full_eval);
    m.impl("smart_step_postprocess_cuda", &smart_step_postprocess_cuda);
    m.impl("smart_decoder_rollout_cuda", &smart_decoder_rollout_cuda);
}

}  // namespace pufferlib
