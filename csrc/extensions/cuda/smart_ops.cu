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
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

namespace pufferlib {

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;

__device__ __forceinline__ float wrap_angle_f32(float angle) {
    float w = fmodf(angle + kPi, kTwoPi);
    if (w < 0.0f) {
        w += kTwoPi;
    }
    return w - kPi;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffff, val, 16);
    val += __shfl_xor_sync(0xffffffff, val, 8);
    val += __shfl_xor_sync(0xffffffff, val, 4);
    val += __shfl_xor_sync(0xffffffff, val, 2);
    val += __shfl_xor_sync(0xffffffff, val, 1);
    return val;
}

inline void check_cublas(cublasStatus_t status, const char* msg) {
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, msg, " (cublasStatus=", static_cast<int>(status), ")");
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
// Warp-shuffle LayerNorm & Fused Elementwise / Residual Kernels
// ============================================================================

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

__global__ void add_bias_opt_relu_kernel(
    float* __restrict__ data,
    const float* __restrict__ bias,
    int64_t num_rows,
    int cols,
    bool do_relu
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = num_rows * cols;
    if (idx >= total) return;
    int col = static_cast<int>(idx % cols);
    float v = data[idx] + bias[col];
    data[idx] = do_relu ? fmaxf(v, 0.0f) : v;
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
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = num_agents * hd2;
    if (idx >= total) return;
    int64_t a = idx / hd2;
    int c = static_cast<int>(idx - a * hd2);
    kv_cache[a * cache_agent_stride + cache_q_off + c] = qkvgs_buf[a * src_stride + src_col_off + c];
}

// Transpose (A, B, D) <-> (B, A, D)
__global__ void transpose_3d_01_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t A,
    int64_t B,
    int D
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = A * B * D;
    if (idx >= total) return;
    int c = static_cast<int>(idx % D);
    int64_t row = idx / D;
    int64_t a = row / B;
    int64_t b = row - a * B;
    dst[(b * A + a) * D + c] = src[idx];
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
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "radius_2d_cuda requires CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && y.dtype() == torch::kFloat32, "float32 required");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 2 && y.dim() == 2 && y.size(1) == 2, "2D (N, 2) required");
    c10::cuda::CUDAGuard device_guard(x.device());

    auto x_c = x.contiguous();
    auto y_c = y.contiguous();
    auto px_c = ptr_x.to(torch::kInt64).contiguous();
    auto py_c = ptr_y.to(torch::kInt64).contiguous();

    int64_t num_y = y_c.size(0);
    int num_graphs = static_cast<int>(px_c.size(0) - 1);
    auto opts_i64 = x_c.options().dtype(torch::kInt64);

    if (num_y == 0 || x_c.size(0) == 0 || num_graphs <= 0) {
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
// ============================================================================

__global__ void radius_2d_count_i32_kernel(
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
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_dst) return;

    int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_dst, num_graphs);
    int64_t xs = ptr_src[g];
    int64_t xe = ptr_src[g + 1];
    float y0 = pos_dst[i * pos_dim_d];
    float y1 = pos_dst[i * pos_dim_d + 1];

    int cnt = 0;
    for (int64_t j = xs; j < xe; ++j) {
        if (exclude_self && j == i) continue;
        float dx = pos_src[j * pos_dim_s] - y0;
        float dy = pos_src[j * pos_dim_s + 1] - y1;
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

__global__ void radius_2d_csr_rel_feat_fill_kernel(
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
    int max_num_neighbors,
    bool exclude_self
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= num_dst) return;

    int32_t start = dst_ptr[i];
    int32_t end = dst_ptr[i + 1];
    if (start == end) return;

    int g = (num_graphs == 1) ? 0 : find_graph_idx(i, ptr_dst, num_graphs);
    int64_t xs = ptr_src[g];
    int64_t xe = ptr_src[g + 1];
    float y0 = pos_dst[i * pos_dim_d];
    float y1 = pos_dst[i * pos_dim_d + 1];
    float h_dst = head_dst[i];
    float hvx = head_vec_dst[i * 2];
    float hvy = head_vec_dst[i * 2 + 1];

    int32_t pos = start;
    for (int64_t j = xs; j < xe; ++j) {
        if (exclude_self && j == i) continue;
        float dx = pos_src[j * pos_dim_s] - y0;
        float dy = pos_src[j * pos_dim_s + 1] - y1;
        float d2 = fmaf(dy, dy, dx * dx);
        if (d2 < r_sq) {
            out_src[pos] = static_cast<int32_t>(j);
            float dist = sqrtf(__fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy)));
            float cross = __fsub_rn(__fmul_rn(hvx, dy), __fmul_rn(hvy, dx));
            float dot = __fadd_rn(__fadd_rn(0.0f, __fmul_rn(hvx, dx)), __fmul_rn(hvy, dy));
            float bearing = atan2f(cross, dot);
            float rel_h = wrap_angle_f32(head_src[j] - h_dst);
            int64_t foff = static_cast<int64_t>(pos) * 3;
            out_feat[foff + 0] = dist;
            out_feat[foff + 1] = bearing;
            out_feat[foff + 2] = rel_h;
            ++pos;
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
    TORCH_CHECK(pos_src.is_cuda() && pos_dst.is_cuda(), "radius_2d_csr_rel_feat_cuda requires CUDA tensors");
    TORCH_CHECK(pos_src.dim() == 2 && pos_src.size(1) >= 2, "pos_src must be (M, >=2)");
    TORCH_CHECK(pos_dst.dim() == 2 && pos_dst.size(1) >= 2, "pos_dst must be (N, >=2)");
    c10::cuda::CUDAGuard device_guard(pos_dst.device());

    auto ps = pos_src.to(torch::kFloat32).contiguous();
    auto hs = head_src.to(torch::kFloat32).contiguous();
    auto pd = pos_dst.to(torch::kFloat32).contiguous();
    auto hd_t = head_dst.to(torch::kFloat32).contiguous();
    auto hvd = head_vec_dst.to(torch::kFloat32).contiguous();
    auto ptrs = ptr_src.to(torch::kInt64).contiguous();
    auto ptrd = ptr_dst.to(torch::kInt64).contiguous();

    int64_t num_dst = pd.size(0);
    int num_graphs = static_cast<int>(ptrs.size(0) - 1);
    int pos_dim_s = static_cast<int>(ps.size(1));
    int pos_dim_d = static_cast<int>(pd.size(1));
    auto opts_i32 = pd.options().dtype(torch::kInt32);
    auto opts_f32 = pd.options().dtype(torch::kFloat32);

    auto dst_ptr = torch::zeros({num_dst + 1}, opts_i32);
    if (num_dst == 0 || ps.size(0) == 0 || num_graphs <= 0) {
        return std::make_tuple(dst_ptr, torch::empty({0}, opts_i32), torch::empty({0, 3}, opts_f32));
    }

    auto counts = torch::empty({num_dst}, opts_i32);
    float r_sq = static_cast<float>(r) * static_cast<float>(r);
    int threads = 256;
    int blocks = static_cast<int>((num_dst + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();

    radius_2d_count_i32_kernel<<<blocks, threads, 0, stream>>>(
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

    radius_2d_csr_rel_feat_fill_kernel<<<blocks, threads, 0, stream>>>(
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
        static_cast<int>(max_num_neighbors),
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
// 1d. Fused FourierEmbedding eval CUDA op (1 C++ call, 1 workspace, cuBLAS bmm)
// ============================================================================

// Computes feat(D, N, 2*F + 1) = [cos(c_in[n,d] * freq_2pi[d,f]), sin(...), c_in[n,d]]
__global__ void fourier_feat_kernel(
    const float* __restrict__ c_in,      // (N, D)
    const float* __restrict__ freq_2pi,  // (D, F)
    float* __restrict__ feat_out,        // (D, N, 2*F + 1)
    int64_t N,
    int D,
    int F
) {
    int feat_dim = 2 * F + 1;
    int64_t total = static_cast<int64_t>(D) * N * (F + 1);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int f = static_cast<int>(idx % (F + 1));
    int64_t dn = idx / (F + 1);
    int64_t n = dn % N;
    int d = static_cast<int>(dn / N);

    float c = c_in[n * D + d];
    int64_t out_base = (static_cast<int64_t>(d) * N + n) * feat_dim;
    if (f < F) {
        float ang = c * freq_2pi[d * F + f];
        float s, cs;
        sincosf(ang, &s, &cs);
        feat_out[out_base + f] = cs;
        feat_out[out_base + F + f] = s;
    } else {
        feat_out[out_base + 2 * F] = c;
    }
}

// In-place per-(d, n) row: h += b0[d] -> LN(ln_w[d], ln_b[d], ln_eps) -> ReLU
__global__ void fourier_bias_ln_relu_kernel(
    float* __restrict__ h,           // (D, N, H)
    const float* __restrict__ b0,    // (D, H)
    const float* __restrict__ ln_w,  // (D, H)
    const float* __restrict__ ln_b,  // (D, H)
    int64_t N,
    int D,
    int H,
    float eps
) {
    int warp_in_block = threadIdx.y;
    int lane = threadIdx.x;
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    int64_t total_rows = static_cast<int64_t>(D) * N;
    if (row >= total_rows) return;

    int d = static_cast<int>(row / N);
    float* h_row = h + row * H;
    const float* b0_d = b0 + d * H;
    const float* lw_d = ln_w + d * H;
    const float* lb_d = ln_b + d * H;

    if (H <= 256) {
        float vals[8];
        int k = 0;
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float v = h_row[c] + b0_d[c];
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
            h_row[c] = fmaxf(out_v, 0.0f);
        }
    } else {
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) sum += h_row[c] + b0_d[c];
        float mean = warp_reduce_sum(sum) / static_cast<float>(H);
        float var_sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float diff = (h_row[c] + b0_d[c]) - mean;
            var_sum += diff * diff;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(H) + eps);
        for (int c = lane; c < H; c += 32) {
            float out_v = ((h_row[c] + b0_d[c]) - mean) * inv * lw_d[c] + lb_d[c];
            h_row[c] = fmaxf(out_v, 0.0f);
        }
    }
}

// Reduces h2(D, N, H) over D + b1_sum(H) -> out_ln -> ReLU -> dst(N, H)
__global__ void fourier_sum_out_ln_relu_kernel(
    const float* __restrict__ h2,        // (D, N, H)
    const float* __restrict__ b1_sum,    // (H,)
    const float* __restrict__ out_ln_w,  // (H,)
    const float* __restrict__ out_ln_b,  // (H,)
    float* __restrict__ dst,             // (N, H)
    int64_t N,
    int D,
    int H,
    float eps
) {
    int warp_in_block = threadIdx.y;
    int lane = threadIdx.x;
    int64_t n = static_cast<int64_t>(blockIdx.x) * blockDim.y + warp_in_block;
    if (n >= N) return;

    float* out_row = dst + n * H;
    int64_t stride_d = N * H;

    if (H <= 256) {
        float vals[8];
        int k = 0;
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float acc = b1_sum[c];
            for (int d = 0; d < D; ++d) {
                acc += h2[d * stride_d + n * H + c];
            }
            vals[k++] = acc;
            sum += acc;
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
            out_row[c] = fmaxf(v, 0.0f);
        }
    } else {
        float sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float acc = b1_sum[c];
            for (int d = 0; d < D; ++d) acc += h2[d * stride_d + n * H + c];
            out_row[c] = acc;
            sum += acc;
        }
        float mean = warp_reduce_sum(sum) / static_cast<float>(H);
        float var_sum = 0.0f;
        for (int c = lane; c < H; c += 32) {
            float diff = out_row[c] - mean;
            var_sum += diff * diff;
        }
        float inv = rsqrtf(warp_reduce_sum(var_sum) / static_cast<float>(H) + eps);
        for (int c = lane; c < H; c += 32) {
            float v = (out_row[c] - mean) * inv * out_ln_w[c] + out_ln_b[c];
            out_row[c] = fmaxf(v, 0.0f);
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
    TORCH_CHECK(c_in.is_cuda(), "fourier_embed_eval_cuda requires CUDA tensor");
    TORCH_CHECK(c_in.dim() == 2 && c_in.size(1) == freq_2pi.size(0), "c_in must be (N, D)");
    c10::cuda::CUDAGuard device_guard(c_in.device());

    int64_t N = c_in.size(0);
    int64_t D = freq_2pi.size(0);
    int64_t F = freq_2pi.size(1);
    int64_t H = out_w.size(0);
    auto opts_f32 = c_in.options().dtype(torch::kFloat32);
    if (N == 0) {
        return torch::empty({0, H}, opts_f32);
    }

    auto c_c = c_in.to(torch::kFloat32).contiguous();
    auto freq_c = freq_2pi.to(torch::kFloat32).contiguous();
    auto w0_c = w0.to(torch::kFloat32).contiguous();
    auto b0_c = b0.to(torch::kFloat32).contiguous();
    auto lnw_c = ln_w.to(torch::kFloat32).contiguous();
    auto lnb_c = ln_b.to(torch::kFloat32).contiguous();
    auto w1_c = w1.to(torch::kFloat32).contiguous();
    auto b1_c = b1_sum.to(torch::kFloat32).contiguous();
    auto olnw_c = out_ln_w.to(torch::kFloat32).contiguous();
    auto olnb_c = out_ln_b.to(torch::kFloat32).contiguous();
    auto ow_c = out_w.to(torch::kFloat32).contiguous();
    auto ob_c = out_b.to(torch::kFloat32).contiguous();
    int64_t feat_dim = 2 * F + 1;
    int64_t sz_feat = D * N * feat_dim;
    int64_t sz_h = D * N * H;
    int64_t sz_mid = N * H;

    // Single workspace for feat + h1 + h2 + mid
    auto ws = torch::empty({sz_feat + 2 * sz_h + sz_mid}, opts_f32);
    float* feat_ptr = ws.data_ptr<float>();
    float* h1_ptr = feat_ptr + sz_feat;
    float* h2_ptr = h1_ptr + sz_h;
    float* mid_ptr = h2_ptr + sz_h;

    auto out = torch::empty({N, H}, opts_f32);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto handle = at::cuda::getCurrentCUDABlasHandle();

    // 1. Build (D, N, 2*F + 1) Fourier features
    {
        int64_t total = D * N * (F + 1);
        int threads = 256;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        fourier_feat_kernel<<<blocks, threads, 0, stream>>>(
            c_c.data_ptr<float>(), freq_c.data_ptr<float>(), feat_ptr, N, static_cast<int>(D), static_cast<int>(F)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 2. Batched GEMM1: (D, N, 2F+1) @ (D, 2F+1, H) -> h1(D, N, H)
    cublas_bmm_nn(handle, D, N, H, feat_dim, feat_ptr, w0_c.data_ptr<float>(), h1_ptr);

    // 3. Fused bias + LN + ReLU on h1
    {
        constexpr int WARPS = 4;
        int64_t rows = D * N;
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((rows + WARPS - 1) / WARPS));
        fourier_bias_ln_relu_kernel<<<grid, block, 0, stream>>>(
            h1_ptr,
            b0_c.data_ptr<float>(),
            lnw_c.data_ptr<float>(),
            lnb_c.data_ptr<float>(),
            N,
            static_cast<int>(D),
            static_cast<int>(H),
            static_cast<float>(ln_eps)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 4. Batched GEMM2: (D, N, H) @ (D, H, H) -> h2(D, N, H)
    cublas_bmm_nn(handle, D, N, H, H, h1_ptr, w1_c.data_ptr<float>(), h2_ptr);

    // 5. Fused sum(dim=0) + b1_sum + out_LN + ReLU -> mid(N, H)
    {
        constexpr int WARPS = 4;
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((N + WARPS - 1) / WARPS));
        fourier_sum_out_ln_relu_kernel<<<grid, block, 0, stream>>>(
            h2_ptr,
            b1_c.data_ptr<float>(),
            olnw_c.data_ptr<float>(),
            olnb_c.data_ptr<float>(),
            mid_ptr,
            N,
            static_cast<int>(D),
            static_cast<int>(H),
            static_cast<float>(out_ln_eps)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 6. Final Linear: out(N, H) = mid(N, H) @ out_w(H, H)^T + out_b
    cublas_gemm_nt(handle, N, H, H, mid_ptr, ow_c.data_ptr<float>(), out.data_ptr<float>());
    {
        int64_t total = N * H;
        int threads = 256;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        add_bias_opt_relu_kernel<<<blocks, threads, 0, stream>>>(
            out.data_ptr<float>(), ob_c.data_ptr<float>(), N, static_cast<int>(H), false
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

// ============================================================================
// 2. CSR edge builder (group edges by dst once for all SMART layers)
// ============================================================================

__global__ void count_dst_kernel(
    const int64_t* __restrict__ dst,
    int32_t* __restrict__ counts,
    int64_t num_edges
) {
    int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e < num_edges) {
        atomicAdd(&counts[dst[e]], 1);
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> build_csr_cuda(
    torch::Tensor edge_index,
    int64_t num_dst
) {
    TORCH_CHECK(edge_index.is_cuda(), "build_csr_cuda requires CUDA tensor");
    c10::cuda::CUDAGuard device_guard(edge_index.device());

    auto opts_i32 = edge_index.options().dtype(torch::kInt32);
    auto opts_i64 = edge_index.options().dtype(torch::kInt64);
    int64_t num_edges = edge_index.size(1);

    if (num_dst <= 0 || num_edges == 0) {
        auto dst_ptr = torch::zeros({std::max<int64_t>(num_dst, 0) + 1}, opts_i32);
        auto src_sorted = torch::empty({0}, opts_i32);
        auto perm = torch::empty({0}, opts_i64);
        return std::make_tuple(dst_ptr, src_sorted, perm);
    }

    auto src = edge_index[0];
    auto dst = edge_index[1].contiguous();
    auto sorted_pair = at::sort(dst, /*dim=*/0, /*descending=*/false);
    auto perm = std::get<1>(sorted_pair);
    auto src_sorted = src.index_select(0, perm).to(torch::kInt32).contiguous();

    auto counts = torch::zeros({num_dst}, opts_i32);
    int threads = 256;
    int blocks = static_cast<int>((num_edges + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream();
    count_dst_kernel<<<blocks, threads, 0, stream>>>(
        dst.data_ptr<int64_t>(), counts.data_ptr<int32_t>(), num_edges
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto dst_ptr = torch::empty({num_dst + 1}, opts_i32);
    dst_ptr[0].zero_();
    auto dst_tail = dst_ptr.narrow(0, 1, num_dst);
    at::cumsum_out(dst_tail, counts, 0);
    return std::make_tuple(dst_ptr, src_sorted, perm);
}

// ============================================================================
// 3. Flash-style warp online-softmax CSR sparse graph attention CUDA kernel
// ============================================================================

__global__ void csr_graph_attn_warp_kernel(
    const float* __restrict__ q,
    int64_t q_stride,
    const float* __restrict__ kv,
    int64_t kv_stride,
    const float* __restrict__ krvr,
    int64_t krvr_stride,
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
    float m_val = -FLT_MAX;
    float l_val = 0.0f;
    float acc = 0.0f;
    bool active = (lane < head_dim);

    if (krvr != nullptr) {
        for (int32_t e = e_start; e < e_end; ++e) {
            int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* kv_row = kv + s * kv_stride + h_off;
            const float* r_row = krvr + static_cast<int64_t>(e) * krvr_stride + h_off;

            float k_val = active ? (kv_row[lane] + r_row[lane]) : 0.0f;
            float prod = warp_reduce_sum(q_val * k_val);

            float sim = prod * scale;
            float new_m = fmaxf(m_val, sim);
            float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
            float p = expf(sim - new_m);
            l_val = l_val * alpha + p;
            float v_val = active ? (kv_row[hd + lane] + r_row[hd + lane]) : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    } else {
        for (int32_t e = e_start; e < e_end; ++e) {
            int64_t s = static_cast<int64_t>(src_idx[e]);
            const float* kv_row = kv + s * kv_stride + h_off;

            float k_val = active ? kv_row[lane] : 0.0f;
            float prod = warp_reduce_sum(q_val * k_val);

            float sim = prod * scale;
            float new_m = fmaxf(m_val, sim);
            float alpha = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
            float p = expf(sim - new_m);
            l_val = l_val * alpha + p;
            float v_val = active ? kv_row[hd + lane] : 0.0f;
            acc = acc * alpha + p * v_val;
            m_val = new_m;
        }
    }

    if (active) {
        out[dst * hd + h_off + lane] = acc / (l_val + 1e-16f);
    }
}

// ============================================================================
// 4. Fused sigmoid gate blend kernel: out = agg + sigmoid(g1 + g2) * (s - agg)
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
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = num_rows * hd;
    if (idx >= total) return;

    int64_t row = idx / hd;
    int col = static_cast<int>(idx - row * hd);
    const float* row_ptr = qgs_buf + row * qgs_stride;
    float a = agg[idx];
    float g_logit = g1[idx] + row_ptr[g2_col_off + col];
    float g = 1.0f / (1.0f + expf(-g_logit));
    float s = row_ptr[s_col_off + col];
    out[idx] = a + g * (s - a);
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
        const torch::TensorOptions& opts
    ) {
        int64_t sz_xdst_n = n_dst * hidden;
        int64_t sz_qgs = n_dst * 5 * hd;
        int64_t sz_hd = n_dst * hd;
        int64_t sz_ff_mid = n_dst * ff_dim;
        int64_t sz_r_n = max_edges * hidden;
        int64_t sz_krvr = max_edges * 2 * hd;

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
        r_n = p; p += sz_r_n;
        krvr = p; p += sz_krvr;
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

    // 1. Pre-LayerNorm on x_dst -> ws.x_dst_n
    {
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((n_dst + WARPS - 1) / WARPS));
        layernorm_f32_kernel<<<grid, block, 0, stream>>>(
            x_dst_ptr, w[2].data_ptr<float>(), w[3].data_ptr<float>(), ws.x_dst_n, n_dst, static_cast<int>(hidden), 1e-5f
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    int64_t qgs_stride = 0;
    int64_t g2_off = 0;
    int64_t s_off = 0;
    int64_t kv_stride = 2 * hd;
    const float* kv_data_ptr = nullptr;
    torch::Tensor tmp_kv_src;

    if (has_kv_pre) {
        if (kv_cache_slice_ptr != nullptr) {
            // Fused ONE 5*HD GEMM for [q, k_new, v_new, g2, s] (eliminates separate KV GEMM!)
            cublas_gemm_nt(handle, n_dst, 5 * hd, hidden, ws.x_dst_n, w[25].data_ptr<float>(), ws.qgs_buf);
            int64_t total = n_dst * 5 * hd;
            add_bias_opt_relu_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
                ws.qgs_buf, w[26].data_ptr<float>(), n_dst, static_cast<int>(5 * hd), false
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            int64_t total_kv = n_dst * 2 * hd;
            copy_kv_to_cache_slice_kernel<<<static_cast<int>((total_kv + 255) / 256), 256, 0, stream>>>(
                ws.qgs_buf, 5 * hd, hd, kv_cache_slice_ptr, kv_cache_agent_stride, kv_cache_q_off, n_dst, static_cast<int>(2 * hd)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            qgs_stride = 5 * hd;
            g2_off = 3 * hd;
            s_off = 4 * hd;
        } else {
            cublas_gemm_nt(handle, n_dst, 3 * hd, hidden, ws.x_dst_n, w[6].data_ptr<float>(), ws.qgs_buf);
            int64_t total = n_dst * 3 * hd;
            add_bias_opt_relu_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
                ws.qgs_buf, w[7].data_ptr<float>(), n_dst, static_cast<int>(3 * hd), false
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            qgs_stride = 3 * hd;
            g2_off = hd;
            s_off = 2 * hd;
        }
        kv_data_ptr = kv_pre_ptr;
        kv_stride = kv_pre_stride;
    } else if (is_self_attn) {
        cublas_gemm_nt(handle, n_dst, 5 * hd, hidden, ws.x_dst_n, w[25].data_ptr<float>(), ws.qgs_buf);
        int64_t total = n_dst * 5 * hd;
        add_bias_opt_relu_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
            ws.qgs_buf, w[26].data_ptr<float>(), n_dst, static_cast<int>(5 * hd), false
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        qgs_stride = 5 * hd;
        g2_off = 3 * hd;
        s_off = 4 * hd;
        kv_stride = 5 * hd;
        kv_data_ptr = ws.qgs_buf + hd;
        if (kv_cache_slice_ptr != nullptr) {
            int64_t total_kv = n_dst * 2 * hd;
            copy_kv_to_cache_slice_kernel<<<static_cast<int>((total_kv + 255) / 256), 256, 0, stream>>>(
                ws.qgs_buf, 5 * hd, hd, kv_cache_slice_ptr, kv_cache_agent_stride, kv_cache_q_off, n_dst, static_cast<int>(2 * hd)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
    } else {
        cublas_gemm_nt(handle, n_dst, 3 * hd, hidden, ws.x_dst_n, w[6].data_ptr<float>(), ws.qgs_buf);
        int64_t total = n_dst * 3 * hd;
        add_bias_opt_relu_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
            ws.qgs_buf, w[7].data_ptr<float>(), n_dst, static_cast<int>(3 * hd), false
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        qgs_stride = 3 * hd;
        g2_off = hd;
        s_off = 2 * hd;

        auto tmp_src_n = torch::empty({n_src, hidden}, w[0].options());
        tmp_kv_src = torch::empty({n_src, 2 * hd}, w[0].options());
        if (n_src > 0) {
            dim3 block(32, WARPS);
            dim3 grid(static_cast<unsigned int>((n_src + WARPS - 1) / WARPS));
            layernorm_f32_kernel<<<grid, block, 0, stream>>>(
                x_src_ptr, w[0].data_ptr<float>(), w[1].data_ptr<float>(), tmp_src_n.data_ptr<float>(), n_src, static_cast<int>(hidden), 1e-5f
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            cublas_gemm_nt(handle, n_src, 2 * hd, hidden, tmp_src_n.data_ptr<float>(), w[8].data_ptr<float>(), tmp_kv_src.data_ptr<float>());
            int64_t tkv = n_src * 2 * hd;
            add_bias_opt_relu_kernel<<<static_cast<int>((tkv + 255) / 256), 256, 0, stream>>>(
                tmp_kv_src.data_ptr<float>(), w[9].data_ptr<float>(), n_src, static_cast<int>(2 * hd), false
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }
        kv_data_ptr = tmp_kv_src.data_ptr<float>();
        kv_stride = 2 * hd;
    }

    // 2. Sparse CSR graph attention
    if (num_edges == 0) {
        cudaMemsetAsync(ws.agg, 0, static_cast<size_t>(n_dst * hd) * sizeof(float), stream);
    } else {
        const float* krvr_ptr = nullptr;
        if (has_pos_emb && r_sorted_ptr != nullptr) {
            dim3 block(32, WARPS);
            dim3 grid(static_cast<unsigned int>((num_edges + WARPS - 1) / WARPS));
            layernorm_f32_kernel<<<grid, block, 0, stream>>>(
                r_sorted_ptr, w[4].data_ptr<float>(), w[5].data_ptr<float>(), ws.r_n, num_edges, static_cast<int>(hidden), 1e-5f
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            cublas_gemm_nt(handle, num_edges, 2 * hd, hidden, ws.r_n, w[10].data_ptr<float>(), ws.krvr);
            int64_t tkr = num_edges * 2 * hd;
            add_bias_opt_relu_kernel<<<static_cast<int>((tkr + 255) / 256), 256, 0, stream>>>(
                ws.krvr, w[11].data_ptr<float>(), num_edges, static_cast<int>(2 * hd), false
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            krvr_ptr = ws.krvr;
        }
        TORCH_CHECK(head_dim <= 32, "csr_graph_attn_warp_kernel requires head_dim <= 32");
        TORCH_CHECK(kv_data_ptr != nullptr, "csr_graph_attn_warp_kernel requires non-null KV buffer when num_edges > 0");
        int64_t total_pairs = n_dst * num_heads;
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((total_pairs + WARPS - 1) / WARPS));
        csr_graph_attn_warp_kernel<<<grid, block, 0, stream>>>(
            ws.qgs_buf,
            qgs_stride,
            kv_data_ptr,
            kv_stride,
            krvr_ptr,
            2 * hd,
            dst_ptr,
            src_sorted,
            ws.agg,
            n_dst,
            static_cast<int>(num_heads),
            static_cast<int>(head_dim),
            static_cast<float>(scale)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 3. Gate projection + fused sigmoid blend + out projection
    cublas_gemm_nt(handle, n_dst, hd, hd, ws.agg, w[12].data_ptr<float>(), ws.g1);
    {
        int64_t total = n_dst * hd;
        gate_blend_strided_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
            ws.agg, ws.g1, ws.qgs_buf, qgs_stride, g2_off, s_off, ws.gated, n_dst, static_cast<int>(hd)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    cublas_gemm_nt(handle, n_dst, hidden, hd, ws.gated, w[13].data_ptr<float>(), ws.attn_out);

    // 4. Fused (attn_out + b_out) -> attn_postnorm -> + x_dst -> x1 -> ff_prenorm -> ff_in
    {
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((n_dst + WARPS - 1) / WARPS));
        fused_res_bias_ln_ln_kernel<<<grid, block, 0, stream>>>(
            x_dst_ptr,
            ws.attn_out,
            w[14].data_ptr<float>(),
            w[15].data_ptr<float>(),
            w[16].data_ptr<float>(),
            w[17].data_ptr<float>(),
            w[18].data_ptr<float>(),
            ws.x1,
            ws.ff_in,
            n_dst,
            static_cast<int>(hidden)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // 5. FFN: ff1 + bias + ReLU -> ff2 -> fused (+ b_ff2 -> ff_postnorm -> + x1 -> out_ptr)
    cublas_gemm_nt(handle, n_dst, ff_dim, hidden, ws.ff_in, w[19].data_ptr<float>(), ws.ff_mid);
    {
        int64_t total = n_dst * ff_dim;
        add_bias_opt_relu_kernel<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
            ws.ff_mid, w[20].data_ptr<float>(), n_dst, static_cast<int>(ff_dim), true
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    cublas_gemm_nt(handle, n_dst, hidden, ff_dim, ws.ff_mid, w[21].data_ptr<float>(), ws.ff_out);
    {
        dim3 block(32, WARPS);
        dim3 grid(static_cast<unsigned int>((n_dst + WARPS - 1) / WARPS));
        fused_res_bias_ln_kernel<<<grid, block, 0, stream>>>(
            ws.x1,
            ws.ff_out,
            w[22].data_ptr<float>(),
            w[23].data_ptr<float>(),
            w[24].data_ptr<float>(),
            out_ptr,
            n_dst,
            static_cast<int>(hidden)
        );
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

    AttnWorkspace ws;
    ws.allocate(n_dst, hidden, hd, weights[19].size(0), num_edges, x_dst_c.options());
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
    c10::cuda::CUDAGuard device_guard(h_q.device());
    int64_t n_dst = h_q.size(0);
    int64_t hidden = h_q.size(1);
    if (n_dst == 0) {
        return h_q.clone();
    }
    constexpr int64_t W_PER_LAYER = 27;
    int64_t hd = num_heads * head_dim;
    int64_t hd2 = 2 * hd;
    int64_t num_pt2a = static_cast<int64_t>(pt2a_kv_caches.size());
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

    AttnWorkspace ws;
    ws.allocate(n_dst, hidden, hd, max_ff_dim, max_edges, h_c.options());
    auto final_out = torch::empty({n_dst, hidden}, h_c.options());

    // Preallocate one reusable contiguous buffer for temporal K/V window (N * win_len, 2*HD)
    TORCH_CHECK(win_len >= 0, "smart_decoder_step_eval requires q >= r_start");
    torch::Tensor kv_win_buf = win_len > 0 ? torch::empty({n_dst * win_len, hd2}, h_c.options()) : torch::Tensor();
    float* kv_win_ptr = win_len > 0 ? kv_win_buf.data_ptr<float>() : nullptr;

    const torch::Tensor* w_base = all_weights.data();
    const float* cur_in = h_c.data_ptr<float>();

    for (int64_t i = 0; i < num_layers; ++i) {
        int64_t base = i * 3 * W_PER_LAYER;
        const torch::Tensor* w_t = w_base + base;
        const torch::Tensor* w_p = w_base + base + W_PER_LAYER;
        const torch::Tensor* w_a = w_base + base + 2 * W_PER_LAYER;

        int64_t T_cap = kv_t_caches[i].size(1);
        float* cache_ptr = kv_t_caches[i].data_ptr<float>();
        // Gather contiguous [r_start, q) window into kv_win_buf
        if (win_len > 0) {
            int64_t total_win = n_dst * win_len * hd2;
            copy_kv_to_cache_slice_kernel<<<static_cast<int>((total_win + 255) / 256), 256, 0, stream>>>(
                cache_ptr, T_cap * hd2, r_start * hd2,
                kv_win_ptr, win_len * hd2, 0,
                n_dst, static_cast<int>(win_len * hd2)
            );
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        }

        // 1) Temporal attention (fuses QKVGS GEMM when write_cache == true, even if win_len == 0!)
        run_attn_layer_fast(
            cur_in, n_dst, hidden,
            nullptr, 0,
            /*has_kv_pre=*/true, kv_win_ptr, hd2,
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
    c10::cuda::CUDAGuard device_guard(feat_a.device());
    constexpr int64_t W_PER_LAYER = 27;
    int64_t num_agent = feat_a.size(0);
    int64_t num_tokens = feat_a.size(1);
    int64_t hidden = feat_a.size(2);
    if (num_agent == 0 || num_tokens == 0) {
        return feat_a.clone();
    }
    int64_t n_flat = num_agent * num_tokens;
    int64_t hd = num_heads * head_dim;
    int64_t hd2 = 2 * hd;
    int64_t num_pt2a = static_cast<int64_t>(pt2a_kv_caches.size());
    bool save_kv = !kv_t_caches.empty();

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

    AttnWorkspace ws;
    ws.allocate(n_flat, hidden, hd, max_ff_dim, max_edges, h_c.options());
    auto final_out = torch::empty({num_agent, num_tokens, hidden}, h_c.options());
    int64_t total_elems = n_flat * hidden;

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
        transpose_3d_01_kernel<<<static_cast<int>((total_elems + 255) / 256), 256, 0, stream>>>(
            ws.ping, ws.pong, num_agent, num_tokens, static_cast<int>(hidden)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        // 2) Map-to-agent attention on (T*N, hidden) -> ws.ping
        const auto& pt_kv = pt2a_kv_caches[i % num_pt2a];
        run_attn_layer_fast(
            ws.pong, n_flat, hidden,
            nullptr, 0,
            /*has_kv_pre=*/true, pt_kv.size(0) > 0 ? pt_kv.data_ptr<float>() : nullptr, pt_kv.stride(0),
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
            e_a > 0 ? ra_c.data_ptr<float>() : nullptr, e_a,
            dpa_c.data_ptr<int32_t>(), ssa_c.data_ptr<int32_t>(),
            w_a, num_heads, head_dim, scale, /*is_self_attn=*/true, /*has_pos_emb=*/true,
            ws.pong,
            nullptr, 0, 0,
            ws, handle, stream
        );

        // Transpose (T, N, H) -> (N, T, H) into final_out (last layer) or ws.ping
        float* next_buf = (i + 1 == num_layers) ? final_out.data_ptr<float>() : ws.ping;
        transpose_3d_01_kernel<<<static_cast<int>((total_elems + 255) / 256), 256, 0, stream>>>(
            ws.pong, next_buf, num_tokens, num_agent, static_cast<int>(hidden)
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        cur_in = next_buf;
    }
    return final_out;
}

TORCH_LIBRARY_IMPL(pufferlib, CUDA, m) {
    m.impl("radius_2d_cuda", &radius_2d_cuda);
    m.impl("radius_2d_csr_rel_feat_cuda", &radius_2d_csr_rel_feat_cuda);
    m.impl("temporal_csr_rel_feat_cuda", &temporal_csr_rel_feat_cuda);
    m.impl("fourier_embed_eval_cuda", &fourier_embed_eval_cuda);
    m.impl("build_csr_cuda", &build_csr_cuda);
    m.impl("smart_attn_layer_eval", &smart_attn_layer_eval);
    m.impl("smart_decoder_step_eval", &smart_decoder_step_eval);
    m.impl("smart_decoder_full_eval", &smart_decoder_full_eval);
}

}  // namespace pufferlib
