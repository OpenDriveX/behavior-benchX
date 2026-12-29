/*
 * Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
 * SPDX-License-Identifier: AGPL-3.0
 *
 * This source code is derived from PufferDrive V2.0
 * (https://github.com/Emerge-Lab/PufferDrive/)
 * Copyright (c) 2026 PufferDrive, licensed under the MIT license.
 */

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace pufferlib {

__host__ __device__ static inline float bbx_min_nan_prop(float a, float b) {
    if (isnan(a) || isnan(b)) {
        return a + b;
    }
    return (a < b) ? a : b;
}

__host__ __device__ void puff_advantage_row_cuda(const float* values, const float* rewards,
        const float* terminations, const float* truncations,
        const float* importance, float* advantages, float gamma, float lambda,
        float rho_clip, float c_clip, int horizon) {
    float lastpufferlam = 0.0f;
    for (int t = horizon - 1; t >= 0; t--) {
        int t_next = t + 1;
        if (truncations[t] == 1.0f) {
            advantages[t] = 0.0f;
            lastpufferlam = 0.0f;
        } else {
            float nextnonterminal = 1.0f - terminations[t_next];
            float rho_t = bbx_min_nan_prop(importance[t], rho_clip);
            float c_t = bbx_min_nan_prop(importance[t], c_clip);
            float delta = rho_t * (rewards[t_next] + gamma * values[t_next] * nextnonterminal - values[t]);
            lastpufferlam = delta + gamma * lambda * c_t * lastpufferlam * nextnonterminal;
            advantages[t] = lastpufferlam;
        }
    }
}

void vtrace_check_cuda(const torch::Tensor& values, const torch::Tensor& rewards,
        const torch::Tensor& terminations, const torch::Tensor& truncations,
        const torch::Tensor& importance, const torch::Tensor& advantages,
        int64_t num_steps, int64_t horizon) {
    torch::Device device = values.device();
    for (const torch::Tensor& t : {values, rewards, terminations, truncations, importance, advantages}) {
        TORCH_CHECK(t.dim() == 2, "Tensor must be 2D");
        TORCH_CHECK(t.device() == device, "All tensors must be on same device");
        TORCH_CHECK(t.size(0) == num_steps, "First dimension must match num_steps");
        TORCH_CHECK(t.dtype() == torch::kFloat32, "All tensors must be float32");
    }
    if (num_steps > 0 && horizon > 0) {
        TORCH_CHECK(values.size(1) >= horizon + 1,
                    "values second dimension must be at least horizon + 1");
        TORCH_CHECK(rewards.size(1) >= horizon + 1,
                    "rewards second dimension must be at least horizon + 1");
        TORCH_CHECK(terminations.size(1) >= horizon + 1,
                    "terminations second dimension must be at least horizon + 1");
        TORCH_CHECK(truncations.size(1) >= horizon,
                    "truncations second dimension must be at least horizon");
        TORCH_CHECK(importance.size(1) >= horizon,
                    "importance second dimension must be at least horizon");
        TORCH_CHECK(advantages.size(1) >= horizon,
                    "advantages second dimension must be at least horizon");
    }
}

__global__ void puff_advantage_kernel(const float* values, const float* rewards,
        const float* terminations, const float* truncations, const float* importance, float* advantages,
        float gamma, float lambda, float rho_clip, float c_clip,
        int64_t num_steps, int horizon,
        int64_t val_stride, int64_t rew_stride, int64_t term_stride,
        int64_t trunc_stride, int64_t imp_stride, int64_t adv_stride) {
    int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= num_steps) {
        return;
    }
    puff_advantage_row_cuda(
        values + row * val_stride,
        rewards + row * rew_stride,
        terminations + row * term_stride,
        truncations + row * trunc_stride,
        importance + row * imp_stride,
        advantages + row * adv_stride,
        gamma, lambda, rho_clip, c_clip, horizon);
}

void compute_puff_advantage_cuda(torch::Tensor values, torch::Tensor rewards,
        torch::Tensor terminations, torch::Tensor truncations, torch::Tensor importance, torch::Tensor advantages,
        double gamma, double lambda, double rho_clip, double c_clip) {
    TORCH_CHECK(values.dim() == 2, "Tensor must be 2D");
    TORCH_CHECK(values.is_cuda(), "All tensors must be on GPU");
    int64_t num_steps = values.size(0);
    int64_t horizon = (values.size(1) > 0) ? (values.size(1) - 1) : 0;
    vtrace_check_cuda(values, rewards, terminations, truncations, importance, advantages, num_steps, horizon);
    if (num_steps <= 0 || horizon <= 0) {
        return;
    }
    TORCH_CHECK(horizon <= INT_MAX, "horizon exceeds int32 range");

    c10::cuda::CUDAGuard device_guard(values.device());
    auto val_c = values.contiguous();
    auto rew_c = rewards.contiguous();
    auto term_c = terminations.contiguous();
    auto trunc_c = truncations.contiguous();
    auto imp_c = importance.contiguous();
    bool adv_contig = advantages.is_contiguous();
    auto adv_c = adv_contig ? advantages : advantages.contiguous();

    int threads_per_block = 256;
    int64_t blocks64 = (num_steps + threads_per_block - 1) / threads_per_block;
    TORCH_CHECK(blocks64 <= INT_MAX, "num_steps exceeds CUDA grid x limit");
    int blocks = static_cast<int>(blocks64);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(values.get_device());
    puff_advantage_kernel<<<blocks, threads_per_block, 0, stream>>>(
        val_c.data_ptr<float>(),
        rew_c.data_ptr<float>(),
        term_c.data_ptr<float>(),
        trunc_c.data_ptr<float>(),
        imp_c.data_ptr<float>(),
        adv_c.data_ptr<float>(),
        static_cast<float>(gamma),
        static_cast<float>(lambda),
        static_cast<float>(rho_clip),
        static_cast<float>(c_clip),
        num_steps,
        static_cast<int>(horizon),
        val_c.size(1),
        rew_c.size(1),
        term_c.size(1),
        trunc_c.size(1),
        imp_c.size(1),
        adv_c.size(1)
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (!adv_contig) {
        advantages.copy_(adv_c);
    }
}

TORCH_LIBRARY_IMPL(pufferlib, CUDA, m) {
  m.impl("compute_puff_advantage", &compute_puff_advantage_cuda);
}

}
